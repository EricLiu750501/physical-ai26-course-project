"""Per-step numeric trace of a rollout, to tell *where* an episode fails (not only whether it did).

Opt-in from ``scripts/rollout.py --trace``. Next to the per-episode log ``outputs/rollout/<stamp>.jsonl``
it writes the directory ``outputs/rollout/<stamp>.trace/``:

* ``meta.json``: tracked objects, the box and its success ranges (box frame), sample period, robot base,
  the joint gains that PhysX runs with (traces without them are from before the course's damping fix: arm 4,
  gripper 100 instead of 10), and the task text of every reference form (to tell which form an episode's
  instruction used);
* ``ep00000.npz``, ...: one file per finished episode, same index as the log, with the arrays
  ``t`` (T,) s since the reset, ``ee`` (T, 3) hand position, ``width`` (T,) finger opening (m),
  ``obj_pos`` (T, K, 3), ``obj_quat`` (T, K, 4) (w, x, y, z), ``in_box`` (T, K) the task's own
  in-box test, plus ``status`` and ``end_t`` (s at termination, NaN if the round was stopped).

Positions are env-frame metres, as in the log. One sample every ``every`` env steps (default 6:
10 Hz at 60 Hz). IsaacLab resets an env inside ``env.step`` when it terminates, so the state at the
terminating step is not seen; the last sample is at most ``every`` steps earlier.

Read by ``scripts/analysis/rollout_summary.py``. Tracing must never stop a rollout: any error disables
it with one warning, and the rollout carries on.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

EE_BODY_NAME = "panda_hand"
FINGER_JOINT_NAMES = ["panda_finger_joint1", "panda_finger_joint2"]


def _quat_apply_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate ``v`` by the inverse of the (w, x, y, z) quaternion ``q``; same as isaaclab's quat_apply_inverse."""
    w = q[..., :1]
    xyz = -q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


class RolloutTrace:
    def __init__(self, env, env_cfg, log_path: str | Path, every: int = 6):
        self.env = env
        self.every = max(1, int(every))
        self.dir = Path(log_path).with_suffix(".trace")
        self.dir.mkdir(parents=True, exist_ok=True)
        scene = env.scene
        self.objects = list(getattr(env_cfg, "tracked_object_names", None) or [])
        if not self.objects:
            raise ValueError("the task has no tracked_object_names")
        self.robot = scene["robot"]
        body_ids, _ = self.robot.find_bodies([EE_BODY_NAME])
        self.ee_idx = int(body_ids[0])
        finger_ids, _ = self.robot.find_joints(FINGER_JOINT_NAMES)
        self.finger_ids = list(finger_ids)
        params = getattr(getattr(getattr(env_cfg, "terminations", None), "success", None), "params", None) or {}
        box_cfg = params.get("storage_box_cfg")
        self.box = getattr(box_cfg, "name", None)
        ranges = [params.get(k) for k in ("x_range", "y_range", "z_range")]
        self.box_ranges = [list(r) for r in ranges] if self.box and all(r is not None for r in ranges) else None
        self.dt = float(getattr(env, "step_dt", 1.0 / 60.0))
        forms = {}
        if getattr(env_cfg, "task_description_template", "") and hasattr(env_cfg, "reference_text"):
            for form in getattr(env_cfg, "reference_weights", {}) or {}:
                forms[form] = env_cfg.reference_text(form)
        origin = scene.env_origins[0]
        meta = {
            "version": 1,
            "objects": self.objects,
            "box": self.box,
            "box_ranges": self.box_ranges,
            "box_pose": self._pose(self.box, origin) if self.box else None,
            "robot_base": self._pose("robot", origin),
            "sample_period_s": self.dt * self.every,
            "step_dt": self.dt,
            "every": self.every,
            "ee_body": EE_BODY_NAME,
            "joint_names": list(self.robot.joint_names),
            "joint_damping": self.robot.root_physx_view.get_dof_dampings()[0].tolist(),
            "joint_stiffness": self.robot.root_physx_view.get_dof_stiffnesses()[0].tolist(),
            "reference_texts": forms,
        }
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=1))
        self.enabled = True
        self._rows: list[list[np.ndarray]] = []
        self._ts: list[list[float]] = []
        self._end_step: dict[int, int] = {}

    def _pose(self, name: str, origin: torch.Tensor) -> dict:
        data = self.env.scene[name].data
        return {"pos": (data.root_pos_w[0] - origin).tolist(), "rot": data.root_quat_w[0].tolist()}

    def _disable(self, exc: Exception) -> None:
        self.enabled = False
        print(f"[rollout] WARNING: per-step trace disabled after an error, the rollout goes on: {exc!r}", flush=True)

    def start_round(self, batch: int) -> None:
        """Call right after the reset that starts a round; samples step 0."""
        if not self.enabled:
            return
        try:
            self._batch = batch
            self._rows = [[] for _ in range(batch)]
            self._ts = [[] for _ in range(batch)]
            self._end_step = {}
            self._sample(0, torch.ones(self.env.num_envs, dtype=torch.bool))
        except Exception as exc:  # noqa: BLE001 - tracing must never stop the rollout
            self._disable(exc)

    def step(self, step: int, done_mask: torch.Tensor, newly_done: torch.Tensor) -> None:
        """Call after every env.step of the round (``step`` counts from 1), once done_mask is updated."""
        if not self.enabled:
            return
        try:
            if bool(newly_done.any()):
                for e in newly_done.nonzero().flatten().tolist():
                    self._end_step.setdefault(int(e), step)
            if step % self.every == 0:
                self._sample(step, ~done_mask)
        except Exception as exc:  # noqa: BLE001
            self._disable(exc)

    def _sample(self, step: int, active: torch.Tensor) -> None:
        scene, robot = self.env.scene, self.robot
        n = self._batch
        origins = scene.env_origins[:n]
        ee = robot.data.body_pos_w[:n, self.ee_idx] - origins
        width = robot.data.joint_pos[:n][:, self.finger_ids].sum(dim=-1, keepdim=True)
        pos, quat, inbox = [], [], []
        if self.box:
            box_pos = scene[self.box].data.root_pos_w[:n]
            box_quat = scene[self.box].data.root_quat_w[:n]
        for name in self.objects:
            d = scene[name].data
            pos.append(d.root_pos_w[:n] - origins)
            quat.append(d.root_quat_w[:n])
            ok = torch.zeros(n, dtype=torch.bool, device=ee.device)
            if self.box_ranges:
                off = _quat_apply_inverse(box_quat, d.root_pos_w[:n] - box_pos)
                ok = torch.ones(n, dtype=torch.bool, device=ee.device)
                for axis, (low, high) in enumerate(self.box_ranges):
                    ok &= (off[:, axis] > low) & (off[:, axis] < high)
            inbox.append(ok.to(ee.dtype).unsqueeze(-1))
        row = torch.cat([ee, width, *pos, *quat, *inbox], dim=-1).float().cpu().numpy()
        act = active[:n].cpu().numpy()
        t = step * self.dt
        for e in range(n):
            if act[e]:
                self._rows[e].append(row[e])
                self._ts[e].append(t)

    def end_round(self, first_episode: int, statuses: list[str]) -> None:
        """Write one file per episode of the round; ``statuses`` as written to the log, in env order."""
        if not self.enabled:
            return
        try:
            k = len(self.objects)
            width = 3 + 1 + 3 * k + 4 * k + k
            for e, status in enumerate(statuses):
                rows = np.asarray(self._rows[e], dtype=np.float32).reshape(-1, width)
                o = 4
                end = self._end_step.get(e)
                np.savez_compressed(
                    self.dir / f"ep{first_episode + e:05d}.npz",
                    t=np.asarray(self._ts[e], dtype=np.float32),
                    ee=rows[:, 0:3],
                    width=rows[:, 3],
                    obj_pos=rows[:, o : o + 3 * k].reshape(-1, k, 3),
                    obj_quat=rows[:, o + 3 * k : o + 7 * k].reshape(-1, k, 4),
                    in_box=rows[:, o + 7 * k : o + 8 * k] > 0.5,
                    status=np.asarray(status),
                    end_t=np.float32(end * self.dt if end is not None else math.nan),
                )
        except Exception as exc:  # noqa: BLE001
            self._disable(exc)
