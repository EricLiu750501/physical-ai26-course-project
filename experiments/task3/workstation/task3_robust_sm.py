"""Robust scripted collector for Task 3 (iteration 1 of the feedback loop).

Rollouts of the baseline ACT policy failed mostly at the first grasp: the closed loop drifted ~1 cm off
the demonstrated path, the policy descended before it was aligned, missed, and never recovered, because
the baseline demonstrations never leave the nominal path. This state machine keeps the course state
machine's targets, offsets and IK step, and changes how demonstrations are produced:

* Per-env timelines, so one env can repeat a grasp while the others continue.
* DART-style perturbations: a slowly varying Cartesian offset is added to the *executed* target only.
  The recorded action (``action_manager.action``) is always the clean action computed from the actual
  state, so the labels show how to return to the path from perturbed states.
* Alignment-gated descent: during the approach the descent slows when the hand is more than 3 mm off the
  grasp point in xy and stops beyond 8 mm; the label then holds height and corrects xy first.
* State-based grasp timing: the approach ends when the hand has touched down (stopped descending) within 1 cm
  of the grasp point (>= 60 steps, <= 200 steps), instead of after a fixed 100 steps, so the gripper is not
  closed above or beside the block by the clock.
* Grasp check and retry: after closing, an empty gripper (finger opening < 1.5 cm) or a block that did
  not rise during the lift sends the env back up (gripper open) to approach again, up to MAX_RETRIES.
* Induced misses: on some first attempts the executed grasp point is shifted 3 cm (labels stay clean),
  so the data contains misses followed by recoveries.
* Phase-duration jitter for the long hover / carry phases, so time alone does not predict the next phase.
* Optional: do not write joint damping 10 each step (the rollout uses the robot's default damping).
* (v6) Episodes are saved only if they also pass the official success term (blocks inside the shrunk box footprint).

Settings come from environment variables (see RobustConfig); every round is logged to TASK3_SM_LOG.
"""

from __future__ import annotations

import json
import math
import os

import torch
from isaaclab.utils.math import quat_apply_inverse, quat_from_euler_xyz

from simulator.datagen.state_machine import toy_blocks_collection as base

OBJECTS = base._OBJECT_NAMES
# x, y, z ranges of the official success term, in the storage box frame (eval/toy_blocks_collection_eval.py).
OFFICIAL_RANGES = ((-0.1425, 0.1332), (-0.0959, 0.0932), (0.0, 0.11))
HOVER, APPROACH, GRASP, LIFT, MOVE, LOWER, RELEASE, RETRY = range(8)
PHASE_NAMES = ("hover", "approach", "grasp", "lift", "move", "lower", "release", "retry")
BASE_DURATIONS = (*base._PHASE_DURATIONS_PER_OBJECT, 60)
CLOSED_PHASES = (GRASP, LIFT, MOVE, LOWER)


def _env(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


class RobustConfig:
    def __init__(self) -> None:
        self.noise_xy = _env("TASK3_SM_NOISE_XY", 0.010)  # stationary std of the executed xy offset (m)
        self.noise_z = _env("TASK3_SM_NOISE_Z", 0.005)
        self.noise_tau = _env("TASK3_SM_NOISE_TAU", 40.0)  # correlation time (steps)
        self.noise_prob = _env("TASK3_SM_NOISE_PROB", 0.8)  # fraction of episodes with perturbations
        self.miss_prob = _env("TASK3_SM_MISS_PROB", 0.2)  # per object, first attempt
        self.miss_offset = _env("TASK3_SM_MISS_OFFSET", 0.03)
        self.max_retries = int(_env("TASK3_SM_MAX_RETRIES", 2))
        # Full descent speed below gate_start xy error, none above gate_stop. Pilot v3 (15/30 mm) touched down up to
        # 2 cm off; v2 (3/8 mm) touched down ~7 mm off with almost no natural misses.
        self.gate_start = _env("TASK3_SM_GATE_START", 0.003)
        self.gate_stop = _env("TASK3_SM_GATE_STOP", 0.008)
        self.jitter = _env("TASK3_SM_DURATION_JITTER", 0.2)
        self.damping10 = os.environ.get("TASK3_SM_DAMPING", "eval") == "10"
        self.step_cap = int(_env("TASK3_SM_STEP_CAP", 3300))  # < 3600 steps (60 s rollout timeout)
        # Approach ends when the hand has stopped descending (the course's approach target lies ~8 cm below what the
        # hand can reach: the fingertips meet the table first) and is within reach_xy of its executed target, after
        # at least approach_min steps (perturbations have decayed by then) and at most approach_max steps.
        self.approach_min = int(_env("TASK3_SM_APPROACH_MIN", 60))
        self.approach_max = int(_env("TASK3_SM_APPROACH_MAX", 200))
        self.reach_xy = _env("TASK3_SM_REACH_XY", 0.010)
        self.stall_window = int(_env("TASK3_SM_STALL_WINDOW", 10))
        self.stall_dz = _env("TASK3_SM_STALL_DZ", 0.002)
        # Touch-down leaves the hand 6-10 cm above the approach target (v4 log); a hand held higher by the alignment
        # gate is not touched down (v4 once closed 24 cm up during an induced miss).
        self.bottom_z = _env("TASK3_SM_BOTTOM_Z", 0.12)
        # v6: an episode is saved only if it also passes the official success term (eval/toy_blocks_collection_eval.py
        # toys_in_box), evaluated against the box's actual pose: the box is a 0.1 kg dynamic body that the arm and
        # the blocks push and turn during placement, so a check against its initial pose is not the official one.
        # The round log also records how far each box moved (box_shift_mm, box_yaw_deg).
        self.official_check = os.environ.get("TASK3_SM_OFFICIAL_CHECK", "1") == "1"
        self.version = 6
        self.empty_opening = _env("TASK3_SM_EMPTY_OPENING", 0.015)
        self.lift_min = _env("TASK3_SM_LIFT_MIN", 0.08)
        self.log_path = os.environ.get("TASK3_SM_LOG")

    def as_dict(self) -> dict:
        return {k: v for k, v in vars(self).items()}


class RobustToyBlocksStateMachine(base.ToyBlocksCollectionStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.cfg = RobustConfig()
        self._env_ref = None
        self.exec_arm: torch.Tensor | None = None
        self.exec_gripper: torch.Tensor | None = None
        self._round = -1
        self._round_steps = 0
        self._events: list[dict] = []
        self.box_start = None

    # ------------------------------------------------------------------ setup
    def setup(self, env) -> None:
        super().setup(env)
        self._env_ref = env
        dev = env.device

        def per_object(table):
            return torch.tensor([table[o] for o in OBJECTS], device=dev, dtype=torch.float32)

        self._yaw_off = per_object(base._GRASP_YAW_OFFSET_PER_OBJECT)
        self._retreat = per_object(base._GRASP_RETREAT_PER_OBJECT)
        self._z_close = per_object(base._GRASP_Z_AT_CLOSE_PER_OBJECT)
        self._grasp_xy = per_object(base._GRASP_XY_OFFSET_PER_OBJECT)
        self._drop_xy = per_object(base._DROP_XY_OFFSET_PER_OBJECT)
        robot = env.scene["robot"]
        names = list(robot.data.joint_names)
        self._finger_ids = [names.index("panda_finger_joint1"), names.index("panda_finger_joint2")]

        term = env.action_manager.get_term("arm_action")
        process = term.process_actions

        def process_actions(actions):
            # Execute the perturbed arm targets; action_manager.action (what the recorder stores) keeps the clean ones.
            if self.exec_arm is not None:
                actions = self.exec_arm
                self.exec_arm = None
            process(actions)

        term.process_actions = process_actions

        gripper_term = env.action_manager.get_term("gripper_action")
        gripper_process = gripper_term.process_actions

        def process_gripper(actions):
            # Induced misses close the gripper while the recorded label keeps it open (the expert would not close there).
            if self.exec_gripper is not None:
                actions = self.exec_gripper
                self.exec_gripper = None
            gripper_process(actions)

        gripper_term.process_actions = process_gripper
        if self.cfg.log_path:
            self._write({"type": "config", **self.cfg.as_dict()})

    # ------------------------------------------------------------------ episode bookkeeping
    def reset(self) -> None:
        super().reset()
        env = self._env_ref
        if env is None:
            return
        n, dev = env.num_envs, env.device
        self._round += 1
        self._round_steps = 0
        self._events = []
        self.box_start = None  # box pose at the round's first action (after the env reset)
        self.obj = torch.zeros(n, dtype=torch.long, device=dev)
        self.phase = torch.zeros(n, dtype=torch.long, device=dev)
        self.step = torch.zeros(n, dtype=torch.long, device=dev)
        self.done = torch.zeros(n, dtype=torch.bool, device=dev)
        self.attempts = torch.zeros(n, dtype=torch.long, device=dev)
        self.need_init = torch.ones(n, dtype=torch.bool, device=dev)
        self.initial_ee = torch.zeros(n, 3, device=dev)
        self.yaw = torch.zeros(n, device=dev)
        self.miss = torch.zeros(n, 2, device=dev)
        self.start_z = torch.zeros(n, device=dev)
        self.eps = torch.zeros(n, 3, device=dev)
        perturbed = torch.rand(n, device=dev) < self.cfg.noise_prob
        self.noise_scale = perturbed * torch.empty(n, device=dev).uniform_(0.5, 1.5)
        self.durations = torch.tensor(BASE_DURATIONS, device=dev).repeat(n, 1)
        self.durations[:, APPROACH] = self.cfg.approach_max
        self._jitter_durations(torch.ones(n, dtype=torch.bool, device=dev))
        self.exec_approach = torch.zeros(n, 3, device=dev)
        self.clean_approach = torch.zeros(n, 3, device=dev)
        self.z_hist = torch.zeros(n, self.cfg.stall_window, device=dev)
        self.stats = {
            "round": self._round,
            "noise_scale": self.noise_scale.tolist(),
            "induced_miss": [[False] * len(OBJECTS) for _ in range(n)],
            "retries": [[0] * len(OBJECTS) for _ in range(n)],
            "finish_step": [None] * n,
        }

    def _jitter_durations(self, mask: torch.Tensor) -> None:
        j = self.cfg.jitter
        for phase in (HOVER, MOVE):
            scale = torch.empty(int(mask.sum()), device=mask.device).uniform_(1.0 - j, 1.0 + j)
            self.durations[mask, phase] = torch.round(BASE_DURATIONS[phase] * scale).long()

    def _write(self, record: dict) -> None:
        with open(self.cfg.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    @staticmethod
    def official_in_box(env) -> torch.Tensor:
        """Copy of the official success term (eval/toy_blocks_collection_eval.py ``toys_in_box``): every block root
        inside the storage box footprint shrunk by 1 cm, 0-11 cm above the box root, in the box frame."""
        box = env.scene[base._STORAGE_BOX_NAME]
        ok = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        for name in OBJECTS:
            offset = quat_apply_inverse(box.data.root_quat_w, env.scene[name].data.root_pos_w - box.data.root_pos_w)
            for axis, (low, high) in enumerate(OFFICIAL_RANGES):
                ok &= (offset[:, axis] > low) & (offset[:, axis] < high)
        return ok

    def success_mask(self, env) -> torch.Tensor:
        sm_mask = super().success_mask(env)
        official = self.official_in_box(env)
        mask = sm_mask & official if self.cfg.official_check else sm_mask
        if self.cfg.log_path:
            shift = yaw = [None] * env.num_envs
            try:  # diagnostics only: never let them change which episodes are saved
                box = env.scene[base._STORAGE_BOX_NAME].data
                if self.box_start is not None:
                    shift = (torch.linalg.norm(box.root_pos_w[:, :2] - self.box_start[0][:, :2], dim=-1) * 1000).round().tolist()
                    dyaw = base._yaw_from_quat_wxyz(box.root_quat_w) - base._yaw_from_quat_wxyz(self.box_start[1])
                    yaw = torch.rad2deg(torch.atan2(torch.sin(dyaw), torch.cos(dyaw))).round().tolist()
            except Exception as error:  # noqa: BLE001
                shift = yaw = [f"error: {error}"] * env.num_envs
            self._write({"type": "round", **self.stats, "round_steps": self._round_steps,
                         "done": self.done.tolist(), "sm_success": sm_mask.tolist(), "official": official.tolist(),
                         "success": mask.tolist(), "box_shift_mm": shift, "box_yaw_deg": yaw, "events": self._events})
        return mask

    # ------------------------------------------------------------------ action
    def _targets(self, shift, obj_pos, anchor, drop, ee, oi, gate, phases):
        """Target positions for each env's ``phases``; ``shift`` (n,3) moves the reference points (executed path).
        Also returns the (ungated) approach target, used to decide when the approach has arrived."""
        p = obj_pos + shift
        a = anchor + shift
        d = drop + shift
        z = torch.zeros_like(p)
        up = lambda h: z + torch.tensor([0.0, 0.0, h], device=p.device)  # noqa: E731
        hover = p + up(base._HOVER_Z_OFFSET)
        dur = self.durations[:, HOVER].float()
        alpha = torch.clamp(self.step.float() / torch.clamp(dur - 1.0, min=1.0), max=1.0)[:, None]
        blend = (self.obj == 0) & (self.attempts == 0)
        hover = torch.where(blend[:, None], (1.0 - alpha) * self.initial_ee + alpha * hover, hover)
        approach = a + up(base._GRASP_Z_OFFSET)
        arrival = approach.clone()
        if gate:
            err = torch.linalg.norm(ee[:, :2] - a[:, :2], dim=-1)
            speed = torch.clamp(1.0 - (err - self.cfg.gate_start) / (self.cfg.gate_stop - self.cfg.gate_start), 0.0, 1.0)
            approach[:, 2] = ee[:, 2] + speed * (approach[:, 2] - ee[:, 2])
        grasp = a.clone()
        grasp[:, 2] += self._z_close[oi]
        table = {
            HOVER: hover, APPROACH: approach, GRASP: grasp, LIFT: p + up(base._LIFT_Z_OFFSET),
            MOVE: d + up(base._LIFT_Z_OFFSET), LOWER: d + up(base._RELEASE_Z_OFFSET),
            RELEASE: d + up(base._LIFT_Z_OFFSET), RETRY: a + up(0.12),
        }
        target = ee.clone()
        for phase, value in table.items():
            target = torch.where((phases == phase)[:, None], value, target)
        return target, arrival

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene["robot"]
        if self.cfg.damping10:
            robot.write_joint_damping_to_sim(damping=10.0)
        n, dev = env.num_envs, env.device
        rows = torch.arange(n, device=dev)
        oi = self.obj.clamp(max=len(OBJECTS) - 1)
        positions = torch.stack([env.scene[o].data.root_pos_w for o in OBJECTS], dim=1)
        quats = torch.stack([env.scene[o].data.root_quat_w for o in OBJECTS], dim=1)
        obj_pos, obj_quat = positions[rows, oi], quats[rows, oi]
        ee = self._ee_pos_w(robot).clone()
        if self.box_start is None:
            box = env.scene[base._STORAGE_BOX_NAME].data
            self.box_start = (box.root_pos_w.clone(), box.root_quat_w.clone())

        start = self.need_init & ~self.done
        if bool(start.any()):
            # New object: remember the start pose (first-object hover blends from it), sample the grasp yaw jitter
            # exactly like the course state machine, and decide whether this first attempt is pushed off.
            self.initial_ee[start] = ee[start]
            yaw = base._yaw_from_quat_wxyz(obj_quat) + self._yaw_off[oi]
            yaw = yaw + torch.empty(n, device=dev).uniform_(*base._GRIPPER_DOWN_YAW_OFFSET_RANGE)
            self.yaw[start] = yaw[start]
            induced = start & (torch.rand(n, device=dev) < self.cfg.miss_prob)
            sign = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
            direction = torch.stack([torch.cos(self.yaw), torch.sin(self.yaw)], dim=-1)  # EE local x: across the finger gap
            self.miss[start] = 0.0
            self.miss[induced] = (sign[:, None] * self.cfg.miss_offset * direction)[induced]
            for e in induced.nonzero().flatten().tolist():
                self.stats["induced_miss"][e][int(oi[e])] = True
            self.need_init[start] = False

        root = robot.data.root_pos_w
        away = obj_pos[:, :2] - root[:, :2]
        away = away / torch.linalg.norm(away, dim=-1, keepdim=True).clamp_min(1e-6)
        anchor = obj_pos.clone()
        anchor[:, :2] -= self._retreat[oi][:, None] * away
        anchor[:, :2] += self._grasp_xy[oi]
        drop = env.scene[base._STORAGE_BOX_NAME].data.root_pos_w.clone()
        drop[:, :2] += self._drop_xy[oi]

        # Executed offset: DART noise (Ornstein-Uhlenbeck, scheduled by phase) plus the induced miss.
        tau = self.cfg.noise_tau
        sigma = torch.tensor([self.cfg.noise_xy, self.cfg.noise_xy, self.cfg.noise_z], device=dev)
        self.eps += -self.eps / tau + math.sqrt(2.0 / tau) * sigma * torch.randn(n, 3, device=dev)
        s = self.step.float()
        schedule = torch.zeros(n, device=dev)
        schedule[self.phase == HOVER] = 1.0
        schedule[self.phase == MOVE] = 1.0
        approach = self.phase == APPROACH
        schedule[approach] = torch.clamp(1.0 - s / 60.0, min=0.0)[approach]
        lower = self.phase == LOWER
        schedule[lower] = torch.clamp(1.0 - s / 30.0, min=0.0)[lower]
        schedule[(self.attempts > 0) | self.done] = 0.0
        shift = self.eps * (schedule * self.noise_scale)[:, None]
        miss_on = ((self.phase == APPROACH) | (self.phase == GRASP)) & (self.attempts == 0)
        shift[:, :2] += self.miss * miss_on[:, None]

        roll = torch.full((n,), base._GRIPPER_DOWN_ROLL_W, device=dev)
        pitch = torch.full((n,), base._GRIPPER_DOWN_PITCH_W, device=dev)
        quat = quat_from_euler_xyz(roll, pitch, self.yaw)
        closed = torch.zeros(n, dtype=torch.bool, device=dev)
        for phase in CLOSED_PHASES:
            closed |= self.phase == phase
        closed &= ~self.done
        gripper = torch.full((n, 1), base._GRIPPER_OPEN, device=dev)
        gripper[closed] = base._GRIPPER_CLOSE
        # During an induced miss the executed hand closes at the shifted point; the label is what the expert does in
        # that state: keep the gripper open and keep aligning (approach target, gated).
        induced_grasp = (self.phase == GRASP) & (self.attempts == 0) & (self.miss.abs().sum(dim=-1) > 0)
        label_phase = torch.where(induced_grasp, torch.full_like(self.phase, APPROACH), self.phase)
        label_gripper = gripper.clone()
        label_gripper[induced_grasp] = base._GRIPPER_OPEN

        clean_target, self.clean_approach = self._targets(
            torch.zeros_like(shift), obj_pos, anchor, drop, ee, oi, gate=True, phases=label_phase)
        exec_target, self.exec_approach = self._targets(
            shift, obj_pos, anchor, drop, ee, oi, gate=True, phases=self.phase)
        clean = self._joint_position_franka_action(env, clean_target, quat, label_gripper)
        executed = self._joint_position_franka_action(env, exec_target, quat, gripper)
        hold = self._arm_joint_pos(robot)
        clean[self.done, :7] = hold[self.done]
        executed[self.done, :7] = hold[self.done]
        self.exec_arm = executed[:, :7].clone()
        self.exec_gripper = executed[:, 7:].clone()
        return clean

    # ------------------------------------------------------------------ timeline
    def advance(self) -> None:
        if self._episode_done:
            return
        env = self._env_ref
        self._round_steps += 1
        active = ~self.done
        self.step[active] += 1
        duration = self.durations.gather(1, self.phase[:, None]).squeeze(1)
        finished = active & (self.step >= duration)
        robot = env.scene["robot"]
        ee = self._ee_pos_w(robot)
        err_xy = torch.linalg.norm(ee[:, :2] - self.exec_approach[:, :2], dim=-1)
        err_z = (ee[:, 2] - self.exec_approach[:, 2]).abs()
        self.z_hist = torch.cat([self.z_hist[:, 1:], ee[:, 2:3]], dim=1)
        stalled = (self.z_hist.max(dim=1).values - self.z_hist.min(dim=1).values) < self.cfg.stall_dz
        low = (ee[:, 2] - self.exec_approach[:, 2]) < self.cfg.bottom_z
        arrived = (self.phase == APPROACH) & (self.step >= self.cfg.approach_min) \
            & (err_xy < self.cfg.reach_xy) & stalled & low
        finished |= active & arrived
        if bool(finished.any()):
            opening = robot.data.joint_pos[:, self._finger_ids].sum(dim=-1)
            positions = torch.stack([env.scene[o].data.root_pos_w for o in OBJECTS], dim=1)
            clean_xy = torch.linalg.norm(ee[:, :2] - self.clean_approach[:, :2], dim=-1)
            for e in finished.nonzero().flatten().tolist():
                if int(self.phase[e]) == APPROACH:
                    self.stats.setdefault("approach", []).append({
                        "env": e, "object": OBJECTS[int(self.obj[e])], "attempt": int(self.attempts[e]),
                        "steps": int(self.step[e]), "arrived": bool(arrived[e]),
                        "exec_xy_mm": round(float(err_xy[e]) * 1000, 1), "exec_z_mm": round(float(err_z[e]) * 1000, 1),
                        "clean_xy_mm": round(float(clean_xy[e]) * 1000, 1)})
                self._finish_phase(e, float(opening[e]), positions[e])
        if bool(self.done.all()) or self._round_steps >= self.cfg.step_cap:
            self._episode_done = True

    def _finish_phase(self, e: int, opening: float, positions: torch.Tensor) -> None:
        phase, obj = int(self.phase[e]), int(self.obj[e])
        nxt = phase + 1
        induced = int(self.attempts[e]) == 0 and float(self.miss[e].abs().sum()) > 0
        if phase == APPROACH:
            self.start_z[e] = positions[obj, 2]
        elif phase == GRASP and induced:
            nxt = RETRY  # the label kept the gripper open, so always recover, even if the shifted close caught the block
        elif phase == GRASP and opening < self.cfg.empty_opening and int(self.attempts[e]) < self.cfg.max_retries:
            nxt = RETRY
        elif phase == LIFT and float(positions[obj, 2] - self.start_z[e]) < self.cfg.lift_min \
                and int(self.attempts[e]) < self.cfg.max_retries:
            nxt = RETRY
        elif phase == RELEASE:
            nxt = HOVER
            self.obj[e] += 1
            self.attempts[e] = 0
            self.need_init[e] = True
            mask = torch.zeros_like(self.done)
            mask[e] = True
            self._jitter_durations(mask)
            if int(self.obj[e]) >= len(OBJECTS):
                self.done[e] = True
                self.stats["finish_step"][e] = self._round_steps
        elif phase == RETRY:
            nxt = APPROACH
        if nxt == RETRY:
            self.attempts[e] += 1
            self.stats["retries"][e][obj] += 1
            self._events.append({"env": e, "object": OBJECTS[obj], "after": PHASE_NAMES[phase],
                                 "step": self._round_steps, "opening_m": round(opening, 4)})
        self.phase[e] = nxt
        self.step[e] = 0
