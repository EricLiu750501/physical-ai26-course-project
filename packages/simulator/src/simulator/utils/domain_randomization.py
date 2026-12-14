from __future__ import annotations

import functools
import hashlib
import json
import random
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.assets import NVIDIA_NUCLEUS_DIR

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

DEFAULT_HDR_TEXTURES = [
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Cloudy/abandoned_parking_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Cloudy/evening_road_01_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Cloudy/lakeside_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/autoshop_01_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/carpentry_shop_01_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/hospital_room_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/hotel_room_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/old_bus_depot_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/small_empty_house_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Indoor/surgery_4k.hdr",
    f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Studio/photo_studio_01_4k.hdr",
]


class randomize_light(ManagerTermBase):
    """Randomize a USD light (DomeLight, RectLight, ...) on each reset.

    Normal collection samples come from a private RNG seeded with
    ``env.cfg.seed`` and the asset name. Rollout supplies counted episode ids;
    in that mode each sample is keyed by the seed and counted episode id, and
    auto-resets restore the current value instead of advancing the sequence.
    """

    def __init__(self, cfg: EventTerm, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        asset_name = cfg.params["asset_cfg"].name
        seed = env.cfg.seed if env.cfg.seed is not None else 0
        self._rng = random.Random(f"{seed}:{asset_name}")

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        intensity_range: tuple[float, float],
        color_variation: float,
        textures: list[str],
        color_temperature_range: tuple[float, float] | None = None,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("light"),
    ):
        from .scene_factors import env_prims, is_env_scoped

        ids = list(range(env.num_envs) if env_ids is None else sorted(env_ids.tolist()))
        prims = env_prims(env.scene, asset_cfg.name, ids)
        # A global (non env-scoped) light has a single prim shared by all envs: sample it once.
        if not is_env_scoped(env.scene, asset_cfg.name):
            ids = ids[:1]
            prims = prims[:1]

        stored = getattr(env, "_rollout_light_values", {})
        for env_id, prim in zip(ids, prims):
            episode_id = _rollout_episode_id(env, env_id)
            previous = stored.get((asset_cfg.name, env_id))
            if episode_id is not None and not _is_explicit_rollout_reset(env):
                if previous is not None:
                    intensity, color, enabled, temperature, texture = previous
                    prim.GetAttribute("inputs:intensity").Set(intensity)
                    prim.GetAttribute("inputs:color").Set(color)
                    prim.GetAttribute("inputs:enableColorTemperature").Set(enabled)
                    if enabled:
                        prim.GetAttribute("inputs:colorTemperature").Set(temperature)
                    if texture is not None:
                        prim.GetAttribute("inputs:texture:file").Set(texture)
                continue

            rng = self._rng if episode_id is None else _episode_rng(env, f"light:{asset_cfg.name}", episode_id)
            intensity = rng.uniform(*intensity_range)
            prim.GetAttribute("inputs:intensity").Set(intensity)

            offsets = [rng.uniform(-color_variation, color_variation) for _ in range(3)]
            avg = sum(offsets) / 3
            color = tuple(max(0.0, min(1.0, 0.75 + o - avg)) for o in offsets)
            prim.GetAttribute("inputs:color").Set(color)

            enabled = color_temperature_range is not None
            temperature = None
            if color_temperature_range is not None:
                prim.GetAttribute("inputs:enableColorTemperature").Set(True)
                temperature = rng.uniform(*color_temperature_range)
                prim.GetAttribute("inputs:colorTemperature").Set(temperature)

            texture = None
            if textures:
                texture = rng.choice(textures)
                prim.GetAttribute("inputs:texture:file").Set(texture)
            if episode_id is not None:
                stored[(asset_cfg.name, env_id)] = (intensity, color, enabled, temperature, texture)
        if stored:
            env._rollout_light_values = stored


def randomize_light_conditions(
    name: str = "light",
    intensity_range: tuple[float, float] = (1500.0, 3000.0),
    color_variation: float = 0.4,
    textures: list[str] | None = None,
    color_temperature_range: tuple[float, float] | None = None,
) -> EventTerm:
    return EventTerm(
        func=randomize_light,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(name),
            "intensity_range": intensity_range,
            "color_variation": color_variation,
            "textures": textures if textures is not None else DEFAULT_HDR_TEXTURES,
            "color_temperature_range": color_temperature_range,
        },
    )


class choose_object_references(ManagerTermBase):
    """Pick the episode's reference form on each reset (STAR-Gen S-PROP, Object Properties).

    A form (``"name"``, ``"color"``, ...) says how the task text refers to the objects of
    ``env.cfg.object_references``: by name ("the fork") or by a property ("the pink object"). The
    objects themselves never change. One form per episode, for every object, drawn with ``weights``
    (``env.cfg.reference_weights``) from a private RNG seeded with ``env.cfg.seed``. Rollout
    instead keys the form by the counted episode id, so auto-resets cannot shift later episodes.
    The chosen form is kept in ``env.object_reference_forms[env_id]``, which
    ``SingleArmFrankaTaskEnvCfg.task_text`` reads.
    """

    def __init__(self, cfg: EventTerm, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        from simulator.utils.scene_factors import reference_form_errors

        errors = reference_form_errors(env.cfg.object_references, cfg.params["weights"])
        if errors:
            raise ValueError("; ".join(errors))
        seed = env.cfg.seed if env.cfg.seed is not None else 0
        self._rng = random.Random(f"{seed}:object_references")
        weights = cfg.params["weights"]
        env.object_reference_forms = [max(weights, key=weights.get)] * env.num_envs

    def __call__(self, env: ManagerBasedEnv, env_ids: torch.Tensor | None, weights: dict[str, float]):
        from simulator.utils.scene_factors import pick_reference_form

        ids = list(range(env.num_envs) if env_ids is None else sorted(env_ids.tolist()))
        stored = getattr(env, "_rollout_reference_forms", {})
        for env_id in ids:
            episode_id = _rollout_episode_id(env, env_id)
            if episode_id is not None and not _is_explicit_rollout_reset(env):
                if env_id in stored:
                    env.object_reference_forms[env_id] = stored[env_id]
                continue
            rng = self._rng if episode_id is None else _episode_rng(env, "object_references", episode_id)
            env.object_reference_forms[env_id] = pick_reference_form(rng, weights)
            if episode_id is not None:
                stored[env_id] = env.object_reference_forms[env_id]
        if stored:
            env._rollout_reference_forms = stored


def choose_object_reference_forms(weights: dict[str, float]) -> EventTerm:
    """Reset event: each episode's task text refers to the objects in one form (see ``choose_object_references``)."""
    return EventTerm(func=choose_object_references, mode="reset", params={"weights": weights})


_POSE_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")


def _rollout_episode_id(env, env_id: int) -> int | None:
    """Stable counted-episode id installed by ``scripts/rollout.py``."""
    episode_ids = getattr(env, "_rollout_episode_ids", None)
    return None if episode_ids is None else int(episode_ids[env_id])


def _is_explicit_rollout_reset(env) -> bool:
    return bool(getattr(env, "_rollout_explicit_reset", False))


def _episode_seed(env, factor: str, episode_id: int) -> int:
    base = env.cfg.seed if env.cfg.seed is not None else 0
    payload = f"{base}:{factor}:{episode_id}".encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little") & ((1 << 63) - 1)


def _episode_rng(env, factor: str, episode_id: int) -> random.Random:
    return random.Random(_episode_seed(env, factor, episode_id))


def _episode_torch_sample(env, factor: str, episode_id: int, low, high) -> torch.Tensor:
    generator = torch.Generator(device=env.device)
    generator.manual_seed(_episode_seed(env, factor, episode_id))
    low = torch.as_tensor(low, device=env.device)
    high = torch.as_tensor(high, device=env.device)
    return low + (high - low) * torch.rand((6,), generator=generator, device=env.device)


def reset_objects_apart(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    pose_ranges: dict[str, dict[str, tuple[float, float]]],
    min_distance: float,
    max_retries: int,
):
    """Reset several objects to uniform random poses that keep them apart.

    Each object is offset from its default root pose by a sample from its ``pose_ranges`` entry, like
    ``reset_root_state_uniform``. An env whose objects end up closer than ``min_distance`` (xy distance
    between root positions) is resampled, up to ``max_retries`` times. If it is still too close after
    that, the last sample is used.
    """
    names = list(pose_ranges)
    device = env.device
    num = len(env_ids)
    ranges = {
        name: torch.tensor([pose_ranges[name].get(key, (0.0, 0.0)) for key in _POSE_KEYS], device=device)
        for name in names
    }
    defaults = {name: env.scene[name].data.default_root_state[env_ids].clone() for name in names}
    rollout_ids = [_rollout_episode_id(env, int(env_id)) for env_id in env_ids.tolist()]

    def sample(row_episode_ids, attempt: int = 0) -> dict[str, torch.Tensor]:
        result = {}
        for name in names:
            rows = []
            for episode_id in row_episode_ids:
                if episode_id is None:
                    rows.append(
                        math_utils.sample_uniform(
                            ranges[name][:, 0], ranges[name][:, 1], (1, 6), device=device
                        )[0]
                    )
                else:
                    rows.append(
                        _episode_torch_sample(
                            env,
                            f"object:{name}:attempt:{attempt}",
                            episode_id,
                            ranges[name][:, 0],
                            ranges[name][:, 1],
                        )
                    )
            result[name] = torch.stack(rows)
        return result

    def too_close(offsets: dict[str, torch.Tensor], idx: torch.Tensor) -> torch.Tensor:
        xy = torch.stack([defaults[name][idx, :2] + offsets[name][:, :2] for name in names], dim=1)
        dist = torch.cdist(xy, xy)
        dist = dist + torch.eye(len(names), device=device) * min_distance
        return (dist < min_distance).flatten(1).any(dim=1)

    stored = getattr(env, "_rollout_object_offsets", {})
    if rollout_ids and rollout_ids[0] is not None and not _is_explicit_rollout_reset(env):
        for name in names:
            offsets = stored[name][env_ids]
            asset = env.scene[name]
            root = defaults[name]
            positions = root[:, 0:3] + env.scene.env_origins[env_ids] + offsets[:, 0:3]
            rotations = math_utils.quat_from_euler_xyz(offsets[:, 3], offsets[:, 4], offsets[:, 5])
            orientations = math_utils.quat_mul(root[:, 3:7], rotations)
            asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
            asset.write_root_velocity_to_sim(root[:, 7:13], env_ids=env_ids)
        return

    offsets = sample(rollout_ids)
    redo = torch.nonzero(too_close(offsets, torch.arange(num, device=device))).flatten()
    for attempt in range(1, max_retries + 1):
        if len(redo) == 0:
            break
        selected_episode_ids = [rollout_ids[index] for index in redo.tolist()]
        resampled = sample(selected_episode_ids, attempt)
        for name in names:
            offsets[name][redo] = resampled[name]
        redo = redo[too_close(resampled, redo)]

    for name in names:
        asset = env.scene[name]
        root = defaults[name]
        positions = root[:, 0:3] + env.scene.env_origins[env_ids] + offsets[name][:, 0:3]
        rotations = math_utils.quat_from_euler_xyz(offsets[name][:, 3], offsets[name][:, 4], offsets[name][:, 5])
        orientations = math_utils.quat_mul(root[:, 3:7], rotations)
        asset.write_root_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
        asset.write_root_velocity_to_sim(root[:, 7:13], env_ids=env_ids)
    if rollout_ids and rollout_ids[0] is not None:
        if not stored:
            stored = {name: torch.zeros((env.num_envs, 6), device=device) for name in names}
        for name in names:
            stored[name][env_ids] = offsets[name]
        env._rollout_object_offsets = stored


def randomize_objects_apart(
    pose_ranges: dict[str, dict[str, tuple[float, float]]],
    min_distance: float,
    max_retries: int = 5,
) -> EventTerm:
    """Reset event: uniform random poses for several objects, resampled when two spawn too close.

    Args:
        pose_ranges: Object name -> pose range (keys ``x``, ``y``, ``z``, ``roll``, ``pitch``, ``yaw``), as offsets
            from the object's ``init_state``.
        min_distance: Smallest allowed xy distance (m) between any two of these objects' root positions.
        max_retries: How many times an env with objects too close is resampled.
    """
    return EventTerm(
        func=reset_objects_apart,
        mode="reset",
        params={"pose_ranges": pose_ranges, "min_distance": min_distance, "max_retries": max_retries},
    )


def reset_robot_after_missed_grasp(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    probability: float,
    waypoints: list[list[float]],
    joint_noise: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Put the arm of some envs on the way to the box, with the fingers closed on nothing.

    Recordings draw from the global torch state. A rollout draws from the seed and the counted episode id, like the
    other reset events: every policy starts episode k in the same pose, and an auto-reset puts the same pose back.
    """
    robot = env.scene[asset_cfg.name]
    path = torch.tensor(waypoints, device=env.device)
    if getattr(env, "_rollout_episode_ids", None) is None:
        chosen = env_ids[torch.rand(len(env_ids), device=env.device) < probability]
        if len(chosen) == 0:
            return
        where = torch.rand(len(chosen), device=env.device)
        noise = math_utils.sample_uniform(-joint_noise, joint_noise, (len(chosen), path.shape[1]), device=env.device)
    else:
        picked = []
        for env_id in env_ids.tolist():
            rng = _episode_rng(env, f"missed_grasp:{asset_cfg.name}", _rollout_episode_id(env, env_id))
            if rng.random() < probability:
                picked.append((env_id, rng.random(), [rng.uniform(-joint_noise, joint_noise) for _ in path[0]]))
        if not picked:
            return
        chosen = torch.tensor([row[0] for row in picked], dtype=env_ids.dtype, device=env.device)
        where = torch.tensor([row[1] for row in picked], device=env.device)
        noise = torch.tensor([row[2] for row in picked], device=env.device)
    where = where * (len(path) - 1)
    low = where.floor().long().clamp(max=len(path) - 2)
    share = (where - low).unsqueeze(-1)
    arm = (1.0 - share) * path[low] + share * path[low + 1] + noise

    joint_pos = robot.data.default_joint_pos[chosen].clone()
    arm_ids, _ = robot.find_joints([f"panda_joint{i}" for i in range(1, 8)], preserve_order=True)
    finger_ids, _ = robot.find_joints("panda_finger_joint.*")
    joint_pos[:, arm_ids] = arm
    joint_pos[:, finger_ids] = 0.0
    robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), env_ids=chosen)
    robot.set_joint_position_target(joint_pos, env_ids=chosen)


def start_after_missed_grasp(
    probability: float, waypoints: list[list[float]], joint_noise: float = 0.03
) -> EventTerm:
    """Reset event: start a share of the episodes as if the first grasp had just missed.

    The arm starts on its way from the block to the box with the fingers closed on nothing, while every block
    is still on the table. The state machine then opens the fingers and goes for the first block, so the demo
    shows the retry without showing the miss.

    Args:
        probability: Share of the episodes that start this way; the others keep the default arm pose.
        waypoints: Arm joint positions (7 each, rad) along the carry path. The start pose is drawn uniformly
            along the piecewise linear path through them.
        joint_noise: Uniform noise (rad) added to every arm joint.
    """
    return EventTerm(
        func=reset_robot_after_missed_grasp,
        mode="reset",
        params={"probability": probability, "waypoints": waypoints, "joint_noise": joint_noise},
    )


@functools.lru_cache(maxsize=4)
def _load_missed_grasp_states(path: str) -> dict:
    with open(path) as file:
        return json.load(file)


def reset_to_missed_grasp_state(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    states_file: str,
    joint_noise: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Put the arm and the blocks in the middle of an episode, right after a grasp that closed on nothing.

    A recording gives all envs of one reset a state with the same missed block, because the state machine moves all
    envs through its phases together. In a rollout every counted episode draws its own block and state from the seed,
    like the other reset events, and an auto-reset puts the same state back.
    """
    data = _load_missed_grasp_states(states_file)
    states, device = data["states"], env.device
    robot = env.scene[asset_cfg.name]
    joint_ids, _ = robot.find_joints(data["joints"], preserve_order=True)
    arm = torch.tensor([[float("finger" not in name) for name in data["joints"]]], device=device)

    if getattr(env, "_rollout_episode_ids", None) is None:
        same_block = states[int(torch.randint(len(states), (1,)))]
        rows = [same_block[int(torch.randint(len(same_block), (1,)))] for _ in range(len(env_ids))]
        noise = math_utils.sample_uniform(-joint_noise, joint_noise, (len(env_ids), len(joint_ids)), device=device)
    else:
        rows, noise = [], []
        for env_id in env_ids.tolist():
            rng = _episode_rng(env, "missed_grasp_state", _rollout_episode_id(env, env_id))
            rows.append(rng.choice(rng.choice(states)))
            noise.append([rng.uniform(-joint_noise, joint_noise) for _ in joint_ids])
        noise = torch.tensor(noise, device=device)

    joint_pos = robot.data.default_joint_pos[env_ids].clone()
    joint_pos[:, joint_ids] = torch.tensor([row["joint_pos"] for row in rows], device=device) + noise * arm
    robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), env_ids=env_ids)
    robot.set_joint_position_target(joint_pos, env_ids=env_ids)
    for index, name in enumerate(data["blocks"]):
        pose = torch.tensor([row["block_pose"][index] for row in rows], device=device)
        pose[:, :3] += env.scene.env_origins[env_ids]
        env.scene[name].write_root_pose_to_sim(pose, env_ids=env_ids)
        env.scene[name].write_root_velocity_to_sim(torch.zeros(len(env_ids), 6, device=device), env_ids=env_ids)


def start_from_missed_grasp_states(states_file: str, joint_noise: float = 0.03) -> EventTerm:
    """Reset event: start every episode as if a grasp had just missed, for any of the blocks.

    Unlike ``start_after_missed_grasp`` it also covers the second and third block, with the earlier blocks already in
    the box. It overrides the block poses, so list it after the option that places the blocks. The state machine
    starts with the first block that is not in the box yet.

    Args:
        states_file: JSON file written by ``scripts/datagen/make_retry_states.py``. ``states`` holds one list per
            missed block. A state has the joint positions and the pose of every block in the env frame.
        joint_noise: Uniform noise (rad) added to every arm joint.
    """
    return EventTerm(
        func=reset_to_missed_grasp_state,
        mode="reset",
        params={"states_file": states_file, "joint_noise": joint_noise},
    )
