# SEALED, do not run before the models are chosen. One step over the edge: 16 groups of 3 layouts. A copy of eval/toy_blocks_collection_eval.py (eval/ stays read-only).
# The sealed twin of my_eval/toy_blocks_collection_eval_edge48.py, drawn before the training of round 6 (make_sealed.py). It is run once per model,
# after the model, the step count and the comparison are fixed, and it decides nothing. I, N, F, L and H mean the same as in Edge48.
# Changed: the start positions come from the list below instead of random numbers (episode k gets row k, also after an auto-reset),
# all layouts of a group share light and wording, and the gym id is our own. Start rotations and heights, the success check and the
# 60 s limit are those of the eval file. Run it with 48 episodes and --seed=6402.
# List file toy_blocks_sealed_e.json, SHA-256 445592caba403840d3f39c5443bd455b5b0d58c84eb8f6354c00b00fc0923121.
import contextlib
import math

import gymnasium as gym
import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import AssetBaseCfg, RigidObject, RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim.schemas import MassPropertiesCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse
from isaaclab.utils.seed import configure_seed

from leisaac.utils.domain_randomization import domain_randomization
from leisaac.utils.general_assets import parse_usd_and_create_subassets
from simulator import ASSETS_ROOT
from simulator.assets.scenes.living_room import LIVING_ROOM_CFG, LIVING_ROOM_USD_PATH
from simulator.utils.domain_randomization import (
    choose_object_reference_forms,
    choose_object_references,
    randomize_light,
    randomize_light_conditions,
)
from simulator.tasks.template.single_arm_franka_cfg import (
    SingleArmFrankaObservationsCfg,
    SingleArmFrankaTaskEnvCfg,
    SingleArmFrankaTaskSceneCfg,
    SingleArmFrankaTerminationsCfg,
)

LIVING_OBJECTS_ROOT = ASSETS_ROOT / "scenes" / "living_room" / "objects"

TABLE_USD = str(ASSETS_ROOT / "scenes" / "table_0000" / "table_0000.usd")
TABLE_WORLD_POS: tuple[float, float, float] = (3.3, 1.1, 0.183)


configure_seed(42)

BLOCKS = ("green_block", "blue_block", "red_block")
SUITE = 4  # keeps the light and wording of the lists apart
# Episode k of a rollout is row k. (case, group, bridge x, y, cylinder x, y, triangle x, y), env frame, metres.
CASES = [
    ("L1S-I", 1, 3.5420, 0.7500, 3.4050, 0.9130, 3.3980, 0.7620),
    ("L1S-N", 1, 3.5420, 0.7100, 3.4050, 0.9130, 3.3980, 0.7620),
    ("L1S-F", 1, 3.5420, 0.6700, 3.4050, 0.9130, 3.3980, 0.7620),
    ("L2S-N", 2, 3.4900, 0.7100, 3.3260, 0.8410, 3.3390, 0.6610),
    ("L2S-F", 2, 3.4900, 0.6700, 3.3260, 0.8410, 3.3390, 0.6610),
    ("L2S-I", 2, 3.4900, 0.7500, 3.3260, 0.8410, 3.3390, 0.6610),
    ("L3S-F", 3, 3.5110, 0.6700, 3.3820, 0.8950, 3.3350, 0.6660),
    ("L3S-I", 3, 3.5110, 0.7500, 3.3820, 0.8950, 3.3350, 0.6660),
    ("L3S-N", 3, 3.5110, 0.7100, 3.3820, 0.8950, 3.3350, 0.6660),
    ("L4S-I", 4, 3.5230, 0.7500, 3.3350, 0.9010, 3.3650, 0.7550),
    ("L4S-N", 4, 3.5230, 0.7100, 3.3350, 0.9010, 3.3650, 0.7550),
    ("L4S-F", 4, 3.5230, 0.6700, 3.3350, 0.9010, 3.3650, 0.7550),
    ("L5S-N", 5, 3.5370, 0.7100, 3.3910, 0.8730, 3.3010, 0.7710),
    ("L5S-F", 5, 3.5370, 0.6700, 3.3910, 0.8730, 3.3010, 0.7710),
    ("L5S-I", 5, 3.5370, 0.7500, 3.3910, 0.8730, 3.3010, 0.7710),
    ("L6S-F", 6, 3.4820, 0.6700, 3.3160, 0.8780, 3.3590, 0.7550),
    ("L6S-I", 6, 3.4820, 0.7500, 3.3160, 0.8780, 3.3590, 0.7550),
    ("L6S-N", 6, 3.4820, 0.7100, 3.3160, 0.8780, 3.3590, 0.7550),
    ("L7S-I", 7, 3.4820, 0.7500, 3.2540, 0.9090, 3.3680, 0.7930),
    ("L7S-N", 7, 3.4820, 0.7100, 3.2540, 0.9090, 3.3680, 0.7930),
    ("L7S-F", 7, 3.4820, 0.6700, 3.2540, 0.9090, 3.3680, 0.7930),
    ("L8S-N", 8, 3.4830, 0.7100, 3.2430, 0.9120, 3.3240, 0.7970),
    ("L8S-F", 8, 3.4830, 0.6700, 3.2430, 0.9120, 3.3240, 0.7970),
    ("L8S-I", 8, 3.4830, 0.7500, 3.2430, 0.9120, 3.3240, 0.7970),
    ("H1S-F", 9, 3.5090, 0.9900, 3.2960, 0.8920, 3.4830, 0.7000),
    ("H1S-I", 9, 3.5090, 0.9100, 3.2960, 0.8920, 3.4830, 0.7000),
    ("H1S-N", 9, 3.5090, 0.9500, 3.2960, 0.8920, 3.4830, 0.7000),
    ("H2S-I", 10, 3.5180, 0.9100, 3.3220, 0.7890, 3.3950, 0.6950),
    ("H2S-N", 10, 3.5180, 0.9500, 3.3220, 0.7890, 3.3950, 0.6950),
    ("H2S-F", 10, 3.5180, 0.9900, 3.3220, 0.7890, 3.3950, 0.6950),
    ("H3S-N", 11, 3.4760, 0.9500, 3.3490, 0.7920, 3.4720, 0.7560),
    ("H3S-F", 11, 3.4760, 0.9900, 3.3490, 0.7920, 3.4720, 0.7560),
    ("H3S-I", 11, 3.4760, 0.9100, 3.3490, 0.7920, 3.4720, 0.7560),
    ("H4S-F", 12, 3.3910, 0.9900, 3.2450, 0.8840, 3.3460, 0.7340),
    ("H4S-I", 12, 3.3910, 0.9100, 3.2450, 0.8840, 3.3460, 0.7340),
    ("H4S-N", 12, 3.3910, 0.9500, 3.2450, 0.8840, 3.3460, 0.7340),
    ("H5S-I", 13, 3.4770, 0.9100, 3.2830, 0.7890, 3.4650, 0.6650),
    ("H5S-N", 13, 3.4770, 0.9500, 3.2830, 0.7890, 3.4650, 0.6650),
    ("H5S-F", 13, 3.4770, 0.9900, 3.2830, 0.7890, 3.4650, 0.6650),
    ("H6S-N", 14, 3.4750, 0.9500, 3.2860, 0.7790, 3.4340, 0.7370),
    ("H6S-F", 14, 3.4750, 0.9900, 3.2860, 0.7790, 3.4340, 0.7370),
    ("H6S-I", 14, 3.4750, 0.9100, 3.2860, 0.7790, 3.4340, 0.7370),
    ("H7S-F", 15, 3.4540, 0.9900, 3.2570, 0.8650, 3.3660, 0.6920),
    ("H7S-I", 15, 3.4540, 0.9100, 3.2570, 0.8650, 3.3660, 0.6920),
    ("H7S-N", 15, 3.4540, 0.9500, 3.2570, 0.8650, 3.3660, 0.6920),
    ("H8S-I", 16, 3.5340, 0.9100, 3.3230, 0.8200, 3.4150, 0.7170),
    ("H8S-N", 16, 3.5340, 0.9500, 3.3230, 0.8200, 3.4150, 0.7170),
    ("H8S-F", 16, 3.5340, 0.9900, 3.3230, 0.8200, 3.4150, 0.7170),
]


def place_blocks_from_list(env, env_ids: torch.Tensor):
    """Reset event: episode k starts with the layout of row k. The same row again after an auto-reset.

    ``scripts/rollout.py`` gives the counted episode ids. Without them (``sm_check.py``) the rows are dealt in order.
    """
    ids = getattr(env, "_rollout_episode_ids", None)
    if ids is None:
        ids, start = {}, getattr(env, "_list_next", 0)
        ids.update((env_id, start + k) for k, env_id in enumerate(env_ids.tolist()))
        env._list_next = start + len(ids)
    rows = [CASES[ids[env_id] % len(CASES)] for env_id in env_ids.tolist()]
    for index, name in enumerate(BLOCKS):
        asset = env.scene[name]
        pose = asset.data.default_root_state[env_ids, :7].clone()
        pose[:, :2] = torch.tensor([row[2 + 2 * index : 4 + 2 * index] for row in rows], device=env.device)
        pose[:, :3] += env.scene.env_origins[env_ids]
        asset.write_root_pose_to_sim(pose, env_ids=env_ids)
        asset.write_root_velocity_to_sim(torch.zeros(len(env_ids), 6, device=env.device), env_ids=env_ids)


@contextlib.contextmanager
def group_ids(env):
    """Draw with the number of the group instead of the episode: all layouts of a group get the same light and wording."""
    ids = getattr(env, "_rollout_episode_ids", None)
    if ids is not None:
        env._rollout_episode_ids = [1000 * SUITE + CASES[episode % len(CASES)][1] for episode in ids]
    try:
        yield
    finally:
        if ids is not None:
            env._rollout_episode_ids = ids


class light_of_the_group(randomize_light):
    def __call__(
        self,
        env,
        env_ids,
        intensity_range,
        color_variation,
        textures,
        color_temperature_range=None,
        asset_cfg=SceneEntityCfg("light"),
    ):
        with group_ids(env):
            super().__call__(
                env, env_ids, intensity_range, color_variation, textures, color_temperature_range, asset_cfg
            )


class wording_of_the_group(choose_object_references):
    def __call__(self, env, env_ids, weights):
        with group_ids(env):
            super().__call__(env, env_ids, weights)


def with_function(term: EventTerm, func) -> EventTerm:
    term.func = func
    return term


@configclass
class ToyBlocksCollectionEvalSceneCfg(SingleArmFrankaTaskSceneCfg):
    scene: AssetBaseCfg = LIVING_ROOM_CFG.replace(prim_path="{ENV_REGEX_NS}/Scene")
    # RectLight baked into nycu_light_collider_wooden.usd (/root/RectLight); wrap the existing prim.
    rect_light: AssetBaseCfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Scene/RectLight")

    table: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Scene/table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=TABLE_WORLD_POS),
        spawn=sim_utils.UsdFileCfg(usd_path=TABLE_USD),
    )

    green_block: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Scene/green_block",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(LIVING_OBJECTS_ROOT / "Bridge" / "Bridge.usd"),
            mass_props=MassPropertiesCfg(mass=0.1),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(3.45, 0.82, 0.45),
            rot=(0.707, 0.0, 0.0, 0.707),
        ),
    )

    blue_block: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Scene/blue_block",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(LIVING_OBJECTS_ROOT / "Cylinder" / "Cylinder.usd"),
            mass_props=MassPropertiesCfg(mass=0.1),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(3.33, 0.82, 0.45),
            rot=(0.707, 0.0, 0.0, 0.707),
        ),
    )

    red_block: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Scene/red_block",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(LIVING_OBJECTS_ROOT / "Triangle" / "Triangle.usd"),
            mass_props=MassPropertiesCfg(mass=0.1),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(3.39, 0.72, 0.45),
            rot=(0.26788, -0.2733, 0.65215, 0.65441),
        ),
    )

    storage_box: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Scene/storage_box",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(3.0, 0.8, 0.36348),
            rot=(0.707, 0.0, 0.0, 0.707),
        ),
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(LIVING_OBJECTS_ROOT / "Storage_Box" / "storage_box.usd"),
            mass_props=MassPropertiesCfg(mass=0.1),
        ),
    )


# Success when all three blocks lie within (x,y,z)_range of storage_box, in the box frame.
def toys_in_box(
    env,
    green_block_cfg: SceneEntityCfg,
    blue_block_cfg: SceneEntityCfg,
    red_block_cfg: SceneEntityCfg,
    storage_box_cfg: SceneEntityCfg,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float],
) -> torch.Tensor:
    """Success: every block root within (x, y, z)_range of the storage box root, in the box's own frame.

    The block offset from the box root is rotated into the box frame, so the ranges follow the box
    when it is rotated (for example yawed by 90 degrees).
    """
    storage_box: RigidObject = env.scene[storage_box_cfg.name]
    box_pos = storage_box.data.root_pos_w
    box_quat = storage_box.data.root_quat_w

    done = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    for block_cfg in (green_block_cfg, blue_block_cfg, red_block_cfg):
        block: RigidObject = env.scene[block_cfg.name]
        offset = quat_apply_inverse(box_quat, block.data.root_pos_w - box_pos)
        for axis, (low, high) in enumerate((x_range, y_range, z_range)):
            done = torch.logical_and(done, offset[:, axis] > low)
            done = torch.logical_and(done, offset[:, axis] < high)

    return done


@configclass
class EvalTerminationsCfg(SingleArmFrankaTerminationsCfg):
    success = DoneTerm(
        func=toys_in_box,
        params={
            "green_block_cfg": SceneEntityCfg("green_block"),
            "blue_block_cfg": SceneEntityCfg("blue_block"),
            "red_block_cfg": SceneEntityCfg("red_block"),
            "storage_box_cfg": SceneEntityCfg("storage_box"),
            # Ranges in the storage box's own frame. Footprint relative to its root (measured: x -0.1525..0.1432,
            # y -0.1059..0.1032, i.e. 0.296 m x 0.209 m), shrunk by 1 cm on every side so a block must be
            # inside the walls. z: above the box root (box bottom) and below it + 11 cm (box is 0.109 m tall).
            "x_range": (-0.1425, 0.1332),
            "y_range": (-0.0959, 0.0932),
            "z_range": (0.0, 0.11),
        },
    )


@configclass
class ToyBlocksCollectionEvalEnvCfg(SingleArmFrankaTaskEnvCfg):
    scene: ToyBlocksCollectionEvalSceneCfg = ToyBlocksCollectionEvalSceneCfg(env_spacing=15.0)  # kitchen is 12.1 m x 7.0 m; envs must not overlap
    observations: SingleArmFrankaObservationsCfg = SingleArmFrankaObservationsCfg()
    terminations: EvalTerminationsCfg = EvalTerminationsCfg()
    task_description: str = "pick up the bridge, the cylinder and the triangle and place them into the storage box."  # set from the template
    tracked_object_names: list[str] = ["green_block", "blue_block", "red_block"]
    fixed_object_names: list[str] = ["storage_box"]
    recorded_light_names: list[str] = ["rect_light"]
    # Object Properties axis (STAR-Gen S-PROP): phrases as in the task configuration; evaluation uses
    # the name form and the color form equally often. The objects never change.
    object_references: dict[str, dict[str, str]] = {
        "green_block": {"name": "bridge", "color": "green object"},
        "blue_block": {"name": "cylinder", "color": "blue object"},
        "red_block": {"name": "triangle", "color": "red object"},
    }
    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}
    task_description_template: str = "pick up the {green_block}, the {blue_block} and the {red_block} and place them into the storage box."

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 60  # graded episode length for this task

        self.viewer.eye = (0.8, 0.87, 0.67)
        self.viewer.lookat = (0.4, -1.3, -0.2)
        self.dynamic_reset_gripper_effort_limit = False

        self.scene.robot.init_state.pos = (3.3, 0.35, 0.28)
        self.scene.robot.init_state.rot = (0.707, 0.0, 0.0, 0.707)

        self.scene.front.offset.pos = (3.3, 2.55, 1.1)
        self.scene.front.offset.rot = (0.0, 0.0, -0.58292, -0.81253)
        self.scene.front.offset.convention = "opengl"
        self.scene.front.spawn.focal_length = 55

        self.scene.robot.init_state.joint_pos = {
            "panda_joint1": 0.0,
            "panda_joint2": -math.pi / 4.0,
            "panda_joint3": 0.0,
            "panda_joint4": -3.0 * math.pi / 4.0,
            "panda_joint5": 0.0,
            "panda_joint6": math.pi / 2.0,
            "panda_joint7": math.pi / 4.0,
            "panda_finger_joint1": 0.04,
            "panda_finger_joint2": 0.04,
        }

        parse_usd_and_create_subassets(LIVING_ROOM_USD_PATH, self)

        domain_randomization(
            self,
            random_options=[
                EventTerm(func=place_blocks_from_list, mode="reset"),
                with_function(
                    randomize_light_conditions(
                        "rect_light",
                        intensity_range=(2500.0, 8000.0),
                        color_variation=0.0,
                        textures=[],
                        color_temperature_range=(3000.0, 6500.0),
                    ),
                    light_of_the_group,
                ),
                with_function(choose_object_reference_forms(self.reference_weights), wording_of_the_group),
            ],
        )


TASK_ID = "Mine-ToyBlocksCollection-EvalSealedE-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ToyBlocksCollectionEvalEnvCfg"},
)
