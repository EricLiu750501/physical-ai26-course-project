# Known places, new combinations: 12 groups of 4 layouts. A copy of eval/toy_blocks_collection_eval.py (eval/ stays read-only).
# Every block stands within 5 mm of a place where a round 5 demo had the same block, but the three places never occurred together.
# Inside a group only two things change: the bridge's x (A -> B, C -> D) and the triangle's y (A -> C, B -> D). A: bridge not left of the
# cylinder in x and triangle not behind it in y, the arrangement of 94 % of the round 5 demos. D: both turned round, in no demo.
# Does the hand follow the bridge when only the bridge moves, and does it stay when only the triangle moves?
# Changed: the start positions come from the list below instead of random numbers (episode k gets row k, also after an auto-reset),
# all layouts of a group share light and wording, and the gym id is our own. Start rotations and heights, the success check and the
# 60 s limit are those of the eval file. Run it with 48 episodes and --seed=6301.
# The lists come from the round 6 spec (toy-blocks-xy-probes.json, SHA-256 96c412ed2866).
# Replaced, because cylinder and triangle overlapped at the start:
#   Probe48 group 6: cylinder [3.408 0.793] -> [3.393 0.76 ] (demo 431), bridge [3.393 0.902] / [3.548 0.902] -> [3.38  0.904] / [3.543 0.904] (demos 412, 160), triangle [3.292 0.721] / [3.292 0.807] -> [3.292 0.694] / [3.292 0.807] (demos 185, 334), moved 8.2 cm in all
#   Probe48 group 11: cylinder [3.398 0.776] -> [3.372 0.782] (demo 461), bridge [3.38  0.886] / [3.494 0.886] -> [3.352 0.893] / [3.54  0.893] (demos 256, 410), triangle [3.292 0.721] / [3.292 0.807] -> [3.481 0.687] / [3.481 0.799] (demos 327, 267), moved 48.6 cm in all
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
SUITE = 1  # keeps the light and wording of the two lists apart
# Episode k of a rollout is row k. (case, group, bridge x, y, cylinder x, y, triangle x, y), env frame, metres.
CASES = [
    ("01A", 1, 3.5108, 0.9157, 3.4098, 0.7542, 3.2976, 0.6796),
    ("01B", 1, 3.3578, 0.9157, 3.4098, 0.7542, 3.2976, 0.6796),
    ("01C", 1, 3.5108, 0.9157, 3.4098, 0.7542, 3.2976, 0.8116),
    ("01D", 1, 3.3578, 0.9157, 3.4098, 0.7542, 3.2976, 0.8116),
    ("02B", 2, 3.3512, 0.8859, 3.3794, 0.7503, 3.4882, 0.6606),
    ("02C", 2, 3.4524, 0.8859, 3.3794, 0.7503, 3.4882, 0.7785),
    ("02D", 2, 3.3512, 0.8859, 3.3794, 0.7503, 3.4882, 0.7785),
    ("02A", 2, 3.4524, 0.8859, 3.3794, 0.7503, 3.4882, 0.6606),
    ("03C", 3, 3.5462, 0.9260, 3.3755, 0.7809, 3.4878, 0.7997),
    ("03D", 3, 3.3605, 0.9260, 3.3755, 0.7809, 3.4878, 0.7997),
    ("03A", 3, 3.5462, 0.9260, 3.3755, 0.7809, 3.4878, 0.7001),
    ("03B", 3, 3.3605, 0.9260, 3.3755, 0.7809, 3.4878, 0.7001),
    ("04D", 4, 3.3852, 0.8544, 3.3994, 0.7388, 3.2917, 0.7953),
    ("04A", 4, 3.5447, 0.8544, 3.3994, 0.7388, 3.2917, 0.6621),
    ("04B", 4, 3.3852, 0.8544, 3.3994, 0.7388, 3.2917, 0.6621),
    ("04C", 4, 3.5447, 0.8544, 3.3994, 0.7388, 3.2917, 0.7953),
    ("05A", 5, 3.5057, 0.9247, 3.3953, 0.7335, 3.4878, 0.6606),
    ("05B", 5, 3.3827, 0.9247, 3.3953, 0.7335, 3.4878, 0.6606),
    ("05C", 5, 3.5057, 0.9247, 3.3953, 0.7335, 3.4878, 0.7997),
    ("05D", 5, 3.3827, 0.9247, 3.3953, 0.7335, 3.4878, 0.7997),
    ("06B", 6, 3.3800, 0.9040, 3.3930, 0.7600, 3.2920, 0.6938),
    ("06C", 6, 3.5432, 0.9040, 3.3930, 0.7600, 3.2920, 0.8070),
    ("06D", 6, 3.3800, 0.9040, 3.3930, 0.7600, 3.2920, 0.8070),
    ("06A", 6, 3.5432, 0.9040, 3.3930, 0.7600, 3.2920, 0.6938),
    ("07C", 7, 3.4629, 0.9260, 3.4126, 0.7874, 3.2916, 0.8070),
    ("07D", 7, 3.3605, 0.9260, 3.4126, 0.7874, 3.2916, 0.8070),
    ("07A", 7, 3.4629, 0.9260, 3.4126, 0.7874, 3.2916, 0.7214),
    ("07B", 7, 3.3605, 0.9260, 3.4126, 0.7874, 3.2916, 0.7214),
    ("08D", 8, 3.3605, 0.9260, 3.3742, 0.7772, 3.4843, 0.7929),
    ("08A", 8, 3.4771, 0.9260, 3.3742, 0.7772, 3.4843, 0.7040),
    ("08B", 8, 3.3605, 0.9260, 3.3742, 0.7772, 3.4843, 0.7040),
    ("08C", 8, 3.4771, 0.9260, 3.3742, 0.7772, 3.4843, 0.7929),
    ("09A", 9, 3.4524, 0.8913, 3.4092, 0.7556, 3.2917, 0.6621),
    ("09B", 9, 3.3517, 0.8913, 3.4092, 0.7556, 3.2917, 0.6621),
    ("09C", 9, 3.4524, 0.8913, 3.4092, 0.7556, 3.2917, 0.7953),
    ("09D", 9, 3.3517, 0.8913, 3.4092, 0.7556, 3.2917, 0.7953),
    ("10B", 10, 3.3512, 0.8859, 3.3769, 0.7672, 3.4843, 0.6606),
    ("10C", 10, 3.5491, 0.8859, 3.3769, 0.7672, 3.4843, 0.7929),
    ("10D", 10, 3.3512, 0.8859, 3.3769, 0.7672, 3.4843, 0.7929),
    ("10A", 10, 3.5491, 0.8859, 3.3769, 0.7672, 3.4843, 0.6606),
    ("11C", 11, 3.5404, 0.8932, 3.3719, 0.7818, 3.4815, 0.7993),
    ("11D", 11, 3.3517, 0.8932, 3.3719, 0.7818, 3.4815, 0.7993),
    ("11A", 11, 3.5404, 0.8932, 3.3719, 0.7818, 3.4815, 0.6866),
    ("11B", 11, 3.3517, 0.8932, 3.3719, 0.7818, 3.4815, 0.6866),
    ("12D", 12, 3.3590, 0.9222, 3.3724, 0.7856, 3.4878, 0.7997),
    ("12A", 12, 3.5087, 0.9222, 3.3724, 0.7856, 3.4878, 0.6606),
    ("12B", 12, 3.3590, 0.9222, 3.3724, 0.7856, 3.4878, 0.6606),
    ("12C", 12, 3.5087, 0.9222, 3.3724, 0.7856, 3.4878, 0.7997),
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


TASK_ID = "Mine-ToyBlocksCollection-EvalProbe48-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ToyBlocksCollectionEvalEnvCfg"},
)
