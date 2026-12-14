# One step over the edge: 16 groups of 3 layouts. A copy of eval/toy_blocks_collection_eval.py (eval/ stays read-only).
# Inside a group only the bridge's y changes, in steps of 4 cm: I is 2 cm inside the area of the round 5 demos (y 0.73-0.93), N 2 cm and
# F 6 cm outside of it. Groups L go towards the arm, groups H away from it. The arrangement of the three blocks stays the same (class A).
# Changed: the start positions come from the list below instead of random numbers (episode k gets row k, also after an auto-reset),
# all layouts of a group share light and wording, and the gym id is our own. Start rotations and heights, the success check and the
# 60 s limit are those of the eval file. Run it with 48 episodes and --seed=6302.
# The lists come from the round 6 spec (toy-blocks-edge48.json, SHA-256 ed2d741392b4).
# Replaced, because cylinder and triangle overlapped at the start:
#   Edge48 L02: blue_block [3.413 0.787] -> [3.42  0.821] (demo 323), moved 3.5 cm
#   Edge48 H02: blue_block [3.409 0.756] -> [3.398 0.776] (demo 270), moved 2.3 cm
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
SUITE = 2  # keeps the light and wording of the two lists apart
# Episode k of a rollout is row k. (case, group, bridge x, y, cylinder x, y, triangle x, y), env frame, metres.
CASES = [
    ("L01-I", 1, 3.5420, 0.7500, 3.2480, 0.9130, 3.3640, 0.7660),
    ("L01-N", 1, 3.5420, 0.7100, 3.2480, 0.9130, 3.3640, 0.7660),
    ("L01-F", 1, 3.5420, 0.6700, 3.2480, 0.9130, 3.3640, 0.7660),
    ("L02-N", 2, 3.5220, 0.7100, 3.4200, 0.8210, 3.3010, 0.7710),
    ("L02-F", 2, 3.5220, 0.6700, 3.4200, 0.8210, 3.3010, 0.7710),
    ("L02-I", 2, 3.5220, 0.7500, 3.4200, 0.8210, 3.3010, 0.7710),
    ("L03-F", 3, 3.5300, 0.6700, 3.4050, 0.9130, 3.4320, 0.8060),
    ("L03-I", 3, 3.5300, 0.7500, 3.4050, 0.9130, 3.4320, 0.8060),
    ("L03-N", 3, 3.5300, 0.7100, 3.4050, 0.9130, 3.4320, 0.8060),
    ("L04-I", 4, 3.4120, 0.7500, 3.3900, 0.9010, 3.3020, 0.7800),
    ("L04-N", 4, 3.4120, 0.7100, 3.3900, 0.9010, 3.3020, 0.7800),
    ("L04-F", 4, 3.4120, 0.6700, 3.3900, 0.9010, 3.3020, 0.7800),
    ("L05-N", 5, 3.5410, 0.7100, 3.3130, 0.7890, 3.4320, 0.7730),
    ("L05-F", 5, 3.5410, 0.6700, 3.3130, 0.7890, 3.4320, 0.7730),
    ("L05-I", 5, 3.5410, 0.7500, 3.3130, 0.7890, 3.4320, 0.7730),
    ("L06-F", 6, 3.4300, 0.6700, 3.2510, 0.8770, 3.3120, 0.7720),
    ("L06-I", 6, 3.4300, 0.7500, 3.2510, 0.8770, 3.3120, 0.7720),
    ("L06-N", 6, 3.4300, 0.7100, 3.2510, 0.8770, 3.3120, 0.7720),
    ("L07-I", 7, 3.5370, 0.7500, 3.3720, 0.8940, 3.2980, 0.8120),
    ("L07-N", 7, 3.5370, 0.7100, 3.3720, 0.8940, 3.2980, 0.8120),
    ("L07-F", 7, 3.5370, 0.6700, 3.3720, 0.8940, 3.2980, 0.8120),
    ("L08-N", 8, 3.4880, 0.7100, 3.2460, 0.8340, 3.3880, 0.8130),
    ("L08-F", 8, 3.4880, 0.6700, 3.2460, 0.8340, 3.3880, 0.8130),
    ("L08-I", 8, 3.4880, 0.7500, 3.2460, 0.8340, 3.3880, 0.8130),
    ("H01-F", 9, 3.5290, 0.9900, 3.2450, 0.8890, 3.4050, 0.6750),
    ("H01-I", 9, 3.5290, 0.9100, 3.2450, 0.8890, 3.4050, 0.6750),
    ("H01-N", 9, 3.5290, 0.9500, 3.2450, 0.8890, 3.4050, 0.6750),
    ("H02-I", 10, 3.4320, 0.9100, 3.3980, 0.7760, 3.2990, 0.7210),
    ("H02-N", 10, 3.4320, 0.9500, 3.3980, 0.7760, 3.2990, 0.7210),
    ("H02-F", 10, 3.4320, 0.9900, 3.3980, 0.7760, 3.2990, 0.7210),
    ("H03-N", 11, 3.3660, 0.9500, 3.2470, 0.7390, 3.4810, 0.6940),
    ("H03-F", 11, 3.3660, 0.9900, 3.2470, 0.7390, 3.4810, 0.6940),
    ("H03-I", 11, 3.3660, 0.9100, 3.2470, 0.7390, 3.4810, 0.6940),
    ("H04-F", 12, 3.5430, 0.9900, 3.4120, 0.8720, 3.4760, 0.7800),
    ("H04-I", 12, 3.5430, 0.9100, 3.4120, 0.8720, 3.4760, 0.7800),
    ("H04-N", 12, 3.5430, 0.9500, 3.4120, 0.8720, 3.4760, 0.7800),
    ("H05-I", 13, 3.3730, 0.9100, 3.2470, 0.8910, 3.3550, 0.7920),
    ("H05-N", 13, 3.3730, 0.9500, 3.2470, 0.8910, 3.3550, 0.7920),
    ("H05-F", 13, 3.3730, 0.9900, 3.2470, 0.8910, 3.3550, 0.7920),
    ("H06-N", 14, 3.5340, 0.9500, 3.3350, 0.7390, 3.4530, 0.6930),
    ("H06-F", 14, 3.5340, 0.9900, 3.3350, 0.7390, 3.4530, 0.6930),
    ("H06-I", 14, 3.5340, 0.9100, 3.3350, 0.7390, 3.4530, 0.6930),
    ("H07-F", 15, 3.5420, 0.9900, 3.4050, 0.8900, 3.2970, 0.7550),
    ("H07-I", 15, 3.5420, 0.9100, 3.4050, 0.8900, 3.2970, 0.7550),
    ("H07-N", 15, 3.5420, 0.9500, 3.4050, 0.8900, 3.2970, 0.7550),
    ("H08-I", 16, 3.3620, 0.9100, 3.2640, 0.7820, 3.3160, 0.6720),
    ("H08-N", 16, 3.3620, 0.9500, 3.2640, 0.7820, 3.3160, 0.6720),
    ("H08-F", 16, 3.3620, 0.9900, 3.2640, 0.7820, 3.3160, 0.6720),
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


TASK_ID = "Mine-ToyBlocksCollection-EvalEdge48-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ToyBlocksCollectionEvalEnvCfg"},
)
