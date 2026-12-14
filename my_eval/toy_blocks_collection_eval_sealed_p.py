# SEALED, do not run before the models are chosen. Known places, new combinations: 12 groups of 4 layouts. A copy of eval/toy_blocks_collection_eval.py (eval/ stays read-only).
# The sealed twin of my_eval/toy_blocks_collection_eval_probe48.py, drawn before the training of round 6 (make_sealed.py). It is run once per model,
# after the model, the step count and the comparison are fixed, and it decides nothing. A, B, C and D mean the same as in Probe48.
# Changed: the start positions come from the list below instead of random numbers (episode k gets row k, also after an auto-reset),
# all layouts of a group share light and wording, and the gym id is our own. Start rotations and heights, the success check and the
# 60 s limit are those of the eval file. Run it with 48 episodes and --seed=6401.
# List file toy_blocks_sealed_p.json, SHA-256 15b0495d4a534e41458be59a69f464393ce07f22655cd699ca29477190f97c62.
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
SUITE = 3  # keeps the light and wording of the lists apart
# Episode k of a rollout is row k. (case, group, bridge x, y, cylinder x, y, triangle x, y), env frame, metres.
CASES = [
    ("P01A", 1, 3.5139, 0.9141, 3.3748, 0.7502, 3.4754, 0.6844),
    ("P01B", 1, 3.3607, 0.9141, 3.3748, 0.7502, 3.4754, 0.6844),
    ("P01C", 1, 3.5139, 0.9141, 3.3748, 0.7502, 3.4754, 0.8018),
    ("P01D", 1, 3.3607, 0.9141, 3.3748, 0.7502, 3.4754, 0.8018),
    ("P02B", 2, 3.3675, 0.9116, 3.3996, 0.7406, 3.3002, 0.6751),
    ("P02C", 2, 3.5191, 0.9116, 3.3996, 0.7406, 3.3002, 0.8095),
    ("P02D", 2, 3.3675, 0.9116, 3.3996, 0.7406, 3.3002, 0.8095),
    ("P02A", 2, 3.5191, 0.9116, 3.3996, 0.7406, 3.3002, 0.6751),
    ("P03C", 3, 3.5185, 0.9249, 3.3946, 0.7565, 3.2904, 0.8025),
    ("P03D", 3, 3.3791, 0.9249, 3.3946, 0.7565, 3.2904, 0.8025),
    ("P03A", 3, 3.5185, 0.9249, 3.3946, 0.7565, 3.2904, 0.6976),
    ("P03B", 3, 3.3791, 0.9249, 3.3946, 0.7565, 3.2904, 0.6976),
    ("P04D", 4, 3.3799, 0.8883, 3.4016, 0.7419, 3.2908, 0.8056),
    ("P04A", 4, 3.5290, 0.8883, 3.4016, 0.7419, 3.2908, 0.6882),
    ("P04B", 4, 3.3799, 0.8883, 3.4016, 0.7419, 3.2908, 0.6882),
    ("P04C", 4, 3.5290, 0.8883, 3.4016, 0.7419, 3.2908, 0.8056),
    ("P05A", 5, 3.4956, 0.9057, 3.4087, 0.7510, 3.2998, 0.6698),
    ("P05B", 5, 3.3761, 0.9057, 3.4087, 0.7510, 3.2998, 0.6698),
    ("P05C", 5, 3.4956, 0.9057, 3.4087, 0.7510, 3.2998, 0.8091),
    ("P05D", 5, 3.3761, 0.9057, 3.4087, 0.7510, 3.2998, 0.8091),
    ("P06B", 6, 3.3836, 0.8869, 3.4080, 0.7551, 3.2991, 0.6933),
    ("P06C", 6, 3.5251, 0.8869, 3.4080, 0.7551, 3.2991, 0.8125),
    ("P06D", 6, 3.3836, 0.8869, 3.4080, 0.7551, 3.2991, 0.8125),
    ("P06A", 6, 3.5251, 0.8869, 3.4080, 0.7551, 3.2991, 0.6933),
    ("P07C", 7, 3.4829, 0.9132, 3.3984, 0.7392, 3.2902, 0.7942),
    ("P07D", 7, 3.3671, 0.9132, 3.3984, 0.7392, 3.2902, 0.7942),
    ("P07A", 7, 3.4829, 0.9132, 3.3984, 0.7392, 3.2902, 0.6975),
    ("P07B", 7, 3.3671, 0.9132, 3.3984, 0.7392, 3.2902, 0.6975),
    ("P08D", 8, 3.3582, 0.9147, 3.3948, 0.7587, 3.2929, 0.8111),
    ("P08A", 8, 3.4806, 0.9147, 3.3948, 0.7587, 3.2929, 0.6880),
    ("P08B", 8, 3.3582, 0.9147, 3.3948, 0.7587, 3.2929, 0.6880),
    ("P08C", 8, 3.4806, 0.9147, 3.3948, 0.7587, 3.2929, 0.8111),
    ("P09A", 9, 3.4713, 0.8863, 3.3957, 0.7393, 3.2904, 0.6926),
    ("P09B", 9, 3.3561, 0.8863, 3.3957, 0.7393, 3.2904, 0.6926),
    ("P09C", 9, 3.4713, 0.8863, 3.3957, 0.7393, 3.2904, 0.7939),
    ("P09D", 9, 3.3561, 0.8863, 3.3957, 0.7393, 3.2904, 0.7939),
    ("P10B", 10, 3.3944, 0.8872, 3.4070, 0.7546, 3.3010, 0.6614),
    ("P10C", 10, 3.5011, 0.8872, 3.4070, 0.7546, 3.3010, 0.8099),
    ("P10D", 10, 3.3944, 0.8872, 3.4070, 0.7546, 3.3010, 0.8099),
    ("P10A", 10, 3.5011, 0.8872, 3.4070, 0.7546, 3.3010, 0.6614),
    ("P11C", 11, 3.4978, 0.9169, 3.3782, 0.7537, 3.4884, 0.7730),
    ("P11D", 11, 3.3588, 0.9169, 3.3782, 0.7537, 3.4884, 0.7730),
    ("P11A", 11, 3.4978, 0.9169, 3.3782, 0.7537, 3.4884, 0.6839),
    ("P11B", 11, 3.3588, 0.9169, 3.3782, 0.7537, 3.4884, 0.6839),
    ("P12D", 12, 3.3764, 0.8904, 3.3915, 0.7314, 3.2913, 0.7914),
    ("P12A", 12, 3.5295, 0.8904, 3.3915, 0.7314, 3.2913, 0.6619),
    ("P12B", 12, 3.3764, 0.8904, 3.3915, 0.7314, 3.2913, 0.6619),
    ("P12C", 12, 3.5295, 0.8904, 3.3915, 0.7314, 3.2913, 0.7914),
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


TASK_ID = "Mine-ToyBlocksCollection-EvalSealedP-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ToyBlocksCollectionEvalEnvCfg"},
)
