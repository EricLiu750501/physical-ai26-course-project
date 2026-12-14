import math
from pathlib import Path

import isaaclab.sim as sim_utils
import torch

from isaaclab.assets import AssetBaseCfg, RigidObject, RigidObjectCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim.schemas import MassPropertiesCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse

from leisaac.utils.domain_randomization import domain_randomization
from leisaac.utils.general_assets import parse_usd_and_create_subassets
from simulator import ASSETS_ROOT
from simulator.assets.scenes.living_room import LIVING_ROOM_CFG, LIVING_ROOM_USD_PATH
from simulator.utils.domain_randomization import (
    randomize_light_conditions,
    choose_object_reference_forms,
    randomize_objects_apart,
    start_from_missed_grasp_states,
)

from simulator.tasks.template.single_arm_franka_cfg import (
    SingleArmFrankaObservationsCfg,
    SingleArmFrankaTaskEnvCfg,
    SingleArmFrankaTaskSceneCfg,
    SingleArmFrankaTerminationsCfg,
)

LIVING_OBJECTS_ROOT = ASSETS_ROOT / "scenes" / "living_room" / "objects"

# kujiale table_0000 (self-contained; surface convexHull collider). Origin at the
# table's vertical center, so z=0.183 sits the top near ~0.364.
TABLE_USD = str(ASSETS_ROOT / "scenes" / "table_0000" / "table_0000.usd")
TABLE_WORLD_POS: tuple[float, float, float] = (3.3, 1.1, 0.183)


# Storage box: 0.36348 (SDF mesh, can't convex hull, object will float on top of the box)
# Cylinder: 0.3849  => turn the mesh from bounding box to convex hull
# triangle: 0.38157 => turn the mesh from bounding box to convex hull
# bridge: 0.39425 => turn the mesh from bounding box to convex hull (original make it collider with tilted)
# Arm joints (rad) on the way from the lifted green block to the box: means over the 265 round 3 demos at steps
# 480, 520, 560, 600, 700 and 729. Round 4 starts its retry demos on this path (start_after_missed_grasp).
CARRY_PATH_JOINTS = [
    [0.008, -0.099, -0.316, -2.349, -0.039, 2.255, 0.149],
    [0.062, -0.172, -0.232, -2.408, -0.050, 2.229, 0.284],
    [0.140, -0.194, -0.126, -2.440, -0.032, 2.235, 0.452],
    [0.218, -0.174, -0.025, -2.412, -0.006, 2.225, 0.613],
    [0.373, 0.010, 0.158, -2.099, -0.001, 2.094, 0.946],
    [0.405, 0.072, 0.185, -1.979, -0.014, 2.056, 1.008],
]

# Start states for retry demos, one list per missed block (start_from_missed_grasp_states).
RETRY_STATES_FILE = str(Path(__file__).with_name("retry_states.json"))


@configclass
class ToyBlocksCollectionSceneCfg(SingleArmFrankaTaskSceneCfg):
    """Scene configuration for the toy blocks collection task."""

    scene: AssetBaseCfg = LIVING_ROOM_CFG.replace(prim_path="{ENV_REGEX_NS}/Scene")

    # RectLight baked into the scene USD (/root/RectLight), as in eval/; wrap the existing prim so it can be
    # randomized and recorded (recorded_light_names).
    rect_light: AssetBaseCfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Scene/RectLight")

    # Static table (no rigid body). Surface collider is convexHull -> objects rest flush.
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
            pos=(3.45, 0.82, 0.45),  # round 2: the eval file's centre (was 3.25, 0.95)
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
            pos=(3.33, 0.82, 0.45),  # round 2: the eval file's centre (was 3.4, 0.8)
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
            pos=(3.39, 0.72, 0.45),  # round 2: the eval file's centre (was 3.5, 0.9)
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
class TerminationsCfg(SingleArmFrankaTerminationsCfg):
    """Termination configuration for the toy blocks collection task."""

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
class ToyBlocksCollectionEnvCfg(SingleArmFrankaTaskEnvCfg):
    """Configuration for the toy blocks collection task environment."""

    scene: ToyBlocksCollectionSceneCfg = ToyBlocksCollectionSceneCfg(env_spacing=15.0)  # kitchen is 12.1 m x 7.0 m; envs must not overlap
    observations: SingleArmFrankaObservationsCfg = SingleArmFrankaObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    task_description: str = "pick up the bridge, the cylinder and the triangle and place them into the storage box."  # set from the template
    tracked_object_names: list[str] = ["green_block", "blue_block", "red_block"]
    fixed_object_names: list[str] = ["storage_box"]
    recorded_light_names: list[str] = ["rect_light"]
    # Object Properties axis (STAR-Gen S-PROP): how the task text refers to each object, {form: phrase}.
    # The objects never change; only the words do. "name" refers by name, "color" by color only.
    # reference_weights sets how often each form is used (one form per episode, for every object).
    object_references: dict[str, dict[str, str]] = {
        "green_block": {"name": "bridge", "color": "green object"},
        "blue_block": {"name": "cylinder", "color": "blue object"},
        "red_block": {"name": "triangle", "color": "red object"},
    }
    # Round 2: as in the eval file (was 0.99 / 0.01, which gave no colour-form episodes in round 1).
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
                # Resample when two blocks land closer than 8 cm (they would overlap).
                # Round 2: +-0.05 around the eval centres = the area of my_specs/object_pose.ttl (eval: +-0.03).
                # Round 3: green only in the far band y 0.82-0.87, where 9 of the 11 round 2 rollout failures
                # started (my_specs/object_pose_r3_green_far.ttl), and only in its two sparse columns x 3.40-3.467
                # (round 2 had 7-11 episodes per cell there, 20-21 at x > 3.467); recorded on top of round 2.
                # Round 3b: top-up after the round 3 verify left four cells of that spec at 20-24 of 25
                # (~/pai_logs/r3_verify.txt): green only in the right column x 3.467-3.50, y 0.82-0.87.
                # Round 3c: then green only in the left column x 3.40-3.433, y 0.82-0.87.
                # Round 4: a new dataset, because rounds 1-3 all aim short of the bridge (see
                # _GRASP_XY_OFFSET_PER_OBJECT). Green x 3.40-3.52, y 0.77-0.90: the round 2 area plus 2-3 cm on the
                # far side, so that its far edge is no longer the edge of the data. Blue and red as in round 2.
                # Round 4b (retry demos, appended): every episode starts as if the first grasp had missed (last option
                # below). Green covers where missed greens ended up in the round 2 and 3 rollouts (48 misses:
                # x 3.41-3.52, y 0.85-0.91, turned -8 to +52 deg): x 3.40-3.52, y 0.82-0.91, yaw -10 to +50 deg.
                # Round 5: a new dataset with the block area of round 4. What changes is the demo itself: the hand
                # hovers up to 3 cm beside each block and corrects on the way down (_HOVER_XY_JITTER in the state
                # machine), and the recording starts at step 0.
                # Round 5b (appended to 5a): about 10 cm around the eval centres instead of 5, because the private test
                # uses other positions (docs/object_pose.md). Green x 3.35-3.55, y 0.73-0.93; blue x 3.24-3.42,
                # y 0.73-0.92; red x 3.29-3.49, y 0.66-0.82.
                # Round 6 (new dataset, trained together with 5a and 5b): every block anywhere on the part of the table
                # the arm can reach. The private test uses other nominal positions (docs/rollout.md), and between the
                # course's recording and eval configurations the bridge moved by 24 cm and the triangle by 21 cm, so 10 cm
                # may not be enough. All blocks x 3.20-3.58 (cylinder from 3.22), y 0.65-1.00, the area of
                # my_eval/toy_blocks_collection_eval_table.py and my_specs/object_pose_r6_table.ttl.
                randomize_objects_apart(
                    pose_ranges={
                        "green_block": {
                            "x": (-0.25, 0.13),
                            "y": (-0.17, 0.18),
                            "z": (0.0, 0.0),
                        },
                        "blue_block": {
                            "x": (-0.11, 0.25),
                            "y": (-0.17, 0.18),
                            "z": (0.0, 0.0),
                        },
                        "red_block": {
                            "x": (-0.19, 0.19),
                            "y": (-0.07, 0.28),
                            "z": (0.0, 0.0),
                        },
                    },
                    min_distance=0.08,
                ),
                # The scene's RectLight, the light the evaluation files randomize. Choose the ranges your data
                # should cover; the evaluation files use intensity 2500-8000 and 3000-6500 K.
                randomize_light_conditions(
                    "rect_light",
                    # Round 2: the eval ranges (was 4500-5500 and 5300-5900 K).
                    intensity_range=(2500.0, 8000.0),
                    color_variation=0.0,
                    textures=[],
                    color_temperature_range=(3000.0, 6500.0),
                ),
                choose_object_reference_forms(self.reference_weights),
                # Round 6b (retry demos, appended): every episode starts right after a grasp that closed on nothing, of
                # any of the three blocks, with the earlier ones in the box already. The states are put together from
                # recorded demos and rollouts (scripts/datagen/make_retry_states.py). They replace the block positions above.
                start_from_missed_grasp_states(RETRY_STATES_FILE),
            ],
        )
