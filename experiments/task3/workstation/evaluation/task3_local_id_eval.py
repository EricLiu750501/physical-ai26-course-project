"""Local Task 3 ID evaluation using the recording workspace for object positions."""

import gymnasium as gym
from isaaclab.utils import configclass

from eval.toy_blocks_collection_eval import ToyBlocksCollectionEvalEnvCfg
from simulator.tasks.toy_blocks_collection.toy_blocks_collection_env_cfg import (
    ToyBlocksCollectionSceneCfg,
)


@configclass
class LocalToyBlocksIdEnvCfg(ToyBlocksCollectionEvalEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        recording_scene = ToyBlocksCollectionSceneCfg()
        reset_positions = self.events.domain_randomize_0
        pose_ranges = reset_positions.params["pose_ranges"]

        for name in pose_ranges:
            getattr(self.scene, name).init_state.pos = getattr(recording_scene, name).init_state.pos

        reset_positions.params = {
            **reset_positions.params,
            "pose_ranges": {
                name: {**ranges, "x": (-0.05, 0.05), "y": (-0.05, 0.05)}
                for name, ranges in pose_ranges.items()
            },
        }


TASK_ID = "Local-ToyBlocksCollection-ID-Eval-v0"
gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:LocalToyBlocksIdEnvCfg"},
)
