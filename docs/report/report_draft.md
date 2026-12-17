# Robot Learning from Evaluation Feedback — Task 3: Toy Blocks Collection

*Draft, 2026-12-12. The first refinement finished training on December 11. Its rollout evaluation is pending, and the second refinement remains a plan. [Experiment records and example frames](../../experiments/task3/README.md).*

## 1. Task Description

A Franka Panda arm must put three toy blocks into a storage box: a green bridge (`green_block`), a blue cylinder (`blue_block`), and a red triangle (`red_block`). The gym task is `HCIS-ToyBlocksCollection-SingleArm-v0`.

An episode succeeds when the root of every block lies inside the box at the same time, judged in the box frame. The box footprint is 0.296 m × 0.209 m; the success region shrinks it by 1 cm on every side and allows block heights of 0–11 cm above the box root. The rollout timeout is 60 s, or 3,600 control steps at 60 Hz.

The policy follows the default rollout contract:
- Observations: 9 joint positions (7 arm joints and 2 fingers), plus front and wrist RGB images at 480×640.
- Actions: 7 absolute arm joint targets and a binary gripper command.

The recording configuration and the public evaluation configuration differ:

| Factor | Recording config | Public evaluation |
|---|---|---|
| green_block (x, y) | (3.25, 0.95) ± 0.05 m | (3.45, 0.82) ± 0.03 m |
| blue_block | (3.40, 0.80) ± 0.05 m | (3.33, 0.82) ± 0.03 m |
| red_block | (3.50, 0.90) ± 0.05 m | (3.39, 0.72) ± 0.03 m |
| Light intensity | 4,500–5,500 | 2,500–8,000 |
| Colour temperature | 5,300–5,900 K | 3,000–6,500 K |

In the public evaluation, the green block starts where the blue and red blocks were recorded. A policy therefore has to find each block by its colour.

We use two evaluation scenes, both with the official success term, timeout and robot settings:
1. **ID scene** (`evaluation/task3_local_id_eval.py`): the public evaluation file with the block positions reset to the recording ranges. The lighting keeps the evaluation ranges.
2. **Public scene**: the official `eval/toy_blocks_collection_eval.py`, unchanged.

Every evaluation uses seed 2417 and 4 parallel environments. The evaluation files are never modified.

## 2. Data Collection

All data is recorded with the course state machine pipeline (`scripts/datagen/generate.py`) and the official LeRobot recorder: v3 format, 60 fps, two cameras, and object position and lighting metadata. Only successful episodes are saved.

### 2.1 Baseline dataset (`task3_baseline100_v1`)

- 100 successful episodes, 242,500 frames, recorded with the unmodified course state machine and the recording configuration.
- The state machine runs 7 fixed-duration phases per block (hover 250 steps, approach 100, grasp 30, lift 100, carry 250, lower 50, release 30).
- At every step it sends the current joint positions plus one damped-least-squares IK step toward a phase target, clamped to 1.8 cm.
- About 70 % of attempts succeeded.
- All 100 saved episodes satisfy the official success region at their last frame, checked against the box's initial pose (the box pose is not recorded; see Section 2.2).

### 2.2 Robust collection (iteration 1, `task3_robust100_v1`)

Failure analysis of the baseline policy (Section 4.3) showed two things:
- The policy drifts about 1 cm off the demonstrated path in closed loop and then misses the grasp.
- After a miss it never recovers: no demonstration ever leaves the nominal path or shows a failed grasp.

We kept the course state machine's targets, grasp offsets and IK step, and changed how demonstrations are produced (`task3_robust_sm.py`):

1. **Perturbed execution, clean labels (DART-style).**
   - A slowly varying Cartesian offset (Ornstein–Uhlenbeck process, σ = 1 cm in xy and 0.5 cm in z, correlation time 40 steps) is added to the target that is *executed*.
   - Offsets are applied during hover and carry, and fade out during the first 60 approach steps and the first 30 lowering steps. They are active in 80 % of the episodes, scaled by a factor drawn from 0.5–1.5.
   - The recorder stores the action computed from the true target in the actual, perturbed state. The labels therefore show how to return to the path.
2. **Alignment before descent.** During the approach, the descent slows when the hand is more than 3 mm from the grasp point in xy and stops beyond 8 mm.
3. **State-based grasp timing.** The approach ends when the hand has touched down within 1 cm of the grasp point (minimum 60 steps, maximum 200), instead of after a fixed 100 steps.
4. **Miss detection and retry.** If the fingers close below 1.5 cm (empty gripper), or a lifted block rose less than 8 cm, the arm opens, rises 12 cm, and approaches again. At most two retries per block.
5. **Induced misses.**
   - On 20 % of first attempts, the executed grasp point is shifted 3 cm across the finger gap.
   - The labels keep the gripper open and keep aligning, which is what the expert would do in that state, and a retry always follows.
   - These episodes show recovery from the exact failure seen in rollouts.
6. **Timing jitter.** The hover and carry durations vary by ±20 %, so elapsed time alone does not predict the next phase.
7. **Evaluation dynamics.** The course state machine writes joint damping 10 every step; we keep the robot's default damping, which is the one used in rollouts.

Pilot runs (16 attempts per version) guided the thresholds:
- A fixed-duration approach (v1) caused 18 natural misses in 16 episodes.
- A loose alignment gate (15/30 mm, v3) let the hand touch down up to 2 cm off target.
- In the final version the hand touches down about 7 mm from the grasp anchor, and natural misses are rare.

8. **Official success filter (from iteration 2 on).** An episode is saved only if it also passes the official success term (`toys_in_box`: every block inside the box footprint shrunk by 1 cm, 0–11 cm above the box floor, in the frame of the box's *current* pose). The course state machine's own check (±12 cm around the box root) is looser.

Results:
- Iteration 1 (`task3_robust100_v1`): 101 saved episodes from 120 attempts (84 %), with 75 induced misses and 86 retries. We kept the first 100 (276,622 frames); 48 of them contain at least one retry.
- **The storage box moves.** It is a 0.1 kg dynamic body, and the arm and the falling blocks push and turn it during placement.
  - The dataset records block positions but not the box pose. An offline in-box check that assumes the box stays at its initial pose flagged 11 of the 100 episodes: the blue cylinder lay 0–2.4 cm beyond the box's nominal wall.
  - The final camera frames are consistent with box displacement accounting for these flags. The original recordings omit the box pose, so we cannot numerically reconstruct the official check for those 11 episodes. [Flagged episodes](../../experiments/task3/results/robust100/box-check-flagged.png).
  - The same check on episodes collected with the exact filter above (box pose taken from the simulator) also flags episodes that pass the official term.
  - The perturbations did widen the spread of landing positions (blue cylinder, nominal box frame: standard deviation 0.6 cm in the baseline, 2.0 cm here).
- From iteration 2 on, the state machine applies the official term with the actual box pose before saving, and logs the box displacement per episode.

### 2.3 Coverage-driven collection (iteration 2, `task3_robust_wide300_v1`)

- We plan to use the robust state machine with positions sampled across the coverage areas in Section 4.1 and lighting across the evaluation ranges.
- The planned dataset combines 200 new episodes with the 100 iteration-1 episodes. Only the wide-layout pilot has been collected.

Pilot: 12/12 successes in completed rounds. One round was aborted because a block fell off the table, which the course script treats as a failure for all four environments.

## 3. Policy Training

- **Architecture.** ACT (Action Chunking Transformer) with a ResNet-18 image backbone per camera, model dimension 256, feed-forward dimension 1,024, 3 encoder layers and 1 decoder layer, and a VAE latent.
- **Chunk.** 50 actions per prediction. Training uses `n_action_steps` = 25.
- **Optimisation.** Batch size 12, mixed precision, seed 1000, LeRobot 0.4.4 defaults otherwise (AdamW, learning rate 1e-5).
- **Length.** The baseline and iteration 1 each completed 100k steps. The planned iteration 2 training budget is 150k steps.
- **Hardware.** One RTX 5070 Ti (16 GB), about 6.5 steps/s.
- **Inference.**
  - Default: execute 25 actions per chunk.
  - Temporal ensembling (TE): predict a chunk at every step and average all overlapping predictions with exponential weights (coefficient 0.01, the ACT default). This is a rollout parameter stored in the checkpoint's `config.json`.

Loss curves (`analysis/plot_loss.py`, logged every 250 steps; figure `analysis/figures/loss_baseline.png`):
- Baseline: the training loss (L1 + weighted KL) falls from 10.8 to 0.068 at 20k steps (about one epoch) and to 0.032 at 100k steps (4.95 epochs). It was still falling slowly at 100k.
- Iteration 1 completed 100k steps in 4 h 36 min and reached a final logged loss of 0.046 (4.34 epochs). Rollout performance remains to be measured.

## 4. Experimental Results

### 4.1 Coverage specification and rationale

We verify two generalization axes with copies of the official spec templates (`my_specs/`).

**Object poses** (`object_pose.ttl`):
- **Area.** Each block's area is the union of its recording range and its public-evaluation range, rounded outward to whole cells:
  - green x 3.20–3.50, y 0.78–1.00;
  - blue x 3.30–3.45, y 0.75–0.85;
  - red x 3.35–3.55, y 0.67–0.97.

  Covering the whole rectangle, not only the two known regions, also gives the policy the positions in between. The private leaderboard uses unknown poses, so these in-between positions matter.
- **Cells.** About 5 cm per side, roughly one block width, so each cell is a distinct place to reach.
- **Minimum per cell.** 3 episodes. One episode only shows that a position exists; three give repeated examples with different placements of the other blocks. This is feasible with about 200–300 uniformly placed episodes.

**Lighting** (`image_augmentation.ttl`):
- **Range.** The full evaluation range, split 3 × 3: dim/medium/bright × warm/neutral/cool.
- **Minimum per cell.** 3 episodes.
- **Why.** The policy reads block colour from RGB images, and warm or cool light shifts that colour.

### 4.2 Verification results

| Dataset | green cells | blue cells | red cells | lighting cells |
|---|---|---|---|---|
| Baseline (100) | 4/24 | 4/6 | 6/24 | 2/9 |
| Iteration 1 (100) | 4/24 | 4/6 | 6/24 | 2/9 |
| Iteration 2 (300) | TBD | TBD | TBD | TBD |

The verification tool produced coverage heatmaps for the [baseline](../../experiments/task3/results/baseline/coverage) and [iteration 1](../../experiments/task3/results/robust100/coverage).

### 4.3 Baseline rollouts and failure analysis

| Policy (100 episodes of data) | Inference | ID scene | Public scene |
|---|---|---|---|
| ACT 20k steps | chunk 25 | 0/20 | 0/20 |
| ACT 100k steps | chunk 25 | 2/20 | 0/20 |
| ACT 100k steps | TE | 12/20; 24/50 (4 envs) | 0/50 |

All runs use seed 2417. The 50-episode TE runs use 4 parallel environments, so their episodes are not the same draws as the 20-episode runs.

**Failure analysis of ACT 100k with chunked execution** (60 ID episodes over three diagnostic conditions):
- Changing lighting or joint damping to the demonstration values did not change the success rate (1–3/20 each).
- 40/60 episodes missed the first (green) grasp. After a miss the gripper stayed closed and the arm stalled until timeout.
- Open-loop predictions on demonstration frames matched the demonstrated grasp point within 0.2–0.4 cm.
- In closed loop, the hand started its descent 60–100 steps early, with a ±1 cm spread, and drifted another 0.8 cm.
- The green grasp tolerates only about ±0.7 cm.
- The observed trajectories support closed-loop drift as a leading explanation for failures at familiar block positions. The experiments do not isolate all effects of data volume, lighting and dynamics.

**With temporal ensembling** (ID 12/20), the 8 remaining failures were:
- 4 green first-grasp misses (1.3–1.7 cm off), never retried;
- 4 red misses (about 5 cm off) after the first two blocks were placed.

The 50-episode TE run (ID 24/50) shows the same two modes:
- **Green first grasp missed: 15/50.** The first close landed 1.2–2.3 cm from the block. Successful green grasps closed 0.4–1.5 cm away. After a miss the policy mostly re-closed 5–14 cm away from the block, or stalled. One of the 15 later placed the blue block.
- **Red grasp missed after green and blue were placed: 11/50.** The close landed 4.3–5.7 cm away. Successful red grasps closed 0.1–4.0 cm away.
- One block was dropped outside the box.

**In the public scene** (0/50), the policy never closed the gripper. The arm stalled for a median of 48.5 s of the 60 s budget. Green and red started outside covered cells in all 50 runs. Blue started inside a covered cell in 8/50 runs.

### 4.4 In-coverage versus out-of-coverage success

From `store.py compare` with our specs:
- **Positions.** All 20 ID runs were covered (TE: 12/20 success). None of the 20 public runs had covered positions for all three blocks (0/20 successes). The 50-episode TE runs give the same split: ID 50/50 covered (24/50 success), public 0/50 covered (0/50).
- **Lighting.** In the 20-episode run, ID runs inside covered lighting cells succeeded 5/6, against 7/14 outside. In the 50-episode run the order reversed: 6/16 inside against 18/34 outside. Lighting coverage does not explain the ID failures.

Iteration results: TBD.

### 4.5 Refinement and before/after comparison

| Data | Policy | ID (TE, 50) | Public (TE, 50) |
|---|---|---|---|
| Baseline 100 | ACT 100k | 24/50 | 0/50 |
| Iteration 1: robust 100 | ACT 100k | TBD | TBD |
| Iteration 2 (planned): robust 100 + wide 200 | ACT 150k (planned) | Pending | Pending |

## 5. Discussion

TBD.

## 6. Work Distribution

TBD (to be filled in by the group; contributions must sum to 100 %).

## 7. Resources

The experiment code, settings and evidence are available in the [project repository](../../README.md). Hugging Face links for the datasets and final checkpoint are pending.
