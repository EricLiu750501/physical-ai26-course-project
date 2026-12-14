# Round 6: how the model is chosen, and the sealed tests

Written on 2026-12-14, before any training on round 6 data. It follows section 6 of the group's round 6
spec; where our plan differs from the spec, the difference is listed at the end. After the first
rollout of a round 6 model nothing here is changed; if something has to be added, it is added below
with its date.

All rollouts: the code with the corrected damping, 4 environments, 60 s, `--trace`, success = the
official check (all three blocks in the box). A rollout that stops because of the machine is run again
with the same cases; a timeout is a failure.

## Development tests (used to choose)

| Test | File | Seed | Episodes |
|---|---|---|---|
| Public | `eval/toy_blocks_collection_eval.py` | 42 | 48 |
| Area10 | `my_eval/toy_blocks_collection_eval_area10.py` | 42 | 48 |
| Table | `my_eval/toy_blocks_collection_eval_table.py` | 42 | 48 |
| Probe48 | `my_eval/toy_blocks_collection_eval_probe48.py` | 6301 | 48 |
| Edge48 | `my_eval/toy_blocks_collection_eval_edge48.py` | 6302 | 48, of which N and F (32) count |

RecPos, Wide and Light (`my_eval/toy_blocks_collection_eval_light.py`: the scenes of the public file under light
from outside of the recorded range) are only reported. No start position of any test is used for recording.

Baseline: r5ab at 200k steps (558 demos of rounds 5a and 5b). r5ab at 300k steps is run as well, to see
what more training alone changes.

## Rule

1. While a model trains, its checkpoints only run Table. At most three checkpoints per model then run all
   five tests.
2. A checkpoint must reach **Public >= 47/48 and Area10 >= 45/48**.
3. Score **M = (Probe48 + Edge48 N and F + Table) / 3**, each as a success rate.
4. It replaces the baseline only if M is at least **5 points** higher and none of the three parts is more
   than 10 points below the baseline. The highest M wins. Within 2 points: the one whose weakest part is
   better, then the unchanged ACT, then the one with fewer steps.
   (Added 2026-12-14, before any round 6 training: round 6 trains in two stages, first on the demos of the
   first recording hours, then on all demos. "Steps" counts both stages together.)
5. If no checkpoint qualifies, the baseline stays.

## Sealed tests (decide nothing)

| Test | File | Seed | SHA-256 of the file |
|---|---|---|---|
| New combinations | `my_eval/toy_blocks_collection_eval_sealed_p.py` | 6401 | `47b2e87ddb92d9cc…` |
| Over the old edge | `my_eval/toy_blocks_collection_eval_sealed_e.py` | 6402 | `680bee1d415950db…` |
| Whole table | `my_eval/toy_blocks_collection_eval_table.py` | 6403 | `5c33e6ec49fad446…` |
| Public | `eval/toy_blocks_collection_eval.py` | 6404 | `e14a0997c2c786ec…` |

They run **once** for the chosen model and once for the baseline (and once for the control that the
report needs most, if there is one), after the checkpoints to compare are written down here with their
hashes. 48 episodes each. Reported are M, Public, the number of scenes that only one of the two models
solves, and a 95 % interval of the difference (bootstrap, seed 6501, groups stay together). Goal: M at
least 5 points above the baseline, Public at least 47/48. The result is reported whatever it is.

A new demo whose three blocks all start within 1 cm of a layout of any list test is left out of the
training data.

## Differences from the spec

- One model on all data instead of several small sets of equal size: the new demos are drawn evenly over
  the whole table. So the comparison is round 5 against round 6, not one factor at a time.
- The round 6 model continues from r5ab at 300k steps instead of starting from ImageNet weights, with the
  same learning rate, batch size and chunk length. It trains in two stages (see rule 4). At each change of
  the data the optimizer state starts fresh and the normalisation comes from the new data.
- Two of the twelve groups of Probe48 and two of the sixteen groups of Edge48 (14 layouts) have new
  positions, because the cylinder and the triangle overlapped at the start. The two files list the old and
  the new positions; every condition of the spec still holds.

## Added later

**2026-12-15, 05:15, before the first rollout of any round 6 model.**

- The data of the second stage also gets retry demos (about 300, at most 20 % of the attempts): every one
  starts right after a grasp that closed on nothing, of the bridge, the cylinder or the triangle, anywhere on
  the table (code d7477ee). Reason: in the test that starts after a missed grasp of the bridge
  (`my_eval/toy_blocks_collection_eval_missed.py`, seed 42, 24 scenes) the round 4 model trained with 75
  retry demos passes 15, the one without them 0. The limit for this decision, "only with a clear gain", was
  agreed before that test ran. The first stage (`toy-blocks-r56a`) has no retry demos, so the step from
  stage one to stage two changes two things: more normal demos, and retry demos.
- Demos that end outside of the strict limits of the box (spec 5.2) are left out of the training data. So
  far one: its cylinder rolled into a corner, 0.8 cm too far.
- Baseline results so far, r5ab at 200k steps: Public 48/48, Area10 47/48, Probe48 45/48, Edge48 15/32
  (N 15/16, F 0/16; I 16/16), Table 7/48. So **M = 51.7 %**, and a round 6 model needs at least 56.7 %.
