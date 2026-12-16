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

**2026-12-16, 06:30, before any result of the round 6 model at 300k or 400k steps (agreed with the other session).**

- Which runs count as the round 6 model: the chain r5ab at 300k → `r56a_cont` (stage one, on `toy-blocks-r56a`,
  240k steps) → `r56_cont` (stage two, on `toy-blocks-r56`, up to 400k steps). Only its checkpoints count for the
  limit of three in rule 1. `r56a_200k` and `r56_200k` start from ImageNet weights, on the stage-one data and on all
  data. They are separate models and are reported as controls. `r56a_200k` ran all five tests and fails the gate
  (Public 46/48). `r56_200k` ran Table only (100k: 41/48, 200k: 32/48).
- Full tests while the model still trains. Rule 1 says that while a model trains, its checkpoints only run Table.
  Stage two still trains, but two of its checkpoints already ran all five tests: 100k from 12-15 22:37 to 12-16 02:52,
  and 200k from 12-16 02:52 to 06:27. Why: Public is the gate, and it is the test that `r56a_200k` failed (its grasp of
  the cylinder was pulled towards the triangle when the two start close together). So we needed to know early whether
  stage two passes it. Each of the two was picked after its Table result only (100k: 47/48, 200k: 48/48).
- Results of the two:

  | Checkpoint of `r56_cont` | Public | Area10 | Probe48 | Edge48 N and F | Table | M |
  |---|---|---|---|---|---|---|
  | 100k | 48/48 | 46/48 | 48/48 | 32/32 | 47/48 | 99.3 % |
  | 200k | 48/48 | 46/48 | 48/48 | 30/32 | 48/48 | 97.9 % |

  Both pass the gates. Both beat the baseline (M 51.7 %) by more than 5 points, with no part below the baseline's. They
  are within 2 points of each other, so the weakest part decides: 97.9 % (Table) for 100k against 93.8 % (Edge48)
  for 200k. So far 100k is ahead.
- The third and last full-test checkpoint of the round 6 model is 400k, the end of the run. This is fixed now, before
  its Table result and before any result at 300k. 300k runs Table only and is reported. Rule 4 then chooses among
  100k, 200k and 400k.
- Sealed tests: they run first on the chosen checkpoint and on r5ab at 200k, then on r5ab at 300k as the control. The
  round 6 model starts from r5ab at 300k, so that pair separates the round 6 data from more training. Weights,
  SHA-256 of `model.safetensors`: r5ab 200k `755d8307418e9221…`, r5ab 300k `d95b86a39e46afe4…`, `r56_cont` 100k
  `c2f019aea4972499…`, `r56_cont` 200k `ed689fb781f41974…`. The chosen checkpoint is written here before the first
  sealed run.

**2026-12-16, 11:50, after the five tests of 400k and before any sealed test (agreed with the other session).**

- Results of the third full-test checkpoint, `r56_cont` at 400k, the end of the run (SHA-256 of `model.safetensors`
  `ae5fae0850948934…`): Public 48/48, Area10 47/48, Probe48 48/48, Edge48 N and F 32/32, Table 47/48. 300k ran
  Table only: 47/48.
- Rule 4 among the three full-test checkpoints of the round 6 model ("steps" counts both stages: 240k of stage one plus
  those of stage two):

  | Checkpoint of `r56_cont` | Steps | Public | Area10 | Probe48 | Edge48 N and F | Table | M | Weakest part |
  |---|---|---|---|---|---|---|---|---|
  | 100k | 340k | 48/48 | 46/48 | 48/48 | 32/32 | 47/48 | 99.3 % | 97.9 % |
  | 200k | 440k | 48/48 | 46/48 | 48/48 | 30/32 | 48/48 | 97.9 % | 93.8 % |
  | 400k | 640k | 48/48 | 47/48 | 48/48 | 32/32 | 47/48 | 99.3 % | 97.9 % |

  All three pass the gates (Public at least 47/48, Area10 at least 45/48). All three beat the baseline (M 51.7 %) by more than 5 points, with no part below the baseline's. All three
  are within 2 points of the highest M. The weakest part is best for 100k and 400k (97.9 %, Table); both are the
  unchanged ACT; 100k has fewer steps. **The chosen checkpoint is `r56_cont` at 100k**, SHA-256 of `model.safetensors`
  `c2f019aea4972499…`.
- Reported, decides nothing: on Public, the grasp of the cylinder is pulled towards the triangle when the two start
  less than 12 cm apart. The largest pull is 2.31 cm for 100k, 1.56 cm for 200k and 0.93 cm for 400k (r5ab 200k:
  0.82 cm; `r56a_200k`, which failed Public: 4.46 cm). On Table, 100k fails episode 16 (bridge pushed) and 400k fails
  episode 22 (cylinder pushed). On Area10, 400k also solves episode 33 (47/48), which 100k and 200k fail
  (46/48).
- Sealed tests from now on, each once: `r56_cont` 100k and r5ab 200k in pairs (sealed_p 6401, sealed_e 6402, Table
  6403, Public 6404), then r5ab 300k as the control. 400k gets no sealed test.

**2026-12-16, 17:40, sealed tests of the chosen checkpoint and the baseline, each run once.**

- Runs: test code 299d6ab (`~/pai_logs/wt-v4`), 4 environments, 60 s, `--trace`; queue names `v2_<model>_sealedP`,
  `_sealedE`, `_sealedT` and `_sealedPub`. `~/pai_logs/scripts/sealed_compare.py` checked that every run used the file hash
  and the seed written above, with 48 episodes, and that both models started every episode from the same layout.

  | Sealed test | `r56_cont` 100k | r5ab 200k | Only 100k / only r5ab | Logs (100k, r5ab) |
  |---|---|---|---|---|
  | New combinations (sealed_p, 6401) | 48/48 | 48/48 | 0 / 0 | 20261216-115120, 20261216-122929 |
  | Over the old edge, N and F (sealed_e, 6402) | 32/32 | 14/32 | 18 / 0 | 20261216-130759, 20261216-134720 |
  | Whole table (6403) | 44/48 | 6/48 | 38 / 0 | 20261216-144135, 20261216-152551 |
  | Public (6404) | 48/48 | 48/48 | 0 / 0 | 20261216-162116, 20261216-165907 |

- M: 97.2 % for `r56_cont` 100k against 52.1 % for r5ab 200k, a difference of +45.1 points, 95 % interval +40.3 to
  +49.7 (bootstrap of groups, seed 6501, 10000 draws). Public of the chosen checkpoint: 48/48. **Both goals are met**:
  M at least 5 points above the baseline, and Public at least 47/48.
- All four whole-table failures of 100k ran to the time limit:
  - episode 20: the cylinder grasp landed 3.8 cm towards the triangle and knocked the cylinder off the table;
  - episode 25: the cylinder rolled 27 cm in the first 3 s after the drop, before the arm reached it;
  - episode 29: the cylinder took four closes and was lifted at 44.6 s, too late for the triangle;
  - episode 45: the bridge lay in the corner near the arm (3.455, 0.664), and eight closes landed 3 to 6 cm off it.
- In the sealed Public run the cylinder grasp is pulled towards the triangle by at most 1.10 cm (pairs closer than
  12 cm, n 22).
- Next, the control r5ab 300k runs the same four sealed tests. Its results are added below.

**2026-12-16, 20:50, sealed tests of the control r5ab 300k, each run once.**

- r5ab 300k is the checkpoint that round 6 training started from. It has 100k more steps on the round 5 data than the
  baseline, and no round 6 data. Runs as above: test code 299d6ab, 4 environments, 60 s, `--trace`; queue names
  `v2_r5ab_300k_sealedP`, `_sealedE`, `_sealedT` and `_sealedPub`. `sealed_compare.py` checked the file hashes, the
  seeds, the 48 episodes and the paired layouts, as before.

  | Sealed test | r5ab 300k (control) | r5ab 200k | Only 300k / only 200k | Log (300k) |
  |---|---|---|---|---|
  | New combinations (sealed_p, 6401) | 48/48 | 48/48 | 0 / 0 | 20261216-173726 |
  | Over the old edge, N and F (sealed_e, 6402) | 14/32 | 14/32 | 1 / 1 | 20261216-181455 |
  | Whole table (6403) | 5/48 | 6/48 | 2 / 3 | 20261216-190956 |
  | Public (6404) | 48/48 | 48/48 | 0 / 0 | 20261216-200620 |

- M: 51.4 % for r5ab 300k against 52.1 % for r5ab 200k, a difference of −0.7 points, 95 % interval −4.9 to +3.5
  (bootstrap of groups, seed 6501, 10000 draws). The extra 100k steps on the round 5 data change nothing that these
  tests can measure.
- `r56_cont` 100k against the control: M 97.2 % against 51.4 %, +45.8 points, 95 % interval +41.3 to +50.3. On the
  same layouts 57 episodes succeed only with `r56_cont` 100k (E 18, T 39) and none only with the control.
- Sealed_e in detail (`probe_report.py`) is the same for both r5ab checkpoints: inside 16/16, 2 cm out 14/16, 6 cm out
  0/16. At 6 cm out the hand stops 6.4 cm from the bridge with 300k steps and 5.7 cm with 200k. More steps on the same
  data do not move the reach of the policy past its data.
- Conclusion: the gain of the chosen checkpoint comes from the round 6 data. Training longer on the round 5 data did
  not help, and the from-scratch control `r56a_200k` reached Table 47/48 with the baseline's 200k steps.
