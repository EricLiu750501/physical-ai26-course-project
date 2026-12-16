// Course project report, Entry Level. Build: typst compile report/main.typ report/GROUP-ID_cp_report.pdf
#let group-id = "GROUP-ID"            // TODO(group): the group id from E3
#let members = ("Member A", "Member B", "Member C") // TODO(group): names and student ids

#set document(title: "Robot Learning from Evaluation Feedback: Toy Blocks Collection")
#set page(paper: "a4", margin: (x: 1.9cm, top: 1.8cm, bottom: 1.9cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 10pt, lang: "en")
#set par(justify: true, leading: 0.55em, spacing: 0.8em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => block(above: 1.1em, below: 0.6em, text(size: 12.5pt, it))
#show heading.where(level: 2): it => block(above: 0.9em, below: 0.5em, text(size: 11pt, it))
#show heading.where(level: 3): it => block(above: 0.8em, below: 0.4em, text(size: 10pt, style: "italic", it))
#set figure(gap: 0.5em, placement: auto)
#set place(clearance: 1.2em)
#show figure: set block(breakable: false)
#show figure.caption: set text(size: 8.8pt)
#show figure.where(kind: table): set figure.caption(position: top)
#set table(stroke: none, inset: (x: 4pt, y: 2.4pt))
#show table: set text(size: 8.6pt)
#show table: set par(justify: false)
#show table.cell.where(y: 0): set text(weight: "bold")
#show raw: set text(size: 8.6pt)
#show link: set text(fill: rgb("#1b64be"))
#let ok = text(fill: rgb("#008a17"))[met]
#let no = text(fill: rgb("#c62828"))[not met]
#let todo(x) = text(fill: red, weight: "bold")[[#x]]
#let hl = table.hline(stroke: 0.4pt)
#let top = table.hline(stroke: 0.8pt)

// ---------------------------------------------------------------- title
#align(center)[
  #text(size: 16pt, weight: "bold")[Robot Learning from Evaluation Feedback: \ Toy Blocks Collection]
  #v(0.3em)
  #text(size: 10.5pt)[Physical AI (TAICA), Fall 2026 — Course Project Report, Entry Level]
  #v(0.2em)
  #text(size: 10pt)[Group #group-id: #members.join(", ")]
]
#v(0.4em)
#block(inset: (x: 1.2cm))[
  #set text(size: 9.2pt)
  #set par(justify: true)
  *Summary.* We collected six rounds of demonstrations for `HCIS-ToyBlocksCollection-SingleArm-v0`,
  2,747 episodes in total, all with the scripted state machine; 320 of them start from a
  "missed grasp" state that we added. Each round was chosen from a failure that the previous
  policy showed in evaluation. Three problems had nothing to do with coverage: the demos aimed
  0.9 cm short of the bridge, never showed a recovery after a miss, and never left the hand off
  target, so the policies did not learn to correct by looking. The ACT policies also worked only
  where their demos had placed the blocks, so the last round covers the whole reachable table. The submitted policy succeeds in 48 of 48 public-layout
  episodes. On whole-table layouts that we sealed before training it succeeds in 44 of 48;
  the round 5 policy succeeds in 6 of 48. The course's public evaluation platform scored the
  submitted checkpoint at 100 %.
]

= Task Description

The task is the course's Toy Blocks Collection @course2026, simulated in Isaac Sim 5.1 / Isaac Lab
@isaacsim @isaaclab. A Franka Panda arm has to put three blocks into a storage box that is fixed
at (3.0, 0.8) m in the environment frame (@fig:scene):
- the green *bridge*;
- the blue *cylinder*, which lies on its side;
- the red *triangle*.

An episode succeeds when the root of every block lies inside the box: within its footprint shrunk by
1 cm on each side, and 0–11 cm above its floor. The episode must succeed within 60 s.

The policy observes the 9 joint positions (7 arm joints and 2 fingers) and two RGB images of
480 × 640 pixels, from a fixed front camera and from a wrist camera. It also receives the task
text. Every 1/60 s it outputs 7 absolute joint targets and a gripper command (open or close).

#figure(
  image("figures/scene.jpg", width: 82%),
  caption: [The scene at the start of a public-test episode, seen by the front camera (left) and
  the wrist camera (right). From left to right on the table: bridge, triangle, cylinder, and
  the storage box.],
) <fig:scene>

The recording configuration and the evaluation configuration differ (@tab:configs). The block
positions do not even overlap, except near x ≈ 3.35 for the cylinder. The lighting range of
the evaluation is wider. Half of its task texts name a block by its colour ("the green object")
instead of its name ("the bridge"). The leaderboard uses yet another, private configuration.
Its nominal positions differ from the public file's (docs/object_pose.md), so the policy has to work
beyond the public layouts.

#figure(
  table(
    columns: (auto, 1fr, 1fr),
    align: (left, left, left),
    top,
    table.header([Factor], [Recording (course default)], [Public evaluation file]),
    hl,
    [Bridge (green)], [(3.25, 0.95) ± 0.05 m], [(3.45, 0.82) ± 0.03 m, no overlap],
    [Cylinder (blue)], [(3.40, 0.80) ± 0.05 m], [(3.33, 0.82) ± 0.03 m],
    [Triangle (red)], [(3.50, 0.90) ± 0.05 m], [(3.39, 0.72) ± 0.03 m, no overlap],
    [Light intensity / colour temperature], [4500–5500 / 5300–5900 K], [2500–8000 / 3000–6500 K],
    [Task text: name / colour form], [0.99 / 0.01], [0.5 / 0.5],
    top,
  ),
  caption: [Recording and public evaluation configurations, as centre ± uniform half-range in the
  environment frame.],
) <tab:configs>

= Data Collection

== Methods

*State machine.* `generate.py` drives the arm with a scripted state machine. The script reads the
true block poses from the simulator. For each block it runs seven phases with fixed timing:
hover above the block, descend, close, lift, move above the box, lower, release. That takes
13.5 s per block. It computes the joint targets by inverse kinematics. It never retries a grasp.

Every grasp comes from above, with the gripper pointing down:
- the bridge is grasped at a yaw of about 22° and the hand keeps pressing down while the fingers
  close; a square grasp failed in 24 of 24 tries;
- the lying cylinder is gripped from the front and the back;
- the triangle uses the course's default grasp.

An attempt is kept only if all three blocks end in the box. Over the rounds we changed the state
machine (commits in @tab:rounds):
+ *Bridge yaw jitter, before round 1:* the random yaw of the bridge grasp went from ±8.6° to ±3.4°.
  With the larger jitter the bridge was twisted out of the fingers (31 of 44 tries succeeded);
  with the smaller one, 24 of 24 did.
+ *Bridge aim, round 4:* the reported position of the bridge is at its edge, not its centre.
  With the course's grasp offset of (−0.5, −1.0) cm the fingers closed 0.9 cm short of the
  bridge and overlapped it by only about 0.6 cm. With an offset of (−0.9, 0.0) cm they overlap
  it by about 1.3 cm. On the far edge of the bridge area the state machine then lifted the
  bridge 24 of 24 times instead of 19 of 24.
+ *Hover offset, round 5:* the hand first stops above a point that is off by up to 3 cm on
  each axis and then corrects onto the block. The demos then show visual correction, and the
  arm position alone no longer tells where the block is.
+ *Recording from step 0, round 5:* the recorder used to drop the first five steps. The first
  camera frame of every rollout was therefore never in the data.
+ *Recorder speed, round 5:* image compression moved to 8 worker threads. A round of 4
  parallel episodes took 3.3 min instead of 9.4, and the files stayed byte-identical.

*Retry starts (self-implemented).* No policy ever recovered from a missed grasp. Before the
damping fix (@sec:caveats) none of 87 missed first grasps was followed by a second try. The
demos contained no such state either. We therefore added a reset event,
`start_after_missed_grasp`. It starts an episode right after a missed grasp: the fingers are
closed on nothing, the arm is on its way to the box, and the missed block is still
on the table, in about half of the starts nudged or turned. The state machine then goes back for the block. These start states
are taken from recorded demos (`retry_states.json`), not from real policy misses.

*Keyboard teleoperation.* Not used.

== Collected data

@tab:rounds lists the six rounds. In every round, the rollouts of the previous policy showed a
failure, and that failure decided what was recorded next. Every dataset was verified against
the specs before training (@sec:dq), and all round 6 demos were also decoded and checked for
their start positions and end state. Two exclusions were applied. A new demo is left out
if all three of its blocks start within 1 cm of a layout of one of our tests. A demo is also left
out if a block ends outside the strict box limits. In round 6 this removed one demo, whose cylinder
stopped 0.8 cm outside the box.

Round 6 was recorded in about 8.5 hours, on our local RTX 3060 and on two cloud A6000 machines
(Brev). The cloud machines cost about \$23 of the \$50 budget; about \$11 of that was idle time,
because the machines were not deleted right after the copy.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, 1fr),
    align: (center, left, left, right, right, left),
    top,
    table.header([Round], [Dataset], [Code], [Attempts → kept], [Frames], [Area and change; the evaluation finding that caused it]),
    hl,
    [1], [`r1-default`], [`d428462`], [92 → 46], [111,550], [Course recording config ("before"). Bridge failures cluster 60–64 cm from the arm base.],
    [2], [`r2-evalarea`], [`6777374`], [160 → 152], [368,600], [Public centres ± 5 cm, public light range, wording 0.5/0.5. Round 1 met none of the three specs, and its policy scored 0/48 on Public.],
    [3], [`r3-greenfar`], [`9b4d84d` +2], [144 → 113], [642,625#super[a]], [Extra demos with the bridge on its far side (≥ 25 per cell). 9 of the 11 failures of the round 2 policy#super[†] had the bridge at y > 0.83.],
    [4], [`r4`], [`fa58fa1`, `af8c7ec`], [240 → 235], [569,875], [New dataset with the bridge aim fixed (4a, 160). Plus 75 retry starts (4b), because no policy went back after a miss#super[†].],
    [5a], [`r5`], [`84a14d7`], [160 → 160], [388,800], [Hover offset, recording from step 0. Policies did not correct a hand offset#super[†].],
    [5b], [`r5b`], [`84b0045`], [404 → 398], [967,140], [All blocks within about 10 cm of the public centres. The hand did not reach past the recorded area.],
    [6], [`r6-table`], [`5bac5c0`, `d7477ee`], [1,496 → 1,398 \ + 245 retry], [3,843,450], [Whole reachable table, x 3.20–3.58, y 0.65–1.00 (6 × 5 cells per block); retry starts for all blocks. The round 5 policy scored 7/48 on whole-table layouts and 0/24 on the course recording positions.],
    hl,
    [], [Total], [], [2,747 kept], [6.52 M], [Plus 24 held-out demos (`r6-held`), never trained on.],
    top,
  ),
  caption: [Collection rounds. Every dataset was recorded with the commit given and is on the
  Hugging Face Hub as `Eric8899/toy-blocks-<name>` (private for now). #super[a] All 265 episodes,
  i.e. round 2 plus the 113 new ones. #super[†] Measured before the damping fix of the course code
  (@sec:caveats); these numbers chose the next round but are not used for comparisons.],
) <tab:rounds>

The training sets combine the rounds. r3 = r2 + round 3 (265 episodes). r4a = the first 160
episodes of r4. r5ab = r5a + r5b (558 episodes, 1.36 M frames). r56a = r5ab + the first 540
round 6 demos (1,098 episodes). r56 = r5ab + all of round 6 (2,201 episodes, 5.20 M frames, of which
245 retry starts = 8.6 % of the frames).

#figure(
  table(
    columns: (1fr, auto, auto),
    align: (left, right, right),
    top,
    table.header([Collection method], [Episodes], [Share]),
    hl,
    [State machine (course code with the changes above)], [2,427], [88.4 %],
    [Self-implemented: state machine from a retry start (rounds 4b and 6)], [320], [11.6 %],
    [Keyboard teleoperation], [0], [0 %],
    hl,
    [Total], [2,747], [100 %],
    top,
  ),
  caption: [Episodes by collection method (kept episodes of all rounds, without the 24 held-out demos).],
) <tab:methods>

@fig:viz shows one round 6 episode in the LeRobot Dataset Visualizer, the course's tool for
inspecting recorded episodes: both camera videos with the joint state and action curves.
@fig:positions shows where the blocks start in five of the datasets. Round 1 placed the bridge
and the triangle far from their public test positions. Rounds 2–5 cover the public area with a
growing margin. Round 6 spreads all three blocks over the whole table. The coverage figures
made by the course's verification tool follow in @sec:dq.

#figure(
  grid(
    columns: 3, column-gutter: 4pt, row-gutter: 2pt,
    image("figures/positions_r1-default.png"), image("figures/positions_r2-evalarea.png"),
    image("figures/positions_r4.png"),
    text(size: 8pt)[(a) Round 1], text(size: 8pt)[(b) Round 2], text(size: 8pt)[(c) Round 4],
    image("figures/positions_r5b.png"), image("figures/positions_r6-table.png"), [],
    text(size: 8pt)[(d) Rounds 5a + 5b], text(size: 8pt)[(e) Round 6], [],
  ),
  caption: [Start positions of the blocks (green bridge, blue cylinder, red triangle) seen from
  above; y grows away from the arm base, which stands at (3.30, 0.35), below the plotted area.
  Squares: public test area of each block. Hollow circles: retry starts. Plotted from the
  `object_position` columns of the datasets.],
) <fig:positions>

#figure(
  image("figures/visualizer.png", width: 100%),
  caption: [One round 6 episode (`Eric8899/toy-blocks-r6-table`, episode 0) in the LeRobot Dataset
  Visualizer: front and wrist videos, joint state and action over time.],
) <fig:viz>

= Policy Training

== Model architecture

All policies are ACT @zhao2023act, as implemented in LeRobot 0.4.4 @cadene2024lerobot, with the
default configuration (@tab:act). The two camera images each pass through a ResNet-18 @he2016resnet
backbone pre-trained on ImageNet. A transformer encoder combines the image features with the
joint state and a latent style variable. The decoder predicts a chunk of 100 future actions. During training,
a conditional VAE encoder infers the style variable from the true action chunk. At test time it is
set to zero.

The policy executes all 100 actions of a chunk, 1.67 s, before it looks again. The model has
51.6 M parameters. It ignores the task text, so the wording (S-PROP) cannot change its behaviour.
We did not modify the architecture.

#figure(
  table(
    columns: (auto, 1fr, auto, 1fr),
    align: (left, left, left, left),
    top,
    table.header([Setting], [Value], [Setting], [Value]),
    hl,
    [Vision backbone], [ResNet-18, ImageNet weights], [Chunk size / executed steps], [100 / 100],
    [Transformer width / heads], [512 / 8], [Encoder / decoder layers], [4 / 1],
    [Feed-forward width, dropout], [3200, 0.1], [VAE encoder layers / latent], [4 / 32],
    [KL weight], [10], [Normalisation], [mean–std (state, images, actions)],
    [Temporal ensembling], [off], [Inputs / output], [state (9), 2 images / action (8)],
    top,
  ),
  caption: [ACT configuration (LeRobot defaults, unchanged).],
) <tab:act>

== Training procedure

All runs use `lerobot-train` on one NVIDIA RTX A5000 (24 GB) with the same recipe:
- AdamW, learning rate 1e-5 (backbone also 1e-5), weight decay 1e-4, gradient clipping at 10;
- constant learning rate, batch size 8, no image augmentation;
- seed 1000, a checkpoint every 20k steps.

The loss is the L1 error of the action chunk plus 10 × the KL term of the VAE. A run of 200k steps
takes about 7.3 h when the GPU is not shared (7.6 steps/s).

*Rounds 1–5.* Each dataset was trained from scratch for 200k steps (round 1: 100k; r5ab: 300k).
We compared datasets at equal step counts, and at more than one checkpoint, for two reasons.
First, the whole-hand position offset of a single checkpoint jumped by 0.4–1 cm between saves 20k
steps apart. That is as large as the tolerance of the bridge grasp. Second, before the damping
fix, round 4a's policy at 100k steps looked no better than round 2's (58/96 against 59/96 on our
± 5 cm test), yet at 200k steps it was the best policy so far (95/96).

*Round 6 (different procedure).* One pass over r56 takes about 650k steps at batch 8, more
than three times the budget of the earlier rounds. Instead of starting again, we continued
training from the round 5 policy (r5ab at 300k steps), with the same learning rate, batch size
and chunk length, in two stages:
+ Stage 1 trained on r56a for 240k steps. It could start while recording was still going on.
+ Stage 2 started from stage 1 and trained on r56 for 400k steps.

At each change of data the optimiser state was reset and the normalisation statistics were taken
from the new data. The checkpoint was chosen by a rule fixed before the training
(@sec:sealed). The rule picked stage 2 at 100k steps: 340k steps after r5ab, 640k in total.
Two runs from scratch serve as controls. `r56a_200k` (r56a, 200k steps) has the same recipe as
r5ab at 200k steps and one change, the data. `r56_200k` (r56, 200k steps) sees only 0.31 passes
over its data and reached 41/48 at 100k steps and 32/48 at 200k on our whole-table test, so the
earlier budget is not enough for four times the data.

= Experimental Results

All results below come from rollouts with the corrected course code (@sec:caveats). They use
4 parallel environments and the official success check, with a 60 s limit; a timeout counts as
a failure. The layouts depend only on the seed and the episode index, so two policies tested
with the same seed see the same 48 layouts, and we compare them episode by episode.

== Data quality analysis <sec:dq>

=== Axes, requirements and rationale

We checked all three axes. The first three specs in @tab:specs follow the public evaluation file
with a margin. The other four were added in later rounds, each one after a failure (@tab:rounds).
The cell sizes and minimum counts were chosen from what we had measured. The bridge grasp turned
from success to failure over about 4 cm of reach in round 1, so the cells are smaller than that.
For the lighting spec, simulated uniform sampling showed that 150 episodes fill every cell in
99 % of datasets.

#figure(
  table(
    columns: (auto, 1fr, 1.25fr),
    align: (left, left, left),
    top,
    table.header([Axis: spec file], [Requirement], [Why these values]),
    hl,
    [VB-POSE: `object_pose`], [public centre ± 5 cm, 3 × 3 cells, ≥ 3 per cell, each block], [Public file ± 3 cm plus 2 cm margin for the private config. The state machine succeeded in 45/48 episodes there before we chose it. Cells of 3.3 cm.],
    [V-AUG: `image_augmentation`], [2500–8000 intensity, 3000–6500 K; 4 × 3 bins, ≥ 3 per bin], [The public ranges. The recording default covers 2 of the 12 bins.],
    [S-PROP: `object_property`], [≥ 10 episodes per name and colour phrase], [The recording default (0.99/0.01) gave 0 colour-form episodes in round 1.],
    hl,
    [VB-POSE: `r3_green_far`], [bridge x 3.40–3.50, y 0.82–0.87; 6 cells, ≥ 25], [The round 2 policy failed where `object_pose` was met with only 7–21 demos per cell.],
    [VB-POSE: `r4_green`], [bridge x 3.40–3.52, y 0.77–0.90; 3 × 3, ≥ 5], [The far edge of our ± 5 cm test must lie inside the data, not on its rim.],
    [VB-POSE: `r5_area10`], [about 10 cm around each public centre; 3 × 3, ≥ 5], [The hand did not follow a block beyond the recorded area.],
    [VB-POSE: `r6_table`], [x 3.20–3.58, y 0.65–1.00 (cylinder from 3.22); 6 × 5 cells of about 6.3 × 7 cm, ≥ 5], [Holds every start position of both published configurations, up to the reach of the arm.],
    top,
  ),
  caption: [Specs (`my_specs/*.ttl`). VB-POSE: object position, V-AUG: lighting, S-PROP: colour references @gao2026stargen.],
) <tab:specs>

=== Verification results

@tab:verify lists the `store.py verify` result of each dataset (SHACL @shacl over the RDF store).
Round 1, "before", meets none of the three specs:
- pose: 3 of 27 cells, and the bridge and triangle cells are empty;
- lighting: 2 of 12 bins;
- wording: no colour phrases.

Round 2 meets all three. Each later dataset meets the specs of the rounds before it. Where we
checked it, each dataset fails the spec that the next round was written for, so every new spec
describes a real gap in the data before it is filled.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, center, center, center, center, center, center, center),
    top,
    table.header([Dataset], [Episodes], [`object_pose`], [`image_aug.`], [`object_prop.`], [`r3_far`], [`r4_green`], [`r5_area10`], [`r6_table`]),
    hl,
    [r1], [46], [3/27 #no], [2/12 #no], [3/6 #no], [], [], [], [],
    [r2], [152], [27/27 #ok], [12/12 #ok], [6/6 #ok], [0/6 #no], [], [], [],
    [r3], [265], [27/27 #ok], [12/12 #ok], [6/6 #ok], [6/6 #ok], [], [], [],
    [r4], [235], [27/27 #ok], [12/12 #ok], [6/6 #ok], [], [9/9 #ok], [22/27 #no], [],
    [r5ab], [558], [27/27 #ok], [12/12 #ok], [6/6 #ok], [], [9/9 #ok], [27/27 #ok], [35/90 #no],
    [r56], [2,201], [27/27 #ok], [12/12 #ok], [6/6 #ok], [], [9/9 #ok], [27/27 #ok], [90/90 #ok],
    top,
  ),
  caption: [Verification results: cells (or phrases) that reach the minimum / all cells, summed over
  the three blocks. Empty: not checked. r2 against `r3_far` is counted from its cell counts (7–21 < 25).],
) <tab:verify>

#figure(
  box(width: 86%, grid(
    columns: 2, column-gutter: 6pt, row-gutter: 3pt,
    image("figures/cov_r1_green.png"), image("figures/cov_r2_green.png"),
    text(size: 8pt)[(a) r1, `object_pose`], text(size: 8pt)[(b) r2, `object_pose`],
    image("figures/cov_r5ab_green_r6.png"), image("figures/cov_r56_green_r6.png"),
    text(size: 8pt)[(c) r5ab, `r6_table`], text(size: 8pt)[(d) r56, `r6_table`],
  )),
  caption: [Coverage figures of the bridge from `store.py verify`: episodes per cell, with
  cells under the minimum marked. (a, b) before and after round 2. (c, d) before and after round 6.],
) <fig:coverage>

=== Success inside and outside the covered area

The verification tells us where the data is. The tests in @tab:inout tell us whether the policy
works there. The same pattern shows in every round: inside the area of its demos the policy
almost always succeeds, and 6 cm beyond it, it fails.

The clearest case is Edge48. It keeps the layout of the blocks fixed and moves only the bridge,
in steps of 4 cm across the rim of the round 5 area. The round 5 policy succeeds 2 cm inside
the rim in 16 of 16 episodes and 6 cm outside it in 0 of 16. The rollout traces show why: the hand
stops at the rim of the recorded area instead of following the block. On the whole table the same
policy lifted the bridge in 9 of 9 episodes where the bridge started inside the round 5b area,
9 of 14 up to 3 cm outside, and 4 of 25 further out. After round 6 the same test layouts lie
inside the data, and the policy succeeds in 16 of 16 at every distance.

Covering one block is not enough. On the whole table, r5ab succeeded in only 6 of the 15 runs
whose bridge started in a covered cell, because the cylinder or the triangle lay outside its
data (@tab:inout). Only one table layout had all three blocks inside, and that one succeeded.

#figure(
  table(
    columns: (auto, auto, 1fr, auto, auto),
    align: (left, left, left, center, center),
    top,
    table.header([Policy (data)], [Test], [Where the test layouts lie], [Inside], [Outside]),
    hl,
    [r1 100k (r1)], [Public], [no run inside: r1 has no bridge or triangle demo there], [0/0], [0/48],
    [r2 200k (r2)], [Public], [all 48 runs inside], [45/48], [0/0],
    [r5ab 200k (r5ab)], [Edge48], [bridge 2 cm inside (16), 2 cm out (16), 6 cm out (16)], [16/16], [15/32 (0/16 at 6 cm)],
    [r5ab 200k (r5ab)], [Table], [all three blocks covered in 1 run; bridge covered in 15], [1/1; bridge: 6/15], [6/47; bridge: 1/33],
    [r5ab 200k (r5ab)], [RecPos (24)], [course recording positions: bridge 6–16 cm, triangle 3–13 cm outside], [—], [0/24],
    [r56 cont. 100k (r56)], [Edge48], [all 48 runs inside, the 6 cm-out bridge too], [48/48], [0/0],
    [r56 cont. 100k (r56)], [Table + Sealed T], [all 96 runs inside (seeds 42 and 6403)], [91/96], [0/0],
    top,
  ),
  caption: [Success inside and outside the area covered by the policy's training data, from
  `store.py compare` (except RecPos). A run is inside when every block starts in a cell of the
  dataset's position spec that holds at least the minimum number of demos (`object_pose` for r1
  and r2, `r5_area10` for Edge48, `r6_table` for Table). The "bridge" entries count only the
  bridge's cell.],
) <tab:inout>

=== Was the data sufficient, and what changed next

Meeting a spec was never enough to make the policy succeed. Round 2 met all three specs, and its
policy#super[†] still missed the bridge in cells that had demos. The reason was in the demos
themselves: every demo closed the gripper 0.9 cm short of the bridge. More demos in the same
place (round 3) did not help, because they repeated the same aim: at 200k steps r3 scores 42/48
on Public and r2 45/48. Round 4 fixed the aim and, with 75 retry
starts, taught the policy to go back after a miss. Round 5 added visual correction and widened
the area to 10 cm.

Each fix was checked in a rollout before the next round. The retry test starts just after a
missed bridge grasp. The policy trained with the retry demos (r4) succeeds in 15 of 24
episodes; the same data without them (r4a) succeeds in 0 of 24 (@fig:retry).

The round 5 policy then reached 47/48 within 10 cm of the public centres. On the whole table it
reached only 7/48. Since the private test uses other positions, round 6 covers the whole
reachable table. Its data is sufficient for our tests: the policy succeeds 44–48/48 on all of them.
Three of the four remaining sealed failures (@sec:sealed) involve the cylinder, not a gap in
coverage.

== Quantitative and qualitative results

=== Training loss

@fig:loss shows the training loss of every run. Rounds 1–5 end at 0.023–0.029. At equal steps
the loss is lower for smaller datasets: round 1 has 46 demos and passes over them 7.2 times in
100k steps. The loss does not predict success. The round 1 policy ends at 0.029 and succeeds in
0 of 48 public episodes. r5ab at 200k steps still has 0.032 and succeeds in 48 of 48.

In round 6 the two from-scratch controls stop at 0.040 (r56a) and 0.044 (r56) after 200k
steps, 0.60 and 0.31 passes over their data. The continued run stays below them throughout.
The loss jumps at each change of data: the new demos come from a wider area, and the optimiser
state and the normalisation are reset. It then falls again to 0.025 at 400k steps of stage 2. The
submitted checkpoint, stage 2 at 100k steps, has a loss of about 0.030.

#figure(
  image("figures/loss.png", width: 100%),
  caption: [Training loss (L1 + 10·KL, mean over 5k steps, log scale). (a) Rounds 1–5 from
  scratch, with the number of episodes. (b) The submitted lineage (r5ab → stage 1 on r56a →
  stage 2 on r56) on a cumulative step axis, with two controls trained from scratch.],
) <fig:loss>

=== Success rates

*Criterion.* An episode succeeds if the official check is met within 60 s. Each test runs 48
episodes (RecPos and Retry: 24) from a fixed seed, so every policy sees the same layouts. The
tests are listed below; all except Public are our own copies of the public evaluation file
(`my_eval/`), changed only in the start positions:
- Public: the course's public evaluation file, seed 42;
- Wide: as Public, with ± 5 cm ranges;
- Area10: the round 5b area, about ± 10 cm;
- Table: the whole table, as in round 6;
- RecPos: the course's recording positions;
- Probe48: places where round 5 had demos, in combinations that never occurred together;
- Edge48: the bridge moved across the rim of the round 5 area;
- Retry: the episode starts just after a missed bridge grasp.

In @tab:results, the jump from round 1 (0/48) to round 2 (45/48) comes mainly from the data:
no round 1 demo had the bridge or the triangle near their public positions.
From round 4 on, every policy reaches 48/48 on Public, and r4a, r5a and r5ab also on ± 5 cm.
Only our harder tests separate them. r5ab, the best
round 5 policy, is strong inside its area (Area10 47, Probe48 45) but fails on the whole table (7)
and at the recording positions (0/24). The round 6 control `r56a_200k` uses the same recipe as
r5ab at 200k with wider data. It raises Table from 7 to 47/48, but it drops two Public episodes
(46/48). Continued training on all round 6 data (r56) brings Public back to 48/48.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, center, center, center, center, center, center, center, center),
    top,
    table.header([Policy], [Steps], [Public], [Wide], [Area10], [Table], [Probe48], [Edge48 (N+F)], [RecPos], [Retry]),
    hl,
    [r1], [100k], [0], [], [], [], [], [], [], [],
    [r2], [200k], [45], [], [], [], [], [], [], [],
    [r3], [200k], [42], [], [], [], [], [], [], [],
    [r4a], [200k], [48], [48], [], [], [], [], [], [0/24],
    [r4], [200k], [48], [], [], [], [], [], [], [15/24],
    [r5a], [200k], [48], [48], [], [], [], [], [], [],
    [r5ab], [200k], [48], [48], [47], [7], [45], [31 (15/32)], [0/24], [],
    [r5ab], [300k], [48], [], [46], [], [], [], [], [],
    hl,
    [r56a, scratch], [200k], [46], [], [46], [47], [48], [43 (27/32)], [], [],
    [r56, scratch], [200k], [], [], [], [32], [], [], [], [],
    [*r56 cont. (submitted)*], [+340k], [*48*], [], [*46*], [*47*], [*48*], [*48 (32/32)*], [], [],
    [r56 cont.], [+440k], [48], [], [46], [48], [48], [46 (30/32)], [], [],
    [r56 cont.], [+640k], [48], [], [47], [47], [48], [48 (32/32)], [], [],
    top,
  ),
  caption: [Successful episodes out of 48 (RecPos, Retry: 24). Empty: not run. "+340k": steps after
  r5ab at 300k (stage 1 240k + stage 2 100k). Light test (public layouts with light outside the
  recorded ranges): r5ab 200k 48/48.],
) <tab:results>

=== Model selection and sealed tests <sec:sealed>

Our own tests are easy to over-fit when we pick checkpoints, so we wrote the selection rule into
`my_eval/ROUND6_RULES.md` (commit `d342d6f`) before the first round 6 rollout. A checkpoint
must reach Public ≥ 47/48 and Area10 ≥ 45/48. Its score is M = mean(Probe48, Edge48 N+F,
Table). It must beat the baseline (r5ab at 200k steps, M = 51.7 %) by at least 5 points, and
none of the three parts may fall more than 10 points below the baseline's. Ties within 2 points
go to the better weakest part, then to fewer steps.

Stage 2 at 100k and at 400k steps both scored M = 99.3 % with the same weakest part (Table,
97.9 %), so the rule chose 100k, which has fewer steps. One deviation is recorded in the rules
file: two checkpoints ran full tests while training was still running.

Four sealed tests were then run once each (@tab:sealed). They use new seeds or new lists of
layouts that we had not looked at before.

#figure(
  table(
    columns: (1fr, auto, auto, auto),
    align: (left, center, center, center),
    top,
    table.header([Sealed test (seed)], [r56 cont. 100k (submitted)], [r5ab 200k (baseline)], [r5ab 300k (control)]),
    hl,
    [P: new combinations in the old area (6401)], [48/48], [48/48], [48/48],
    [E: over the old rim (6402), N+F counted], [32/32], [14/32], [14/32],
    [T: whole table (6403)], [44/48], [6/48], [5/48],
    [Public file (6404)], [48/48], [48/48], [48/48],
    hl,
    [M = mean(P, E N+F, T)], [97.2 %], [52.1 %], [51.4 %],
    top,
  ),
  caption: [Sealed tests, run once per policy after the choice was committed (`c60f8cd`). On the
  same layouts, 56 episodes succeed only with the submitted policy and none only with the
  baseline. Difference in M: +45.1 points, 95 % bootstrap interval +40.3 to +49.7 (groups of
  layouts resampled together, seed 6501). The control differs from the baseline by −0.7 points
  (interval −4.9 to +3.5).],
) <tab:sealed>

Both goals of the rules are met: M rises by at least 5 points and Public stays at ≥ 47/48.
The control r5ab at 300k steps is the checkpoint that round 6 training started from. It has
100k more steps on the round 5 data than the baseline and changes nothing that we can measure
(M 51.4 %, T 5/48; on Edge it fails at 6 cm out exactly like the baseline). The from-scratch control `r56a_200k` has the same 200k steps as the baseline and
reaches Table 47/48 (@tab:results). So the gain comes from the round 6 data, not from more
training.

The submitted policy failed 4 of the 48 sealed whole-table episodes, all at the 60 s limit:
- three involve the cylinder:
  - a grasp pulled 3.8 cm towards the nearby triangle knocked the cylinder off the table;
  - in another episode the cylinder rolled 27 cm by itself after the start;
  - a third needed four grasps;
- the fourth had the bridge in the corner nearest the arm, (3.455, 0.664), where eight grasps
  missed by 3–6 cm.

=== Rollout screenshots

@fig:rollout shows a public-test episode of the submitted policy. @fig:retry shows the r4 policy
recovering from a missed grasp, a behaviour that only the retry starts taught.

#figure(
  image("figures/rollout_strip.jpg", width: 100%),
  caption: [Submitted policy, public test, episode 1 (front camera top, wrist camera bottom). It
  places the bridge (13 s), then the cylinder (26 s), then the triangle, and succeeds at 40 s.],
) <fig:rollout>

#figure(
  image("figures/retry.jpg", width: 92%),
  caption: [r4 at 200k steps, public test, episode 6: the fingers close on nothing, open again,
  grasp the bridge a second time and put it into the box. The policy trained on the same data
  without retry starts (r4a) never went back in the Retry test (0/24, r4: 15/24).],
) <fig:retry>

=== Further findings <sec:caveats>

*The damping bug and paired tests.* Until 2026-12-14 the course's rollout code drove the arm
with joint damping 4 and the gripper with 100, while the demos were recorded with 10. The arm
therefore moved differently from the demos. After the course staff fixed it (upstream
`60e3e6e`, merged by us as `04d0596`), we kept all demos and checkpoints and re-ran every
rollout that we report.

The same fix made the layouts depend only on the seed and the episode index. Before it, two
policies with the same seed shared only 4 of 48 layouts, so all earlier comparisons were unpaired.

*Visual correction.* We measured how much of a sideways hand offset is still there when the
gripper closes. The round 5a policy keeps 4 %, 5 % and 12 % of it (bridge, cylinder, triangle).
The round 4a policy keeps 103 %, 83 % and 72 %. The hover-offset demos taught the policy to look
and correct; the earlier policies could find the block from the joint angles alone, because
the arm always moved straight to it.

*Blocks close together.* `r56a_200k` failed 2 Public episodes. In both, the cylinder grasp was
pulled towards the triangle when the two lay less than 12 cm apart, by up to 4.46 cm. Such pairs
are common in the public layouts but rare in uniform whole-table demos. With continued training
on all data the largest pull on the public layouts shrank to 2.31, 1.56 and 0.93 cm at 100k,
200k and 400k steps of stage 2 (r5ab: 0.82 cm).

*Lighting and parallel environments.* The neighbouring environment copies add 1–2 % light to
the table. r5ab at 200k steps scored 47/48 on Area10 with 4 environments and 44/48 with one
environment. It scored 48/48 under light outside the recorded ranges.

= Discussion

*What worked.* Every round started from rollouts, not from loss or coverage figures. We saved
the hand and block trajectories of every episode and sorted each failure by its first error:
pushed, missed, or never reached. That is how we found the three problems that coverage cannot
show. The demos aimed 0.9 cm short of the bridge, never showed a recovery after a miss, and
never left the hand off target, so the policies never learned to look and correct. The verification specs were useful as a
contract for each new round: each spec stated a gap, the next round filled it, and verify
confirmed it before training (@tab:verify).

*What we learned.*
+ The policies interpolate but do not extrapolate. Success falls from 16/16 to 0/16 within
  8 cm of the rim of the recorded area, so coverage of the test area matters more than the
  number of demos.
+ More training does not replace data. 100k more steps on the round 5 data changed the sealed
  score by −0.7 points; the round 6 data raised it by 45 points.
+ States the policy will visit must be in the data. This covers misses (retry starts), hand
  offsets (hover offsets) and the first camera frame (recording from step 0).
+ One checkpoint per dataset is not evidence. Checkpoint noise of 0.4–1 cm is as large as the
  grasp tolerance. We compared at fixed steps, on paired layouts, with rules written before
  the results.
+ When the data grew four-fold, continuing from the previous policy worked better than
  starting again: 100k steps of stage 2 gave Table 47/48, while 200k steps from scratch on the
  same data gave 32/48.

*Challenges.*
- The course's damping bug invalidated two days of rollouts, and we re-ran every test that we
  report.
- Rendering needs RT cores. The lab's A5000 crashed Isaac Sim with driver 595, so all recording
  and testing ran on one local RTX 3060, one simulator at a time. A 48-episode test takes about
  40 min.
- Recording was slowed by image compression until we moved it to worker threads.
- The cloud machines were left running idle for about 8 h after the copy.

*Limitations and future work.*
- Everything is in simulation. The state machine reads the true poses, so the demos contain no
  perception noise.
- Our sealed tests are our own guesses at the private configuration.
- The remaining failures are physical: a cylinder grasp pulled towards a nearby triangle, a
  rolling cylinder, and the corner nearest the arm. More demos with blocks close together and
  near the arm, or a shorter action chunk with re-planning, would be the next steps.
- We used 2,201 demos. Whether far fewer would do, if they were placed where the policy fails,
  is an open question that the store's per-cell counts could help answer.

= Work Distribution

#figure(
  table(
    columns: (auto, 1fr, auto),
    align: (left, left, right),
    top,
    table.header([Member], [Tasks and responsibilities], [Share]),
    hl,
    [#members.at(0)], [#todo[TODO(group)]], [#todo[%]],
    [#members.at(1)], [#todo[TODO(group)]], [#todo[%]],
    [#members.at(2)], [#todo[TODO(group)]], [#todo[%]],
    hl,
    [Total], [], [100 %],
    top,
  ),
  caption: [Work distribution (to be filled in by the group).],
  placement: none,
) <tab:work>

#bibliography("refs.bib", style: "ieee", title: "References")

#pagebreak(weak: true)
#heading(numbering: none)[Appendix A: Reproducibility]

*Code.* The fork's branches `record-r6` and `hong` (commit `0b8968d`) hold the recording changes,
the specs (`my_specs/`), our tests (`my_eval/`) and the selection rules
(`my_eval/ROUND6_RULES.md`). All reported rollouts ran the course code at `04d0596`, which
includes the damping fix, together with these test files.

*Data and models.* The datasets are `Eric8899/toy-blocks-<round>` and the models
`Eric8899/act-toy-blocks-<round>-<steps>` on the Hugging Face Hub. The submitted model is
`Eric8899/act-toy-blocks-r56-cont-100k`, Hub commit `1069d1f4`; its weights file has SHA-256
`c2f019ae…`. Loading it needs all seven checkpoint files, including the two normaliser files.

*Logs.* Every rollout writes `outputs/rollout/<timestamp>.jsonl`, with one line per episode.
The main logs are listed below.

#figure(
  table(
    columns: (auto, auto, auto, auto, 1fr),
    align: (left, left, center, center, left),
    top,
    table.header([Policy], [Test], [Seed], [Result], [Log stamp(s)]),
    hl,
    [r56 cont. 100k (submitted)], [Public], [42], [48/48], [`20261215-223812`],
    [], [Table], [42], [47/48], [`20261215-211637`],
    [], [Edge48], [6302], [48/48], [`20261216-001059`],
    [], [Probe48], [6301], [48/48], [`20261216-013403`],
    [], [Area10], [42], [46/48], [`20261216-021147`],
    [], [Sealed P / E / T / Public], [6401–6404], [48 / 48 / 44 / 48], [`20261216-115120, -130759, -144135, -162116`],
    [r5ab 200k (baseline)], [Public], [42], [48/48], [`20261214-161243`],
    [], [Area10], [42], [47/48], [`20261214-165630`],
    [], [Table], [42], [7/48], [`20261214-181605`],
    [], [RecPos], [42], [0/24], [`20261214-191917`],
    [], [Probe48], [6301], [45/48], [`20261215-015625`],
    [], [Edge48], [6302], [31/48], [`20261215-024316`],
    [], [Sealed P / E / T / Public], [6401–6404], [48 / 30 / 6 / 48], [`20261216-122929, -134720, -152551, -165907`],
    [r5ab 300k (control)], [Sealed P / E / T / Public], [6401–6404], [48 / 30 / 5 / 48], [`20261216-173726, -181455, -190956, -200620`],
    [r56a 200k (scratch)], [Public / Table], [42], [46 / 47], [`20261215-203035, -160721`],
    [r56 200k (scratch)], [Table], [42], [32/48], [`20261216-033608`],
    [r4 200k / r4a 200k], [Retry], [42], [15/24 / 0/24], [`20261215-041749 / -034537`],
    [r1 100k / r2 200k / r3 200k], [Public], [42], [0 / 45 / 42], [`20261214-213348 / -204509 / -195145`],
    top,
  ),
  caption: [Rollout logs of the main results (`outputs/rollout/<stamp>.jsonl`).],
  placement: none,
)
