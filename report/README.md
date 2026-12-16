# Course project report (Typst)

Build (Typst 0.15 or newer):

```bash
typst compile report/main.typ report/<group-id>_cp_report.pdf
```

The PDF must stay at 15 pages or fewer, references and appendix included.

Still to fill in by the group:

- `group-id` and `members` at the top of `main.typ`;
- the work-distribution table in Section 6 (tasks and percentages that sum to 100 %);
- `figures/visualizer.png`: a screenshot of one episode of `Eric8899/toy-blocks-r6-table` in the
  LeRobot Dataset Visualizer (the file in the repo is a placeholder).

Red bold text in the PDF marks every place that still needs input.

Sources of the figures: `loss.png` from the training logs; `positions_*.png` from the dataset
cards; `cov_*.png` from `scripts/store.py verify` (`stores/<repo>/figures/`); `scene.jpg`,
`rollout_strip.jpg` and `retry.jpg` from rollout videos of the submitted and the r4 policy.
