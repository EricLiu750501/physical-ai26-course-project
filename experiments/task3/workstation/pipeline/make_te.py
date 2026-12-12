"""Copy a LeRobot ACT checkpoint and enable temporal ensembling (coeff 0.01, one action per inference)."""
import json
import shutil
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
for f in src.iterdir():
    if f.is_file():
        shutil.copy2(f, dst / f.name)
cfg = json.loads((dst / "config.json").read_text())
cfg["temporal_ensemble_coeff"] = 0.01
cfg["n_action_steps"] = 1
(dst / "config.json").write_text(json.dumps(cfg, indent=4) + "\n")
print(f"TE checkpoint written to {dst}")
