"""Grid of last front-camera frames (cropped around the storage box) for a list of episodes, labelled, so block
placement can be checked by eye. Usage: box_grid.py <dataset_root> <out.png> <ep,ep,...|a-b> [cols] [scale]"""
import sys
from pathlib import Path

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from PIL import Image, ImageDraw

CROP = (330, 170, 640, 400)  # front camera, box region (box sits right of the robot base)
root, out = Path(sys.argv[1]), Path(sys.argv[2])
spec = sys.argv[3]
episodes = list(range(int(spec.split("-")[0]), int(spec.split("-")[1]) + 1)) if "-" in spec else [int(e) for e in spec.split(",")]
cols = int(sys.argv[4]) if len(sys.argv) > 4 else 4
scale = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
w, h = round((CROP[2] - CROP[0]) * scale), round((CROP[3] - CROP[1]) * scale)
rows = (len(episodes) + cols - 1) // cols
sheet = Image.new("RGB", (cols * (w + 4), rows * (h + 18)), "white")
for k, ep in enumerate(episodes):
    ds = LeRobotDataset(repo_id=f"local/{root.name}", root=root, episodes=[ep], video_backend="pyav")
    img = Image.fromarray((ds[len(ds) - 1]["observation.images.front"].permute(1, 2, 0).numpy() * 255).astype("uint8"))
    x, y = (k % cols) * (w + 4), (k // cols) * (h + 18)
    sheet.paste(img.crop(CROP).resize((w, h)), (x, y + 16))
    ImageDraw.Draw(sheet).text((x + 2, y + 2), f"ep {ep}", fill="black")
out.parent.mkdir(parents=True, exist_ok=True)
sheet.save(out)
print(out, sheet.size)
