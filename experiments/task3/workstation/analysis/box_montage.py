"""Visual check of box placements: first and last front-camera frame of selected episodes, side by side, one row
per episode, labelled. Usage: box_montage.py <dataset_root> <out.png> <ep,ep,...> [crop x0,y0,x1,y1]"""
import sys
from pathlib import Path

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from PIL import Image, ImageDraw

root, out = Path(sys.argv[1]), Path(sys.argv[2])
episodes = [int(e) for e in sys.argv[3].split(",")]
crop = tuple(int(v) for v in sys.argv[4].split(",")) if len(sys.argv) > 4 else None
rows = []
for ep in episodes:
    ds = LeRobotDataset(repo_id=f"local/{root.name}", root=root, episodes=[ep], video_backend="pyav")
    tiles = []
    for i in (0, len(ds) - 1):
        img = Image.fromarray((ds[i]["observation.images.front"].permute(1, 2, 0).numpy() * 255).astype("uint8"))
        tiles.append(img.crop(crop) if crop else img)
    w, h = tiles[0].size
    row = Image.new("RGB", (2 * w + 4, h + 16), "white")
    for k, t in enumerate(tiles):
        row.paste(t, (k * (w + 4), 16))
    ImageDraw.Draw(row).text((2, 2), f"{root.name} ep {ep}: first | last frame", fill="black")
    rows.append(row)
sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height + 4 for r in rows)), "white")
y = 0
for r in rows:
    sheet.paste(r, (0, y))
    y += r.height + 4
out.parent.mkdir(parents=True, exist_ok=True)
sheet.save(out)
print(out, sheet.size)
