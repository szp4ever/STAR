"""scripts/verify_data.py — Verify 20K subset and image availability."""
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("GNNLLAVA_DATA_ROOT", REPO / "datasets")) / "llava_instruct"
SUBSET = DATA / "llava_instruct_20k.json"
IMG_DIR = DATA / "train2017"

data = json.load(open(SUBSET, encoding="utf-8"))
print(f"samples: {len(data)}")
print(f"keys: {list(data[0].keys())}")
print(f"image: {data[0]['image']}")
print(f"human: {data[0]['conversations'][0]['value'][:80]}")
print(f"gpt:   {data[0]['conversations'][1]['value'][:80]}")

imgs = {d["image"] for d in data}
print(f"\nunique images: {len(imgs)}")

# check how many images are already extracted
if IMG_DIR.exists():
    extracted = {f.name for f in IMG_DIR.glob("*.jpg")}
    found = imgs & extracted
    missing = imgs - extracted
    print(f"extracted so far: {len(extracted)}")
    print(f"subset images found: {len(found)}/{len(imgs)}")
    print(f"subset images missing: {len(missing)}")
else:
    print("train2017 dir not found yet")
