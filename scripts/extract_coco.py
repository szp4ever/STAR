"""
scripts/extract_coco.py — Extract COCO 2017 train zip and link images.

Run after train2017.zip download completes:
    python scripts/extract_coco.py
"""
import json
import os
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("GNNLLAVA_DATA_ROOT", REPO / "datasets")) / "llava_instruct"
ZIP = DATA / "train2017.zip"
COCO_DIR = DATA / "train2017"
IMG_DIR = DATA / "images"
SUBSET_JSON = DATA / "llava_instruct_20k.json"


def check_zip():
    if not ZIP.exists():
        print(f"ERROR: {ZIP} not found. Run prepare_data.py first.")
        sys.exit(1)
    size = ZIP.stat().st_size
    expected = 19_578_000_000
    if size < expected * 0.99:
        print(f"WARNING: zip may be incomplete ({size/1e9:.2f}GB / {expected/1e9:.2f}GB)")
        ans = input("Continue anyway? [y/N] ").strip().lower()
        if ans != "y":
            sys.exit(1)
    print(f"  zip: {size/1e9:.2f}GB  OK")


def extract():
    if COCO_DIR.exists():
        n = len(list(COCO_DIR.glob("*.jpg")))
        if n > 100_000:
            print(f"  already extracted: {n} images")
            return
        print(f"  partial extraction ({n} images), re-extracting...")
    else:
        COCO_DIR.mkdir(parents=True, exist_ok=True)

    print(f"  extracting {ZIP} → {COCO_DIR} ...")
    with zipfile.ZipFile(ZIP, "r") as zf:
        members = [m for m in zf.namelist() if m.endswith(".jpg")]
        print(f"  {len(members)} images to extract")
        for i, m in enumerate(members):
            zf.extract(m, DATA)
            if (i + 1) % 10000 == 0:
                print(f"  {i+1}/{len(members)} ...")
    print(f"  extraction complete")

    # remove zip to save space
    ZIP.unlink()
    print(f"  removed zip")


def link_images():
    IMG_DIR.mkdir(exist_ok=True)
    if not SUBSET_JSON.exists():
        print(f"  WARNING: {SUBSET_JSON} not found, skipping image linking")
        return

    data = json.load(open(SUBSET_JSON, encoding="utf-8"))
    needed = {item["image"] for item in data if "image" in item}
    print(f"  linking {len(needed)} images ...")

    linked = missing = 0
    for fname in needed:
        src = COCO_DIR / fname
        dst = IMG_DIR / fname
        if dst.exists():
            linked += 1
            continue
        if src.exists():
            try:
                os.symlink(src.resolve(), dst)
            except Exception:
                import shutil
                shutil.copy2(src, dst)
            linked += 1
        else:
            missing += 1

    print(f"  linked: {linked}  missing: {missing}")
    if missing > 0:
        print(f"  WARNING: {missing} images not found in COCO dir")


if __name__ == "__main__":
    print("=== Step 1: Check zip ===")
    check_zip()

    print("\n=== Step 2: Extract ===")
    extract()

    print("\n=== Step 3: Link images for 20K subset ===")
    link_images()

    print("\n=== Done ===")
    n = len(list(COCO_DIR.glob("*.jpg")))
    print(f"  {n} images in {COCO_DIR}")
    print(f"  {len(list(IMG_DIR.iterdir()))} images linked in {IMG_DIR}")
    print()
    print("Ready to run smoke test:")
    print("  python scripts/smoke_test_vqa.py")
