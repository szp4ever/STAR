"""
scripts/prepare_data.py — Download and prepare training data.

Downloads:
  1. LLaVA-Instruct-150K annotation JSON (from HF)
  2. COCO 2017 train images ZIP (from COCO official, ~18GB)
     OR a smaller subset via HF datasets

Run once before training:
    conda activate gnn-kg-token
    python scripts/prepare_data.py
"""
import json
import os
import sys
import zipfile
import urllib.request
from pathlib import Path
from tqdm import tqdm

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

REPO = Path(__file__).resolve().parents[1]
DATA_PARENT = Path(os.environ.get("GNNLLAVA_DATA_ROOT", REPO / "datasets"))
DATA_DIR = DATA_PARENT / "llava_instruct"
DATA_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR = DATA_DIR / "train2017"
IMG_DIR.mkdir(exist_ok=True)


# ── progress bar for urllib ──────────────────────────────────
class _Progress(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file(url: str, dest: Path, desc: str = ""):
    if dest.exists():
        print(f"  already exists: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with _Progress(unit="B", unit_scale=True, miniters=1, desc=desc) as t:
        urllib.request.urlretrieve(url, dest, reporthook=t.update_to)


# ── 1. LLaVA-Instruct-150K annotations ──────────────────────
def download_llava_instruct():
    json_path = DATA_DIR / "llava_instruct_150k.json"
    if json_path.exists():
        print(f"Annotations already exist: {json_path}")
        return json_path

    print("Downloading LLaVA-Instruct-150K annotations from HF...")
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(
        repo_id="liuhaotian/LLaVA-Instruct-150K",
        filename="llava_instruct_150k.json",
        local_dir=str(DATA_DIR),
        repo_type="dataset",
    )
    print(f"  saved to: {path}")
    return Path(path)


# ── 2. 20K subset ────────────────────────────────────────────
def make_20k_subset(full_json: Path, out: Path, n: int = 20000, seed: int = 42):
    if out.exists():
        data = json.load(open(out, encoding="utf-8"))
        print(f"Subset already exists: {out} ({len(data)} samples)")
        return data

    import random
    random.seed(seed)
    data = json.load(open(full_json, encoding="utf-8"))
    data = [d for d in data if len(d.get("conversations", [])) == 2 and "image" in d]
    subset = random.sample(data, min(n, len(data)))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(subset, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(subset)}-sample subset to {out}")
    return subset


# ── 3. COCO 2017 train images (ZIP, ~18GB) ───────────────────
def download_coco_zip():
    """Download COCO 2017 train images as a single ZIP and extract."""
    zip_path = DATA_DIR / "train2017.zip"
    coco_dir = DATA_DIR / "train2017"

    if coco_dir.exists() and len(list(coco_dir.glob("*.jpg"))) > 100:
        print(f"COCO images already extracted: {coco_dir}")
        return coco_dir

    # download ZIP
    url = "http://images.cocodataset.org/zips/train2017.zip"
    print(f"Downloading COCO 2017 train images (~18GB)...")
    print(f"  from: {url}")
    download_file(url, zip_path, desc="COCO train2017.zip")

    # extract
    print(f"Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR)
    print(f"  extracted to: {coco_dir}")

    # remove zip to save space
    zip_path.unlink()
    print("  removed zip file")
    return coco_dir


# ── 4. Symlink images to expected path ───────────────────────
def link_images(coco_dir: Path, subset: list):
    """Create symlinks from datasets/llava_instruct/images/ → COCO dir."""
    needed = {item["image"] for item in subset if "image" in item}
    missing = 0
    for fname in needed:
        src = coco_dir / fname
        dst = IMG_DIR / fname
        if dst.exists():
            continue
        if src.exists():
            try:
                os.symlink(src.resolve(), dst)
            except Exception:
                import shutil
                shutil.copy2(src, dst)
        else:
            missing += 1

    print(f"Images linked: {len(needed)-missing}/{len(needed)}  missing: {missing}")


if __name__ == "__main__":
    print("=== Step 1: LLaVA-Instruct-150K annotations ===")
    full_json = download_llava_instruct()

    print("\n=== Step 2: 20K subset ===")
    subset = make_20k_subset(full_json, DATA_DIR / "llava_instruct_20k.json")

    print("\n=== Step 3: COCO 2017 train images ===")
    coco_dir = download_coco_zip()

    print("\n=== Step 4: Link images ===")
    link_images(coco_dir, subset)

    print("\n=== Done ===")
    print("Ready to train:")
    print("  python train_vqa.py --config configs/vqa_llava15.py --work_dir work_dirs/vqa --run_name run1")
