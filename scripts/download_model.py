"""
scripts/download_model.py — Download llava-hf/llava-1.5-7b-hf with resume support.

Uses requests + streaming to avoid OOM on large safetensors shards.
Resumes automatically if interrupted.

Run:
    conda activate gnn-kg-token
    python scripts/download_model.py
"""
import os
import sys
import requests
from pathlib import Path
from tqdm import tqdm

BASE = "https://hf-mirror.com/llava-hf/llava-1.5-7b-hf/resolve/main"
LOCAL = Path("models/llava-1.5-7b-hf")
LOCAL.mkdir(parents=True, exist_ok=True)

CHUNK = 8 * 1024 * 1024   # 8 MB chunks — safe for 8GB RAM

FILES = [
    # small files first
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "added_tokens.json",
    "chat_template.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
    # large shards
    "model-00001-of-00003.safetensors",
    "model-00002-of-00003.safetensors",
    "model-00003-of-00003.safetensors",
]

EXPECTED_SIZES = {
    "model-00001-of-00003.safetensors": 4_990_000_000,
    "model-00002-of-00003.safetensors": 4_990_000_000,
    "model-00003-of-00003.safetensors": 3_500_000_000,
}


def download_file(url: str, dest: Path, min_size: int = 1000):
    """Download with resume support via Range header."""
    existing = dest.stat().st_size if dest.exists() else 0

    # check if already complete
    if existing >= min_size:
        print(f"  skip (complete): {dest.name}  ({existing/1e6:.1f} MB)")
        return

    headers = {}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
        print(f"  resuming {dest.name} from {existing/1e6:.1f} MB ...")
    else:
        print(f"  downloading {dest.name} ...")

    with requests.get(url, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0)) + existing

        mode = "ab" if existing > 0 else "wb"
        with open(dest, mode) as f, tqdm(
            total=total, initial=existing,
            unit="B", unit_scale=True, desc=dest.name[:35],
        ) as bar:
            for chunk in r.iter_content(chunk_size=CHUNK):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))

    final_size = dest.stat().st_size
    print(f"  done: {dest.name}  ({final_size/1e6:.1f} MB)")


if __name__ == "__main__":
    for fname in FILES:
        dest = LOCAL / fname
        min_size = EXPECTED_SIZES.get(fname, 100)
        url = f"{BASE}/{fname}"
        try:
            download_file(url, dest, min_size=min_size)
        except Exception as e:
            print(f"  ERROR on {fname}: {e}")
            sys.exit(1)

    print("\nAll files downloaded to:", LOCAL.resolve())
