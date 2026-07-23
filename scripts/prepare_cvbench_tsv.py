"""
Convert CV-Bench parquet files to VLMEvalKit-compatible tsv format.

VLMEvalKit expects tsv with columns:
  index, question, A, B, C, D, answer, image (base64)

Run:
    python scripts/prepare_cvbench_tsv.py
"""
import base64
import os
import pandas as pd
from pathlib import Path

LMU = Path(os.environ.get("LMUData", "/hy-tmp/LMUData"))
CVBENCH_DIR = LMU / "CV-Bench"


def convert(parquet_path: Path, out_tsv: Path):
    df = pd.read_parquet(parquet_path)
    rows = []
    for i, row in df.iterrows():
        # Decode image bytes to base64
        img_bytes = row["image"]["bytes"] if isinstance(row["image"], dict) else row["image"]
        img_b64 = base64.b64encode(img_bytes).decode("utf-8")

        # Parse choices list -> A B C D
        choices = row["choices"]
        a = str(choices[0]) if len(choices) > 0 else ""
        b = str(choices[1]) if len(choices) > 1 else ""
        c = str(choices[2]) if len(choices) > 2 else ""
        d = str(choices[3]) if len(choices) > 3 else ""

        # answer is like "(C)" -> extract letter
        ans_raw = str(row["answer"]).strip()
        if ans_raw.startswith("(") and ans_raw.endswith(")"):
            answer = ans_raw[1]
        else:
            answer = ans_raw

        rows.append({
            "index":    row["idx"],
            "question": row["question"],
            "A":        a,
            "B":        b,
            "C":        c,
            "D":        d,
            "answer":   answer,
            "image":    img_b64,
        })

    out_df = pd.DataFrame(rows)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_tsv, sep="\t", index=False)
    print(f"Saved {len(out_df)} rows -> {out_tsv}")


if __name__ == "__main__":
    convert(CVBENCH_DIR / "test_2d.parquet", LMU / "CV-Bench-2D.tsv")
    convert(CVBENCH_DIR / "test_3d.parquet", LMU / "CV-Bench-3D.tsv")
    print("Done.")
