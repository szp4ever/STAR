"""
scripts/smoke_test_llava.py
End-to-end smoke test after model download completes.
Verifies: model loads, GNN hook works, forward pass runs, gradient flows.

Run after download:
    python scripts/smoke_test_llava.py
"""
import sys, os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import torch
from mmengine.config import Config

from src.utils.paths import resolve_pretrained_model_path

_cfg = Config.fromfile(str(REPO / "configs" / "vqa_llava15.py"))
MODEL_PATH = resolve_pretrained_model_path(
    cli=os.environ.get("GNNLLAVA_MODEL_PATH"),
    cfg=_cfg,
)
SEP = "=" * 60


def check_model_files():
    from pathlib import Path
    required = [
        "config.json", "tokenizer.json", "tokenizer.model",
        "model-00001-of-00003.safetensors",
        "model-00002-of-00003.safetensors",
        "model-00003-of-00003.safetensors",
    ]
    missing = [f for f in required if not (Path(MODEL_PATH) / f).exists()]
    if missing:
        print(f"[SKIP] Model files not yet downloaded: {missing}")
        print("       Run again after download completes.")
        sys.exit(0)
    print("  Model files: OK")


print(SEP)
print("0. Check model files")
print(SEP)
check_model_files()

print()
print(SEP)
print("1. Load GNNLLaVA (4-bit NF4)")
print(SEP)

from src.models.gnn_llava import GNNLLaVA

model = GNNLLaVA.from_pretrained(
    model_path=MODEL_PATH,
    gnn_topk=144,
    gnn_k_neighbors=8,
    gnn_hidden_dim=512,
    max_gap_tokens=16,
    load_4bit=True,
)
print(f"  Model loaded OK")
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"  Trainable: {trainable:,} / {total:,} ({100*trainable/total:.3f}%)")

print()
print(SEP)
print("2. Inference (no GNN, uniform weights = vanilla LLaVA baseline)")
print(SEP)

from PIL import Image
import requests
from io import BytesIO

# use a simple test image
url = "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/280px-PNG_transparency_demonstration_1.png"
try:
    img = Image.open(BytesIO(requests.get(url, timeout=5).content)).convert("RGB")
except Exception:
    img = Image.new("RGB", (336, 336), color=(128, 128, 128))
    print("  (using blank image — network unavailable)")

processor = model.processor
prompt = "USER: <image>\nWhat is in this image?\nASSISTANT:"
inputs = processor(text=prompt, images=img, return_tensors="pt").to("cuda", torch.float16)

model.eval()
with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=50, do_sample=False)

n_in = inputs["input_ids"].shape[1]
answer = processor.tokenizer.decode(out[0, n_in:], skip_special_tokens=True).strip()
print(f"  Answer: {answer[:100]}")
assert len(answer) > 0, "Empty answer!"
print("  PASS")

print()
print(SEP)
print("3. Training forward + gradient flow (GNN active)")
print(SEP)

model.train()
# mock a batch
B = 1
inputs_train = processor(
    text="USER: <image>\nDescribe this image.\nASSISTANT: It shows a colorful pattern.",
    images=img,
    return_tensors="pt",
).to("cuda", torch.float16)

input_ids = inputs_train["input_ids"]
pixel_values = inputs_train["pixel_values"]
attention_mask = inputs_train["attention_mask"]

# labels: mask prompt, supervise answer
labels = input_ids.clone()
labels[0, :40] = -100  # rough mask

outputs = model(
    input_ids=input_ids,
    pixel_values=pixel_values,
    attention_mask=attention_mask,
    labels=labels,
)
loss = outputs.loss
print(f"  loss: {loss.item():.4f}")
assert not torch.isnan(loss), "NaN loss!"

loss.backward()

gnn_grad = model.gnn_selector.scorer.weight.grad
print(f"  GNN scorer grad norm: {gnn_grad.norm().item():.4f}")
assert gnn_grad.norm().item() > 0, "GNN has no gradient!"
print("  PASS")

print()
print(SEP)
print("ALL CHECKS PASSED — ready to train")
print(SEP)
print()
print("Next step:")
print("  python train_vqa.py --config configs/vqa_llava15.py --work_dir work_dirs/vqa --run_name run1")
