"""
scripts/smoke_test_vqa.py — End-to-end pipeline smoke test.

Run after model download completes:
    conda activate gnn-kg-token
    python scripts/smoke_test_vqa.py
"""
import sys, os, torch
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from mmengine.config import Config
from PIL import Image
from src.models.gnn_llava import GNNLLaVA
from src.utils.paths import resolve_pretrained_model_path

_cfg = Config.fromfile(str(REPO / "configs" / "vqa_llava15.py"))
MODEL_PATH = resolve_pretrained_model_path(
    cli=os.environ.get("GNNLLAVA_MODEL_PATH"),
    cfg=_cfg,
)
SEP = "=" * 60

# ── 0. file check ────────────────────────────────────────────
print(SEP)
print("0. Checking model files")
print(SEP)
required = [
    "config.json", "tokenizer.json", "tokenizer.model",
    "model-00001-of-00003.safetensors",
    "model-00002-of-00003.safetensors",
    "model-00003-of-00003.safetensors",
]
for f in required:
    fp = Path(MODEL_PATH) / f
    ok = fp.exists() and fp.stat().st_size > 100
    print(f"  {'OK  ' if ok else 'MISS'} {f}  ({fp.stat().st_size/1e9:.2f} GB)" if fp.exists() else f"  MISS {f}")
    assert ok, f"Missing: {f}"
print("  PASS")

# ── 1. load ──────────────────────────────────────────────────
print()
print(SEP)
print("1. Loading GNNLLaVA (4-bit NF4)")
print(SEP)
model = GNNLLaVA.from_pretrained(
    model_path=MODEL_PATH,
    load_4bit=True,
    gnn_topk=144,
    gnn_hidden_dim=512,
    max_gap_tokens=16,
)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
print(f"  Trainable: {trainable:,} / {total:,} ({100*trainable/total:.3f}%)")
print(f"  VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")
assert 1_000_000 < trainable < 15_000_000
print("  PASS")

# ── 2. training forward ──────────────────────────────────────
print()
print(SEP)
print("2. Forward pass (train mode)")
print(SEP)
model.train()
processor = model.processor
img = Image.new("RGB", (336, 336), color=(128, 64, 32))
prompt      = "USER: <image>\nWhat color is this?\nASSISTANT: The image is brownish."
prompt_only = "USER: <image>\nWhat color is this?\nASSISTANT:"

enc  = processor(text=prompt,      images=img, return_tensors="pt")
encq = processor(text=prompt_only, images=img, return_tensors="pt")
plen = encq["input_ids"].shape[1]

input_ids      = enc["input_ids"].cuda()
pixel_values   = enc["pixel_values"].cuda().half()
attention_mask = enc["attention_mask"].cuda()
labels         = enc["input_ids"].clone().cuda()
labels[:, :plen] = -100

with torch.cuda.amp.autocast():
    outputs = model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        attention_mask=attention_mask,
        labels=labels,
    )
loss = outputs.loss
print(f"  loss: {loss.item():.4f}")
assert torch.isfinite(loss) and loss.item() > 0
print("  PASS")

# ── 3. backward ──────────────────────────────────────────────
print()
print(SEP)
print("3. Backward pass (GNN gradient)")
print(SEP)
loss.backward()
g = model.gnn_selector.scorer.weight.grad
assert g is not None and g.norm().item() > 0
print(f"  GNN scorer grad norm: {g.norm().item():.4f}")
print("  PASS")

# ── 4. inference ─────────────────────────────────────────────
print()
print(SEP)
print("4. Inference (generate)")
print(SEP)
model.eval()
inputs2 = processor(
    text="USER: <image>\nDescribe briefly.\nASSISTANT:",
    images=img, return_tensors="pt"
)
inputs2 = {k: v.cuda() for k, v in inputs2.items()}
inputs2["pixel_values"] = inputs2["pixel_values"].half()

with torch.inference_mode():
    out = model.generate(**inputs2, max_new_tokens=20, do_sample=False)

n_in   = inputs2["input_ids"].shape[1]
answer = processor.tokenizer.decode(out[0, n_in:], skip_special_tokens=True).strip()
print(f"  Generated: '{answer}'")
assert len(answer) > 0
print("  PASS")

# ── summary ──────────────────────────────────────────────────
print()
print(SEP)
print("ALL SMOKE TESTS PASSED")
print(SEP)
print(f"VRAM peak: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
print()
print("Next step:")
print("  python train_vqa.py --config configs/vqa_llava15.py --work_dir work_dirs/vqa --run_name run1")
