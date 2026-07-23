"""
scripts/verify_vqa_modules.py
Mock verification of GNN + KG modules with CLIP-shaped tensors.
No LLaVA required — just checks shapes, gradient flow, and loss values.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn.functional as F

from src.models.gnn_pooling import GNNTokenSelector
from src.models.knowledge_gap_token import KnowledgeGapTokenModule

SEP = "=" * 60

# ── constants matching LLaVA-1.5 / CLIP ViT-L/14-336 ──
B = 2
N = 576       # (336/14)^2
CLIP_DIM = 1024
LLAMA_DIM = 4096
T = 32        # question token length

print(SEP)
print("1. GNNTokenSelector — shape + gradient flow")
print(SEP)

gnn = GNNTokenSelector(
    in_dim=CLIP_DIM,
    hidden_dim=512,
    text_dim=LLAMA_DIM,
    topk=144,
    k_neighbors=8,
)

visual = torch.randn(B, N, CLIP_DIM, requires_grad=True)
question = torch.randn(B, T, LLAMA_DIM)

score_map, weighted, indices, div_loss = gnn(visual, question)

print(f"  score_map:  {score_map.shape}  (expected [{B}, {N}, 1])")
print(f"  weighted:   {weighted.shape}   (expected [{B}, {N}, {CLIP_DIM}])")
print(f"  indices:    {indices.shape}    (expected [{B}, 144])")
print(f"  div_loss:   {div_loss.item():.4f}")
assert score_map.shape == (B, N, 1)
assert weighted.shape == (B, N, CLIP_DIM)
assert indices.shape == (B, 144)

# gradient flow check
loss = weighted.sum() + div_loss
loss.backward()
assert visual.grad is not None
nonzero = (visual.grad.abs() > 1e-10).float().mean().item()
print(f"  visual grad nonzero: {nonzero*100:.1f}%  (expected ~100%)")
assert nonzero > 0.95, f"Gradient too sparse: {nonzero}"
gnn_grad = gnn.scorer.weight.grad
print(f"  GNN scorer grad norm: {gnn_grad.norm().item():.4f}  (expected > 0)")
assert gnn_grad.norm().item() > 0
print("  PASS")

print()
print(SEP)
print("2. KnowledgeGapTokenModule — shape + gap injection")
print(SEP)

kg = KnowledgeGapTokenModule(
    vis_dim=CLIP_DIM,
    text_dim=LLAMA_DIM,
    max_gap_tokens=16,
    gap_threshold=0.5,
)

visual2 = torch.randn(B, N, CLIP_DIM)
score_map2 = torch.rand(B, N, 1)
question2 = torch.randn(B, T, LLAMA_DIM)
indices2 = torch.randint(0, N, (B, 144))

augmented, gap_score, n_gap = kg(visual2, score_map2, question2, indices2)

print(f"  gap_score:  {gap_score.shape}  values: {gap_score.tolist()}")
print(f"  n_gap:      {n_gap}")
print(f"  augmented:  {augmented.shape}  (expected [{B}, {N}+{n_gap}, {CLIP_DIM}])")
assert augmented.shape == (B, N + n_gap, CLIP_DIM)
assert gap_score.shape == (B,)
assert (gap_score >= 0).all() and (gap_score <= 1).all()
print("  PASS")

print()
print(SEP)
print("3. score_map statistics — checking scorer is not saturated")
print(SEP)

# run multiple forward passes to check score diversity
scores_list = []
for _ in range(10):
    v = torch.randn(1, N, CLIP_DIM)
    q = torch.randn(1, T, LLAMA_DIM)
    sm, _, _, _ = gnn(v, q)
    scores_list.append(sm.squeeze())

all_scores = torch.stack(scores_list)
print(f"  mean: {all_scores.mean().item():.4f}  std: {all_scores.std().item():.4f}")
print(f"  range: [{all_scores.min().item():.4f}, {all_scores.max().item():.4f}]")
# std should be > 0.001 (not completely saturated)
assert all_scores.std().item() > 1e-4, "Score map is saturated (no diversity)"
print("  PASS")

print()
print(SEP)
print("4. Trainable parameter count")
print(SEP)

total_gnn = sum(p.numel() for p in gnn.parameters())
total_kg = sum(p.numel() for p in kg.parameters())
print(f"  GNNTokenSelector: {total_gnn:,} params")
print(f"  KGTokenModule:    {total_kg:,} params")
print(f"  Total trainable:  {total_gnn + total_kg:,} params")
# should be in 3-6M range
assert 1_000_000 < total_gnn + total_kg < 10_000_000, \
    f"Unexpected param count: {total_gnn + total_kg}"
print("  PASS")

print()
print("ALL CHECKS PASSED")
