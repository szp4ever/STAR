import torch
import torch.nn.functional as F


def compute_fmeasure(pred: torch.Tensor, target: torch.Tensor, beta2: float = 0.3) -> torch.Tensor:
    """Weighted F-measure (Fβ²), β²=0.3 is the SOD/polyp community standard."""
    pred_bin = (pred == 1).float()
    target_bin = (target == 1).float()
    tp = (pred_bin * target_bin).sum()
    fp = (pred_bin * (1 - target_bin)).sum()
    fn = ((1 - pred_bin) * target_bin).sum()
    prec = tp / (tp + fp).clamp(min=1e-6)
    rec = tp / (tp + fn).clamp(min=1e-6)
    return (1 + beta2) * prec * rec / (beta2 * prec + rec).clamp(min=1e-6)


def compute_mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred.float() - target.float()).abs().mean()


def compute_emeasure(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Enhanced-alignment measure (Eφ). Fan et al., IJCAI 2018."""
    pred_f = pred.float()
    target_f = target.float()
    mu_p = pred_f.mean()
    mu_t = target_f.mean()
    align = 2.0 * (pred_f - mu_p) * (target_f - mu_t) / (
        (pred_f - mu_p).pow(2) + (target_f - mu_t).pow(2) + 1e-6
    )
    enhanced = (align + 1).pow(2) / 4.0
    return enhanced.mean()


def compute_smeasure(pred: torch.Tensor, target: torch.Tensor, alpha: float = 0.5) -> torch.Tensor:
    """Structure measure (Sα). Fan et al., ICCV 2017."""
    pred_f = pred.float()
    target_f = target.float()

    def _object_score(p, g):
        mean_p = p.mean()
        mean_g = g.mean()
        std_p = p.std().clamp(min=1e-6)
        x = mean_g * (mean_p / std_p) + (1 - mean_g) * (1 - mean_p) / std_p
        return x.clamp(0, 1)

    # region-aware structural similarity
    s_obj = _object_score(pred_f, target_f)
    # simple region score via correlation
    mu_p, mu_t = pred_f.mean(), target_f.mean()
    sigma_p = pred_f.std().clamp(min=1e-6)
    sigma_t = target_f.std().clamp(min=1e-6)
    sigma_pt = ((pred_f - mu_p) * (target_f - mu_t)).mean()
    s_reg = sigma_pt / (sigma_p * sigma_t)
    return (alpha * s_obj + (1 - alpha) * s_reg).clamp(0, 1)


def compute_iou(pred: torch.Tensor, target: torch.Tensor, num_classes: int = 2) -> torch.Tensor:
    ious = []
    for cls in range(num_classes):
        p = (pred == cls)
        t = (target == cls)
        if not t.any():
            continue
        intersection = (p & t).sum().float()
        union = (p | t).sum().float()
        ious.append(intersection / union.clamp(min=1e-6))
    return torch.stack(ious).mean() if ious else torch.tensor(0.0)


def compute_dice(pred: torch.Tensor, target: torch.Tensor, num_classes: int = 2) -> torch.Tensor:
    dices = []
    for cls in range(num_classes):
        p = (pred == cls).float()
        t = (target == cls).float()
        if not t.any():
            continue
        dices.append(2 * (p * t).sum() / (p.sum() + t.sum()).clamp(min=1e-6))
    return torch.stack(dices).mean() if dices else torch.tensor(0.0)
