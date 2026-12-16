import torch
import torch.nn.functional as F


def soft_dice_loss(prob, target, skip_first=False, eps=1e-5):
    if skip_first:
        prob, target = prob[:, 1:], target[:, 1:]
    dims = (2, 3, 4)
    inter = (prob * target).sum(dims)
    den = prob.sum(dims) + target.sum(dims)
    dice = (2 * inter + eps) / (den + eps)
    return 1.0 - dice.mean()


def seg_loss(logits, target, multilabel):
    logits = logits.float()
    if multilabel:
        ce = F.binary_cross_entropy_with_logits(logits, target)
        prob = torch.sigmoid(logits)
        return ce + soft_dice_loss(prob, target)
    logp = F.log_softmax(logits, 1)
    ce = -(target * logp).sum(1).mean()
    return ce + soft_dice_loss(logp.exp(), target, skip_first=True)


def deep_supervision_loss(out, target, multilabel, weights=(1.0, 0.5, 0.25)):
    t80 = F.adaptive_avg_pool3d(target, out["ds80"].shape[-3:])
    t40 = F.adaptive_avg_pool3d(target, out["ds40"].shape[-3:])
    ws = list(weights)
    loss = ws[0] * seg_loss(out["logits"], target, multilabel)
    loss = loss + ws[1] * seg_loss(out["ds80"], t80, multilabel)
    loss = loss + ws[2] * seg_loss(out["ds40"], t40, multilabel)
    return loss / sum(ws)


def hard_dice(logits, target, multilabel):
    if multilabel:
        pred = torch.sigmoid(logits) > 0.5
        tgt = target > 0.5
        k0 = 0
    else:
        k = logits.shape[1]
        pred = F.one_hot(logits.argmax(1), k).permute(0, 4, 1, 2, 3).bool()
        tgt = F.one_hot(target.argmax(1), k).permute(0, 4, 1, 2, 3).bool()
        k0 = 1
    dims = (2, 3, 4)
    inter = (pred & tgt).sum(dims).float()
    den = pred.sum(dims).float() + tgt.sum(dims).float()
    d = torch.where(den > 0, 2 * inter / den.clamp_min(1), torch.ones_like(den))
    return d[:, k0:].mean(0)
