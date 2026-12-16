import torch

from scout.grids import Grid, resample


def probs_from_logits(logits, ds, temperature=1.0):
    z = logits.float() / float(temperature)
    return torch.sigmoid(z) if ds == "brats" else torch.softmax(z, 0)


def upsample_probs(P, lo, hi, n=160, dtype=torch.float16):
    src = Grid.scout(lo, hi, n)
    shape = [int(h) - int(l) for l, h in zip(lo, hi)]
    dst = Grid(shape, [float(v) for v in lo], [1.0, 1.0, 1.0])
    out = torch.empty((P.shape[0],) + tuple(shape), dtype=dtype, device=P.device)
    for c in range(P.shape[0]):
        out[c] = resample(P[c].float(), src, dst, "linear").to(dtype)
    return out


def brats_labels(wt, tc, et):
    et = et >= 0.5
    tc = (tc >= 0.5) | et
    wt = (wt >= 0.5) | tc
    lab = torch.zeros(wt.shape, dtype=torch.uint8, device=wt.device)
    lab[wt] = 2
    lab[tc] = 1
    lab[et] = 3
    return lab


def labels_from_probs(P, ds):
    if ds == "brats":
        return brats_labels(P[0].float(), P[1].float(), P[2].float())
    return torch.argmax(P, 0).to(torch.uint8)


def paste_native(crop_lab, native_shape, lo, hi):
    out = torch.zeros(tuple(native_shape), dtype=crop_lab.dtype, device=crop_lab.device)
    out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = crop_lab
    return out
