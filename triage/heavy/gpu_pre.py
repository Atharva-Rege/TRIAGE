import numpy as np
import torch
from scipy import ndimage
from scipy.ndimage import binary_fill_holes

from triage.heavy.nnunet import separate_z

_OPS = {}


def scalar(v, device):
    return torch.tensor(float(v), dtype=torch.float32, device=device)


def new_shape(shape, spacing, target):
    return [int(round(a / b * s)) for s, a, b in zip(shape, spacing, target)]


def zoom_op(n_in, n_out, device):
    key = (int(n_in), int(n_out), str(device))
    if key not in _OPS:
        eye = np.eye(n_in)
        m = np.stack([ndimage.zoom(eye[j], n_out / n_in, order=3, mode="nearest", grid_mode=True) for j in range(n_in)], 1)
        if m.shape != (n_out, n_in):
            raise ValueError(f"zoom operator shape {m.shape} for {n_in} -> {n_out}")
        _OPS[key] = torch.from_numpy(m).to(device)
    return _OPS[key]


def nearest_index(n, size, device):
    coords = float(n) / size * (torch.arange(size, dtype=torch.float64) + 0.5) - 0.5
    return torch.clamp(torch.floor(coords + 0.5).long(), 0, n - 1).to(device)


def resample_sep(v, shape, axis):
    m = v.movedim(axis, 0).double()
    planes = [a for a in range(3) if a != axis]
    a = zoom_op(m.shape[1], shape[planes[0]], m.device)
    b = zoom_op(m.shape[2], shape[planes[1]], m.device)
    r = torch.einsum("ia,sab->sib", a, m)
    r = torch.einsum("sib,jb->sij", r, b)
    lo = m.amin((1, 2), keepdim=True)
    hi = m.amax((1, 2), keepdim=True)
    r = torch.minimum(torch.maximum(r, lo), hi).float()
    if r.shape[0] != shape[axis]:
        r = r.index_select(0, nearest_index(r.shape[0], shape[axis], r.device))
    return r.movedim(0, axis)


def resample_3d(v, shape):
    d = v.double()
    r = d
    for a in range(3):
        op = zoom_op(r.shape[a], shape[a], r.device)
        r = torch.tensordot(op, r.movedim(a, 0), dims=([1], [0])).movedim(0, a)
    return r.clamp(float(d.min()), float(d.max())).float()


def resample_data(x, shape, spacing, target, force=None):
    if list(x.shape[1:]) == list(shape):
        return x
    sep, axis = separate_z(force, spacing, target)
    out = [resample_sep(x[c], shape, axis) if sep else resample_3d(x[c], shape) for c in range(x.shape[0])]
    return torch.stack(out)


def check_kwargs(cm):
    kw = cm.configuration.get("resampling_fn_data_kwargs", {})
    if cm.configuration.get("resampling_fn_data", "resample_data_or_seg_to_shape") != "resample_data_or_seg_to_shape":
        raise NotImplementedError(cm.configuration.get("resampling_fn_data"))
    if int(kw.get("order", 3)) != 3 or int(kw.get("order_z", 0)) != 0 or bool(kw.get("is_seg", False)):
        raise NotImplementedError(f"resampling kwargs {kw}")
    return kw.get("force_separate_z")


def gpu_preprocess(heavy, img, props):
    p = heavy.p
    pm, cm = p.plans_manager, p.configuration_manager
    force = check_kwargs(cm)
    props = dict(props)
    tf = [int(v) for v in pm.transpose_forward]
    x = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32)).to(heavy.device)
    x = x.permute(0, *[i + 1 for i in tf])
    spacing = [float(props["spacing"][i]) for i in tf]
    props["shape_before_cropping"] = tuple(int(v) for v in x.shape[1:])
    nz = (x != 0).any(0)
    if bool(nz.any()):
        bbox = []
        for a in range(3):
            ax = torch.nonzero(nz.sum(dim=tuple(b for b in range(3) if b != a)) > 0).reshape(-1)
            bbox.append([int(ax.min()), int(ax.max()) + 1])
    else:
        bbox = [[0, int(s)] for s in x.shape[1:]]
    sl = tuple(slice(a, b) for a, b in bbox)
    x = x[(slice(None),) + sl].contiguous()
    props["bbox_used_for_cropping"] = bbox
    props["shape_after_cropping_and_before_resampling"] = tuple(int(v) for v in x.shape[1:])
    fg = pm.foreground_intensity_properties_per_channel
    mask = None
    for c, scheme in enumerate(cm.normalization_schemes):
        if scheme == "CTNormalization":
            st = fg[str(c)]
            x[c] = (x[c].clamp(float(st["percentile_00_5"]), float(st["percentile_99_5"])) - float(st["mean"])) / scalar(max(float(st["std"]), 1e-8), x.device)
        elif scheme == "ZScoreNormalization":
            v = x[c].cpu().numpy()
            if cm.use_mask_for_norm[c]:
                if mask is None:
                    mask = binary_fill_holes(nz[sl].cpu().numpy())
                sel = v[mask]
                mean, std = sel.mean(), sel.std()
                m = torch.from_numpy(mask).to(x.device)
                x[c] = torch.where(m, (x[c] - float(mean)) / scalar(max(std, 1e-8), x.device), x[c])
            else:
                mean, std = v.mean(), v.std()
                x[c] = (x[c] - float(mean)) / scalar(max(std, 1e-8), x.device)
        elif scheme != "NoNormalization":
            raise NotImplementedError(scheme)
    target = [float(v) for v in cm.spacing]
    if len(target) < 3:
        target = [spacing[0]] + target
    shape = new_shape(x.shape[1:], spacing, target)
    return resample_data(x, shape, spacing, target, force), props
