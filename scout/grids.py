import math

import numpy as np
import torch


class Grid:
    def __init__(self, shape, origin, step):
        self.shape = tuple(int(s) for s in shape)
        self.origin = np.asarray(origin, dtype=np.float64).reshape(-1)
        self.step = np.asarray(step, dtype=np.float64).reshape(-1)
        if len(self.shape) != len(self.origin) or len(self.shape) != len(self.step):
            raise ValueError("grid rank mismatch")

    @property
    def ndim(self):
        return len(self.shape)

    def __repr__(self):
        return f"Grid(shape={self.shape}, origin={self.origin.tolist()}, step={self.step.tolist()})"

    def to_dict(self):
        return {"shape": list(self.shape), "origin": self.origin.tolist(), "step": self.step.tolist()}

    @classmethod
    def from_dict(cls, d):
        return cls(d["shape"], d["origin"], d["step"])

    @classmethod
    def native(cls, shape):
        return cls(shape, [0.0] * len(shape), [1.0] * len(shape))

    @classmethod
    def box(cls, lo, hi, n):
        lo = np.asarray(lo, dtype=np.float64)
        hi = np.asarray(hi, dtype=np.float64)
        n = np.broadcast_to(np.asarray(n, dtype=np.float64), lo.shape)
        step = (hi - lo) / n
        origin = lo - 0.5 + 0.5 * step
        return cls(n.astype(int), origin, step)

    @classmethod
    def scout(cls, lo, hi, n=160):
        return cls.box(lo, hi, [n, n, n])

    @classmethod
    def gate(cls, lo, hi, n_inplane=64):
        lo = np.asarray(lo, dtype=np.float64)
        hi = np.asarray(hi, dtype=np.float64)
        nz = int(hi[0] - lo[0])
        step = np.array([1.0, (hi[1] - lo[1]) / n_inplane, (hi[2] - lo[2]) / n_inplane])
        origin = np.array([lo[0], lo[1] - 0.5 + 0.5 * step[1], lo[2] - 0.5 + 0.5 * step[2]])
        return cls([nz, n_inplane, n_inplane], origin, step)

    @classmethod
    def fusion(cls, lo, hi, ds=1):
        lo = np.asarray(lo, dtype=np.float64)
        hi = np.asarray(hi, dtype=np.float64)
        nz = int(hi[0] - lo[0])
        ny = int(math.ceil((hi[1] - lo[1]) / ds))
        nx = int(math.ceil((hi[2] - lo[2]) / ds))
        step = np.array([1.0, float(ds), float(ds)])
        origin = np.array([lo[0], lo[1] - 0.5 + 0.5 * ds, lo[2] - 0.5 + 0.5 * ds])
        return cls([nz, ny, nx], origin, step)

    def to_native(self, idx):
        idx = np.asarray(idx, dtype=np.float64)
        return self.origin + self.step * idx

    def from_native(self, coord):
        coord = np.asarray(coord, dtype=np.float64)
        return (coord - self.origin) / self.step

    def axis_coords(self, axis):
        return self.origin[axis] + self.step[axis] * np.arange(self.shape[axis])

    def native_extent(self):
        lo = self.origin - 0.5 * self.step + 0.5
        hi = self.origin + self.step * (np.asarray(self.shape) - 0.5) + 0.5
        return lo, hi

    def spacing_mm(self, native_spacing):
        return np.asarray(native_spacing, dtype=np.float64) * self.step

    def index_range(self, axis, lo_native, hi_native):
        a = (lo_native - 0.5 - self.origin[axis]) / self.step[axis] + 0.5
        b = (hi_native - 0.5 - self.origin[axis]) / self.step[axis] + 0.5
        i0 = max(0, int(math.floor(a)))
        i1 = min(self.shape[axis], int(math.ceil(b)))
        return i0, max(i0, i1)

    def slice_of(self, axis, native_index):
        return int(round((native_index - self.origin[axis]) / self.step[axis]))

    def plane(self, axis):
        keep = [a for a in range(3) if a != axis]
        return Grid([self.shape[a] for a in keep], [self.origin[a] for a in keep], [self.step[a] for a in keep])


def source_positions(src_origin, src_step, dst_origin, dst_step, n_out):
    j = np.arange(n_out, dtype=np.float64)
    return (dst_origin + dst_step * j - src_origin) / src_step


def interp_axis(t, axis, pos, mode="linear", fill=None):
    axis = axis % t.dim()
    n = t.shape[axis]
    pos_t = torch.as_tensor(pos, dtype=torch.float64, device=t.device)
    view = [1] * t.dim()
    view[axis] = -1
    if mode == "nearest":
        idx = torch.floor(pos_t + 0.5).long()
        out = torch.index_select(t, axis, idx.clamp(0, n - 1))
    elif mode == "linear":
        p0 = torch.floor(pos_t)
        w = (pos_t - p0).to(t.dtype if t.is_floating_point() else torch.float32)
        i0 = p0.long().clamp(0, n - 1)
        i1 = (p0.long() + 1).clamp(0, n - 1)
        a = torch.index_select(t, axis, i0)
        b = torch.index_select(t, axis, i1)
        if not a.is_floating_point():
            a = a.float()
            b = b.float()
        out = a + (b - a) * w.view(view)
    else:
        raise ValueError(mode)
    if fill is not None:
        invalid = (pos_t < -0.5) | (pos_t > n - 0.5)
        if bool(invalid.any()):
            m = invalid.view(view).expand_as(out)
            out = out.masked_fill(m, fill)
    return out


def resample(t, src, dst, mode="linear", fill=None, axes=None):
    nd = src.ndim
    if dst.ndim != nd:
        raise ValueError("grid rank mismatch")
    axes = list(range(nd)) if axes is None else axes
    out = t
    for a in axes:
        ta = t.dim() - nd + a
        same = src.shape[a] == dst.shape[a] and abs(src.origin[a] - dst.origin[a]) < 1e-9 and abs(src.step[a] - dst.step[a]) < 1e-9
        if same:
            continue
        pos = source_positions(src.origin[a], src.step[a], dst.origin[a], dst.step[a], dst.shape[a])
        out = interp_axis(out, ta, pos, mode, fill)
    return out


def resample_np(a, src, dst, mode="linear", fill=None, device="cpu"):
    t = torch.from_numpy(np.ascontiguousarray(a)).to(device)
    return resample(t, src, dst, mode, fill).cpu().numpy()


def bbox_of(mask):
    idx = np.nonzero(mask)
    if len(idx[0]) == 0:
        return None
    lo = np.array([int(i.min()) for i in idx])
    hi = np.array([int(i.max()) + 1 for i in idx])
    return lo, hi


def bbox_of_t(mask):
    nz = torch.nonzero(mask)
    if nz.numel() == 0:
        return None
    lo = nz.min(0).values.cpu().numpy()
    hi = nz.max(0).values.cpu().numpy() + 1
    return lo, hi


def clip_box(lo, hi, shape):
    lo = np.maximum(np.asarray(lo), 0)
    hi = np.minimum(np.asarray(hi), np.asarray(shape))
    return lo.astype(int), hi.astype(int)
