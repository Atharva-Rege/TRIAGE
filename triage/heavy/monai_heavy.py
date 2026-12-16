import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from triage.geometry import heavy_shape
from triage.heavy.nibio import NibIO

RECIPE = "monai_heavy.json"


def build_net(rec):
    from monai.networks.nets import SegResNetDS

    return SegResNetDS(spatial_dims=3, init_filters=int(rec["init_filters"]), in_channels=int(rec["in_channels"]), out_channels=int(rec["out_channels"]),
                       blocks_down=tuple(rec["blocks_down"]), dsdepth=int(rec["dsdepth"]))


def scale(x, rec):
    lo, hi = (float(v) for v in rec["hu"])
    return (x.clamp(lo, hi) - lo) / (hi - lo)


def foreground_bbox(x):
    nz = (x > 0).any(0)
    if not bool(nz.any()):
        return [[0, int(s)] for s in x.shape[1:]]
    out = []
    for a in range(3):
        ax = torch.nonzero(nz.sum(dim=tuple(b for b in range(3) if b != a)) > 0).reshape(-1)
        out.append([int(ax.min()), int(ax.max()) + 1])
    return out


def preprocess_array(img, spacing, rec, device, seg=None):
    x = scale(torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32)).to(device), rec)
    bbox = foreground_bbox(x)
    sl = tuple(slice(a, b) for a, b in bbox)
    x = x[(slice(None),) + sl]
    crop = [int(v) for v in x.shape[1:]]
    shape = heavy_shape(crop, spacing, rec["spacing"])
    x = F.interpolate(x[None], size=shape, mode="trilinear", align_corners=False)[0]
    props = {"shape_before_cropping": [int(v) for v in img.shape[1:]], "bbox_used_for_cropping": bbox, "shape_after_cropping_and_before_resampling": crop}
    if seg is None:
        return x, props
    s = torch.from_numpy(np.ascontiguousarray(seg)).to(device)[sl].float()
    s = F.interpolate(s[None, None], size=shape, mode="nearest-exact")[0, 0].to(torch.uint8)
    return x, props, s


class MonaiHeavy:
    def __init__(self, model_dir, fold=0, device="cuda", checkpoint="checkpoint_final.pth"):
        self.device = torch.device(device)
        self.rec = json.loads((Path(model_dir) / RECIPE).read_text())
        self.net = build_net(self.rec)
        state = torch.load(Path(model_dir) / f"fold_{int(fold)}" / checkpoint, map_location="cpu")
        self.net.load_state_dict(state["network_weights"])
        self.net = self.net.to(self.device).eval()
        self.patch = tuple(int(v) for v in self.rec["patch"])
        axes = [2, 3, 4]
        self.flips = [c for i in range(len(axes)) for c in itertools.combinations(axes, i + 1)]
        self.regions = False
        self.n_out = int(self.rec["out_channels"])
        self.labels = list(range(1, self.n_out))
        self.io = NibIO()
        self.p = SimpleNamespace(dataset_json={"file_ending": ".nii.gz", "channel_names": {str(i): "CT" for i in range(int(self.rec["in_channels"]))}},
                                 plans_manager=SimpleNamespace(image_reader_writer_class=NibIO))

    def plans_dict(self):
        return {"patch": list(self.patch), "spacing": [float(v) for v in self.rec["spacing"]], "reader": "NibabelIOWithReorient", "transpose": [0, 1, 2],
                "grid": "monai"}

    def params(self):
        return int(sum(t.numel() for t in self.net.parameters()))

    def read(self, files):
        return self.io.read_images([str(f) for f in files])

    @torch.inference_mode()
    def gpu_preprocess(self, img, props):
        x, extra = preprocess_array(img, [float(v) for v in props["spacing"]], self.rec, self.device)
        return x, {**props, **extra}

    def preprocess(self, img, props):
        x, props = self.gpu_preprocess(img, props)
        return x.cpu(), props

    def pad(self, data):
        diff = [max(p - s, 0) for p, s in zip(self.patch, data.shape[1:])]
        if not any(diff):
            return data, tuple(slice(None) for _ in diff)
        pads = []
        for d in reversed(diff):
            pads += [d // 2, d - d // 2]
        x = F.pad(data, pads, mode="constant", value=0.0)
        return x, tuple(slice(d // 2, d // 2 + s) for d, s in zip(diff, data.shape[1:]))

    def grid(self, shape, step=0.5):
        from monai.data.utils import dense_patch_slices
        from monai.inferers.utils import _get_scan_interval

        shape = tuple(int(v) for v in shape)
        interval = _get_scan_interval(shape, self.patch, 3, (1.0 - float(step),) * 3)
        return [tuple(int(s[0]) for s in sl) for sl in dense_patch_slices(shape, self.patch, interval, return_slice=False)]

    def gaussian(self, device):
        from monai.data.utils import compute_importance_map

        return compute_importance_map(self.patch, mode="gaussian", sigma_scale=0.125, device=torch.device(device))

    def crop(self, x, start):
        sl = (slice(None),) + tuple(slice(s, s + q) for s, q in zip(start, self.patch))
        return x[sl][None].to(self.device, non_blocking=True)

    def autocast(self):
        return torch.autocast(self.device.type, enabled=self.device.type == "cuda")

    @torch.inference_mode()
    def window(self, x, start):
        with self.autocast():
            return self.net(self.crop(x, start))[0]

    @torch.inference_mode()
    def mirrored(self, x, start, base):
        w = self.crop(x, start)
        out = base[None].clone()
        with self.autocast():
            for f in self.flips:
                out += torch.flip(self.net(torch.flip(w, f)), f)
        return out[0] / (len(self.flips) + 1)

    def predictor(self, mirror):
        def run(w):
            with self.autocast():
                out = self.net(w).float()
                if mirror:
                    for f in self.flips:
                        out += torch.flip(self.net(torch.flip(w, f)), f).float()
                    out /= len(self.flips) + 1
            return out

        return run

    def prob(self, logits):
        return torch.softmax(logits.float(), 0)

    def labels_in_crop(self, chan, crop, device):
        best = F.interpolate(chan(0).to(device).float()[None, None], size=crop, mode="trilinear", align_corners=False)[0, 0]
        seg = torch.zeros(crop, dtype=torch.uint8, device=device)
        for c in range(1, self.n_out):
            r = F.interpolate(chan(c).to(device).float()[None, None], size=crop, mode="trilinear", align_corners=False)[0, 0]
            m = r > best
            best = torch.where(m, r, best)
            seg[m] = c
        return seg

    def place(self, seg, props):
        full = torch.zeros([int(v) for v in props["shape_before_cropping"]], dtype=torch.uint8, device=seg.device)
        full[tuple(slice(int(a), int(b)) for a, b in props["bbox_used_for_cropping"])] = seg
        return full

    def export(self, logits, props):
        crop = [int(v) for v in props["shape_after_cropping_and_before_resampling"]]
        seg = self.labels_in_crop(lambda c: logits[c], crop, torch.device("cpu"))
        return self.place(seg, props).numpy()

    def export_gpu(self, logits, props, numpy=True):
        crop = [int(v) for v in props["shape_after_cropping_and_before_resampling"]]
        chan = logits if callable(logits) else (lambda c: logits[c])
        full = self.place(self.labels_in_crop(chan, crop, self.device), props)
        return full.cpu().numpy() if numpy else full

    def read_seg(self, path):
        seg, _ = self.io.read_seg(str(path))
        return seg[0]


def load_heavy(model_dir, fold=0, device="cuda", checkpoint=None):
    if (Path(model_dir) / RECIPE).exists():
        return MonaiHeavy(model_dir, fold, device, checkpoint or "checkpoint_final.pth")
    from triage.heavy.nnunet import NnunetHeavy

    return NnunetHeavy(model_dir, fold, device, checkpoint or "checkpoint_final.pth")
