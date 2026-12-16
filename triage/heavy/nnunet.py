import itertools

import numpy as np
import torch
import torch.nn.functional as F

ANISO = 3.0


def separate_z(force, current, new):
    def lowres(sp):
        return np.where(max(sp) / np.asarray(sp, dtype=np.float64) == 1)[0]

    if force is not None:
        sep, axis = bool(force), (lowres(current) if force else None)
    elif max(current) / min(current) > ANISO:
        sep, axis = True, lowres(current)
    elif max(new) / min(new) > ANISO:
        sep, axis = True, lowres(new)
    else:
        sep, axis = False, None
    if axis is None or len(axis) != 1:
        return False, None
    return sep, int(axis[0])


def resample_linear(v, shape, sep, axis):
    shape = [int(a) for a in shape]
    if list(v.shape) == shape:
        return v
    if not sep:
        return F.interpolate(v[None, None], size=shape, mode="trilinear", align_corners=False)[0, 0]
    vm = v.movedim(axis, 0)
    inplane = [shape[i] for i in range(3) if i != axis]
    r = F.interpolate(vm[:, None], size=inplane, mode="bilinear", align_corners=False)[:, 0]
    n = vm.shape[0]
    if n != shape[axis]:
        coords = float(n) / shape[axis] * (torch.arange(shape[axis], dtype=torch.float64) + 0.5) - 0.5
        idx = torch.clamp(torch.floor(coords + 0.5).long(), 0, n - 1).to(r.device)
        r = r.index_select(0, idx)
    return r.movedim(0, axis)


class NnunetHeavy:
    def __init__(self, model_dir, fold=0, device="cuda", checkpoint="checkpoint_final.pth"):
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

        self.device = torch.device(device)
        p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True, perform_everything_on_device=True, device=self.device,
                            verbose=False, allow_tqdm=False)
        p.initialize_from_trained_model_folder(str(model_dir), use_folds=(int(fold),), checkpoint_name=checkpoint)
        getattr(p.network, "_orig_mod", p.network).load_state_dict(p.list_of_parameters[0])
        self.p = p
        self.net = p.network.to(self.device).eval()
        self.patch = tuple(int(v) for v in p.configuration_manager.patch_size)
        axes = [a + 2 for a in (p.allowed_mirroring_axes or ())]
        self.flips = [c for i in range(len(axes)) for c in itertools.combinations(axes, i + 1)]
        self.regions = bool(p.label_manager.has_regions)
        self.n_out = int(p.label_manager.num_segmentation_heads)
        self.labels = [int(v) for v in p.label_manager.foreground_labels]

    def plans_dict(self):
        pm, cm = self.p.plans_manager, self.p.configuration_manager
        return {"patch": list(self.patch), "spacing": [float(v) for v in cm.spacing], "reader": pm.plans.get("image_reader_writer", "SimpleITKIO"),
                "transpose": [int(v) for v in pm.transpose_forward]}

    def params(self):
        return int(sum(t.numel() for t in self.net.parameters()))

    def read(self, files):
        return self.p.plans_manager.image_reader_writer_class().read_images([str(f) for f in files])

    def preprocess(self, img, props):
        p = self.p
        pre = p.configuration_manager.preprocessor_class(verbose=False)
        r = pre.run_case_npy(img, None, props, p.plans_manager, p.configuration_manager, p.dataset_json)
        return torch.from_numpy(np.ascontiguousarray(r[0])).float(), (r[2] if len(r) == 3 else props)

    def pad(self, data):
        from acvl_utils.cropping_and_padding.padding import pad_nd_image

        x, revert = pad_nd_image(data, self.patch, "constant", {"value": 0}, True, None)
        return x, tuple(revert[1:])

    def grid(self, shape, step=0.5):
        from nnunetv2.inference.sliding_window_prediction import compute_steps_for_sliding_window

        steps = compute_steps_for_sliding_window(tuple(int(v) for v in shape), self.patch, float(step))
        return [tuple(int(v) for v in s) for s in itertools.product(*steps)]

    def gaussian(self, device):
        from nnunetv2.inference.sliding_window_prediction import compute_gaussian

        return compute_gaussian(self.patch, sigma_scale=1.0 / 8, value_scaling_factor=10, device=torch.device(device))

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

    def prob(self, logits):
        return torch.sigmoid(logits.float()) if self.regions else torch.softmax(logits.float(), 0)

    def export(self, logits, props):
        from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape

        p = self.p
        return convert_predicted_logits_to_segmentation_with_correct_shape(logits.cpu(), p.plans_manager, p.configuration_manager, p.label_manager, props,
                                                                           return_probabilities=False)

    def export_gpu(self, logits, props, numpy=True):
        p = self.p
        cm = p.configuration_manager
        kw = cm.configuration.get("resampling_fn_probabilities_kwargs", {})
        if int(kw.get("order", 1)) != 1 or int(kw.get("order_z", 0)) != 0:
            raise NotImplementedError(f"GPU export supports order 1, order_z 0, got {kw}")
        tf = list(p.plans_manager.transpose_forward)
        new_sp = [float(props["spacing"][i]) for i in tf]
        crop = [int(v) for v in props["shape_after_cropping_and_before_resampling"]]
        cur_sp = [float(v) for v in cm.spacing] if len(cm.spacing) == len(crop) else [new_sp[0], *[float(v) for v in cm.spacing]]
        sep, axis = separate_z(kw.get("force_separate_z"), cur_sp, new_sp)
        chan = logits if callable(logits) else (lambda c: logits[c])
        if self.regions:
            seg = torch.zeros(crop, dtype=torch.uint8, device=self.device)
            for i, c in enumerate(p.label_manager.regions_class_order):
                seg[resample_linear(chan(i).to(self.device).float(), crop, sep, axis) > 0] = int(c)
        else:
            best = resample_linear(chan(0).to(self.device).float(), crop, sep, axis)
            seg = torch.zeros(crop, dtype=torch.uint8, device=self.device)
            for c in range(1, self.n_out):
                r = resample_linear(chan(c).to(self.device).float(), crop, sep, axis)
                m = r > best
                best = torch.where(m, r, best)
                seg[m] = c
        full = torch.zeros([int(v) for v in props["shape_before_cropping"]], dtype=torch.uint8, device=self.device)
        full[tuple(slice(int(a), int(b)) for a, b in props["bbox_used_for_cropping"])] = seg
        full = full.permute(*[int(v) for v in p.plans_manager.transpose_backward])
        return full.cpu().numpy() if numpy else full

    def read_seg(self, path):
        seg, _ = self.p.plans_manager.image_reader_writer_class().read_seg(str(path))
        return seg[0]
