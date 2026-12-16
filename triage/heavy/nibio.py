import nibabel
import numpy as np
from nibabel.orientations import axcodes2ornt, io_orientation, ornt_transform


class NibIO:
    def read_images(self, files):
        images, props = [], None
        for f in files:
            im = nibabel.load(str(f))
            ro = im.as_reoriented(io_orientation(im.affine))
            if props is None:
                props = {"nibabel_stuff": {"original_affine": im.affine, "reoriented_affine": ro.affine},
                         "spacing": [float(v) for v in ro.header.get_zooms()[::-1]]}
            images.append(ro.get_fdata(dtype=np.float32).transpose((2, 1, 0))[None])
        return np.vstack(images).astype(np.float32, copy=False), props

    def read_seg(self, path):
        return self.read_images((path,))

    def write_seg(self, seg, path, props):
        seg = seg.transpose((2, 1, 0)).astype(np.uint8 if np.max(seg) < 255 else np.uint16, copy=False)
        nib = nibabel.Nifti1Image(seg, affine=props["nibabel_stuff"]["reoriented_affine"])
        back = ornt_transform(axcodes2ornt("RAS"), io_orientation(props["nibabel_stuff"]["original_affine"]))
        nibabel.save(nib.as_reoriented(back), str(path))
