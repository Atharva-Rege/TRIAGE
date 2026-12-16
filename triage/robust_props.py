import json
import sys
from concurrent.futures import ProcessPoolExecutor
from os.path import join


def job(args):
    reader_name, cid, files = args
    import nnunetv2
    from nnunetv2.preprocessing.cropping.cropping import crop_to_nonzero
    from nnunetv2.utilities.find_class_by_name import recursive_find_python_class

    cls = recursive_find_python_class(join(nnunetv2.__path__[0], "imageio"), reader_name, "nnunetv2.imageio")
    img, props = cls().read_images(files)
    data, _, bbox = crop_to_nonzero(img, None)
    return cid, {"bbox": [[int(a), int(b)] for a, b in bbox], "crop_shape": [int(v) for v in data.shape[1:]], "spacing": [float(v) for v in props["spacing"]],
                 "shape_before": [int(v) for v in img.shape[1:]]}


def main(path):
    job_spec = json.load(open(path))
    out = {}
    with ProcessPoolExecutor(int(job_spec["workers"])) as ex:
        for cid, p in ex.map(job, [(job_spec["reader"], c, f) for c, f in job_spec["cases"].items()]):
            out[cid] = p
    with open(job_spec["out"], "w") as f:
        json.dump(out, f)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
