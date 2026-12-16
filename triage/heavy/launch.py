"""Run an nnU-Net v2 entry point (``module:function``) in the heavy model's environment.

With ``SCOUT_PATCH_PATHS=1`` the nnU-Net paths are re-read from the environment (U-Mamba's bundled nnunetv2 caches them at import).
``SCOUT_NUM_EPOCHS`` and ``SCOUT_BATCH_SIZE`` optionally override the trainer's epoch count and the plans' batch size.
Usage: python -m triage.heavy.launch nnunetv2.inference.predict_from_raw_data:predict_entry_point -i IN -o OUT ...
"""
import importlib
import os
import sys

if os.environ.get("SCOUT_PATCH_PATHS") == "1":
    import nnunetv2.paths as _paths

    _paths.nnUNet_raw = os.environ["nnUNet_raw"]
    _paths.nnUNet_preprocessed = os.environ["nnUNet_preprocessed"]
    _paths.nnUNet_results = os.environ["nnUNet_results"]

if os.environ.get("SCOUT_NUM_EPOCHS"):
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer as _T

    import functools

    _orig_init = _T.__init__

    @functools.wraps(_orig_init)
    def _init(self, *a, **k):
        _orig_init(self, *a, **k)
        self.num_epochs = int(os.environ["SCOUT_NUM_EPOCHS"])

    _T.__init__ = _init

if os.environ.get("SCOUT_BATCH_SIZE"):  # opt-in: override the plans' batch size
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer as _TB

    import functools

    _orig_init_b = _TB.__init__

    @functools.wraps(_orig_init_b)
    def _init_b(self, *a, **k):
        _orig_init_b(self, *a, **k)
        self.configuration_manager.configuration["batch_size"] = int(os.environ["SCOUT_BATCH_SIZE"])
        print("SCOUT_BATCH_SIZE override: batch_size =", self.configuration_manager.batch_size)

    _TB.__init__ = _init_b


def main():
    target = sys.argv[1]
    mod, fn = target.split(":")
    sys.argv = [target] + sys.argv[2:]
    getattr(importlib.import_module(mod), fn)()


if __name__ == "__main__":
    main()
