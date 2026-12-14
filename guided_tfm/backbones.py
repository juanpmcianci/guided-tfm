"""Device management and TFM backbone wrappers (TabPFN-v2, TabICL)."""

import os
import torch

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def get_device(preferred: str | None = None) -> str:
    """Resolve compute device: explicit arg / env -> CUDA -> MPS -> CPU."""
    req = preferred or os.environ.get("GUIDED_TFM_DEVICE")
    if req and req != "auto":
        return req
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync_device(device: str) -> None:
    """Synchronize accelerator before reading wall-clock timers."""
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()


def make_tfm_model(
    backbone: str,
    task: str,
    device: str,
    n_estimators: int = 2,
    seed: int = 42,
):
    """Instantiate a frozen pretrained TFM regressor or classifier."""
    bb = backbone.lower()
    if bb.startswith("tabpfn"):
        from tabpfn import TabPFNClassifier, TabPFNRegressor
        from tabpfn.constants import ModelVersion

        version_map = {
            "tabpfn": ModelVersion.V2,
            "tabpfn-v2": ModelVersion.V2,
            "tabpfn-v2.5": ModelVersion.V2_5,
            "tabpfn-v2.6": ModelVersion.V2_6,
            "tabpfn-v3": ModelVersion.V3,
            "tabpfn-v3.5": ModelVersion.V3_5,
            "tabpfn-v3.5-fast": ModelVersion.V3_5_FAST,
        }
        if bb not in version_map:
            raise ValueError(f"Unknown TabPFN variant: {backbone!r}. Valid: {list(version_map)}")
        cls = TabPFNRegressor if task == "regression" else TabPFNClassifier
        return cls.create_default_for_version(
            version_map[bb],
            device=device,
            n_estimators=n_estimators,
            random_state=seed,
            ignore_pretraining_limits=True,
        )
    if bb == "tabicl":
        from tabicl import TabICLClassifier, TabICLRegressor

        cls = TabICLRegressor if task == "regression" else TabICLClassifier
        return cls(
            n_estimators=n_estimators,
            device=device,
            use_amp=(device.startswith("cuda")),
            random_state=seed,
            verbose=False,
        )
    raise ValueError(f"Unknown backbone: {backbone!r}. Expected 'tabpfn' or 'tabicl'.")
