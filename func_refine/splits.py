"""Lawful Support (S) / Correction (C) splitting for IID, grouped, and temporal data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold


@dataclass(frozen=True)
class SupportCalibrationSplit:
    """Disjoint support (S) and correction (C) index partition of an outer training set T."""

    support_idx: np.ndarray
    calibration_idx: np.ndarray
    fold_id: int
    split_type: str


def _validate_disjoint(s_idx: np.ndarray, c_idx: np.ndarray, n: int) -> None:
    if len(s_idx) == 0 or len(c_idx) == 0:
        raise ValueError(f"Empty partition: len(S)={len(s_idx)}, len(C)={len(c_idx)}")
    if np.intersect1d(s_idx, c_idx).size > 0:
        raise ValueError("Support S and correction C indices must be strictly disjoint.")
    if s_idx.min() < 0 or c_idx.min() < 0 or s_idx.max() >= n or c_idx.max() >= n:
        raise ValueError("Split indices out of bounds.")


def make_sc_splits(
    n_samples: int,
    *,
    task: Literal["regression", "binary", "multiclass"] = "regression",
    y: np.ndarray | None = None,
    n_splits: int = 5,
    split_type: Literal["iid", "group", "temporal"] = "iid",
    groups: np.ndarray | None = None,
    timestamps: np.ndarray | None = None,
    min_support_frac: float = 0.5,
    seed: int = 42,
) -> list[SupportCalibrationSplit]:
    """Construct lawful disjoint S / C partitions inside an outer training set T.

    - ``iid``: K-fold (stratified for classification when feasible), giving ~80/20 S/C for K=5.
    - ``group``: GroupKFold ensuring groups in S and C are strictly disjoint.
    - ``temporal``: Expanding past-only windows where max(time[S]) <= min(time[C]).
      Never uses random reverse-time rotations.
    """
    if n_samples < 4:
        raise ValueError(f"Need at least 4 training samples for S/C splitting, got {n_samples}.")

    splits: list[SupportCalibrationSplit] = []

    if split_type == "temporal":
        if timestamps is None:
            order = np.arange(n_samples, dtype=np.int64)
        else:
            ts = np.asarray(timestamps)
            if len(ts) != n_samples:
                raise ValueError("timestamps length mismatch.")
            order = np.argsort(ts, kind="mergesort")

        # Expanding windows: S is strictly earlier than C
        k = max(1, min(n_splits, n_samples // 4))
        start = max(2, int(np.floor(min_support_frac * n_samples)))
        edges = np.linspace(start, n_samples, k + 1, dtype=int)
        for fold_id in range(k):
            s_end = int(edges[fold_id])
            c_end = int(edges[fold_id + 1])
            if c_end <= s_end:
                continue
            s_idx = order[:s_end]
            c_idx = order[s_end:c_end]
            if timestamps is not None:
                ts = np.asarray(timestamps)
                if ts[s_idx].max() > ts[c_idx].min():
                    raise RuntimeError("Temporal split violated past-only ordering.")
            _validate_disjoint(s_idx, c_idx, n_samples)
            splits.append(
                SupportCalibrationSplit(
                    support_idx=np.asarray(s_idx, dtype=np.int64),
                    calibration_idx=np.asarray(c_idx, dtype=np.int64),
                    fold_id=fold_id,
                    split_type="temporal",
                )
            )
        if not splits:
            cut = max(2, int(0.8 * n_samples))
            splits.append(
                SupportCalibrationSplit(
                    support_idx=order[:cut],
                    calibration_idx=order[cut:],
                    fold_id=0,
                    split_type="temporal",
                )
            )
        return splits

    if split_type == "group":
        if groups is None:
            raise ValueError("groups must be provided when split_type='group'.")
        g = np.asarray(groups)
        if len(g) != n_samples:
            raise ValueError("groups length mismatch.")
        n_unique_groups = len(np.unique(g))
        k = max(2, min(n_splits, n_unique_groups))
        gkf = GroupKFold(n_splits=k)
        for fold_id, (s_idx, c_idx) in enumerate(gkf.split(np.zeros(n_samples), y, g)):
            if np.intersect1d(g[s_idx], g[c_idx]).size > 0:
                raise RuntimeError("Group split leaked group IDs between S and C.")
            _validate_disjoint(s_idx, c_idx, n_samples)
            splits.append(
                SupportCalibrationSplit(
                    support_idx=np.asarray(s_idx, dtype=np.int64),
                    calibration_idx=np.asarray(c_idx, dtype=np.int64),
                    fold_id=fold_id,
                    split_type="group",
                )
            )
        return splits

    # IID split
    k = max(2, min(n_splits, n_samples // 2))
    use_strat = False
    if task in ("binary", "multiclass") and y is not None:
        y_arr = np.asarray(y)
        _, counts = np.unique(y_arr, return_counts=True)
        if len(counts) >= 2 and counts.min() >= k:
            use_strat = True

    if use_strat:
        splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        raw_splits = splitter.split(np.zeros(n_samples), np.asarray(y))
    else:
        splitter = KFold(n_splits=k, shuffle=True, random_state=seed)
        raw_splits = splitter.split(np.zeros(n_samples))

    for fold_id, (s_idx, c_idx) in enumerate(raw_splits):
        _validate_disjoint(s_idx, c_idx, n_samples)
        splits.append(
            SupportCalibrationSplit(
                support_idx=np.asarray(s_idx, dtype=np.int64),
                calibration_idx=np.asarray(c_idx, dtype=np.int64),
                fold_id=fold_id,
                split_type="iid",
            )
        )
    return splits
