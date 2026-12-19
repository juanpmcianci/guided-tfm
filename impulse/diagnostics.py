"""Zero-leakage Diagnostic Layer & Paired-Bootstrap Overfitting Gate for Impulse-T1.

Runs on CPU in ~20-50ms per dataset on inner-validation predictions and schema metadata:
1. Input & Coverage Audit: context coverage, minority-class count in context, wide-D truncation,
   detected text/datetime columns, split regime, and train-vs-val covariate shift.
2. Paired Bootstrap 1-SE Overfitting Gate: resamples inner-val predictions (B=200) to compute
   mean gain, SE, and p_win = P(candidate beats baseline), rejecting noisy TTFT/blend updates.
3. Calibration, Extrapolation & Overfit-Gap Audit: checks ECE/Brier, pred_std/y_std, out-of-range
   regression predictions, train-vs-val overfit ratio, and NaN/Inf guards.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score


def score_predictions(
    y_true: np.ndarray,
    pred: np.ndarray,
    task: str,
    binary_metric: str = "roc_auc",
    n_classes: int = 2,
) -> float:
    if task == "regression":
        return float(np.sqrt(np.mean((y_true - pred) ** 2)))
    if n_classes == 2 and binary_metric == "roc_auc":
        try:
            if len(np.unique(y_true)) == 2:
                return float(1.0 - roc_auc_score(y_true, pred[:, 1]))
        except Exception:
            pass
    p = np.clip(pred, 1e-7, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return float(log_loss(y_true, p, labels=list(range(n_classes))))


def paired_bootstrap_gate(
    y_val: np.ndarray,
    pred_base: np.ndarray,
    pred_cand: np.ndarray,
    *,
    task: str,
    binary_metric: str = "roc_auc",
    n_classes: int = 2,
    n_boot: int = 200,
    min_p_win: float = 0.85,
    min_se_z: float = 1.0,
    min_rel_gain: float = 0.001,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap significance test on inner-validation predictions.

    Returns dict with:
      accepted (bool), base_loss, cand_loss, delta_mean, delta_se, z_score, p_win, rel_gain
    """
    base_loss = score_predictions(y_val, pred_base, task, binary_metric, n_classes)
    cand_loss = score_predictions(y_val, pred_cand, task, binary_metric, n_classes)
    point_delta = base_loss - cand_loss  # positive = candidate is better
    rel_gain = point_delta / max(abs(base_loss), 1e-9)

    if point_delta <= 0 or rel_gain < min_rel_gain:
        return dict(
            accepted=False,
            base_loss=base_loss,
            cand_loss=cand_loss,
            delta_mean=point_delta,
            delta_se=0.0,
            z_score=0.0,
            p_win=0.0,
            rel_gain=rel_gain,
            reason="NO_POINT_GAIN",
        )

    n = len(y_val)
    rng = np.random.default_rng(seed)

    # Fast exact vectorized bootstrap for RMSE and log_loss; resampled metric for ROC-AUC
    if task == "regression":
        sq_base = (y_val - pred_base) ** 2
        sq_cand = (y_val - pred_cand) ** 2
        idx = rng.integers(0, n, size=(n_boot, n))
        b_base = np.sqrt(sq_base[idx].mean(axis=1))
        b_cand = np.sqrt(sq_cand[idx].mean(axis=1))
        deltas = b_base - b_cand
    elif n_classes == 2 and binary_metric == "roc_auc":
        deltas = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            ii = rng.integers(0, n, size=n)
            yb = y_val[ii]
            if len(np.unique(yb)) < 2:
                deltas[b] = 0.0
                continue
            lb = 1.0 - roc_auc_score(yb, pred_base[ii, 1])
            lc = 1.0 - roc_auc_score(yb, pred_cand[ii, 1])
            deltas[b] = lb - lc
    else:
        pb = np.clip(pred_base, 1e-7, 1.0)
        pb = pb / pb.sum(axis=1, keepdims=True)
        pc = np.clip(pred_cand, 1e-7, 1.0)
        pc = pc / pc.sum(axis=1, keepdims=True)
        ll_base = -np.log(pb[np.arange(n), y_val.astype(int)])
        ll_cand = -np.log(pc[np.arange(n), y_val.astype(int)])
        idx = rng.integers(0, n, size=(n_boot, n))
        deltas = ll_base[idx].mean(axis=1) - ll_cand[idx].mean(axis=1)

    d_mean = float(np.mean(deltas))
    d_se = float(np.std(deltas, ddof=1)) + 1e-12
    z_score = d_mean / d_se
    p_win = float(np.mean(deltas > 0))
    accepted = bool((p_win >= min_p_win) and (z_score >= min_se_z) and (rel_gain >= min_rel_gain))
    reason = "ACCEPTED" if accepted else f"REJECTED_LOW_CONF(p={p_win:.2f},z={z_score:.2f})"
    return dict(
        accepted=accepted,
        base_loss=base_loss,
        cand_loss=cand_loss,
        delta_mean=d_mean,
        delta_se=d_se,
        z_score=z_score,
        p_win=p_win,
        rel_gain=rel_gain,
        reason=reason,
    )


def prediction_health(y_val: np.ndarray, pred: np.ndarray, task: str) -> dict[str, float]:
    """Check calibration (ECE/Brier) for classification or variance/extrapolation for regression."""
    stats: dict[str, float] = {
        "nan_or_inf": float(np.sum(~np.isfinite(pred))),
    }
    if task == "regression":
        y_std = float(np.std(y_val)) + 1e-9
        p_std = float(np.std(pred))
        y_min, y_max = float(np.min(y_val)), float(np.max(y_val))
        y_span = max(y_max - y_min, 1e-9)
        oob = np.mean((pred < y_min - 0.5 * y_span) | (pred > y_max + 0.5 * y_span))
        stats["pred_std_ratio"] = round(p_std / y_std, 4)
        stats["extrapolation_frac"] = round(float(oob), 4)
    else:
        p = np.clip(pred, 1e-7, 1.0)
        p = p / p.sum(axis=1, keepdims=True)
        conf = np.max(p, axis=1)
        acc = (np.argmax(p, axis=1) == y_val).astype(np.float64)
        # 10-bin ECE
        bins = np.linspace(0.0, 1.0, 11)
        ece = 0.0
        for i in range(10):
            m = (conf > bins[i]) & (conf <= bins[i + 1])
            if np.any(m):
                ece += float(np.mean(m)) * abs(float(np.mean(acc[m])) - float(np.mean(conf[m])))
        stats["ece"] = round(ece, 4)
        stats["mean_max_prob"] = round(float(np.mean(conf)), 4)
        stats["mean_entropy"] = round(float(-np.mean(np.sum(p * np.log(p), axis=1))), 4)
    return stats


def covariate_shift_score(X_tr_num: np.ndarray, X_va_num: np.ndarray) -> float:
    """Fast standardized mean-shift score (mean |mu_va - mu_tr| / std_tr) across numeric features."""
    if X_tr_num.size == 0 or X_va_num.size == 0:
        return 0.0
    mu_tr = np.nanmean(X_tr_num, axis=0)
    sd_tr = np.nanstd(X_tr_num, axis=0)
    mu_va = np.nanmean(X_va_num, axis=0)
    valid = np.isfinite(mu_tr) & np.isfinite(mu_va) & (sd_tr > 1e-8)
    if not np.any(valid):
        return 0.0
    z = np.abs(mu_va[valid] - mu_tr[valid]) / sd_tr[valid]
    return float(np.clip(np.median(z), 0.0, 10.0))


@dataclass
class DatasetDiagnostics:
    dataset_name: str = ""
    task: str = "classification"
    n_train: int = 0
    n_val: int = 0
    n_cols_raw: int = 0
    n_cols_fe: int = 0
    n_cols_kumo: int = 0
    n_text_cols: int = 0
    n_dt_cols: int = 0
    n_cat_cols: int = 0
    split_regime: str = "random"
    context_rows_kumo: int = 0
    context_coverage: float = 1.0
    min_class_in_context: int = -1
    covariate_shift: float = 0.0
    val_kumo: float = np.nan
    val_lgb: float = np.nan
    val_cat: float = np.nan
    val_ensemble: float = np.nan
    lgb_overfit_ratio: float = np.nan
    blend_p_win: float = np.nan
    blend_z_score: float = np.nan
    blend_decision: str = ""
    ttft_ran: bool = False
    ttft_best_step: int = 0
    ttft_blend_w: float = 0.0
    ttft_p_win: float = np.nan
    ttft_z_score: float = np.nan
    ttft_decision: str = ""
    weights: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0])
    health: dict[str, float] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, default=str))
