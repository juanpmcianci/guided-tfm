"""Leakage-free benchmark of Impulse-T1 Track A vs Frozen Kumo-Tabular on disjoint real tables (zero BeyondArena overlap)."""

from __future__ import annotations

import json
import os
import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
warnings.filterwarnings("ignore")

from impulse.backbones import KumoTabularModel
from impulse.diagnostics import score_predictions
from impulse.engine_tracka import ImpulseT1TrackAModel


def main() -> None:
    sp = json.loads(Path("data/real_labeled/split.json").read_text())
    man = {t["did"]: t for t in json.loads(Path("data/real_labeled/manifest.json").read_text())["tables"]}

    # Evaluate on the 27 locked disjoint real clusters (untouched during all prior tuning!)
    rows = []
    for cname, dids in sp["locked"].items():
        did = dids[0] if isinstance(dids, list) else dids
        p = Path(f"data/real_labeled/did_{did}.pkl")
        if not p.exists():
            continue
        t_info = man.get(did, {})
        t_type = t_info.get("task", "")
        task = "regression" if t_type == "regression" else "classification"
        obj = pickle.loads(p.read_bytes())
        X = obj["X"].reset_index(drop=True)
        y_raw = obj["y"]
        if len(X) < 150 or len(X) > 6000:
            continue

        if task == "classification":
            y_codes, _ = pd.factorize(y_raw)
            y = np.asarray(y_codes, dtype=int)
            n_classes = int(len(np.unique(y)))
            if n_classes < 2 or n_classes > 10 or np.bincount(y).min() < 4:
                continue
            metric = "roc_auc" if n_classes == 2 else "log_loss"
        else:
            y = pd.to_numeric(pd.Series(y_raw), errors="coerce").to_numpy(dtype=np.float32)
            if not np.isfinite(y).all():
                continue
            n_classes = 1
            metric = "rmse"

        strat = y if task == "classification" else None
        tr_i, te_i = train_test_split(np.arange(len(X)), test_size=0.2, stratify=strat, random_state=42)
        X_tr, y_tr = X.iloc[tr_i].reset_index(drop=True), y[tr_i]
        X_te, y_te = X.iloc[te_i].reset_index(drop=True), y[te_i]

        # Baseline: Frozen Kumo-Tabular (num_estimators=8)
        t0 = time.time()
        km = KumoTabularModel(task=task, size="large", num_estimators=8, device="mps", seed=42).fit(X_tr, y_tr)
        p_k = km.predict(X_te) if task == "regression" else km.predict_proba(X_te)
        e_k = score_predictions(y_te, p_k, task, binary_metric=metric, n_classes=n_classes)
        tk = time.time() - t0

        # Track A: Kumo + LightGBM + CatBoost + RealMLP (3-fold OOF Caruana + 1-SE Bootstrap Gate)
        t1 = time.time()
        ta = ImpulseT1TrackAModel(
            task=task, size="large", num_estimators=8, n_folds=3, use_realmlp=True, binary_metric=metric, device="mps", seed=42
        ).fit(X_tr, y_tr)
        p_a = ta.predict(X_te) if task == "regression" else ta.predict_proba(X_te)
        e_a = score_predictions(y_te, p_a, task, binary_metric=metric, n_classes=n_classes)
        tta = time.time() - t1

        rel = 100.0 * (e_k - e_a) / max(abs(e_k), 1e-9)
        w_str = ta.summary_.get("weights", {})
        print(
            f"[{len(rows)+1:2d}] {cname[:22]:22s} ({t_type:10s}, n={len(X_tr):4d}) | "
            f"Kumo={e_k:.5f} -> TrackA={e_a:.5f} ({rel:+6.2f}%) | gate={ta.summary_.get('gate','')} | w={w_str} ({tta:.1f}s)",
            flush=True,
        )
        rows.append(
            {
                "cluster": cname,
                "did": did,
                "task_type": t_type,
                "n_train": len(X_tr),
                "kumo_err": e_k,
                "tracka_err": e_a,
                "rel_gain_pct": rel,
                "gate": ta.summary_.get("gate", ""),
                "weights": str(w_str),
                "time_kumo_s": round(tk, 2),
                "time_tracka_s": round(tta, 2),
            }
        )

    df = pd.DataFrame(rows)
    out_p = Path("results/impulse/tracka_locked27.csv")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_p, index=False)

    w = int((df["tracka_err"] < df["kumo_err"] - 1e-9).sum())
    l = int((df["tracka_err"] > df["kumo_err"] + 1e-9).sum())
    t = len(df) - w - l
    act = df[(df["tracka_err"] - df["kumo_err"]).abs() > 1e-9]
    print(f"\n=== Track A vs Frozen Kumo-Tabular on Locked Real Tables (n={len(df)}) ===")
    print(f"Overall: {w}W - {t}T - {l}L | median rel = {df['rel_gain_pct'].median():+.2f}% | mean rel = {df['rel_gain_pct'].mean():+.2f}%")
    if len(act):
        aw = int((act["tracka_err"] < act["kumo_err"] - 1e-9).sum())
        al = int((act["tracka_err"] > act["kumo_err"] + 1e-9).sum())
        print(f"Active blends (n={len(act)}): {aw}W - {al}L | median rel = {act['rel_gain_pct'].median():+.2f}% | mean rel = {act['rel_gain_pct'].mean():+.2f}%")
    for tt, g in df.groupby("task_type"):
        gw = int((g["tracka_err"] < g["kumo_err"] - 1e-9).sum())
        gl = int((g["tracka_err"] > g["kumo_err"] + 1e-9).sum())
        gt = len(g) - gw - gl
        print(f"  {tt:12s} (n={len(g):2d}): {gw:2d}W - {gt:2d}T - {gl:2d}L | med={g['rel_gain_pct'].median():+6.2f}% | mean={g['rel_gain_pct'].mean():+6.2f}%")


if __name__ == "__main__":
    main()
