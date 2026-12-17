"""Benchmark Kumo_TTFT v2 (FS-KL + 40 steps + 4 layers + inner-val blend) on the 53 real-labeled dev tables."""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from impulse.backbones import KumoTabularModel
from impulse.ttft import KumoTTFTModel

DATA = Path("data/real_labeled")


def _load(did: int, max_rows: int, seed: int):
    d = pickle.load(open(DATA / f"did_{did}.pkl", "rb"))
    X, y, task = d["X"].reset_index(drop=True), np.asarray(d["y"]), d["task"]
    if task != "regression":
        vals, counts = np.unique(y, return_counts=True)
        keep = np.isin(y, vals[counts >= 10])
        X, y = X[keep].reset_index(drop=True), y[keep]
        y = np.unique(y, return_inverse=True)[1]
        if len(np.unique(y)) < 2:
            return None
        task = "binary" if len(np.unique(y)) == 2 else "multiclass"
    else:
        ok = np.isfinite(y)
        X, y = X[ok].reset_index(drop=True), y[ok].astype(float)
    if len(X) > max_rows:
        strat = y if task != "regression" else None
        idx, _ = train_test_split(np.arange(len(X)), train_size=max_rows, stratify=strat, random_state=seed)
        X, y = X.iloc[idx].reset_index(drop=True), y[idx]
    return X, y, task


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "locked"])
    ap.add_argument("--max-rows", type=int, default=3000)
    ap.add_argument("--num-est", type=int, default=4)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/impulse/dev53_kumo_ttft_v2.csv")
    args = ap.parse_args()

    split = json.loads((DATA / "split.json").read_text())
    dev_dids = [dids[0] for dids in split[args.split].values()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(out)["did"]) if out.exists() else set()
    print(f"Kumo-TTFT v2 ({args.split}): {len(dev_dids)} tables | already done: {len(done)}", flush=True)

    for i, did in enumerate(dev_dids):
        if did in done:
            continue
        t0 = time.perf_counter()
        loaded = _load(did, args.max_rows, args.seed)
        if loaded is None:
            continue
        X, y, task = loaded
        nc = int(len(np.unique(y))) if task != "regression" else 1
        strat = y if task != "regression" else None
        tr, te = train_test_split(np.arange(len(X)), test_size=0.25, stratify=strat, random_state=args.seed)
        X_tr, X_te, y_tr, y_te = X.iloc[tr].reset_index(drop=True), X.iloc[te].reset_index(drop=True), y[tr], y[te]

        def score(p):
            if task == "regression":
                return float(root_mean_squared_error(y_te, p)), float("nan")
            ll = float(log_loss(y_te, np.clip(p, 1e-7, 1.0), labels=list(range(nc))))
            auc_e = float(1.0 - roc_auc_score(y_te, p[:, 1])) if task == "binary" else float("nan")
            return ll, auc_e

        # Frozen Kumo
        kf = KumoTabularModel(task=task, num_estimators=args.num_est, device=args.device, seed=args.seed).fit(X_tr, y_tr)
        pf = kf.predict(X_te) if task == "regression" else kf.predict_proba(X_te)
        lf, af = score(pf)

        # Kumo-TTFT v2 (aligned to log_loss/rmse, and roc_auc for binary!)
        bm = "roc_auc" if task == "binary" else "log_loss"
        kt = KumoTTFTModel(
            task=task,
            num_estimators=args.num_est,
            n_tune_layers=4,
            n_steps=40,
            eval_every=5,
            patience=3,
            lr=3e-5,
            fs_kl_weight=0.05,
            binary_metric=bm,
            device=args.device,
            seed=args.seed,
        ).fit(X_tr, y_tr)
        pt = kt.predict(X_te) if task == "regression" else kt.predict_proba(X_te)
        lt, at = score(pt)

        rows = [
            dict(did=did, task=task, n_train=len(X_tr), method="Kumo_frozen", loss=lf, auc_err=af, step=0, blend_w=0.0),
            dict(did=did, task=task, n_train=len(X_tr), method="Kumo_TTFT_v2", loss=lt, auc_err=at, step=kt.best_step_, blend_w=kt.blend_w_),
        ]
        pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
        dt = time.perf_counter() - t0
        if task == "binary":
            print(f"[{i+1:2d}/{len(dev_dids)}] did={did:5d} (bin) | AUC_err: {af:.4f} -> {at:.4f} | LL: {lf:.4f} -> {lt:.4f} (s={kt.best_step_:2d}, w={kt.blend_w_:.2f}) | {dt:.1f}s", flush=True)
        else:
            print(f"[{i+1:2d}/{len(dev_dids)}] did={did:5d} ({task[:3]}) | loss: {lf:.4f} -> {lt:.4f} (s={kt.best_step_:2d}, w={kt.blend_w_:.2f}) | {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
