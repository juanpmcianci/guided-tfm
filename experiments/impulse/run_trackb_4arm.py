"""Track B 4-Arm Controlled Proof-of-Concept Experiment: Grouped Distribution Shift Meta-Fine-Tuning.

Evaluates 4 arms on identical, strictly disjoint synthetic & real holdouts (ZERO BeyondArena overlap):
  - Arm 0: frozen       (Baseline Kumo-Tabular)
  - Arm 1: iid          (Control: Kumo + IID meta-training)
  - Arm 2: grouped      (Hypothesis: Kumo + Grouped-Shift meta-training)
  - Arm 3: grouped_kl   (Full method: L_grouped + alpha * L_iid + lambda * KL(p_frozen || p_theta))

Pre-registered success criteria:
  1. >= 2.0% median error reduction on unseen real grouped tasks
  2. < 0.5% median degradation on unseen IID tasks
  3. Improvement over Arm 1 (IID meta-training control)
  4. Zero additional inference-time computation
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit, train_test_split

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
warnings.filterwarnings("ignore")

from impulse.backbones import KumoTabularModel
from impulse.diagnostics import score_predictions
from impulse.meta_shift.grouped_gen import sample_grouped_episode
from impulse.meta_shift.trainer import apply_delta_context, train_meta_arm


def load_disjoint_real_suites(task: str = "classification"):
    """Load strictly disjoint real OpenML grouped and IID suites from data/real_labeled/."""
    sp = json.loads(Path("data/real_labeled/split.json").read_text())
    man = {t["did"]: t for t in json.loads(Path("data/real_labeled/manifest.json").read_text())["tables"]}

    all_dids = []
    for part in ("dev", "locked"):
        for cname, dids in sp[part].items():
            did = dids[0] if isinstance(dids, list) else dids
            t_info = man.get(did, {})
            t_type = t_info.get("task", "")
            is_cls = t_type in ("binary", "multiclass")
            if (task == "classification" and is_cls) or (task == "regression" and t_type == "regression"):
                all_dids.append((part, did, t_info.get("name", str(did)), t_type))

    real_grouped = []
    real_iid = []
    for part, did, name, t_type in all_dids:
        p = Path(f"data/real_labeled/did_{did}.pkl")
        if not p.exists():
            continue
        obj = pickle.loads(p.read_bytes())
        X = obj["X"].reset_index(drop=True)
        y_raw = obj["y"]
        if len(X) < 200 or len(X) > 4000:
            continue

        if task == "classification":
            y_codes, _ = pd.factorize(y_raw)
            y = np.asarray(y_codes, dtype=int)
            n_classes = int(len(np.unique(y)))
            if n_classes < 2 or n_classes > 10 or np.bincount(y).min() < 4:
                continue
        else:
            y = pd.to_numeric(pd.Series(y_raw), errors="coerce").to_numpy(dtype=np.float32)
            if not np.isfinite(y).all():
                continue
            n_classes = 1

        # 1. Standard IID split (seed=42)
        strat = y if task == "classification" else None
        tr_i, te_i = train_test_split(np.arange(len(X)), test_size=0.2, stratify=strat, random_state=42)
        real_iid.append(
            dict(
                name=f"{name[:24]}_{did}",
                part=part,
                X_tr=X.iloc[tr_i].reset_index(drop=True),
                y_tr=y[tr_i],
                X_te=X.iloc[te_i].reset_index(drop=True),
                y_te=y[te_i],
                n_classes=n_classes,
                metric="roc_auc" if (task == "classification" and n_classes == 2) else ("log_loss" if task == "classification" else "rmse"),
            )
        )

        # 2. Natural discrete grouping column -> strictly unseen groups split
        best_col, best_ng = None, 0
        for c in X.columns:
            s = X[c]
            nu = s.nunique(dropna=True)
            if 6 <= nu <= 80:
                vc = s.value_counts()
                if (vc >= 8).sum() >= 6 and vc.iloc[0] / len(X) < 0.5:
                    is_disc = (
                        isinstance(s.dtype, pd.CategoricalDtype)
                        or pd.api.types.is_object_dtype(s)
                        or pd.api.types.is_string_dtype(s)
                        or pd.api.types.is_integer_dtype(s)
                    )
                    if is_disc and nu > best_ng:
                        best_ng, best_col = nu, c
        if best_col is not None:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
            g_tr, g_te = next(gss.split(X, y, groups=X[best_col].astype(str)))
            if task == "classification":
                if not set(np.unique(y[g_te])).issubset(set(np.unique(y[g_tr]))):
                    continue
                if n_classes == 2 and len(np.unique(y[g_te])) < 2:
                    continue
            real_grouped.append(
                dict(
                    name=f"{name[:20]}_{did}[{str(best_col)[:10]}]",
                    part=part,
                    X_tr=X.iloc[g_tr].reset_index(drop=True),
                    y_tr=y[g_tr],
                    X_te=X.iloc[g_te].reset_index(drop=True),
                    y_te=y[g_te],
                    n_classes=n_classes,
                    metric="roc_auc" if (task == "classification" and n_classes == 2) else ("log_loss" if task == "classification" else "rmse"),
                )
            )
    return real_grouped, real_iid


def eval_arm_on_suites(
    arm_name: str,
    delta: dict[str, torch.Tensor] | None,
    task: str,
    syn_grouped: list,
    syn_iid: list,
    real_grouped: list,
    real_iid: list,
    device_str: str = "mps",
    num_estimators: int = 8,
) -> dict[str, dict[str, float]]:
    device = torch.device(device_str if (device_str != "mps" or torch.backends.mps.is_available()) else "cpu")
    kumo = KumoTabularModel.get_shared_model(task, "large", device)

    results = {"syn_grouped": {}, "syn_iid": {}, "real_grouped": {}, "real_iid": {}}
    with apply_delta_context(kumo, delta):
        for suite_key, eps in [("syn_grouped", syn_grouped), ("syn_iid", syn_iid)]:
            for idx, ep in enumerate(eps):
                m = KumoTabularModel(task=task, size="large", num_estimators=4, device=device_str, seed=42).fit(ep.X_ctx, ep.y_ctx)
                pred = m.predict(ep.X_qry) if task == "regression" else m.predict_proba(ep.X_qry)
                bm = "log_loss" if task == "classification" else "rmse"
                results[suite_key][f"syn_{idx}"] = score_predictions(ep.y_qry, pred, task, binary_metric=bm, n_classes=ep.n_classes)

        for suite_key, items in [("real_grouped", real_grouped), ("real_iid", real_iid)]:
            for item in items:
                m = KumoTabularModel(task=task, size="large", num_estimators=num_estimators, device=device_str, seed=42).fit(
                    item["X_tr"], item["y_tr"]
                )
                pred = m.predict(item["X_te"]) if task == "regression" else m.predict_proba(item["X_te"])
                results[suite_key][item["name"]] = score_predictions(
                    item["y_te"], pred, task, binary_metric=item["metric"], n_classes=item["n_classes"]
                )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="classification", choices=["classification", "regression"])
    ap.add_argument("--n-steps", type=int, default=400)
    ap.add_argument("--n-tune-layers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--alpha-iid", type=float, default=0.5)
    ap.add_argument("--lambda-kl", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out-dir", default="results/impulse/trackb_4arm")
    args = ap.parse_args()

    out_dir = Path(args.out_dir) / f"{args.task}_s{args.seed}_n{args.n_steps}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build fixed disjoint evaluation suites
    syn_grouped = [sample_grouped_episode(task=args.task, seed=5000 + i, split_mode="grouped", shift_strength=1.0) for i in range(25)]
    syn_iid = [sample_grouped_episode(task=args.task, seed=5000 + i, split_mode="iid", shift_strength=1.0) for i in range(25)]
    real_grouped, real_iid = load_disjoint_real_suites(args.task)
    print(
        f"Eval suites ({args.task}): syn_grouped={len(syn_grouped)}, syn_iid={len(syn_iid)}, "
        f"real_grouped={len(real_grouped)}, real_iid={len(real_iid)}",
        flush=True,
    )

    # 2. Train the 3 meta-trained arms (Arm 0 = frozen needs 0 steps)
    deltas: dict[str, dict[str, torch.Tensor] | None] = {"frozen": None}
    train_logs = {}
    for arm in ("iid", "grouped", "grouped_kl"):
        ckpt_p = out_dir / f"delta_{arm}.pt"
        print(f"\n--- Training Arm: {arm} ({args.n_steps} steps, seed={args.seed}) ---", flush=True)
        info = train_meta_arm(
            arm=arm,
            task=args.task,
            n_steps=args.n_steps,
            n_tune_layers=args.n_tune_layers,
            lr=args.lr,
            alpha_iid=args.alpha_iid,
            lambda_kl=args.lambda_kl,
            device_str=args.device,
            seed=args.seed,
            save_path=ckpt_p,
            log_every=max(25, args.n_steps // 8),
        )
        train_logs[arm] = info
        deltas[arm] = torch.load(ckpt_p, map_location="cpu", weights_only=False)["delta"]

    # 3. Evaluate all 4 arms on all 4 suites
    all_res = {}
    for arm in ("frozen", "iid", "grouped", "grouped_kl"):
        print(f"\nEvaluating Arm: {arm}...", flush=True)
        all_res[arm] = eval_arm_on_suites(
            arm, deltas[arm], args.task, syn_grouped, syn_iid, real_grouped, real_iid, device_str=args.device
        )

    # 4. Print clean summary table vs Frozen baseline
    base = all_res["frozen"]
    summary_rows = []
    print(f"\n================ TRACK B 4-ARM RESULTS ({args.task}, n_steps={args.n_steps}, seed={args.seed}) ================")
    for suite in ("syn_grouped", "syn_iid", "real_grouped", "real_iid"):
        keys = sorted(base[suite].keys())
        b_arr = np.array([base[suite][k] for k in keys], dtype=np.float64)
        print(f"\nSuite: {suite} (n={len(keys)}) | Frozen mean={b_arr.mean():.5f}, median={np.median(b_arr):.5f}")
        for arm in ("iid", "grouped", "grouped_kl"):
            a_arr = np.array([all_res[arm][suite][k] for k in keys], dtype=np.float64)
            rel = 100.0 * (b_arr - a_arr) / np.clip(b_arr, 1e-9, None)  # positive = arm beats frozen
            w = int((a_arr < b_arr - 1e-9).sum())
            l = int((a_arr > b_arr + 1e-9).sum())
            t = len(keys) - w - l
            print(
                f"  {arm:12s} vs frozen: {w:2d}W-{t:2d}T-{l:2d}L | "
                f"med_gain={np.median(rel):+6.2f}% | mean_gain={np.mean(rel):+6.2f}% | arm_mean={a_arr.mean():.5f}"
            )
            summary_rows.append(
                {
                    "suite": suite,
                    "arm": arm,
                    "n": len(keys),
                    "wins": w,
                    "ties": t,
                    "losses": l,
                    "med_gain_pct": round(float(np.median(rel)), 3),
                    "mean_gain_pct": round(float(np.mean(rel)), 3),
                    "frozen_mean": round(float(b_arr.mean()), 5),
                    "arm_mean": round(float(a_arr.mean()), 5),
                }
            )

    pd.DataFrame(summary_rows).to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "train_logs.json").write_text(json.dumps(train_logs, indent=2))
    (out_dir / "raw_scores.json").write_text(json.dumps(all_res, indent=2))
    print(f"\nSaved full results to {out_dir}")


if __name__ == "__main__":
    main()
