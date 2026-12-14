"""Multi-fold OpenML/TabArena benchmark for Guided-TFM across TabPFN-v2 and TabICL."""

import argparse
import csv
import json
import os
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("SKRUB_DATA_DIRECTORY", "/tmp/skrub_data")
warnings.filterwarnings("ignore")

from guided_tfm.backbones import get_device, make_tfm_model, sync_device
from guided_tfm.datasets import CATALOG, SUITES, DatasetSpec, load_dataset, preprocess_fold
from guided_tfm.guide import fit_lgbm_oof
from guided_tfm.method import (
    evaluate_deferral_pareto,
    fit_predict_pfn_boost,
    fit_predict_stacking,
    predict_guided_tfm,
    select_lambda_regression,
    select_mode_classification,
)


def make_score_fn(task: str, n_classes: int):
    def score_fn(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
        if task == "regression":
            return {
                "RMSE": float(root_mean_squared_error(y_true, y_pred)),
                "R2": float(r2_score(y_true, y_pred)),
            }
        p = np.clip(y_pred, 1e-6, 1 - 1e-6)
        if n_classes == 2:
            return {
                "LogLoss": float(log_loss(y_true, p, labels=[0, 1])),
                "AUC": float(roc_auc_score(y_true, p)),
                "Brier": float(brier_score_loss(y_true, p)),
            }
        return {
            "LogLoss": float(log_loss(y_true, p, labels=list(range(n_classes)))),
            "Acc": float(accuracy_score(y_true, np.argmax(p, axis=1))),
        }

    return score_fn


def run_single_fold(
    spec: DatasetSpec,
    X_tr_df,
    y_tr_all: np.ndarray,
    X_te_df,
    y_te_all: np.ndarray,
    backbone: str,
    device: str,
    n_classes: int,
    fold_idx: int,
    n_train_max: int,
    n_test_max: int,
    context_size: int,
    n_estimators: int,
    n_batches: int,
    run_pfn_boost: bool,
    seed: int,
) -> dict:
    fold_seed = seed + fold_idx * 100
    rng = np.random.default_rng(fold_seed)

    if len(X_tr_df) > n_train_max:
        sub = rng.choice(len(X_tr_df), size=n_train_max, replace=False)
        X_tr_df = X_tr_df.iloc[sub].reset_index(drop=True)
        y_train = y_tr_all[sub]
    else:
        y_train = y_tr_all

    if len(X_te_df) > n_test_max:
        sub_te = rng.choice(len(X_te_df), size=n_test_max, replace=False)
        X_te_df = X_te_df.iloc[sub_te].reset_index(drop=True)
        y_test = y_te_all[sub_te]
    else:
        y_test = y_te_all

    X_train, X_test = preprocess_fold(X_tr_df, X_te_df)
    score_fn = make_score_fn(spec.task, n_classes)

    # 1. LightGBM Guide
    t0 = time.perf_counter()
    guide = fit_lgbm_oof(
        X_train, y_train, X_test,
        task=spec.task, n_classes=n_classes,
        context_size=context_size, seed=fold_seed,
    )
    t_lgb = time.perf_counter() - t0

    methods = {}
    methods["LightGBM"] = {"scores": score_fn(y_test, guide["test_prob"]), "time_s": t_lgb}

    # 2. Standalone TFM
    sync_device(device)
    t0 = time.perf_counter()
    ctx_idx = np.arange(len(X_train)) if len(X_train) <= context_size else rng.choice(
        len(X_train), size=context_size, replace=False
    )
    m_tfm = make_tfm_model(backbone, spec.task, device, n_estimators=n_estimators, seed=fold_seed)
    m_tfm.fit(X_train[ctx_idx], y_train[ctx_idx])
    if spec.task == "regression":
        pred_tfm = np.asarray(m_tfm.predict(X_test), dtype=np.float64)
    else:
        p_all = np.asarray(m_tfm.predict_proba(X_test), dtype=np.float64)
        if n_classes == 2:
            pred_tfm = p_all[:, 1]
        else:
            pred_tfm = np.zeros((len(X_test), n_classes), dtype=np.float64)
            for j, c in enumerate(m_tfm.classes_):
                pred_tfm[:, int(c)] = p_all[:, j]
    sync_device(device)
    t_tfm = time.perf_counter() - t0
    methods[f"Standalone-{backbone}"] = {"scores": score_fn(y_test, pred_tfm), "time_s": t_tfm}

    # 3. Stacking (LGBM + TFM)
    sync_device(device)
    t0 = time.perf_counter()
    pred_stack = fit_predict_stacking(
        X_train, y_train, X_test, guide, pred_tfm,
        backbone, device, spec.task, n_classes,
        context_size=context_size, n_estimators=n_estimators, seed=fold_seed,
    )
    sync_device(device)
    t_stack = t_lgb + t_tfm + (time.perf_counter() - t0)
    methods["Stacking"] = {"scores": score_fn(y_test, pred_stack), "time_s": t_stack}

    # 4. PFN-Boost (TFM -> LGBM)
    if run_pfn_boost:
        pred_pb, t_pb = fit_predict_pfn_boost(
            X_train, y_train, X_test, pred_tfm,
            backbone, device, spec.task, n_classes,
            context_size=context_size, n_estimators=n_estimators, seed=fold_seed,
        )
        methods["PFN-Boost"] = {"scores": score_fn(y_test, pred_pb), "time_s": t_tfm + t_pb}

    # 5. Guided-TFM (Ours-v3 with N > m or d > 50 pruning gate + 0-cost eta line search)
    sync_device(device)
    t0 = time.perf_counter()
    if spec.task == "regression":
        lam_star, eta_star = select_lambda_regression(
            X_train, y_train, guide, backbone, device,
            context_size=context_size, n_estimators=n_estimators, seed=fold_seed,
        )
    else:
        lam_star, eta_star = select_mode_classification(
            X_train, y_train, guide, backbone, device, n_classes,
            context_size=context_size, n_estimators=n_estimators, seed=fold_seed,
        )
    t_tune = time.perf_counter() - t0

    sync_device(device)
    t1 = time.perf_counter()
    pred_v3 = predict_guided_tfm(
        X_train, y_train, X_test, guide, backbone, device, spec.task, n_classes,
        lam_star, eta_star=eta_star, context_size=context_size, n_batches=n_batches,
        n_estimators=n_estimators, seed=fold_seed,
    )
    sync_device(device)
    t_v3_infer = time.perf_counter() - t1

    methods["Guided-TFM"] = {
        "scores": score_fn(y_test, pred_v3),
        "time_s": t_lgb + t_tune + t_v3_infer,
        "infer_time_s": t_lgb + t_v3_infer,
        "lam_star": float(lam_star),
        "eta_star": float(eta_star),
    }

    # 6. Wall-clock Latency Pareto Curve (H3 Deferral)
    pareto = evaluate_deferral_pareto(
        X_train, y_train, X_test, y_test, guide, pred_v3,
        t_guide=t_lgb, t_v3_full=t_v3_infer,
        backbone=backbone, device=device, task=spec.task, n_classes=n_classes,
        lam_star=lam_star, eta_star=eta_star, score_fn=score_fn,
        context_size=context_size, n_batches=n_batches,
        n_estimators=n_estimators, seed=fold_seed,
    )

    return {
        "fold": fold_idx,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "d_raw": int(X_train.shape[1]),
        "d_eff": float(guide["d_eff"]),
        "d_kept": int(guide["feat_mask"].sum()),
        "pruning_active": bool(guide["pruning_active"]),
        "methods": methods,
        "pareto": pareto,
    }


def aggregate_folds(fold_results: list[dict]) -> dict:
    method_names = list(fold_results[0]["methods"].keys())
    agg_methods = {}
    for m in method_names:
        metric_keys = list(fold_results[0]["methods"][m]["scores"].keys())
        scores_agg = {}
        for k in metric_keys:
            vals = [fr["methods"][m]["scores"][k] for fr in fold_results]
            scores_agg[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
        times = [fr["methods"][m]["time_s"] for fr in fold_results]
        agg_methods[m] = {
            "scores": scores_agg,
            "time_s": {"mean": float(np.mean(times)), "std": float(np.std(times))},
        }
        if "lam_star" in fold_results[0]["methods"][m]:
            lams = [fr["methods"][m]["lam_star"] for fr in fold_results]
            agg_methods[m]["lam_star_mean"] = float(np.mean(lams))

    n_pts = len(fold_results[0]["pareto"])
    agg_pareto = []
    for i in range(n_pts):
        frac = fold_results[0]["pareto"][i]["defer_frac"]
        ms_vals = [fr["pareto"][i]["ms_per_query"] for fr in fold_results]
        metric_keys = list(fold_results[0]["pareto"][i]["unc_scores"].keys())
        unc_agg, rand_agg = {}, {}
        for k in metric_keys:
            u_v = [fr["pareto"][i]["unc_scores"][k] for fr in fold_results]
            r_v = [fr["pareto"][i]["rand_scores"][k] for fr in fold_results]
            unc_agg[k] = {"mean": float(np.mean(u_v)), "std": float(np.std(u_v))}
            rand_agg[k] = {"mean": float(np.mean(r_v)), "std": float(np.std(r_v))}
        agg_pareto.append({
            "defer_frac": frac,
            "ms_per_query_mean": float(np.mean(ms_vals)),
            "unc_scores": unc_agg,
            "rand_scores": rand_agg,
        })

    return {
        "n_folds": len(fold_results),
        "n_train": fold_results[0]["n_train"],
        "d_raw": fold_results[0]["d_raw"],
        "d_kept_mean": float(np.mean([fr["d_kept"] for fr in fold_results])),
        "pruning_active": fold_results[0]["pruning_active"],
        "methods": agg_methods,
        "pareto": agg_pareto,
    }


def format_markdown_report(all_runs: list[dict], device: str, suite: str) -> str:
    lines = [
        f"# Guided-TFM Multi-Fold Benchmark Report ({suite})",
        f"- **Device:** `{device}`",
        f"- **Generated:** {datetime.now().isoformat(timespec='seconds')}",
        "",
    ]
    for run in all_runs:
        agg = run["aggregate"]
        lines.append(
            f"## {run['dataset']} | `{run['backbone']}` "
            f"({run['regime']}, $N_{{tr}}={agg['n_train']}, d={agg['d_raw']} \\to {agg['d_kept_mean']:.1f}$, "
            f"pruning={'ON' if agg['pruning_active'] else 'OFF'}, {agg['n_folds']}-fold)"
        )
        lines.append("")
        lines.append("| Method | Metrics (mean ± std) | Time (s) |")
        lines.append("| :--- | :--- | :---: |")
        for m_name, m_data in agg["methods"].items():
            s_str = ", ".join(
                f"{k}={v['mean']:.4f}±{v['std']:.4f}" for k, v in m_data["scores"].items()
            )
            if "lam_star_mean" in m_data:
                s_str += f" (lam*={m_data['lam_star_mean']:.2f})"
            lines.append(
                f"| {m_name} | {s_str} | {m_data['time_s']['mean']:.2f}±{m_data['time_s']['std']:.2f} |"
            )
        lines.append("")
        lines.append("**Wall-Clock Latency Pareto (H3 Deferral):**")
        lines.append("")
        lines.append("| Defer % | Latency (ms/query) | Uncertainty-Gated | Random |")
        lines.append("| :---: | :---: | :--- | :--- |")
        for pt in agg["pareto"]:
            u_str = ", ".join(f"{k}={v['mean']:.4f}" for k, v in pt["unc_scores"].items())
            r_str = ", ".join(f"{k}={v['mean']:.4f}" for k, v in pt["rand_scores"].items())
            lines.append(
                f"| {int(pt['defer_frac']*100)}% | {pt['ms_per_query_mean']:.2f} | {u_str} | {r_str} |"
            )
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Guided-TFM Multi-Fold OpenML Benchmark")
    parser.add_argument("--suite", choices=list(SUITES.keys()), default="pilot")
    parser.add_argument("--datasets", nargs="+", default=None, help="Override dataset keys")
    parser.add_argument("--backbones", nargs="+", default=["tabpfn", "tabicl"])
    parser.add_argument("--n-folds", type=int, default=3)
    parser.add_argument("--n-train-max", type=int, default=15000)
    parser.add_argument("--n-test-max", type=int, default=400)
    parser.add_argument("--context-size", type=int, default=800)
    parser.add_argument("--n-estimators", type=int, default=2)
    parser.add_argument("--n-batches", type=int, default=10)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--skip-pfn-boost", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    device = get_device(args.device)
    ds_keys = args.datasets if args.datasets else SUITES[args.suite]
    print(f"Guided-TFM Benchmark | suite={args.suite} | device={device} | folds={args.n_folds} | backbones={args.backbones}")
    print(f"Datasets: {ds_keys}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = f"{args.suite}_{device}_{ts}"
    json_path = out_dir / f"benchmark_{stem}.json"
    md_path = out_dir / f"summary_{stem}.md"
    csv_path = out_dir / f"pareto_{stem}.csv"

    all_runs = []
    pareto_csv_rows = []

    for key in ds_keys:
        spec = CATALOG[key]
        X_df, y = load_dataset(spec, seed=args.seed)
        n_classes = 1 if spec.task == "regression" else len(np.unique(y))

        splitter = (
            StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
            if spec.task == "classification"
            else KFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
        )
        splits = list(splitter.split(X_df, y if spec.task == "classification" else None))

        for backbone in args.backbones:
            print(f"\n{'='*86}")
            print(f"DATASET: {spec.name} ({spec.regime}, N={len(X_df)}, d={X_df.shape[1]}, C={n_classes}) | BACKBONE: {backbone}")
            print(f"{'='*86}")

            fold_results = []
            for f_idx, (tr_idx, te_idx) in enumerate(splits):
                fr = run_single_fold(
                    spec=spec,
                    X_tr_df=X_df.iloc[tr_idx].reset_index(drop=True),
                    y_tr_all=y[tr_idx],
                    X_te_df=X_df.iloc[te_idx].reset_index(drop=True),
                    y_te_all=y[te_idx],
                    backbone=backbone,
                    device=device,
                    n_classes=n_classes,
                    fold_idx=f_idx,
                    n_train_max=args.n_train_max,
                    n_test_max=args.n_test_max,
                    context_size=args.context_size,
                    n_estimators=args.n_estimators,
                    n_batches=args.n_batches,
                    run_pfn_boost=not args.skip_pfn_boost,
                    seed=args.seed,
                )
                fold_results.append(fr)
                print(
                    f"  Fold {f_idx+1}/{args.n_folds} done | "
                    + " | ".join(
                        f"{m}: " + ", ".join(f"{k}={v:.4f}" for k, v in d["scores"].items())
                        for m, d in fr["methods"].items()
                    )
                )

            agg = aggregate_folds(fold_results)
            all_runs.append({
                "key": key,
                "dataset": spec.name,
                "regime": spec.regime,
                "task": spec.task,
                "n_classes": n_classes,
                "backbone": backbone,
                "aggregate": agg,
                "folds": fold_results,
            })

            print(f"\n--- {spec.name} [{backbone}] {args.n_folds}-Fold Mean ± Std (pruning={'ON' if agg['pruning_active'] else 'OFF'}, d={agg['d_raw']}->{agg['d_kept_mean']:.1f}) ---")
            for m_name, m_data in agg["methods"].items():
                s_str = ", ".join(f"{k}={v['mean']:.4f}±{v['std']:.4f}" for k, v in m_data["scores"].items())
                print(f"  {m_name:<20} | {s_str:<42} | {m_data['time_s']['mean']:6.2f}s")

            for pt in agg["pareto"]:
                row = {
                    "dataset": key,
                    "backbone": backbone,
                    "defer_frac": pt["defer_frac"],
                    "ms_per_query": pt["ms_per_query_mean"],
                }
                for mk, mv in pt["unc_scores"].items():
                    row[f"unc_{mk}_mean"] = mv["mean"]
                    row[f"rand_{mk}_mean"] = pt["rand_scores"][mk]["mean"]
                pareto_csv_rows.append(row)

            # Incremental checkpoint after every (dataset, backbone)
            json_path.write_text(json.dumps({"device": device, "args": vars(args), "runs": all_runs}, indent=2))
            md_path.write_text(format_markdown_report(all_runs, device, args.suite))
            if pareto_csv_rows:
                fieldnames = list(dict.fromkeys(k for r in pareto_csv_rows for k in r.keys()))
                with csv_path.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(pareto_csv_rows)

    print(f"\nSaved:\n  JSON: {json_path}\n  MD:   {md_path}\n  CSV:  {csv_path}")


if __name__ == "__main__":
    main()
