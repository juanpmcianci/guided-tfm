"""Local M5 Max MPS evaluation of Impulse-T1 on cached BeyondArena datasets + live leaderboard Elo."""

from __future__ import annotations

import argparse
import glob
import gzip
import os
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("SKRUB_DATA_DIRECTORY", "/tmp/skrub_data")
warnings.filterwarnings("ignore")

from bencheval.evaluator import BenchmarkEvaluator
from tabarena.benchmark.experiment import Experiment, ExperimentBatchRunner
from tabarena.benchmark.task.metadata.collection import TaskMetadataCollection
from tabarena.contexts import BeyondArenaContext

from impulse.beyondarena_adapter import ImpulseT1ExecModel, ImpulseT1TrackAExecModel


def main() -> None:
    ap = argparse.ArgumentParser(description="Local MPS BeyondArena evaluation for Impulse-T1")
    ap.add_argument("--tag", default="Impulse-T1")
    ap.add_argument("--engine", default="v1", choices=["v1", "tracka"])
    ap.add_argument("--n-folds", type=int, default=3)
    ap.add_argument("--beyondarena-cache", default="results/beyondarena_lite")
    ap.add_argument("--out-dir", default="results/impulse/beyondarena_local")
    ap.add_argument("--max-datasets", type=int, default=45)
    ap.add_argument("--max-train-rows", type=int, default=20000, help="Skip >20k row tables in local fast preview")
    ap.add_argument("--all-142", action="store_true", help="Run all 142 BeyondArena datasets (sorted smallest-first)")
    ap.add_argument("--num-estimators", type=int, default=8)
    ap.add_argument("--n-steps", type=int, default=40)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    tc_all = TaskMetadataCollection.from_preset("BeyondArena")
    meta_df = tc_all.to_dataframe().drop_duplicates("tabarena_task_name")
    if args.all_142:
        sub_meta = meta_df.sort_values("num_instances_train")
        chosen_ds = list(sub_meta["tabarena_task_name"])
        print(f"Running {args.tag} on ALL {len(chosen_ds)} BeyondArena datasets (fold 0, smallest-first, device={args.device})", flush=True)
    else:
        existing_ds = sorted(
            {
                Path(p).parent.parent.name
                for p in glob.glob(f"{args.beyondarena_cache}/data/GuidedTFM_tabpfn-v3.5-fast/*/*/results.pkl")
            }
        )
        sub_meta = meta_df[meta_df["tabarena_task_name"].isin(existing_ds)].copy()
        sub_meta = sub_meta[sub_meta["num_instances_train"] <= args.max_train_rows].sort_values("num_instances_train")
        chosen_ds = list(sub_meta["tabarena_task_name"].head(args.max_datasets))
        print(f"Running {args.tag} on {len(chosen_ds)} cached BeyondArena datasets (n_train <= {args.max_train_rows}, device={args.device})", flush=True)

    tc = tc_all.subset([(ds, 0, 0) for ds in chosen_ds])
    tc.materialize()

    if args.engine == "tracka":
        exp = Experiment(
            name=args.tag,
            method_cls=ImpulseT1TrackAExecModel,
            method_kwargs=dict(
                size="large",
                num_estimators=args.num_estimators,
                n_folds=args.n_folds,
                use_realmlp=True,
                device=args.device,
            ),
        )
    else:
        exp = Experiment(
            name=args.tag,
            method_cls=ImpulseT1ExecModel,
            method_kwargs=dict(
                size="large",
                num_estimators=args.num_estimators,
                n_tune_layers=4,
                n_steps=args.n_steps,
                eval_every=5,
                patience=3,
                lr=3e-5,
                fs_kl_weight=0.05,
                max_ttft_rows=8000,
                device=args.device,
            ),
        )

    runner = ExperimentBatchRunner(
        expname=args.out_dir,
        task_metadata=tc,
        debug_mode=False,
        raise_on_failure=False,
    )
    runner.run_all(methods=[exp])

    # Collect local Impulse-T1 results
    rows = []
    for p in sorted(glob.glob(f"{args.out_dir}/data/{args.tag}/*/*/results.pkl")):
        try:
            with gzip.open(p, "rb") as f:
                r = pickle.load(f)
            ds = Path(p).parent.parent.name
            m_name = "root_mean_squared_error" if r["metric"] == "rmse" else r["metric"]
            rows.append(
                {
                    "dataset": ds,
                    "fold": 0,
                    "method": args.tag,
                    "metric_error": float(r["metric_error"]),
                    "metric": m_name,
                    "problem_type": r["problem_type"],
                    "time_train_s": float(r.get("time_train_s", 0.0)),
                    "time_infer_s": float(r.get("time_infer_s", 0.0)),
                }
            )
        except Exception:
            continue
    local_df = pd.DataFrame(rows).drop_duplicates(subset=["dataset", "fold", "method"])
    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    local_df.to_csv(out_path / f"raw_{args.tag}.csv", index=False)
    print(f"\nCompleted {len(local_df)}/{len(chosen_ds)} datasets for {args.tag}", flush=True)

    # 1. Score against installed BeyondArenaContext published baselines
    ctx = BeyondArenaContext()
    pub_methods = [
        "LinearModel", "RandomForest", "ExtraTrees", "CatBoost", "LightGBM", "XGBoost",
        "TA-RealMLP", "TA-TabM", "TA-TabDPT", "TA-TabPFN-2.6", "TA-TabICLv2", "TA-TabPFN-3",
    ]
    pub_df = ctx.load_results(methods=pub_methods)
    done_ds = sorted(local_df["dataset"].unique())
    pub_df = pub_df[pub_df["dataset"].isin(done_ds) & (pub_df["fold"] == 0)].copy()
    pub_df.loc[pub_df["metric"] == "rmse", "metric"] = "root_mean_squared_error"

    cols = ["dataset", "fold", "method", "metric_error", "metric", "problem_type", "time_train_s", "time_infer_s"]
    combined = pd.concat([pub_df[cols], local_df[cols]], ignore_index=True)
    n_m = combined["method"].nunique()
    dense = sorted(combined.groupby("dataset")["method"].nunique().pipe(lambda s: s[s == n_m]).index)
    combined = combined[combined["dataset"].isin(dense)]

    ta = BenchmarkEvaluator(
        method_col="method", task_col="dataset", seed_column="fold", error_col="metric_error",
        columns_to_agg_extra=["time_train_s", "time_infer_s"], groupby_columns=["metric", "problem_type"],
    )
    lb = ta.leaderboard(
        data=combined,
        include_elo=True,
        elo_kwargs=dict(calibration_framework="RF (default)", calibration_elo=1000, BOOTSTRAP_ROUNDS=200),
        include_winrate=True,
    )
    show = ["elo", "elo+", "elo-", "rank", "winrate", "improvability", "time_train_s", "time_infer_s"]
    print(f"\n=== BeyondArena Elo vs Installed Field ({len(dense)} Datasets, Fold 0, RF=1000) ===")
    print(lb[show].head(12).round(2).to_string())
    lb[show].round(4).to_csv(out_path / f"elo_{args.tag}_installed.csv")

    # Head-to-head vs TA-TABPFN-3 & TA-TABICLv2
    piv = combined.pivot_table(index="dataset", columns="method", values="metric_error")
    for ref in ("TA-TABPFN-3 (default)", "TA-TABICLv2 (default)", "TA-TABPFN-2.6 (default)"):
        if ref in piv.columns:
            w = int((piv[args.tag] < piv[ref] - 1e-9).sum())
            l = int((piv[args.tag] > piv[ref] + 1e-9).sum())
            rel = ((piv[ref] - piv[args.tag]) / np.maximum(piv[ref], 1e-8) * 100).median()
            print(f"  {args.tag} vs {ref}: W-L = {w}-{l}, median rel gain = {rel:+.2f}%")


if __name__ == "__main__":
    main()
