"""Local official TabArena v0.1 benchmark test for Guided-TFM."""

from __future__ import annotations

import argparse
import os
import warnings

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("SKRUB_DATA_DIRECTORY", "/tmp/skrub_data")
warnings.filterwarnings("ignore")

from tabarena.benchmark.experiment import Experiment, ExperimentBatchRunner
from tabarena.benchmark.task.metadata.collection import TaskMetadataCollection
from tabarena.contexts import TabArenaContext

from guided_tfm.backbones import get_device
from guided_tfm.tabarena_adapter import GuidedTFMExecModel


def main():
    parser = argparse.ArgumentParser(description="Run Guided-TFM on official TabArena v0.1 tasks")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["wine_quality", "churn", "splice"],
        help="Official TabArena v0.1 dataset names",
    )
    parser.add_argument("--folds", nargs="+", type=int, default=[0])
    parser.add_argument("--backbones", nargs="+", default=["tabpfn", "tabicl"])
    parser.add_argument("--context-size", type=int, default=800)
    parser.add_argument("--n-batches", type=int, default=10)
    parser.add_argument("--n-estimators", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-dir", default="results/tabarena_local")
    args = parser.parse_args()

    device = get_device(args.device)
    ctx = TabArenaContext()
    meta_df = ctx.task_metadata
    sub_df = meta_df[meta_df["dataset"].isin(args.datasets)].copy()
    if len(sub_df) == 0:
        raise ValueError(f"None of {args.datasets} found in TabArena v0.1 metadata!")

    print(f"Running official TabArena v0.1 tasks on device={device}:")
    print(sub_df[["dataset", "tid", "problem_type", "eval_metric", "num_instances", "n_features"]].to_string(index=False))

    triples = [(ds, fold, 0) for ds in args.datasets for fold in args.folds]
    task_collection = TaskMetadataCollection.from_preset("TabArena-v0.1").subset(triples)

    experiments = [
        Experiment(
            name=f"GuidedTFM_{bb}",
            method_cls=GuidedTFMExecModel,
            method_kwargs=dict(
                backbone=bb,
                device=device,
                context_size=args.context_size,
                n_batches=args.n_batches,
                n_estimators=args.n_estimators,
            ),
        )
        for bb in args.backbones
    ]

    runner = ExperimentBatchRunner(
        expname=args.out_dir,
        task_metadata=task_collection,
        debug_mode=True,
        raise_on_failure=True,
    )
    results_lst = runner.run_all(methods=experiments)

    print("\n=== Official TabArena v0.1 Local Results ===")
    our_rows = []
    for res in results_lst:
        md = res.get("task_metadata", {})
        ds_name = md.get("name", res.get("dataset", "?"))
        method = res.get("framework", res.get("method", "?"))
        err = res.get("metric_error", float("nan"))
        metric = res.get("metric", "?")
        t_fit = res.get("time_train_s", float("nan"))
        t_inf = res.get("time_infer_s", float("nan"))
        print(f"  {ds_name:<20} | {method:<18} | metric_error ({metric}) = {err:.5f} | fit={t_fit:.2f}s | infer={t_inf:.2f}s")
        our_rows.append((ds_name, method, metric, err))

    # Compare directly against official published TabArena v0.1 leaderboard scores
    try:
        paper_df = ctx.load_results(
            methods=[
                "LightGBM", "CatBoost", "XGBoost", "TabPFNv2_GPU",
                "RealTabPFN-v2.5", "TabPFN-3", "TabICL_GPU", "TabICLv2",
                "RealMLP_GPU", "TabM",
            ]
        )
        paper_sub = paper_df[paper_df["dataset"].isin(args.datasets)]
        if "fold" in paper_sub.columns:
            paper_sub = paper_sub[paper_sub["fold"].isin(args.folds)]
        if len(paper_sub) > 0:
            print("\n=== Official Published TabArena v0.1 Baselines (Same Datasets & Folds) ===")
            piv = paper_sub.pivot_table(index="method", columns="dataset", values="metric_error", aggfunc="mean")
            keep = [m for m in piv.index if "(default)" in m or "(tuned)" in m]
            print(piv.loc[keep].round(5).to_string())
    except Exception as e:
        print(f"\n(Note: could not load published TabArena baselines automatically: {e})")


if __name__ == "__main__":
    main()
