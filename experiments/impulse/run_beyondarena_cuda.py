"""CUDA GPU BeyondArena runner for Impulse-T1 Track A (AWS EC2 / A10G / L4 / A100).

Runs ImpulseT1TrackAExecModel with:
  - NVIDIA Kumo-Tabular (OpenMDW-1.1), num_estimators=16, up to 200k context rows w/ CUDA offload="cpu"
  - Apache-2.0 MiniLM dense GPU text embeddings + TF-IDF+SVD + calendar datetime + supervised top-480 wide-D
  - Leakage-free 3-fold OOF Caruana ensemble (Kumo + LightGBM + CatBoost + RealMLP) + Paired Bootstrap 1-SE Gate
  - Resumable per-task caching to --out-dir
"""

from __future__ import annotations

import argparse
import glob
import gzip
import pickle
import warnings
from pathlib import Path

import pandas as pd
import torch

warnings.filterwarnings("ignore")

from tabarena.benchmark.experiment import Experiment, ExperimentBatchRunner
from tabarena.benchmark.task.metadata.collection import TaskMetadataCollection

from impulse.beyondarena_adapter import ImpulseT1TrackAExecModel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="Impulse-T1-TrackA-CUDA")
    ap.add_argument("--mode", default="fold0_142", choices=["fold0_142", "full_3722"])
    ap.add_argument("--out-dir", default="results/impulse/beyondarena_cuda")
    ap.add_argument("--num-estimators", type=int, default=16)
    ap.add_argument("--n-folds", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    print(
        f"CUDA available: {torch.cuda.is_available()} | "
        f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}",
        flush=True,
    )

    tc = TaskMetadataCollection.from_preset("BeyondArena")
    if args.mode == "fold0_142":
        df_meta = tc.to_dataframe()
        ds_names = sorted(df_meta["tabarena_task_name"].unique())
        tc = tc.subset([(ds, 0, 0) for ds in ds_names])
    print(f"Selected {len(tc)} tasks for {args.tag} (mode={args.mode})", flush=True)
    tc.materialize()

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

    runner = ExperimentBatchRunner(
        expname=args.out_dir,
        task_metadata=tc,
        debug_mode=False,
        raise_on_failure=False,
    )
    runner.run_all(methods=[exp])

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
                    "fold": int(r.get("task_metadata", {}).get("fold", 0)),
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
    df = pd.DataFrame(rows)
    out_csv = Path(args.out_dir) / f"raw_{args.tag}_{args.mode}.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved {len(df)} task results to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
