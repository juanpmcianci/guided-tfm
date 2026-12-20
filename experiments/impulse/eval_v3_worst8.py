"""Targeted apples-to-apples Fold-0 test of Impulse-T1 v3 (guardrails + multi-TFM + multi-config) on the 8 worst losses."""

from __future__ import annotations

import glob
import gzip
import os
import pickle
import re
import warnings
from pathlib import Path

import pandas as pd

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
warnings.filterwarnings("ignore")

from tabarena.benchmark.experiment import Experiment, ExperimentBatchRunner
from tabarena.benchmark.task.metadata.collection import TaskMetadataCollection

from impulse.beyondarena_adapter import ImpulseT1V3ExecModel

WORST_8 = [
    "ghanas_indigenous_intel",
    "pancreatic_cancer_mouse_detection",
    "early_stage_diabetes_risk_prediction",
    "musk",
    "prostate_cancer_detection",
    "cardiotocography",
    "marketing_campaign",
    "video_game_fps_prediction",
]


def main() -> None:
    tc_all = TaskMetadataCollection.from_preset("BeyondArena")
    meta_df = tc_all.to_dataframe().drop_duplicates("tabarena_task_name")

    chosen = []
    for base in WORST_8:
        matches = [n for n in meta_df["tabarena_task_name"] if re.sub(r"-[0-9a-f]{12}$", "", n).lower() == base]
        if matches:
            chosen.append(matches[0])
    print(f"Running Impulse-T1-v3 on {len(chosen)} worst-loss datasets: {chosen}", flush=True)

    tc = tc_all.subset([(ds, 0, 0) for ds in chosen])
    tc.materialize()

    out_dir = "results/impulse/v3_worst8"
    exp_v3 = Experiment(
        name="Impulse-T1-v3",
        method_cls=ImpulseT1V3ExecModel,
        method_kwargs=dict(size="large", num_estimators=8, n_folds=3, use_multi_tfm=True, use_realmlp=True, device="auto"),
    )
    runner = ExperimentBatchRunner(expname=out_dir, task_metadata=tc, debug_mode=False, raise_on_failure=False)
    runner.run_all(methods=[exp_v3])

    rows = []
    for p in sorted(glob.glob(f"{out_dir}/data/Impulse-T1-v3/*/0_0/results.pkl")):
        with gzip.open(p, "rb") as f:
            r = pickle.load(f)
        ds = Path(p).parent.parent.name
        base = re.sub(r"-[0-9a-f]{12}$", "", ds).lower()
        rows.append({"base": base, "v3_err": float(r["metric_error"])})
    v3_df = pd.DataFrame(rows)

    cuda_df = pd.read_csv("results/impulse/beyondarena_cuda/raw_Impulse-T1-TrackA-CUDA_fold0_142.csv")
    cuda_df["base"] = cuda_df["dataset"].map(lambda s: re.sub(r"-[0-9a-f]{12}$", "", s).lower())
    live = pd.read_parquet("results/func_refine/gap/perds_beyondarena.parquet")
    live["base"] = live["name"].str.lower()
    kumo = live[live["name_method"] == "Kumo-Tabular (default)"][["base", "e", "split"]].rename(columns={"e": "kumo_live"})

    cmp = v3_df.merge(cuda_df[["base", "metric_error"]].rename(columns={"metric_error": "tracka_cuda"}), on="base").merge(kumo, on="base")
    cmp["v3_vs_tracka_%"] = 100.0 * (cmp["tracka_cuda"] - cmp["v3_err"]) / cmp["tracka_cuda"].clip(lower=1e-9)
    cmp["v3_vs_kumo_%"] = 100.0 * (cmp["kumo_live"] - cmp["v3_err"]) / cmp["kumo_live"].clip(lower=1e-9)
    print("\n=== Impulse-T1 v3 vs TrackA-CUDA vs Live Kumo on 8 Worst-Loss Datasets (Exact Fold 0) ===")
    print(cmp[["base", "split", "tracka_cuda", "v3_err", "kumo_live", "v3_vs_tracka_%", "v3_vs_kumo_%"]].round(4).to_string(index=False))
    w = (cmp["v3_err"] < cmp["tracka_cuda"]).sum()
    print(f"\nv3 beats TrackA-CUDA on {w}/{len(cmp)} | median gain = {cmp['v3_vs_tracka_%'].median():+.2f}% | mean gain = {cmp['v3_vs_tracka_%'].mean():+.2f}%")


if __name__ == "__main__":
    main()
