"""Targeted verification of Impulse-T1 v2 on the 10 worst v1 failure datasets (text, wide-D, temporal, Large 1M)."""

from __future__ import annotations

import glob
import gzip
import os
import pickle
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
warnings.filterwarnings("ignore")

from tabarena.benchmark.experiment import Experiment, ExperimentBatchRunner
from tabarena.benchmark.task.metadata.collection import TaskMetadataCollection

from impulse.beyondarena_adapter import ImpulseT1V2ExecModel

TARGET_BASES = [
    "emscad",
    "prostate_cancer_detection",
    "california_house_prices_2020",
    "dementia_prediction",
    "anes_voting_2026",
    "aps_failure",
    "kickstarter",
    "ieee_fraud_detection",
    "mercari_price_suggestion_1m",
    "electric_motor_temperature_prediction",
]


def main() -> None:
    tc_all = TaskMetadataCollection.from_preset("BeyondArena")
    meta_df = tc_all.to_dataframe().drop_duplicates("tabarena_task_name")

    chosen = []
    for base in TARGET_BASES:
        matches = [n for n in meta_df["tabarena_task_name"] if re.sub(r"-[0-9a-f]{12}$", "", n).lower() == base]
        if matches:
            chosen.append(matches[0])
    print(f"Running Impulse-T1-v2 probe on {len(chosen)} hardest failure datasets:", chosen, flush=True)

    tc = tc_all.subset([(ds, 0, 0) for ds in chosen])
    tc.materialize()

    out_dir = "results/impulse/beyondarena_v2"
    exp = Experiment(
        name="Impulse-T1-v2",
        method_cls=ImpulseT1V2ExecModel,
        method_kwargs=dict(
            size="large",
            num_estimators=8,
            min_ttft_rows=800,
            max_ttft_rows=8000,
            n_tune_layers=4,
            n_steps=40,
            lr=3e-5,
            fs_kl_weight=0.05,
            device="auto",
        ),
    )
    runner = ExperimentBatchRunner(expname=out_dir, task_metadata=tc, debug_mode=False, raise_on_failure=False)
    runner.run_all(methods=[exp])

    # Collect v2 results and compare to v1 + live Kumo-Tabular
    rows = []
    for p in sorted(glob.glob(f"{out_dir}/data/Impulse-T1-v2/*/0_0/results.pkl")):
        with gzip.open(p, "rb") as f:
            r = pickle.load(f)
        ds = Path(p).parent.parent.name
        base = re.sub(r"-[0-9a-f]{12}$", "", ds).lower()
        rows.append(
            {
                "dataset": ds,
                "base": base,
                "v2_err": float(r["metric_error"]),
                "time_s": float(r.get("time_train_s", 0)) + float(r.get("time_infer_s", 0)),
            }
        )
    v2_df = pd.DataFrame(rows)

    v1_df = pd.read_csv("results/impulse/beyondarena_local/raw_Impulse-T1.csv")
    v1_df["base"] = v1_df["dataset"].map(lambda s: re.sub(r"-[0-9a-f]{12}$", "", s).lower())
    live = pd.read_parquet("results/func_refine/gap/perds_beyondarena.parquet")
    live["base"] = live["name"].str.lower()
    kumo = live[live["name_method"] == "Kumo-Tabular (default)"][["base", "e", "rows", "split"]].rename(columns={"e": "kumo_live"})
    t4 = live[live["name_method"] == "TabPFN-4-Plus"][["base", "e"]].rename(columns={"e": "tabpfn4_live"})

    cmp = (
        v2_df.merge(v1_df[["base", "metric_error"]].rename(columns={"metric_error": "v1_err"}), on="base", how="left")
        .merge(kumo, on="base", how="left")
        .merge(t4, on="base", how="left")
    )
    cmp["v2_vs_v1_%"] = 100.0 * (cmp["v1_err"] - cmp["v2_err"]) / cmp["v1_err"].clip(lower=1e-9)
    cmp["v2_vs_kumo_%"] = 100.0 * (cmp["kumo_live"] - cmp["v2_err"]) / cmp["kumo_live"].clip(lower=1e-9)
    print("\n=== Impulse-T1 v2 Probe on the 10 Worst v1 Failure Datasets ===")
    print(
        cmp[["base", "rows", "split", "v1_err", "v2_err", "kumo_live", "tabpfn4_live", "v2_vs_v1_%", "v2_vs_kumo_%", "time_s"]]
        .round(4)
        .to_string(index=False)
    )
    w_v1 = (cmp["v2_err"] < cmp["v1_err"]).sum()
    w_kumo = (cmp["v2_err"] < cmp["kumo_live"]).sum()
    print(f"\nSummary: v2 beats v1 on {w_v1}/{len(cmp)} | v2 beats Live Kumo-Tabular on {w_kumo}/{len(cmp)}!")


if __name__ == "__main__":
    main()
