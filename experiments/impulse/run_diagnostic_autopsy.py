"""Fast 5-dataset Diagnostic Autopsy of Impulse-T1 v2 + Diagnostic Layer on M5 Max.

Tests 5 canonical BeyondArena failure regimes:
  1. forensic_glass_identification  (tiny N=214, multiclass — tests 1-SE overfitting gate)
  2. prostate_cancer_detection      (wide D=15,154 — tests supervised top-480 selection)
  3. emscad                         (text-heavy binary — tests TF-IDF+SVD featurizer)
  4. california_house_prices_2020   (text + temporal regression — tests text+datetime+temporal split)
  5. aps_failure                    (imbalanced large N=76k x 170 — tests CONTEXT_STARVED flag + full-data GBDT)
"""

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

from impulse.beyondarena_adapter import ImpulseT1V2ExecModel

TARGETS = [
    "forensic_glass_identification",
    "prostate_cancer_detection",
    "emscad",
    "california_house_prices_2020",
    "aps_failure",
]


def main() -> None:
    tc_all = TaskMetadataCollection.from_preset("BeyondArena")
    meta_df = tc_all.to_dataframe().drop_duplicates("tabarena_task_name")

    chosen = []
    for base in TARGETS:
        matches = [n for n in meta_df["tabarena_task_name"] if re.sub(r"-[0-9a-f]{12}$", "", n).lower() == base]
        if matches:
            chosen.append(matches[0])

    print(f"Running 5-dataset Diagnostic Autopsy on: {chosen}", flush=True)
    tc = tc_all.subset([(ds, 0, 0) for ds in chosen])
    tc.materialize()

    out_dir = "results/impulse/diag_autopsy_5"
    diag_dir = f"{out_dir}/diagnostics"
    exp = Experiment(
        name="Impulse-T1-v2-Diag",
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
            diag_dir=diag_dir,
            device="auto",
        ),
    )
    runner = ExperimentBatchRunner(expname=out_dir, task_metadata=tc, debug_mode=False, raise_on_failure=False)
    runner.run_all(methods=[exp])

    rows = []
    for p in sorted(glob.glob(f"{out_dir}/data/Impulse-T1-v2-Diag/*/0_0/results.pkl")):
        with gzip.open(p, "rb") as f:
            r = pickle.load(f)
        ds = Path(p).parent.parent.name
        base = re.sub(r"-[0-9a-f]{12}$", "", ds).lower()
        rows.append(
            {
                "base": base,
                "v2_err": float(r["metric_error"]),
                "time_s": round(float(r.get("time_train_s", 0)) + float(r.get("time_infer_s", 0)), 1),
            }
        )
    v2_df = pd.DataFrame(rows)
    v1_df = pd.read_csv("results/impulse/beyondarena_local/raw_Impulse-T1.csv")
    v1_df["base"] = v1_df["dataset"].map(lambda s: re.sub(r"-[0-9a-f]{12}$", "", s).lower())
    live = pd.read_parquet("results/func_refine/gap/perds_beyondarena.parquet")
    live["base"] = live["name"].str.lower()
    kumo = live[live["name_method"] == "Kumo-Tabular (default)"][["base", "e"]].rename(columns={"e": "kumo_live"})

    cmp = v2_df.merge(v1_df[["base", "metric_error"]].rename(columns={"metric_error": "v1_err"}), on="base").merge(
        kumo, on="base"
    )
    cmp["v2_vs_v1_%"] = 100.0 * (cmp["v1_err"] - cmp["v2_err"]) / cmp["v1_err"].clip(lower=1e-9)
    cmp["v2_vs_kumo_%"] = 100.0 * (cmp["kumo_live"] - cmp["v2_err"]) / cmp["kumo_live"].clip(lower=1e-9)
    print("\n=== 5-Dataset Diagnostic Autopsy Summary ===")
    print(cmp.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
