"""Score local Impulse-T1 BeyondArena results against the LIVE Dec 2026 BeyondArena field.

Compares local fold-0 results (e.g. results/impulse/beyondarena_local/raw_Impulse-T1.csv)
against per-dataset mean errors from the live Dec 2026 BeyondArena leaderboard
(results/func_refine/gap/perds_beyondarena.parquet).

Note: perds_beyondarena.parquet stores all-fold dataset averages, whereas local runs
evaluate fold 0 only. Results are therefore a directional signal; for an exact
apples-to-apples check, also pass --baseline-csv with Kumo_frozen run on the same fold-0 tasks.
"""
from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
GAP_DIR = ROOT / "results/func_refine/gap"
REF = "RandomForest (default)"


def normalize_ds(name: str) -> str:
    """Strip trailing 12-hex hash suffix (e.g. 'airfoil_self_noise-6278f0ada559' -> 'airfoil_self_noise')."""
    s = re.sub(r"-[0-9a-f]{12}$", "", str(name).strip())
    return s.lower()


def load_live_field():
    p = pd.read_parquet(GAP_DIR / "perds_beyondarena.parquet").rename(
        columns={"name": "dataset", "name_method": "method", "e": "metric_error"}
    )
    wide = p.pivot_table(index="dataset", columns="method", values="metric_error")
    for c in wide.columns:
        wide[c] = wide[c].fillna(wide[REF])
    meta = p.drop_duplicates("dataset").set_index("dataset")[["metric", "task", "rows", "features", "split"]]
    return wide, meta


def compute_elo(wide: pd.DataFrame, meta: pd.DataFrame, rounds: int = 100) -> pd.DataFrame:
    from bencheval.evaluator import BenchmarkEvaluator as BE

    df = wide.stack().rename("metric_error").reset_index()
    df["fold"] = 0
    df = df.join(meta[["metric", "task"]].rename(columns={"task": "problem_type"}), on="dataset")
    df["time_train_s"] = 0.0
    df["time_infer_s"] = 0.0
    ta = BE(
        method_col="method",
        task_col="dataset",
        seed_column="fold",
        error_col="metric_error",
        columns_to_agg_extra=["time_train_s", "time_infer_s"],
        groupby_columns=["metric", "problem_type"],
    )
    lb = ta.leaderboard(
        data=df,
        include_elo=True,
        include_winrate=True,
        elo_kwargs=dict(calibration_framework=REF, calibration_elo=1000, BOOTSTRAP_ROUNDS=rounds),
    )
    return lb.sort_values("elo", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--raw-csv",
        type=str,
        default=str(ROOT / "results/impulse/beyondarena_local/raw_Impulse-T1.csv"),
    )
    ap.add_argument("--extra-csv", type=str, nargs="*", default=[])
    ap.add_argument("--rounds", type=int, default=100)
    args = ap.parse_args()

    wide, meta = load_live_field()
    norm_to_live = {normalize_ds(ds): ds for ds in wide.index}

    dfs = [pd.read_csv(args.raw_csv)] + [pd.read_csv(p) for p in args.extra_csv]
    local = pd.concat(dfs, ignore_index=True)
    local["live_ds"] = local["dataset"].map(lambda x: norm_to_live.get(normalize_ds(x)))
    matched = local.dropna(subset=["live_ds"]).copy()
    unmatched = sorted(local.loc[local["live_ds"].isna(), "dataset"].unique())
    print(f"Matched {matched['live_ds'].nunique()} / {local['dataset'].nunique()} datasets to live BeyondArena field.")
    if unmatched:
        print("Unmatched:", unmatched[:10])

    # Subset live field to the matched datasets
    ds_list = sorted(matched["live_ds"].unique())
    sub_wide = wide.loc[ds_list].copy()
    sub_meta = meta.loc[ds_list].copy()

    methods_added = []
    for method, grp in matched.groupby("method"):
        s = grp.groupby("live_ds")["metric_error"].mean()
        sub_wide[method] = s.reindex(ds_list)
        methods_added.append(method)

    lb = compute_elo(sub_wide, sub_meta, rounds=args.rounds)
    out_csv = Path(args.raw_csv).parent / "elo_live_matched.csv"
    lb.to_csv(out_csv)

    print(f"\n=== Live Dec 2026 BeyondArena Field (Matched {len(ds_list)} datasets, Fold-0 local vs Live all-fold mean) ===")
    top_cols = ["elo", "elo+", "elo-", "rank", "winrate"]
    print(lb[top_cols].head(20).round(2).to_string())

    for m in methods_added:
        if m in lb.index:
            rank = int(list(lb.index).index(m)) + 1
            print(f"\n--> {m}: Rank #{rank}/{len(lb)} | Elo {lb.loc[m, 'elo']:.1f} | Winrate {lb.loc[m, 'winrate']:.3f}")

    # Head-to-head against key live entrants
    targets = [
        "TabPFN-4-Thinking (max)",
        "TabPFN-4-Plus",
        "TabPFN-3.5-Thinking (max)",
        "Causilo 1.5",
        "Kumo-Tabular",
        "TabPFN-3.5",
        "Seldon",
        "LimiX-2-1016",
        "TabICLv2 (default)",
    ]
    # Find exact column names in sub_wide
    for m in methods_added:
        print(f"\n=== Head-to-Head for {m} on {len(ds_list)} matched datasets ===")
        e_m = sub_wide[m]
        for t in targets:
            matches = [c for c in sub_wide.columns if t.lower() in c.lower()]
            if not matches:
                continue
            col = matches[0]
            e_t = sub_wide[col]
            diff = e_t - e_m  # positive = m has lower error (m wins)
            wins = int((diff > 1e-9).sum())
            losses = int((diff < -1e-9).sum())
            ties = int((diff.abs() <= 1e-9).sum())
            rel = ((e_t - e_m) / e_t.clip(lower=1e-9)) * 100.0
            print(
                f"  vs {col:30s}: {wins:2d}W - {ties:2d}T - {losses:2d}L "
                f"(win%={100*(wins+0.5*ties)/len(ds_list):5.1f}%, med_rel={rel.median():+6.2f}%, mean_rel={rel.mean():+6.2f}%)"
            )


if __name__ == "__main__":
    main()
