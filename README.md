# Guided-TFM: Small-Model-Guided Tabular Foundation Models

Research repository for combining pretrained Tabular Foundation Models (e.g., `TabPFN-v2`, `TabICL`, `TabDPT`) with a fast, dataset-specific small guiding model (e.g., shallow GBDT / distilled student) to beat SOTA tabular models on accuracy and the accuracy–compute Pareto frontier.

## Documents
- [`RESEARCH_PLAN.md`](RESEARCH_PLAN.md) — Core thesis, `Guided-TFM` architecture (3 coupled mechanisms), ablations, and falsification pilot protocol.
- [`LITERATURE_REVIEW.md`](LITERATURE_REVIEW.md) — 2024–2026 survey of Tabular Foundation Models, distillation, context selection/routing, `PFN-Boost`, and gap analysis.

## Handoff / Continuation Notes
If you are picking this up in Antigravity on another machine (e.g., M5 Max for the pilot or a CUDA box for full TabArena):
1. Read `RESEARCH_PLAN.md` and `LITERATURE_REVIEW.md`.
2. Next immediate step: run the **Falsification Pilot** (Section 4 of `RESEARCH_PLAN.md`) on 10–15 OpenML / TabArena datasets to verify that `Guided-TFM` beats standalone `TabPFN-v2`, `LightGBM`, `Post-Hoc Ensemble`, kNN-retrieved `TabPFN`, and `PFN-Boost`.
