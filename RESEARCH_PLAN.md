# Research Plan: Small-Model-Guided Tabular Foundation Models (`Guided-TFM`)

## 1. Objective & Thesis

**Goal:** Beat state-of-the-art pretrained Tabular Foundation Models (`TabPFN-v2/2.5/3`, `TabICL`, `TabDPT`) and classical tabular SOTA (`LightGBM`, `CatBoost`, `XGBoost`, `AutoGluon` ensembles) on **predictive accuracy** and the **accuracy–compute/latency Pareto frontier**.

**Core Thesis:** Most existing work runs in the direction `TFM -> Small Model` (distilling a TFM into a small student for speed, or seeding a GBDT with TFM logits as in `PFN-Boost`). We reverse the arrow (`Small Model -> TFM`): fit **one fast, full-dataset small model** $f_{\text{small}}$ on CPU, and use it to **guide** a frozen pretrained TFM—controlling *what context rows/features the TFM sees*, *what target/residual manifold it models*, and *which test queries even need a TFM forward pass*.

**Why a small model can help a large TFM beat itself:**
1. **Global-to-local compression:** $f_{\text{small}}$ sees all $N$ training rows and all $d$ features at once, overcoming TFM context-window limits and attention dilution.
2. **Complementary inductive bias:** A tree-based guide (shallow GBDT / CatBoost / LightGBM) natively captures sharp axis-aligned splits, ignores irrelevant noise features, and is scale-invariant across mixed types—fixing the exact blind spots of smooth neural ICL priors.

---

## 2. Proposed Method: `Guided-TFM`

Given training data $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^N$, fit a fast global guide $f_{\text{small}}$ (e.g., lightweight LightGBM/CatBoost, <1s on CPU) with $K$-fold **out-of-fold (OOF)** predictions $\hat{f}_{\text{oof}}(x_i)$. No TFM weights are fine-tuned; the framework is backbone-agnostic (`TabPFN-v2`, `TabICL`, `TabDPT`).

### Mechanism 1: Supervised-Geometry Context & Feature Routing
- When $N$ exceeds the TFM's optimal context size $m$ (e.g., $m \in [1000, 3000]$), retrieve the top-$m$ context rows for each test query $x$ using **tree leaf co-occurrence proximity** from $f_{\text{small}}$:
  $$s(x, x_i) = \frac{1}{T} \sum_{t=1}^T \mathbb{I}\big[\text{leaf}_t(x) = \text{leaf}_t(x_i)\big]$$
- Optionally prune dead/zero-importance features (ranked by $f_{\text{small}}$ gain/split importance) when $d$ is high.
- **Contrast with prior work:** Unlike Euclidean kNN (`LoCalPFN`), unsupervised latent medoids (`LUCoS`), or static clustering (`MixturePFN`), leaf proximity is *supervised*, scale-invariant, handles categoricals/missingness natively, and automatically filters noise columns.

### Mechanism 2: Control-Variate Residual / Logit-Steered ICL (Reverse `PFN-Boost`)
- **Regression:** Construct OOF residuals $r_i = y_i - \lambda \hat{f}_{\text{oof}}(x_i)$ with shrinkage weight $\lambda \in [0, 1]$ chosen via OOF CV. Run the TFM in-context on the retrieved context $\{(x_i, r_i)\}_{i \in \mathcal{N}_m(x)}$ to predict $\hat{r}_{\text{TFM}}(x)$, and output:
  $$\hat{y}(x) = \lambda \hat{f}_{\text{small}}(x) + \hat{r}_{\text{TFM}}(x)$$
- **Classification:** Use OOF logits $\hat{z}_{\text{oof}}(x_i)$ as a prior offset / logit-space steering signal (or predict calibrated residual corrections in probability/margin space on top of $\hat{z}_{\text{small}}(x)$).
- **Safe fallback on tiny $N$:** When $N$ is very small and GBDT is weak, OOF CV automatically shrinks $\lambda \to 0$, recovering standalone TFM without degradation.
- **Theoretical framing:** Variance reduction via control variates / semiparametric regression—removing global trend and sharp splits reduces $\text{Var}(r) \ll \text{Var}(y)$, yielding a smoother residual function better matched to the TFM's synthetic prior.

### Mechanism 3: Uncertainty-Gated Selective Deferral
- For test queries where $f_{\text{small}}$ has high confidence (e.g., calibrated probability near 0 or 1, or small ensemble spread across folds/trees), **skip the TFM entirely** and return $f_{\text{small}}(x)$.
- Only uncertain/boundary/OOD queries are routed through Mechanisms 1–2.
- Sweeping the deferral threshold $\tau$ traces a smooth **accuracy vs. inference latency/FLOPs Pareto curve** from 0% to 100% TFM utilization.

---

## 3. Crucial Reviewer Objection & Killer Ablation

**Expected objection:** *"Isn't this just ensembling a GBDT with TabPFN?"*

**Required proof:** We must explicitly show:
$$\text{Guided-TFM} > \text{Post-Hoc Ensemble } (w \cdot \text{GBDT} + (1-w)\cdot \text{TFM}) > \text{PFN-Boost} > \text{Standalone TFM / GBDT}$$

Specifically, isolate each mechanism via ablations:
1. **Context ablation:** Random subsampling vs. Euclidean kNN (`LoCalPFN`-style) vs. **Leaf-Proximity Context**.
2. **Target ablation:** Raw target $y$ + post-hoc blending vs. `PFN-Boost` (`TFM -> GBDT`) vs. **Residual/Logit-Steered ICL** (`GBDT -> TFM`).
3. **Deferral ablation:** Random deferral vs. **Uncertainty-Gated Deferral** (accuracy vs. % TFM calls / wall-clock ms).

---

## 4. Phase 1: Falsification Pilot (Run Locally on M5 Max)

Before investing in a full TabArena sweep, run a fast pilot to test whether the gains are real and consistent.

### Scope
- **Backbone:** `TabPFN-v2` (and `TabICL` if available).
- **Datasets (10–15 diverse OpenML / TabArena tasks):**
  - 3–4 small datasets ($N < 2\text{k}$) — verify zero degradation ($\lambda \to 0$ safety).
  - 4–5 medium-to-large datasets ($N \in [10\text{k}, 50\text{k}]$) — primary regime where context routing + residual control variates should shine.
  - 3–4 high-dimensional / noisy-feature datasets ($d \ge 50$) — test supervised geometry & feature pruning.
  - Balanced across **regression** and **binary/multiclass classification**.
- **Baselines:**
  1. Standalone `TabPFN-v2` (default context sampling)
  2. Standalone `LightGBM` (default / lightly tuned)
  3. Standalone `CatBoost` (optional)
  4. **Post-Hoc Ensemble** (`w * LightGBM + (1-w) * TabPFN-v2`, OOF-tuned $w$)
  5. **kNN-Retrieved `TabPFN-v2`** (Euclidean kNN context, `LoCalPFN`-style)
  6. **`PFN-Boost`** (`TabPFN-v2` OOF logits/preds $\to$ `LightGBM` on residuals)
  7. **`Guided-TFM` (ours):** Leaf-Proximity Context + Residual/Logit Steering + Deferral sweep
- **Metrics:**
  - Regression: RMSE, $R^2$, CRPS / NLL (probabilistic calibration).
  - Classification: Log-loss, ROC-AUC, Brier score.
  - Efficiency: % TFM queries deferred, FLOPs / query count (note: reserve final wall-clock latency claims for CUDA GPU).

### Hardware Notes
- **M5 Max (Pilot):** Fast enough for 10–15 datasets. Use `PYTORCH_ENABLE_MPS_FALLBACK=1` and `float32` if `tabpfn` hits MPS op quirks.
- **CUDA GPU (Paper Final):** Move final **TabArena** full sweep (50+ datasets, multi-fold CV) and all **wall-clock latency Pareto curves** to a standard NVIDIA GPU (A100 / H100 / L40S / RTX 4090) so TFM timings benefit from FlashAttention/CUDA graphs and comparisons against CPU GBDTs are completely fair.

---

## 5. Phase 2: Full Paper Roadmap (If Pilot Succeeds)
1. **Scale evaluation to full TabArena** (`github.com/autogluon/tabarena`) + ScoringBench (proper probabilistic scoring rules for regression).
2. **Test backbone generality:** Show the exact same `Guided-TFM` wrapper improves `TabPFN-v2`, `TabICL`, and `TabDPT`.
3. **Test guide generality:** Compare shallow `LightGBM` vs. `CatBoost` vs. `TabM` vs. a **distilled TFM student** as the guide $f_{\text{small}}$.
4. **Theory section:** Formalize residual ICL as a finite-context control variate / semiparametric Bayes estimator (variance reduction bound + conformal risk control for selective deferral).
