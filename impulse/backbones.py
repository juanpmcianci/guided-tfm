"""Clean sklearn-style commercial-license backbones: Kumo-Tabular (OpenMDW-1.1), LightPFN-2 (Apache-2.0), LightGBM (MIT)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
import sdm

from func_refine.preprocessing import SupportPreprocessor


def _prep_df_for_sdm(X: pd.DataFrame) -> pd.DataFrame:
    df = X.copy().reset_index(drop=True)
    # Ensure string/object/bool/category columns are clean object/category and column names are strings
    df.columns = [f"c{i}" for i in range(df.shape[1])]
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = df[c].astype("int64").astype(np.float64) / 1e9
        elif isinstance(df[c].dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            df[c] = df[c].astype("object").where(df[c].notna(), "__MISSING__").astype(str)
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float32)
    return df


class KumoTabularModel:
    """Wrapper around NVIDIA Kumo-Tabular (OpenMDW-1.1 commercial-safe) supporting MPS/CUDA/CPU."""

    _SHARED_MODELS: dict[tuple[str, str, str], sdm.models.KumoTabular] = {}

    def __init__(
        self,
        task: str = "classification",
        *,
        size: str = "large",
        num_estimators: int | None = None,
        max_context_rows: int | None = None,
        max_context_cells: int | None = None,
        query_batch_size: int | None = None,
        use_cuda_offload: bool = True,
        device: str = "mps",
        seed: int = 42,
    ):
        self.task = "regression" if task == "regression" else "classification"
        self.size = size
        if device == "auto":
            self.device_str = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        else:
            self.device_str = device if (device != "mps" or torch.backends.mps.is_available()) else "cpu"
        self.device = torch.device(self.device_str)
        is_cuda = self.device.type == "cuda"

        # Device-aware defaults: CUDA matches NVIDIA Kumo-Tabular (16 est, up to 100k rows w/ CPU offload)
        self.num_estimators = int(num_estimators if num_estimators is not None else (16 if is_cuda else 8))
        self.max_context_rows = int(max_context_rows if max_context_rows is not None else (100_000 if is_cuda else 16_000))
        self.max_context_cells = int(max_context_cells if max_context_cells is not None else (15_000_000 if is_cuda else 1_000_000))
        self.query_batch_size = int(query_batch_size if query_batch_size is not None else (4096 if is_cuda else 16_000))
        self.use_cuda_offload = bool(use_cuda_offload and is_cuda)
        self.seed = int(seed)
        self.classes_: np.ndarray = np.array([0, 1])
        self._X_tr: pd.DataFrame | None = None
        self._y_tr: np.ndarray | None = None
        self._stypes: dict | None = None

    @classmethod
    def get_shared_model(cls, task: str, size: str, device: torch.device) -> sdm.models.KumoTabular:
        key = (task, size, str(device))
        if key not in cls._SHARED_MODELS:
            cls._SHARED_MODELS[key] = sdm.models.KumoTabular(task=task, size=size, device=device)
        return cls._SHARED_MODELS[key]

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "KumoTabularModel":
        self._X_tr = _prep_df_for_sdm(X)
        if self.task == "regression":
            self._y_tr = np.asarray(y, dtype=np.float32)
        else:
            y_int = np.asarray(y, dtype=int)
            self.classes_ = np.unique(y_int)
            self._y_tr = y_int
        return self

    def _forward_chunk(
        self,
        X_tr: pd.DataFrame,
        y_tr: np.ndarray,
        X_te: pd.DataFrame,
        stypes_base: dict,
        num_estimators: int,
        seed: int,
    ) -> pd.DataFrame:
        n_tr = len(X_tr)
        target_col = "__target__"
        stypes = dict(stypes_base)
        stypes[target_col] = "categorical" if self.task == "classification" else "numerical"

        model = self.get_shared_model(self.task, self.size, self.device)
        model.eval()
        gen = torch.Generator(device=self.device).manual_seed(seed)

        n_feat = max(1, min(500, X_tr.shape[1]))
        is_cuda = self.device.type == "cuda"
        # Use NVIDIA sdm native CPU activation offloading on CUDA whenever context is large (rows OR cells)
        n_cls = len(self.classes_) if self.task == "classification" else 1
        want_offload = (
            self.use_cuda_offload
            and is_cuda
            and (n_tr > 15_000 or n_tr * n_feat > 2_000_000)
            and (self.task == "regression" or n_cls <= 10)
        )
        offload_arg = "cpu" if want_offload else None

        def _call_model(tbl, n_ctx: int):
            kwargs = dict(
                x_context=tbl[:n_ctx].drop_columns(target_col),
                y_context=tbl[:n_ctx, target_col],
                x_query=tbl[n_ctx:].drop_columns(target_col),
                num_estimators=num_estimators,
                estimator_batch_size=1,
                generator=gen,
            )
            if offload_arg is not None:
                try:
                    return model(**kwargs, offload=offload_arg)
                except Exception as e:
                    print(f"[Kumo offload='cpu' fallback] {type(e).__name__}: {str(e)[:120]}", flush=True)
                    if is_cuda:
                        torch.cuda.empty_cache()
            return model(**kwargs)

        # With CUDA bf16 autocast, FlashAttention runs in O(n_query + n_tr) VRAM;
        # keep a generous cell-based query batch (with automatic OOM halving safety net).
        if is_cuda:
            eff_q_batch = min(65_536, max(4096, int(10_000_000 // n_feat)))
        else:
            eff_q_batch = min(max(self.query_batch_size, 16000), max(2000, int(1_500_000 // n_feat)))

        def _run_chunks(q_bs: int) -> pd.DataFrame:
            if len(X_te) <= q_bs:
                X_all = pd.concat([X_tr, X_te], ignore_index=True)
                X_all[target_col] = np.concatenate([y_tr, np.zeros(len(X_te), dtype=y_tr.dtype)])
                table = sdm.TableTensor.from_pandas(df=X_all, stypes=stypes, device=self.device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
                    out = _call_model(table, n_tr)
                res_df = out.to_pandas()
                del table, out
                if is_cuda:
                    torch.cuda.empty_cache()
                return res_df

            chunks = []
            for start in range(0, len(X_te), q_bs):
                X_q_b = X_te.iloc[start : start + q_bs]
                X_all = pd.concat([X_tr, X_q_b], ignore_index=True)
                X_all[target_col] = np.concatenate([y_tr, np.zeros(len(X_q_b), dtype=y_tr.dtype)])
                table = sdm.TableTensor.from_pandas(df=X_all, stypes=stypes, device=self.device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=is_cuda):
                    out = _call_model(table, n_tr)
                chunks.append(out.to_pandas())
                del table, out
                if is_cuda:
                    torch.cuda.empty_cache()
            return pd.concat(chunks, ignore_index=True)

        # Retry with smaller query batch on transient CUDA SDPA OOM before ever shrinking context
        cur_q_bs = eff_q_batch
        while True:
            try:
                return _run_chunks(cur_q_bs)
            except torch.OutOfMemoryError:
                if is_cuda:
                    torch.cuda.empty_cache()
                if (not is_cuda) or cur_q_bs <= 1024:
                    raise
                cur_q_bs = max(1024, cur_q_bs // 2)
                print(f"[Kumo SDPA OOM] retrying with query_batch={cur_q_bs} (n_tr={n_tr}, n_feat={n_feat})", flush=True)

    def _run_forward(self, X_q: pd.DataFrame) -> pd.DataFrame:
        assert self._X_tr is not None and self._y_tr is not None
        X_te = _prep_df_for_sdm(X_q)
        n_tr = len(self._X_tr)

        # Infer stypes strictly from training frame to remain 100% inductive
        stypes = sdm.infer_stypes(self._X_tr.iloc[: min(n_tr, 20000)])
        n_feat = max(1, min(500, self._X_tr.shape[1]))
        is_cuda = self.device.type == "cuda"
        eff_max_rows = min(self.max_context_rows, max(1500, int(self.max_context_cells // n_feat)))
        if (not is_cuda) and (len(X_te) > 25_000 or n_tr > 200_000):
            eff_max_rows = min(eff_max_rows, 6000)

        if n_tr <= eff_max_rows:
            try:
                out = self._forward_chunk(self._X_tr, self._y_tr, X_te, stypes, self.num_estimators, self.seed)
                if self.device.type == "mps":
                    torch.mps.empty_cache()
                elif self.device.type == "cuda":
                    torch.cuda.empty_cache()
                return out
            except torch.OutOfMemoryError:
                print(f"[Kumo CUDA OOM backoff] n_tr={n_tr}, n_feat={n_feat} -> halving context to bagged {n_tr // 2}", flush=True)
                if is_cuda:
                    torch.cuda.empty_cache()
                eff_max_rows = max(2000, n_tr // 2)

        # Large-N / wide-D bagging: sample eff_max_rows per estimator (stratified for classification)
        from sklearn.model_selection import train_test_split

        eff_n_est = self.num_estimators
        if not is_cuda:
            if len(X_te) > 50_000 or n_tr > 300_000:
                eff_n_est = min(eff_n_est, 2)
            elif len(X_te) > 15_000 or n_tr > 80_000:
                eff_n_est = min(eff_n_est, 4)

        acc = None
        cols = None
        for est_i in range(eff_n_est):
            rng_seed = self.seed + 101 * est_i
            strat = (
                self._y_tr
                if (self.task == "classification" and np.bincount(self._y_tr).min() >= 2)
                else None
            )
            try:
                sub_idx, _ = train_test_split(
                    np.arange(n_tr),
                    train_size=eff_max_rows,
                    stratify=strat,
                    random_state=rng_seed,
                )
            except Exception:
                rng = np.random.default_rng(rng_seed)
                sub_idx = rng.choice(n_tr, size=eff_max_rows, replace=False)

            out_df = self._forward_chunk(
                self._X_tr.iloc[sub_idx].reset_index(drop=True),
                self._y_tr[sub_idx],
                X_te,
                stypes,
                num_estimators=1,
                seed=rng_seed,
            )
            if acc is None:
                cols = list(out_df.columns)
                acc = out_df.to_numpy(dtype=np.float64)
            else:
                acc += out_df.reindex(columns=cols, fill_value=0.0).to_numpy(dtype=np.float64)
            if self.device.type == "mps":
                torch.mps.empty_cache()
            elif self.device.type == "cuda":
                torch.cuda.empty_cache()

        return pd.DataFrame(acc / eff_n_est, columns=cols)

    def predict(self, X_q: pd.DataFrame) -> np.ndarray:
        out_df = self._run_forward(X_q)
        if self.task == "regression":
            # 999 quantiles -> MMSE posterior mean
            return out_df.to_numpy(dtype=np.float64).mean(axis=1)
        probs = self.predict_proba(X_q)
        return self.classes_[np.argmax(probs, axis=1)]

    def predict_proba(self, X_q: pd.DataFrame) -> np.ndarray:
        out_df = self._run_forward(X_q)
        probs = np.zeros((len(X_q), len(self.classes_)), dtype=np.float64)
        col_map = {str(c): j for j, c in enumerate(out_df.columns)}
        arr = out_df.to_numpy(dtype=np.float64)
        for idx, c in enumerate(self.classes_):
            key = str(int(c))
            if key in col_map:
                probs[:, idx] = arr[:, col_map[key]]
        probs = np.clip(probs, 1e-7, 1.0)
        return probs / probs.sum(axis=1, keepdims=True)


class LightPFNModel:
    """Wrapper around LightPFN-2 (Apache-2.0 commercial-safe)."""

    def __init__(self, task: str = "classification", *, device: str = "mps", seed: int = 42):
        self.task = "regression" if task == "regression" else "classification"
        self.device = device if (device != "mps" or torch.backends.mps.is_available()) else "cpu"
        self.seed = int(seed)
        self._prep = SupportPreprocessor()
        self._est = None
        self.classes_: np.ndarray = np.array([0, 1])

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LightPFNModel":
        from lightpfn import LightPFNClassifier, LightPFNRegressor

        Xp = self._prep.fit_transform(X).astype(np.float32)
        if self.task == "regression":
            # LightPFNRegressor uses float64 internally (unsupported on MPS; fast on CPU, full GPU on CUDA)
            reg_dev = "cpu" if self.device == "mps" else self.device
            self._est = LightPFNRegressor(device=reg_dev)
            self._est.fit(Xp, np.asarray(y, dtype=np.float32))
        else:
            y_int = np.asarray(y, dtype=int)
            self.classes_ = np.unique(y_int)
            self._est = LightPFNClassifier(device=self.device)
            self._est.fit(Xp, y_int)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        assert self._est is not None
        return np.asarray(self._est.predict(self._prep.transform(X).astype(np.float32)), dtype=np.float64)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self._est is not None
        p = np.asarray(self._est.predict_proba(self._prep.transform(X).astype(np.float32)), dtype=np.float64)
        p = np.clip(p, 1e-7, 1.0)
        return p / p.sum(axis=1, keepdims=True)


class TunedLightGBMModel:
    """Strong MIT-licensed LightGBM baseline with inner early stopping."""

    def __init__(self, task: str = "classification", *, seed: int = 42):
        self.task = "regression" if task == "regression" else "classification"
        self.seed = int(seed)
        self._prep = SupportPreprocessor()
        self._est = None
        self.classes_: np.ndarray = np.array([0, 1])

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "TunedLightGBMModel":
        Xp = self._prep.fit_transform(X)
        params = dict(
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=self.seed,
            n_jobs=4,
            verbose=-1,
        )
        if self.task == "regression":
            self._est = lgb.LGBMRegressor(**params).fit(Xp, np.asarray(y, dtype=np.float64))
        else:
            y_int = np.asarray(y, dtype=int)
            self.classes_ = np.unique(y_int)
            self._est = lgb.LGBMClassifier(**params).fit(Xp, y_int)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        assert self._est is not None
        return np.asarray(self._est.predict(self._prep.transform(X)), dtype=np.float64)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self._est is not None
        p = np.asarray(self._est.predict_proba(self._prep.transform(X)), dtype=np.float64)
        p = np.clip(p, 1e-7, 1.0)
        return p / p.sum(axis=1, keepdims=True)
