"""Official TabArena AbstractExecModel adapter for Guided-TFM."""

from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.special import expit, softmax
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder

from tabarena.benchmark.exec_models.base import AbstractExecModel

from .backbones import get_device
from .guide import (
    compute_weighted_leaf_proximity,
    extract_tree_gain_weights,
    shannon_gain_feature_mask,
)
from .method import (
    batched_local_clf,
    batched_local_multiclass_newton,
    batched_local_reg,
    select_lambda_regression,
    select_mode_classification,
)


class GuidedTFMExecModel(AbstractExecModel):
    """TabArena-compatible Guided-TFM execution model (TabPFN-v2 or TabICL backbone)."""

    preprocess_data = True
    preprocess_label = True

    def __init__(
        self,
        problem_type: str,
        eval_metric,
        *,
        backbone: str = "tabpfn",
        device: str = "auto",
        context_size: int = 800,
        n_batches: int = 10,
        n_estimators: int = 2,
        n_splits: int = 5,
        seed: int = 42,
        **kwargs,
    ):
        super().__init__(problem_type=problem_type, eval_metric=eval_metric, **kwargs)
        self.backbone = backbone
        self.device = get_device(device)
        self.context_size = context_size
        self.n_batches = n_batches
        self.n_estimators = n_estimators
        self.n_splits = n_splits
        self.seed = seed

    def _fit_preprocessor(self, X: pd.DataFrame) -> np.ndarray:
        cat_cols = [
            c for c in X.columns
            if isinstance(X[c].dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(X[c])
            or pd.api.types.is_string_dtype(X[c])
            or pd.api.types.is_bool_dtype(X[c])
        ]
        num_cols = [c for c in X.columns if c not in cat_cols]
        transformers = []
        if num_cols:
            transformers.append(("num", SimpleImputer(strategy="median"), num_cols))
        if cat_cols:
            transformers.append(
                (
                    "cat",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                        encoded_missing_value=-2,
                    ),
                    cat_cols,
                )
            )
        self._ct = ColumnTransformer(transformers=transformers, remainder="drop")
        return self._ct.fit_transform(X).astype(np.float32)

    def _transform_X_np(self, X: pd.DataFrame) -> np.ndarray:
        return self._ct.transform(X).astype(np.float32)

    def _fit(self, X: pd.DataFrame, y: pd.Series, X_val=None, y_val=None):
        X_tr = self._fit_preprocessor(X)
        self._task = "regression" if self.problem_type == "regression" else "classification"

        if self._task == "regression":
            y_tr = y.to_numpy(dtype=np.float64)
            self._n_classes = 1
        else:
            y_tr = y.to_numpy(dtype=int)
            self._n_classes = int(len(np.unique(y_tr)))

        n_tr = len(X_tr)
        n_est = 100 if n_tr < 1000 else 200
        params = dict(
            n_estimators=n_est,
            learning_rate=0.05,
            num_leaves=15 if n_tr < 1000 else 31,
            colsample_bytree=0.8,
            subsample=0.8,
            random_state=self.seed,
            n_jobs=1,
            verbose=-1,
        )

        self._fold_models = []
        if self._task == "regression":
            oof_F = np.zeros(n_tr, dtype=np.float64)
            for tr_i, va_i in KFold(self.n_splits, shuffle=True, random_state=self.seed).split(X_tr):
                m = lgb.LGBMRegressor(**params).fit(X_tr[tr_i], y_tr[tr_i])
                oof_F[va_i] = m.predict(X_tr[va_i])
                self._fold_models.append(m)
            self._full_model = lgb.LGBMRegressor(**params).fit(X_tr, y_tr)
            oof_prob = oof_F
        else:
            oof_F = (
                np.zeros(n_tr, dtype=np.float64)
                if self._n_classes == 2
                else np.zeros((n_tr, self._n_classes), dtype=np.float64)
            )
            for tr_i, va_i in StratifiedKFold(self.n_splits, shuffle=True, random_state=self.seed).split(X_tr, y_tr):
                m = lgb.LGBMClassifier(**params).fit(X_tr[tr_i], y_tr[tr_i])
                oof_F[va_i] = m.predict(X_tr[va_i], raw_score=True)
                self._fold_models.append(m)
            self._full_model = lgb.LGBMClassifier(**params).fit(X_tr, y_tr)
            oof_prob = expit(oof_F) if self._n_classes == 2 else softmax(oof_F, axis=1)

        train_leaves = self._full_model.predict(X_tr, pred_leaf=True)
        tree_weights = extract_tree_gain_weights(self._full_model, power=0.5)
        is_modern_long_ctx = self.backbone.lower() in {"tabicl", "tabpfn-v3", "tabpfn-v3.5", "tabpfn-v3.5-fast"}
        feat_mask, d_eff, _ = shannon_gain_feature_mask(
            self._full_model,
            n_tr,
            X_tr.shape[1],
            context_size=self.context_size,
            mult=1.5,
            d_prune_threshold=200 if is_modern_long_ctx else 50,
            prune_when_n_exceeds_ctx=not is_modern_long_ctx,
        )

        self._X_train = X_tr
        self._y_train = y_tr
        self._guide_state = {
            "oof_F": oof_F,
            "oof_prob": oof_prob,
            "train_leaves": train_leaves,
            "tree_weights": tree_weights,
            "feat_mask": feat_mask,
            "d_eff": d_eff,
        }

        eval_name = getattr(self.eval_metric, "name", str(self.eval_metric))
        if self._task == "regression":
            self._lam_star, self._eta_star = select_lambda_regression(
                X_tr, y_tr, self._guide_state, self.backbone, self.device,
                context_size=self.context_size, n_estimators=self.n_estimators, seed=self.seed,
            )
        else:
            self._lam_star, self._eta_star = select_mode_classification(
                X_tr, y_tr, self._guide_state, self.backbone, self.device, self._n_classes,
                context_size=self.context_size, n_estimators=self.n_estimators,
                eval_metric_name=eval_name, seed=self.seed,
            )
        return self

    def _predict_guide_test(self, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._task == "regression":
            test_F = np.mean([m.predict(X_te) for m in self._fold_models], axis=0)
            test_prob = test_F
        else:
            test_F = np.mean([m.predict(X_te, raw_score=True) for m in self._fold_models], axis=0)
            test_prob = expit(test_F) if self._n_classes == 2 else softmax(test_F, axis=1)
        test_leaves = self._full_model.predict(X_te, pred_leaf=True)
        return test_F, test_prob, test_leaves

    def _predict(self, X: pd.DataFrame) -> pd.Series:
        if self._task == "classification":
            proba = self._predict_proba(X)
            return pd.Series(np.argmax(proba.to_numpy(), axis=1), index=X.index)

        X_te = self._transform_X_np(X)
        test_F, _, test_leaves = self._predict_guide_test(X_te)
        if self._lam_star > 0.0 and self._eta_star == 0.0:
            preds = self._lam_star * test_F
        else:
            leaf_prox = compute_weighted_leaf_proximity(
                test_leaves, self._guide_state["train_leaves"], self._guide_state["tree_weights"]
            )
            r_tr = self._y_train - self._lam_star * self._guide_state["oof_F"]
            r_hat = batched_local_reg(
                self._X_train, r_tr, X_te, leaf_prox, self.backbone, self.device,
                context_size=self.context_size, n_batches=self.n_batches,
                n_estimators=self.n_estimators, feat_mask=self._guide_state["feat_mask"], seed=self.seed,
            )
            preds = self._lam_star * test_F + self._eta_star * r_hat
        return pd.Series(preds, index=X.index)

    def _predict_proba(self, X: pd.DataFrame) -> pd.DataFrame | pd.Series:
        X_te = self._transform_X_np(X)
        test_F, test_prob, test_leaves = self._predict_guide_test(X_te)
        leaf_prox = compute_weighted_leaf_proximity(
            test_leaves, self._guide_state["train_leaves"], self._guide_state["tree_weights"]
        )
        if self._lam_star == 0.0:
            probs = batched_local_clf(
                self._X_train, self._y_train, X_te, leaf_prox, self.backbone, self.device,
                n_classes=self._n_classes, context_size=self.context_size,
                n_batches=self.n_batches, n_estimators=self.n_estimators,
                feat_mask=self._guide_state["feat_mask"], seed=self.seed,
            )
        else:
            probs = batched_local_multiclass_newton(
                self._X_train, self._y_train, self._guide_state["oof_prob"],
                X_te, test_F, test_prob, leaf_prox, self.backbone, self.device,
                n_classes=self._n_classes, context_size=self.context_size,
                n_batches=self.n_batches, n_estimators=self.n_estimators,
                feat_mask=self._guide_state["feat_mask"], eta=self._eta_star, seed=self.seed,
            )
        if self._n_classes == 2:
            p1 = np.clip(probs, 1e-6, 1 - 1e-6)
            return pd.DataFrame({0: 1.0 - p1, 1: p1}, index=X.index)
        return pd.DataFrame(np.clip(probs, 1e-6, 1 - 1e-6), index=X.index, columns=list(range(self._n_classes)))


class StandaloneTFMExecModel(AbstractExecModel):
    """Apples-to-apples standalone TFM baseline using identical TabArena preprocessing."""

    preprocess_data = True
    preprocess_label = True

    def __init__(
        self,
        problem_type: str,
        eval_metric,
        *,
        backbone: str = "tabpfn-v3.5-fast",
        device: str = "auto",
        context_size: int = 10000,
        n_estimators: int = 4,
        seed: int = 42,
        **kwargs,
    ):
        super().__init__(problem_type=problem_type, eval_metric=eval_metric, **kwargs)
        self.backbone = backbone
        self.device = get_device(device)
        self.context_size = context_size
        self.n_estimators = n_estimators
        self.seed = seed

    def _fit(self, X: pd.DataFrame, y: pd.Series, X_val=None, y_val=None):
        from .backbones import make_tfm_model

        cat_cols = [
            c for c in X.columns
            if isinstance(X[c].dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(X[c])
            or pd.api.types.is_string_dtype(X[c])
            or pd.api.types.is_bool_dtype(X[c])
        ]
        num_cols = [c for c in X.columns if c not in cat_cols]
        transformers = []
        if num_cols:
            transformers.append(("num", SimpleImputer(strategy="median"), num_cols))
        if cat_cols:
            transformers.append(
                (
                    "cat",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                        encoded_missing_value=-2,
                    ),
                    cat_cols,
                )
            )
        self._ct = ColumnTransformer(transformers=transformers, remainder="drop")
        X_tr = self._ct.fit_transform(X).astype(np.float32)

        self._task = "regression" if self.problem_type == "regression" else "classification"
        if self._task == "regression":
            y_tr = y.to_numpy(dtype=np.float64)
            self._n_classes = 1
        else:
            y_tr = y.to_numpy(dtype=int)
            self._n_classes = int(len(np.unique(y_tr)))

        if len(X_tr) > self.context_size:
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(len(X_tr), size=self.context_size, replace=False)
            X_tr, y_tr = X_tr[idx], y_tr[idx]

        self._model = make_tfm_model(
            self.backbone, self._task, self.device, n_estimators=self.n_estimators, seed=self.seed
        )
        self._model.fit(X_tr, y_tr)
        return self

    def _predict(self, X: pd.DataFrame) -> pd.Series:
        if self._task == "classification":
            proba = self._predict_proba(X)
            return pd.Series(np.argmax(proba.to_numpy(), axis=1), index=X.index)
        X_te = self._ct.transform(X).astype(np.float32)
        return pd.Series(np.asarray(self._model.predict(X_te), dtype=np.float64), index=X.index)

    def _predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        X_te = self._ct.transform(X).astype(np.float32)
        probs = np.asarray(self._model.predict_proba(X_te), dtype=np.float64)
        full_p = np.zeros((len(X_te), self._n_classes), dtype=np.float64)
        for j, c in enumerate(self._model.classes_):
            full_p[:, int(c)] = probs[:, j]
        full_p = np.clip(full_p, 1e-6, 1 - 1e-6)
        return pd.DataFrame(full_p, index=X.index, columns=list(range(self._n_classes)))
