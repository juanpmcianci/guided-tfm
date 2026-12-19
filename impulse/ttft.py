"""Function-Space Regularized Per-Dataset Test-Time Fine-Tuning (Kumo-TTFT v2).

Upgrades over v1:
  1. Function-Space Prior Anchor: adds KL(p_frozen || p_adapted) for classification or
     L2(q_frozen, q_adapted) for regression on each inner episode so updates cannot drift
     off the pretrained PFN posterior unless data likelihood strongly overrides it.
  2. Higher capacity & schedule: adapts last 4 of 24 ICL layers + norm + head for up to
     40 steps with cosine LR decay (3e-5 -> 3e-6) and early-stopping patience.
  3. Task-aligned inner-val early stopping: 1 - ROC-AUC for binary (when metric='roc_auc'),
     log-loss for multiclass, RMSE for regression.
  4. Inner-val optimal blend w * pred_TTFT + (1 - w) * pred_frozen (w in {0, 0.25, 0.5, 0.75, 1.0})
     chosen strictly on the held-out inner validation fold (guaranteed w=0 fallback).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import log_loss, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
import sdm

from impulse.backbones import KumoTabularModel, _prep_df_for_sdm


def _pinball_loss(quantiles: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    q = quantiles.shape[-1]
    alpha = torch.linspace(0.0, 1.0, q + 2, device=quantiles.device, dtype=quantiles.dtype)[1:-1]
    diff = targets.unsqueeze(-1) - quantiles
    return torch.maximum(alpha * diff, (alpha - 1.0) * diff).mean()


class KumoTTFTModel:
    """Kumo-Tabular with Function-Space Regularized Test-Time Fine-Tuning (v2)."""

    def __init__(
        self,
        task: str = "classification",
        *,
        size: str = "large",
        num_estimators: int = 4,
        n_tune_layers: int = 4,
        n_steps: int = 40,
        eval_every: int = 5,
        patience: int = 3,
        lr: float = 3e-5,
        weight_decay: float = 1e-2,
        fs_kl_weight: float = 0.05,
        binary_metric: str = "log_loss",  # "log_loss" or "roc_auc"
        device: str = "mps",
        seed: int = 42,
    ):
        self.task = "regression" if task == "regression" else "classification"
        self.size = size
        self.num_estimators = int(num_estimators)
        self.n_tune_layers = int(n_tune_layers)
        self.n_steps = int(n_steps)
        self.eval_every = int(eval_every)
        self.patience = int(patience)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.fs_kl_weight = float(fs_kl_weight)
        self.binary_metric = binary_metric
        self.device_str = device if (device != "mps" or torch.backends.mps.is_available()) else "cpu"
        self.device = torch.device(self.device_str)
        self.seed = int(seed)

        self.classes_: np.ndarray = np.array([0, 1])
        self._X_tr: pd.DataFrame | None = None
        self._y_tr: np.ndarray | None = None
        self._best_delta: dict[str, torch.Tensor] | None = None
        self.blend_w_: float = 0.0
        self.best_step_: int = 0
        self.val_loss_step0_: float = float("nan")
        self.val_loss_best_: float = float("nan")

    def _get_tunable_params(self, inner: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
        icl = inner.icl_block
        n_layers = len(icl.layers)
        start = max(0, n_layers - self.n_tune_layers)
        tunable: dict[str, torch.nn.Parameter] = {}
        for i in range(start, n_layers):
            for name, p in icl.layers[i].named_parameters():
                tunable[f"icl_block.layers.{i}.{name}"] = p
        for name, p in icl.norm.named_parameters():
            tunable[f"icl_block.norm.{name}"] = p
        for name, p in icl.head.named_parameters():
            tunable[f"icl_block.head.{name}"] = p
        return tunable

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "KumoTTFTModel":
        self._X_tr = _prep_df_for_sdm(X)
        if self.task == "regression":
            self._y_tr = np.asarray(y, dtype=np.float32)
            n_classes = 1
        else:
            y_int = np.asarray(y, dtype=int)
            self.classes_ = np.unique(y_int)
            self._y_tr = y_int
            n_classes = len(self.classes_)

        n = len(self._X_tr)
        if self.n_steps <= 0 or n < 60 or (self.task == "classification" and n_classes > 10):
            self._best_delta = None
            self.best_step_ = 0
            self.blend_w_ = 0.0
            return self

        kumo = KumoTabularModel.get_shared_model(self.task, self.size, self.device)
        inner = next(iter(kumo.models.values()))
        tunable = self._get_tunable_params(inner)

        orig_state = {k: p.detach().clone() for k, p in tunable.items()}
        best_state = {k: p.detach().clone() for k, p in tunable.items()}

        try:
            idx_all = np.arange(n)
            strat = self._y_tr if (self.task == "classification" and np.bincount(self._y_tr).min() >= 2) else None
            tr_i, va_i = train_test_split(idx_all, test_size=0.2, stratify=strat, random_state=self.seed)
            n_tr_in = len(tr_i)

            # Capture exact Kumo-Tabular RowEmbedding outputs & processed targets via one clean forward pass
            captured: dict[str, torch.Tensor] = {}

            def _capture_hook(module, args, kwargs, output):
                if "R" not in captured:
                    R = output[0] if output.dim() == 3 else output
                    captured["R"] = R.detach().clone()
                    y_arg = args[1] if len(args) > 1 else kwargs.get("y")
                    if y_arg is not None:
                        y0 = y_arg[0] if y_arg.dim() == 2 else y_arg
                        captured["y_tr"] = y0.detach().clone()

            handle = inner.row_embedding.register_forward_hook(_capture_hook, with_kwargs=True)
            try:
                stypes = sdm.infer_stypes(self._X_tr)
                target_col = "__target__"
                df_ord = self._X_tr.iloc[np.concatenate([tr_i, va_i])].reset_index(drop=True)
                y_ord = self._y_tr[np.concatenate([tr_i, va_i])]
                df_ord[target_col] = y_ord
                stypes[target_col] = "categorical" if self.task == "classification" else "numerical"
                table = sdm.TableTensor.from_pandas(df=df_ord, stypes=stypes, device=self.device)
                gen = torch.Generator(device=self.device).manual_seed(self.seed)
                kumo.eval()
                with torch.no_grad():
                    _ = kumo(
                        x_context=table[:n_tr_in].drop_columns(target_col),
                        y_context=table[:n_tr_in, target_col],
                        x_query=table[n_tr_in:].drop_columns(target_col),
                        num_estimators=1,
                        generator=gen,
                    )
            finally:
                handle.remove()

            if "R" not in captured or "y_tr" not in captured:
                raise RuntimeError("Failed to capture Kumo RowEmbedding activations.")

            R_all = inner.row_project(captured["R"]).detach()
            R_tr = R_all[:n_tr_in]
            y_tr_in = captured["y_tr"].long() if self.task == "classification" else captured["y_tr"].float()

            y_va_true = self._y_tr[va_i]
            cls_list = list(range(n_classes))
            cls_map = {int(c): i for i, c in enumerate(self.classes_)}
            y_va_idx = np.array([cls_map[int(v)] for v in y_va_true], dtype=int) if self.task == "classification" else y_va_true

            def predict_val() -> np.ndarray:
                kumo.eval()
                gen_v = torch.Generator(device=self.device).manual_seed(self.seed + 1000)
                with torch.no_grad():
                    out_v = kumo(
                        x_context=table[:n_tr_in].drop_columns(target_col),
                        y_context=table[:n_tr_in, target_col],
                        x_query=table[n_tr_in:].drop_columns(target_col),
                        num_estimators=2,
                        generator=gen_v,
                    ).to_pandas()
                if self.task == "regression":
                    return out_v.to_numpy(dtype=np.float64).mean(axis=1)
                probs = np.zeros((len(va_i), n_classes), dtype=np.float64)
                col_map = {str(c): j for j, c in enumerate(out_v.columns)}
                arr = out_v.to_numpy(dtype=np.float64)
                for idx_c, c_val in enumerate(self.classes_):
                    if str(int(c_val)) in col_map:
                        probs[:, idx_c] = arr[:, col_map[str(int(c_val))]]
                probs = np.clip(probs, 1e-7, 1.0)
                return probs / probs.sum(axis=1, keepdims=True)

            def score_val(pred: np.ndarray) -> float:
                if self.task == "regression":
                    return float(root_mean_squared_error(y_va_idx, pred))
                if n_classes == 2 and self.binary_metric == "roc_auc" and len(np.unique(y_va_idx)) == 2:
                    return float(1.0 - roc_auc_score(y_va_idx, pred[:, 1]))
                return float(log_loss(y_va_idx, np.clip(pred, 1e-7, 1.0), labels=cls_list))

            pred0 = predict_val()
            val0 = score_val(pred0)
            self.val_loss_step0_ = val0
            best_val = val0
            best_pred = pred0
            best_step = 0

            # Pre-sample episodes and precompute frozen prior predictive f_{phi_0} for Function-Space KL anchor
            rng = np.random.default_rng(self.seed)
            n_eps = min(10, self.n_steps)
            episodes = []
            inner.eval()
            with torch.no_grad():
                for _ in range(n_eps):
                    perm = rng.permutation(n_tr_in)
                    cut = max(8, int(0.75 * n_tr_in))
                    s_ep = torch.tensor(perm[:cut], dtype=torch.long, device=self.device)
                    q_ep = torch.tensor(perm[cut:], dtype=torch.long, device=self.device)
                    x_ep = torch.cat([R_tr[s_ep], R_tr[q_ep]], dim=0).clone()
                    out0 = inner.icl_block(x=x_ep, y=y_tr_in[s_ep]).detach()
                    if self.task == "classification":
                        ref0 = F.softmax(out0[:, :n_classes], dim=-1)
                    else:
                        ref0 = out0.mean(dim=-1)
                    episodes.append((s_ep, q_ep, ref0))

            for p in inner.parameters():
                p.requires_grad_(False)
            for p in tunable.values():
                p.requires_grad_(True)

            opt = torch.optim.AdamW(list(tunable.values()), lr=self.lr, weight_decay=self.weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.n_steps, eta_min=self.lr * 0.1)

            no_improve = 0
            for step in range(1, self.n_steps + 1):
                s_ep, q_ep, ref0 = episodes[(step - 1) % n_eps]
                inner.train()
                opt.zero_grad(set_to_none=True)
                x_ep = torch.cat([R_tr[s_ep], R_tr[q_ep]], dim=0).clone()
                out_ep = inner.icl_block(x=x_ep, y=y_tr_in[s_ep])
                if self.task == "classification":
                    logits = out_ep[:, :n_classes]
                    task_loss = F.cross_entropy(logits, y_tr_in[q_ep])
                    # Function-Space KL(p_frozen || p_adapted)
                    fs_reg = F.kl_div(F.log_softmax(logits, dim=-1), ref0, reduction="batchmean")
                else:
                    task_loss = _pinball_loss(out_ep, y_tr_in[q_ep])
                    fs_reg = F.mse_loss(out_ep.mean(dim=-1), ref0)

                loss = task_loss + self.fs_kl_weight * fs_reg
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(tunable.values()), 1.0)
                opt.step()
                sched.step()

                if step % self.eval_every == 0 or step == self.n_steps:
                    pv = predict_val()
                    v = score_val(pv)
                    if v < best_val and v < val0 * 0.998:
                        best_val = v
                        best_pred = pv
                        best_step = step
                        best_state = {k: p.detach().clone() for k, p in tunable.items()}
                        no_improve = 0
                    else:
                        no_improve += 1
                        if no_improve >= self.patience:
                            break

            self.best_step_ = best_step
            self.val_loss_best_ = best_val

            self.ttft_gate_ = {"accepted": False, "p_win": 0.0, "z_score": 0.0, "reason": "NO_IMPROVEMENT"}
            if best_step > 0:
                from impulse.diagnostics import paired_bootstrap_gate

                # Choose optimal inner-val blend w * pred_TTFT + (1 - w) * pred_frozen
                best_w = 0.0
                best_blend_v = val0
                best_cand = pred0
                for w in (0.25, 0.5, 0.75, 1.0):
                    cand = w * best_pred + (1.0 - w) * pred0
                    if self.task == "classification":
                        cand = np.clip(cand, 1e-7, 1.0)
                        cand /= cand.sum(axis=1, keepdims=True)
                    bv = score_val(cand)
                    if bv < best_blend_v:
                        best_blend_v = bv
                        best_w = w
                        best_cand = cand

                if best_w > 0.0:
                    gate = paired_bootstrap_gate(
                        y_va_idx,
                        pred0,
                        best_cand,
                        task=self.task,
                        binary_metric=self.binary_metric,
                        n_classes=n_classes,
                        n_boot=200,
                        min_p_win=0.85,
                        min_se_z=1.0,
                        min_rel_gain=0.002,
                        seed=self.seed,
                    )
                    self.ttft_gate_ = gate
                    if gate["accepted"]:
                        self.blend_w_ = best_w
                        self.val_loss_best_ = best_blend_v
                        self._best_delta = {k: (best_state[k] - orig_state[k]).cpu() for k in tunable}
                    else:
                        self.blend_w_ = 0.0
                        self._best_delta = None
                else:
                    self.blend_w_ = 0.0
                    self._best_delta = None
            else:
                self.blend_w_ = 0.0
                self._best_delta = None
        except Exception as e:
            print(f"[KumoTTFTv2 fallback] {type(e).__name__}: {str(e)[:120]}", flush=True)
            self._best_delta = None
            self.best_step_ = 0
            self.blend_w_ = 0.0
        finally:
            with torch.no_grad():
                for k, p in tunable.items():
                    p.copy_(orig_state[k])
                    p.requires_grad_(False)
            inner.eval()
            if self.device.type == "mps":
                torch.mps.empty_cache()
            elif self.device.type == "cuda":
                torch.cuda.empty_cache()
        return self

    def _run_both(self, X_q: pd.DataFrame) -> np.ndarray:
        wrapper = KumoTabularModel(
            task=self.task, size=self.size, num_estimators=self.num_estimators, device=self.device_str, seed=self.seed
        )
        wrapper._X_tr = self._X_tr
        wrapper._y_tr = self._y_tr
        wrapper.classes_ = self.classes_

        if self._best_delta is None or self.blend_w_ <= 0.0:
            return wrapper.predict(X_q) if self.task == "regression" else wrapper.predict_proba(X_q)

        # Predict frozen if blend_w_ < 1.0
        p_frozen = None
        if self.blend_w_ < 0.999:
            p_frozen = wrapper.predict(X_q) if self.task == "regression" else wrapper.predict_proba(X_q)

        kumo = KumoTabularModel.get_shared_model(self.task, self.size, self.device)
        inner = next(iter(kumo.models.values()))
        tunable = self._get_tunable_params(inner)
        orig_state = {k: p.detach().clone() for k, p in tunable.items()}
        try:
            with torch.no_grad():
                for k, p in tunable.items():
                    p.add_(self._best_delta[k].to(p.device, dtype=p.dtype))
            p_adapt = wrapper.predict(X_q) if self.task == "regression" else wrapper.predict_proba(X_q)
        finally:
            with torch.no_grad():
                for k, p in tunable.items():
                    p.copy_(orig_state[k])

        if p_frozen is None:
            return p_adapt
        out = self.blend_w_ * p_adapt + (1.0 - self.blend_w_) * p_frozen
        if self.task == "classification":
            out = np.clip(out, 1e-7, 1.0)
            out /= out.sum(axis=1, keepdims=True)
        return out

    def predict(self, X_q: pd.DataFrame) -> np.ndarray:
        out = self._run_both(X_q)
        if self.task == "regression":
            return out
        return self.classes_[np.argmax(out, axis=1)]

    def predict_proba(self, X_q: pd.DataFrame) -> np.ndarray:
        return self._run_both(X_q)
