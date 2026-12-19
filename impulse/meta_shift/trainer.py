"""Episodic Meta-Fine-Tuning Trainer for Kumo-Tabular (Track B: Grouped Distribution Shift).

Supports all 4 experimental arms cleanly:
  - Arm 0: frozen       (baseline, 0 steps)
  - Arm 1: iid          (meta-training on IID episodes only — control for extra steps)
  - Arm 2: grouped      (meta-training on unseen-group episodes only)
  - Arm 3: grouped_kl   (L_grouped + alpha * L_iid + lambda * KL(p_frozen || p_theta))

Adapts the last `n_tune_layers` of `inner.icl_block` (+ norm + head) while keeping Stage 1
`row_embedding` frozen. Saves compact delta checkpoints (~70 MB) that can be loaded cleanly
into KumoTabular with zero extra inference-time compute.
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sdm
import torch
import torch.nn.functional as F

from impulse.backbones import KumoTabularModel, _prep_df_for_sdm
from impulse.meta_shift.grouped_gen import Episode, sample_grouped_episode

warnings.filterwarnings("ignore")


def get_tunable_params(inner: torch.nn.Module, n_tune_layers: int = 4) -> dict[str, torch.nn.Parameter]:
    icl = inner.icl_block
    n_layers = len(icl.layers)
    start = max(0, n_layers - n_tune_layers)
    tunable: dict[str, torch.nn.Parameter] = {}
    for i in range(start, n_layers):
        for name, p in icl.layers[i].named_parameters():
            tunable[f"icl_block.layers.{i}.{name}"] = p
    for name, p in icl.norm.named_parameters():
        tunable[f"icl_block.norm.{name}"] = p
    for name, p in icl.head.named_parameters():
        tunable[f"icl_block.head.{name}"] = p
    return tunable


def extract_episode_embeddings(
    kumo: sdm.models.KumoTabular,
    inner: torch.nn.Module,
    ep: Episode,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Run frozen Stage-1 RowEmbedding once to get (R_all, y_ctx_proc, y_qry_proc, n_ctx)."""
    df_ctx = _prep_df_for_sdm(ep.X_ctx)
    df_qry = _prep_df_for_sdm(ep.X_qry)
    n_ctx = len(df_ctx)
    df_all = pd.concat([df_ctx, df_qry], ignore_index=True)
    target_col = "__target__"
    y_all = np.concatenate([ep.y_ctx, ep.y_qry])
    df_all[target_col] = y_all

    stypes = sdm.infer_stypes(df_ctx)
    stypes[target_col] = "categorical" if ep.task == "classification" else "numerical"
    table = sdm.TableTensor.from_pandas(df=df_all, stypes=stypes, device=device)

    captured: dict[str, torch.Tensor] = {}

    def _hook(module, args, kwargs, output):
        if "R" not in captured:
            R = output[0] if output.dim() == 3 else output
            captured["R"] = R.detach().clone()
            y_arg = args[1] if len(args) > 1 else kwargs.get("y")
            if y_arg is not None:
                y0 = y_arg[0] if y_arg.dim() == 2 else y_arg
                captured["y_ctx"] = y0.detach().clone()

    handle = inner.row_embedding.register_forward_hook(_hook, with_kwargs=True)
    try:
        gen = torch.Generator(device=device).manual_seed(seed)
        kumo.eval()
        with torch.no_grad():
            _ = kumo(
                x_context=table[:n_ctx].drop_columns(target_col),
                y_context=table[:n_ctx, target_col],
                x_query=table[n_ctx:].drop_columns(target_col),
                num_estimators=1,
                generator=gen,
            )
    finally:
        handle.remove()

    R_all = inner.row_project(captured["R"]).detach().clone()
    y_ctx_proc = captured["y_ctx"].detach().clone()

    # Align y_qry to the exact label shift/standardization applied by Kumo's recipe on y_ctx
    if ep.task == "classification":
        y_ctx_raw = np.asarray(ep.y_ctx, dtype=int)
        y_ctx_p_np = y_ctx_proc.cpu().numpy().astype(int)
        # Build exact raw->proc class map from context
        cls_map = {}
        for r_val, p_val in zip(y_ctx_raw, y_ctx_p_np):
            cls_map[int(r_val)] = int(p_val)
        y_qry_mapped = np.array([cls_map[int(v)] for v in ep.y_qry], dtype=np.int64)
        y_qry_t = torch.tensor(y_qry_mapped, dtype=torch.long, device=device)
        y_ctx_t = y_ctx_proc.long()
    else:
        # Match exact affine target transform (Standardize + optional FlipSign) from y_ctx
        y_c_raw = np.asarray(ep.y_ctx, dtype=np.float64)
        y_c_proc = y_ctx_proc.cpu().numpy().astype(np.float64)
        slope, intercept = np.polyfit(y_c_raw, y_c_proc, 1)
        y_q_proc = slope * np.asarray(ep.y_qry, dtype=np.float64) + intercept
        y_qry_t = torch.tensor(y_q_proc, dtype=torch.float32, device=device)
        y_ctx_t = y_ctx_proc.float()

    return R_all, y_ctx_t, y_qry_t, n_ctx


def _icl_query_loss(
    inner: torch.nn.Module,
    R_all: torch.Tensor,
    y_ctx: torch.Tensor,
    y_qry: torch.Tensor,
    n_ctx: int,
    task: str,
    n_classes: int,
    ref_probs: torch.Tensor | None = None,
    kl_weight: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward through icl_block and return (task_loss, kl_loss)."""
    q_out = inner.icl_block(R_all.clone().unsqueeze(0), y_ctx.clone().unsqueeze(0))[0]

    if task == "classification":
        logits = q_out[:, :n_classes]
        task_loss = F.cross_entropy(logits, y_qry)
        if ref_probs is not None and kl_weight > 0.0:
            log_p = F.log_softmax(logits, dim=-1)
            kl_loss = F.kl_div(log_p, ref_probs, reduction="batchmean")
        else:
            kl_loss = torch.zeros((), device=R_all.device)
    else:
        # Mean over 999 quantiles -> Huber/L2 loss
        pred_mean = q_out.mean(dim=-1)
        task_loss = F.smooth_l1_loss(pred_mean, y_qry)
        if ref_probs is not None and kl_weight > 0.0:
            kl_loss = F.mse_loss(pred_mean, ref_probs)
        else:
            kl_loss = torch.zeros((), device=R_all.device)

    return task_loss, kl_loss


def train_meta_arm(
    *,
    arm: str,  # "iid", "grouped", "grouped_kl"
    task: str = "classification",
    n_steps: int = 100,
    n_tune_layers: int = 4,
    lr: float = 1e-5,
    weight_decay: float = 1e-2,
    alpha_iid: float = 0.5,
    lambda_kl: float = 0.5,
    grad_clip: float = 1.0,
    device_str: str = "mps",
    seed: int = 42,
    save_path: str | Path | None = None,
    log_every: int = 20,
) -> dict[str, Any]:
    """Run one episodic meta-training arm and optionally save compact weight delta."""
    assert arm in ("iid", "grouped", "grouped_kl")
    device = torch.device(device_str if (device_str != "mps" or torch.backends.mps.is_available()) else "cpu")

    kumo = KumoTabularModel.get_shared_model(task, "large", device)
    inner = next(iter(kumo.models.values()))
    tunable = get_tunable_params(inner, n_tune_layers=n_tune_layers)
    n_trainable = sum(p.numel() for p in tunable.values())

    # Save exact frozen weights so we can restore & compute frozen ref_probs cleanly
    orig_state = {k: p.detach().clone() for k, p in tunable.items()}

    for p in inner.parameters():
        p.requires_grad_(False)
    for p in tunable.values():
        p.requires_grad_(True)

    opt = torch.optim.AdamW(list(tunable.values()), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps), eta_min=lr * 0.1)

    t0 = time.time()
    losses_main, losses_iid, losses_kl, grad_norms = [], [], [], []
    step_seed_base = seed * 100_000

    try:
        for step in range(1, n_steps + 1):
            ep_seed = step_seed_base + step * 17

            # 1. Sample primary episode (grouped or iid)
            primary_mode = "iid" if arm == "iid" else "grouped"
            ep_main = sample_grouped_episode(task=task, seed=ep_seed, split_mode=primary_mode, shift_strength=1.0)
            R_m, y_c_m, y_q_m, n_c_m = extract_episode_embeddings(kumo, inner, ep_main, device, seed=ep_seed)

            # 2. For grouped_kl, also sample an IID anchor episode and compute frozen reference
            R_i = y_c_i = y_q_i = ref_i = None
            n_c_i = 0
            ep_iid = None
            if arm == "grouped_kl":
                ep_iid = sample_grouped_episode(task=task, seed=ep_seed + 1, split_mode="iid", shift_strength=1.0)
                R_i, y_c_i, y_q_i, n_c_i = extract_episode_embeddings(kumo, inner, ep_iid, device, seed=ep_seed + 1)

                # Temporarily swap in frozen weights to compute exact p_frozen on IID query set
                cur_state = {k: p.detach().clone() for k, p in tunable.items()}
                with torch.no_grad():
                    for k, p in tunable.items():
                        p.copy_(orig_state[k])
                    inner.eval()
                    out_ref = inner.icl_block(R_i.clone().unsqueeze(0), y_c_i.clone().unsqueeze(0))[0]
                    if task == "classification":
                        ref_i = F.softmax(out_ref[:, : ep_iid.n_classes], dim=-1).detach()
                    else:
                        ref_i = out_ref.mean(dim=-1).detach()
                    for k, p in tunable.items():
                        p.copy_(cur_state[k])

            # 3. Trainable forward + backward
            inner.train()
            opt.zero_grad(set_to_none=True)

            loss_m, _ = _icl_query_loss(inner, R_m, y_c_m, y_q_m, n_c_m, task, ep_main.n_classes)
            total_loss = loss_m

            l_iid_val = 0.0
            l_kl_val = 0.0
            if arm == "grouped_kl" and ep_iid is not None and R_i is not None:
                loss_i, loss_kl = _icl_query_loss(
                    inner, R_i, y_c_i, y_q_i, n_c_i, task, ep_iid.n_classes, ref_probs=ref_i, kl_weight=lambda_kl
                )
                total_loss = loss_m + alpha_iid * loss_i + lambda_kl * loss_kl
                l_iid_val = float(loss_i.item())
                l_kl_val = float(loss_kl.item())

            if not torch.isfinite(total_loss):
                continue

            total_loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(list(tunable.values()), grad_clip))
            opt.step()
            sched.step()

            losses_main.append(float(loss_m.item()))
            losses_iid.append(l_iid_val)
            losses_kl.append(l_kl_val)
            grad_norms.append(gnorm)

            if step % log_every == 0 or step == 1 or step == n_steps:
                el = time.time() - t0
                print(
                    f"[{arm:10s} | step {step:4d}/{n_steps}] "
                    f"loss={np.mean(losses_main[-log_every:]):.4f} "
                    f"iid={np.mean(losses_iid[-log_every:]):.4f} "
                    f"kl={np.mean(losses_kl[-log_every:]):.4f} "
                    f"gnorm={np.mean(grad_norms[-log_every:]):.3f} "
                    f"({el/step:.2f}s/step)",
                    flush=True,
                )

        # Compute compact weight delta and save if requested
        delta = {k: (tunable[k].detach() - orig_state[k]).cpu() for k in tunable}
        delta_l2 = float(np.sqrt(sum(float(v.float().pow(2).sum()) for v in delta.values())))
        if save_path is not None:
            sp = Path(save_path)
            sp.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "arm": arm,
                    "task": task,
                    "n_steps": n_steps,
                    "n_tune_layers": n_tune_layers,
                    "seed": seed,
                    "delta": delta,
                },
                sp,
            )
    finally:
        # Always restore shared Kumo model back to exact frozen weights!
        with torch.no_grad():
            for k, p in tunable.items():
                p.copy_(orig_state[k])
                p.requires_grad_(False)
        inner.eval()
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()

    elapsed = time.time() - t0
    return {
        "arm": arm,
        "task": task,
        "n_steps": n_steps,
        "n_trainable_params": n_trainable,
        "elapsed_s": round(elapsed, 2),
        "sec_per_step": round(elapsed / max(1, n_steps), 3),
        "loss_start": round(float(np.mean(losses_main[: min(10, len(losses_main))])), 4),
        "loss_end": round(float(np.mean(losses_main[-min(10, len(losses_main)) :])), 4),
        "mean_grad_norm": round(float(np.mean(grad_norms)), 4),
        "delta_l2": round(delta_l2, 5),
        "save_path": str(save_path) if save_path else None,
    }


def apply_delta_context(kumo: sdm.models.KumoTabular, delta: dict[str, torch.Tensor] | None):
    """Context manager that temporarily applies a saved meta-finetuned delta to KumoTabular."""
    import contextlib

    @contextlib.contextmanager
    def _ctx():
        if delta is None:
            yield
            return
        inner = next(iter(kumo.models.values()))
        param_map = dict(inner.named_parameters())
        orig = {k: param_map[k].detach().clone() for k in delta if k in param_map}
        try:
            with torch.no_grad():
                for k, d_t in delta.items():
                    if k in param_map:
                        p = param_map[k]
                        p.add_(d_t.to(p.device, dtype=p.dtype))
            yield
        finally:
            with torch.no_grad():
                for k, o_t in orig.items():
                    param_map[k].copy_(o_t)

    return _ctx()
