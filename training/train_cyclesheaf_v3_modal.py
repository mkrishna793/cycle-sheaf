#!/usr/bin/env python3
"""
Deep Generalized Foundation Pretrainer for CycleSheaf-MS v3 ("ApexMS-74M" & "ApexMS-Deep-91M"):
  - Stage 0: 1-batch overfit & CUDA numerical stability check + optional OjasX v0.20.0 L4 benchmark
  - Stage 1: Real-Anchored Warm-Start (Tier 1 Real + Tier 4 Multi-CE/Polarity + stress regularization)
  - Stage 2: Full PerturbMS-25M All-Shard Streaming + 25% Mandatory Tier-1 Replay + Isomer Arenas + V-REx + JEPA + BondFlow
  - Stage 3: 100% Real-Only Calibration + Verifiable Fragment-Closure Cycle-GRPO (G=8, KL=0.04) + EMA/SWA + HF Hub Sync
"""
from __future__ import annotations

import copy
import gc
import json
import math
import os
import random
import subprocess
import sys
import time
import zlib
from collections import defaultdict, deque
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, Deque, Dict, Iterator, List, Optional, Sequence, Tuple

try:
    import modal
except ImportError:  # Allows importing losses/datasets on Kaggle/Colab/local without modal installed
    modal = None  # type: ignore
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.cyclesheaf_ms_v3 import (
    CycleSheafMSv3,
    CycleSheafV3Config,
    ELEM_MAX_COUNTS,
    IUPAC_MASSES,
    M_H,
    bond_matrix_to_rdkit_smiles,
)

DEFAULT_HF_REPO = "itz-mohana/apexms-74m-cyclesheaf-v3"
DEFAULT_HF_DATASET = "itz-mohana/perturbms-25m"

# ---------------------------------------------------------------------------
# Modal App, Image, Secret (`huggingface-secret`), and Persistent Volumes
# ---------------------------------------------------------------------------
def _modal_fn(**_kw):
    return (lambda fn: fn)


if modal is not None:
    app = modal.App("apexms-74m-cyclesheaf-v3")

    modal_image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git")
        .pip_install(
            "torch",
            "polars",
            "pyarrow",
            "numpy",
            "huggingface_hub",
            "hf-xet",
            "rdkit==2026.03.3",
            "git+https://github.com/mkrishna793/OjasX-open-source-CUDA.git@v0.20.0",
        )
        .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
        .add_local_dir(str(ROOT_DIR / "models"), remote_path="/root/models")
        .add_local_dir(str(ROOT_DIR / "training"), remote_path="/root/training")
    )

    data_vol = modal.Volume.from_name("chembioms-24m", create_if_missing=True)
    ckpt_vol = modal.Volume.from_name("chembioms-checkpoints", create_if_missing=True)
    hf_secret = modal.Secret.from_name("huggingface-secret")
else:
    app = None
    modal_image = None
    data_vol = None
    ckpt_vol = None
    hf_secret = None


def push_checkpoint_to_hf(
    local_file: Path,
    repo_id: str = DEFAULT_HF_REPO,
    path_in_repo: Optional[str] = None,
    metrics: Optional[Dict[str, Any]] = None,
    commit_message: Optional[str] = None,
) -> bool:
    """Upload checkpoint and companion JSON metrics to private Hugging Face Hub repo safely."""
    if not repo_id or not local_file.exists():
        return False
    try:
        from huggingface_hub import HfApi

        token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None
        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
        dest_path = path_in_repo or local_file.name
        msg = commit_message or f"Upload {dest_path}"
        api.upload_file(
            path_or_fileobj=str(local_file),
            path_in_repo=dest_path,
            repo_id=repo_id,
            repo_type="model",
            commit_message=msg,
        )
        if metrics is not None:
            metrics_path = local_file.with_suffix(".metrics.json")
            metrics_path.write_text(json.dumps(metrics, indent=2, default=str))
            api.upload_file(
                path_or_fileobj=str(metrics_path),
                path_in_repo=f"{Path(dest_path).stem}.metrics.json",
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Metrics for {dest_path}",
            )
        print(f"[HF Hub] Synced -> https://huggingface.co/{repo_id}/blob/main/{dest_path}", flush=True)
        return True
    except Exception as exc:
        print(f"[HF Hub Warning] Upload skipped ({exc}); continuing cleanly.", flush=True)
        return False


def get_best_amp_dtype(dev: torch.device | str) -> torch.dtype:
    """Use bfloat16 natively on sm>=80 (L4/A100/H100), float16 on sm70/75 (T4/V100)."""
    d = torch.device(dev)
    if d.type != "cuda" or not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability(d)
    return torch.bfloat16 if major >= 8 else torch.float16


# ===========================================================================
# 5 ANTI-MEMORIZATION LOSSES & REGULARIZERS
# ===========================================================================
def get_vrex_lambda(step: int, warmup_steps: int = 500, max_lam: float = 2.0) -> float:
    """Smooth linear V-REx variance penalty ramp: 0 -> max_lam after warmup."""
    if warmup_steps <= 0 or step >= warmup_steps:
        return float(max_lam)
    return float(max_lam) * (float(step) / float(warmup_steps))


def vrex_invariant_loss(
    per_sample_loss: torch.Tensor,
    env_ids: torch.Tensor,
    lam_vrex: float = 1.5,
    max_env_loss: float = 10.0,
) -> torch.Tensor:
    """V-REx Cross-Instrument / Cross-CE Invariant Risk Minimization (kills memorization)."""
    uniq_envs = torch.unique(env_ids)
    if len(uniq_envs) < 2 or lam_vrex <= 0.0:
        return per_sample_loss.mean()
    env_means = [
        per_sample_loss[env_ids == e].mean().clamp(max=max_env_loss)
        for e in uniq_envs
        if (env_ids == e).sum() >= 2
    ]
    if len(env_means) < 2:
        return per_sample_loss.mean()
    stacked = torch.stack(env_means)
    return stacked.mean() + lam_vrex * stacked.var(unbiased=False)


def jepa_vicreg_loss(z_pred: torch.Tensor, z_ema_tgt: torch.Tensor) -> torch.Tensor:
    """Causal Latent World-Model Loss + VICReg variance guard (prevents representation collapse)."""
    zp = F.normalize(z_pred.float(), dim=-1)
    zt = F.normalize(z_ema_tgt.detach().float(), dim=-1)
    l_inv = (1.0 - (zp * zt).sum(dim=-1)).mean()
    std_p = torch.sqrt(z_pred.float().var(dim=0, unbiased=False) + 1e-4)
    l_var = F.relu(1.0 - std_p).mean()
    return l_inv + 0.15 * l_var


def compute_power_law_edit_weights(edit_counts: torch.Tensor, alpha: float = 0.35) -> torch.Tensor:
    """Inverse frequency power-law class weights w_e ~ N_e^(-alpha) normalized to mean 1."""
    w = edit_counts.float().clamp(min=1.0).pow(-alpha)
    return (w / w.mean().clamp(min=1e-6)).clamp(0.2, 8.0)


@torch.no_grad()
def update_ema_model(model: nn.Module, ema_model: nn.Module, decay: float = 0.996) -> None:
    """Update EMA target encoder/teacher without gradient overhead."""
    for p_src, p_ema in zip(model.parameters(), ema_model.parameters()):
        p_ema.data.mul_(decay).add_(p_src.data, alpha=1.0 - decay)


def apply_stress_regularization(
    spec: Dict[str, torch.Tensor],
    training: bool = True,
    p_cond_drop: float = 0.25,
    p_prec_blind: float = 0.15,
    ppm_jitter: float = 8.0,
    intens_jitter: float = 0.15,
    p_weak_drop: float = 0.10,
    p_spec_drop: float = 0.30,
    p_iso_drop: float = 0.65,
    p_noise: float = 0.35,
    atom_counts: Optional[torch.Tensor] = None,
    p_peak_drop: Optional[float] = None,
    p_noise_peak: Optional[float] = None,
) -> Dict[str, torch.Tensor]:
    """
    Multi-PPM, Small-Molecule Protected & Isotope/Isolation-Window Stress Regularization:
      - 25% adduct_id / ce_ev dropout + 15% precursor-blind masking
      - Multi-scale PPM jitter (40% 2 ppm Orbitrap, 40% 8 ppm Q-TOF, 20% 20 ppm drift)
      - Protects sparse small-molecule spectra (100-250 Da, n_peaks <= 6/10) from destructive peak drops/noise
      - Realistic isolation-window simulation (35% wide +-2-4 Da MS1 isotope ratios + M+1/M+2 satellites; 65% narrow)
      - 30% sub-spectrum dropout & spurious background peak injection on dense spectra
    """
    if not training:
        return spec
    eff_weak_drop = p_weak_drop if p_peak_drop is None else float(p_peak_drop)
    eff_noise = p_noise if p_noise_peak is None else float(p_noise_peak)
    out = {k: v.clone() if torch.is_tensor(v) else v for k, v in spec.items()}
    dev = out["mz"].device
    B, K, N = out["mz"].shape

    # 1. Multi-scale instrument PPM jitter (peaks + neutral_m0 + prec_mz) & +-15% intensity jitter
    if float(ppm_jitter) <= 4.0:
        ppm_vec = torch.full((B, 1, 1), float(ppm_jitter), device=dev)
    else:
        u_ppm = torch.rand((B, 1, 1), device=dev)
        ppm_vec = torch.where(u_ppm < 0.40, 2.0, torch.where(u_ppm < 0.80, float(ppm_jitter), 20.0))
    ppm_scale = 1.0 + (torch.rand((B, K, N), device=dev) * 2.0 - 1.0) * (ppm_vec * 1e-6)
    out["mz"] = (out["mz"] * ppm_scale).clamp(min=0.0)
    m0_scale = 1.0 + (torch.rand((B,), device=dev) * 2.0 - 1.0) * (ppm_vec.view(B) * 1e-6)
    if "neutral_m0" in out and torch.is_tensor(out["neutral_m0"]):
        out["neutral_m0"] = (out["neutral_m0"] * m0_scale).clamp(min=1.0)
    if "prec_mz" in out and torch.is_tensor(out["prec_mz"]):
        out["prec_mz"] = (out["prec_mz"] * m0_scale.view(B, 1)).clamp(min=0.0)
    int_scale = 1.0 + (torch.rand((B, K, N), device=dev) * 2.0 - 1.0) * intens_jitter
    out["intens"] = (out["intens"] * int_scale).clamp(min=0.0)

    # 2. Weak-peak dropout (skip sparse <=6-peak spectra so 100-250 Da ions stay intact)
    pm = out["peak_mask"].bool()
    n_valid_pk = pm.sum(dim=-1, keepdim=True)
    is_top = out["intens"] >= (out["intens"].max(dim=-1, keepdim=True).values * 0.5)
    drop_pk = (torch.rand((B, K, N), device=dev) < eff_weak_drop) & pm & (~is_top) & (n_valid_pk > 6)
    out["peak_mask"] = pm & (~drop_pk)

    # 3. 25% adduct / CE condition dropout
    cond_drop = torch.rand((B, K), device=dev) < p_cond_drop
    out["adduct_id"] = torch.where(cond_drop, torch.zeros_like(out["adduct_id"]), out["adduct_id"])
    out["ce_ev"] = torch.where(cond_drop, torch.zeros_like(out["ce_ev"]), out["ce_ev"])

    # 4. 15% precursor-blind masking
    prec_drop = torch.rand((B, K), device=dev) < p_prec_blind
    out["prec_mz"] = torch.where(prec_drop, torch.zeros_like(out["prec_mz"]), out["prec_mz"])

    # 5. Isolation-window simulation: 35% wide-window isotope ratios + M+1/M+2 satellites; 65% narrow-window drop
    if "iso_wit" in out and torch.is_tensor(out["iso_wit"]):
        wide_win = torch.rand((B, K), device=dev) >= p_iso_drop
        if atom_counts is not None:
            ac = atom_counts.float().to(dev)
            c, n, o, s, cl, br = ac[:, 0], ac[:, 2], ac[:, 3], ac[:, 5], ac[:, 7], ac[:, 8]
            r_m1 = (0.0108 * c + 0.0037 * n).clamp(0.0, 1.0)
            r_m2 = (0.320 * cl + 0.973 * br + 0.044 * s + 0.002 * o + 0.5 * (0.0108 * c).pow(2)).clamp(0.0, 1.0)
            iso_sim = torch.stack([r_m1, r_m2], dim=-1).view(B, 1, 1, 2).expand(B, K, N, 2)
            out["iso_wit"] = torch.where(wide_win.unsqueeze(-1).unsqueeze(-1) & out["peak_mask"].unsqueeze(-1), torch.maximum(out["iso_wit"], iso_sim), torch.zeros_like(out["iso_wit"]))

            # Inject physical M+1 / M+2 satellites off the base peak when empty slots exist & n_valid_pk >= 4
            empty_iso = (~out["peak_mask"]) & out["spec_mask"].unsqueeze(-1) & wide_win.unsqueeze(-1) & (out["peak_mask"].sum(dim=-1, keepdim=True) >= 4)
            if empty_iso.any():
                bp_idx = out["intens"].masked_fill(~out["peak_mask"], -1.0).argmax(dim=-1, keepdim=True)
                bp_mz = torch.gather(out["mz"], -1, bp_idx)
                bp_int = torch.gather(out["intens"], -1, bp_idx)
                rank_e = torch.rand((B, K, N), device=dev).masked_fill(~empty_iso, -1.0)
                top2 = rank_e.topk(k=min(2, N), dim=-1).indices
                s1_mask = torch.zeros_like(empty_iso).scatter_(-1, top2[..., :1], True) & empty_iso & (r_m1.view(B, 1, 1) > 0.02)
                has_hal_s = ((s + cl + br) > 0.5).view(B, 1, 1)
                dm2 = torch.where(has_hal_s, 1.9970, 2.0067)
                s2_mask = (torch.zeros_like(empty_iso).scatter_(-1, top2[..., 1:2], True) & empty_iso & (r_m2.view(B, 1, 1) > 0.02)) if N >= 2 else torch.zeros_like(empty_iso)
                out["mz"] = torch.where(s1_mask, (bp_mz + 1.00335).to(out["mz"].dtype), out["mz"])
                out["intens"] = torch.where(s1_mask, (bp_int * r_m1.view(B, 1, 1)).clamp(min=0.005).to(out["intens"].dtype), out["intens"])
                out["mz"] = torch.where(s2_mask, (bp_mz + dm2).to(out["mz"].dtype), out["mz"])
                out["intens"] = torch.where(s2_mask, (bp_int * r_m2.view(B, 1, 1)).clamp(min=0.005).to(out["intens"].dtype), out["intens"])
                out["peak_mask"] = out["peak_mask"] | s1_mask | s2_mask
        elif p_iso_drop > 0.0:
            out["iso_wit"] = out["iso_wit"].masked_fill((~wide_win).unsqueeze(-1).unsqueeze(-1), 0.0)

    # 6. Random sub-spectrum dropout (always keep highest-peak spectrum k=0 or first valid)
    if K > 1:
        sm = out["spec_mask"].bool()
        keep_first = F.one_hot(sm.float().argmax(dim=1), num_classes=K).bool()
        drop_sp = (torch.rand((B, K), device=dev) < p_spec_drop) & (~keep_first)
        out["spec_mask"] = sm & (~drop_sp)
        out["peak_mask"] = out["peak_mask"] & out["spec_mask"].unsqueeze(-1)

    # 7. Spurious background contaminant peak injection (skip sparse <=9-peak small-molecule spectra)
    if eff_noise > 0.0 and "neutral_m0" in out:
        n_pk_cur = out["peak_mask"].sum(dim=-1, keepdim=True)
        empty_slots = (~out["peak_mask"]) & out["spec_mask"].unsqueeze(-1) & (n_pk_cur >= 10)
        if empty_slots.any():
            noise_trig = (torch.rand((B, K, 1), device=dev) < eff_noise) & empty_slots
            rand_rank = torch.rand((B, K, N), device=dev).masked_fill(~empty_slots, -1.0)
            top2_idx = rand_rank.topk(k=min(2, N), dim=-1).indices
            slot_mask = torch.zeros_like(empty_slots).scatter_(-1, top2_idx, True) & noise_trig
            if slot_mask.any():
                m0_hi = out["neutral_m0"].float().view(B, 1, 1).clamp(min=60.0)
                span = (m0_hi - 55.0).clamp(min=5.0)
                noise_mz = 50.0 + torch.rand((B, K, N), device=dev) * span
                noise_int = 0.01 + torch.rand((B, K, N), device=dev) * 0.07
                out["mz"] = torch.where(slot_mask, noise_mz.to(out["mz"].dtype), out["mz"])
                out["intens"] = torch.where(slot_mask, noise_int.to(out["intens"].dtype), out["intens"])
                out["peak_mask"] = out["peak_mask"] | slot_mask

    return out


def randomize_arena_batch(
    cand_mols: Dict[str, torch.Tensor],
    cand_mask: torch.Tensor,
    bond_cleave_tgt: Optional[torch.Tensor] = None,
    min_m: int = 6,
    max_m: int = 16,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Randomize arena size M in [min_m, max_m] and permute candidate order per sample
    so positive molecule is NEVER fixed at slot 0. Assumes input slot 0 is positive.
    """
    B, M_cur = cand_mask.shape
    dev = cand_mask.device
    target_m = min(M_cur, random.randint(min_m, max(min_m, min(max_m, M_cur))))

    # Slice [0..target_m) keeping slot 0 (positive) intact
    sliced = {k: v[:, :target_m] for k, v in cand_mols.items()}
    s_mask = cand_mask[:, :target_m].clone()
    s_cleave = bond_cleave_tgt[:, :target_m].clone() if bond_cleave_tgt is not None else None

    pos_idx = torch.zeros(B, dtype=torch.long, device=dev)
    out_mols = {k: v.clone() for k, v in sliced.items()}
    out_mask = s_mask.clone()
    out_cleave = s_cleave.clone() if s_cleave is not None else None

    for b in range(B):
        n_valid = int(s_mask[b].sum().item())
        if n_valid <= 1:
            continue
        perm_valid = torch.randperm(n_valid, device=dev)
        new_pos = int((perm_valid == 0).nonzero(as_tuple=False).item())
        pos_idx[b] = new_pos
        for k in out_mols:
            out_mols[k][b, :n_valid] = sliced[k][b, perm_valid]
        out_mask[b, :n_valid] = s_mask[b, perm_valid]
        if out_cleave is not None and s_cleave is not None:
            out_cleave[b, :n_valid] = s_cleave[b, perm_valid]
    return out_mols, out_mask, pos_idx, out_cleave


def randomize_batch_arena(
    batch: Dict[str, Any],
    min_m: int = 12,
    max_m: int = 16,
) -> Dict[str, Any]:
    """Vectorized GPU permutation of candidate slots (zero per-sample .item() syncs)."""
    cand_mols = batch["cand_mols"]
    cand_mask = batch["cand_mask"]
    b_cleave = batch.get("bond_cleave_tgt")
    cand_m0 = batch.get("cand_m0")
    B, M_cur = cand_mask.shape
    dev = cand_mask.device
    target_m = min(M_cur, random.randint(min_m, max(min_m, min(max_m, M_cur))))

    s_mask = cand_mask[:, :target_m]
    # Valid slots sort ahead of invalid slots (+2.0), randomized independently per row
    rand_scores = torch.rand((B, target_m), device=dev).masked_fill(~s_mask, 2.0)
    perm = torch.argsort(rand_scores, dim=-1)  # [B, target_m]
    pos_idx = (perm == 0).long().argmax(dim=-1)

    out_mols: Dict[str, torch.Tensor] = {}
    for k, v in cand_mols.items():
        sv = v[:, :target_m]
        expand_shape = (B, target_m) + (1,) * (sv.ndim - 2)
        idx = perm.view(expand_shape).expand_as(sv)
        out_mols[k] = torch.gather(sv, 1, idx)

    batch["cand_mols"] = out_mols
    batch["cand_mask"] = torch.gather(s_mask, 1, perm)
    batch["pos_idx"] = pos_idx
    if b_cleave is not None:
        sv_c = b_cleave[:, :target_m]
        batch["bond_cleave_tgt"] = torch.gather(sv_c, 1, perm.unsqueeze(-1).expand_as(sv_c))
    if torch.is_tensor(cand_m0):
        batch["cand_m0"] = torch.gather(cand_m0[:, :target_m], 1, perm)
    if "cand_iks" in batch:
        perm_cpu = perm.detach().cpu().tolist()
        batch["cand_iks"] = [[row[j] for j in perm_cpu[bi]] for bi, row in enumerate(batch["cand_iks"])]
    return batch


@torch.no_grad()
def mine_hard_arena_negatives(
    cand_vec: torch.Tensor,
    cand_mask: torch.Tensor,
    pos_idx: torch.Tensor,
    top_k: int = 3,
    arena_scores: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Online Rank-1 hard-rival self-play mining: prioritizes highest-scoring false-positive decoys."""
    B, M, _ = cand_vec.shape
    dev = cand_vec.device
    ar = torch.arange(B, device=dev)
    if arena_scores is not None:
        rank_sig = arena_scores.float().clone()
    else:
        v = F.normalize(cand_vec.float(), dim=-1)
        pos_v = v[ar, pos_idx].unsqueeze(1)
        rank_sig = (v * pos_v).sum(dim=-1)
    rank_sig = rank_sig.masked_fill(~cand_mask, -1e4)
    rank_sig[ar, pos_idx] = -1e4
    _, hard_idx = torch.topk(rank_sig, k=min(top_k, max(1, M - 1)), dim=-1)
    return hard_idx


def _safe_ce(logits: torch.Tensor, targets: torch.Tensor, weight: Optional[torch.Tensor] = None, label_smoothing: float = 0.0) -> torch.Tensor:
    """Cross-entropy that returns exact 0.0 (never NaN) when all targets equal ignore_index=-1."""
    valid = targets >= 0
    if not valid.any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits[valid], targets[valid], weight=weight, label_smoothing=label_smoothing)


def compute_cyclesheaf_v3_step(
    model: CycleSheafMSv3,
    ema_model: CycleSheafMSv3,
    batch: Dict[str, Any],
    lam_vrex: float = 1.5,
    edit_weights: Optional[torch.Tensor] = None,
    use_autocast: bool = True,
    amp_dtype: Optional[torch.dtype] = None,
    pillar_weights: Optional[Dict[str, float]] = None,
    r1_weight: float = 2.2,
    flow_scale: Optional[float] = None,
    stage: int = 2,
) -> Dict[str, torch.Tensor]:
    """
    One unified multi-task anti-memorization step:
      1) Class-2 Same-Formula Arena (InfoNCE + SmoothMRR + Top-1 Margin + V-REx)
      2) Exact Discrete Formula + sin^2(pi * RDBE)
      3) Bidirectional Perturbation + JEPA World Model + Signed DeltaS + Bond-Cleave BCE
      4) Zero-Analog Formula-Constrained Symmetric BondFlow + Hard Valence Penalty
    """
    dev = batch["neutral_m0"].device if "neutral_m0" in batch else batch["spec"]["neutral_m0"].device
    amp_ok = use_autocast and torch.cuda.is_available() and dev.type == "cuda"
    use_dt = amp_dtype if amp_dtype is not None else get_best_amp_dtype(dev)
    pos_idx = batch.get("pos_idx")
    if pos_idx is None:
        pos_idx = torch.zeros(batch["cand_mask"].size(0), dtype=torch.long, device=dev)

    with torch.amp.autocast("cuda", dtype=use_dt, enabled=amp_ok):
        o2 = model.forward_class2_arena(batch["spec"], batch["cand_mols"], batch["cand_mask"])
        s_dst_pre = {"z_spec": o2["z_spec"], "c_exp": o2["c_exp"]}
        o3 = model.forward_perturbation_jepa(
            batch["spec_src"], batch["spec_dst"], batch["mol_src"], batch["edit_id"], s_dst_precomputed=s_dst_pre
        )
        with torch.no_grad():
            z_dst_ema = ema_model.spec_enc(batch["spec_dst"])["z_spec"].float()

        # Symmetric strictly upper-triangular edge sampling across [0.15, 1.00], excluding diagonal!
        B, A, _ = batch["true_adj"].shape
        t_flow = torch.rand(B, device=dev) * 0.85 + 0.15
        triu_upper = torch.triu(torch.ones((A, A), dtype=torch.bool, device=dev), diagonal=1).unsqueeze(0)
        rand_u = (torch.rand(B, A, A, device=dev) < t_flow.view(B, 1, 1)) & triu_upper
        mask_2d = rand_u | rand_u.transpose(1, 2)
        noisy_adj = torch.where(mask_2d, torch.full_like(batch["true_adj"], 5), batch["true_adj"])
        bf_logits, bf_val_pen = model.bond_flow(
            batch["true_atom_types"], noisy_adj, batch["true_atom_mask"], t_flow, o2["H_spec"], o2["mask_p"]
        )

    # 1. Class-2 Rank-1 Focused Arena Loss + Mass-Tail & Neg-Polarity Balance + V-REx Invariance
    sc = o2["arena_scores"].float()
    M = sc.size(1)
    arange_b = torch.arange(B, device=dev)
    l_nce_ps = F.cross_entropy(sc, pos_idx, reduction="none")
    s_pos = sc[arange_b, pos_idx]
    neg_mask = batch["cand_mask"].clone()
    neg_mask[arange_b, pos_idx] = False
    sc_neg_only = sc.masked_fill(~neg_mask, -1e4)
    soft_rank = 1.0 + (torch.sigmoid(10.0 * (sc_neg_only - s_pos.unsqueeze(-1))) * neg_mask.float()).sum(dim=-1)
    l_smrr_ps = 1.0 - 1.0 / soft_rank
    max_neg = sc_neg_only.max(dim=-1).values
    l_r1_ps = torch.where(neg_mask.any(dim=-1), F.softplus(12.0 * (max_neg - s_pos + 0.25)) / 12.0, torch.zeros_like(s_pos))
    k_top = min(3, M)
    top_neg_vals, top_neg_idx = torch.topk(sc_neg_only, k=k_top, dim=-1)
    top_neg_valid = torch.gather(neg_mask, 1, top_neg_idx).float()
    l_top3_ps = (
        (F.softplus(8.0 * (top_neg_vals - s_pos.unsqueeze(-1) + 0.50)) / 8.0) * top_neg_valid
    ).sum(dim=-1) / top_neg_valid.sum(dim=-1).clamp(min=1.0)
    sc_vf = batch["cand_mask"].float()
    l_logit_reg = 1e-3 * ((sc.masked_fill(~batch["cand_mask"], 0.0).pow(2) * sc_vf).sum(dim=-1) / sc_vf.sum(dim=-1).clamp(min=1.0))
    r1_miss = ((max_neg >= s_pos) & neg_mask.any(dim=-1)).float()
    ta = batch["atom_counts"].long()
    m0_b = batch["spec"]["neutral_m0"].float()
    if stage == 3:
        pol_w = torch.where(batch["spec"]["mode_id"][:, 0] == 2, 1.8, 1.0)
        mass_w = torch.where((m0_b < 250.0) | (m0_b > 500.0), 2.0, 1.0)
        chno_w = torch.where((ta[:, 4:10] == 0).all(dim=-1), 1.5, 1.0)
        bucket_w = (pol_w * mass_w * chno_w).clamp(max=4.5)
        bucket_w = bucket_w / bucket_w.mean().clamp(min=1e-6)
    elif stage == 4:
        pol_w = torch.where(batch["spec"]["mode_id"][:, 0] == 2, 1.6, 1.0)
        mass_w = torch.where(m0_b < 250.0, 2.0, torch.where(m0_b > 500.0, 1.6, 1.0))
        chno_w = torch.where((ta[:, 4:10] == 0).all(dim=-1), 1.5, 1.0)
        bucket_w = (pol_w * mass_w * chno_w).clamp(max=4.0)
        bucket_w = bucket_w / bucket_w.mean().clamp(min=1e-6)
    else:
        pol_w = 1.0 + 0.25 * (batch["spec"]["mode_id"][:, 0] == 2).float()
        mass_w = torch.where(m0_b < 180.0, 1.50, torch.where(m0_b < 250.0, 1.30, torch.where(m0_b > 550.0, 1.30, 1.0)))
        bucket_w = pol_w * mass_w
    l_arena = vrex_invariant_loss(
        (l_nce_ps + 1.0 * l_smrr_ps + float(r1_weight) * l_r1_ps + 0.8 * l_top3_ps + l_logit_reg) * (1.0 + 0.5 * r1_miss) * bucket_w,
        batch["env_id"],
        lam_vrex=lam_vrex,
    )

    # 2. Exact Formula Physics (strict fp32: tight Dalton closure + expected-count L1 + RDBE, mass-tail balanced)
    l_elem = sum(F.cross_entropy(lg, ta[:, i].clamp(0, ELEM_MAX_COUNTS[i])) for i, lg in enumerate(o2["elem_logits"])) / 10.0
    merr_da = o2["mass_err_da"]
    l_mass_ps = 0.45 * F.huber_loss(merr_da / 10.0, torch.zeros_like(merr_da), delta=0.02, reduction="none") + 0.50 * torch.log1p(merr_da.abs())
    l_mass = (l_mass_ps * mass_w).mean()
    l_cnt = 0.30 * F.huber_loss(o2["exp_counts"].float(), ta.clamp(min=0).float(), delta=0.5)
    l_formula = l_elem + l_mass + l_cnt + 0.25 * o2["rdbe_loss"]

    # 3. Bidirectional Perturbation + JEPA World Model + Signed DeltaS + DeltaFormula + Bond Cleavage BCE
    sw = batch.get("sim_weight")
    sw_f = sw.float().to(dev).clamp(0.25, 1.0) if torch.is_tensor(sw) else torch.ones((B,), device=dev, dtype=torch.float32)
    sw_mean = sw_f.mean()

    zp = F.normalize(o3["z_dst_pred"].float(), dim=-1)
    zt = F.normalize(z_dst_ema.detach().float(), dim=-1)
    l_jepa_inv = ((1.0 - (zp * zt).sum(dim=-1)) * sw_f).mean()
    std_p = torch.sqrt(o3["z_dst_pred"].float().var(dim=0, unbiased=False) + 1e-4)
    l_jepa = l_jepa_inv + 0.15 * F.relu(1.0 - std_p).mean()

    dspec_tgt = batch["true_delta_spec"].float()
    dspec_pred = o3["delta_spec_pred"].float()
    nz_ds = dspec_tgt.abs().sum(dim=-1) > 1e-5
    l_ds_cos = (1.0 - F.cosine_similarity(dspec_pred[nz_ds], dspec_tgt[nz_ds], dim=-1)).mean() if nz_ds.any() else (dspec_pred.sum() * 0.0)
    l_diff_s = (2.0 * F.huber_loss(dspec_pred, dspec_tgt, delta=0.05) + 0.5 * l_ds_cos) * sw_mean

    ew = edit_weights.to(dev) if edit_weights is not None else None
    src_tgt = batch["src_site_idx"].long()
    dst_tgt = batch["dst_site_idx"].long()
    src_tgt = torch.where(src_tgt < A, src_tgt, torch.full_like(src_tgt, -1))
    dst_tgt = torch.where(dst_tgt < A, dst_tgt, torch.full_like(dst_tgt, -1))
    l_inv = (
        0.35 * _safe_ce(o3["axis_logits"], batch["axis_id"].long())
        + 0.35 * _safe_ce(o3["edit_logits"], batch["edit_id"].long(), weight=ew)
        + 0.20 * _safe_ce(o3["src_site"], src_tgt)
        + 0.10 * _safe_ce(o3["dst_site"], dst_tgt)
    ) * sw_mean

    if "delta_formula_vec" in batch and batch["delta_formula_vec"] is not None:
        valid_df = batch["axis_id"].long() >= 0
        if valid_df.any():
            l_dform = F.huber_loss(o3["delta_formula_pred"][valid_df], batch["delta_formula_vec"][valid_df].float(), delta=1.0) * sw_mean
        else:
            l_dform = o3["delta_formula_pred"].sum() * 0.0
    else:
        l_dform = o3["delta_formula_pred"].sum() * 0.0

    if "bond_cleave_tgt" in batch and batch["bond_cleave_tgt"] is not None:
        pos_bmask = batch["cand_mols"]["bond_mask"][arange_b, pos_idx]
        pos_acyc = pos_bmask & (batch["cand_mols"]["bond_feat"][arange_b, pos_idx, :, 2] < 0.5)
        pos_cleave_lg = o2["fwd_cleave_logits"][arange_b, pos_idx]
        pos_cleave_tgt = batch["bond_cleave_tgt"][arange_b, pos_idx].float()
        if pos_acyc.any():
            pw_cleave = torch.tensor(1.8, device=dev, dtype=torch.float32)
            l_cleave = F.binary_cross_entropy_with_logits(pos_cleave_lg[pos_acyc], pos_cleave_tgt[pos_acyc], pos_weight=pw_cleave)
        else:
            l_cleave = pos_cleave_lg.sum() * 0.0
    else:
        l_cleave = o2["fwd_cleave_logits"].sum() * 0.0

    # 4. Zero-Analog Formula-Constrained Bond-Flow + Hard Valence Penalty (strong real-bond weighting)
    valid_e = mask_2d & (~torch.eye(A, dtype=torch.bool, device=dev).unsqueeze(0)) & batch["true_atom_mask"].unsqueeze(1) & batch["true_atom_mask"].unsqueeze(2)
    bf_w = torch.tensor([0.25, 2.0, 2.5, 3.0, 2.2], device=dev, dtype=torch.float32)
    val_pen_w = 0.85 if stage == 4 else 0.50
    l_flow = F.cross_entropy(bf_logits[valid_e], batch["true_adj"][valid_e].long(), weight=bf_w) + val_pen_w * bf_val_pen if valid_e.any() else bf_val_pen

    pw_m = pillar_weights or {}
    eff_flow_scale = (1.4 if stage == 4 else 1.0) if flow_scale is None else float(flow_scale)
    formula_base_w = 1.25 if stage == 4 else 0.50
    total = (
        1.50 * float(pw_m.get("arena", 1.0)) * l_arena
        + formula_base_w * float(pw_m.get("formula", 1.0)) * l_formula
        + 0.45 * float(pw_m.get("inv", 1.0)) * (l_inv + 0.25 * l_dform)
        + 0.40 * (float(pw_m.get("diff_s", 1.0)) * l_diff_s + 0.45 * float(pw_m.get("cleave", 1.0)) * l_cleave)
        + 0.35 * float(pw_m.get("jepa", 1.0)) * l_jepa
        + 0.45 * eff_flow_scale * float(pw_m.get("flow", 1.0)) * l_flow
    )
    return {
        "total": total,
        "arena": l_arena,
        "formula": l_formula,
        "inv": l_inv,
        "dform": l_dform,
        "diff_s": l_diff_s,
        "cleave": l_cleave,
        "jepa": l_jepa,
        "flow": l_flow,
        "bucket_w": bucket_w.detach(),
        "flow_scale": eff_flow_scale,
        "pos_idx": pos_idx,
        "cand_vec": o2["cand_vec"].detach(),
        "o2": o2,
    }


# ===========================================================================
# STAGE-3 CLOSED-LOOP VERIFIABLE PHYSICS RL (Cycle-GRPO, 100% Real Only)
# ===========================================================================
def compute_verifiable_physics_reward(
    pred_ik14_match: torch.Tensor,   # [B, G] 1.0 if exact IK14 match else 0.0
    fiora_sim: torch.Tensor,         # [B, G] cosine/entropy agreement in [0, 1]
    jma_me_xpol: torch.Tensor,       # [B, G] cross-polarity closure score in [0, 1]
    mass_valid: torch.Tensor,        # [B, G] 1.0 if |dM| <= 1e-4 Da else 0.0
    valence_valid: torch.Tensor,     # [B, G] 1.0 if valid valence & sanity gate else 0.0
) -> torch.Tensor:
    """Un-hackable physical reward combining IK14, FIORA forward match, JMA-ME, mass, and valence."""
    raw = 2.0 * pred_ik14_match + 0.8 * fiora_sim + 0.6 * jma_me_xpol + 0.4 * mass_valid + 0.2 * valence_valid
    return raw * (mass_valid > 0.5).float()


def compute_cycle_grpo_loss(
    rollout_logprobs: torch.Tensor,     # [B, G] log pi_theta(action_g | S)
    ref_logprobs: torch.Tensor,         # [B, G] frozen Stage-2 log pi_ref(action_g | S)
    verifiable_rewards: torch.Tensor,   # [B, G] exact verifiable physics reward
    kl_beta: float = 0.04,
    lp_theta_full: Optional[torch.Tensor] = None,
    lp_ref_full: Optional[torch.Tensor] = None,
    cand_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Group-Relative Policy Optimization with clamped advantages/logprobs and exact full-distribution KL."""
    adv = ((verifiable_rewards - verifiable_rewards.mean(dim=-1, keepdim=True)) / (verifiable_rewards.std(dim=-1, keepdim=True) + 1e-6)).clamp(-2.5, 2.5)
    pg_loss = -(adv.detach() * rollout_logprobs.clamp(min=-8.0)).mean()
    if lp_theta_full is not None and lp_ref_full is not None:
        cm = cand_mask.float() if cand_mask is not None else torch.ones_like(lp_theta_full)
        p_theta = lp_theta_full.exp()
        kl_pen = ((p_theta * (lp_theta_full - lp_ref_full.detach())) * cm).sum(dim=-1).mean()
    else:
        kl_pen = (rollout_logprobs - ref_logprobs.detach()).mean()
    return pg_loss + kl_beta * kl_pen


# ===========================================================================
# RDKIT MOLECULAR FEATURIZER + SYNTHETIC/PARQUET BATCH BUILDERS
# ===========================================================================
_ATOM_VOCAB = {6: 1, 7: 2, 8: 3, 15: 4, 16: 5, 9: 6, 17: 7, 35: 8, 53: 9}
_ELEM_Z = [6, 1, 7, 8, 15, 16, 9, 17, 35, 53]
_NP_PATHWAYS = {
    "alkaloid": 1,
    "polyketide": 2,
    "shikimate": 3,
    "terpen": 4,
    "fatty": 5,
    "amino": 6,
    "peptid": 6,
    "carbohydr": 7,
}


def stable_edit_id(perturb_name: Any, axis_id: int = 0, n_classes: int = 256) -> int:
    """Deterministic cross-process perturbation operator bucket in [0, n_classes-1] via CRC32."""
    raw = f"{int(axis_id)}:{str(perturb_name or 'unk')}".encode("utf-8")
    return int(zlib.crc32(raw) % max(1, n_classes))


def pathway_to_id(np_pathway: Any) -> int:
    """Map NPClassifier pathway label deterministically to integer ID in [0, 7]."""
    s = str(np_pathway or "").strip().lower()
    for key, pid in _NP_PATHWAYS.items():
        if key in s:
            return pid
    return 0


@lru_cache(maxsize=65536)
def _featurize_smiles_base_cached(
    smiles: str,
    max_a: int = 64,
    max_e: int = 96,
) -> Optional[Dict[str, Any]]:
    """
    Cached compact molecular topology + 1-cut half-masses (uint8 indices to keep multi-worker RSS low).
    Never mutate returned numpy arrays in-place!
    """
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    Chem.SanitizeMol(mol)
    mol_h = Chem.AddHs(mol)
    exact_m0 = float(Descriptors.ExactMolWt(mol_h))

    n_a = min(mol.GetNumAtoms(), max_a)
    pt = Chem.GetPeriodicTable()
    n_tot_atoms = mol.GetNumAtoms()
    adj_bfs: List[List[Tuple[int, int]]] = [[] for _ in range(n_tot_atoms)]
    amass_full = [
        pt.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs(includeNeighbors=True) * 1.00782503207
        for a in mol.GetAtoms()
    ]
    tot_bfs_mass = sum(amass_full)
    for b in mol.GetBonds():
        bu_i, bv_i, bi_i = b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetIdx()
        adj_bfs[bu_i].append((bv_i, bi_i))
        adj_bfs[bv_i].append((bu_i, bi_i))
    atom_feat = np.zeros((max_a, 16), dtype=np.float32)
    atom_mask = np.zeros((max_a,), dtype=bool)
    atom_types = np.zeros((max_a,), dtype=np.uint8)
    atom_counts = np.zeros((10,), dtype=np.int16)

    for idx in range(n_a):
        a = mol.GetAtomWithIdx(idx)
        z = a.GetAtomicNum()
        atom_mask[idx] = True
        atom_types[idx] = _ATOM_VOCAB.get(z, 10)
        atom_feat[idx, 0] = min(z, 60) / 60.0
        atom_feat[idx, 1] = a.GetTotalDegree() / 6.0
        atom_feat[idx, 2] = (a.GetFormalCharge() + 2) / 4.0
        atom_feat[idx, 3] = a.GetTotalNumHs(includeNeighbors=True) / 4.0
        atom_feat[idx, 4] = float(a.GetIsAromatic())
        atom_feat[idx, 5] = float(a.IsInRing())
        atom_feat[idx, 6] = float(a.GetHybridization()) / 6.0
        atom_feat[idx, 7] = a.GetMass() / 130.0
        atom_feat[idx, 8] = float(int(a.GetChiralTag()) > 0)
        atom_feat[idx, 9] = float(a.IsInRingSize(3))
        atom_feat[idx, 10] = float(a.IsInRingSize(4))
        atom_feat[idx, 11] = float(a.IsInRingSize(5))
        atom_feat[idx, 12] = float(a.IsInRingSize(6))
        atom_feat[idx, 13] = float(z in (7, 8, 15, 16))
        if z in _ELEM_Z:
            atom_counts[_ELEM_Z.index(z)] += 1
        atom_counts[1] += int(a.GetTotalNumHs(includeNeighbors=True))

    adj = np.zeros((max_a, max_a), dtype=np.uint8)
    bond_feat = np.zeros((max_e, 10), dtype=np.float32)
    bond_u = np.zeros((max_e,), dtype=np.uint8)
    bond_v = np.zeros((max_e,), dtype=np.uint8)
    bond_orig_idx = np.full((max_e,), -1, dtype=np.int16)
    cut_m_left = np.zeros((max_e,), dtype=np.float32)
    cut_m_right = np.zeros((max_e,), dtype=np.float32)
    bond_mask = np.zeros((max_e,), dtype=bool)

    e_idx = 0
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u >= max_a or v >= max_a:
            continue
        bt = b.GetBondTypeAsDouble()
        bo_code = 4 if b.GetIsAromatic() else (1 if bt == 1.0 else (2 if bt == 2.0 else (3 if bt == 3.0 else 1)))
        adj[u, v] = bo_code
        adj[v, u] = bo_code
        if e_idx < max_e:
            in_ring = b.IsInRing()
            au_z = mol.GetAtomWithIdx(u).GetAtomicNum()
            av_z = mol.GetAtomWithIdx(v).GetAtomicNum()
            bond_mask[e_idx] = True
            bond_u[e_idx] = u
            bond_v[e_idx] = v
            bond_orig_idx[e_idx] = int(b.GetIdx())
            bond_feat[e_idx, 0] = bt / 3.0
            bond_feat[e_idx, 1] = float(b.GetIsAromatic())
            bond_feat[e_idx, 2] = float(in_ring)
            bond_feat[e_idx, 3] = float(b.GetIsConjugated())
            bond_feat[e_idx, 4] = float(int(b.GetStereo()) > 0)
            bond_feat[e_idx, 5] = float(b.IsInRingSize(5))
            bond_feat[e_idx, 6] = float(b.IsInRingSize(6))
            bond_feat[e_idx, 7] = float((au_z in (7, 8, 15, 16)) or (av_z in (7, 8, 15, 16)))
            bond_feat[e_idx, 8] = float((not in_ring) and bt == 1.0)
            bond_feat[e_idx, 9] = bt / 2.0

            if not in_ring:
                bid = b.GetIdx()
                seen_bfs = [False] * n_tot_atoms
                seen_bfs[u] = True
                stk = [u]
                m1 = 0.0
                while stk:
                    cur = stk.pop()
                    m1 += amass_full[cur]
                    for nb, eb in adj_bfs[cur]:
                        if eb != bid and not seen_bfs[nb]:
                            seen_bfs[nb] = True
                            stk.append(nb)
                m2 = max(1.0, tot_bfs_mass - m1)
            else:
                m1, m2 = exact_m0 * 0.5, exact_m0 * 0.5
            cut_m_left[e_idx] = m1
            cut_m_right[e_idx] = m2
            e_idx += 1

    base = {
        "atom_feat": atom_feat,
        "atom_mask": atom_mask,
        "atom_types_u8": atom_types,
        "atom_counts_i16": atom_counts,
        "adj_u8": adj,
        "bond_feat": bond_feat,
        "bond_u_u8": bond_u,
        "bond_v_u8": bond_v,
        "bond_orig_idx": bond_orig_idx,
        "cut_m_left": cut_m_left,
        "cut_m_right": cut_m_right,
        "bond_mask": bond_mask,
        "n_a": n_a,
        "e_count": e_idx,
        "exact_m0": np.float32(exact_m0),
    }
    for v in base.values():
        if isinstance(v, np.ndarray):
            v.flags.writeable = False
    return base


def mol_to_cyclesheaf_tensors(
    smiles: str,
    max_a: int = 64,
    max_e: int = 96,
    eht_fm: Optional[Sequence[float]] = None,
    eht_fp: Optional[Sequence[float]] = None,
    eht_bo: Optional[Sequence[float]] = None,
) -> Optional[Dict[str, np.ndarray]]:
    """
    Featurize SMILES into CycleSheaf-MS v3 with LRU-cached 1-cut topology + dynamic EHT overlay:
      - atom_feat [max_a, 16] including ring sizes & Hoffmann EHT Fukui (-/+) reactivity
      - bond_feat [max_e, 10] including cleavage flags & EHT Mulliken bond order
      - exact topological 1-cut half-masses (cut_m_left, cut_m_right) & symmetric adj [max_a, max_a]
    """
    base = _featurize_smiles_base_cached(smiles, max_a=max_a, max_e=max_e)
    if base is None:
        return None

    atom_feat = base["atom_feat"].copy() if (eht_fm is not None or eht_fp is not None) else base["atom_feat"]
    if eht_fm is not None:
        k = min(base["n_a"], len(eht_fm))
        if k > 0:
            atom_feat[:k, 14] = np.clip(np.asarray(eht_fm[:k], dtype=np.float32), -2.0, 2.0)
    if eht_fp is not None:
        k = min(base["n_a"], len(eht_fp))
        if k > 0:
            atom_feat[:k, 15] = np.clip(np.asarray(eht_fp[:k], dtype=np.float32), -2.0, 2.0)

    bond_feat = base["bond_feat"].copy() if eht_bo is not None else base["bond_feat"]
    if eht_bo is not None and base["e_count"] > 0:
        bo_arr = np.asarray(eht_bo, dtype=np.float32)
        orig = base["bond_orig_idx"][: base["e_count"]]
        valid = (orig >= 0) & (orig < len(bo_arr))
        if valid.any():
            bond_feat[: base["e_count"], 9][valid] = np.clip(bo_arr[orig[valid]], -1.0, 3.0)

    return {
        "atom_feat": atom_feat,
        "atom_mask": base["atom_mask"],
        "atom_types": base["atom_types_u8"].astype(np.int64),
        "atom_counts": base["atom_counts_i16"].astype(np.int64),
        "adj": base["adj_u8"].astype(np.int64),
        "bond_feat": bond_feat,
        "bond_u": base["bond_u_u8"].astype(np.int64),
        "bond_v": base["bond_v_u8"].astype(np.int64),
        "cut_m_left": base["cut_m_left"],
        "cut_m_right": base["cut_m_right"],
        "bond_mask": base["bond_mask"],
        "exact_m0": base["exact_m0"],
    }


_ADDUCT_MAP = {
    "[M+H]+": 1, "[M+NH4]+": 2, "[M-H2O+H]+": 3, "[M-2H2O+H]+": 4,
    "[M+Na]+": 5, "[M+K]+": 6, "[M-H]-": 7, "[M-H2O-H]-": 8,
    "[M+CH2O2-H]-": 9, "[M+Cl]-": 10,
}


def _bin_signed_delta_spec(
    mz_a: Sequence[float], int_a: Sequence[float], mz_b: Sequence[float], int_b: Sequence[float], n_bins: int = 1024
) -> np.ndarray:
    """Vectorized signed binned difference spectrum DeltaS = S_dst - S_src in [0, 1024) Da."""
    out = np.zeros((n_bins,), dtype=np.float32)
    if len(mz_b) > 0:
        ib = np.clip(np.asarray(mz_b, dtype=np.float32).astype(np.int64), 0, n_bins - 1)
        out += np.bincount(ib, weights=np.asarray(int_b, dtype=np.float64), minlength=n_bins).astype(np.float32)
    if len(mz_a) > 0:
        ia = np.clip(np.asarray(mz_a, dtype=np.float32).astype(np.int64), 0, n_bins - 1)
        out -= np.bincount(ia, weights=np.asarray(int_a, dtype=np.float64), minlength=n_bins).astype(np.float32)
    mx = float(np.abs(out).max())
    return (out / mx) if mx > 1e-6 else out


def _compute_bond_cleave_mask(
    cut_left: np.ndarray,
    cut_right: np.ndarray,
    bmask: np.ndarray,
    peak_mz: Sequence[float],
    tol_da: float = 0.05,
    in_ring: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Vectorized binary vector [E] flagging acyclic 1-cut bonds matching a peak (-H, 0, +H); excludes ring placeholders."""
    tgt = np.zeros_like(cut_left, dtype=np.float32)
    acyc_mask = (bmask & (~in_ring)) if in_ring is not None else bmask
    if len(peak_mz) == 0 or not np.any(acyc_mask):
        return tgt
    pmz = np.asarray(peak_mz, dtype=np.float32)
    pmz_n = np.concatenate([pmz - 1.007825, pmz, pmz + 1.007825])[None, :]  # [1, 3P]
    valid_idx = np.flatnonzero(acyc_mask)
    cl_v = cut_left[valid_idx, None]
    cr_v = cut_right[valid_idx, None]
    hit_l = np.min(np.abs(pmz_n - cl_v), axis=1) <= tol_da
    hit_r = np.min(np.abs(pmz_n - cr_v), axis=1) <= tol_da
    tgt[valid_idx] = (hit_l | hit_r).astype(np.float32)
    return tgt


def _resolve_data_roots(data_dir: Path) -> List[Path]:
    """Return candidate directories preferring `/final` when present over legacy flat dirs."""
    roots: List[Path] = []
    for sub in ("final", "staging"):
        p = Path(data_dir) / sub
        if p.exists():
            roots.append(p)
    roots.append(Path(data_dir))
    return roots


def _find_parquet_sources(data_dir: Path, val_fold: int = 4) -> Dict[str, Any]:
    """Locate PerturbMS-25M, Staging, Locked Mirrors, or ChemBioMS-24M parquet shards."""
    roots = _resolve_data_roots(data_dir)

    def _glob_first(pattern: str) -> List[Path]:
        for r in roots:
            hits = sorted(r.glob(pattern))
            if hits:
                return hits
        return []

    perturb_trans = _glob_first("perturb_transitions_25m/*.parquet")
    perturb_mols = _glob_first("perturb_molecules/*.parquet")
    perturb_specs = _glob_first("perturb_spectra/*.parquet")
    arenas = _glob_first("isomer_arenas_class2/*.parquet")

    # Fallback cleanly to staging layout if final tables haven't been assembled yet
    tier1_shards: List[Path] = []
    if not perturb_trans:
        st = Path(data_dir) / "staging"
        if not st.exists():
            st = Path(data_dir)
        t1 = [p for p in sorted(st.glob("tier1_*.parquet")) if f"fold_{val_fold}" not in p.name]
        t4 = [p for p in sorted(st.glob("tier4_*.parquet")) if f"fold_{val_fold}" not in p.name]
        t2 = sorted((st / "tier2_parts").glob("*.parquet")) if (st / "tier2_parts").exists() else []
        t3 = sorted((st / "tier3_parts").glob("*.parquet")) if (st / "tier3_parts").exists() else []
        tier1_shards = t1 + t4
        perturb_trans = t1 + t4 + t2 + t3

    if not perturb_mols:
        for r in roots:
            bm = r / "base_molecules.parquet"
            if bm.exists():
                perturb_mols = [bm]
                break

    if not perturb_specs:
        for r in roots:
            sp = [p for p in (r / "real_spectra_pool.parquet", r / "gems_iso_specs.parquet") if p.exists()]
            if sp:
                perturb_specs = sp
                break

    eval_dir: Optional[Path] = None
    for r in roots:
        cand = r / "eval_5mirrors_locked"
        if cand.exists() and list(cand.glob("mirror*.parquet")):
            eval_dir = cand
            break

    return {
        "perturb_trans": perturb_trans,
        "tier1_staging_shards": tier1_shards,
        "perturb_mols": perturb_mols,
        "perturb_specs": perturb_specs,
        "arenas": arenas,
        "eval_mirrors": sorted(eval_dir.glob("mirror*.parquet")) if eval_dir is not None else [],
        "chembioms_exp": _glob_first("spectra_exp_physics/*.parquet"),
        "chembioms_mols": _glob_first("molecules_master/*.parquet"),
    }


def _pack_ik14(ik: str) -> bytes:
    return str(ik or "").encode("ascii", errors="ignore")[:14].ljust(14, b"\x00")


def _parse_iso_wit(iso_raw: Any, npk: int) -> np.ndarray:
    """
    Parse optional `iso_witness_flags` into [npk, 2] float32 in [0, 1].
    Handles both scalar UInt8 bitmasks (`bit0=M+1`, `bit1=Cl/Br M+2`, `bit2=S M+2`, `bit3=deisotoped`)
    and per-peak list/array flags.
    """
    out = np.zeros((npk, 2), dtype=np.float32)
    if iso_raw is None or npk == 0:
        return out
    try:
        if isinstance(iso_raw, (bool, int, np.integer, float, np.floating)):
            iv = int(iso_raw)
            if iv > 0:
                if iv & 1:
                    out[:, 0] = 1.0
                if iv & 6:
                    out[:, 1] = 1.0
            return out
        arr = list(iso_raw)[:npk]
        for i, val in enumerate(arr):
            if val is None:
                continue
            if isinstance(val, (list, tuple, np.ndarray)):
                if len(val) >= 1 and val[0] is not None:
                    out[i, 0] = float(bool(val[0]) if isinstance(val[0], bool) else val[0])
                if len(val) >= 2 and val[1] is not None:
                    out[i, 1] = float(bool(val[1]) if isinstance(val[1], bool) else val[1])
            elif isinstance(val, (bool, int, np.integer, float, np.floating)):
                iv = int(val)
                if isinstance(val, bool):
                    out[i, 0] = 1.0 if val else 0.0
                else:
                    out[i, 0] = float(iv & 1)
                    out[i, 1] = float(bool(iv & 6))
    except Exception:
        pass
    return np.clip(out, 0.0, 1.0)


def _select_multi_ce_polarity_group(
    primary_spec: Tuple[Any, ...],
    siblings: Sequence[Tuple[Any, ...]],
    k_max: int = 3,
) -> List[Tuple[Any, ...]]:
    """
    Pick up to K=3 complementary spectra for the same molecule:
      slot 0: primary spectrum
      slot 1: opposite polarity spectrum (triggers Cross-Polarity 3-Peak Triad Hyperedges!)
      slot 2: widest collision-energy (eV) separation sibling (triggers Shannon Multi-CE weighting!)
    Spec tuple format: (spec_uid, adduct, mode_int, ce_ev, prec_mz, peak_mz, peak_intensity, tier_str, iso_wit)
    """
    group = [primary_spec]
    if k_max <= 1 or len(siblings) <= 1:
        return group
    seen_uids = {primary_spec[0]}
    p_mode = 1 if int(primary_spec[2]) > 0 else 2
    opp_cands = [s for s in siblings if s[0] not in seen_uids and (1 if int(s[2]) > 0 else 2) != p_mode]
    if opp_cands:
        best_opp = max(opp_cands, key=lambda s: (len(s[5]), -abs(float(s[3]) - 30.0)))
        group.append(best_opp)
        seen_uids.add(best_opp[0])

    while len(group) < k_max:
        rem = [s for s in siblings if s[0] not in seen_uids]
        if not rem:
            break
        cur_ces = [float(g[3]) for g in group]
        best_sib = max(rem, key=lambda s: (min(abs(float(s[3]) - c) for c in cur_ces), len(s[5])))
        group.append(best_sib)
        seen_uids.add(best_sib[0])
    return group


class MolCatalog:
    """
    Compact all-shard molecular metadata index (ZERO giant Python dict over 5M+ rows).
    Stores sorted bytes keys (`|S14`), `float64` masses, compact `uint8` NPClassifier pathway IDs,
    and SMILES strings; CoW-shareable across forked Linux DataLoader workers.
    """

    def __init__(self, shards: Sequence[Path], val_fold: Optional[int] = 4, include_val_fold: bool = False):
        import polars as pl

        self.shards = list(shards)
        self.masses = np.zeros((0,), dtype=np.float64)
        self.iks_by_mass: List[str] = []
        self.smiles_by_mass: List[str] = []
        self.pw_by_mass = np.zeros((0,), dtype=np.uint8)
        self.ik_sorted_keys = np.zeros((0,), dtype="|S14")
        self.ik_to_mass_row = np.zeros((0,), dtype=np.int32)
        if not self.shards:
            return

        first_cols = set(pl.scan_parquet(str(self.shards[0])).collect_schema().names())
        cache_tag = f"fold{val_fold}" if (not include_val_fold and val_fold is not None) else "all"
        cache_p = self.shards[0].parent.parent / "_fast_cache" / f"mol_catalog_{cache_tag}.parquet"
        df = None
        if cache_p.exists():
            try:
                c_cols = set(pl.scan_parquet(str(cache_p)).collect_schema().names())
                if {"metric_ik14", "canonical_smiles_2d", "exact_mass", "np_pathway_id"}.issubset(c_cols):
                    df = pl.read_parquet(str(cache_p))
            except Exception:
                df = None

        if df is None:
            want = [c for c in ("metric_ik14", "canonical_smiles_2d", "exact_mass", "np_pathway", "cv_fold") if c in first_cols]
            lf = pl.scan_parquet([str(p) for p in self.shards]).select(want)
            if (not include_val_fold) and (val_fold is not None) and ("cv_fold" in want):
                lf = lf.filter(pl.col("cv_fold") != int(val_fold))
            lf = lf.filter(pl.col("canonical_smiles_2d").is_not_null() & pl.col("exact_mass").is_not_null())
            df = lf.unique(subset=["metric_ik14"], keep="first").sort("exact_mass").collect()

        if df.height == 0:
            return

        self.iks_by_mass = df["metric_ik14"].to_list()
        self.smiles_by_mass = df["canonical_smiles_2d"].to_list()
        self.masses = df["exact_mass"].to_numpy().astype(np.float64, copy=False)
        if "np_pathway_id" in df.columns:
            self.pw_by_mass = df["np_pathway_id"].to_numpy().astype(np.uint8, copy=False)
        elif "np_pathway" in df.columns:
            pws = df["np_pathway"].to_list()
            self.pw_by_mass = np.asarray([pathway_to_id(x) for x in pws], dtype=np.uint8)
        else:
            self.pw_by_mass = np.zeros((len(self.iks_by_mass),), dtype=np.uint8)

        raw_keys = np.fromiter((_pack_ik14(ik) for ik in self.iks_by_mass), dtype="|S14", count=len(self.iks_by_mass))
        order = np.argsort(raw_keys, kind="mergesort")
        self.ik_sorted_keys = raw_keys[order]
        self.ik_to_mass_row = order.astype(np.int32)

    def __len__(self) -> int:
        return len(self.iks_by_mass)

    def lookup_row(self, ik: str) -> int:
        if len(self.ik_sorted_keys) == 0 or not ik:
            return -1
        key = np.bytes_(_pack_ik14(ik))
        pos = int(np.searchsorted(self.ik_sorted_keys, key, side="left"))
        if pos < len(self.ik_sorted_keys) and self.ik_sorted_keys[pos] == key:
            return int(self.ik_to_mass_row[pos])
        return -1

    def get_meta(self, ik: str) -> Optional[Tuple[str, float, int]]:
        row = self.lookup_row(ik)
        if row < 0:
            return None
        return self.smiles_by_mass[row], float(self.masses[row]), int(self.pw_by_mass[row])

    def sample_mass_rivals(self, pos_ik: str, exact_mass: float, k_neg: int, rng: np.random.Generator, prefer_ppm: float = 10.0) -> List[str]:
        n = len(self.masses)
        if n < 2 or k_neg <= 0:
            return []
        # Tier 0: Exact same-formula constitutional isomers (|dM| <= 1e-4 Da) first (up to 70%)
        lo_iso = int(np.searchsorted(self.masses, exact_mass - 1e-4, side="left"))
        hi_iso = int(np.searchsorted(self.masses, exact_mass + 1e-4, side="right"))
        # Tier 1: Tight near-isobars (prefer_ppm)
        tol_tight = max(0.005, (prefer_ppm * 1e-6) * exact_mass)
        lo_t = int(np.searchsorted(self.masses, exact_mass - tol_tight, side="left"))
        hi_t = int(np.searchsorted(self.masses, exact_mass + tol_tight, side="right"))
        # Tier 2: 50 ppm / 50 mDa fallback
        tol = max(0.05, 50e-6 * exact_mass)
        lo = int(np.searchsorted(self.masses, exact_mass - tol, side="left"))
        hi = int(np.searchsorted(self.masses, exact_mass + tol, side="right"))

        picked: List[str] = []
        seen = {pos_ik}
        iso_cap = min(k_neg, max(1, int(round(0.70 * k_neg))))
        tight_cap = min(k_neg, max(iso_cap, int(round(0.90 * k_neg))))
        tries = 0
        max_tries = k_neg * 12
        while len(picked) < k_neg and tries < max_tries:
            tries += 1
            if len(picked) < iso_cap and (hi_iso - lo_iso > 1) and tries <= iso_cap * 4:
                idx = int(rng.integers(lo_iso, hi_iso))
            elif len(picked) < tight_cap and (hi_t - lo_t > 1) and tries <= tight_cap * 6:
                idx = int(rng.integers(lo_t, hi_t))
            elif hi - lo > 1:
                idx = int(rng.integers(lo, hi))
            else:
                idx = int(rng.integers(0, n))
            cand_ik = self.iks_by_mass[idx]
            if cand_ik not in seen:
                seen.add(cand_ik)
                picked.append(cand_ik)
        return picked


class ArenaCatalog:
    """All-shard hard structural isomer twin bank from `isomer_arenas_class2/*.parquet`."""

    def __init__(self, shards: Sequence[Path], val_fold: Optional[int] = 4, max_twins: int = 12):
        import polars as pl

        self.twins_by_ik: Dict[str, Tuple[str, ...]] = {}
        if not shards:
            return
        cols = set(pl.scan_parquet(str(shards[0])).collect_schema().names())
        want = [c for c in ("anchor_ik14", "twin_ik14s", "twin_tanimotos", "cv_fold") if c in cols]
        if "anchor_ik14" not in want or "twin_ik14s" not in want:
            return
        lf = pl.scan_parquet([str(p) for p in shards]).select(want)
        if val_fold is not None and "cv_fold" in want:
            lf = lf.filter(pl.col("cv_fold") != int(val_fold))
        df = lf.collect()
        has_tan = "twin_tanimotos" in df.columns
        for r in df.iter_rows(named=True):
            anc = str(r["anchor_ik14"] or "")
            tws = list(r["twin_ik14s"] or [])
            if not anc or not tws:
                continue
            if has_tan and r["twin_tanimotos"] is not None:
                tans = list(r["twin_tanimotos"])
                pairs = sorted(zip(tws, tans), key=lambda x: -float(x[1]))
                tw_clean = tuple(t for t, _ in pairs if t and t != anc)[:max_twins]
            else:
                tw_clean = tuple(t for t in tws if t and t != anc)[:max_twins]
            if tw_clean:
                self.twins_by_ik[anc] = tw_clean

    def get_twins(self, ik: str) -> Tuple[str, ...]:
        return self.twins_by_ik.get(ik, ())


def load_hard_negative_bank(bank_path: Optional[Path]) -> Dict[str, List[str]]:
    if bank_path is None or not bank_path.exists():
        return {}
    try:
        data = json.loads(bank_path.read_text())
        if isinstance(data, dict):
            return {str(k): list(v)[:12] for k, v in data.items() if isinstance(v, list)}
    except Exception:
        pass
    return {}


def save_hard_negative_bank(bank_path: Optional[Path], bank: Dict[str, Deque[str]], max_anchors: int = 32768) -> None:
    if bank_path is None or not bank:
        return
    try:
        items = list(bank.items())[-max_anchors:]
        payload = {k: list(v) for k, v in items}
        tmp = bank_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload))
        tmp.replace(bank_path)
    except Exception:
        pass


def load_curriculum_state(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def save_curriculum_state(path: Optional[Path], state: Dict[str, Any]) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state))
        os.replace(tmp, path)
    except Exception:
        pass


def _probe_worker_shm() -> bool:
    """Detect whether PyTorch CPU shared-memory storage is permitted with >=1 GB /dev/shm headroom."""
    try:
        import shutil
        if sys.platform.startswith("linux") and Path("/dev/shm").exists():
            if shutil.disk_usage("/dev/shm").free < 1 * 1024**3:
                torch.multiprocessing.set_sharing_strategy("file_system")
                return False
        t = torch.empty((4,), dtype=torch.float32)
        t.share_memory_()
        return True
    except Exception:
        return False


def _select_top_peaks(
    mzs_in: Sequence[float],
    ints_in: Sequence[float],
    iso_in: Any = None,
    max_peaks: int = 64,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Select top-max_peaks fragments, centroiding profile/continuum spectra (±0.015 Da NMS merge) first."""
    n_raw = min(len(mzs_in), len(ints_in))
    if n_raw <= 0:
        return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.float32), None
    mz_a = np.asarray(mzs_in[:n_raw], dtype=np.float32)
    in_a = np.asarray(ints_in[:n_raw], dtype=np.float32)
    iso_full = None
    if iso_in is not None:
        iso_full = _parse_iso_wit(iso_in, n_raw) if not isinstance(iso_in, np.ndarray) else iso_in[:n_raw]

    if n_raw > max_peaks:
        order_mz = np.argsort(mz_a)
        mz_s = mz_a[order_mz].astype(np.float64)
        diffs = np.diff(mz_s)
        is_profile = (n_raw >= 200 and float(np.median(diffs)) < 0.01) or bool(np.any(diffs < 0.015))
        if is_profile:
            in_s = in_a[order_mz].astype(np.float64)
            iso_s = iso_full[order_mz] if iso_full is not None else None
            max_in = float(np.max(in_s)) if n_raw > 0 else 0.0
            left_ok = np.ones((n_raw,), dtype=bool)
            right_ok = np.ones((n_raw,), dtype=bool)
            if n_raw > 1:
                adj_dense = diffs <= 0.015
                left_ok[1:] = (~adj_dense) | (in_s[1:] >= in_s[:-1])
                right_ok[:-1] = (~adj_dense) | (in_s[:-1] >= in_s[1:])
            cand_apices = left_ok & right_ok & (in_s > max(0.0, max_in * 1e-6))
            desc_idx = np.argsort(-in_s, kind="mergesort")
            consumed = np.zeros((n_raw,), dtype=bool)
            cen_mzs: List[float] = []
            cen_ints: List[float] = []
            cen_isos: List[np.ndarray] = []
            for idx in desc_idx.tolist():
                if consumed[idx] or not cand_apices[idx]:
                    continue
                mz_c = float(mz_s[idx])
                lo = int(np.searchsorted(mz_s, mz_c - 0.015, side="left"))
                hi = int(np.searchsorted(mz_s, mz_c + 0.015, side="right"))
                win_mask = ~consumed[lo:hi]
                if not win_mask.any():
                    continue
                w = np.maximum(0.0, in_s[lo:hi][win_mask])
                w_sum = float(w.sum())
                cen_mz = float((mz_s[lo:hi][win_mask] * w).sum() / w_sum) if w_sum > 0.0 else mz_c
                consumed[lo:hi] = True
                cen_mzs.append(cen_mz)
                cen_ints.append(w_sum)
                if iso_s is not None:
                    cen_isos.append(iso_s[idx])
            mz_a = np.asarray(cen_mzs, dtype=np.float32)
            in_a = np.asarray(cen_ints, dtype=np.float32)
            if iso_s is not None:
                iso_full = np.asarray(cen_isos, dtype=iso_s.dtype)
            n_cur = len(mz_a)
            if n_cur > max_peaks:
                top_idx = np.argpartition(in_a, -max_peaks)[-max_peaks:]
                top_idx = top_idx[np.argsort(mz_a[top_idx])]
                mz_a = mz_a[top_idx]
                in_a = in_a[top_idx]
                iso_out = iso_full[top_idx] if iso_full is not None else None
            else:
                mz_ord = np.argsort(mz_a)
                mz_a = mz_a[mz_ord]
                in_a = in_a[mz_ord]
                iso_out = iso_full[mz_ord] if iso_full is not None else None
            return mz_a, in_a, iso_out

        top_idx = np.argpartition(in_a, -max_peaks)[-max_peaks:]
        top_idx = top_idx[np.argsort(mz_a[top_idx])]
        mz_a = mz_a[top_idx]
        in_a = in_a[top_idx]
        iso_out = iso_full[top_idx] if iso_full is not None else None
        return mz_a, in_a, iso_out

    iso_out = iso_full[: len(mz_a)] if iso_full is not None else None
    return mz_a, in_a, iso_out


def collate_cyclesheaf_batch(
    items: List[Dict[str, Any]],
    k_spec: int = 3,
    max_peaks: int = 64,
    m_cand: int = 12,
    max_a: int = 64,
    max_e: int = 96,
    as_numpy: bool = False,
    cleave_pos_only: bool = False,
) -> Dict[str, Any]:
    """Collate sample dicts (top-N peaks, batch-tight (A, E) padding, delta_formula_vec & sim_weight)."""
    B, K, N, M = len(items), k_spec, max_peaks, m_cand
    max_a_b = 16
    max_e_b = 16
    for it in items:
        max_a_b = max(max_a_b, int(it["f_dst"]["atom_mask"].sum()), int(it["f_src"]["atom_mask"].sum()))
        max_e_b = max(max_e_b, int(it["f_dst"]["bond_mask"].sum()), int(it["f_src"]["bond_mask"].sum()))
        for cf in it["cands"][:M]:
            max_a_b = max(max_a_b, int(cf["atom_mask"].sum()))
            max_e_b = max(max_e_b, int(cf["bond_mask"].sum()))
    A = min(max_a, max(16, ((max_a_b + 7) // 8) * 8))
    E = min(max_e, max(16, ((max_e_b + 7) // 8) * 8))

    def _init_spec():
        return {
            "mz": np.zeros((B, K, N), dtype=np.float32),
            "intens": np.zeros((B, K, N), dtype=np.float32),
            "pmask": np.zeros((B, K, N), dtype=bool),
            "smask": np.zeros((B, K), dtype=bool),
            "prec_mz": np.zeros((B, K), dtype=np.float32),
            "m0": np.zeros((B,), dtype=np.float32),
            "adduct_id": np.zeros((B, K), dtype=np.int64),
            "mode_id": np.zeros((B, K), dtype=np.int64),
            "ce_ev": np.zeros((B, K), dtype=np.float32),
            "iso_wit": np.zeros((B, K, N, 2), dtype=np.float32),
        }

    sd = _init_spec()
    ss = _init_spec()

    af = np.zeros((B, M, A, 16), dtype=np.float32)
    am = np.zeros((B, M, A), dtype=bool)
    bf = np.zeros((B, M, E, 10), dtype=np.float32)
    bu = np.zeros((B, M, E), dtype=np.int64)
    bv = np.zeros((B, M, E), dtype=np.int64)
    cl = np.zeros((B, M, E), dtype=np.float32)
    cr = np.zeros((B, M, E), dtype=np.float32)
    bm = np.zeros((B, M, E), dtype=bool)
    cmask = np.zeros((B, M), dtype=bool)
    cand_m0 = np.zeros((B, M), dtype=np.float32)
    b_cleave = np.zeros((B, M, E), dtype=np.float32)

    ms_af = np.zeros((B, A, 16), dtype=np.float32)
    ms_am = np.zeros((B, A), dtype=bool)
    ms_bf = np.zeros((B, E, 10), dtype=np.float32)
    ms_bu = np.zeros((B, E), dtype=np.int64)
    ms_bv = np.zeros((B, E), dtype=np.int64)
    ms_cl = np.zeros((B, E), dtype=np.float32)
    ms_cr = np.zeros((B, E), dtype=np.float32)
    ms_bm = np.zeros((B, E), dtype=bool)

    t_atoms = np.zeros((B, A), dtype=np.int64)
    t_amask = np.zeros((B, A), dtype=bool)
    t_adj = np.zeros((B, A, A), dtype=np.int64)
    acounts = np.zeros((B, 10), dtype=np.int64)
    env_ids = np.zeros((B,), dtype=np.int64)
    ax_ids = np.zeros((B,), dtype=np.int64)
    ed_ids = np.zeros((B,), dtype=np.int64)
    src_st = np.full((B,), -1, dtype=np.int64)
    dst_st = np.full((B,), -1, dtype=np.int64)
    dspec = np.zeros((B, 1024), dtype=np.float32)
    dform = np.zeros((B, 10), dtype=np.float32)
    sim_w = np.ones((B,), dtype=np.float32)
    pos_iks: List[str] = []
    cand_iks_all: List[List[str]] = []

    def _fill_spec(buf: Dict[str, np.ndarray], bi: int, group: List[Tuple[Any, ...]], m0_val: float):
        buf["m0"][bi] = m0_val
        for ki, sp in enumerate(group[:K]):
            mz_a, iarr, iso_a = _select_top_peaks(sp[5], sp[6], sp[8] if len(sp) > 8 else None, max_peaks=N)
            npk = len(mz_a)
            if npk <= 0:
                continue
            buf["smask"][bi, ki] = True
            buf["mz"][bi, ki, :npk] = mz_a
            buf["intens"][bi, ki, :npk] = iarr / max(1e-6, float(iarr.max()))
            buf["pmask"][bi, ki, :npk] = True
            buf["prec_mz"][bi, ki] = float(sp[4])
            buf["adduct_id"][bi, ki] = _ADDUCT_MAP.get(str(sp[1]), 0)
            buf["mode_id"][bi, ki] = 1 if int(sp[2]) > 0 else 2
            buf["ce_ev"][bi, ki] = float(sp[3])
            if iso_a is not None:
                buf["iso_wit"][bi, ki, :npk] = iso_a
        if not buf["smask"][bi].any():
            buf["smask"][bi, 0] = True
            buf["pmask"][bi, 0, 0] = True
            buf["mz"][bi, 0, 0] = max(50.0, m0_val * 0.5)
            buf["intens"][bi, 0, 0] = 1.0
            buf["mode_id"][bi, 0] = 1

    for bi, it in enumerate(items):
        fd = it["f_dst"]
        fs = it["f_src"]
        sd_group = it["s_dst_group"]
        ss_group = it["s_src_group"]
        _fill_spec(sd, bi, sd_group, float(fd["exact_m0"]))
        _fill_spec(ss, bi, ss_group, float(fs["exact_m0"]))

        all_dst_mzs: List[float] = []
        for k_i in range(K):
            if sd["smask"][bi, k_i]:
                all_dst_mzs.extend(sd["mz"][bi, k_i][sd["pmask"][bi, k_i]].tolist())

        cands = it["cands"]
        ciks = list(it["cand_iks"])
        pos_iks.append(it["pos_ik"])
        while len(ciks) < M:
            ciks.append("")
        cand_iks_all.append(ciks[:M])

        for mi, cf in enumerate(cands[:M]):
            cmask[bi, mi] = True
            cand_m0[bi, mi] = float(cf["exact_m0"])
            af[bi, mi], am[bi, mi] = cf["atom_feat"][:A], cf["atom_mask"][:A]
            bf[bi, mi], bu[bi, mi], bv[bi, mi] = cf["bond_feat"][:E], cf["bond_u"][:E], cf["bond_v"][:E]
            cl[bi, mi], cr[bi, mi], bm[bi, mi] = cf["cut_m_left"][:E], cf["cut_m_right"][:E], cf["bond_mask"][:E]
            if (not cleave_pos_only) or (mi == 0):
                b_cleave[bi, mi] = _compute_bond_cleave_mask(
                    cl[bi, mi], cr[bi, mi], bm[bi, mi], all_dst_mzs, in_ring=(bf[bi, mi, :, 2] >= 0.5)
                )

        ms_af[bi], ms_am[bi] = fs["atom_feat"][:A], fs["atom_mask"][:A]
        ms_bf[bi], ms_bu[bi], ms_bv[bi] = fs["bond_feat"][:E], fs["bond_u"][:E], fs["bond_v"][:E]
        ms_cl[bi], ms_cr[bi], ms_bm[bi] = fs["cut_m_left"][:E], fs["cut_m_right"][:E], fs["bond_mask"][:E]

        t_atoms[bi], t_amask[bi], t_adj[bi], acounts[bi] = fd["atom_types"][:A], fd["atom_mask"][:A], fd["adj"][:A, :A], fd["atom_counts"]
        env_ids[bi] = int(it["env_id"])
        ax_ids[bi] = int(it["axis_id"])
        ed_ids[bi] = int(it["edit_id"])
        sa_v = int(it["src_site_idx"])
        da_v = int(it["dst_site_idx"])
        src_st[bi] = sa_v if 0 <= sa_v < A else -1
        dst_st[bi] = da_v if 0 <= da_v < A else -1
        if "delta_formula_vec" in it and it["delta_formula_vec"] is not None:
            dform[bi] = np.asarray(it["delta_formula_vec"], dtype=np.float32)[:10]
        sim_w[bi] = float(it.get("sim_weight", 1.0))

        d0_mzs, d0_ints = sd["mz"][bi, 0][sd["pmask"][bi, 0]], sd["intens"][bi, 0][sd["pmask"][bi, 0]]
        s0_mzs, s0_ints = ss["mz"][bi, 0][ss["pmask"][bi, 0]], ss["intens"][bi, 0][ss["pmask"][bi, 0]]
        is_self = it.get("is_self", False)
        if is_self:
            dspec[bi] = _bin_signed_delta_spec([], [], d0_mzs, d0_ints)
        else:
            dspec[bi] = _bin_signed_delta_spec(s0_mzs, s0_ints, d0_mzs, d0_ints)

    _t = (lambda a: a) if as_numpy else torch.from_numpy

    def _to_spec_dict(buf: Dict[str, np.ndarray]) -> Dict[str, Any]:
        return {
            "mz": _t(buf["mz"]),
            "intens": _t(buf["intens"]),
            "peak_mask": _t(buf["pmask"]),
            "spec_mask": _t(buf["smask"]),
            "prec_mz": _t(buf["prec_mz"]),
            "neutral_m0": _t(buf["m0"]),
            "adduct_id": _t(buf["adduct_id"]),
            "mode_id": _t(buf["mode_id"]),
            "ce_ev": _t(buf["ce_ev"]),
            "iso_wit": _t(buf["iso_wit"]),
        }

    spec_dst = _to_spec_dict(sd)
    cand_mols = {
        "atom_feat": _t(af),
        "atom_mask": _t(am),
        "bond_feat": _t(bf),
        "bond_u": _t(bu),
        "bond_v": _t(bv),
        "cut_m_left": _t(cl),
        "cut_m_right": _t(cr),
        "bond_mask": _t(bm),
    }
    return {
        "spec": spec_dst,
        "spec_src": _to_spec_dict(ss),
        "spec_dst": spec_dst,
        "cand_mols": cand_mols,
        "cand_mask": _t(cmask),
        "cand_m0": _t(cand_m0),
        "mol_src": {
            "atom_feat": _t(ms_af),
            "atom_mask": _t(ms_am),
            "bond_feat": _t(ms_bf),
            "bond_u": _t(ms_bu),
            "bond_v": _t(ms_bv),
            "cut_m_left": _t(ms_cl),
            "cut_m_right": _t(ms_cr),
            "bond_mask": _t(ms_bm),
        },
        "neutral_m0": _t(sd["m0"]),
        "atom_counts": _t(acounts),
        "true_atom_types": _t(t_atoms),
        "true_atom_mask": _t(t_amask),
        "true_adj": _t(t_adj),
        "env_id": _t(env_ids),
        "axis_id": _t(ax_ids),
        "edit_id": _t(ed_ids),
        "src_site_idx": _t(src_st),
        "dst_site_idx": _t(dst_st),
        "true_delta_spec": _t(dspec),
        "delta_formula_vec": _t(dform),
        "sim_weight": _t(sim_w),
        "bond_cleave_tgt": _t(b_cleave),
        "pos_ik": pos_iks,
        "cand_iks": cand_iks_all,
    }


class PerturbMSAllShardIterableDataset(IterableDataset):
    """
    Universal Multi-Worker All-Shard Pretraining Dataset:
      - Streams ALL shuffled transition/spectra shards in bounded-RAM windows (`window_shards=8`).
      - Groups K<=3 multi-CE + opposite-polarity spectra per molecule (Shannon + Cross-Polarity Triads).
      - Pulls real hard twins from `isomer_arenas_class2/*.parquet` + GPU-mined `hard_neg_bank`.
      - Enforces mandatory 25% Tier-1 real replay in Stage 2 & stratified pathway/axis diversity.
      - Maintains strict `cv_fold != val_fold` anti-leakage isolation & deterministic `env_id` in {0..3}.
    """

    def __init__(
        self,
        data_dir: Path,
        stage: int = 1,
        val_fold: int = 4,
        k_spec: int = 3,
        max_peaks: int = 64,
        m_cand: int = 12,
        max_a: int = 64,
        max_e: int = 96,
        window_shards: int = 8,
        window_rows: int = 24576,
        shuffle_buf: int = 2048,
        tier1_replay_frac: float = 0.25,
        seed: int = 42,
        hard_neg_bank_path: Optional[Path] = None,
        curriculum_path: Optional[Path] = None,
        rank: int = 0,
        world_size: int = 1,
        batch_size: int = 16,
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.stage = int(stage)
        self.val_fold = int(val_fold)
        self.k_spec = int(k_spec)
        self.max_peaks = int(max_peaks)
        self.m_cand = int(m_cand)
        self.max_a = int(max_a)
        self.max_e = int(max_e)
        self.window_shards = int(window_shards)
        self.window_rows = max(2048, int(window_rows))
        self.shuffle_buf = int(shuffle_buf)
        self.tier1_replay_frac = float(tier1_replay_frac)
        self.rank = max(0, int(rank))
        self.world_size = max(1, int(world_size))
        self.batch_size = max(1, int(batch_size))
        self.seed = int(seed) + 7919 * self.rank
        self.epoch = 0
        self.hard_neg_bank_path = Path(hard_neg_bank_path) if hard_neg_bank_path is not None else None
        self.curriculum_path = Path(curriculum_path) if curriculum_path is not None else None

        src = _find_parquet_sources(self.data_dir, val_fold=self.val_fold)
        self.trans_shards: List[Path] = src["perturb_trans"]
        self.tier1_staging_shards: List[Path] = src["tier1_staging_shards"]
        self.mol_shards: List[Path] = src["perturb_mols"]
        self.spec_shards: List[Path] = src["perturb_specs"]
        self.arena_shards: List[Path] = src["arenas"]
        self.exp_shards: List[Path] = src["chembioms_exp"]
        self.cmol_shards: List[Path] = src["chembioms_mols"]

        self.has_perturb = bool(self.trans_shards and self.mol_shards and self.spec_shards)
        self.has_chembioms = bool(self.exp_shards and self.cmol_shards)

        # Always initialize lazily per worker (after fork/spawn) so parent never
        # initializes Polars/Rayon thread pools prior to DataLoader worker creation.
        self._mol_cat: Optional[MolCatalog] = None
        self._arena_cat: Optional[ArenaCatalog] = None

    def _ensure_catalogs_loaded(self) -> None:
        if self._mol_cat is None:
            m_shards = self.mol_shards if self.has_perturb else self.cmol_shards
            self._mol_cat = MolCatalog(m_shards, val_fold=self.val_fold, include_val_fold=False)
        if self._arena_cat is None:
            self._arena_cat = ArenaCatalog(self.arena_shards, val_fold=self.val_fold)

    def _build_candidates(
        self,
        pos_ik: str,
        pos_feat: Dict[str, np.ndarray],
        eht_window: Dict[str, Tuple[Optional[list], Optional[list], Optional[list]]],
        hard_bank: Dict[str, List[str]],
        rng: np.random.Generator,
    ) -> Tuple[List[Dict[str, np.ndarray]], List[str]]:
        assert self._mol_cat is not None and self._arena_cat is not None
        need = self.m_cand - 1
        rival_iks: List[str] = []
        seen = {pos_ik}

        # 1. Online GPU-mined hard negatives first (Stage 4: cap 4, Stage 3: 12, Stage 2: 6)
        hb_cap = 12 if self.stage == 3 else (4 if self.stage == 4 else 6)
        for hk in hard_bank.get(pos_ik, ()):
            if len(rival_iks) >= min(hb_cap, need):
                break
            if hk and hk not in seen:
                seen.add(hk)
                rival_iks.append(hk)

        # 2. Structural Isomer Twins from `isomer_arenas_class2/*.parquet` (up to 6)
        twins = list(self._arena_cat.get_twins(pos_ik))
        if len(twins) > 1:
            rng.shuffle(twins)
        for tw in twins:
            if len(rival_iks) >= need:
                break
            if tw and tw not in seen:
                seen.add(tw)
                rival_iks.append(tw)

        # 3. Same-mass window fallback in full MolCatalog
        if len(rival_iks) < need:
            for mk in self._mol_cat.sample_mass_rivals(pos_ik, float(pos_feat["exact_m0"]), (need - len(rival_iks)) * 2, rng):
                if len(rival_iks) >= need:
                    break
                if mk not in seen:
                    seen.add(mk)
                    rival_iks.append(mk)

        cands = [pos_feat]
        cand_iks = [pos_ik]
        for rik in rival_iks:
            if len(cands) >= self.m_cand:
                break
            meta = self._mol_cat.get_meta(rik)
            if meta is None:
                continue
            smi, _, _ = meta
            ft = mol_to_cyclesheaf_tensors(smi, max_a=self.max_a, max_e=self.max_e)
            if ft is not None:
                cands.append(ft)
                cand_iks.append(rik)
        return cands, cand_iks

    @staticmethod
    def _scan_window_spectra(spec_shards: Sequence[Path], needed_uids: set, needed_iks: set, val_fold: int):
        import polars as pl

        by_uid: Dict[str, Tuple[Any, ...]] = {}
        by_ik: Dict[str, List[Tuple[Any, ...]]] = defaultdict(list)
        if not spec_shards or (not needed_uids and not needed_iks):
            return by_uid, by_ik

        cols_set = set(pl.scan_parquet(str(spec_shards[0])).collect_schema().names())
        mz_col = "peak_mz" if "peak_mz" in cols_set else "mzs"
        int_col = "peak_intensity" if "peak_intensity" in cols_set else "intensities"
        uid_col = "spec_uid" if "spec_uid" in cols_set else ("spectrum_uid" if "spectrum_uid" in cols_set else "identifier")
        tier_col = "spec_tier" if "spec_tier" in cols_set else ("source_tier" if "source_tier" in cols_set else None)
        want = [uid_col, "metric_ik14", "adduct", "ce_ev", "precursor_mz", mz_col, int_col]
        for opt in ("ionization_mode", "iso_witness_flags", "cv_fold"):
            if opt in cols_set:
                want.append(opt)
        if tier_col is not None:
            want.append(tier_col)

        lf = pl.scan_parquet([str(p) for p in spec_shards]).select(want)
        if "cv_fold" in want:
            lf = lf.filter(pl.col("cv_fold") != int(val_fold))
        if needed_iks and needed_uids:
            lf = lf.filter(pl.col("metric_ik14").is_in(list(needed_iks)) | pl.col(uid_col).is_in(list(needed_uids)))
        elif needed_iks:
            lf = lf.filter(pl.col("metric_ik14").is_in(list(needed_iks)))
        else:
            lf = lf.filter(pl.col(uid_col).is_in(list(needed_uids)))

        df = lf.collect()
        for r in df.iter_rows(named=True):
            suid = str(r[uid_col])
            ik = str(r["metric_ik14"] or "")
            mzs = r[mz_col] or []
            ints = r[int_col] or []
            if len(mzs) < 1:
                continue
            add_s = str(r["adduct"] or "[M+H]+")
            if "ionization_mode" in r and r["ionization_mode"] is not None:
                imode = int(r["ionization_mode"])
            else:
                imode = -1 if add_s.endswith("-") else 1
            iso_arr = _parse_iso_wit(r.get("iso_witness_flags"), min(len(mzs), 128)) if "iso_witness_flags" in r else None
            tup = (
                suid,
                add_s,
                imode,
                float(r["ce_ev"] or 30.0),
                float(r["precursor_mz"] or 0.0),
                mzs,
                ints,
                str(r.get(tier_col, "") or "") if tier_col else "",
                iso_arr,
            )
            by_uid[suid] = tup
            if ik and len(by_ik[ik]) < 12:
                by_ik[ik].append(tup)
        return by_uid, by_ik

    @staticmethod
    def _scan_window_eht(mol_shards: Sequence[Path], needed_iks: set):
        import polars as pl

        eht_map: Dict[str, Tuple[Optional[list], Optional[list], Optional[list]]] = {}
        if not mol_shards or not needed_iks:
            return eht_map
        cols_set = set(pl.scan_parquet(str(mol_shards[0])).collect_schema().names())
        eht_cols = [c for c in ("eht_fukui_minus", "eht_fukui_plus", "eht_bond_orders") if c in cols_set]
        if not eht_cols:
            return eht_map
        df = (
            pl.scan_parquet([str(p) for p in mol_shards])
            .select(["metric_ik14"] + eht_cols)
            .filter(pl.col("metric_ik14").is_in(list(needed_iks)))
            .unique(subset=["metric_ik14"], keep="first")
            .collect()
        )
        for r in df.iter_rows(named=True):
            eht_map[r["metric_ik14"]] = (
                r.get("eht_fukui_minus"),
                r.get("eht_fukui_plus"),
                r.get("eht_bond_orders"),
            )
        return eht_map

    @staticmethod
    def _parse_tier_int(val: Any) -> int:
        if val is None:
            return 1
        if isinstance(val, (int, np.integer)):
            return int(val)
        s = str(val).strip().lower()
        if s.isdigit():
            return int(s)
        if "tier1" in s or "real_exp" in s:
            return 1
        if "tier2" in s or "transport" in s:
            return 2
        if "tier3" in s or "multisim" in s:
            return 3
        if "tier4" in s or "exp_physics" in s:
            return 4
        return 1

    def _read_transition_rows(self, shards: Sequence[Path], stage_filter: Optional[Sequence[int]] = None, limit_per_shard: Optional[int] = None):
        import pyarrow.parquet as pq

        cols = [
            "ik14_src", "ik14_dst", "spec_uid_src", "spec_uid_dst", "perturbation_tier",
            "perturb_axis", "perturb_name", "src_edit_atom_idx", "dst_edit_atom_idx",
            "delta_formula_vec", "sim_consensus_score", "cv_fold",
        ]
        rows: List[tuple] = []
        for tp in shards:
            pf = pq.ParquetFile(tp)
            avail = set(pf.schema_arrow.names)
            use_cols = [c for c in cols if c in avail]
            if not {"ik14_src", "ik14_dst", "spec_uid_src", "spec_uid_dst"}.issubset(use_cols):
                continue
            count_shard = 0
            for rb in pf.iter_batches(batch_size=1024, columns=use_cols):
                d = rb.to_pydict()
                n = len(d["ik14_src"])
                has_fold = "cv_fold" in d
                has_tier = "perturbation_tier" in d
                has_dform = "delta_formula_vec" in d
                has_sim = "sim_consensus_score" in d
                for i in range(n):
                    if has_fold and int(d["cv_fold"][i]) == self.val_fold:
                        continue
                    tier = self._parse_tier_int(d["perturbation_tier"][i]) if has_tier else 1
                    if stage_filter is not None and tier not in stage_filter:
                        continue
                    ax = int(d["perturb_axis"][i]) if "perturb_axis" in d and d["perturb_axis"][i] is not None else 0
                    ed = stable_edit_id(d["perturb_name"][i], ax, n_classes=256) if "perturb_name" in d else 0
                    sa = int(d["src_edit_atom_idx"][i]) if "src_edit_atom_idx" in d and d["src_edit_atom_idx"][i] is not None else -1
                    da = int(d["dst_edit_atom_idx"][i]) if "dst_edit_atom_idx" in d and d["dst_edit_atom_idx"][i] is not None else -1
                    df_raw = d["delta_formula_vec"][i] if has_dform else None
                    if df_raw is not None and len(df_raw) >= 10:
                        dform_vec = [float(x) for x in df_raw[:10]]
                    else:
                        dform_vec = [0.0] * 10
                    sim_sc = float(d["sim_consensus_score"][i]) if has_sim and d["sim_consensus_score"][i] is not None else 1.0
                    rows.append((
                        d["ik14_src"][i], d["ik14_dst"][i], d["spec_uid_src"][i], d["spec_uid_dst"][i],
                        tier, ax, ed, sa, da, dform_vec, sim_sc,
                    ))
                    count_shard += 1
                    if limit_per_shard is not None and count_shard >= limit_per_shard:
                        break
                if limit_per_shard is not None and count_shard >= limit_per_shard:
                    break
        return rows

    def _read_transition_rows_sampled(
        self,
        shard_path: Path,
        max_rows: int,
        rng: np.random.Generator,
        stage_filter: Optional[Sequence[int]] = None,
    ) -> List[tuple]:
        import pyarrow.parquet as pq

        cols = [
            "ik14_src", "ik14_dst", "spec_uid_src", "spec_uid_dst", "perturbation_tier",
            "perturb_axis", "perturb_name", "src_edit_atom_idx", "dst_edit_atom_idx",
            "delta_formula_vec", "sim_consensus_score", "cv_fold",
        ]
        pf = pq.ParquetFile(shard_path)
        avail = set(pf.schema_arrow.names)
        use_cols = [c for c in cols if c in avail]
        if not {"ik14_src", "ik14_dst", "spec_uid_src", "spec_uid_dst"}.issubset(use_cols):
            return []
        rg_order = list(range(pf.num_row_groups))
        if len(rg_order) > 1:
            rng.shuffle(rg_order)
        rows: List[tuple] = []
        for rg_i in rg_order:
            tbl = pf.read_row_group(rg_i, columns=use_cols)
            d = tbl.to_pydict()
            n = len(d["ik14_src"])
            if n == 0:
                continue
            has_fold = "cv_fold" in d
            has_tier = "perturbation_tier" in d
            has_dform = "delta_formula_vec" in d
            has_sim = "sim_consensus_score" in d
            start_i = int(rng.integers(0, n)) if n > max_rows else 0
            for off in range(n):
                i = (start_i + off) % n
                if has_fold and int(d["cv_fold"][i]) == self.val_fold:
                    continue
                tier = self._parse_tier_int(d["perturbation_tier"][i]) if has_tier else 1
                if stage_filter is not None and tier not in stage_filter:
                    continue
                ax = int(d["perturb_axis"][i]) if "perturb_axis" in d and d["perturb_axis"][i] is not None else 0
                ed = stable_edit_id(d["perturb_name"][i], ax, n_classes=256) if "perturb_name" in d else 0
                sa = int(d["src_edit_atom_idx"][i]) if "src_edit_atom_idx" in d and d["src_edit_atom_idx"][i] is not None else -1
                da = int(d["dst_edit_atom_idx"][i]) if "dst_edit_atom_idx" in d and d["dst_edit_atom_idx"][i] is not None else -1
                df_raw = d["delta_formula_vec"][i] if has_dform else None
                dform_vec = [float(x) for x in df_raw[:10]] if (df_raw is not None and len(df_raw) >= 10) else [0.0] * 10
                sim_sc = float(d["sim_consensus_score"][i]) if has_sim and d["sim_consensus_score"][i] is not None else 1.0
                rows.append((
                    d["ik14_src"][i], d["ik14_dst"][i], d["spec_uid_src"][i], d["spec_uid_dst"][i],
                    tier, ax, ed, sa, da, dform_vec, sim_sc,
                ))
                if len(rows) >= max_rows:
                    return rows
        return rows

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        self._ensure_catalogs_loaded()
        assert self._mol_cat is not None

        wi = get_worker_info()
        wid = wi.id if wi is not None else 0
        nw = wi.num_workers if wi is not None else 1
        rng = np.random.default_rng(self.seed + 1009 * (self.epoch + 1) + 97 * wid)

        if self.has_perturb:
            sorted_trans = sorted(self.trans_shards)
            if not sorted_trans:
                return

            # Partition transition shards cleanly by tier via _fast_cache/trans_shard_index.json
            t14_shards: List[Path] = []
            t2_shards: List[Path] = []
            t3_shards: List[Path] = []
            if self.tier1_staging_shards and len(self.trans_shards) <= 20:
                t14_shards = list(self.tier1_staging_shards)
                t2_shards = [p for p in sorted_trans if p not in set(t14_shards)]
            else:
                t_idx_p = sorted_trans[0].parent.parent / "_fast_cache" / "trans_shard_index.json"
                t_map: Dict[str, List[int]] = {}
                if t_idx_p.exists():
                    try:
                        t_map = json.loads(t_idx_p.read_text())
                    except Exception:
                        t_map = {}
                if t_map:
                    for tp in sorted_trans:
                        ts = set(t_map.get(tp.name, ()))
                        if ts & {1, 4}:
                            t14_shards.append(tp)
                        if 2 in ts:
                            t2_shards.append(tp)
                        if 3 in ts:
                            t3_shards.append(tp)
                else:
                    t14_shards = list(dict.fromkeys(sorted_trans[:8] + sorted_trans[-9:]))
                    t2_shards = list(sorted_trans[8:56])
                    t3_shards = list(sorted_trans[56:-9])

            def _worker_pool(pool: List[Path]) -> List[Path]:
                if not pool:
                    return []
                reader_id = self.rank * nw + wid
                n_readers = max(1, self.world_size * nw)
                sub = pool[reader_id::n_readers] if n_readers > 1 else list(pool)
                out = sub if sub else list(pool)
                rng.shuffle(out)
                return out

            p14 = _worker_pool(t14_shards if t14_shards else sorted_trans)
            p2 = _worker_pool(t2_shards)
            p3 = _worker_pool(t3_shards)
            cursors = {"t14": 0, "t2": 0, "t3": 0}

            def _next_shards(pool: List[Path], key: str, k: int) -> List[Path]:
                if not pool:
                    return []
                picked: List[Path] = []
                for _ in range(min(k, len(pool))):
                    idx = cursors[key]
                    if idx >= len(pool):
                        rng.shuffle(pool)
                        idx = 0
                    picked.append(pool[idx])
                    cursors[key] = idx + 1
                return picked

            # Filter spectra shards cleanly for Stage 1/3 real-only runs via _fast_cache index
            active_spec_shards = list(self.spec_shards)
            if self.stage in (1, 3) and self.spec_shards:
                s_idx_p = self.spec_shards[0].parent.parent / "_fast_cache" / "spec_shard_index.json"
                if s_idx_p.exists():
                    try:
                        s_meta = json.loads(s_idx_p.read_text())
                        real_sp = [
                            sp for sp in self.spec_shards
                            if any(t in ("real_exp", "real_msn", "exp_physics") for t in s_meta.get(sp.name, ()))
                        ]
                        if real_sp:
                            active_spec_shards = real_sp
                    except Exception:
                        pass

            # Stratified multi-shard sub-window streaming across all 102 shards
            hard_bank = load_hard_negative_bank(self.hard_neg_bank_path)
            cur_state = load_curriculum_state(self.curriculum_path)
            w_idx = 0
            while True:
                if w_idx > 0:
                    hard_bank = load_hard_negative_bank(self.hard_neg_bank_path)
                    cur_state = load_curriculum_state(self.curriculum_path)
                t_rd0 = time.perf_counter()
                win_rows: List[tuple] = []
                used_shards: set = set()
                if self.stage in (1, 3):
                    min_rows = max(16, self.batch_size * 4)
                    attempts = 0
                    max_attempts = max(6, len(p14) * 2)
                    while len(win_rows) < min_rows and attempts < max_attempts and p14:
                        picks = _next_shards(p14, "t14", min(6, len(p14)))
                        per_sh = max(512, self.window_rows // max(1, len(picks)))
                        for sp in picks:
                            used_shards.add(sp.name)
                            win_rows.extend(self._read_transition_rows_sampled(sp, per_sh, rng, stage_filter=(1, 4)))
                            attempts += 1
                            if len(win_rows) >= self.window_rows:
                                break
                elif self.stage == 4:
                    # Stage 4 De-Novo-First Mix: 35% Real Tier 1/4 + 35% Tier 2 (Real Transport) + 30% Tier 3 (Dark De Novo NPs)
                    s_t14 = _next_shards(p14, "t14", 4)
                    s_t2 = _next_shards(p2, "t2", 4)
                    s_t3 = _next_shards(p3, "t3", 4)
                    t14_frac, t2_frac, t3_frac = 0.35, 0.35, 0.30
                    n14 = int(self.window_rows * t14_frac)
                    n2 = int(self.window_rows * (t2_frac if s_t2 else 0.0))
                    n3 = int(self.window_rows * (t3_frac if s_t3 else 0.0))
                    if n2 == 0 and n3 == 0:
                        n14 = self.window_rows
                    elif n2 == 0:
                        n14 = self.window_rows - n3
                    elif n3 == 0:
                        n14 = self.window_rows - n2
                    for group_sh, target_n, flt in (
                        (s_t14, n14, (1, 4) if (s_t2 or s_t3) else None),
                        (s_t2, n2, (2,)),
                        (s_t3, n3, (3,)),
                    ):
                        if not group_sh or target_n <= 0:
                            continue
                        per_sh = max(64, target_n // len(group_sh))
                        for sp in group_sh:
                            used_shards.add(sp.name)
                            win_rows.extend(self._read_transition_rows_sampled(sp, per_sh, rng, stage_filter=flt))
                else:
                    # Stage 2: live AdaptiveMistakeController curriculum (25% Tier-1/4 + 30-40% Tier-2 + 35-45% Tier-3)
                    s_t14 = _next_shards(p14, "t14", 4)
                    s_t2 = _next_shards(p2, "t2", 4)
                    s_t3 = _next_shards(p3, "t3", 4)
                    t3_frac = float(np.clip(float(cur_state.get("tier3_share", 0.35)), 0.35, 0.45))
                    t14_frac = 0.25
                    t2_frac = max(0.25, round(1.0 - t14_frac - t3_frac, 4))
                    n14 = int(self.window_rows * t14_frac)
                    n2 = int(self.window_rows * (t2_frac if s_t2 else 0.0))
                    n3 = int(self.window_rows * (t3_frac if s_t3 else 0.0))
                    if n2 == 0 and n3 == 0:
                        n14 = self.window_rows
                    for group_sh, target_n, flt in (
                        (s_t14, n14, (1, 4) if (s_t2 or s_t3) else None),
                        (s_t2, n2, (2,)),
                        (s_t3, n3, (3,)),
                    ):
                        if not group_sh or target_n <= 0:
                            continue
                        per_sh = max(256, target_n // len(group_sh))
                        for sp in group_sh:
                            used_shards.add(sp.name)
                            win_rows.extend(self._read_transition_rows_sampled(sp, per_sh, rng, stage_filter=flt))

                if not win_rows:
                    w_idx += 1
                    if w_idx > 4:
                        return
                    continue
                rng.shuffle(win_rows)

                # Balance (tier, axis, np_pathway) inside mixed sub-window so rare chemistry isn't drowned out
                bucket_counts: Dict[Tuple[int, int, int], int] = defaultdict(int)
                balanced: List[tuple] = []
                soft_cap = max(32, len(win_rows) // 16)
                for rw in win_rows:
                    meta_d = self._mol_cat.get_meta(rw[1])
                    pw = meta_d[2] if meta_d is not None else 0
                    key = (rw[4], rw[5], pw)
                    if bucket_counts[key] < soft_cap or rw[4] in (1, 4):
                        bucket_counts[key] += 1
                        balanced.append(rw)

                needed_uids = set()
                needed_iks = set()
                tier_mix: Dict[int, int] = defaultdict(int)
                for rw in balanced:
                    tier_mix[rw[4]] += 1
                    needed_iks.add(rw[0])
                    needed_iks.add(rw[1])
                    needed_uids.add(rw[2])
                    needed_uids.add(rw[3])

                t_sp0 = time.perf_counter()
                spec_by_uid, specs_by_ik = self._scan_window_spectra(active_spec_shards, needed_uids, needed_iks, self.val_fold)
                t_eh0 = time.perf_counter()
                eht_win: Dict[str, Tuple[Optional[list], Optional[list], Optional[list]]] = {}
                if self.rank == 0 and wid == 0 and w_idx == 0:
                    print(
                        f"[Stream s{self.stage} w0] shards={len(used_shards)} | mix={dict(sorted(tier_mix.items()))} | rows={len(balanced)} | trans={t_sp0 - t_rd0:.2f}s | spec_scan={t_eh0 - t_sp0:.2f}s | eht_scan=disabled_symmetric",
                        flush=True,
                    )

                for ik_src, ik_dst, suid_src, suid_dst, tier, ax, ed, sa, da, dform_vec, sim_score in balanced:
                    m_src = self._mol_cat.get_meta(ik_src)
                    m_dst = self._mol_cat.get_meta(ik_dst)
                    s_src = spec_by_uid.get(suid_src)
                    s_dst = spec_by_uid.get(suid_dst)
                    if m_src is None or m_dst is None or s_src is None or s_dst is None:
                        continue
                    f_src = mol_to_cyclesheaf_tensors(m_src[0], self.max_a, self.max_e)
                    f_dst = mol_to_cyclesheaf_tensors(m_dst[0], self.max_a, self.max_e)
                    if f_src is None or f_dst is None:
                        continue

                    dst_group = _select_multi_ce_polarity_group(s_dst, specs_by_ik.get(ik_dst, (s_dst,)), k_max=self.k_spec)
                    src_group = _select_multi_ce_polarity_group(s_src, specs_by_ik.get(ik_src, (s_src,)), k_max=self.k_spec)
                    cands, cand_iks = self._build_candidates(ik_dst, f_dst, eht_win, hard_bank, rng)

                    has_dual = int(any(g[2] > 0 for g in dst_group) and any(g[2] <= 0 for g in dst_group))
                    max_ce = max(float(g[3]) for g in dst_group)
                    is_real = 1 if tier in (1, 4) else 0
                    dom_bit = 1 if (has_dual or max_ce >= 35.0 or (m_dst[2] % 2 == 1)) else 0
                    env_id = is_real * 2 + dom_bit

                    yield {
                        "f_dst": f_dst,
                        "f_src": f_src,
                        "s_dst_group": dst_group,
                        "s_src_group": src_group,
                        "cands": cands,
                        "cand_iks": cand_iks,
                        "pos_ik": ik_dst,
                        "env_id": env_id,
                        "axis_id": (ax - 1) if 1 <= ax <= 4 else -1,
                        "edit_id": int(ed) % 256,
                        "src_site_idx": sa if 0 <= sa < self.max_a else -1,
                        "dst_site_idx": da if 0 <= da < self.max_a else -1,
                        "delta_formula_vec": dform_vec,
                        "sim_weight": 1.0 if is_real else float(np.clip(sim_score, 0.25, 1.0)),
                        "is_self": False,
                    }
                del spec_by_uid, specs_by_ik, eht_win, win_rows, balanced
                gc.collect()
                w_idx += 1

        if not self.has_chembioms:
            return
        import pyarrow.parquet as pq

        exp_shards = list(self.exp_shards)
        rng.shuffle(exp_shards)
        my_exp = exp_shards[wid::nw] if nw > 1 else exp_shards
        hard_bank = load_hard_negative_bank(self.hard_neg_bank_path)
        for sp in my_exp:
            pf = pq.ParquetFile(sp)
            avail = set(pf.schema_arrow.names)
            cols = [c for c in ("metric_ik14", "adduct", "ionization_mode", "ce_ev", "precursor_mz", "cv_fold", "peak_mz", "peak_intensity", "source_tier") if c in avail]
            for rb in pf.iter_batches(batch_size=512, columns=cols):
                d = rb.to_pydict()
                for i in range(len(d["metric_ik14"])):
                    if "cv_fold" in d and int(d["cv_fold"][i]) == self.val_fold:
                        continue
                    ik = d["metric_ik14"][i]
                    meta = self._mol_cat.get_meta(ik)
                    if meta is None:
                        continue
                    mzs = d["peak_mz"][i] or []
                    ints = d["peak_intensity"][i] or []
                    if len(mzs) < 3:
                        continue
                    pf_t = mol_to_cyclesheaf_tensors(meta[0], self.max_a, self.max_e)
                    if pf_t is None:
                        continue
                    tup = (
                        f"{ik}_{i}", d["adduct"][i], int(d["ionization_mode"][i]),
                        float(d["ce_ev"][i] or 30.0), float(d["precursor_mz"][i] or 0.0),
                        mzs, ints, str(d.get("source_tier", [""])[i] or ""), None,
                    )
                    cands, cand_iks = self._build_candidates(ik, pf_t, {}, hard_bank, rng)
                    env_id = int(zlib.crc32(str(tup[7]).encode("utf-8")) % 4)
                    yield {
                        "f_dst": pf_t, "f_src": pf_t,
                        "s_dst_group": [tup], "s_src_group": [tup],
                        "cands": cands, "cand_iks": cand_iks, "pos_ik": ik,
                        "env_id": env_id, "axis_id": 0, "edit_id": -1,
                        "src_site_idx": -1, "dst_site_idx": -1, "is_self": True,
                    }


def _dl_worker_init(_worker_id: int) -> None:
    """Keep spawned Polars/Torch DataLoader workers deadlock-free and thread-bounded."""
    os.environ["POLARS_MAX_THREADS"] = "2"
    os.environ["RAYON_NUM_THREADS"] = "2"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        torch.set_num_threads(1)
    except Exception:
        pass


class PerturbMSBatchStream:
    """Compatibility stream wrapper backed by full multi-shard `PerturbMSAllShardIterableDataset`."""

    def __init__(
        self,
        data_dir: Path,
        stage: int = 1,
        val_fold: int = 4,
        k_spec: int = 3,
        max_peaks: int = 64,
        m_cand: int = 12,
        max_a: int = 64,
        max_e: int = 96,
        seed: int = 42,
        num_workers: int = 0,
        hard_neg_bank_path: Optional[Path] = None,
        curriculum_path: Optional[Path] = None,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.dataset = PerturbMSAllShardIterableDataset(
            data_dir=data_dir, stage=stage, val_fold=val_fold, k_spec=k_spec,
            max_peaks=max_peaks, m_cand=m_cand, max_a=max_a, max_e=max_e,
            seed=seed, hard_neg_bank_path=hard_neg_bank_path, curriculum_path=curriculum_path,
            rank=rank, world_size=world_size,
        )
        self.has_perturb = self.dataset.has_perturb
        self.has_chembioms = self.dataset.has_chembioms
        self.k_spec = k_spec
        self.max_peaks = max_peaks
        self.m_cand = m_cand
        self.max_a = max_a
        self.max_e = max_e
        self.num_workers = int(num_workers)

    def make_loader(self, batch_size: int = 8) -> DataLoader:
        self.dataset.batch_size = max(1, int(batch_size))
        nw = self.num_workers if (self.has_perturb or self.has_chembioms) else 0
        use_numpy_ipc = (nw > 0) and (not _probe_worker_shm())
        kw: Dict[str, Any] = {
            "batch_size": batch_size,
            "num_workers": nw,
            "pin_memory": torch.cuda.is_available(),
            "collate_fn": partial(
                collate_cyclesheaf_batch,
                k_spec=self.k_spec,
                max_peaks=self.max_peaks,
                m_cand=self.m_cand,
                max_a=self.max_a,
                max_e=self.max_e,
                as_numpy=use_numpy_ipc,
            ),
        }
        if nw > 0:
            kw["prefetch_factor"] = 2
            kw["persistent_workers"] = True
            kw["multiprocessing_context"] = "spawn"
            kw["worker_init_fn"] = _dl_worker_init
        return DataLoader(self.dataset, **kw)

    def iter_batches(self, batch_size: int = 4, device: str | torch.device = "cuda") -> Iterator[Dict[str, Any]]:
        self.dataset.epoch += 1
        loader = self.make_loader(batch_size=batch_size)
        it = iter(loader)
        try:
            for batch in it:
                yield _to_dev(batch, device)
        finally:
            try:
                it._shutdown_workers()
            except Exception:
                pass
            del it, loader


def _compute_real_fragment_rewards(
    actions: torch.Tensor,
    o2: Dict[str, torch.Tensor],
    batch: Dict[str, Any],
    tol_da: float = 0.030,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute non-circular physical rewards per rollout action [B, G]:
      1) Vectorized 1-cut fragment closure (`explained_tic`) + bond cleavage probability consistency (`fiora_sim`)
      2) Cross-polarity & complementary closure (`jma_me_xpol`)
      3) Per-candidate exact mass validity (`mass_valid`) & valence/RDBE validity (`valence_valid`)
    """
    B, G = actions.shape
    E = batch["cand_mols"]["cut_m_left"].size(-1)
    spec = batch["spec"]
    dev = actions.device

    act_e = actions.unsqueeze(-1).expand(B, G, E)
    ml = torch.gather(batch["cand_mols"]["cut_m_left"].float(), 1, act_e)
    mr = torch.gather(batch["cand_mols"]["cut_m_right"].float(), 1, act_e)
    bm_raw = torch.gather(batch["cand_mols"]["bond_mask"], 1, act_e)
    in_ring_e = torch.gather(batch["cand_mols"]["bond_feat"][..., 2].float(), 1, act_e) >= 0.5
    bm = bm_raw & (~in_ring_e)
    pred_cl = torch.gather(o2["fwd_cleave"].detach().float(), 1, act_e)

    B_s, K, N = spec["mz"].shape
    pm = spec["peak_mask"]
    mz_flat = spec["mz"].float().view(B_s, K * N)
    int_flat = spec["intens"].float().clamp(min=0.0).view(B_s, K * N) * pm.float().view(B_s, K * N)
    mode_flat = spec["mode_id"].unsqueeze(-1).expand(B_s, K, N).reshape(B_s, K * N)
    pm_flat = pm.view(B_s, K * N)

    # Convert precursor-frame peak m/z to neutral frame + neutral loss (m0 - mz_p) with +-H proton-transfer tolerance
    m_sign = torch.where(mode_flat == 1, 1.007825, torch.where(mode_flat == 2, -1.007825, 0.0))
    neut_p = (mz_flat - m_sign).clamp(min=0.0).unsqueeze(1)  # [B, 1, KN]
    nl_p = (spec["neutral_m0"].float().view(B_s, 1) - neut_p.squeeze(1)).clamp(min=0.0).unsqueeze(1)

    # Distance to nearest valid 1-cut half-mass: [B, G, KN, 2E] (low VRAM loop over 3 H-shift states)
    cut_both = torch.cat([ml, mr], dim=-1)  # [B, G, 2E]
    cut_valid = torch.cat([bm, bm], dim=-1)  # [B, G, 2E]
    p_valid = pm_flat.unsqueeze(1).unsqueeze(-1)  # [B, 1, KN, 1]
    min_err = torch.full((B, G, K * N, 2 * E), 1e6, device=dev, dtype=torch.float32)
    min_nl_err = torch.full((B, G, K * N, 2 * E), 1e6, device=dev, dtype=torch.float32)
    for shift in (-1.007825, 0.0, 1.007825):
        min_err = torch.minimum(min_err, (neut_p.unsqueeze(-1) - (cut_both.unsqueeze(2) + shift)).abs())
        min_nl_err = torch.minimum(min_nl_err, (nl_p.unsqueeze(-1) - (cut_both.unsqueeze(2) + shift)).abs())
    valid_pe = cut_valid.unsqueeze(2) & p_valid
    min_err = min_err.masked_fill(~valid_pe, 1e6)
    min_nl_err = min_nl_err.masked_fill(~valid_pe, 1e6)

    peak_hit = (min_err.min(dim=-1).values <= tol_da) & pm_flat.unsqueeze(1)  # [B, G, KN]
    nl_hit = (min_nl_err.min(dim=-1).values <= tol_da) & pm_flat.unsqueeze(1)
    tic_tot = int_flat.sum(dim=-1, keepdim=True).clamp(min=1e-6)  # [B, 1]
    explained_tic = (peak_hit.float() * int_flat.unsqueeze(1)).sum(dim=-1) / tic_tot  # [B, G]
    nl_tic = (nl_hit.float() * int_flat.unsqueeze(1)).sum(dim=-1) / tic_tot

    # Check bond-level experimental cleavage match consistency against model's fwd_cleave head
    min_err_l, min_err_r = min_err.split(E, dim=-1)
    bond_hit_l = min_err_l.min(dim=2).values <= tol_da
    bond_hit_r = min_err_r.min(dim=2).values <= tol_da
    exp_cleave = ((bond_hit_l | bond_hit_r) & bm).float()
    bm_f = bm.float()
    cleave_agree = ((1.0 - (pred_cl - exp_cleave).abs()) * bm_f).sum(dim=-1) / bm_f.sum(dim=-1).clamp(min=1.0)
    fiora_sim = (0.55 * explained_tic + 0.15 * nl_tic + 0.30 * cleave_agree).clamp(0.0, 1.0)

    # Cross-polarity TIC balance when both modes exist; otherwise explained_tic + nl_tic + mass accuracy
    is_pos = (mode_flat == 1) & pm_flat
    is_neg = (mode_flat == 2) & pm_flat
    has_both_pol = is_pos.any(dim=-1, keepdim=True) & is_neg.any(dim=-1, keepdim=True)
    tic_pos = (peak_hit.float() * int_flat.unsqueeze(1) * is_pos.unsqueeze(1).float()).sum(dim=-1) / (int_flat * is_pos.float()).sum(dim=-1, keepdim=True).clamp(min=1e-6)
    tic_neg = (peak_hit.float() * int_flat.unsqueeze(1) * is_neg.unsqueeze(1).float()).sum(dim=-1) / (int_flat * is_neg.float()).sum(dim=-1, keepdim=True).clamp(min=1e-6)
    xpol_bal = torch.sqrt((tic_pos * tic_neg).clamp(min=0.0))

    cand_m0 = batch.get("cand_m0")
    if torch.is_tensor(cand_m0):
        act_m0 = torch.gather(cand_m0.float(), 1, actions)
        cand_mass_ok = ((act_m0 - spec["neutral_m0"].float().unsqueeze(-1)).abs() <= 0.10).float()
    else:
        cand_mass_ok = (o2["mass_err_da"].abs() <= 0.05).float().unsqueeze(-1).expand_as(explained_tic)

    form_mass_ok = (o2["mass_err_da"].abs() <= 0.05).float().unsqueeze(-1).expand_as(explained_tic)
    mass_valid = torch.where(cand_mass_ok > 0.5, torch.maximum(form_mass_ok, cand_mass_ok), cand_mass_ok)
    jma_me_xpol = torch.where(has_both_pol, xpol_bal, 0.35 * explained_tic + 0.15 * nl_tic + 0.50 * cand_mass_ok).clamp(0.0, 1.0)
    rdbe_ps = o2.get("rdbe_ps")
    if rdbe_ps is None:
        rdbe_ps = o2["rdbe_loss"].expand(B)
    val_ok = (rdbe_ps.view(B, 1) < 0.25).float().expand_as(explained_tic)
    return fiora_sim, jma_me_xpol, mass_valid, val_ok


def run_stage3_grpo_step(
    model: CycleSheafMSv3,
    ref_model: CycleSheafMSv3,
    batch: Dict[str, Any],
    g_rollouts: int = 8,
    kl_beta: float = 0.04,
    o2_precomputed: Optional[Dict[str, torch.Tensor]] = None,
    mistake_only: bool = False,
) -> torch.Tensor:
    """Closed-Loop Verifiable Physics RL step (exact KL, per-sample RDBE, optional mistake-only focus)."""
    dev = batch["neutral_m0"].device
    pos_idx = batch.get("pos_idx")
    if pos_idx is None:
        pos_idx = torch.zeros(batch["cand_mask"].size(0), dtype=torch.long, device=dev)

    amp_dt = get_best_amp_dtype(dev)
    amp_ok = torch.cuda.is_available() and dev.type == "cuda"
    if o2_precomputed is not None:
        o2 = o2_precomputed
    else:
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_ok):
            o2 = model.forward_class2_arena(batch["spec"], batch["cand_mols"], batch["cand_mask"])
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_ok):
        o_ref = ref_model.forward_class2_arena(batch["spec"], batch["cand_mols"], batch["cand_mask"])

    lp_theta = F.log_softmax(o2["arena_scores"].float(), dim=-1)
    lp_ref = F.log_softmax(o_ref["arena_scores"].float(), dim=-1)
    cmask_f = batch["cand_mask"].float()

    if mistake_only:
        miss_mask = o2["arena_scores"].detach().argmax(dim=-1) != pos_idx
        if not miss_mask.any():
            return o2["arena_scores"].sum() * 0.0
        lp_theta = lp_theta[miss_mask]
        lp_ref = lp_ref[miss_mask]
        cmask_f = cmask_f[miss_mask]
        pos_idx_sel = pos_idx[miss_mask]
    else:
        miss_mask = None
        pos_idx_sel = pos_idx

    probs = (lp_theta.exp() * cmask_f) + (cmask_f * 1e-9)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    actions = torch.multinomial(probs, num_samples=g_rollouts, replacement=True)
    rollout_lp = torch.gather(lp_theta, 1, actions)
    ref_lp = torch.gather(lp_ref, 1, actions)

    ik_match = (actions == pos_idx_sel.unsqueeze(-1)).float()
    if miss_mask is not None:
        sub_b = {
            "spec": {k: (v[miss_mask] if torch.is_tensor(v) else v) for k, v in batch["spec"].items()},
            "cand_mols": {k: v[miss_mask] for k, v in batch["cand_mols"].items()},
            "cand_m0": batch["cand_m0"][miss_mask] if torch.is_tensor(batch.get("cand_m0")) else None,
        }
        sub_o2 = {
            "fwd_cleave": o2["fwd_cleave"][miss_mask],
            "mass_err_da": o2["mass_err_da"][miss_mask],
            "rdbe_loss": o2["rdbe_loss"],
            "rdbe_ps": o2["rdbe_ps"][miss_mask] if "rdbe_ps" in o2 else None,
        }
        fiora_sim, jma_me_xpol, mass_valid, val_ok = _compute_real_fragment_rewards(actions, sub_o2, sub_b)
    else:
        fiora_sim, jma_me_xpol, mass_valid, val_ok = _compute_real_fragment_rewards(actions, o2, batch)

    rewards = compute_verifiable_physics_reward(
        ik_match,
        fiora_sim=fiora_sim,
        jma_me_xpol=jma_me_xpol,
        mass_valid=mass_valid,
        valence_valid=val_ok,
    )
    return compute_cycle_grpo_loss(
        rollout_lp,
        ref_lp,
        rewards,
        kl_beta=kl_beta,
        lp_theta_full=lp_theta,
        lp_ref_full=lp_ref,
        cand_mask=cmask_f,
    )


def make_synthetic_batch(
    batch_size: int = 4,
    k_spec: int = 3,
    n_peaks: int = 32,
    m_cand: int = 8,
    n_atoms: int = 32,
    n_edges: int = 40,
    device: str | torch.device = "cuda",
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate a physically consistent synthetic multi-task batch for Stage 0 & L4 benchmarking."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    B, K, N, M, A, E = batch_size, k_spec, n_peaks, m_cand, n_atoms, n_edges
    atom_counts = torch.zeros((B, 10), dtype=torch.long)
    atom_counts[:, 0] = torch.randint(12, 24, (B,), generator=g)  # C
    atom_counts[:, 1] = atom_counts[:, 0] * 2 - 4                 # H
    atom_counts[:, 2] = torch.randint(0, 3, (B,), generator=g)    # N
    atom_counts[:, 3] = torch.randint(2, 7, (B,), generator=g)    # O
    iupac = torch.tensor([12.0, 1.007825, 14.003074, 15.994915, 30.973762, 31.972071, 18.998403, 34.968853, 78.918338, 126.904472])
    m0 = (atom_counts.float() * iupac.unsqueeze(0)).sum(dim=-1)

    def _mk_spec(m_base: torch.Tensor):
        mz = torch.rand((B, K, N), generator=g) * (m_base.view(B, 1, 1) * 0.85) + 45.0
        intens = torch.rand((B, K, N), generator=g).pow(2) + 0.01
        return {
            "mz": mz.to(device),
            "intens": intens.to(device),
            "peak_mask": torch.ones((B, K, N), dtype=torch.bool, device=device),
            "spec_mask": torch.ones((B, K), dtype=torch.bool, device=device),
            "prec_mz": (m_base.view(B, 1).expand(B, K) + 1.0078).to(device),
            "neutral_m0": m_base.to(device),
            "adduct_id": torch.randint(1, 5, (B, K), generator=g).to(device),
            "mode_id": torch.tensor([[1, 1, 2][:K]] * B, dtype=torch.long, device=device),
            "ce_ev": torch.tensor([[20.0, 40.0, 60.0][:K]] * B, dtype=torch.float32, device=device),
            "iso_wit": torch.rand((B, K, N, 2), generator=g).to(device) * 0.1,
        }

    cand_mols = {
        "atom_feat": torch.randn((B, M, A, 16), generator=g, device="cpu").to(device),
        "atom_mask": torch.ones((B, M, A), dtype=torch.bool, device=device),
        "bond_feat": torch.randn((B, M, E, 10), generator=g, device="cpu").to(device),
        "bond_u": torch.randint(0, A, (B, M, E), generator=g, device="cpu").to(device),
        "bond_v": torch.randint(0, A, (B, M, E), generator=g, device="cpu").to(device),
        "cut_m_left": (torch.rand((B, M, E), generator=g) * 180.0 + 40.0).to(device),
        "cut_m_right": (torch.rand((B, M, E), generator=g) * 180.0 + 40.0).to(device),
        "bond_mask": torch.ones((B, M, E), dtype=torch.bool, device=device),
    }
    true_atom_types = torch.randint(1, 5, (B, A), generator=g, device="cpu").to(device)
    raw_adj = torch.randint(0, 5, (B, A, A), generator=g, device="cpu")
    raw_adj = torch.triu(raw_adj, diagonal=1)
    true_adj = (raw_adj + raw_adj.transpose(1, 2)).to(device)

    return {
        "spec": _mk_spec(m0),
        "spec_src": _mk_spec(m0),
        "spec_dst": _mk_spec(m0 + 15.9949),
        "cand_mols": cand_mols,
        "cand_mask": torch.ones((B, M), dtype=torch.bool, device=device),
        "cand_m0": m0.unsqueeze(1).expand(B, M).clone().to(device),
        "mol_src": {k: v[:, 0] for k, v in cand_mols.items()},
        "neutral_m0": m0.to(device),
        "atom_counts": atom_counts.to(device),
        "true_atom_types": true_atom_types,
        "true_atom_mask": torch.ones((B, A), dtype=torch.bool, device=device),
        "true_adj": true_adj,
        "env_id": torch.arange(B, device=device) % 4,
        "axis_id": torch.randint(0, 4, (B,), generator=g, device="cpu").to(device),
        "edit_id": torch.randint(0, 256, (B,), generator=g, device="cpu").to(device),
        "src_site_idx": torch.randint(0, A, (B,), generator=g, device="cpu").to(device),
        "dst_site_idx": torch.randint(0, A, (B,), generator=g, device="cpu").to(device),
        "delta_formula_vec": torch.zeros((B, 10), dtype=torch.float32, device=device),
        "sim_weight": torch.ones((B,), dtype=torch.float32, device=device),
        "true_delta_spec": torch.randn((B, 1024), generator=g, device="cpu").to(device) * 0.05,
        "bond_cleave_tgt": torch.randint(0, 2, (B, M, E), generator=g, device="cpu").to(device),
    }


def _rdkit_morgan_fp(smi: str):
    """Cached-generator RDKit Morgan 2048-bit FP helper compatible with RDKit 2026.03.3."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    try:
        from rdkit.Chem import rdFingerprintGenerator
        gen = getattr(_rdkit_morgan_fp, "_gen", None)
        if gen is None:
            gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
            _rdkit_morgan_fp._gen = gen
        return gen.GetFingerprint(mol)
    except Exception:
        from rdkit.Chem import AllChem
        return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)


def _rdkit_murcko_smiles(smi: str) -> str:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return ""
    try:
        sc = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(sc, isomericSmiles=False) if sc is not None else ""
    except Exception:
        return ""


class AdaptiveMistakeController:
    """Zero-leakage aggregate failure-driven curriculum & pillar weight controller."""

    KEYS = ("arena", "formula", "flow", "cleave", "inv", "diff_s", "jepa")

    def __init__(self, state: Optional[Dict[str, Any]] = None, stage: int = 2):
        self.weights: Dict[str, float] = {k: 1.0 for k in self.KEYS}
        self.tier3_share: float = 0.35
        self.formula_max_w: float = 2.0 if int(stage) == 4 else 1.25
        if state:
            for k in self.KEYS:
                if k in state.get("weights", {}):
                    max_w = self.formula_max_w if k == "formula" else 2.0
                    self.weights[k] = float(np.clip(state["weights"][k], 0.75, max_w))
            if "tier3_share" in state:
                self.tier3_share = float(np.clip(state["tier3_share"], 0.35, 0.45))

    def state_dict(self) -> Dict[str, Any]:
        return {"weights": dict(self.weights), "tier3_share": self.tier3_share}

    def update(self, eval_res: Dict[str, Any]) -> Dict[str, Any]:
        ov = eval_res.get("overall", {}) if isinstance(eval_res.get("overall"), dict) else {}
        ca = eval_res.get("classA", {}) if isinstance(eval_res.get("classA"), dict) else {}
        cb = eval_res.get("classB", {}) if isinstance(eval_res.get("classB"), dict) else {}

        rank1 = float(ov.get("rank1_ttt1", eval_res.get("mean_mrr_ttt1", 0.0)))
        bond_f1 = float(ov.get("bond_pos_f1", eval_res.get("mirror3_bond_acc", 0.5)))
        form_acc = float(ov.get("formula_exact_acc", 0.0))
        cleave_f1 = float(ov.get("cleave_f1", 0.5))
        gap_ab = max(0.0, float(ca.get("mrr25_ttt1", 0.0)) - float(cb.get("mrr25_ttt1", 0.0)))

        raw = {
            "arena": 1.0 + 0.85 * (1.0 - rank1) + 0.40 * gap_ab,
            "flow": 1.0 + 0.90 * (1.0 - bond_f1),
            "formula": 1.0 + 0.25 * (1.0 - form_acc),
            "cleave": 1.0 + 0.65 * (1.0 - cleave_f1),
            "inv": 1.0 + 0.45 * gap_ab,
            "diff_s": 1.0 + 0.40 * (1.0 - cleave_f1),
            "jepa": 1.0 + 0.40 * gap_ab,
        }
        for k in self.KEYS:
            max_w = self.formula_max_w if k == "formula" else 2.0
            tgt = float(np.clip(raw[k], 0.75, max_w))
            self.weights[k] = round(0.5 * self.weights[k] + 0.5 * tgt, 4)
        self.tier3_share = round(float(np.clip(0.35 + 0.25 * gap_ab, 0.35, 0.45)), 4)
        return self.state_dict()


def _featurize_smiles_batch_worker(args: Tuple[List[str], int, int]) -> Dict[str, Optional[Dict[str, np.ndarray]]]:
    """Top-level picklable worker for multi-core RDKit featurization across unique eval SMILES."""
    smis, max_a, max_e = args
    return {s: mol_to_cyclesheaf_tensors(s, max_a=max_a, max_e=max_e) for s in smis}


def decode_formula_mass_constrained(
    elem_logits: Sequence[torch.Tensor],
    neutral_m0: torch.Tensor,
    mass_tol_da: float = 0.010,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact-Mass (+-10 mDa) + Valid RDBE Constrained MAP Formula Decoder.
    Searches top-k heavy element counts (top-5 C/N/O, top-3 P/S/F/Cl/Br/I) via branch-and-bound
    and solves exact integer H = round((m0 - M_heavy) / M_H).
    """
    masses = IUPAC_MASSES.detach().cpu().numpy().astype(np.float64)
    m_h = float(masses[1])
    m0_arr = neutral_m0.detach().float().cpu().numpy().astype(np.float64)
    log_probs_b = [F.log_softmax(lg.detach().float(), dim=-1).cpu().numpy() for lg in elem_logits]
    B = len(m0_arr)
    out_counts = np.zeros((B, 10), dtype=np.int64)
    out_merr_mda = np.zeros((B,), dtype=np.float64)

    heavy_idx = (0, 2, 3, 4, 5, 6, 7, 8, 9)
    heavy_masses = [float(masses[e]) for e in heavy_idx]
    top_k_map = {0: 5, 2: 5, 3: 5, 4: 3, 5: 3, 6: 3, 7: 3, 8: 3, 9: 3}
    h_max = len(log_probs_b[1][0]) - 1

    for b_i in range(B):
        m0 = float(m0_arr[b_i])
        lp_i = [log_probs_b[e][b_i] for e in range(10)]
        raw = [int(np.argmax(lp_i[e])) for e in range(10)]
        choices: List[List[Tuple[int, float]]] = []
        for e in heavy_idx:
            lp_e = lp_i[e]
            k = min(top_k_map[e], len(lp_e))
            order_e = np.argsort(-lp_e)[:k]
            best_lp = float(lp_e[order_e[0]])
            kept = [(int(c), float(lp_e[c])) for c in order_e if (c == order_e[0] or float(lp_e[c]) >= best_lp - 6.0)]
            choices.append(kept)

        min_rem_m = [0.0] * 10
        max_rem_m = [0.0] * 10
        max_rem_lp = [0.0] * 10
        for pos in range(8, -1, -1):
            ms = [cnt * heavy_masses[pos] for cnt, _ in choices[pos]]
            min_rem_m[pos] = min_rem_m[pos + 1] + min(ms)
            max_rem_m[pos] = max_rem_m[pos + 1] + max(ms)
            max_rem_lp[pos] = max_rem_lp[pos + 1] + choices[pos][0][1]

        lp_h = lp_i[1]
        max_h_lp = float(np.max(lp_h))
        best_score = -1e18
        best_counts: Optional[List[int]] = None
        best_err_da = 1e9
        chosen = [0] * 9
        nodes = 0

        def _dfs(pos: int, cur_m: float, cur_lp: float) -> None:
            nonlocal best_score, best_counts, best_err_da, nodes
            if nodes >= 4096:
                return
            nodes += 1
            if cur_lp + max_rem_lp[pos] + max_h_lp <= best_score:
                return
            if cur_m + min_rem_m[pos] > m0 + mass_tol_da:
                return
            if cur_m + max_rem_m[pos] + h_max * m_h < m0 - mass_tol_da:
                return
            if pos == 9:
                c_v, n_v, o_v, p_v, s_v, f_v, cl_v, br_v, i_v = chosen
                if m0 >= 12.0 and c_v == 0:
                    return
                h_est = int(round((m0 - cur_m) / m_h))
                for h_cand in (h_est - 1, h_est, h_est + 1):
                    if h_cand < 0 or h_cand > h_max:
                        continue
                    err_da = abs((cur_m + h_cand * m_h) - m0)
                    if err_da > mass_tol_da:
                        continue
                    two_rdbe = 2 * c_v - (h_cand + f_v + cl_v + br_v + i_v) + (n_v + p_v) + 2
                    if two_rdbe < 0 or (two_rdbe % 2) != 0:
                        continue
                    sc = cur_lp + float(lp_h[h_cand]) - 10.0 * err_da
                    if sc > best_score:
                        best_score = sc
                        best_err_da = err_da
                        best_counts = [c_v, h_cand, n_v, o_v, p_v, s_v, f_v, cl_v, br_v, i_v]
                return
            hm = heavy_masses[pos]
            for cnt, lp_v in choices[pos]:
                chosen[pos] = cnt
                _dfs(pos + 1, cur_m + cnt * hm, cur_lp + lp_v)

        _dfs(0, 0.0, 0.0)

        if best_counts is None:
            m_heavy_r = sum(raw[e] * float(masses[e]) for e in heavy_idx)
            h_est = max(0, min(h_max, int(round((m0 - m_heavy_r) / m_h))))
            for h_cand in (h_est, h_est - 1, h_est + 1):
                if 0 <= h_cand <= h_max:
                    two_rdbe = 2 * raw[0] - (h_cand + raw[6] + raw[7] + raw[8] + raw[9]) + (raw[2] + raw[4]) + 2
                    err_da = abs((m_heavy_r + h_cand * m_h) - m0)
                    if two_rdbe >= 0 and (two_rdbe % 2) == 0 and err_da <= max(0.050, mass_tol_da * 5.0):
                        best_counts = list(raw)
                        best_counts[1] = h_cand
                        best_err_da = err_da
                        break
        if best_counts is None:
            best_counts = raw
            best_err_da = abs(sum(raw[e] * float(masses[e]) for e in range(10)) - m0)

        out_counts[b_i] = np.asarray(best_counts, dtype=np.int64)
        out_merr_mda[b_i] = best_err_da * 1000.0

    return out_counts, out_merr_mda


def evaluate_dark_chem_400(
    model: CycleSheafMSv3,
    data_dir: Path,
    device: str | torch.device = "cuda",
    val_fold: int = 4,
    n_class_a: int = 200,
    n_class_b: int = 200,
    m_cand: int = 256,
    k_spec: int = 3,
    max_peaks: int = 64,
    max_a: int = 64,
    max_e: int = 96,
    eval_seed: int = 2026,
    eval_mol_catalog: Optional[MolCatalog] = None,
    eval_arena_catalog: Optional[ArenaCatalog] = None,
    use_ttt: bool = True,
    eval_bs: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Freshly-Shuffled 400-Molecule 2-Class Dark-Chemistry Generalization Evaluation:
      - Class A (`n_class_a=200`): Known-structure unseen-spectra (`mirror1`, `mirror2`, `mirror4`)
      - Class B (`n_class_b=200`): Unreleased / zero-analog dark de novo (`mirror3`, `mirror5`)
      - `m_cand=32` hard isomer/mass-window decoys (`Rank@1/5/25`, `MRR@25`)
      - Multi-parameter verification: `top1_tanimoto`, `top1_scaffold_acc`, `formula_exact_acc`,
        `formula_elem_mae`, `mass_err_mda`, `rdbe_valid_rate`, `cleave_f1`, `bond_pos_f1`,
        `valence_valid_rate`, and zero-bias slices (`by_mass_bin`, `by_polarity`, `by_chemistry`).
    """
    import polars as pl
    from rdkit import DataStructs

    src = _find_parquet_sources(Path(data_dir), val_fold=val_fold)
    mirrors = list(src["eval_mirrors"])
    if not mirrors:
        return {}

    if eval_mol_catalog is None and src["perturb_mols"]:
        eval_mol_catalog = MolCatalog(src["perturb_mols"], val_fold=None, include_val_fold=True)
    if eval_arena_catalog is None and src["arenas"]:
        eval_arena_catalog = ArenaCatalog(src["arenas"], val_fold=None, max_twins=max(32, m_cand))

    by_stem = {p.stem.split("_")[0]: p for p in mirrors}
    needed_iks_all: List[str] = []
    dfs_by_mirror: Dict[str, Any] = {}
    for mk in ("mirror1", "mirror2", "mirror3", "mirror4", "mirror5"):
        mp = by_stem.get(mk)
        if mp is None:
            continue
        df_m = pl.read_parquet(str(mp))
        dfs_by_mirror[mk] = df_m
        if "canonical_smiles_2d" not in df_m.columns:
            needed_iks_all.extend([str(x) for x in df_m["metric_ik14"].to_list() if x])

    fallback_smi: Dict[str, str] = {}
    if needed_iks_all and src["perturb_mols"]:
        mdf = (
            pl.scan_parquet([str(p) for p in src["perturb_mols"]])
            .select(["metric_ik14", "canonical_smiles_2d"])
            .filter(pl.col("metric_ik14").is_in(list(set(needed_iks_all))))
            .unique(subset=["metric_ik14"], keep="first")
            .collect()
        )
        fallback_smi = {r["metric_ik14"]: r["canonical_smiles_2d"] for r in mdf.iter_rows(named=True)}

    def _group_mirror(mk: str) -> List[Tuple[str, str, List[tuple]]]:
        df_m = dfs_by_mirror.get(mk)
        if df_m is None or df_m.height == 0:
            return []
        cols = set(df_m.columns)
        mz_col = "peak_mz" if "peak_mz" in cols else "mzs"
        int_col = "peak_intensity" if "peak_intensity" in cols else "intensities"
        grouped: Dict[str, Tuple[str, List[tuple]]] = {}
        for qi, r in enumerate(df_m.iter_rows(named=True)):
            ik = str(r.get("metric_ik14") or "")
            smi = str(r.get("canonical_smiles_2d") or fallback_smi.get(ik) or "")
            if not ik or not smi:
                continue
            mzs = r.get(mz_col) or []
            ints = r.get(int_col) or []
            if len(mzs) < 1:
                continue
            add_s = str(r.get("adduct") or "[M+H]+")
            imode = int(r["ionization_mode"]) if ("ionization_mode" in r and r["ionization_mode"] is not None) else (-1 if add_s.endswith("-") else 1)
            sp_tup = (
                f"eval_{mk}_{qi}",
                add_s,
                imode,
                float(r.get("ce_ev") or 30.0),
                float(r.get("precursor_mz") or 0.0),
                mzs,
                ints,
                mk,
                None,
            )
            if ik not in grouped:
                grouped[ik] = (smi, [])
            grouped[ik][1].append(sp_tup)
        return [(ik, v[0], v[1]) for ik, v in grouped.items()]

    rng_a = np.random.default_rng(eval_seed)
    rng_b = np.random.default_rng(eval_seed + 17)

    g1, g2, g4 = _group_mirror("mirror1"), _group_mirror("mirror2"), _group_mirror("mirror4")
    for grp in (g1, g2, g4):
        rng_a.shuffle(grp)
    pick_a: List[Tuple[str, str, str, List[tuple]]] = []
    seen_a: set = set()
    for grp, cap in ((g1, min(30, n_class_a)), (g2, min(50, n_class_a)), (g4, n_class_a)):
        cnt = 0
        for ik, smi, sps in grp:
            if len(pick_a) >= n_class_a or cnt >= cap:
                break
            if ik not in seen_a:
                seen_a.add(ik)
                pick_a.append(("classA", ik, smi, sps))
                cnt += 1
    if len(pick_a) < n_class_a:
        for grp in (g2, g1, g4):
            for ik, smi, sps in grp:
                if len(pick_a) >= n_class_a:
                    break
                if ik not in seen_a:
                    seen_a.add(ik)
                    pick_a.append(("classA", ik, smi, sps))

    g3, g5 = _group_mirror("mirror3"), _group_mirror("mirror5")
    for grp in (g3, g5):
        rng_b.shuffle(grp)
    pick_b: List[Tuple[str, str, str, List[tuple]]] = []
    seen_b: set = set()
    for grp, cap in ((g3, min(80, n_class_b)), (g5, n_class_b)):
        cnt = 0
        for ik, smi, sps in grp:
            if len(pick_b) >= n_class_b or cnt >= cap:
                break
            if ik not in seen_b:
                seen_b.add(ik)
                pick_b.append(("classB", ik, smi, sps))
                cnt += 1
    if len(pick_b) < n_class_b:
        for grp in (g3, g5):
            for ik, smi, sps in grp:
                if len(pick_b) >= n_class_b:
                    break
                if ik not in seen_b:
                    seen_b.add(ik)
                    pick_b.append(("classB", ik, smi, sps))

    combined = pick_a + pick_b
    rng_a.shuffle(combined)
    if not combined:
        return {}

    pool_smiles: List[Tuple[str, str, float]] = []
    for _, ik, smi, _ in combined:
        pf0 = mol_to_cyclesheaf_tensors(smi, max_a=max_a, max_e=max_e)
        if pf0 is not None:
            pool_smiles.append((ik, smi, float(pf0["exact_m0"])))

    # Pre-select candidate SMILES and warm RDKit featurizer cache in parallel
    pre_specs: List[Tuple[str, str, str, List[tuple], List[Tuple[str, str]]]] = []
    unique_smis: set = set()
    for cls_lbl, ik, smi, sp_group in combined:
        pf = mol_to_cyclesheaf_tensors(smi, max_a=max_a, max_e=max_e)
        if pf is None:
            continue
        unique_smis.add(smi)
        seen = {ik}
        rival_pairs: List[Tuple[str, Optional[str]]] = []
        if eval_arena_catalog is not None:
            tws = list(eval_arena_catalog.get_twins(ik))
            rng_a.shuffle(tws)
            for tw in tws:
                if tw not in seen:
                    seen.add(tw)
                    rival_pairs.append((tw, None))
        if eval_mol_catalog is not None and len(rival_pairs) < m_cand - 1:
            for mk in eval_mol_catalog.sample_mass_rivals(ik, float(pf["exact_m0"]), (m_cand - 1) * 2, rng_a):
                if mk not in seen:
                    seen.add(mk)
                    rival_pairs.append((mk, None))
        if len(rival_pairs) < m_cand - 1:
            sorted_pool = sorted(pool_smiles, key=lambda x: abs(x[2] - float(pf["exact_m0"])))
            for pk, psmi, _ in sorted_pool:
                if pk not in seen:
                    seen.add(pk)
                    rival_pairs.append((pk, psmi))
                if len(rival_pairs) >= m_cand * 2:
                    break
        resolved_rivals: List[Tuple[str, str]] = []
        for rik, r_smi in rival_pairs:
            if len(resolved_rivals) >= m_cand - 1:
                break
            if r_smi is None and eval_mol_catalog is not None:
                meta = eval_mol_catalog.get_meta(rik)
                r_smi = meta[0] if meta is not None else None
            if not r_smi:
                continue
            resolved_rivals.append((rik, r_smi))
            unique_smis.add(r_smi)
        if resolved_rivals:
            pre_specs.append((cls_lbl, ik, smi, sp_group, resolved_rivals))

    t_feat0 = time.perf_counter()
    pre_feats: Dict[str, Optional[Dict[str, np.ndarray]]] = {}
    if unique_smis:
        smi_list = list(unique_smis)
        if len(smi_list) > 512:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor

            n_chunks = 32
            step_c = max(1, (len(smi_list) + n_chunks - 1) // n_chunks)
            chunks = [(smi_list[i : i + step_c], max_a, max_e) for i in range(0, len(smi_list), step_c)]
            with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as ex:
                for res_d in ex.map(_featurize_smiles_batch_worker, chunks):
                    pre_feats.update(res_d)
        else:
            for s_in in smi_list:
                pre_feats[s_in] = mol_to_cyclesheaf_tensors(s_in, max_a=max_a, max_e=max_e)

    eval_items: List[Dict[str, Any]] = []
    for cls_lbl, ik, smi, sp_group, resolved_rivals in pre_specs:
        pf = pre_feats.get(smi) or mol_to_cyclesheaf_tensors(smi, max_a=max_a, max_e=max_e)
        if pf is None:
            continue
        s_group = _select_multi_ce_polarity_group(sp_group[0], sp_group, k_max=k_spec)
        cands = [pf]
        ciks = [ik]
        csmis = [smi]
        for rik, r_smi in resolved_rivals:
            if len(cands) >= m_cand:
                break
            ft = pre_feats.get(r_smi) if r_smi in pre_feats else mol_to_cyclesheaf_tensors(r_smi, max_a=max_a, max_e=max_e)
            if ft is not None:
                cands.append(ft)
                ciks.append(rik)
                csmis.append(r_smi)
        if len(cands) < 2:
            continue
        eval_items.append({
            "class_lbl": cls_lbl,
            "mirror": str(sp_group[0][7] if sp_group else ""),
            "true_smi": smi,
            "cand_smiles": csmis,
            "f_dst": pf,
            "f_src": pf,
            "s_dst_group": s_group,
            "s_src_group": s_group,
            "cands": cands,
            "cand_iks": ciks,
            "pos_ik": ik,
            "env_id": 0,
            "axis_id": 0,
            "edit_id": -1,
            "src_site_idx": -1,
            "dst_site_idx": -1,
            "is_self": True,
        })
    del pre_feats
    t_feat = time.perf_counter() - t_feat0

    if not eval_items:
        return {}

    was_training = model.training
    model.eval()
    amp_dt = get_best_amp_dtype(device)
    amp_ok = torch.cuda.is_available() and torch.device(device).type == "cuda"
    if eval_bs is None:
        if torch.cuda.is_available() and torch.device(device).type == "cuda":
            vram_gb_eval = torch.cuda.get_device_properties(torch.device(device).index or 0).total_memory / (1024 ** 3)
            if vram_gb_eval >= 70.0:
                eval_bs = 16
            elif vram_gb_eval >= 35.0:
                eval_bs = 8
            elif vram_gb_eval >= 20.0:
                eval_bs = 4
            else:
                eval_bs = 1
        else:
            eval_bs = 1 if m_cand >= 128 else (4 if m_cand >= 64 else 8)
    eval_bs = max(1, int(eval_bs))
    elem_names = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")

    per_sample: List[Dict[str, Any]] = []
    open_set_closed_scores: List[float] = []
    open_set_open_scores: List[float] = []
    ttt0_set: set = set()
    cnt_a0, cnt_b0 = 0, 0
    for idx_it, it in enumerate(eval_items):
        ac = it["f_dst"]["atom_counts"]
        mass_v = float(it["f_dst"]["exact_m0"])
        m_bin = "<250" if mass_v < 250.0 else ("250-500" if mass_v <= 500.0 else ">500")
        pol = "pos" if int(it["s_dst_group"][0][2]) > 0 else "neg"
        chem = "hetero_PSHal" if any(int(ac[j]) > 0 for j in range(4, 10)) else "CHNO"
        per_sample.append({"class_lbl": it["class_lbl"], "mirror": it.get("mirror", ""), "m_bin": m_bin, "pol": pol, "chem": chem})
        if use_ttt:
            if m_cand < 128:
                ttt0_set.add(idx_it)
            elif it["class_lbl"] == "classA" and cnt_a0 < 32:
                ttt0_set.add(idx_it)
                cnt_a0 += 1
            elif it["class_lbl"] == "classB" and cnt_b0 < 32:
                ttt0_set.add(idx_it)
                cnt_b0 += 1

    t_gpu0 = time.perf_counter()
    for start in range(0, len(eval_items), eval_bs):
        sub = eval_items[start : start + eval_bs]
        batch = collate_cyclesheaf_batch(
            sub, k_spec=k_spec, max_peaks=max_peaks, m_cand=m_cand, max_a=max_a, max_e=max_e, cleave_pos_only=True
        )
        batch = _to_dev(batch, device)
        B_sub = len(sub)
        pos_idx = torch.zeros((B_sub,), dtype=torch.long, device=device)
        perm_smis: List[List[str]] = []
        sub32_masks: List[torch.Tensor] = []
        for b_i in range(B_sub):
            nv = int(batch["cand_mask"][b_i].sum().item())
            smis_b = list(sub[b_i]["cand_smiles"][:nv])
            if nv > 1:
                g_perm = torch.Generator(device="cpu").manual_seed(eval_seed + 9000 + start + b_i)
                perm_cpu = torch.randperm(nv, generator=g_perm)
                perm = perm_cpu.to(device)
                pos_idx[b_i] = int((perm == 0).nonzero(as_tuple=False).item())
                for k in batch["cand_mols"]:
                    batch["cand_mols"][k][b_i, :nv] = batch["cand_mols"][k][b_i, perm].clone()
                batch["cand_mask"][b_i, :nv] = batch["cand_mask"][b_i, perm].clone()
                batch["bond_cleave_tgt"][b_i, :nv] = batch["bond_cleave_tgt"][b_i, perm].clone()
                smis_b = [smis_b[j] for j in perm_cpu.tolist()]
                sub32_masks.append(perm < 32)
            else:
                sub32_masks.append(torch.ones((nv,), dtype=torch.bool, device=device))
            perm_smis.append(smis_b)

        # Optional TTT=0 pass when use_ttt=True (paired 100-query subset when M>=128, full when M<128)
        want_t0 = [b_i for b_i in range(B_sub) if (start + b_i) in ttt0_set] if use_ttt else []
        if want_t0:
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_ok):
                out0 = model.forward_class2_arena_zoom(batch["spec"], batch["cand_mols"], batch["cand_mask"], top_k=20, use_ttt=False)
            order0 = torch.argsort(out0["arena_scores"].float(), dim=-1, descending=True)
            for b_i in want_t0:
                rk0_v = int((order0[b_i] == pos_idx[b_i]).nonzero(as_tuple=False).item()) + 1
                per_sample[start + b_i]["rk0"] = rk0_v
                per_sample[start + b_i]["mrr25_0"] = (1.0 / rk0_v) if rk0_v <= 25 else 0.0

        # Full M=256 + Zoom-20 pass (with TTT if use_ttt=True, else fast single pass)
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_ok):
            out = model.forward_class2_arena_zoom(batch["spec"], batch["cand_mols"], batch["cand_mask"], top_k=20, use_ttt=use_ttt)
        order = torch.argsort(out["arena_scores"].float(), dim=-1, descending=True)
        scores_zoom = out.get("arena_scores_zoom", out["arena_scores"]).float()
        order_zoom = torch.argsort(scores_zoom, dim=-1, descending=True)

        # Open-set AUROC check on up to 100 Class B queries (255-decoy set with true mol removed)
        cb_indices = [
            b_i for b_i in range(B_sub)
            if sub[b_i]["class_lbl"] == "classB"
            and len(open_set_closed_scores) + b_i >= 0
            and int(batch["cand_mask"][b_i].sum().item()) > 1
        ]
        if cb_indices and len(open_set_closed_scores) < 100:
            cb_keep = cb_indices[: max(0, 100 - len(open_set_closed_scores))]
            if cb_keep:
                M_cur = batch["cand_mask"].size(1)
                idx_t = torch.tensor(cb_keep, dtype=torch.long, device=device)
                spec_cb = {k: (v[idx_t] if torch.is_tensor(v) else v) for k, v in batch["spec"].items()}
                cm_open_list = []
                mols_open_dict: Dict[str, List[torch.Tensor]] = {k: [] for k in batch["cand_mols"]}
                for b_i in cb_keep:
                    p_i = int(pos_idx[b_i].item())
                    keep_cols = [c_i for c_i in range(M_cur) if c_i != p_i]
                    kc_t = torch.tensor(keep_cols, dtype=torch.long, device=device)
                    cm_open_list.append(batch["cand_mask"][b_i, kc_t])
                    for k in batch["cand_mols"]:
                        mols_open_dict[k].append(batch["cand_mols"][k][b_i, kc_t])
                    open_set_closed_scores.append(float(out["arena_scores"][b_i].float().max().item()))
                cand_mask_open = torch.stack(cm_open_list, dim=0)
                cand_mols_open = {k: torch.stack(v, dim=0) for k, v in mols_open_dict.items()}
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_ok):
                    out_open = model.forward_class2_arena(spec_cb, cand_mols_open, cand_mask_open, use_ttt=False)
                open_max = out_open["arena_scores"].float().max(dim=-1).values.detach().cpu().tolist()
                open_set_open_scores.extend([float(x) for x in open_max])

        pred_counts = torch.stack([lg.argmax(dim=-1) for lg in out["elem_logits"]], dim=-1).detach().cpu().numpy()
        pred_counts_con, merr_vals_con = decode_formula_mass_constrained(out["elem_logits"], batch["spec"]["neutral_m0"], mass_tol_da=0.010)
        true_counts = batch["atom_counts"].detach().cpu().numpy()
        merr_vals = (out["mass_err_da"].abs() * 1000.0).detach().cpu().tolist()
        rdbe_vals = (out.get("rdbe_ps", out["rdbe_loss"].expand(B_sub)) < 0.25).detach().cpu().tolist()

        ar_b = torch.arange(B_sub, device=device)
        bm_pos = batch["cand_mols"]["bond_mask"][ar_b, pos_idx] & (batch["cand_mols"]["bond_feat"][ar_b, pos_idx, :, 2] < 0.5)
        cl_pred = (out["fwd_cleave"][ar_b, pos_idx] > 0.5) & bm_pos
        cl_tgt = (batch["bond_cleave_tgt"][ar_b, pos_idx] > 0.5) & bm_pos

        atom_types = batch["true_atom_types"]
        atom_mask = batch["true_atom_mask"]
        true_adj = batch["true_adj"]
        A_sub = atom_types.size(1)
        diag = torch.eye(A_sub, dtype=torch.bool, device=device).unsqueeze(0)
        valid_pair = atom_mask.unsqueeze(1) & atom_mask.unsqueeze(2) & (~diag)
        noisy_adj = torch.where(valid_pair, torch.full_like(true_adj, 5), torch.zeros_like(true_adj))
        t_flow = torch.ones((B_sub,), device=device, dtype=torch.float32)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_ok):
            _, bf_val_pen = model.bond_flow(
                atom_types, noisy_adj, atom_mask, t_flow, out["H_spec"], out["mask_p"]
            )
            pred_adj = model.bond_flow.sample_adjacency(
                atom_types, atom_mask, out["H_spec"], out["mask_p"], n_steps=16, enforce_valence=True
            )
        disc_bo = model.bond_flow.bo_orders[pred_adj.clamp(0, 4)]
        disc_deg = (disc_bo * (~diag).float() * atom_mask.float().unsqueeze(1)).sum(dim=-1)
        max_v = model.bond_flow.max_val[atom_types.clamp(0, 11)]
        n_val = atom_mask.float().sum(dim=-1).clamp(min=1.0)
        val_ok_ps = (((disc_deg <= max_v + 0.25) & ((n_val.unsqueeze(-1) <= 1.5) | (disc_deg >= 0.75))) | (~atom_mask)).all(dim=-1)

        for b_i in range(B_sub):
            rec = per_sample[start + b_i]
            rk = int((order[b_i] == pos_idx[b_i]).nonzero(as_tuple=False).item()) + 1
            mrr25 = (1.0 / rk) if rk <= 25 else 0.0
            rec["rk1"] = rk
            rec["mrr25_1"] = mrr25
            if not use_ttt:
                rec["rk0"] = rk
                rec["mrr25_0"] = mrr25
            rk_z = int((order_zoom[b_i] == pos_idx[b_i]).nonzero(as_tuple=False).item()) + 1
            rec["rk1_zoom20"] = rk_z
            rec["mrr25_zoom20"] = (1.0 / rk_z) if rk_z <= 25 else 0.0
            sub32_m = sub32_masks[b_i]
            nv32 = int(sub32_m.size(0))
            sc_sub32 = out["arena_scores"][b_i, :nv32].float().masked_fill(~sub32_m, -1e9)
            rk32 = int((torch.argsort(sc_sub32, descending=True) == pos_idx[b_i]).nonzero(as_tuple=False).item()) + 1
            rec["rk1_m32"] = rk32
            rec["mrr25_1_m32"] = (1.0 / rk32) if rk32 <= 25 else 0.0
            top1_idx = int(order_zoom[b_i, 0].item())
            top1_smi = perm_smis[b_i][top1_idx] if top1_idx < len(perm_smis[b_i]) else ""
            true_smi = sub[b_i]["true_smi"]
            if top1_idx == int(pos_idx[b_i].item()):
                rec["tan1"] = 1.0
                rec["scaf1"] = 1.0
            else:
                fp_t = _rdkit_morgan_fp(true_smi)
                fp_p = _rdkit_morgan_fp(top1_smi)
                rec["tan1"] = float(DataStructs.TanimotoSimilarity(fp_t, fp_p)) if (fp_t is not None and fp_p is not None) else 0.0
                sc_t, sc_p = _rdkit_murcko_smiles(true_smi), _rdkit_murcko_smiles(top1_smi)
                rec["scaf1"] = float(bool(sc_t) and sc_t == sc_p)

            rec["form_exact"] = float(np.array_equal(pred_counts[b_i], true_counts[b_i]))
            rec["form_exact_con"] = float(np.array_equal(pred_counts_con[b_i], true_counts[b_i]))
            rec["elem_abs"] = np.abs(pred_counts[b_i] - true_counts[b_i]).astype(np.float64)
            rec["merr1"] = float(merr_vals[b_i])
            rec["merr1_con"] = float(merr_vals_con[b_i])
            rec["rdbe_ok"] = float(bool(rdbe_vals[b_i]))

            rec["cl_tp"] = int((cl_pred[b_i] & cl_tgt[b_i]).sum().item())
            rec["cl_fp"] = int((cl_pred[b_i] & (~cl_tgt[b_i])).sum().item())
            rec["cl_fn"] = int(((~cl_pred[b_i]) & cl_tgt[b_i]).sum().item())

            vp_b = valid_pair[b_i]
            pa_b = pred_adj[b_i][vp_b]
            ta_b = true_adj[b_i][vp_b]
            rec["b_acc"] = float((pa_b == ta_b).float().mean().item()) if vp_b.any() else 1.0
            p_pos_b = pa_b > 0
            t_pos_b = ta_b > 0
            rec["b_tp"] = int((p_pos_b & t_pos_b & (pa_b == ta_b)).sum().item())
            rec["b_fp"] = int((p_pos_b & ((~t_pos_b) | (pa_b != ta_b))).sum().item())
            rec["b_fn"] = int((t_pos_b & ((~p_pos_b) | (pa_b != ta_b))).sum().item())
            rec["b_val_ok"] = float(bool(val_ok_ps[b_i].item()))
            rec["b_val_pen"] = float(bf_val_pen.item())
            rec["b_rdkit_ok"] = float(bond_matrix_to_rdkit_smiles(atom_types[b_i], atom_mask[b_i], pred_adj[b_i]) is not None)

    t_gpu = time.perf_counter() - t_gpu0
    print(f"[Eval M={m_cand}] n={len(eval_items)} unique_smi={len(unique_smis)} | featurize={t_feat:.1f}s | gpu={t_gpu:.1f}s", flush=True)
    if was_training:
        model.train()

    def _agg(recs: List[Dict[str, Any]], detailed: bool = True) -> Dict[str, Any]:
        if not recs:
            return {"n": 0}
        t0_recs = [r for r in recs if "rk0" in r]
        rk0 = np.asarray([r["rk0"] for r in t0_recs], dtype=np.float64) if t0_recs else np.asarray([r["rk1"] for r in recs], dtype=np.float64)
        rk1 = np.asarray([r["rk1"] for r in recs], dtype=np.float64)
        rkz = np.asarray([r.get("rk1_zoom20", r["rk1"]) for r in recs], dtype=np.float64)
        rk32 = np.asarray([r.get("rk1_m32", r["rk1"]) for r in recs], dtype=np.float64)
        mrr0_mean = float(np.mean([r["mrr25_0"] for r in t0_recs])) if t0_recs else float(np.mean([r["mrr25_1"] for r in recs]))
        out_d: Dict[str, Any] = {
            "n": len(recs),
            "rank1_ttt0": round(float((rk0 <= 1).mean()), 4),
            "rank5_ttt0": round(float((rk0 <= 5).mean()), 4),
            "rank25_ttt0": round(float((rk0 <= 25).mean()), 4),
            "mrr25_ttt0": round(mrr0_mean, 4),
            "rank1_ttt1": round(float((rk1 <= 1).mean()), 4),
            "rank5_ttt1": round(float((rk1 <= 5).mean()), 4),
            "rank25_ttt1": round(float((rk1 <= 25).mean()), 4),
            "mrr25_ttt1": round(float(np.mean([r["mrr25_1"] for r in recs])), 4),
            "rank1_zoom20": round(float((rkz <= 1).mean()), 4),
            "rank5_zoom20": round(float((rkz <= 5).mean()), 4),
            "rank25_zoom20": round(float((rkz <= 25).mean()), 4),
            "mrr25_zoom20": round(float(np.mean([r.get("mrr25_zoom20", r["mrr25_1"]) for r in recs])), 4),
            "rank1_m32": round(float((rk32 <= 1).mean()), 4),
            "rank5_m32": round(float((rk32 <= 5).mean()), 4),
            "rank25_m32": round(float((rk32 <= 25).mean()), 4),
            "mrr25_m32": round(float(np.mean([r.get("mrr25_1_m32", r["mrr25_1"]) for r in recs])), 4),
            "formula_exact_acc": round(float(np.mean([r["form_exact"] for r in recs])), 4),
            "formula_exact_acc_constrained": round(float(np.mean([r.get("form_exact_con", r["form_exact"]) for r in recs])), 4),
        }
        if not detailed:
            return out_d
        cl_tp = sum(r["cl_tp"] for r in recs)
        cl_fp = sum(r["cl_fp"] for r in recs)
        cl_fn = sum(r["cl_fn"] for r in recs)
        b_tp = sum(r["b_tp"] for r in recs)
        b_fp = sum(r["b_fp"] for r in recs)
        b_fn = sum(r["b_fn"] for r in recs)
        mae_arr = np.mean([r["elem_abs"] for r in recs], axis=0)
        out_d.update({
            "ttt_rank1_gain": round(out_d["rank1_ttt1"] - out_d["rank1_ttt0"], 4),
            "ttt_mrr25_gain": round(out_d["mrr25_ttt1"] - out_d["mrr25_ttt0"], 4),
            "top1_tanimoto": round(float(np.mean([r["tan1"] for r in recs])), 4),
            "top1_scaffold_acc": round(float(np.mean([r["scaf1"] for r in recs])), 4),
            "mass_err_mda_mean": round(float(np.mean([r["merr1"] for r in recs])), 2),
            "mass_err_mda_med": round(float(np.median([r["merr1"] for r in recs])), 2),
            "mass_err_mda_med_constrained": round(float(np.median([r.get("merr1_con", r["merr1"]) for r in recs])), 2),
            "rdbe_valid_rate": round(float(np.mean([r["rdbe_ok"] for r in recs])), 4),
            "cleave_f1": round((2.0 * cl_tp) / max(1.0, 2.0 * cl_tp + cl_fp + cl_fn), 4),
            "bond_pos_f1": round((2.0 * b_tp) / max(1.0, 2.0 * b_tp + b_fp + b_fn), 4),
            "bond_exact_acc": round(float(np.mean([r["b_acc"] for r in recs])), 4),
            "valence_valid_rate": round(float(np.mean([r["b_val_ok"] for r in recs])), 4),
            "bond_rdkit_valid_rate": round(float(np.mean([r.get("b_rdkit_ok", 0.0) for r in recs])), 4),
            "bond_val_pen": round(float(np.mean([r["b_val_pen"] for r in recs])), 4),
            "formula_elem_mae": {nm: round(float(mae_arr[i]), 3) for i, nm in enumerate(elem_names)},
        })
        return out_d

    recs_a = [r for r in per_sample if r["class_lbl"] == "classA"]
    recs_b = [r for r in per_sample if r["class_lbl"] == "classB"]
    ca = _agg(recs_a, detailed=True)
    cb = _agg(recs_b, detailed=True)
    ov = _agg(per_sample, detailed=True)

    by_mass_bin = {k: _agg([r for r in per_sample if r["m_bin"] == k], detailed=False) for k in ("<250", "250-500", ">500")}
    by_polarity = {k: _agg([r for r in per_sample if r["pol"] == k], detailed=False) for k in ("pos", "neg")}
    by_chemistry = {k: _agg([r for r in per_sample if r["chem"] == k], detailed=False) for k in ("CHNO", "hetero_PSHal")}
    by_mirror = {
        mk: _agg([r for r in per_sample if r.get("mirror") == mk], detailed=True)
        for mk in ("mirror1", "mirror2", "mirror3", "mirror4", "mirror5")
        if any(r.get("mirror") == mk for r in per_sample)
    }

    gen_score = round(
        0.35 * float(cb.get("rank1_zoom20", cb.get("rank1_ttt1", 0.0)))
        + 0.25 * float(ca.get("rank1_zoom20", ca.get("rank1_ttt1", 0.0)))
        + 0.15 * float(ov.get("mrr25_zoom20", ov.get("mrr25_ttt1", 0.0)))
        + 0.10 * float(ov.get("top1_tanimoto", 0.0))
        + 0.08 * float(ov.get("bond_pos_f1", 0.0))
        + 0.07 * float(ov.get("formula_exact_acc_constrained", ov.get("formula_exact_acc", 0.0))),
        4,
    )
    open_set_auroc = 0.5
    if open_set_closed_scores and open_set_open_scores:
        pos_s = np.asarray(open_set_closed_scores, dtype=np.float64)[:, None]
        neg_s = np.asarray(open_set_open_scores, dtype=np.float64)[None, :]
        open_set_auroc = float(((pos_s > neg_s).astype(np.float64) + 0.5 * (pos_s == neg_s).astype(np.float64)).mean())
    return {
        "eval_seed": eval_seed,
        "m_cand": m_cand,
        "eval_bs": eval_bs,
        "use_ttt": use_ttt,
        "classA": ca,
        "classB": cb,
        "overall": ov,
        "by_mass_bin": by_mass_bin,
        "by_polarity": by_polarity,
        "by_chemistry": by_chemistry,
        "by_mirror": by_mirror,
        "gen_score": gen_score,
        "open_set_auroc": round(open_set_auroc, 4),
        "mean_mrr_ttt0": ov.get("mrr25_ttt0", 0.0),
        "mean_mrr_ttt1": ov.get("mrr25_ttt1", 0.0),
        "mrr25_zoom20": ov.get("mrr25_zoom20", 0.0),
        "rank1_zoom20": ov.get("rank1_zoom20", 0.0),
        "ood_mrr": cb.get("mrr25_zoom20", cb.get("mrr25_ttt1", 0.0)),
        "ttt_gain": ov.get("ttt_mrr25_gain", 0.0),
        "mirror3_bond_acc": cb.get("bond_exact_acc", ov.get("bond_exact_acc", 0.0)),
    }


def evaluate_locked_mirrors(
    model: CycleSheafMSv3,
    data_dir: Path,
    device: str | torch.device = "cuda",
    val_fold: int = 4,
    max_queries_per_mirror: int = 200,
    m_cand: int = 32,
    k_spec: int = 3,
    max_peaks: int = 64,
    max_a: int = 64,
    max_e: int = 96,
    mol_catalog: Optional[MolCatalog] = None,
    arena_catalog: Optional[ArenaCatalog] = None,
    mirror_names: Tuple[str, ...] = ("mirror1", "mirror2", "mirror3", "mirror4", "mirror5"),
    eval_seed: int = 2026,
) -> Dict[str, Any]:
    """Compatibility wrapper delegating to `evaluate_dark_chem_400`."""
    return evaluate_dark_chem_400(
        model=model,
        data_dir=data_dir,
        device=device,
        val_fold=val_fold,
        n_class_a=max_queries_per_mirror,
        n_class_b=max_queries_per_mirror,
        m_cand=m_cand,
        k_spec=k_spec,
        max_peaks=max_peaks,
        max_a=max_a,
        max_e=max_e,
        eval_seed=eval_seed,
        eval_mol_catalog=mol_catalog,
        eval_arena_catalog=arena_catalog,
    )


def _evaluate_locked_mirrors_legacy(
    model: CycleSheafMSv3,
    data_dir: Path,
    device: str | torch.device = "cuda",
    val_fold: int = 4,
    max_queries_per_mirror: int = 128,
    m_cand: int = 16,
    k_spec: int = 3,
    max_peaks: int = 64,
    max_a: int = 64,
    max_e: int = 96,
    mol_catalog: Optional[MolCatalog] = None,
    arena_catalog: Optional[ArenaCatalog] = None,
    mirror_names: Tuple[str, ...] = ("mirror1", "mirror2", "mirror3", "mirror4", "mirror5"),
) -> Dict[str, Any]:
    """
    Validate model periodically on held-out Fold-4 locked mirrors (`eval_5mirrors_locked/`):
      - Evaluates BOTH `use_ttt=False` and `use_ttt=True` (zero autograd leak)
      - Computes `Rank@1`, `Rank@5`, `MRR`, and formula mass error (`mass_err_mDa`)
      - Builds anti-leakage decoy arenas from `isomer_arenas_class2` + `MolCatalog` mass window.
    """
    import polars as pl

    src = _find_parquet_sources(Path(data_dir), val_fold=val_fold)
    mirrors = [p for p in src["eval_mirrors"] if any(p.stem.startswith(m) for m in mirror_names)]
    if not mirrors:
        mirrors = list(src["eval_mirrors"][:2])
    if not mirrors:
        return {}

    if mol_catalog is None and src["perturb_mols"]:
        mol_catalog = MolCatalog(src["perturb_mols"], val_fold=val_fold, include_val_fold=False)
    if arena_catalog is None and src["arenas"]:
        arena_catalog = ArenaCatalog(src["arenas"], val_fold=val_fold)

    was_training = model.training
    model.eval()
    rng = np.random.default_rng(2026)
    amp_dt = get_best_amp_dtype(device)
    amp_ok = torch.cuda.is_available() and torch.device(device).type == "cuda"

    results: Dict[str, Any] = {}
    mrr_ttt1_list: List[float] = []
    mrr_ttt0_list: List[float] = []

    for mp in mirrors:
        df_all = pl.read_parquet(str(mp))
        if df_all.height > max_queries_per_mirror:
            stride_idx = np.linspace(0, df_all.height - 1, max_queries_per_mirror, dtype=int).tolist()
            df = df_all[stride_idx]
        else:
            df = df_all
        cols = set(df.columns)
        mz_col = "peak_mz" if "peak_mz" in cols else "mzs"
        int_col = "peak_intensity" if "peak_intensity" in cols else "intensities"
        has_smi = "canonical_smiles_2d" in cols

        # Fetch missing SMILES exclusively for the mirror's own held-out IKs (zero train contamination)
        fallback_smi: Dict[str, str] = {}
        if not has_smi and src["perturb_mols"]:
            need_iks = [str(x) for x in df["metric_ik14"].to_list() if x]
            mdf = (
                pl.scan_parquet([str(p) for p in src["perturb_mols"]])
                .select(["metric_ik14", "canonical_smiles_2d"])
                .filter(pl.col("metric_ik14").is_in(need_iks))
                .unique(subset=["metric_ik14"], keep="first")
                .collect()
            )
            fallback_smi = {r["metric_ik14"]: r["canonical_smiles_2d"] for r in mdf.iter_rows(named=True)}

        # Also collect decoy pool inside the mirror itself when MolCatalog is small/absent
        mirror_pool: List[Tuple[str, str, float]] = []
        for r in df.iter_rows(named=True):
            ik_r = str(r.get("metric_ik14") or "")
            sm_r = str(r.get("canonical_smiles_2d") or fallback_smi.get(ik_r) or "")
            m_r = float(r.get("deconvolved_neutral_mass") or r.get("exact_mass") or r.get("precursor_mz") or 0.0)
            if ik_r and sm_r:
                mirror_pool.append((ik_r, sm_r, m_r))

        # Group rows by metric_ik14 so multi-CE/polarity companion spectra (e.g. mirror1) are evaluated as a triad
        grouped_rows: Dict[str, List[Tuple[str, Dict[str, Any], tuple]]] = defaultdict(list)
        for qi, r in enumerate(df_all.iter_rows(named=True)):
            ik = str(r.get("metric_ik14") or "")
            smi = str(r.get("canonical_smiles_2d") or fallback_smi.get(ik) or "")
            if not ik or not smi:
                continue
            mzs = r.get(mz_col) or []
            ints = r.get(int_col) or []
            if len(mzs) < 1:
                continue
            add_s = str(r.get("adduct") or "[M+H]+")
            if "ionization_mode" in r and r["ionization_mode"] is not None:
                imode = int(r["ionization_mode"])
            else:
                imode = -1 if add_s.endswith("-") else 1
            sp_tup = (
                f"eval_{mp.stem}_{qi}",
                add_s,
                imode,
                float(r.get("ce_ev") or 30.0),
                float(r.get("precursor_mz") or 0.0),
                mzs,
                ints,
                "eval",
                None,
            )
            grouped_rows[ik].append((smi, r, sp_tup))

        ik_keys = list(grouped_rows.keys())
        if len(ik_keys) > max_queries_per_mirror:
            stride_idx = np.linspace(0, len(ik_keys) - 1, max_queries_per_mirror, dtype=int).tolist()
            ik_keys = [ik_keys[idx] for idx in stride_idx]

        eval_items: List[Dict[str, Any]] = []
        for ik in ik_keys:
            entries = grouped_rows[ik]
            smi = entries[0][0]
            pf = mol_to_cyclesheaf_tensors(smi, max_a=max_a, max_e=max_e)
            if pf is None:
                continue
            sp_group = [e[2] for e in entries]
            s_group = _select_multi_ce_polarity_group(sp_group[0], sp_group, k_max=k_spec)

            # Build M candidates: true + isomer twins + MolCatalog rivals + same-mirror pool
            cands = [pf]
            ciks = [ik]
            seen = {ik}
            rival_pairs: List[Tuple[str, Optional[str]]] = []
            if arena_catalog is not None:
                for tw in arena_catalog.get_twins(ik):
                    if tw not in seen:
                        seen.add(tw)
                        rival_pairs.append((tw, None))
            if mol_catalog is not None and len(rival_pairs) < m_cand - 1:
                for mk in mol_catalog.sample_mass_rivals(ik, float(pf["exact_m0"]), (m_cand - 1) * 2, rng):
                    if mk not in seen:
                        seen.add(mk)
                        rival_pairs.append((mk, None))
            if len(rival_pairs) < m_cand - 1:
                sorted_pool = sorted(mirror_pool, key=lambda x: abs(x[2] - float(pf["exact_m0"])))
                for pk, psmi, _ in sorted_pool:
                    if pk not in seen:
                        seen.add(pk)
                        rival_pairs.append((pk, psmi))
                    if len(rival_pairs) >= m_cand * 2:
                        break

            for rik, r_smi in rival_pairs:
                if len(cands) >= m_cand:
                    break
                if r_smi is None and mol_catalog is not None:
                    meta = mol_catalog.get_meta(rik)
                    r_smi = meta[0] if meta is not None else None
                if not r_smi:
                    continue
                ft = mol_to_cyclesheaf_tensors(r_smi, max_a=max_a, max_e=max_e)
                if ft is not None:
                    cands.append(ft)
                    ciks.append(rik)

            if len(cands) < 2:
                continue
            eval_items.append({
                "f_dst": pf,
                "f_src": pf,
                "s_dst_group": s_group,
                "s_src_group": s_group,
                "cands": cands,
                "cand_iks": ciks,
                "pos_ik": ik,
                "env_id": 0,
                "axis_id": 0,
                "edit_id": -1,
                "src_site_idx": -1,
                "dst_site_idx": -1,
                "is_self": True,
            })

        if not eval_items:
            continue

        # Shuffle candidate slot order deterministically using Seeded Generator for honest Ranking Eval
        eval_bs = 8
        for use_ttt in (False, True):
            ranks: List[int] = []
            merr_mda: List[float] = []
            for start in range(0, len(eval_items), eval_bs):
                sub = eval_items[start : start + eval_bs]
                batch = collate_cyclesheaf_batch(
                    sub, k_spec=k_spec, max_peaks=max_peaks, m_cand=m_cand, max_a=max_a, max_e=max_e
                )
                batch = _to_dev(batch, device)
                # Deterministic permutation per query so positive isn't always slot 0
                B_sub = len(sub)
                pos_idx = torch.zeros((B_sub,), dtype=torch.long, device=device)
                for b_i in range(B_sub):
                    nv = int(batch["cand_mask"][b_i].sum().item())
                    if nv > 1:
                        g_perm = torch.Generator(device="cpu").manual_seed(9000 + start + b_i)
                        perm = torch.randperm(nv, generator=g_perm).to(device)
                        pos_idx[b_i] = int((perm == 0).nonzero(as_tuple=False).item())
                        for k in batch["cand_mols"]:
                            batch["cand_mols"][k][b_i, :nv] = batch["cand_mols"][k][b_i, perm].clone()
                        batch["cand_mask"][b_i, :nv] = batch["cand_mask"][b_i, perm].clone()

                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_ok):
                    out = model.forward_class2_arena(batch["spec"], batch["cand_mols"], batch["cand_mask"], use_ttt=use_ttt)
                sc = out["arena_scores"].float()
                order = torch.argsort(sc, dim=-1, descending=True)
                for b_i in range(B_sub):
                    rk = int((order[b_i] == pos_idx[b_i]).nonzero(as_tuple=False).item()) + 1
                    ranks.append(rk)
                merr_mda.extend((out["mass_err_da"].abs() * 1000.0).detach().cpu().tolist())

            rk_arr = np.asarray(ranks, dtype=np.float64)
            key = f"{mp.stem.split('_')[0]}_ttt{int(use_ttt)}"
            m_metrics = {
                "n": int(len(ranks)),
                "rank1": round(float((rk_arr <= 1).mean()), 4),
                "rank5": round(float((rk_arr <= 5).mean()), 4),
                "mrr": round(float((1.0 / rk_arr).mean()), 4),
                "mass_err_mda": round(float(np.mean(merr_mda)), 2),
            }
            results[key] = m_metrics
            if use_ttt:
                mrr_ttt1_list.append(m_metrics["mrr"])
            else:
                mrr_ttt0_list.append(m_metrics["mrr"])

        # Zero-analog BondFlow fragment-closure & valence physics check on Mirror 3 (if present)
        if mp.stem.startswith("mirror3") and eval_items:
            bf_accs: List[float] = []
            bf_vpen: List[float] = []
            with torch.no_grad():
                for start in range(0, min(len(eval_items), 64), eval_bs):
                    sub = eval_items[start : start + eval_bs]
                    batch = collate_cyclesheaf_batch(
                        sub, k_spec=k_spec, max_peaks=max_peaks, m_cand=2, max_a=max_a, max_e=max_e
                    )
                    batch = _to_dev(batch, device)
                    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=amp_ok):
                        o_sp = model.spec_enc(batch["spec"])
                        atom_types = batch["true_atom_types"]
                        atom_mask = batch["true_atom_mask"]
                        true_adj = batch["true_adj"]
                        B_sub, A_sub = atom_types.shape
                        diag = torch.eye(A_sub, dtype=torch.bool, device=device).unsqueeze(0)
                        valid_pair = atom_mask.unsqueeze(1) & atom_mask.unsqueeze(2) & (~diag)
                        noisy_adj = torch.where(
                            valid_pair,
                            torch.full_like(true_adj, 5),
                            torch.zeros_like(true_adj),
                        )
                        t_flow = torch.ones((B_sub,), device=device, dtype=torch.float32)
                        bf_logits, bf_val_pen = model.bond_flow(
                            atom_types, noisy_adj, atom_mask, t_flow, o_sp["H_spec"], o_sp["mask_p"]
                        )
                    if valid_pair.any():
                        pred_adj = bf_logits.argmax(dim=-1)
                        acc = (pred_adj[valid_pair] == true_adj[valid_pair]).float().mean()
                        bf_accs.append(float(acc.item()))
                    bf_vpen.append(float(bf_val_pen.item()))
            if bf_accs:
                results["mirror3_bond_acc"] = round(float(np.mean(bf_accs)), 4)
                results["mirror3_val_pen"] = round(float(np.mean(bf_vpen)), 4)

    t_gpu = time.perf_counter() - t_gpu0
    print(f"[Eval M={m_cand}] n={len(eval_items)} unique_smi={len(unique_smis)} | featurize={t_feat:.1f}s | gpu={t_gpu:.1f}s", flush=True)
    if was_training:
        model.train()
    if mrr_ttt0_list:
        results["mean_mrr_ttt0"] = round(float(np.mean(mrr_ttt0_list)), 4)
    if mrr_ttt1_list:
        results["mean_mrr_ttt1"] = round(float(np.mean(mrr_ttt1_list)), 4)
    if mrr_ttt0_list and mrr_ttt1_list:
        results["ttt_gain"] = round(results["mean_mrr_ttt1"] - results["mean_mrr_ttt0"], 4)

    ood_vals = [
        float(results[k]["mrr"])
        for k in ("mirror3_ttt1", "mirror4_ttt1", "mirror5_ttt1")
        if k in results and isinstance(results[k], dict)
    ]
    ood_mrr = float(np.mean(ood_vals)) if ood_vals else float(results.get("mean_mrr_ttt1", 0.0))
    merr_ttt1_vals = [
        float(v["mass_err_mda"])
        for k, v in results.items()
        if k.endswith("_ttt1") and isinstance(v, dict) and "mass_err_mda" in v
    ]
    mean_merr_ttt1 = float(np.mean(merr_ttt1_vals)) if merr_ttt1_vals else 500000.0
    m3_bond_acc = float(results.get("mirror3_bond_acc", 0.0))
    results["ood_mrr"] = round(ood_mrr, 4)
    results["mean_mass_err_mda_ttt1"] = round(mean_merr_ttt1, 2)
    results["gen_score"] = round(
        0.45 * ood_mrr
        + 0.25 * float(results.get("mean_mrr_ttt1", 0.0))
        + 0.15 * m3_bond_acc
        + 0.15 * (1.0 / (1.0 + mean_merr_ttt1 / 5000.0)),
        4,
    )
    return results


def _to_dev(obj: Any, device: str | torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, np.ndarray):
        return torch.from_numpy(obj).to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _to_dev(v, device) for k, v in obj.items()}
    return obj


# ===========================================================================
# MODAL L4 FUNCTIONS: SMOKE TEST + OJASX v0.20.0 EXPERIMENT + TRAINER
# ===========================================================================
@(app.function(
    gpu="L4",
    cpu=4,
    memory=16384,
    image=modal_image,
    volumes={"/data": data_vol, "/checkpoints": ckpt_vol},
    timeout=480,
) if app is not None else _modal_fn())
def smoke_and_bench_l4(steps: int = 10, batch_size: int = 4) -> Dict[str, Any]:
    """
    Runs on Modal NVIDIA L4 GPU:
      1) Official 5-second smoke test: `python /root/models/cyclesheaf_ms_v3.py`
      2) Edge-case robustness check (empty mask, 1-candidate arena, all -1 site targets)
      3) Stage-0 1-batch overfit check (20 steps)
      4) Controlled Benchmark: Vanilla PyTorch bf16 vs OjasX v0.20.0 (`ojasx3`) speed & VRAM!
    """
    import rdkit

    sys.path.insert(0, "/root")
    dev = "cuda"
    print("=" * 72, flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB", flush=True)
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | RDKit: {rdkit.__version__}", flush=True)
    try:
        import ojasx3
        print(f"OjasX3 imported OK: version={getattr(ojasx3, '__version__', 'installed')}", flush=True)
    except Exception as exc:
        print(f"OjasX3 import error: {repr(exc)}", flush=True)

    # 1. Exact smoke test script invocation
    print("\n[1/4] Running `python /root/models/cyclesheaf_ms_v3.py` on L4 CUDA...", flush=True)
    proc = subprocess.run([sys.executable, "/root/models/cyclesheaf_ms_v3.py"], capture_output=True, text=True, check=True)
    print(proc.stdout.strip(), flush=True)

    # 2. Edge-case NaN/Crash verification on L4 CUDA
    print("\n[2/4] Testing CUDA bfloat16 edge cases (1-cand arena, -1 sites, stress reg)...", flush=True)
    m_edge = CycleSheafMSv3().to(dev)
    ema_edge = copy.deepcopy(m_edge).eval()
    edge_b = make_synthetic_batch(batch_size=2, k_spec=3, n_peaks=24, m_cand=1, n_atoms=16, n_edges=20, device=dev)
    edge_b["src_site_idx"].fill_(-1)
    edge_b["dst_site_idx"].fill_(-1)
    edge_b["spec"] = apply_stress_regularization(edge_b["spec"], training=True)
    ld_edge = compute_cyclesheaf_v3_step(m_edge, ema_edge, edge_b, lam_vrex=1.5)
    ld_edge["total"].backward()
    assert torch.isfinite(ld_edge["total"]), "Edge case produced non-finite loss!"
    del m_edge, ema_edge, edge_b, ld_edge
    torch.cuda.empty_cache()
    print("[PASS] Edge cases passed with 0 NaNs.", flush=True)

    # 3. Stage 0: 1-batch overfit check (20 steps)
    print("\n[3/4] Running Stage 0 1-batch overfit check (20 steps)...", flush=True)
    torch.manual_seed(42)
    m0 = CycleSheafMSv3().to(dev)
    ema0 = copy.deepcopy(m0).eval()
    opt0 = torch.optim.AdamW(m0.parameters(), lr=3e-4, weight_decay=0.01)
    b0 = make_synthetic_batch(batch_size=batch_size, k_spec=3, n_peaks=32, m_cand=8, n_atoms=24, n_edges=32, device=dev, seed=7)
    s0_losses = []
    for _ in range(20):
        opt0.zero_grad(set_to_none=True)
        out_l = compute_cyclesheaf_v3_step(m0, ema0, b0, lam_vrex=1.0)
        loss = out_l["total"]
        assert torch.isfinite(loss), "Non-finite Stage-0 loss!"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m0.parameters(), 1.0)
        opt0.step()
        update_ema_model(m0, ema0)
        s0_losses.append(float(loss.item()))
    print(f"[PASS] Stage 0 overfit: {s0_losses[0]:.4f} -> {s0_losses[-1]:.4f}", flush=True)
    del m0, ema0, opt0, b0
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Head-to-Head L4 Benchmark: Vanilla PyTorch bf16 vs OjasX v0.20.0 (`ojasx3`)
    def _bench(mode_name: str, ojasx_mode: str) -> Dict[str, Any]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(123)
        model = CycleSheafMSv3().to(dev)
        ema_m = copy.deepcopy(model).eval()
        compile_info: Any = "none"
        if ojasx_mode == "blocks":
            compile_info = model.enable_ojasx(verbose=True)
        elif ojasx_mode == "whole":
            import ojasx3
            model = ojasx3.compile(model)
            compile_info = "whole_model_compiled"

        opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
        batch = make_synthetic_batch(batch_size=batch_size, k_spec=3, n_peaks=32, m_cand=8, n_atoms=28, n_edges=36, device=dev, seed=99)

        # Warmup (excluded from timed window so compile trace cost is separated cleanly)
        t_warm0 = time.perf_counter()
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            b_st = dict(batch)
            b_st["spec"] = apply_stress_regularization(batch["spec"], training=True)
            l_d = compute_cyclesheaf_v3_step(model, ema_m, b_st, lam_vrex=1.5)
            l_d["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            update_ema_model(model, ema_m)
        torch.cuda.synchronize()
        warmup_s = time.perf_counter() - t_warm0

        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        losses = []
        for s in range(steps):
            opt.zero_grad(set_to_none=True)
            b_st = dict(batch)
            b_st["spec"] = apply_stress_regularization(batch["spec"], training=True)
            l_d = compute_cyclesheaf_v3_step(model, ema_m, b_st, lam_vrex=get_vrex_lambda(s + 1, 5, 2.0))
            loss = l_d["total"]
            assert torch.isfinite(loss), f"Non-finite loss in {mode_name} at step {s}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            update_ema_model(model, ema_m)
            losses.append(float(loss.item()))
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        peak_res_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)
        res = {
            "mode": mode_name,
            "ojasx_mode": ojasx_mode,
            "compile_info": compile_info,
            "warmup_s": round(warmup_s, 3),
            "steps_per_sec": round(steps / dt, 3),
            "ms_per_step": round((dt / steps) * 1000.0, 2),
            "samples_per_sec": round((steps * batch_size) / dt, 2),
            "peak_alloc_mb": round(peak_alloc_mb, 1),
            "peak_reserved_mb": round(peak_res_mb, 1),
            "loss_start": round(losses[0], 4),
            "loss_end": round(losses[-1], 4),
        }
        del model, ema_m, opt, batch
        gc.collect()
        torch.cuda.empty_cache()
        return res

    print("\n[4/4] Benchmarking Vanilla PyTorch bf16 vs OjasX v0.20.0 on Modal L4...", flush=True)
    res_vanilla = _bench("Vanilla_PyTorch_bf16", "none")
    print("RESULT Vanilla :", res_vanilla, flush=True)

    try:
        res_ojasx_blocks = _bench("OjasX_v0.20.0_blocks", "blocks")
        print("RESULT OjasX blocks:", res_ojasx_blocks, flush=True)
    except Exception as exc:
        res_ojasx_blocks = {"mode": "OjasX_v0.20.0_blocks", "error": repr(exc)}
        print("ERROR OjasX blocks:", repr(exc), flush=True)

    try:
        res_ojasx_whole = _bench("OjasX_v0.20.0_whole", "whole")
        print("RESULT OjasX whole:", res_ojasx_whole, flush=True)
    except Exception as exc:
        res_ojasx_whole = {"mode": "OjasX_v0.20.0_whole", "error": repr(exc)}
        print("NOTE OjasX whole:", repr(exc), flush=True)

    # Also test RDKit featurizer end-to-end with real molecule -> CycleSheaf tensors
    sample_t = mol_to_cyclesheaf_tensors("CC(=O)Oc1ccccc1C(=O)O")
    assert sample_t is not None and sample_t["bond_mask"].sum() > 0
    print(f"[PASS] RDKit 2026.03.3 featurizer check: aspirin atoms={int(sample_t['atom_mask'].sum())} bonds={int(sample_t['bond_mask'].sum())} exact_m0={float(sample_t['exact_m0']):.4f}", flush=True)

    return {
        "gpu": torch.cuda.get_device_name(0),
        "stage0_overfit": [round(s0_losses[0], 4), round(s0_losses[-1], 4)],
        "vanilla": res_vanilla,
        "ojasx_blocks": res_ojasx_blocks,
        "ojasx_whole": res_ojasx_whole,
    }


def _download_ckpt_from_hf(repo_id: str, filename: str, local_dest: Path) -> Optional[Path]:
    """Pull checkpoint from private HF Hub repo if missing on fresh Modal Volume."""
    if not repo_id:
        return None
    try:
        from huggingface_hub import hf_hub_download

        token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None
        dl = hf_hub_download(repo_id=repo_id, filename=filename, token=token, local_dir=str(local_dest.parent))
        p = Path(dl)
        if p.exists():
            print(f"[HF Hub] Pulled {filename} from {repo_id}", flush=True)
            return p
    except Exception:
        pass
    return None


def build_fast_mol_catalog_cache(data_root: Path, val_fold: int = 4) -> Optional[Path]:
    """Build compact pre-sorted 4-col MolCatalog Parquet cache on CPU so GPU jobs start in <0.5s."""
    import polars as pl

    src = _find_parquet_sources(Path(data_root), val_fold=val_fold)
    shards = src["perturb_mols"]
    if not shards:
        return None
    base_root = shards[0].parent.parent
    cache_dir = base_root / "_fast_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_p = cache_dir / f"mol_catalog_fold{val_fold}.parquet"
    if not out_p.exists():
        t0 = time.perf_counter()
        first_cols = set(pl.scan_parquet(str(shards[0])).collect_schema().names())
        want = [c for c in ("metric_ik14", "canonical_smiles_2d", "exact_mass", "np_pathway", "cv_fold") if c in first_cols]
        lf = pl.scan_parquet([str(p) for p in shards]).select(want)
        if "cv_fold" in want:
            lf = lf.filter(pl.col("cv_fold") != int(val_fold))
        lf = lf.filter(pl.col("canonical_smiles_2d").is_not_null() & pl.col("exact_mass").is_not_null())
        df = lf.unique(subset=["metric_ik14"], keep="first").sort("exact_mass").collect()
        pw_ids = (
            [pathway_to_id(x) for x in df["np_pathway"].to_list()]
            if "np_pathway" in df.columns
            else [0] * df.height
        )
        out_df = pl.DataFrame({
            "metric_ik14": df["metric_ik14"],
            "canonical_smiles_2d": df["canonical_smiles_2d"],
            "exact_mass": df["exact_mass"].cast(pl.Float64),
            "np_pathway_id": pl.Series(pw_ids, dtype=pl.UInt8),
        })
        out_df.write_parquet(str(out_p), compression="zstd")
        print(
            f"[FastCache] Built {out_p.name} ({out_df.height:,} mols, {out_p.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )

    spec_shards = src["perturb_specs"]
    spec_idx_p = cache_dir / "spec_shard_index.json"
    if spec_shards and not spec_idx_p.exists():
        t_s0 = time.perf_counter()
        s_map: Dict[str, List[str]] = {}
        for sp in spec_shards:
            try:
                tiers = pl.scan_parquet(str(sp)).select("spec_tier").unique().collect()["spec_tier"].to_list()
                s_map[sp.name] = [str(t) for t in tiers if t is not None]
            except Exception:
                s_map[sp.name] = []
        spec_idx_p.write_text(json.dumps(s_map, indent=2))
        print(f"[FastCache] Built {spec_idx_p.name} ({len(s_map)} shards) in {time.perf_counter() - t_s0:.2f}s", flush=True)

    trans_shards = src["perturb_trans"]
    trans_idx_p = cache_dir / "trans_shard_index.json"
    if trans_shards and not trans_idx_p.exists():
        t_tr0 = time.perf_counter()
        t_map: Dict[str, List[int]] = {}
        for tp in trans_shards:
            try:
                raw_tiers = pl.scan_parquet(str(tp)).select("perturbation_tier").unique().collect()["perturbation_tier"].to_list()
                t_map[tp.name] = sorted({PerturbMSAllShardIterableDataset._parse_tier_int(v) for v in raw_tiers if v is not None})
            except Exception:
                t_map[tp.name] = []
        trans_idx_p.write_text(json.dumps(t_map, indent=2))
        print(f"[FastCache] Built {trans_idx_p.name} ({len(t_map)} shards) in {time.perf_counter() - t_tr0:.2f}s", flush=True)
    return out_p


def stage_to_local_nvme(data_root: Path, local_dir: Path = Path("/tmp/perturbms_nvme")) -> Path:
    """Copy PerturbMS-25M (~7 GB) from distributed Modal Volume to container local NVMe SSD once."""
    import shutil
    from concurrent.futures import ThreadPoolExecutor

    data_root = Path(data_root)
    if local_dir.exists() and len(list((local_dir / "perturb_transitions_25m").glob("*.parquet"))) >= 100:
        return local_dir
    try:
        if shutil.disk_usage("/tmp").free < 20 * 1024**3:
            return data_root
    except Exception:
        return data_root

    files: List[Tuple[Path, Path]] = []
    for p in data_root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(data_root)
        if any(part.startswith(".cache") for part in rel.parts):
            continue
        files.append((p, local_dir / rel))

    t0 = time.perf_counter()
    for _, dst in files:
        dst.parent.mkdir(parents=True, exist_ok=True)

    def _cp(pair: Tuple[Path, Path]) -> int:
        src_p, dst_p = pair
        if dst_p.exists() and dst_p.stat().st_size == src_p.stat().st_size:
            return 0
        shutil.copy2(src_p, dst_p)
        return src_p.stat().st_size

    with ThreadPoolExecutor(max_workers=16) as ex:
        copied = sum(ex.map(_cp, files))
    print(
        f"[NVMe Stage-In] Copied {copied / 1e9:.2f} GB ({len(files)} files) -> {local_dir} in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return local_dir


def ensure_hf_dataset_downloaded(
    data_dir: Path,
    hf_dataset_repo: str = DEFAULT_HF_DATASET,
    commit_modal: bool = False,
    force: bool = False,
) -> bool:
    """Pull PerturbMS-25M from Hugging Face Dataset Hub once into `data_dir/final` if shards are missing."""
    data_dir = Path(data_dir)
    if not force:
        existing = _find_parquet_sources(data_dir, val_fold=4)
        if len(existing["perturb_trans"]) >= 100 and len(existing["perturb_mols"]) >= 20 and len(existing["perturb_specs"]) >= 56:
            return False
    if not hf_dataset_repo:
        return False
    target_dir = data_dir if data_dir.name == "final" else (data_dir / "final")
    try:
        from huggingface_hub import snapshot_download

        target_dir.mkdir(parents=True, exist_ok=True)
        token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None
        print(f"[HF Dataset] Syncing {hf_dataset_repo} -> {target_dir} ...", flush=True)
        t0 = time.perf_counter()
        snapshot_download(
            repo_id=hf_dataset_repo,
            repo_type="dataset",
            local_dir=str(target_dir),
            token=token,
            max_workers=16,
        )
        build_fast_mol_catalog_cache(target_dir, val_fold=4)
        if commit_modal and data_vol is not None:
            data_vol.commit()
        print(f"[HF Dataset] Synced {hf_dataset_repo} in {time.perf_counter() - t0:.1f}s", flush=True)
        return True
    except Exception as exc:
        print(f"[HF Dataset Warning] Auto-sync failed ({exc}); checking existing paths.", flush=True)
        return False


def run_training_session(
    data_dir: Path,
    ckpt_dir: Path,
    stage: int = 1,
    max_steps: int = 2000,
    stop_step: Optional[int] = None,
    batch_size: int = 16,
    grad_accum: int = 2,
    lr: float = 2e-4,
    preset: str = "deep",
    num_workers: int = 2,
    use_ojasx: bool = False,
    save_every: int = 1500,
    eval_every: int = 2500,
    eval_samples: int = 200,
    hf_repo: str = DEFAULT_HF_REPO,
    hf_dataset: str = DEFAULT_HF_DATASET,
    allow_synthetic: bool = False,
    device: Optional[str] = None,
    commit_modal: bool = False,
    rank: int = 0,
    world_size: int = 1,
    max_wall_hours: Optional[float] = None,
    max_a: Optional[int] = None,
    max_e: Optional[int] = None,
    max_peaks: Optional[int] = None,
    m_cand: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Unified Deep Foundation Pretrainer (runs identically on Modal L4 GPU, Kaggle T4x2 DDP, and local verification):
      - Default `preset="deep"` (91.62M params: 6 Spec, 6 Sheaf, BCCA 3+4 cycles, 4 Iso w/ Mol+Bond pool, 4 BondFlow)
      - Stratified 12-shard mixing (`25% Tier-1/4 + 40% Tier-2 + 35% Tier-3`), `m_cand=20`,
        mistake-only Stage-2 GRPO + Stage-3 full physics Cycle-GRPO, `AdaptiveMistakeController`,
        freshly shuffled 400-mol 2-class eval (`evaluate_dark_chem_400`), and JSONL/HF telemetry.
    """
    from torch.optim.swa_utils import AveragedModel
    import torch.distributed as dist

    rank = max(0, int(rank))
    world_size = max(1, int(world_size))
    is_main = rank == 0
    ddp_active = world_size > 1 and dist.is_available() and dist.is_initialized()

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available() and torch.device(dev).type == "cuda":
        if torch.device(dev).index is not None:
            torch.cuda.set_device(torch.device(dev).index)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    hard_bank_path = ckpt_dir / f"hard_neg_bank_{preset}.json"
    curriculum_path = ckpt_dir / f"curriculum_{preset}.json"
    if is_main:
        ensure_hf_dataset_downloaded(Path(data_dir), hf_dataset_repo=hf_dataset, commit_modal=commit_modal)
    if ddp_active:
        dist.barrier()
    sources = _find_parquet_sources(Path(data_dir), val_fold=4)
    gpu_name = torch.cuda.get_device_name(torch.device(dev).index or 0) if torch.cuda.is_available() and torch.device(dev).type == "cuda" else dev
    if is_main:
        print(f"[Stage {stage} | preset={preset}] Dev={gpu_name} x {world_size} | Sources: { {k: len(v) for k, v in sources.items()} }", flush=True)

    s_max_a = int(max_a) if max_a is not None else (96 if stage in (3, 4) else 64)
    s_max_e = int(max_e) if max_e is not None else (144 if stage in (3, 4) else 96)
    s_max_peaks = int(max_peaks) if max_peaks is not None else (96 if stage in (3, 4) else 64)
    s_m_cand = int(m_cand) if m_cand is not None else (24 if stage in (3, 4) else 20)

    stream = PerturbMSBatchStream(
        Path(data_dir), stage=stage, val_fold=4, k_spec=3, max_peaks=s_max_peaks, m_cand=s_m_cand,
        max_a=s_max_a, max_e=s_max_e, num_workers=num_workers, hard_neg_bank_path=hard_bank_path,
        curriculum_path=curriculum_path, rank=rank, world_size=world_size,
    )
    has_real = bool(stream.has_chembioms or stream.has_perturb)
    real_iter = stream.iter_batches(batch_size=batch_size, device=dev) if has_real else None
    if not has_real and not allow_synthetic:
        raise RuntimeError(f"No PerturbMS-25M or ChemBioMS-24M shards found under {data_dir} (pass allow_synthetic=True for dry run).")

    cfg = CycleSheafV3Config.from_preset(preset)
    model = CycleSheafMSv3(cfg).to(dev)
    edit_counts = torch.ones((cfg.n_edit_classes,), dtype=torch.float32)

    latest_name = f"cyclesheaf_v3_{preset}_stage{stage}_latest.pt"
    best_name = f"cyclesheaf_v3_{preset}_stage{stage}_best.pt"
    resume_ckpt = ckpt_dir / latest_name
    if is_main and (not resume_ckpt.exists()) and hf_repo:
        pulled = _download_ckpt_from_hf(hf_repo, latest_name, resume_ckpt)
        if pulled is not None:
            resume_ckpt = pulled
    if ddp_active:
        dist.barrier()

    start_step = 0
    best_mrr = -1.0
    best_gen_score = -1.0
    lr_base_step = 0
    need_clean_eht_reset = False
    resumed_ckpt: Optional[Dict[str, Any]] = None
    if resume_ckpt.exists():
        resumed_ckpt = torch.load(resume_ckpt, map_location=dev)
        model.load_state_dict(resumed_ckpt["model_state"], strict=False)
        if "edit_counts" in resumed_ckpt:
            edit_counts = resumed_ckpt["edit_counts"].float().cpu()
        start_step = min(max_steps, max(0, int(resumed_ckpt.get("step", 0))))
        if "best_mrr" in resumed_ckpt and resumed_ckpt["best_mrr"] is not None:
            best_mrr = float(resumed_ckpt["best_mrr"])
        if "best_gen_score" in resumed_ckpt and resumed_ckpt["best_gen_score"] is not None:
            best_gen_score = float(resumed_ckpt["best_gen_score"])
        elif best_mrr >= 0.0:
            best_gen_score = best_mrr
        if int(resumed_ckpt.get("eval_m_cand", 32)) != 256:
            best_gen_score = -1.0
            best_mrr = -1.0
        if not bool(resumed_ckpt.get("clean_eht_v2", False)):
            need_clean_eht_reset = True
            lr_base_step = start_step
            best_gen_score = -1.0
            best_mrr = -1.0
            with torch.no_grad():
                model.mol_enc.atom_in[0].weight[:, 14:16].zero_()
        else:
            lr_base_step = int(resumed_ckpt.get("lr_base_step", 0))
        if is_main:
            print(f"[Stage {stage}] Resumed from {resume_ckpt} (step={start_step}, best_gen_score={best_gen_score:.4f}, clean_eht_v2={not need_clean_eht_reset}, lr_base_step={lr_base_step})", flush=True)
    elif stage in (3, 4):
        def _resolve_ckpt(name: str) -> Path:
            p = ckpt_dir / name
            if is_main and (not p.exists()) and hf_repo:
                pulled = _download_ckpt_from_hf(hf_repo, name, p)
                if pulled is not None:
                    p = pulled
            return p

        if stage == 3:
            primary_name = f"cyclesheaf_v3_{preset}_stage2_best.pt"
            secondary_name = f"cyclesheaf_v3_{preset}_stage2_latest.pt"
            fallback_name = None
        else:
            primary_name = f"cyclesheaf_v3_{preset}_stage3_best.pt"
            secondary_name = f"cyclesheaf_v3_{preset}_stage3_swa.pt"
            fallback_name = f"cyclesheaf_v3_{preset}_stage3_latest.pt"

        p_a = _resolve_ckpt(primary_name)
        p_b = _resolve_ckpt(secondary_name)
        p_fb = _resolve_ckpt(fallback_name) if fallback_name else None
        if is_main and (not hard_bank_path.exists()) and hf_repo:
            _download_ckpt_from_hf(hf_repo, hard_bank_path.name, hard_bank_path)
        if ddp_active:
            dist.barrier()

        if not p_b.exists() and p_fb is not None and p_fb.exists():
            p_b = p_fb
        elif not p_a.exists() and p_fb is not None and p_fb.exists():
            p_a = p_fb

        if p_a.exists() and p_b.exists() and p_a != p_b:
            ckpt_a = torch.load(p_a, map_location="cpu", weights_only=False)
            ckpt_b = torch.load(p_b, map_location="cpu", weights_only=False)
            wa_key = "ema_state" if (ckpt_a.get("ema_state") is not None) else "model_state"
            wb_key = "ema_state" if (ckpt_b.get("ema_state") is not None) else "model_state"
            sd_a, sd_b = ckpt_a[wa_key], ckpt_b[wb_key]
            soup: Dict[str, torch.Tensor] = {}
            for k_s, v_a in sd_a.items():
                if k_s in sd_b and sd_b[k_s].shape == v_a.shape and v_a.is_floating_point():
                    soup[k_s] = 0.5 * v_a.float() + 0.5 * sd_b[k_s].float()
                else:
                    soup[k_s] = v_a
            for k_b, v_b in sd_b.items():
                if k_b not in soup:
                    soup[k_b] = v_b
            model.load_state_dict(soup, strict=False)
            if "edit_counts" in ckpt_b:
                edit_counts = ckpt_b["edit_counts"].float().cpu()
            elif "edit_counts" in ckpt_a:
                edit_counts = ckpt_a["edit_counts"].float().cpu()
            del ckpt_a, ckpt_b, sd_a, sd_b, soup
            if is_main:
                print(f"[Stage {stage}] Warm-started from 50/50 Balanced Soup ({p_a.name} [{wa_key}] + {p_b.name} [{wb_key}])", flush=True)
        else:
            one_p = p_a if p_a.exists() else (p_b if p_b.exists() else p_fb)
            if one_p is not None and one_p.exists():
                ckpt = torch.load(one_p, map_location="cpu", weights_only=False)
                w_key = "ema_state" if (ckpt.get("ema_state") is not None) else "model_state"
                model.load_state_dict(ckpt[w_key], strict=False)
                if "edit_counts" in ckpt:
                    edit_counts = ckpt["edit_counts"].float().cpu()
                del ckpt
                if is_main:
                    print(f"[Stage {stage}] Warm-started ({w_key}) from single Stage-{stage - 1} ckpt {one_p}", flush=True)
    elif stage > 1:
        prev_best_name = f"cyclesheaf_v3_{preset}_stage{stage - 1}_best.pt"
        prev_lat_name = f"cyclesheaf_v3_{preset}_stage{stage - 1}_latest.pt"
        prev_ckpt = ckpt_dir / prev_lat_name
        if not prev_ckpt.exists():
            prev_ckpt = ckpt_dir / prev_best_name
        if is_main and (not prev_ckpt.exists()) and hf_repo:
            prev_ckpt = _download_ckpt_from_hf(hf_repo, prev_lat_name, ckpt_dir / prev_lat_name) or _download_ckpt_from_hf(hf_repo, prev_best_name, ckpt_dir / prev_best_name) or prev_ckpt
        if ddp_active:
            dist.barrier()
        if prev_ckpt is not None and Path(prev_ckpt).exists():
            ckpt = torch.load(prev_ckpt, map_location=dev, weights_only=False)
            w_key = "ema_state" if (ckpt.get("ema_state") is not None) else "model_state"
            model.load_state_dict(ckpt[w_key], strict=False)
            if "edit_counts" in ckpt:
                edit_counts = ckpt["edit_counts"].float().cpu()
            if is_main:
                print(f"[Stage {stage}] Warm-started ({w_key}) from {prev_ckpt}", flush=True)

    ema_model = copy.deepcopy(model).eval()
    if resumed_ckpt is not None and resumed_ckpt.get("ema_state") is not None:
        ema_model.load_state_dict(resumed_ckpt["ema_state"], strict=False)
        if need_clean_eht_reset:
            with torch.no_grad():
                ema_model.mol_enc.atom_in[0].weight[:, 14:16].zero_()
    ref_model = copy.deepcopy(model).eval() if stage in (3, 4) else None
    swa_model = AveragedModel(model) if stage in (3, 4) else None
    if resumed_ckpt is not None and swa_model is not None and resumed_ckpt.get("swa_state") is not None:
        swa_model.load_state_dict(resumed_ckpt["swa_state"], strict=False)
    if ddp_active:
        for mod_sync in (model, ema_model, ref_model, swa_model):
            if mod_sync is None:
                continue
            for p_sync in mod_sync.parameters():
                dist.broadcast(p_sync.data, src=0)
            for b_sync in mod_sync.buffers():
                dist.broadcast(b_sync.data, src=0)
    if use_ojasx:
        model.enable_ojasx(verbose=is_main)

    if is_main:
        cfg_path = ckpt_dir / f"model_config_{preset}.json"
        cfg_path.write_text(json.dumps({"preset": preset, **cfg.__dict__, "param_counts": model.count_params_by_pillar()}, indent=2))
        push_checkpoint_to_hf(cfg_path, repo_id=hf_repo, path_in_repo=cfg_path.name, commit_message=f"Config for {preset}")

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=0.01,
        betas=(0.9, 0.95),
        fused=(torch.cuda.is_available() and torch.device(dev).type == "cuda"),
    )
    amp_dt = get_best_amp_dtype(dev)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dt == torch.float16 and torch.device(dev).type == "cuda"))

    lr_horizon = max(1, max_steps - lr_base_step)
    lr_floor = 0.10 if stage == 4 else (0.08 if stage == 3 else 0.05)

    def lr_fn(s: int) -> float:
        w = min(500, max(10, lr_horizon // 10)) if stage == 4 else min(200, max(10, lr_horizon // 10))
        if s < w:
            return float(s + 1) / float(w)
        prog = float(s - w) / float(max(1, lr_horizon - w))
        return max(lr_floor, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    if resumed_ckpt is not None and not need_clean_eht_reset:
        if resumed_ckpt.get("opt_state") is not None:
            try:
                opt.load_state_dict(resumed_ckpt["opt_state"])
            except Exception:
                pass
        if resumed_ckpt.get("sched_state") is not None:
            try:
                sched.load_state_dict(resumed_ckpt["sched_state"])
            except Exception:
                pass
    resumed_ctrl_state = resumed_ckpt.get("ctrl_state") if (resumed_ckpt is not None and not need_clean_eht_reset) else None
    del resumed_ckpt

    edit_weights = compute_power_law_edit_weights(edit_counts, alpha=0.35)
    if need_clean_eht_reset:
        hard_bank = {}
        if is_main:
            try:
                if hard_bank_path.exists():
                    hard_bank_path.unlink()
            except Exception:
                pass
            print(
                f"[Clean EHT-v2 Migration] Zeroed atom_in[:, 14:16], wiped EHT-era opt/sched/ctrl/hard_bank, "
                f"fresh cosine LR horizon={lr_horizon} from step={start_step}",
                flush=True,
            )
    else:
        if is_main and (not hard_bank_path.exists()) and hf_repo:
            _download_ckpt_from_hf(hf_repo, hard_bank_path.name, hard_bank_path)
        if ddp_active:
            dist.barrier()
        hb_maxlen = 4 if stage == 4 else 12
        hard_bank = {k: deque(v, maxlen=hb_maxlen) for k, v in load_hard_negative_bank(hard_bank_path).items()}
    ctrl = AdaptiveMistakeController(resumed_ctrl_state, stage=stage)
    if is_main:
        save_curriculum_state(curriculum_path, ctrl.state_dict())
    if ddp_active:
        dist.barrier()
    history_path = ckpt_dir / f"training_history_{preset}.jsonl"

    def _append_history(entry: Dict[str, Any]) -> None:
        try:
            with history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, default=str) + "\n")
        except Exception:
            pass

    # Pre-cache eval-only catalogs lazily on first eval (separate from training catalogs)
    eval_mol_cat: Optional[MolCatalog] = None
    eval_arena_cat: Optional[ArenaCatalog] = None
    last_eval: Dict[str, Any] = {}
    t0 = time.perf_counter()
    last_loss = 0.0
    accum = max(1, int(grad_accum))
    end_step = max_steps if stop_step is None else min(max_steps, max(start_step, int(stop_step)))

    if stage in (3, 4) and start_step == 0 and is_main and sources["eval_mirrors"]:
        if eval_mol_cat is None and sources["perturb_mols"]:
            eval_mol_cat = MolCatalog(sources["perturb_mols"], val_fold=None, include_val_fold=True)
        if eval_arena_cat is None and sources["arenas"]:
            eval_arena_cat = ArenaCatalog(sources["arenas"], val_fold=None, max_twins=128)
        last_eval = evaluate_dark_chem_400(
            ema_model, Path(data_dir), device=dev, val_fold=4,
            n_class_a=eval_samples, n_class_b=eval_samples, m_cand=256,
            max_peaks=s_max_peaks, max_a=s_max_a, max_e=s_max_e,
            use_ttt=False, eval_seed=20260 + stage * 100000,
            eval_mol_catalog=eval_mol_cat, eval_arena_catalog=eval_arena_cat,
        )
        ctrl_state = ctrl.update(last_eval)
        save_curriculum_state(curriculum_path, ctrl_state)
        _append_history({
            "type": "eval",
            "ts": round(time.time(), 1),
            "stage": stage,
            "step": 0,
            "gen_score": last_eval.get("gen_score"),
            "ood_mrr": last_eval.get("ood_mrr"),
            "open_set_auroc": last_eval.get("open_set_auroc"),
            "ctrl": ctrl_state,
            "metrics": last_eval,
        })
        print(
            f"[Stage {stage} Step-0 Soup Baseline Eval] gen={last_eval.get('gen_score')} | "
            f"mrr25_zoom20={last_eval.get('mrr25_zoom20')} | open_set_auroc={last_eval.get('open_set_auroc')} | "
            f"classA={last_eval.get('classA')} | classB={last_eval.get('classB')}",
            flush=True,
        )
        best_mrr = max(best_mrr, float(last_eval.get("mean_mrr_ttt1", last_eval.get("mean_mrr_ttt0", -1.0))))
        best_gen_score = max(best_gen_score, float(last_eval.get("gen_score", -1.0)))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for step in range(start_step, end_step):
        opt.zero_grad(set_to_none=True)
        step_loss_acc = 0.0
        l_dict: Dict[str, torch.Tensor] = {}

        for micro in range(accum):
            b = None
            if real_iter is not None:
                try:
                    b = next(real_iter)
                except StopIteration:
                    real_iter = stream.iter_batches(batch_size=batch_size, device=dev)
                    b = next(real_iter, None)
            if b is None:
                if not allow_synthetic:
                    raise RuntimeError("Real dataset exhausted unexpectedly without synthetic fallback.")
                b = make_synthetic_batch(
                    batch_size=batch_size, k_spec=3, n_peaks=s_max_peaks, m_cand=s_m_cand,
                    n_atoms=min(32, s_max_a), n_edges=min(40, s_max_e), device=dev, seed=1000 + step * accum + micro,
                )

            if stage == 3:
                b["spec"] = apply_stress_regularization(
                    b["spec"], training=True, p_prec_blind=0.0, ppm_jitter=3.0, atom_counts=b.get("atom_counts")
                )
                b["spec_dst"] = b["spec"]
                b["spec_src"] = apply_stress_regularization(
                    b["spec_src"], training=True, p_prec_blind=0.0, ppm_jitter=3.0
                )
                b = randomize_batch_arena(b, min_m=min(20, s_m_cand), max_m=s_m_cand)
            elif stage == 4:
                b["spec"] = apply_stress_regularization(
                    b["spec"],
                    training=True,
                    ppm_jitter=5.0,
                    p_prec_blind=0.02,
                    p_iso_drop=0.15,
                    p_peak_drop=0.10,
                    p_noise_peak=0.10,
                    atom_counts=b.get("atom_counts"),
                )
                b["spec_dst"] = b["spec"]
                b["spec_src"] = apply_stress_regularization(
                    b["spec_src"],
                    training=True,
                    ppm_jitter=5.0,
                    p_prec_blind=0.02,
                    p_iso_drop=0.15,
                    p_peak_drop=0.10,
                    p_noise_peak=0.10,
                )
                b = randomize_batch_arena(b, min_m=min(20, s_m_cand), max_m=s_m_cand)
            else:
                b["spec"] = apply_stress_regularization(b["spec"], training=True, atom_counts=b.get("atom_counts"))
                b["spec_dst"] = b["spec"]
                b["spec_src"] = apply_stress_regularization(b["spec_src"], training=True)
                b = randomize_batch_arena(b, min_m=16, max_m=s_m_cand)

            # Online empirical edit frequency update -> live power-law weights (alpha=0.35)
            valid_ed = b["edit_id"][b["edit_id"] >= 0].detach().cpu()
            if valid_ed.numel() > 0:
                edit_counts += torch.bincount(valid_ed.clamp(0, cfg.n_edit_classes - 1), minlength=cfg.n_edit_classes).float()
                edit_weights = compute_power_law_edit_weights(edit_counts, alpha=0.35)

            lam_v = get_vrex_lambda(
                step,
                warmup_steps=min(300, max(1, max_steps // 4)),
                max_lam=0.60 if stage == 4 else (0.50 if stage == 3 else 2.0),
            )
            grpo_val_step = 0.0
            l_dict = compute_cyclesheaf_v3_step(
                model, ema_model, b, lam_vrex=lam_v, edit_weights=edit_weights,
                amp_dtype=amp_dt, pillar_weights=ctrl.weights,
                r1_weight=3.5 if stage in (3, 4) else 2.2,
                flow_scale=1.4 if stage == 4 else (0.5 if stage == 3 else 1.0),
                stage=stage,
            )
            if stage == 4 and ref_model is not None and ((step + 1) % 6 == 0):
                grpo_l = run_stage3_grpo_step(
                    model, ref_model, b, g_rollouts=8, kl_beta=0.06, o2_precomputed=l_dict["o2"]
                )
                grpo_val_step = float(grpo_l.detach())
                raw_loss = l_dict["total"] + 0.30 * grpo_l
            elif stage == 3 and ref_model is not None and ((step + 1) % 4 == 0):
                grpo_l = run_stage3_grpo_step(
                    model, ref_model, b, g_rollouts=8, kl_beta=0.05, o2_precomputed=l_dict["o2"]
                )
                grpo_val_step = float(grpo_l.detach())
                raw_loss = l_dict["total"] + 0.35 * grpo_l
            elif stage == 2 and (step - lr_base_step) >= 500 and (step + 1) % 6 == 0:
                grpo_l = run_stage3_grpo_step(
                    model, ema_model, b, g_rollouts=6, kl_beta=0.04,
                    o2_precomputed=l_dict["o2"], mistake_only=True,
                )
                grpo_val_step = float(grpo_l.detach())
                raw_loss = l_dict["total"] + 0.10 * grpo_l
            else:
                raw_loss = l_dict["total"]

            assert torch.isfinite(raw_loss), f"Non-finite loss at step={step} micro={micro}"
            step_loss_acc += float(raw_loss.item()) / float(accum)
            scaled = raw_loss / float(accum)
            if scaler.is_enabled():
                scaler.scale(scaled).backward()
            else:
                scaled.backward()

            # Online GPU Rank-1 hard-rival self-play mining -> persistent hard negative replay bank
            if "pos_ik" in b and "cand_iks" in b and "cand_vec" in l_dict:
                h_idx = mine_hard_arena_negatives(
                    l_dict["cand_vec"], b["cand_mask"], b["pos_idx"], top_k=4,
                    arena_scores=l_dict["o2"]["arena_scores"].detach(),
                ).detach().cpu().tolist()
                for bi_idx, p_ik in enumerate(b["pos_ik"]):
                    if not p_ik:
                        continue
                    row_iks = b["cand_iks"][bi_idx]
                    hb_cap = 4 if stage == 4 else 12
                    dq = hard_bank.setdefault(p_ik, deque(maxlen=hb_cap))
                    for s_i in h_idx[bi_idx]:
                        if 0 <= s_i < len(row_iks):
                            r_ik = row_iks[s_i]
                            if r_ik and r_ik != p_ik and r_ik not in dq:
                                dq.append(r_ik)

        if ddp_active:
            from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

            grads: List[torch.Tensor] = []
            for p_g in model.parameters():
                if not p_g.requires_grad:
                    continue
                if p_g.grad is None:
                    p_g.grad = torch.zeros_like(p_g.data)
                grads.append(p_g.grad)
            if grads:
                flat_g = _flatten_dense_tensors(grads).float()
                dist.all_reduce(flat_g, op=dist.ReduceOp.SUM)
                flat_g.div_(float(world_size))
                for dst_g, src_g in zip(grads, _unflatten_dense_tensors(flat_g, grads)):
                    dst_g.copy_(src_g.to(dst_g.dtype))

        if scaler.is_enabled():
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        sched.step()
        ema_decay = min(0.996, 0.98 + 0.016 * min(1.0, (step + 1) / 200.0))
        update_ema_model(model, ema_model, decay=ema_decay)
        if swa_model is not None and step >= int(0.70 * max_steps):
            swa_model.update_parameters(model)

        last_loss = step_loss_acc
        if is_main and ((step + 1) % 50 == 0 or step == end_step - 1):
            save_hard_negative_bank(hard_bank_path, hard_bank)

        if is_main and (step == start_step or (step + 1) % 50 == 0 or step == end_step - 1):
            dt = time.perf_counter() - t0
            sps = (step - start_step + 1) / max(1e-6, dt)
            vram_gb_cur = (
                round(torch.cuda.max_memory_allocated(torch.device(dev).index or 0) / (1024 ** 3), 2)
                if torch.cuda.is_available() and torch.device(dev).type == "cuda"
                else 0.0
            )
            cur_lr = float(opt.param_groups[0]["lr"])
            _append_history({
                "type": "train",
                "ts": round(time.time(), 1),
                "stage": stage,
                "step": step + 1,
                "max_steps": max_steps,
                "lr": round(cur_lr, 7),
                "total": round(last_loss, 4),
                "arena": round(float(l_dict["arena"].detach()), 4),
                "formula": round(float(l_dict["formula"].detach()), 4),
                "inv": round(float(l_dict["inv"].detach()), 4),
                "dform": round(float(l_dict["dform"].detach()), 4),
                "diff_s": round(float(l_dict["diff_s"].detach()), 4),
                "cleave": round(float(l_dict["cleave"].detach()), 4),
                "jepa": round(float(l_dict["jepa"].detach()), 4),
                "flow": round(float(l_dict["flow"].detach()), 4),
                "grpo": round(grpo_val_step, 4),
                "lam_vrex": round(lam_v, 3),
                "hard_bank": len(hard_bank),
                "vram_gb": vram_gb_cur,
                "step_s": round(sps, 3),
            })
            print(
                f"[Stage {stage}] step={step+1}/{max_steps} (eff_bs={batch_size * accum * world_size}) loss={last_loss:.4f} "
                f"(arena={float(l_dict['arena'].detach()):.3f}, jepa={float(l_dict['jepa'].detach()):.3f}, flow={float(l_dict['flow'].detach()):.3f}) "
                f"lam_vrex={lam_v:.2f} | hard_bank={len(hard_bank)} | {sps:.2f} step/s",
                flush=True,
            )

        wall_stop = False
        if max_wall_hours is not None and float(max_wall_hours) > 0.0:
            hit_wall = 1 if (time.perf_counter() - t0) >= float(max_wall_hours) * 3600.0 else 0
            if ddp_active:
                wt = torch.tensor([hit_wall], dtype=torch.int64, device=dev)
                dist.all_reduce(wt, op=dist.ReduceOp.MAX)
                hit_wall = int(wt.item())
            wall_stop = hit_wall > 0

        do_eval = (eval_every > 0 and ((step + 1) % eval_every == 0 or step == end_step - 1))
        if do_eval and sources["eval_mirrors"]:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if ddp_active:
                dist.barrier()
            if is_main:
                if eval_mol_cat is None and sources["perturb_mols"]:
                    eval_mol_cat = MolCatalog(sources["perturb_mols"], val_fold=None, include_val_fold=True)
                if eval_arena_cat is None and sources["arenas"]:
                    eval_arena_cat = ArenaCatalog(sources["arenas"], val_fold=None, max_twins=128)
                last_eval = evaluate_dark_chem_400(
                    ema_model, Path(data_dir), device=dev, val_fold=4,
                    n_class_a=eval_samples, n_class_b=eval_samples, m_cand=256,
                    max_peaks=s_max_peaks, max_a=s_max_a, max_e=s_max_e,
                    use_ttt=(stage not in (3, 4)),
                    eval_seed=20260 + stage * 100000 + step + 1,
                    eval_mol_catalog=eval_mol_cat, eval_arena_catalog=eval_arena_cat,
                )
                ctrl_state = ctrl.update(last_eval)
                save_curriculum_state(curriculum_path, ctrl_state)
                _append_history({
                    "type": "eval",
                    "ts": round(time.time(), 1),
                    "stage": stage,
                    "step": step + 1,
                    "gen_score": last_eval.get("gen_score"),
                    "ood_mrr": last_eval.get("ood_mrr"),
                    "ttt_gain": last_eval.get("ttt_gain"),
                    "ctrl": ctrl_state,
                    "metrics": last_eval,
                })
                print(f"[Stage {stage} Eval @ step={step+1}] gen={last_eval.get('gen_score')} | classA={last_eval.get('classA')} | classB={last_eval.get('classB')} | ctrl={ctrl_state}", flush=True)
                cur_mrr = float(last_eval.get("mean_mrr_ttt1", last_eval.get("mean_mrr_ttt0", -1.0)))
                cur_gen = float(last_eval.get("gen_score", cur_mrr))
                if cur_mrr > best_mrr:
                    best_mrr = cur_mrr
                if cur_gen > best_gen_score:
                    best_gen_score = cur_gen
                    best_p = ckpt_dir / best_name
                    torch.save(
                        {
                            "step": step + 1, "stage": stage, "preset": preset, "eval_m_cand": 256,
                            "clean_eht_v2": True, "lr_base_step": lr_base_step,
                            "best_mrr": best_mrr, "best_gen_score": best_gen_score,
                            "eval_metrics": last_eval, "ctrl_state": ctrl_state, "model_state": model.state_dict(),
                            "ema_state": ema_model.state_dict(),
                            "swa_state": swa_model.state_dict() if swa_model is not None else None,
                            "edit_counts": edit_counts, "cfg": cfg.__dict__,
                        },
                        best_p,
                    )
                    if ckpt_vol is not None and commit_modal:
                        ckpt_vol.commit()
                    push_checkpoint_to_hf(
                        best_p, repo_id=hf_repo, path_in_repo=best_name,
                        metrics={"step": step + 1, "stage": stage, "preset": preset, **last_eval},
                        commit_message=f"Best Stage {stage} ({preset}) gen={best_gen_score:.4f} MRR={best_mrr:.4f} @ step {step+1}",
                    )
            if ddp_active:
                dist.barrier()
                ctrl = AdaptiveMistakeController(load_curriculum_state(curriculum_path), stage=stage)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if wall_stop or (save_every > 0 and ((step + 1) % save_every == 0 or step == end_step - 1)):
            if ddp_active:
                dist.barrier()
            if is_main:
                ckpt_p = ckpt_dir / latest_name
                torch.save(
                    {
                        "step": step + 1, "stage": stage, "preset": preset, "eval_m_cand": 256,
                        "clean_eht_v2": True, "lr_base_step": lr_base_step,
                        "loss": last_loss, "best_mrr": best_mrr, "best_gen_score": best_gen_score,
                        "eval_metrics": last_eval, "ctrl_state": ctrl.state_dict(), "model_state": model.state_dict(),
                        "ema_state": ema_model.state_dict(),
                        "opt_state": opt.state_dict(),
                        "sched_state": sched.state_dict(),
                        "swa_state": swa_model.state_dict() if swa_model is not None else None,
                        "edit_counts": edit_counts, "cfg": cfg.__dict__,
                    },
                    ckpt_p,
                )
                if ckpt_vol is not None and commit_modal:
                    ckpt_vol.commit()
                push_checkpoint_to_hf(
                    ckpt_p, repo_id=hf_repo, path_in_repo=latest_name,
                    metrics={"step": step + 1, "stage": stage, "preset": preset, "final_loss": round(last_loss, 4), "eval": last_eval},
                    commit_message=f"Latest Stage {stage} ({preset}) step {step+1}",
                )
                if swa_model is not None and (step >= int(0.70 * max_steps) or step == end_step - 1):
                    swa_name = f"cyclesheaf_v3_{preset}_stage{stage}_swa.pt"
                    swa_p = ckpt_dir / swa_name
                    torch.save(
                        {
                            "step": step + 1, "stage": stage, "preset": preset, "eval_m_cand": 256,
                            "clean_eht_v2": True, "lr_base_step": lr_base_step,
                            "best_mrr": best_mrr, "best_gen_score": best_gen_score,
                            "eval_metrics": last_eval,
                            "model_state": swa_model.module.state_dict(),
                            "ema_state": swa_model.module.state_dict(),
                            "swa_state": swa_model.state_dict(),
                            "edit_counts": edit_counts, "cfg": cfg.__dict__,
                        },
                        swa_p,
                    )
                    if ckpt_vol is not None and commit_modal:
                        ckpt_vol.commit()
                    push_checkpoint_to_hf(
                        swa_p, repo_id=hf_repo, path_in_repo=swa_name,
                        metrics={"step": step + 1, "stage": stage, "preset": preset, "eval": last_eval},
                        commit_message=f"SWA Stage {stage} ({preset}) step {step+1}",
                    )
                if history_path.exists():
                    push_checkpoint_to_hf(
                        history_path, repo_id=hf_repo, path_in_repo=history_path.name,
                        commit_message=f"Telemetry history Stage {stage} step {step+1}",
                    )
                if hard_bank_path.exists() and hf_repo:
                    push_checkpoint_to_hf(
                        hard_bank_path, repo_id=hf_repo, path_in_repo=hard_bank_path.name,
                        commit_message=f"Hard neg bank Stage {stage} step {step+1}",
                    )
            if ddp_active:
                dist.barrier()
        if wall_stop:
            if is_main:
                print(f"[Wall-Time Stop] Reached max_wall_hours={max_wall_hours}; cleanly saved step={step + 1} to HF.", flush=True)
            end_step = step + 1
            break

    return {
        "stage": stage,
        "preset": preset,
        "steps": end_step,
        "max_steps": max_steps,
        "eff_batch_size": batch_size * accum,
        "final_loss": round(last_loss, 4),
        "best_mrr": round(best_mrr, 4) if best_mrr >= 0 else None,
        "best_gen_score": round(best_gen_score, 4) if best_gen_score >= 0 else None,
        "eval_metrics": last_eval,
        "hf_repo": hf_repo,
    }


@(app.function(
    cpu=8,
    memory=16384,
    image=modal_image,
    volumes={"/data": data_vol},
    secrets=[hf_secret] if hf_secret is not None else [],
    timeout=1800,
) if app is not None else _modal_fn())
def sync_hf_dataset_cpu(
    hf_dataset: str = DEFAULT_HF_DATASET,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Zero-GPU CPU worker: pulls `itz-mohana/perturbms-25m` into `/data/final` and builds
    the fast compact MolCatalog cache so L4 GPU jobs burn ZERO GPU credits on data setup.
    """
    sys.path.insert(0, "/root")
    t0 = time.perf_counter()
    data_root = Path("/data")
    downloaded = ensure_hf_dataset_downloaded(
        data_root, hf_dataset_repo=hf_dataset, commit_modal=True, force=force
    )
    cache_p = build_fast_mol_catalog_cache(data_root / "final", val_fold=4)
    if data_vol is not None:
        data_vol.commit()
    src = _find_parquet_sources(data_root, val_fold=4)
    counts = {k: len(v) for k, v in src.items()}
    print(f"[CPU Sync Done in {time.perf_counter() - t0:.1f}s] downloaded={downloaded} | cache={cache_p} | counts={counts}", flush=True)
    return {
        "downloaded": downloaded,
        "fast_cache": str(cache_p) if cache_p else None,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "sources": counts,
    }


@(app.function(
    cpu=6,
    memory=24576,
    image=modal_image,
    volumes={"/data": data_vol},
    timeout=600,
) if app is not None else _modal_fn())
def bench_dataloader_cpu(batch_size: int = 8, num_workers: int = 2, n_batches: int = 6) -> Dict[str, Any]:
    """Zero-GPU CPU benchmark: builds spec_shard_index, stages to /tmp NVMe, and times spawned DataLoader."""
    import shutil

    sys.path.insert(0, "/root")
    tmp_free_gb = shutil.disk_usage("/tmp").free / 1e9
    shm_free_mb = shutil.disk_usage("/dev/shm").free / 1e6 if Path("/dev/shm").exists() else -1.0
    vol_root = Path("/data/final") if Path("/data/final").exists() else Path("/data")
    build_fast_mol_catalog_cache(vol_root, val_fold=4)
    if data_vol is not None:
        data_vol.commit()
    data_root = stage_to_local_nvme(vol_root)
    print(f"=== [CPU I/O Bench] root={data_root} | /tmp free={tmp_free_gb:.1f} GB | /dev/shm free={shm_free_mb:.1f} MB | nw={num_workers} ===", flush=True)

    t0 = time.perf_counter()
    s1 = PerturbMSBatchStream(data_root, stage=1, val_fold=4, k_spec=3, max_peaks=64, m_cand=12, num_workers=num_workers)
    it = s1.iter_batches(batch_size=batch_size, device="cpu")
    b0 = next(it)
    first_s = time.perf_counter() - t0
    print(f"[CPU Bench] Stage-1 batch 0 in {first_s:.2f}s | A={b0['cand_mols']['atom_feat'].shape[2]} E={b0['cand_mols']['bond_feat'].shape[2]}", flush=True)

    t_loop = time.perf_counter()
    for _ in range(n_batches):
        _ = next(it)
    sub_s = time.perf_counter() - t_loop
    print(f"[CPU Bench] {n_batches} steady-state batches in {sub_s:.2f}s ({n_batches / max(1e-6, sub_s):.2f} batch/s)", flush=True)
    it.close()
    del it, s1, b0
    gc.collect()

    t_s2 = time.perf_counter()
    s2 = PerturbMSBatchStream(data_root, stage=2, val_fold=4, k_spec=3, max_peaks=64, m_cand=12, num_workers=num_workers)
    s2_it = s2.iter_batches(batch_size=batch_size, device="cpu")
    _ = next(s2_it)
    s2_first_s = time.perf_counter() - t_s2
    s2_it.close()
    del s2_it, s2
    gc.collect()
    print(f"[CPU Bench] Stage-2 batch 0 in {s2_first_s:.2f}s", flush=True)
    return {
        "tmp_free_gb": round(tmp_free_gb, 1),
        "shm_free_mb": round(shm_free_mb, 1),
        "s1_first_batch_s": round(first_s, 2),
        "steady_batches_per_sec": round(n_batches / max(1e-6, sub_s), 2),
        "s2_first_batch_s": round(s2_first_s, 2),
    }


@(app.function(
    gpu="L4",
    cpu=6,
    memory=24576,
    image=modal_image,
    volumes={"/data": data_vol, "/checkpoints": ckpt_vol},
    secrets=[hf_secret] if hf_secret is not None else [],
    timeout=900,
) if app is not None else _modal_fn())
def load_test_l4(
    batch_size: int = 16,
    grad_accum: int = 2,
    steps: int = 4,
    preset: str = "deep",
    num_workers: int = 2,
    eval_samples: int = 200,
) -> Dict[str, Any]:
    """
    Complete NVIDIA L4 Readiness & 400-Molecule Dark-Chemistry Load Test (NO synthetic fallback):
      1) Verifies NVIDIA L4 GPU, TF32/bf16, RDKit, and HF Hub secret auth
      2) Verifies `/data/final` PerturbMS-25M shard counts & NVMe stage-in
      3) Benchmarks Stage-1 & Stage-2 12-shard DataLoader streaming (`bs=16`, `max_peaks=64`, `m_cand=16`)
      4) Runs CycleSheaf-MS v3 `deep` (91.62M) timed steps (bf16 + fused AdamW), measuring throughput & VRAM
      5) Verifies Stage-3 GRPO step & full 400-molecule (`200` Class A + `200` Class B, `m_cand=32`) evaluation
    """
    sys.path.insert(0, "/root")
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"=== [L4 Load Test] GPU={gpu_name} ({vram_gb:.2f} GB) | CUDA={torch.version.cuda} | bf16={get_best_amp_dtype(dev)} ===", flush=True)

    # 1. Model self-test
    proc = subprocess.run([sys.executable, "/root/models/cyclesheaf_ms_v3.py"], capture_output=True, text=True, check=True)
    print(proc.stdout.strip(), flush=True)

    # 2. Verify dataset mounted cleanly & stage to local NVMe for fast multi-worker I/O
    vol_root = Path("/data/final") if Path("/data/final").exists() else Path("/data")
    data_root = stage_to_local_nvme(vol_root)
    build_fast_mol_catalog_cache(data_root, val_fold=4)
    src = _find_parquet_sources(data_root, val_fold=4)
    counts = {k: len(v) for k, v in src.items()}
    print(f"[L4 Load Test] Dataset root={data_root} | Sources={counts}", flush=True)
    assert counts["perturb_trans"] >= 100 and counts["perturb_mols"] >= 20 and counts["perturb_specs"] >= 56, f"Missing PerturbMS-25M shards: {counts}"

    # 3. Real stream timing (Stage 1 & Stage 2)
    t_s1 = time.perf_counter()
    s1_stream = PerturbMSBatchStream(data_root, stage=1, val_fold=4, k_spec=3, max_peaks=64, m_cand=20, num_workers=num_workers)
    s1_it = s1_stream.iter_batches(batch_size=batch_size, device=dev)
    b_s1 = next(s1_it)
    s1_first_s = time.perf_counter() - t_s1
    print(
        f"[L4 Load Test] Stage-1 1st batch in {s1_first_s:.2f}s | A={b_s1['cand_mols']['atom_feat'].shape[2]} E={b_s1['cand_mols']['bond_feat'].shape[2]}",
        flush=True,
    )

    t_s2 = time.perf_counter()
    s2_stream = PerturbMSBatchStream(data_root, stage=2, val_fold=4, k_spec=3, max_peaks=64, m_cand=20, num_workers=1)
    s2_it = s2_stream.iter_batches(batch_size=batch_size, device=dev)
    b_s2 = next(s2_it)
    s2_first_s = time.perf_counter() - t_s2
    print(f"[L4 Load Test] Stage-2 1st batch in {s2_first_s:.2f}s | sim_w={[round(float(x), 3) for x in b_s2['sim_weight'][:4]]}", flush=True)
    s2_it.close()
    del s2_it, s2_stream, b_s2
    gc.collect()

    # 4. Real timed CycleSheafMSv3(preset) training steps with fused AdamW + bf16 + TF32
    cfg = CycleSheafV3Config.from_preset(preset)
    model = CycleSheafMSv3(cfg).to(dev)
    ema_model = copy.deepcopy(model).eval()
    ref_model = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01, betas=(0.9, 0.95), fused=True)
    edit_weights = compute_power_law_edit_weights(torch.ones((cfg.n_edit_classes,), dtype=torch.float32), alpha=0.35)
    amp_dt = get_best_amp_dtype(dev)

    # Warmup 2 steps
    for w_i in range(2):
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            try:
                bw = next(s1_it)
            except StopIteration:
                s1_it = s1_stream.iter_batches(batch_size=batch_size, device=dev)
                bw = next(s1_it)
            bw["spec"] = apply_stress_regularization(bw["spec"], training=True, atom_counts=bw.get("atom_counts"))
            bw["spec_dst"] = bw["spec"]
            bw["spec_src"] = apply_stress_regularization(bw["spec_src"], training=True)
            bw = randomize_batch_arena(bw, min_m=16, max_m=20)
            ld = compute_cyclesheaf_v3_step(model, ema_model, bw, lam_vrex=0.5, edit_weights=edit_weights, amp_dtype=amp_dt)
            (ld["total"] / float(grad_accum)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        update_ema_model(model, ema_model, decay=0.98)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t_run = time.perf_counter()
    losses: List[float] = []
    last_b = b_s1
    for step_i in range(steps):
        opt.zero_grad(set_to_none=True)
        acc_loss = 0.0
        for _ in range(grad_accum):
            try:
                b = next(s1_it)
            except StopIteration:
                s1_it = s1_stream.iter_batches(batch_size=batch_size, device=dev)
                b = next(s1_it)
            b["spec"] = apply_stress_regularization(b["spec"], training=True, atom_counts=b.get("atom_counts"))
            b["spec_dst"] = b["spec"]
            b["spec_src"] = apply_stress_regularization(b["spec_src"], training=True)
            b = randomize_batch_arena(b, min_m=16, max_m=20)
            ld = compute_cyclesheaf_v3_step(model, ema_model, b, lam_vrex=1.0, edit_weights=edit_weights, amp_dtype=amp_dt)
            assert torch.isfinite(ld["total"]), f"Non-finite loss at step={step_i}"
            (ld["total"] / float(grad_accum)).backward()
            acc_loss += float(ld["total"].detach()) / float(grad_accum)
            last_b = b
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        update_ema_model(model, ema_model, decay=0.985)
        losses.append(round(acc_loss, 4))
    torch.cuda.synchronize()
    dt_train = time.perf_counter() - t_run
    peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    peak_res_gb = torch.cuda.max_memory_reserved() / (1024 ** 3)

    # 5. Stage-2 mistake-only GRPO + Stage-3 GRPO check + full 400-molecule 2-class eval (m_cand=32) on L4
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=True):
        o2_s2 = model.forward_class2_arena(last_b["spec"], last_b["cand_mols"], last_b["cand_mask"])
    grpo_s2 = run_stage3_grpo_step(
        model, ema_model, last_b, g_rollouts=4, kl_beta=0.04, o2_precomputed=o2_s2, mistake_only=True
    )
    assert torch.isfinite(grpo_s2), f"Non-finite Stage-2 mistake GRPO loss: {grpo_s2}"
    grpo_s2.backward()

    opt.zero_grad(set_to_none=True)
    grpo_l = run_stage3_grpo_step(model, ref_model, last_b, g_rollouts=8, kl_beta=0.04)
    assert torch.isfinite(grpo_l), f"Non-finite GRPO loss: {grpo_l}"
    grpo_val = round(float(grpo_l.detach()), 4)
    grpo_l.backward()
    torch.cuda.synchronize()
    peak_alloc_gb = max(peak_alloc_gb, torch.cuda.max_memory_allocated() / (1024 ** 3))
    peak_res_gb = max(peak_res_gb, torch.cuda.max_memory_reserved() / (1024 ** 3))
    print(
        f"[L4 Train Bench] m_cand=20 bcca=4+4 | steps/s={steps/dt_train:.3f} | sec/step={dt_train/steps:.3f} | "
        f"peak_alloc={peak_alloc_gb:.2f}GB | peak_res={peak_res_gb:.2f}GB | grpo={grpo_val}",
        flush=True,
    )
    try:
        s1_it.close()
    except Exception:
        pass
    del s1_it, s1_stream

    t_eval0 = time.perf_counter()
    mirror_res = evaluate_dark_chem_400(
        ema_model, data_root, device=dev, val_fold=4,
        n_class_a=eval_samples, n_class_b=eval_samples, m_cand=256, eval_seed=2026,
    )
    eval_400_sec = time.perf_counter() - t_eval0

    # 6. Verify HF secret auth works inside Modal for checkpoint upload
    hf_user = None
    try:
        from huggingface_hub import HfApi
        hf_user = HfApi(token=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN") or None).whoami().get("name")
    except Exception as exc:
        hf_user = f"ERROR: {exc}"

    report = {
        "gpu": gpu_name,
        "vram_total_gb": round(vram_gb, 2),
        "preset": preset,
        "eff_batch_size": batch_size * grad_accum,
        "s1_first_batch_s": round(s1_first_s, 2),
        "s2_first_batch_s": round(s2_first_s, 2),
        "steps_per_sec": round(steps / dt_train, 3),
        "sec_per_opt_step": round(dt_train / steps, 3),
        "samples_per_sec": round((steps * batch_size * grad_accum) / dt_train, 2),
        "peak_alloc_gb": round(peak_alloc_gb, 2),
        "peak_reserved_gb": round(peak_res_gb, 2),
        "losses": losses,
        "grpo_loss": grpo_val,
        "grpo_s2_loss": round(float(grpo_s2.detach()), 4),
        "eval_400_sec": round(eval_400_sec, 2),
        "mirrors": mirror_res,
        "hf_auth_user": hf_user,
        "sources": counts,
    }
    print(f"\n=== [L4 Load Test Report] ===\n{json.dumps(report, indent=2)}", flush=True)
    return report


def build_autonomous_chain_legs(
    preset: str = "deep",
    batch_size: int = 16,
    grad_accum: int = 2,
    s1_steps: int = 3500,
    s2_steps: int = 35000,
    s3_steps: int = 20000,
    hf_repo: str = DEFAULT_HF_REPO,
    hf_dataset: str = DEFAULT_HF_DATASET,
) -> List[Dict[str, Any]]:
    """Build timeout-safe (<10h each) self-chaining legs covering Stage 1 -> Stage 2 (35k) -> Stage 3."""
    s2_leg1 = min(s2_steps, 10000)
    s2_leg2 = min(s2_steps, 20000)
    s2_leg3 = min(s2_steps, 27500)
    legs: List[Dict[str, Any]] = [
        {
            "stage": 1, "max_steps": s1_steps, "stop_step": s1_steps,
            "batch_size": batch_size, "grad_accum": grad_accum, "lr": 2e-4,
            "preset": preset, "save_every": 1000, "eval_every": 1750, "eval_samples": 200,
            "hf_repo": hf_repo, "hf_dataset": hf_dataset,
        },
        {
            "stage": 2, "max_steps": s2_steps, "stop_step": s2_leg1,
            "batch_size": batch_size, "grad_accum": grad_accum, "lr": 2e-4,
            "preset": preset, "save_every": 1500, "eval_every": 2500, "eval_samples": 200,
            "hf_repo": hf_repo, "hf_dataset": hf_dataset,
        },
    ]
    if s2_steps > s2_leg1:
        legs.append({
            "stage": 2, "max_steps": s2_steps, "stop_step": s2_leg2,
            "batch_size": batch_size, "grad_accum": grad_accum, "lr": 2e-4,
            "preset": preset, "save_every": 1500, "eval_every": 2500, "eval_samples": 200,
            "hf_repo": hf_repo, "hf_dataset": hf_dataset,
        })
    if s2_steps > s2_leg2:
        legs.append({
            "stage": 2, "max_steps": s2_steps, "stop_step": s2_leg3,
            "batch_size": batch_size, "grad_accum": grad_accum, "lr": 2e-4,
            "preset": preset, "save_every": 1500, "eval_every": 2500, "eval_samples": 200,
            "hf_repo": hf_repo, "hf_dataset": hf_dataset,
        })
    if s2_steps > s2_leg3:
        legs.append({
            "stage": 2, "max_steps": s2_steps, "stop_step": s2_steps,
            "batch_size": batch_size, "grad_accum": grad_accum, "lr": 2e-4,
            "preset": preset, "save_every": 1500, "eval_every": 2500, "eval_samples": 200,
            "hf_repo": hf_repo, "hf_dataset": hf_dataset,
        })
    legs.append({
        "stage": 3, "max_steps": s3_steps, "stop_step": s3_steps,
        "batch_size": batch_size, "grad_accum": grad_accum, "lr": 2.5e-5,
        "preset": preset, "save_every": 1500, "eval_every": 2500, "eval_samples": 200,
        "hf_repo": hf_repo, "hf_dataset": hf_dataset,
    })
    return legs


@(app.function(
    gpu="L4",
    cpu=6,
    memory=24576,
    image=modal_image,
    volumes={"/data": data_vol, "/checkpoints": ckpt_vol},
    secrets=[hf_secret] if hf_secret is not None else [],
    timeout=3600 * 14,
    retries=modal.Retries(max_retries=2, initial_delay=15.0) if modal is not None else None,
) if app is not None else _modal_fn())
def train_cyclesheaf_l4(
    stage: int = 1,
    max_steps: int = 2000,
    stop_step: Optional[int] = None,
    batch_size: int = 16,
    grad_accum: int = 2,
    lr: float = 2e-4,
    preset: str = "deep",
    num_workers: int = 2,
    use_ojasx: bool = False,
    save_every: int = 1500,
    eval_every: int = 2500,
    eval_samples: int = 200,
    hf_repo: str = DEFAULT_HF_REPO,
    hf_dataset: str = DEFAULT_HF_DATASET,
    allow_synthetic: bool = False,
    chain_legs: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Modal L4 (24 GB) Foundation Pretrainer saving to `/checkpoints`, HF Hub, and self-chaining next legs."""
    sys.path.insert(0, "/root")
    if ckpt_vol is not None:
        ckpt_vol.reload()
    vol_root = Path("/data/final") if Path("/data/final").exists() else Path("/data")
    data_root = stage_to_local_nvme(vol_root)
    build_fast_mol_catalog_cache(data_root, val_fold=4)
    ckpt_dir = Path("/checkpoints/apexms_deep")
    res = run_training_session(
        data_dir=data_root,
        ckpt_dir=ckpt_dir,
        stage=stage,
        max_steps=max_steps,
        stop_step=stop_step,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=lr,
        preset=preset,
        num_workers=num_workers,
        use_ojasx=use_ojasx,
        save_every=save_every,
        eval_every=eval_every,
        eval_samples=eval_samples,
        hf_repo=hf_repo,
        hf_dataset=hf_dataset,
        allow_synthetic=allow_synthetic,
        device="cuda",
        commit_modal=True,
    )
    if chain_legs and modal is not None:
        next_leg = dict(chain_legs[0])
        rem_legs = [dict(x) for x in chain_legs[1:]]
        fn = modal.Function.from_name("apexms-74m-cyclesheaf-v3", "train_cyclesheaf_l4")
        call = fn.spawn(**next_leg, chain_legs=rem_legs)
        hist_p = ckpt_dir / f"training_history_{preset}.jsonl"
        try:
            with hist_p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "type": "chain_spawn",
                    "ts": round(time.time(), 1),
                    "completed_stage": stage,
                    "completed_step": res.get("steps"),
                    "next_stage": next_leg.get("stage"),
                    "next_stop_step": next_leg.get("stop_step"),
                    "next_call_id": call.object_id,
                    "remaining_legs": len(rem_legs),
                }) + "\n")
            if ckpt_vol is not None:
                ckpt_vol.commit()
            if hist_p.exists() and hf_repo:
                push_checkpoint_to_hf(
                    hist_p, repo_id=hf_repo, path_in_repo=hist_p.name,
                    commit_message=f"Chain spawn Stage {next_leg.get('stage')} stop={next_leg.get('stop_step')}",
                )
        except Exception as exc:
            print(f"[Chain Spawn Telemetry Warning] {exc}", flush=True)
        res["next_call_id"] = call.object_id
        print(
            f"[Chain Spawn] Stage {stage} (step={res.get('steps')}) -> spawned Stage {next_leg.get('stage')} "
            f"(stop_step={next_leg.get('stop_step')}) | call_id={call.object_id} | rem={len(rem_legs)}",
            flush=True,
        )
    return res


@(app.function(
    cpu=2,
    memory=2048,
    image=modal_image,
    timeout=1800,
) if app is not None else _modal_fn())
def train_all_pipeline_cpu(
    preset: str = "deep",
    batch_size: int = 16,
    grad_accum: int = 2,
    s1_steps: int = 3500,
    s2_steps: int = 35000,
    s3_steps: int = 20000,
    hf_repo: str = DEFAULT_HF_REPO,
    hf_dataset: str = DEFAULT_HF_DATASET,
) -> Dict[str, Any]:
    """
    Zero-GPU CPU Launcher for autonomous >24h self-chaining 5-leg pretraining:
      1) Sync dataset + shard indices on CPU
      2) Spawn Leg 0 (Stage 1 -> Stage 2 [0..10k, 10k..20k, 20k..30k] -> Stage 3) on deployed `train_cyclesheaf_l4`
      3) Exit immediately (zero 24h orchestrator timeout, zero idle CPU billing).
    """
    sync_res = sync_hf_dataset_cpu.remote(hf_dataset=hf_dataset)
    print(f"[Launcher] Data Sync: {sync_res}", flush=True)

    legs = build_autonomous_chain_legs(
        preset=preset, batch_size=batch_size, grad_accum=grad_accum,
        s1_steps=s1_steps, s2_steps=s2_steps, s3_steps=s3_steps,
        hf_repo=hf_repo, hf_dataset=hf_dataset,
    )
    fn = modal.Function.from_name("apexms-74m-cyclesheaf-v3", "train_cyclesheaf_l4")
    call = fn.spawn(**legs[0], chain_legs=legs[1:])
    print(f"[Launcher] Spawned Leg 0 (Stage {legs[0]['stage']}, {len(legs)} total legs) -> call_id={call.object_id}", flush=True)
    return {"sync": sync_res, "root_call_id": call.object_id, "legs": len(legs), "schedule": legs}


@(app.local_entrypoint() if app is not None else _modal_fn())
def main(
    mode: str = "train",
    stage: int = 1,
    steps: int = 2000,
    stop_step: Optional[int] = None,
    batch_size: int = 16,
    grad_accum: int = 2,
    preset: str = "deep",
    lr: Optional[float] = None,
    num_workers: int = 2,
    save_every: int = 1500,
    eval_every: int = 2500,
    hf_repo: str = DEFAULT_HF_REPO,
    hf_dataset: str = DEFAULT_HF_DATASET,
    use_ojasx: bool = False,
    allow_synthetic: bool = False,
):
    """
    Usage:
      modal deploy training/train_cyclesheaf_v3_modal.py
      modal run training/train_cyclesheaf_v3_modal.py --mode sync-data
      modal run training/train_cyclesheaf_v3_modal.py --mode bench-io
      modal run training/train_cyclesheaf_v3_modal.py --mode load-test
      modal run training/train_cyclesheaf_v3_modal.py --mode train-all
      modal run --detach training/train_cyclesheaf_v3_modal.py --mode train --stage 2 --steps 30000 --preset deep
    """
    if mode == "sync-data":
        res = sync_hf_dataset_cpu.remote(hf_dataset=hf_dataset)
        print("\n=== CPU DATASET SYNC COMPLETE ===", res)
    elif mode == "bench-io":
        res = bench_dataloader_cpu.remote(batch_size=batch_size, num_workers=num_workers)
        print("\n=== CPU DATALOADER BENCH COMPLETE ===", res)
    elif mode == "load-test":
        res = load_test_l4.remote(
            batch_size=batch_size, grad_accum=grad_accum, steps=min(steps, 10) if steps != 2000 else 4,
            preset=preset, num_workers=num_workers,
        )
        print("\n=== FINAL MODAL L4 LOAD TEST REPORT ===")
        print(res)
    elif mode == "bench":
        res = smoke_and_bench_l4.remote(steps=steps, batch_size=batch_size)
        print("\n=== FINAL MODAL L4 REPORT ===")
        print(res)
    elif mode == "train-all":
        res = train_all_pipeline_cpu.remote(
            preset=preset, batch_size=batch_size, grad_accum=grad_accum,
            hf_repo=hf_repo, hf_dataset=hf_dataset,
        )
        print("\n=== FULL MULTI-STAGE PIPELINE COMPLETE ===", res)
    elif mode == "train":
        use_lr = float(lr) if lr is not None else (2.5e-5 if stage == 3 else 2e-4)
        res = train_cyclesheaf_l4.remote(
            stage=stage, max_steps=steps, stop_step=stop_step, batch_size=batch_size, grad_accum=grad_accum,
            lr=use_lr, preset=preset, num_workers=num_workers, use_ojasx=use_ojasx,
            save_every=save_every, eval_every=eval_every, hf_repo=hf_repo,
            hf_dataset=hf_dataset, allow_synthetic=allow_synthetic,
        )
        print("\n=== TRAINING COMPLETE ===", res)
    else:
        raise ValueError(f"Unknown mode={mode!r}; expected 'sync-data', 'bench-io', 'load-test', 'bench', 'train-all', or 'train'")
