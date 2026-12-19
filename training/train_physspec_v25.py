#!/usr/bin/env python3
"""Production 24M+ Pretraining & Multi-Phase Fine-Tuning Pipeline for PhysSpec-ED v2.5."""

from __future__ import annotations

import argparse
import copy
import math
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path("/content/chembioms_24m") if Path("/content/chembioms_24m").exists() else Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.physspec_ed_v25 import ELEM_MAX_COUNTS, PhysSpecEDv25
from training.data_v25 import (
    AuditedFold4Evaluator,
    BiosyntheticDeltaStream,
    GeMS24MStream,
    Supervised3TierStream,
)
from training.stage_b_upgrades import (
    build_stage_b_optimizer,
    compute_b2_polish_rank1_rank5_loss,
    compute_charge_invariance_loss,
    compute_rank1_colbert_loss,
    compute_stage_b_selection_score,
    update_b2_polish_4k_lrs,
    update_stage_b_lrs,
)


@torch.no_grad()
def apply_gems_physics_ssl_regime(
    batch: Dict[str, torch.Tensor],
    mass_bins: int = 2048,
    max_mz: float = 1300.0,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    B, K, N = batch["mz"].shape
    device = batch["mz"].device
    student = {k: v.clone() for k, v in batch.items()}
    teacher = {k: v.clone() for k, v in batch.items()}

    # Deterministic stratified regime assignment (zero CUDA stream syncs)
    if B >= 4:
        n0 = max(1, round(0.35 * B))
        n1 = max(1, round(0.25 * B))
        n2 = max(1, round(0.20 * B))
        n3 = max(1, B - n0 - n1 - n2)
        base_reg = torch.cat([
            torch.zeros(n0, dtype=torch.long, device=device),
            torch.ones(n1, dtype=torch.long, device=device),
            torch.full((n2,), 2, dtype=torch.long, device=device),
            torch.full((n3,), 3, dtype=torch.long, device=device),
        ])[:B]
        regime = base_reg[torch.randperm(B, device=device)]
    else:
        regime = torch.arange(B, device=device) % 4

    ppm_shift = (torch.randn(B, 1, 1, device=device) * 2.0) * 1e-6
    student["mz"] = student["mz"] * (1.0 + ppm_shift)
    student["prec_mz"] = student["prec_mz"] * (1.0 + ppm_shift.squeeze(-1))
    student["intens"] = (student["intens"] * torch.exp(torch.randn_like(student["intens"]) * 0.15)).clamp(0.0, 1.0)

    is_r0 = (regime == 0).view(B, 1, 1)
    mask_high = torch.rand(B, 1, 1, device=device) > 0.5
    prec_exp = batch["prec_mz"].unsqueeze(-1).clamp(min=100.0)
    in_band = torch.where(
        mask_high,
        (batch["mz"] >= 0.65 * prec_exp) & (batch["mz"] <= prec_exp),
        (batch["mz"] >= 50.0) & (batch["mz"] <= 0.35 * prec_exp),
    ) & batch["peak_mask"] & is_r0

    bin_idx = ((batch["mz"] / max_mz).clamp(0.0, 0.9999) * mass_bins).long()
    band_target = torch.zeros(B, mass_bins, device=device, dtype=torch.float32)
    band_target.scatter_add_(1, bin_idx.view(B, K * N), (batch["intens"].float() * in_band.float()).view(B, K * N))
    band_target = (band_target > 0.01).float()
    keep_safe = (student["peak_mask"].sum(dim=-1, keepdim=True) - in_band.sum(dim=-1, keepdim=True)) >= 2
    student["peak_mask"] = student["peak_mask"] & ~(in_band & keep_safe)

    is_r2 = regime == 2
    student["prec_mz"] = torch.where(is_r2.unsqueeze(-1), torch.zeros_like(student["prec_mz"]), student["prec_mz"])
    student["neutral_m0"] = torch.where(is_r2, torch.zeros_like(student["neutral_m0"]), student["neutral_m0"])

    is_r3 = (regime == 3).view(B, 1, 1)
    empty_slots = (~student["peak_mask"]) & is_r3 & (torch.rand(B, K, N, device=device) < 0.08)
    student["mz"] = torch.where(empty_slots, torch.rand(B, K, N, device=device) * (prec_exp * 0.95) + 40.0, student["mz"])
    student["intens"] = torch.where(empty_slots, torch.rand(B, K, N, device=device) * 0.15 + 0.01, student["intens"])
    student["peak_mask"] = student["peak_mask"] | empty_slots

    weak_drop = (teacher["intens"] < 0.15) & (torch.rand(B, K, N, device=device) < 0.15) & is_r3
    t_safe = (teacher["peak_mask"].sum(dim=-1, keepdim=True) - weak_drop.sum(dim=-1, keepdim=True)) >= 2
    teacher["peak_mask"] = teacher["peak_mask"] & ~(weak_drop & t_safe)

    targets = {
        "regime": regime,
        "band_target": band_target,
        "true_m0": batch["neutral_m0"].float(),
        "nl_rep_target": batch.get("nl_rep_flags", torch.zeros(B, 64, device=device)),
    }
    return student, teacher, targets


class MultiTaskPhysicsLoss(nn.Module):
    TASK_NAMES = [
        "ssl_band", "ssl_nl_rep", "ssl_blind_prec", "ssl_ema_distill",
        "sup_colbert", "sup_formula", "sup_bio_fp", "sup_delta_site",
    ]

    def __init__(self):
        super().__init__()
        self.log_vars = nn.ParameterDict({k: nn.Parameter(torch.zeros(())) for k in self.TASK_NAMES})

    def combine(self, loss_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        total = None
        for k, val in loss_dict.items():
            if k in self.log_vars:
                lv = self.log_vars[k].clamp(-2.0, 2.0)
                term = 0.5 * torch.exp(-lv) * val + 0.5 * lv
            else:
                term = val
            total = term if total is None else (total + term)
        return total


def get_wsd_lr(step: int, warmup_steps: int, stable_steps: int, decay_steps: int, peak_lr: float, min_lr: float = 1e-6) -> float:
    if step < warmup_steps:
        return peak_lr * (step + 1) / max(1, warmup_steps)
    if step < warmup_steps + stable_steps:
        return peak_lr
    prog = min(1.0, (step - warmup_steps - stable_steps) / max(1, decay_steps))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def build_optimizer(model: nn.Module, loss_balancer: nn.Module, peak_lr: float = 2.0e-4, wd: float = 0.05):
    decay, no_decay = [], []
    no_decay_keys = ("norm", "bias", "lam_logit", "edge_gamma", "logit_scale", "emb")
    for name, p in list(model.named_parameters()) + list(loss_balancer.named_parameters()):
        if not p.requires_grad:
            continue
        if p.ndim < 2 or any(k in name.lower() for k in no_decay_keys):
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=peak_lr, betas=(0.9, 0.95), eps=1e-8,
    )


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.999):
    torch._foreach_lerp_(list(ema_model.parameters()), list(model.parameters()), 1.0 - decay)


def compute_ssl_step(
    model: PhysSpecEDv25,
    ema_model: PhysSpecEDv25,
    gems_batch: Dict[str, torch.Tensor],
    amp_dtype: torch.dtype = torch.bfloat16,
):
    student_in, teacher_in, tgt = apply_gems_physics_ssl_regime(gems_batch, model.cfg.ssl_mass_bins)
    reg = tgt["regime"]
    r3_mask = reg == 3

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
        s_out = model.forward_ssl(student_in)
        with torch.no_grad():
            if r3_mask.any():
                teacher_r3 = {k: v[r3_mask] for k, v in teacher_in.items()}
                t_out_r3 = ema_model.forward_ssl(teacher_r3)
            else:
                t_out_r3 = None

    losses = {}
    if (reg == 0).any():
        losses["ssl_band"] = F.binary_cross_entropy_with_logits(s_out["band_logits"][reg == 0], tgt["band_target"][reg == 0])
    if (reg == 1).any():
        losses["ssl_nl_rep"] = F.binary_cross_entropy_with_logits(s_out["nl_rep_logits"][reg == 1], tgt["nl_rep_target"][reg == 1])
    if (reg == 2).any():
        true_m = tgt["true_m0"][reg == 2]
        true_vec = torch.stack([true_m / 1000.0, true_m - torch.round(true_m)], dim=-1)
        losses["ssl_blind_prec"] = F.huber_loss(s_out["blind_prec_pred"][reg == 2], true_vec, delta=0.05)
    if t_out_r3 is not None:
        s_e = s_out["ssl_emb"][r3_mask]
        t_e = t_out_r3["ssl_emb"].detach()
        sim = torch.matmul(s_e, t_e.T) / 0.1
        lbl = torch.arange(s_e.size(0), device=s_e.device)
        losses["ssl_ema_distill"] = 0.5 * F.cross_entropy(sim, lbl) + 0.5 * (1.0 - (s_e * t_e).sum(-1).mean())
    return losses


def compute_supervised_step(
    model: PhysSpecEDv25,
    spec_batch: Dict[str, torch.Tensor],
    cand_mols: Dict[str, torch.Tensor],
    sup_targets: Dict[str, torch.Tensor],
    amp_dtype: torch.dtype = torch.bfloat16,
    cooldown_np_boost: bool = False,
    run_charge_inv: bool = True,
    charge_inv_weight: float = 0.15,
    use_polish_r1r5_loss: bool = False,
    np_boost_mult: float = 2.5,
):
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
        out = model.forward_supervised(spec_batch, cand_mols)

    B = out["match"]["logits"].size(0)
    dev = out["match"]["logits"].device
    pw = sup_targets.get("phys_weight", torch.ones(B, device=dev)).float().to(dev)
    if cooldown_np_boost:
        is_tims = sup_targets.get("is_timstof_mol", torch.zeros(B, device=dev)).float().to(dev)
        is_np = sup_targets.get("is_np", torch.zeros(B, device=dev)).float().to(dev)
        pw = pw * (1.0 + (np_boost_mult - 1.0) * ((is_tims > 0.5) | (is_np > 0.5)).float())
    if use_polish_r1r5_loss:
        l_colbert = compute_b2_polish_rank1_rank5_loss(out["match"], pw)
    else:
        l_colbert = compute_rank1_colbert_loss(out["match"], pw)
    if run_charge_inv:
        l_charge = compute_charge_invariance_loss(model, spec_batch, amp_dtype=amp_dtype)
        if l_charge is not None:
            l_colbert = l_colbert + charge_inv_weight * l_charge

    f = out["formula"]
    true_atoms = sup_targets["atom_counts"].long()
    l_elem_ce = sum(F.cross_entropy(lg, true_atoms[:, i].clamp(0, ELEM_MAX_COUNTS[i])) for i, lg in enumerate(f["elem_logits"])) / 10.0
    l_mass = F.huber_loss(f["mass_err_da"], torch.zeros_like(f["mass_err_da"]), delta=0.05)
    l_formula = l_elem_ce + 0.25 * l_mass + 0.20 * f["rdbe_parity_loss"] + 1e-4 * f["formula_z_loss"]

    bio = out["bio"]
    fp_t = sup_targets["fp_bits"].float()
    fp_lg = bio["fp_logits"].float()
    pos_w = torch.full((fp_lg.size(-1),), 2.0, device=fp_lg.device, dtype=torch.float32)
    l_fp_bce = F.binary_cross_entropy_with_logits(fp_lg, fp_t, pos_weight=pos_w)
    fp_p = torch.sigmoid(fp_lg)
    inter = (fp_p * fp_t).sum(dim=-1)
    union = (fp_p + fp_t - fp_p * fp_t).sum(dim=-1).clamp(min=1e-4)
    l_tani = (1.0 - inter / union).mean()
    l_np = F.binary_cross_entropy_with_logits(bio["is_np_logit"], sup_targets["is_np"].float())
    l_nps = F.huber_loss(bio["np_likeness"], sup_targets["np_likeness"].float(), delta=0.5)
    return {"sup_colbert": l_colbert, "sup_formula": l_formula, "sup_bio_fp": l_fp_bce + 0.5 * l_tani + 0.15 * l_np + 0.10 * l_nps}


def compute_delta_step(
    model: PhysSpecEDv25,
    delta_batch: Dict[str, torch.Tensor],
    amp_dtype: torch.dtype = torch.bfloat16,
):
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
        enc_b = model.encode_spectra(delta_batch["spec_b"])
        atom_emb_a, _ = model.encode_molecules(delta_batch["mol_a"])
        B, K, N, D = enc_b["H_peaks"].shape
        site_logits = model.delta_localizer(
            enc_b["H_peaks"].view(B, K * N, D),
            delta_batch["spec_b"]["peak_mask"].view(B, K * N),
            delta_batch["is_shifted_b"].view(B, K * N),
            delta_batch["is_conserved_b"].view(B, K * N),
            delta_batch["delta_mass"],
            atom_emb_a,
            delta_batch["mol_a"]["atom_mask"],
        )
    if "target_atoms" in delta_batch:
        tgt = delta_batch["target_atoms"].float()
        loss = -(tgt * F.log_softmax(site_logits, dim=-1)).sum(dim=-1).mean()
    else:
        loss = F.cross_entropy(site_logits, delta_batch["true_site_idx"].long())
    return {"sup_delta_site": loss}


def run_smoke_test(preset: str = "sweetspot", use_ojasx: bool = False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SMOKE TEST] Building PhysSpecEDv25('{preset}') on {device}...", flush=True)
    model = PhysSpecEDv25.from_preset(preset).to(device)
    if use_ojasx:
        model.enable_ojasx()
    ema = copy.deepcopy(model).eval()
    balancer = MultiTaskPhysicsLoss().to(device)
    opt = build_optimizer(model, balancer, peak_lr=2.0e-4)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] Total trainable parameters: {n_params / 1e6:.2f} M (~{n_params * 2 / 1e9:.2f} GB fp16/bf16)", flush=True)

    B, K, N, C, A = 4, 4, 32, 8, 24
    spec_mask = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool, device=device)
    peak_mask = torch.zeros(B, K, N, dtype=torch.bool, device=device)
    for b in range(B):
        for k in range(b + 1):
            peak_mask[b, k, :18] = True

    spec = {
        "mz": torch.rand(B, K, N, dtype=torch.float64, device=device) * 900.0 + 50.0,
        "intens": torch.rand(B, K, N, device=device),
        "prec_mz": torch.tensor([[1144.1192, 0, 0, 0], [450.2, 450.2, 0, 0], [320.1, 318.1, 320.1, 0], [612.3] * 4], dtype=torch.float64, device=device),
        "neutral_m0": torch.tensor([1143.1119, 449.19, 319.09, 611.29], dtype=torch.float64, device=device),
        "adduct_id": torch.zeros(B, K, dtype=torch.long, device=device),
        "mode_id": torch.ones(B, K, dtype=torch.long, device=device),
        "inst_id": torch.zeros(B, K, dtype=torch.long, device=device),
        "ce_ev": torch.tensor([[20, 0, 0, 0], [20, 40, 0, 0], [10, 30, 60, 0], [15, 30, 45, 60]], dtype=torch.float32, device=device),
        "log_bpi": torch.full((B, K), 12.0, device=device),
        "is_stepped": torch.zeros(B, K, device=device),
        "peak_mask": peak_mask,
        "spec_mask": spec_mask,
        "nl_rep_flags": (torch.rand(B, 64, device=device) > 0.85).float(),
    }
    cand_mols = {
        "atom_type": torch.randint(1, 10, (B, C, A), device=device),
        "degree": torch.randint(1, 4, (B, C, A), device=device),
        "charge": torch.zeros(B, C, A, dtype=torch.long, device=device),
        "hyb": torch.randint(1, 4, (B, C, A), device=device),
        "ring_flag": torch.randint(0, 3, (B, C, A), device=device),
        "spd": torch.randint(0, 10, (B, C, A, A), device=device),
        "bond_type": torch.randint(0, 5, (B, C, A, A), device=device),
        "atom_mask": torch.ones(B, C, A, dtype=torch.bool, device=device),
    }
    cand_mols["atom_mask"][:, :, -4:] = False

    atom_counts = torch.tensor([
        [75, 146, 0, 6, 0, 0, 0, 0, 0, 0],
        [25, 30, 1, 7, 0, 0, 0, 0, 0, 0],
        [15, 10, 0, 6, 0, 0, 0, 0, 0, 0],
        [30, 42, 2, 11, 0, 0, 0, 0, 0, 0],
    ], device=device)
    sup_targets = {
        "atom_counts": atom_counts,
        "fp_bits": (torch.rand(B, model.cfg.fp_bits, device=device) > 0.9).float(),
        "is_np": torch.tensor([1.0, 1.0, 1.0, 0.0], device=device),
        "np_likeness": torch.tensor([1.8, 1.2, 2.1, -1.5], device=device),
    }
    delta_batch = {
        "spec_b": spec,
        "mol_a": {k: v[:, 0] for k, v in cand_mols.items()},
        "is_shifted_b": (torch.rand(B, K, N, device=device) > 0.7) & peak_mask,
        "is_conserved_b": (torch.rand(B, K, N, device=device) > 0.5) & peak_mask,
        "delta_mass": torch.tensor([14.01565, 15.99491, 162.05282, 42.01056], device=device),
        "true_site_idx": torch.randint(0, A - 4, (B,), device=device),
    }

    opt.zero_grad(set_to_none=True)
    losses = {}
    losses.update(compute_ssl_step(model, ema, spec))
    losses.update(compute_supervised_step(model, spec, cand_mols, sup_targets))
    losses.update(compute_delta_step(model, delta_batch))
    total_loss = balancer.combine(losses)
    assert torch.isfinite(total_loss), f"Non-finite loss: {losses}"
    total_loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    assert torch.isfinite(grad_norm), f"Non-finite grad norm: {grad_norm}"
    opt.step()
    update_ema(ema, model, decay=0.999)

    print("[PASS] All 4 SSL regimes + Bidirectional ColBERT + ExactFormulaPhysics (C75H146O6) + DeltaSiteLocalizerV25!", flush=True)
    print(f"[PASS] Total balanced loss = {total_loss.item():.4f} | Grad norm = {grad_norm.item():.4f} | Zero NaNs!", flush=True)


def _make_loader(ds, batch_size: int, num_workers: int, prefetch: int = 2) -> DataLoader:
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available(), drop_last=True)
    if num_workers > 0:
        kw["persistent_workers"] = True
        kw["prefetch_factor"] = prefetch
    return DataLoader(ds, **kw)


def train_full(args: argparse.Namespace) -> None:
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(torch.cuda.is_available() and amp_dtype == torch.float16))

    model = PhysSpecEDv25.from_preset(args.preset).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Device: {device} | preset={args.preset} ({n_params/1e6:.2f}M params) | amp_dtype={amp_dtype}", flush=True)
    if not args.no_ojasx:
        model.enable_ojasx()
    ema = copy.deepcopy(model).eval()
    balancer = MultiTaskPhysicsLoss().to(device)
    peak_b_lr = max(args.lr, 2.0e-4)
    opt = build_stage_b_optimizer(model, balancer, base_lr=peak_b_lr)

    start_step = 1
    best_score = -1.0
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_raw"])
        ema.load_state_dict(ckpt["model"])
        balancer.load_state_dict(ckpt["balancer"])
        opt.load_state_dict(ckpt["opt"])
        start_step = int(ckpt["step"]) + 1
        best_score = float(ckpt.get("best_score", -1.0))
        if args.purge_ema:
            ema.load_state_dict(model.state_dict())
            print(f"[StageB RESUME] Purged Step-0 noise from EMA (synced ema=model_raw at step {start_step-1})", flush=True)
        print(f"[RESUME] Resumed from {args.resume} at step {start_step} (best_score={best_score:.4f})", flush=True)

    gems_ds = GeMS24MStream(data_dir, max_k=1, max_shards=args.gems_shards)
    sup_ds = Supervised3TierStream(data_dir, max_shards=args.exp_shards)
    delta_ds = BiosyntheticDeltaStream(data_dir, sup_ds.mol_map, max_shards=args.exp_shards)
    evaluator = AuditedFold4Evaluator(data_dir)

    gems_loader = _make_loader(gems_ds, args.ssl_batch_size, 4 if args.gems_shards > 1 else 0, prefetch=4)
    sup_loader = _make_loader(sup_ds, args.batch_size, 2 if args.exp_shards > 1 else 0, prefetch=2)
    delta_loader = _make_loader(delta_ds, args.delta_batch_size, 2 if args.exp_shards > 1 else 0, prefetch=2)
    gems_iter = iter(gems_loader)
    sup_iter = iter(sup_loader)
    delta_iter = iter(delta_loader)

    total_steps = args.max_steps
    warmup = max(50, int(0.03 * total_steps))
    decay = max(100, int(0.20 * total_steps))
    stable = max(1, total_steps - warmup - decay)

    t0 = time.perf_counter()
    total_specs = 0
    model.train()
    for step in range(start_step, total_steps + 1):
        lr = get_wsd_lr(step - 1, warmup, stable, decay, args.lr)
        for pg in opt.param_groups:
            pg["lr"] = lr

        frac = step / total_steps
        if frac < 0.45:
            phase, sched = 1, ["ssl", "ssl", "ssl", "sup"]
        elif frac < 0.80:
            phase, sched = 2, ["ssl", "sup", "sup", "delta"]
        else:
            phase, sched = 3, ["sup", "sup", "sup", "delta"]
        if args.grad_accum != 4:
            sched = [sched[i % len(sched)] for i in range(args.grad_accum)]

        opt.zero_grad(set_to_none=True)
        step_losses: Dict[str, float] = {}
        step_counts: Dict[str, int] = {}
        total_loss_val = 0.0
        for branch in sched:
            if branch == "ssl":
                try:
                    gb = next(gems_iter)
                except StopIteration:
                    gems_iter = iter(gems_loader)
                    gb = next(gems_iter)
                gb = {k: v.to(device, non_blocking=True) for k, v in gb.items()}
                losses = compute_ssl_step(model, ema, gb, amp_dtype=amp_dtype)
                total_specs += gb["mz"].size(0)
            elif branch == "sup":
                try:
                    sb = next(sup_iter)
                except StopIteration:
                    sup_iter = iter(sup_loader)
                    sb = next(sup_iter)
                sb = {k: v.to(device, non_blocking=True) for k, v in sb.items()}
                spec_b = {k: sb[k] for k in ["mz", "intens", "prec_mz", "neutral_m0", "adduct_id", "mode_id", "ce_ev", "log_bpi", "inst_id", "is_stepped", "peak_mask", "spec_mask"]}
                cand_b = {k: sb[k] for k in ["atom_type", "degree", "charge", "hyb", "ring_flag", "spd", "bond_type", "atom_mask"]}
                tgt_b = {k: sb[k] for k in ["atom_counts", "fp_bits", "is_np", "np_likeness", "phys_weight", "is_timstof_mol"]}
                losses = compute_supervised_step(model, spec_b, cand_b, tgt_b, amp_dtype=amp_dtype, cooldown_np_boost=cd_boost)
                total_specs += int(sb["spec_mask"].sum().item())
            else:
                try:
                    db = next(delta_iter)
                except StopIteration:
                    delta_iter = iter(delta_loader)
                    db = next(delta_iter)
                db = {k: v.to(device, non_blocking=True) for k, v in db.items()}
                delta_b = {
                    "spec_b": {k: db[k] for k in ["mz", "intens", "prec_mz", "neutral_m0", "adduct_id", "mode_id", "ce_ev", "log_bpi", "inst_id", "is_stepped", "peak_mask", "spec_mask"]},
                    "mol_a": {k: db[k] for k in ["atom_type", "degree", "charge", "hyb", "ring_flag", "spd", "bond_type", "atom_mask"]},
                    "is_shifted_b": db["is_shifted_b"],
                    "is_conserved_b": db["is_conserved_b"],
                    "delta_mass": db["delta_mass"],
                    "target_atoms": db["target_atoms"],
                }
                losses = compute_delta_step(model, delta_b, amp_dtype=amp_dtype)
                total_specs += db["mz"].size(0)

            STAGE_B_WEIGHTS = {
                "sup_colbert": 1.00, "sup_formula": 0.40, "sup_bio_fp": 0.40, "sup_delta_site": 0.32,
                "ssl_band": 0.06, "ssl_nl_rep": 0.06, "ssl_blind_prec": 0.06, "ssl_ema_distill": 0.06,
            }
            micro_loss = sum(STAGE_B_WEIGHTS.get(k, 1.0) * v for k, v in losses.items()) / len(sched)
            if not torch.isfinite(micro_loss):
                continue
            scaler.scale(micro_loss).backward()
            total_loss_val += float(micro_loss.item())
            for k, v in losses.items():
                step_losses[k] = step_losses.get(k, 0.0) + float(v.item())
                step_counts[k] = step_counts.get(k, 0) + 1

        scaler.unscale_(opt)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        scaler.step(opt)
        scaler.update()
        update_ema(ema, model, decay=0.999)

        if step % args.log_every == 0 or step == start_step:
            dt = max(1e-6, time.perf_counter() - t0)
            vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
            sc = {k: round(v / max(1, step_counts.get(k, 1)), 4) for k, v in step_losses.items()}
            print(
                f"[step {step}/{total_steps} | P{phase}] lr={lr:.2e} | loss={total_loss_val:.4f} | gnorm={grad_norm:.2f} | "
                f"{total_specs/dt:.1f} spec/s | VRAM={vram_gb:.2f}GB | {sc}",
                flush=True,
            )

        if args.eval_every > 0 and (step % args.eval_every == 0 or step == total_steps):
            ev = evaluator.evaluate(ema, device, eval_limit=200, max_cands=256, amp_dtype=amp_dtype)
            c1 = ev.get("class1", {"r1": 0.0, "mrr25": 0.0})
            c2 = ev.get("class2", {"r1": 0.0, "mrr25": 0.0})
            rank1_score = 0.5 * (c1["r1"] + c2["r1"]) + 0.5 * (c1["mrr25"] + c2["mrr25"])
            print(f"[AUDITED FOLD-4 step {step}] score={rank1_score:.4f} | {ev}", flush=True)
            state = {
                "step": step,
                "best_score": max(best_score, rank1_score),
                "model": ema.state_dict(),
                "model_raw": model.state_dict(),
                "balancer": balancer.state_dict(),
                "opt": opt.state_dict(),
            }
            torch.save(state, save_dir / f"v25_{args.preset}_latest.pt")
            if rank1_score >= best_score:
                best_score = rank1_score
                torch.save({"step": step, "best_score": best_score, "model": ema.state_dict()}, save_dir / f"v25_{args.preset}_best.pt")
                print(f"[BEST] Saved {save_dir / f'v25_{args.preset}_best.pt'} (score={best_score:.4f})", flush=True)


_HF_UPLOAD_THREADS: List[threading.Thread] = []


def _bg_upload_hf(local_path: Path, repo_id: str) -> None:
    if not repo_id:
        return
    def _worker():
        try:
            from huggingface_hub import HfApi
            HfApi().upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=local_path.name,
                repo_id=repo_id,
                repo_type="model",
            )
            print(f"[HF SYNC] Uploaded {local_path.name} -> {repo_id}", flush=True)
        except Exception as exc:
            print(f"[HF SYNC WARN] Failed {local_path.name}: {exc}", flush=True)
    t = threading.Thread(target=_worker, daemon=False)
    t.start()
    _HF_UPLOAD_THREADS.append(t)


def flush_hf_uploads(timeout: float = 300.0) -> None:
    for t in list(_HF_UPLOAD_THREADS):
        if t.is_alive():
            t.join(timeout=timeout)


def train_stage_a_gems(args: argparse.Namespace) -> None:
    """Stage A: 1 complete full epoch across all 21.95M GeMS spectra (95 shards)."""
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(torch.cuda.is_available() and amp_dtype == torch.float16))

    model = PhysSpecEDv25.from_preset(args.preset).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[StageA] Device: {device} | preset={args.preset} ({n_params/1e6:.2f}M params) | amp_dtype={amp_dtype}", flush=True)
    if not args.no_ojasx:
        model.enable_ojasx()
    ema = copy.deepcopy(model).eval()
    balancer = MultiTaskPhysicsLoss().to(device)
    peak_b_lr = max(args.lr, 2.0e-4)
    opt = build_stage_b_optimizer(model, balancer, base_lr=peak_b_lr)

    start_step = 1
    total_specs = 0
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_raw"])
        ema.load_state_dict(ckpt["model"])
        balancer.load_state_dict(ckpt["balancer"])
        opt.load_state_dict(ckpt["opt"])
        start_step = int(ckpt["step"]) + 1
        total_specs = int(ckpt.get("total_specs", 0))
        print(f"[StageA RESUME] Resumed from {args.resume} at step {start_step} ({total_specs/1e6:.2f}M specs)", flush=True)

    gems_ds = GeMS24MStream(data_dir, max_k=1, max_shards=args.gems_shards)
    gems_loader = _make_loader(gems_ds, args.ssl_batch_size, 4 if args.gems_shards > 1 else 0, prefetch=4)
    gems_iter = iter(gems_loader)

    est_total_steps = max(100, 21_950_166 // max(1, args.ssl_batch_size * args.grad_accum))
    warmup = max(100, int(0.01 * est_total_steps))
    decay = max(200, int(0.05 * est_total_steps))
    stable = max(1, est_total_steps - warmup - decay)

    t0 = time.perf_counter()
    step = start_step - 1
    model.train()
    done = False
    while not done:
        step += 1
        lr = get_wsd_lr(step - 1, warmup, stable, decay, args.lr, min_lr=1.5e-4)
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        step_losses: Dict[str, float] = {}
        step_counts: Dict[str, int] = {}
        total_loss_val = 0.0
        for _ in range(args.grad_accum):
            try:
                gb = next(gems_iter)
            except StopIteration:
                done = True
                break
            gb = {k: v.to(device, non_blocking=True) for k, v in gb.items()}
            losses = compute_ssl_step(model, ema, gb, amp_dtype=amp_dtype)
            total_specs += gb["mz"].size(0)
            micro_loss = balancer.combine(losses) / args.grad_accum
            if not torch.isfinite(micro_loss):
                continue
            scaler.scale(micro_loss).backward()
            total_loss_val += float(micro_loss.item())
            for k, v in losses.items():
                step_losses[k] = step_losses.get(k, 0.0) + float(v.item()) / args.grad_accum

        if done and not step_losses:
            break
        scaler.unscale_(opt)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        scaler.step(opt)
        scaler.update()
        update_ema(ema, model, decay=0.999)

        if step % args.log_every == 0 or step == start_step:
            dt = max(1e-6, time.perf_counter() - t0)
            vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
            pct = 100.0 * total_specs / 21_950_166.0
            sc = {k: round(v, 4) for k, v in step_losses.items()}
            print(
                f"[StageA step {step}/{est_total_steps} | {total_specs/1e6:.2f}M/21.95M ({pct:.1f}%)] "
                f"lr={lr:.2e} | loss={total_loss_val:.4f} | gnorm={grad_norm:.2f} | "
                f"{total_specs/dt:.1f} spec/s | VRAM={vram_gb:.2f}GB | {sc}",
                flush=True,
            )

        if args.save_every > 0 and step % args.save_every == 0:
            ckpt_p = save_dir / f"v25_{args.preset}_stageA_latest.pt"
            torch.save({
                "step": step, "total_specs": total_specs,
                "model": ema.state_dict(), "model_raw": model.state_dict(),
                "balancer": balancer.state_dict(), "opt": opt.state_dict(),
            }, ckpt_p)
            _bg_upload_hf(ckpt_p, args.hf_ckpt_repo)

    final_p = save_dir / f"v25_{args.preset}_stageA_final.pt"
    torch.save({"step": step, "total_specs": total_specs, "model": ema.state_dict()}, final_p)
    _bg_upload_hf(final_p, args.hf_ckpt_repo)
    print(f"[StageA DONE] Completed {total_specs:,} spectra! Saved {final_p}", flush=True)


def train_stage_b_finetune(args: argparse.Namespace) -> None:
    """Stage B: Full Supervised Hard-Isomer + Biosynthetic Delta Fine-Tuning + WSD Cooldown."""
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(torch.cuda.is_available() and amp_dtype == torch.float16))

    model = PhysSpecEDv25.from_preset(args.preset).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[StageB] Device: {device} | preset={args.preset} ({n_params/1e6:.2f}M params) | amp_dtype={amp_dtype}", flush=True)
    if args.init_backbone and Path(args.init_backbone).exists():
        ckpt = torch.load(args.init_backbone, map_location=device, weights_only=False)
        sd = ckpt["model"] if "model" in ckpt else ckpt
        model.load_state_dict(sd, strict=False)
        print(f"[StageB] Loaded Stage A backbone from {args.init_backbone}", flush=True)
    if not args.no_ojasx:
        model.enable_ojasx()
    ema = copy.deepcopy(model).eval()
    balancer = MultiTaskPhysicsLoss().to(device)
    peak_b_lr = max(args.lr, 2.0e-4)
    opt = build_stage_b_optimizer(model, balancer, base_lr=peak_b_lr)

    start_step = 1
    best_score = -1.0
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_raw"])
        ema.load_state_dict(ckpt["model"])
        balancer.load_state_dict(ckpt["balancer"])
        opt.load_state_dict(ckpt["opt"])
        start_step = int(ckpt["step"]) + 1
        best_score = float(ckpt.get("best_score", -1.0))
        if args.purge_ema:
            ema.load_state_dict(model.state_dict())
            print(f"[StageB RESUME] Purged Step-0 noise from EMA (synced ema=model_raw at step {start_step-1})", flush=True)

    is_a100 = torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 35e9
    n_cands = 16
    sup_bs = 32 if is_a100 else args.batch_size
    delta_bs = 128 if is_a100 else args.delta_batch_size
    ssl_bs = 128 if is_a100 else args.ssl_batch_size

    sup_ds = Supervised3TierStream(data_dir, n_cands=n_cands, max_shards=args.exp_shards)
    delta_ds = BiosyntheticDeltaStream(data_dir, sup_ds.mol_map, max_shards=args.exp_shards)
    gems_ds = GeMS24MStream(data_dir, max_k=1, max_shards=args.gems_shards)
    evaluator = AuditedFold4Evaluator(data_dir)

    sup_loader = _make_loader(sup_ds, sup_bs, (4 if is_a100 else 2) if args.exp_shards > 1 else 0, prefetch=4 if is_a100 else 2)
    delta_loader = _make_loader(delta_ds, delta_bs, 2 if args.exp_shards > 1 else 0, prefetch=2)
    gems_loader = _make_loader(gems_ds, ssl_bs, 2 if args.gems_shards > 1 else 0, prefetch=2)
    sup_iter = iter(sup_loader)
    delta_iter = iter(delta_loader)
    gems_iter = iter(gems_loader)

    total_steps = args.max_steps
    eval_every = 1000 if is_a100 else args.eval_every

    t0 = time.perf_counter()
    total_specs_gpu = torch.zeros((), dtype=torch.long, device=device)
    model.train()
    for step in range(start_step, total_steps + 1):
        do_log = (step % args.log_every == 0 or step == start_step)
        update_stage_b_lrs(opt, step - 1, total_steps, peak_lr=peak_b_lr, warmup_steps=min(1000, max(50, int(0.05 * total_steps))))
        lr = opt.param_groups[-1]["lr"]

        frac = step / total_steps
        if frac <= 0.75:
            b_phase = "B1"
            sched_base = ["sup", "sup", "delta", "ssl"] if (step % 4 == 0) else ["sup", "sup", "sup", "delta"]
            cd_boost = False
            target_ema = 0.999
        else:
            b_phase, sched_base, cd_boost, target_ema = "B2", ["sup", "sup", "sup", "delta"], True, 0.9995
        steps_warm = max(1, step - start_step + 1) if args.purge_ema else step
        ema_decay = min(target_ema, (1.0 + steps_warm) / (10.0 + steps_warm))
        sched = [sched_base[i % len(sched_base)] for i in range(args.grad_accum)]

        opt.zero_grad(set_to_none=True)
        step_losses: Dict[str, float] = {}
        step_counts: Dict[str, int] = {}
        total_loss_val = 0.0
        sup_seen_in_step = 0
        for branch in sched:
            if branch == "ssl":
                try:
                    gb = next(gems_iter)
                except StopIteration:
                    gems_iter = iter(gems_loader)
                    gb = next(gems_iter)
                gb = {k: v.to(device, non_blocking=True) for k, v in gb.items()}
                losses = compute_ssl_step(model, ema, gb, amp_dtype=amp_dtype)
                total_specs_gpu.add_(gb["mz"].size(0))
            elif branch == "sup":
                try:
                    sb = next(sup_iter)
                except StopIteration:
                    sup_iter = iter(sup_loader)
                    sb = next(sup_iter)
                sb = {k: v.to(device, non_blocking=True) for k, v in sb.items()}
                spec_b = {k: sb[k] for k in ["mz", "intens", "prec_mz", "neutral_m0", "adduct_id", "mode_id", "ce_ev", "log_bpi", "inst_id", "is_stepped", "peak_mask", "spec_mask"]}
                cand_b = {k: sb[k] for k in ["atom_type", "degree", "charge", "hyb", "ring_flag", "spd", "bond_type", "atom_mask"]}
                tgt_b = {k: sb[k] for k in ["atom_counts", "fp_bits", "is_np", "np_likeness", "phys_weight", "is_timstof_mol"]}
                losses = compute_supervised_step(
                    model, spec_b, cand_b, tgt_b, amp_dtype=amp_dtype, cooldown_np_boost=cd_boost,
                    run_charge_inv=(sup_seen_in_step == 0), charge_inv_weight=0.35,
                )
                sup_seen_in_step += 1
                total_specs_gpu.add_(sb["spec_mask"].sum())
            else:
                try:
                    db = next(delta_iter)
                except StopIteration:
                    delta_iter = iter(delta_loader)
                    db = next(delta_iter)
                db = {k: v.to(device, non_blocking=True) for k, v in db.items()}
                delta_b = {
                    "spec_b": {k: db[k] for k in ["mz", "intens", "prec_mz", "neutral_m0", "adduct_id", "mode_id", "ce_ev", "log_bpi", "inst_id", "is_stepped", "peak_mask", "spec_mask"]},
                    "mol_a": {k: db[k] for k in ["atom_type", "degree", "charge", "hyb", "ring_flag", "spd", "bond_type", "atom_mask"]},
                    "is_shifted_b": db["is_shifted_b"],
                    "is_conserved_b": db["is_conserved_b"],
                    "delta_mass": db["delta_mass"],
                    "target_atoms": db["target_atoms"],
                }
                losses = compute_delta_step(model, delta_b, amp_dtype=amp_dtype)
                total_specs_gpu.add_(db["mz"].size(0))

            STAGE_B_WEIGHTS = {
                "sup_colbert": 1.00, "sup_formula": 0.40, "sup_bio_fp": 0.40, "sup_delta_site": 0.32,
                "ssl_band": 0.06, "ssl_nl_rep": 0.06, "ssl_blind_prec": 0.06, "ssl_ema_distill": 0.06,
            }
            micro_loss = sum(STAGE_B_WEIGHTS.get(k, 1.0) * v for k, v in losses.items()) / len(sched)
            if do_log:
                if not torch.isfinite(micro_loss):
                    continue
                scaler.scale(micro_loss).backward()
                total_loss_val += float(micro_loss.item())
                for k, v in losses.items():
                    step_losses[k] = step_losses.get(k, 0.0) + float(v.item())
                    step_counts[k] = step_counts.get(k, 0) + 1
            else:
                scaler.scale(micro_loss).backward()

        scaler.unscale_(opt)
        grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        update_ema(ema, model, decay=ema_decay)

        if do_log:
            grad_norm = float(grad_norm_t)
            total_specs = int(total_specs_gpu.item())
            dt = max(1e-6, time.perf_counter() - t0)
            vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
            sc = {k: round(v / max(1, step_counts.get(k, 1)), 4) for k, v in step_losses.items()}
            print(
                f"[{b_phase} step {step}/{total_steps}] lr={lr:.2e} | loss={total_loss_val:.4f} | gnorm={grad_norm:.2f} | "
                f"{total_specs/dt:.1f} spec/s | VRAM={vram_gb:.2f}GB | {sc}",
                flush=True,
            )

        if eval_every > 0 and (step % eval_every == 0 or step == total_steps):
            ev = evaluator.evaluate(ema, device, eval_limit=200, max_cands=256, amp_dtype=amp_dtype)
            rank1_score = compute_stage_b_selection_score(ev)
            print(f"[AUDITED FOLD-4 StageB step {step}] score={rank1_score:.4f} | {ev}", flush=True)
            state = {
                "step": step, "best_score": max(best_score, rank1_score),
                "model": ema.state_dict(), "model_raw": model.state_dict(),
                "balancer": balancer.state_dict(), "opt": opt.state_dict(),
            }
            latest_b = save_dir / f"v25_{args.preset}_stageB_latest.pt"
            torch.save(state, latest_b)
            _bg_upload_hf(latest_b, args.hf_ckpt_repo)
            if rank1_score >= best_score:
                best_score = rank1_score
                best_b = save_dir / f"v25_{args.preset}_e2e_best.pt"
                torch.save({"step": step, "best_score": best_score, "model": ema.state_dict()}, best_b)
                _bg_upload_hf(best_b, args.hf_ckpt_repo)
                print(f"[BEST] Saved {best_b} (score={best_score:.4f})", flush=True)


def _strip_orig_mod(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k.replace("_orig_mod.", ""): v for k, v in sd.items()}


def train_stage_b2_polish_4k(args: argparse.Namespace) -> None:
    """+4,000-step [B2-Rank1/5] Polish: SmoothMRR + Top-1/Top-5 margins + +-5 ppm + 0% SSL + 0.995 EMA."""
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(torch.cuda.is_available() and amp_dtype == torch.float16))

    model = PhysSpecEDv25.from_preset(args.preset).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[B2-Polish4K] Device: {device} | preset={args.preset} ({n_params/1e6:.2f}M params) | amp_dtype={amp_dtype}", flush=True)
    if args.init_backbone and Path(args.init_backbone).exists():
        ckpt = torch.load(args.init_backbone, map_location=device, weights_only=False)
        sd = _strip_orig_mod(ckpt["model"] if "model" in ckpt else ckpt)
        model.load_state_dict(sd, strict=True)
        print(f"[B2-Polish4K] Loaded 10k checkpoint into model & ema from {args.init_backbone}", flush=True)
    if not args.no_ojasx:
        model.enable_ojasx()
    ema = copy.deepcopy(model).eval()
    balancer = MultiTaskPhysicsLoss().to(device)
    opt = build_stage_b_optimizer(
        model, balancer, base_lr=7.5e-5, backbone_prefixes=("stem.", "poset_layers.", "kin_layers.")
    )

    start_step = 1
    best_score = -1.0
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_raw"])
        ema.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        start_step = int(ckpt["step"]) + 1
        best_score = float(ckpt.get("best_score", -1.0))
        print(f"[B2-Polish4K RESUME] Resumed at step {start_step} (best_score={best_score:.4f})", flush=True)

    is_a100 = torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 35e9
    sup_bs = 32 if is_a100 else args.batch_size
    delta_bs = 128 if is_a100 else args.delta_batch_size

    sup_ds = Supervised3TierStream(data_dir, n_cands=16, max_shards=args.exp_shards, tier2_ppm=5.0)
    delta_ds = BiosyntheticDeltaStream(data_dir, sup_ds.mol_map, max_shards=args.exp_shards)
    evaluator = AuditedFold4Evaluator(data_dir)

    sup_loader = _make_loader(sup_ds, sup_bs, (4 if is_a100 else 2) if args.exp_shards > 1 else 0, prefetch=4 if is_a100 else 2)
    delta_loader = _make_loader(delta_ds, delta_bs, 2 if args.exp_shards > 1 else 0, prefetch=2)
    sup_iter = iter(sup_loader)
    delta_iter = iter(delta_loader)

    total_steps = args.max_steps
    eval_every = args.eval_every if args.eval_every > 0 else 500
    POLISH_WEIGHTS = {"sup_colbert": 1.20, "sup_formula": 0.35, "sup_bio_fp": 0.35, "sup_delta_site": 0.25}

    t0 = time.perf_counter()
    total_specs_gpu = torch.zeros((), dtype=torch.long, device=device)
    model.train()
    for step in range(start_step, total_steps + 1):
        do_log = (step % args.log_every == 0 or step == start_step)
        update_b2_polish_4k_lrs(opt, step - 1, total_steps=total_steps)
        lr = opt.param_groups[-1]["lr"]
        sched = ["sup", "sup", "sup", "delta"] if (step % 2 == 0) else ["sup", "sup", "sup", "sup"]
        if args.grad_accum != 4:
            sched = [sched[i % len(sched)] for i in range(args.grad_accum)]

        opt.zero_grad(set_to_none=True)
        step_losses: Dict[str, float] = {}
        step_counts: Dict[str, int] = {}
        total_loss_val = 0.0
        sup_seen_in_step = 0
        for branch in sched:
            if branch == "sup":
                try:
                    sb = next(sup_iter)
                except StopIteration:
                    sup_iter = iter(sup_loader)
                    sb = next(sup_iter)
                sb = {k: v.to(device, non_blocking=True) for k, v in sb.items()}
                spec_b = {k: sb[k] for k in ["mz", "intens", "prec_mz", "neutral_m0", "adduct_id", "mode_id", "ce_ev", "log_bpi", "inst_id", "is_stepped", "peak_mask", "spec_mask"]}
                cand_b = {k: sb[k] for k in ["atom_type", "degree", "charge", "hyb", "ring_flag", "spd", "bond_type", "atom_mask"]}
                tgt_b = {k: sb[k] for k in ["atom_counts", "fp_bits", "is_np", "np_likeness", "phys_weight", "is_timstof_mol"]}
                losses = compute_supervised_step(
                    model, spec_b, cand_b, tgt_b, amp_dtype=amp_dtype, cooldown_np_boost=True,
                    run_charge_inv=(sup_seen_in_step == 0), charge_inv_weight=0.35,
                    use_polish_r1r5_loss=True, np_boost_mult=2.0,
                )
                sup_seen_in_step += 1
                total_specs_gpu.add_(sb["spec_mask"].sum())
            else:
                try:
                    db = next(delta_iter)
                except StopIteration:
                    delta_iter = iter(delta_loader)
                    db = next(delta_iter)
                db = {k: v.to(device, non_blocking=True) for k, v in db.items()}
                delta_b = {
                    "spec_b": {k: db[k] for k in ["mz", "intens", "prec_mz", "neutral_m0", "adduct_id", "mode_id", "ce_ev", "log_bpi", "inst_id", "is_stepped", "peak_mask", "spec_mask"]},
                    "mol_a": {k: db[k] for k in ["atom_type", "degree", "charge", "hyb", "ring_flag", "spd", "bond_type", "atom_mask"]},
                    "is_shifted_b": db["is_shifted_b"],
                    "is_conserved_b": db["is_conserved_b"],
                    "delta_mass": db["delta_mass"],
                    "target_atoms": db["target_atoms"],
                }
                losses = compute_delta_step(model, delta_b, amp_dtype=amp_dtype)
                total_specs_gpu.add_(db["mz"].size(0))

            micro_loss = sum(POLISH_WEIGHTS.get(k, 1.0) * v for k, v in losses.items()) / len(sched)
            if do_log:
                if not torch.isfinite(micro_loss):
                    continue
                scaler.scale(micro_loss).backward()
                total_loss_val += float(micro_loss.item())
                for k, v in losses.items():
                    step_losses[k] = step_losses.get(k, 0.0) + float(v.item())
                    step_counts[k] = step_counts.get(k, 0) + 1
            else:
                scaler.scale(micro_loss).backward()

        scaler.unscale_(opt)
        grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        update_ema(ema, model, decay=0.995)

        if do_log:
            grad_norm = float(grad_norm_t)
            total_specs = int(total_specs_gpu.item())
            dt = max(1e-6, time.perf_counter() - t0)
            vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
            sc = {k: round(v / max(1, step_counts.get(k, 1)), 4) for k, v in step_losses.items()}
            print(
                f"[B2-Polish4K step {step}/{total_steps}] lr={lr:.2e} | loss={total_loss_val:.4f} | gnorm={grad_norm:.2f} | "
                f"{total_specs/dt:.1f} spec/s | VRAM={vram_gb:.2f}GB | {sc}",
                flush=True,
            )

        if eval_every > 0 and (step % eval_every == 0 or step == total_steps):
            ev = evaluator.evaluate(ema, device, eval_limit=200, max_cands=256, amp_dtype=amp_dtype)
            rank1_score = compute_stage_b_selection_score(ev)
            print(f"[AUDITED FOLD-4 B2-Polish4K step {step}] score={rank1_score:.4f} | {ev}", flush=True)
            state = {
                "step": step, "best_score": max(best_score, rank1_score),
                "model": ema.state_dict(), "model_raw": model.state_dict(),
                "opt": opt.state_dict(),
            }
            latest_p = save_dir / f"v25_{args.preset}_b2polish4k_latest.pt"
            torch.save(state, latest_p)
            _bg_upload_hf(latest_p, args.hf_ckpt_repo)
            if rank1_score >= best_score:
                best_score = rank1_score
                best_p = save_dir / f"v25_{args.preset}_b2polish4k_best.pt"
                torch.save({"step": step, "best_score": best_score, "model": ema.state_dict()}, best_p)
                _bg_upload_hf(best_p, args.hf_ckpt_repo)
                print(f"[BEST] Saved {best_p} (score={best_score:.4f})", flush=True)


def _update_b3_lrs(opt: torch.optim.Optimizer, step: int, total_steps: int = 3500) -> None:
    """Proportional warmup (<=150) -> stable (<=350) -> cosine decay to 1.0e-6 | bb_peak=1.2e-5, head_peak=3.0e-5."""
    warmup = min(150, max(50, int(0.05 * total_steps)))
    stable = min(350, max(100, int(0.12 * total_steps)))
    for pg in opt.param_groups:
        is_bb = pg.get("is_backbone", False)
        peak = 1.2e-5 if is_bb else 3.0e-5
        floor = 1.0e-6
        if step < warmup:
            lr = peak * (step + 1) / warmup
        elif step < warmup + stable:
            lr = peak
        else:
            t = (step - warmup - stable) / max(1, total_steps - warmup - stable)
            lr = floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * min(1.0, t)))
        pg["lr"] = lr


def train_stage_b3_all5folds(args: argparse.Namespace) -> None:
    """Stage B3 All-5-Folds: inst_id=1 constant, 300-NP S2 holdout, K=8 pos-first, 2.5x NP / 0.4x e180."""
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(torch.cuda.is_available() and amp_dtype == torch.float16))

    model = PhysSpecEDv25.from_preset(args.preset).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[B3-All5Folds] Device: {device} | preset={args.preset} ({n_params/1e6:.2f}M params) | amp_dtype={amp_dtype}", flush=True)
    if args.init_backbone and Path(args.init_backbone).exists():
        ckpt = torch.load(args.init_backbone, map_location=device, weights_only=False)
        sd = _strip_orig_mod(ckpt["model"] if "model" in ckpt else ckpt)
        model.load_state_dict(sd, strict=True)
        print(f"[B3-All5Folds] Loaded init checkpoint into model & ema from {args.init_backbone}", flush=True)
    if not args.no_ojasx:
        model.enable_ojasx()
    ema = copy.deepcopy(model).eval()
    balancer = MultiTaskPhysicsLoss().to(device)
    opt = build_stage_b_optimizer(
        model, balancer, base_lr=3.0e-5, backbone_prefixes=("stem.", "poset_layers.", "kin_layers.")
    )
    for pg in opt.param_groups:
        pg["is_backbone"] = (pg.get("lr", 0.0) < 2.5e-5)

    # Clean leak-free S2 holdout: up to 300 rare unseen natural products
    holdout_iks = set()
    c2_p = data_dir / "eval_benchmarks" / "val_class2_known_struct_no_spec.parquet"
    if c2_p.exists():
        import polars as pl
        df_c2 = pl.read_parquet(c2_p, columns=["metric_ik14", "is_common_np"])
        rare_iks = df_c2.filter(~pl.col("is_common_np"))["metric_ik14"].unique().to_list()
        comm_iks = df_c2.filter(pl.col("is_common_np"))["metric_ik14"].unique().to_list()
        holdout_iks = set((rare_iks + comm_iks)[:300])
    print(f"[B3-All5Folds] Clean S2 holdout size: {len(holdout_iks)} unique molecules", flush=True)

    is_a100 = torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 35e9
    is_l4_plus = torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 20e9
    sup_bs = 32 if is_a100 else args.batch_size
    delta_bs = 128 if is_a100 else args.delta_batch_size

    sup_ds = Supervised3TierStream(
        data_dir, n_cands=16, max_k=8, max_shards=args.exp_shards, tier2_ppm=5.0,
        include_all_folds=True, holdout_iks=holdout_iks, force_inst_id_one=True,
    )
    delta_ds = BiosyntheticDeltaStream(
        data_dir, sup_ds.mol_map, max_shards=args.exp_shards,
        include_all_folds=True, holdout_iks=holdout_iks, force_inst_id_one=True,
    )
    evaluator = AuditedFold4Evaluator(data_dir)

    nw_sup = (4 if is_l4_plus else 2) if args.exp_shards > 1 else 0
    sup_loader = _make_loader(sup_ds, sup_bs, nw_sup, prefetch=4 if is_l4_plus else 2)
    delta_loader = _make_loader(delta_ds, delta_bs, 2 if args.exp_shards > 1 else 0, prefetch=2)
    sup_iter = iter(sup_loader)
    delta_iter = iter(delta_loader)

    total_steps = args.max_steps
    eval_every = args.eval_every if args.eval_every > 0 else 500
    POLISH_WEIGHTS = {"sup_colbert": 1.50, "sup_formula": 0.25, "sup_bio_fp": 0.10, "sup_delta_site": 0.05}

    start_step, best_score = 1, -1.0
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_raw"])
        ema.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        start_step = int(ckpt["step"]) + 1
        best_score = float(ckpt.get("best_score", -1.0))
        print(f"[B3 RESUME] Resuming cleanly from step {start_step}/{total_steps} (best_score={best_score:.4f})", flush=True)

    if start_step == 1:
        ev0 = evaluator.evaluate(ema, device, eval_limit=200, max_cands=256, amp_dtype=amp_dtype, force_inst_id_one=True)
        score0 = compute_stage_b_selection_score(ev0)
        best_score = score0
        print(f"[AUDITED B3-All5Folds step 0] score={score0:.4f} | {ev0}", flush=True)
        best_p = save_dir / f"v25_{args.preset}_b3_all5folds_best.pt"
        torch.save({"step": 0, "best_score": best_score, "model": ema.state_dict()}, best_p)

    end_step = min(total_steps, start_step + args.chunk_steps - 1) if args.chunk_steps > 0 else total_steps
    if start_step > end_step:
        print(f"[B3 DONE] start_step={start_step} > end_step={end_step}; nothing to run.", flush=True)
        return

    t0 = time.perf_counter()
    ema_loss: Optional[float] = None
    total_specs_gpu = torch.zeros((), dtype=torch.long, device=device)
    model.train()
    for step in range(start_step, end_step + 1):
        do_log = (step % args.log_every == 0 or step == start_step)
        _update_b3_lrs(opt, step - 1, total_steps=total_steps)
        lr = opt.param_groups[-1]["lr"]
        sched = ["sup"] * args.grad_accum
        if step % 4 == 0:
            sched[-1] = "delta"

        opt.zero_grad(set_to_none=True)
        step_losses: Dict[str, float] = {}
        step_counts: Dict[str, int] = {}
        total_loss_val = 0.0
        sup_seen_in_step = 0
        for branch in sched:
            if branch == "sup":
                try:
                    sb = next(sup_iter)
                except StopIteration:
                    sup_iter = iter(sup_loader)
                    sb = next(sup_iter)
                sb = {k: v.to(device, non_blocking=True) for k, v in sb.items()}
                sb["inst_id"].fill_(1)
                is_e180 = (sb["is_timstof_mol"] > 0.5) & (sb["is_np"] < 0.5)
                sb["phys_weight"] = torch.where(is_e180, sb["phys_weight"] * 0.4, sb["phys_weight"])
                spec_b = {k: sb[k] for k in ["mz", "intens", "prec_mz", "neutral_m0", "adduct_id", "mode_id", "ce_ev", "log_bpi", "inst_id", "is_stepped", "peak_mask", "spec_mask"]}
                cand_b = {k: sb[k] for k in ["atom_type", "degree", "charge", "hyb", "ring_flag", "spd", "bond_type", "atom_mask"]}
                tgt_b = {k: sb[k] for k in ["atom_counts", "fp_bits", "is_np", "np_likeness", "phys_weight", "is_timstof_mol"]}
                losses = compute_supervised_step(
                    model, spec_b, cand_b, tgt_b, amp_dtype=amp_dtype, cooldown_np_boost=True,
                    run_charge_inv=(sup_seen_in_step == 0), charge_inv_weight=0.35,
                    use_polish_r1r5_loss=True, np_boost_mult=2.5,
                )
                sup_seen_in_step += 1
                total_specs_gpu.add_(sb["spec_mask"].sum())
            else:
                try:
                    db = next(delta_iter)
                except StopIteration:
                    delta_iter = iter(delta_loader)
                    db = next(delta_iter)
                db = {k: v.to(device, non_blocking=True) for k, v in db.items()}
                db["inst_id"].fill_(1)
                delta_b = {
                    "spec_b": {k: db[k] for k in ["mz", "intens", "prec_mz", "neutral_m0", "adduct_id", "mode_id", "ce_ev", "log_bpi", "inst_id", "is_stepped", "peak_mask", "spec_mask"]},
                    "mol_a": {k: db[k] for k in ["atom_type", "degree", "charge", "hyb", "ring_flag", "spd", "bond_type", "atom_mask"]},
                    "is_shifted_b": db["is_shifted_b"], "is_conserved_b": db["is_conserved_b"],
                    "delta_mass": db["delta_mass"], "target_atoms": db["target_atoms"],
                }
                losses = compute_delta_step(model, delta_b, amp_dtype=amp_dtype)
                total_specs_gpu.add_(db["mz"].size(0))

            micro_loss = sum(POLISH_WEIGHTS.get(k, 1.0) * v for k, v in losses.items()) / len(sched)
            if not torch.isfinite(micro_loss):
                continue
            scaler.scale(micro_loss).backward()
            if do_log:
                total_loss_val += float(micro_loss.item())
                for k, v in losses.items():
                    step_losses[k] = step_losses.get(k, 0.0) + float(v.item())
                    step_counts[k] = step_counts.get(k, 0) + 1

        scaler.unscale_(opt)
        grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        update_ema(ema, model, decay=0.995)

        if do_log:
            ema_loss = total_loss_val if ema_loss is None else (0.95 * ema_loss + 0.05 * total_loss_val)
            grad_norm = float(grad_norm_t)
            total_specs = int(total_specs_gpu.item())
            dt = max(1e-6, time.perf_counter() - t0)
            vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
            sc = {k: round(v / max(1, step_counts.get(k, 1)), 4) for k, v in step_losses.items()}
            print(f"[B3-All5Folds step {step}/{total_steps}] lr={lr:.2e} | loss={total_loss_val:.4f} | ema={ema_loss:.4f} | gnorm={grad_norm:.2f} | {total_specs/dt:.1f} spec/s | VRAM={vram_gb:.2f}GB | {sc}", flush=True)

        if eval_every > 0 and (step % eval_every == 0 or step == end_step or step == total_steps):
            ev = evaluator.evaluate(ema, device, eval_limit=200, max_cands=256, amp_dtype=amp_dtype, force_inst_id_one=True)
            rank1_score = compute_stage_b_selection_score(ev)
            print(f"[AUDITED B3-All5Folds step {step}] score={rank1_score:.4f} | {ev}", flush=True)
            state = {"step": step, "best_score": max(best_score, rank1_score), "model": ema.state_dict(), "model_raw": model.state_dict(), "opt": opt.state_dict()}
            latest_p = save_dir / f"v25_{args.preset}_b3_all5folds_latest.pt"
            torch.save(state, latest_p)
            _bg_upload_hf(latest_p, args.hf_ckpt_repo)
            if rank1_score >= best_score:
                best_score = rank1_score
                best_p = save_dir / f"v25_{args.preset}_b3_all5folds_best.pt"
                torch.save({"step": step, "best_score": best_score, "model": ema.state_dict()}, best_p)
                _bg_upload_hf(best_p, args.hf_ckpt_repo)
                print(f"[BEST B3] Saved {best_p} (score={best_score:.4f})", flush=True)
    flush_hf_uploads()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="joint", choices=["joint", "pretrain_gems", "finetune_sup_delta", "b2_polish_4k", "b3_all5folds"])
    ap.add_argument("--preset", default="sweetspot", choices=["base", "sweetspot", "large"])
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--no-ojasx", action="store_true")
    ap.add_argument("--data-dir", type=str, default=str(ROOT / "final"))
    ap.add_argument("--save-dir", type=str, default=str(ROOT / "checkpoints" / "v25"))
    ap.add_argument("--init-backbone", type=str, default="")
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--gems-shards", type=int, default=95)
    ap.add_argument("--exp-shards", type=int, default=10)
    ap.add_argument("--ssl-batch-size", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--delta-batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--hf-ckpt-repo", type=str, default="")
    ap.add_argument("--chunk-steps", type=int, default=0)
    ap.add_argument("--purge-ema", action="store_true")
    args = ap.parse_args()
    if args.smoke_test:
        run_smoke_test(args.preset, use_ojasx=not args.no_ojasx)
    elif args.stage == "pretrain_gems":
        train_stage_a_gems(args)
    elif args.stage == "finetune_sup_delta":
        train_stage_b_finetune(args)
    elif args.stage == "b2_polish_4k":
        train_stage_b2_polish_4k(args)
    elif args.stage == "b3_all5folds":
        train_stage_b3_all5folds(args)
    else:
        train_full(args)


if __name__ == "__main__":
    main()
