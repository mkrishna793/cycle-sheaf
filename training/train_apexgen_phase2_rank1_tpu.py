#!/usr/bin/env python3
"""
Stage-5 Phase-2 Deep Dual-Foundation + Rank-1 + Candidate-Free De Novo Trainer
=============================================================================
Loads Phase-1 `apexgen_25m_stage5.pt` (zero-initializing bridge gates `alpha_cs`,
`alpha_m1` so optimization starts at the exact Phase-1 SWA optimum) and trains on
curated `Phase2CacheLoader` shards with:
  - Real frozen PhysSpec-ED v2.5 + CycleSheaf S4 teacher representations + 4-way dropout
  - 70% <GEN> (candidate-free) / 30% <EDIT> (seed refinement)
  - 50% canonical / 50% randomized SMILES
  - Differential LR (`bridge` 3e-4, upper `enc/dec` 8e-5, lower layers frozen)
  - Length-normalized CE + Rank-1 SimPO margin vs same-formula hard isomer
    + Hardened 2B InfoNCE (tau=0.05) + VICReg + Formula/RDBE/FP-4263 + V-REx
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models import apexgen_25m_vocab as av  # noqa: E402
from models.apexgen_25m_torch import ApexGen25M, ApexGen25MConfig  # noqa: E402
from training.perturbms_stage5_loader import PrefetchLoader  # noqa: E402
from training.train_apexgen_25m_tpu import (  # noqa: E402
    _HFCheckpointSync,
    _atomic_json_dump,
    _atomic_pickle_dump,
    _cosine_lr,
)


def _resolve_phase2_resume(resume_arg: str, out_dir: Path, hf_repo: str) -> Path | None:
    if not resume_arg or resume_arg.lower() == "none":
        return None
    local_state = out_dir / "phase2_resume_state.pkl"
    if resume_arg.lower() != "auto":
        p = Path(resume_arg)
        return p if p.exists() else None
    if local_state.exists():
        return local_state
    if hf_repo:
        try:
            from huggingface_hub import hf_hub_download

            dl = hf_hub_download(
                repo_id=hf_repo,
                filename="phase2/phase2_resume_state.pkl",
                repo_type="model",
                local_dir=str(out_dir / "_hf_dl"),
            )
            p = Path(dl)
            if p.exists():
                print(f"[PHASE2 RESUME HF] downloaded {hf_repo}/phase2/phase2_resume_state.pkl", flush=True)
                return p
        except Exception as e:
            print(f"[PHASE2 RESUME HF INFO] no remote state ({e})", flush=True)
    return None


class Phase2CacheLoader:
    """Streams curated teacher-embedding + hard-isomer `.npz` shards with modality & formula dropout."""

    def __init__(self, cache_dir: Path, batch_size: int = 128, seed: int = 2026) -> None:
        self.shards = sorted(Path(cache_dir).glob("phase2_shard_*.npz"))
        if not self.shards:
            raise FileNotFoundError(f"No phase2_shard_*.npz files in {cache_dir}")
        self.batch_size = int(batch_size)
        self.rng = np.random.default_rng(seed)
        self.data = [dict(np.load(p, allow_pickle=True)) for p in self.shards]
        self.n_shards = len(self.data)

    def _maybe_rand_smi(self, smi: str) -> str:
        if self.rng.random() < 0.50:
            return smi
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return smi
        try:
            return Chem.MolToSmiles(m, doRandom=True)
        except Exception:
            return smi

    def sample_batch(self) -> Dict[str, np.ndarray]:
        B = self.batch_size
        P, L = 64, av.MAX_SEQ_LEN
        peak_mz = np.zeros((B, P), dtype=np.float32)
        peak_int = np.zeros((B, P), dtype=np.float32)
        peak_mask = np.zeros((B, P), dtype=bool)
        iso_flags = np.zeros((B, P, 2), dtype=np.float32)
        prec_mz = np.zeros((B,), dtype=np.float32)
        neutral_m0 = np.zeros((B,), dtype=np.float32)
        adduct_id = np.zeros((B,), dtype=np.int32)
        mode_id = np.zeros((B,), dtype=np.int32)
        ce_ev = np.zeros((B,), dtype=np.float32)

        fp_4263 = np.zeros((B, 4263), dtype=np.float32)
        has_fp = np.zeros((B,), dtype=np.float32)
        m1_z = np.zeros((B, 640), dtype=np.float32)
        has_m1 = np.zeros((B,), dtype=np.float32)
        cs_z = np.zeros((B, 512), dtype=np.float32)
        cs_h = np.zeros((B, P, 512), dtype=np.float32)
        has_cs = np.zeros((B,), dtype=np.float32)

        formula_vec = np.zeros((B, 11), dtype=np.float32)
        delta_vec = np.zeros((B, 12), dtype=np.float32)
        target_counts_10 = np.zeros((B, 10), dtype=np.int32)
        target_rdbe = np.zeros((B,), dtype=np.float32)
        tier_id = np.zeros((B,), dtype=np.int32)

        input_ids = np.zeros((B, L), dtype=np.int32)
        target_ids = np.zeros((B, L), dtype=np.int32)
        loss_mask = np.zeros((B, L), dtype=np.float32)
        stoich_state = np.zeros((B, L, 16), dtype=np.float32)

        neg_input_ids = np.zeros((B, L), dtype=np.int32)
        neg_target_ids = np.zeros((B, L), dtype=np.int32)
        neg_loss_mask = np.zeros((B, L), dtype=np.float32)
        neg_stoich_state = np.zeros((B, L, 16), dtype=np.float32)

        for bi in range(B):
            sh = self.data[int(self.rng.integers(0, self.n_shards))]
            idx = int(self.rng.integers(0, len(sh["smi_pos"])))

            peak_mz[bi] = sh["peak_mz"][idx]
            peak_int[bi] = sh["peak_int"][idx]
            peak_mask[bi] = sh["peak_mask"][idx]
            prec_mz[bi] = sh["prec_mz"][idx]
            neutral_m0[bi] = sh["neutral_m0"][idx]
            adduct_id[bi] = sh["adduct_id"][idx]
            mode_id[bi] = sh["mode_id"][idx]
            ce_ev[bi] = sh["ce_ev"][idx]
            tier_id[bi] = sh["tier_id"][idx]

            # 4-way modality dropout: 55% all, 15% CS+M1, 15% M1_fp, 15% raw spectrum only
            u_mod = float(self.rng.random())
            if u_mod < 0.55:
                h_fp, h_cs, h_m1 = 1.0, 1.0, 1.0
            elif u_mod < 0.70:
                h_fp, h_cs, h_m1 = 0.0, 1.0, 1.0
            elif u_mod < 0.85:
                h_fp, h_cs, h_m1 = 1.0, 0.0, 1.0
            else:
                h_fp, h_cs, h_m1 = 0.0, 0.0, 0.0

            has_fp[bi] = h_fp
            has_cs[bi] = h_cs
            has_m1[bi] = h_m1
            if h_fp > 0.5:
                fp_4263[bi] = np.clip(sh["m1_fp_pred"][idx].astype(np.float32) + self.rng.normal(0, 0.02, 4263), 0.0, 1.0)
            if h_cs > 0.5:
                cs_z[bi] = sh["cs_z"][idx].astype(np.float32)
                cs_h[bi] = sh["cs_h"][idx].astype(np.float32)
            if h_m1 > 0.5:
                m1_z[bi] = sh["m1_z"][idx].astype(np.float32)

            true_c = sh["target_counts_10"][idx].astype(np.int32)
            rdbe = float(sh["target_rdbe"][idx])
            target_counts_10[bi] = true_c
            target_rdbe[bi] = rdbe

            # 40% noisy/predicted formula perturbation so candidate-free decoding handles predicted formulas
            if self.rng.random() < 0.40:
                src_pred = sh["m1_elem_pred"][idx] if self.rng.random() < 0.5 else sh["cs_elem_pred"][idx]
                f_in = np.clip(src_pred.astype(np.float32), 0.0, 63.0)
            else:
                f_in = true_c.astype(np.float32)
            formula_vec[bi, :10] = f_in / 30.0
            formula_vec[bi, 10] = rdbe / 20.0

            smi_pos = self._maybe_rand_smi(str(sh["smi_pos"][idx]))
            smi_neg = self._maybe_rand_smi(str(sh["smi_neg"][idx]))
            smi_seed = str(sh["smi_seed"][idx])

            is_edit = self.rng.random() < 0.30
            if is_edit:
                inp, tgt, msk = av.encode_edit_sequence(smi_seed, smi_pos, max_len=L)
                n_inp, n_tgt, n_msk = av.encode_edit_sequence(smi_seed, smi_neg, max_len=L)
                delta_vec[bi, 11] = 1.0
            else:
                inp, tgt, msk = av.encode_gen_sequence(smi_pos, max_len=L)
                n_inp, n_tgt, n_msk = av.encode_gen_sequence(smi_neg, max_len=L)

            input_ids[bi] = inp
            target_ids[bi] = tgt
            loss_mask[bi] = msk
            stoich_state[bi] = av.compute_stoichiometric_state(inp, true_c, rdbe, is_edit=is_edit)

            neg_input_ids[bi] = n_inp
            neg_target_ids[bi] = n_tgt
            neg_loss_mask[bi] = n_msk
            neg_stoich_state[bi] = av.compute_stoichiometric_state(n_inp, true_c, rdbe, is_edit=is_edit)

        return {
            "peak_mz": peak_mz, "peak_int": peak_int, "peak_mask": peak_mask, "iso_flags": iso_flags,
            "prec_mz": prec_mz, "neutral_m0": neutral_m0, "adduct_id": adduct_id, "mode_id": mode_id, "ce_ev": ce_ev,
            "fp_4263": fp_4263, "has_fp": has_fp, "cs_h": cs_h, "cs_z": cs_z, "has_cs": has_cs, "m1_z": m1_z, "has_m1": has_m1,
            "formula_vec": formula_vec, "delta_vec": delta_vec,
            "target_counts_10": target_counts_10, "target_rdbe": target_rdbe, "tier_id": tier_id,
            "input_ids": input_ids, "target_ids": target_ids, "loss_mask": loss_mask, "stoich_state": stoich_state,
            "neg_input_ids": neg_input_ids, "neg_target_ids": neg_target_ids, "neg_loss_mask": neg_loss_mask, "neg_stoich_state": neg_stoich_state,
        }


def train_torch(args: argparse.Namespace) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    cfg = ApexGen25MConfig(**ck.get("cfg", {}))
    model = ApexGen25M(cfg).to(dev)
    model.load_state_dict(ck["model_state"], strict=True)
    with torch.no_grad():
        model.bridge.alpha_cs.zero_()
        model.bridge.alpha_m1.zero_()

    # Differential parameter groups
    bridge_p, adapt_p = [], []
    for name, p in model.named_parameters():
        if name.startswith(("bridge.", "enc_sphere_proj.", "dec_sphere_proj.")):
            p.requires_grad = True
            bridge_p.append(p)
        elif name.startswith(("enc_layers.4.", "enc_layers.5.", "enc_norm.", "dec_layers.2.", "dec_layers.3.", "dec_layers.4.", "dec_layers.5.", "dec_norm.", "lm_head.", "aux_")):
            p.requires_grad = True
            adapt_p.append(p)
        else:
            p.requires_grad = False

    opt = torch.optim.AdamW(
        [{"params": bridge_p, "lr": args.lr_bridge}, {"params": adapt_p, "lr": args.lr_adapt}],
        weight_decay=0.03,
        betas=(0.9, 0.95),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_sync = _HFCheckpointSync(args.hf_repo)

    start_step = 0
    resume_p = _resolve_phase2_resume(args.resume, out_dir, args.hf_repo)
    if resume_p is not None:
        with open(resume_p, "rb") as f:
            st = pickle.load(f)
        if st.get("backend") == "torch":
            model.load_state_dict(st["model_state"])
            opt.load_state_dict(st["opt_state"])
            start_step = int(st.get("step", 0))
            print(f"[PHASE2 TORCH RESUME] loaded {resume_p} at step={start_step}", flush=True)

    loader = Phase2CacheLoader(Path(args.cache_dir), batch_size=args.batch_size)
    prefetch = PrefetchLoader(loader, buffer_size=4)
    t0 = time.perf_counter()

    for step in range(start_step + 1, args.steps + 1):
        scale = _cosine_lr(step, args.steps, args.warmup_steps, 1.0, min_lr=0.05)
        opt.param_groups[0]["lr"] = args.lr_bridge * scale
        opt.param_groups[1]["lr"] = args.lr_adapt * scale

        b_np = prefetch.next_batch()
        b_t = {k: torch.from_numpy(v).to(dev) for k, v in b_np.items()}

        opt.zero_grad(set_to_none=True)
        loss_pos, m_pos = model.compute_multitask_loss(b_t, lam_vrex=0.15)
        out_pos = model(b_t)
        neg_batch = {
            **b_t,
            "input_ids": b_t["neg_input_ids"],
            "stoich_state": b_t["neg_stoich_state"],
        }
        out_neg = model(neg_batch)

        lp_pos = F.log_softmax(out_pos["logits"].float(), dim=-1)
        pos_tok = lp_pos.gather(-1, b_t["target_ids"].unsqueeze(-1)).squeeze(-1)
        pos_m = b_t["loss_mask"].float()
        mean_lp_pos = (pos_tok * pos_m).sum(dim=-1) / pos_m.sum(dim=-1).clamp(min=1.0)

        lp_neg = F.log_softmax(out_neg["logits"].float(), dim=-1)
        neg_tok = lp_neg.gather(-1, b_t["neg_target_ids"].unsqueeze(-1)).squeeze(-1)
        neg_m = b_t["neg_loss_mask"].float()
        mean_lp_neg = (neg_tok * neg_m).sum(dim=-1) / neg_m.sum(dim=-1).clamp(min=1.0)

        margin = mean_lp_pos - mean_lp_neg
        loss_r1 = F.softplus(2.5 * (0.25 - margin)).mean()
        r1_win = float((margin > 0).float().mean().item())

        total = loss_pos + 0.35 * loss_r1
        total.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()

        if step % args.log_every == 0 or step == start_step + 1 or step == args.steps:
            dt = time.perf_counter() - t0
            print(
                f"[P2-TORCH step={step}/{args.steps}] total={float(total.item()):.4f} ce={m_pos['ce']:.4f} "
                f"r1_simpo={float(loss_r1.item()):.4f} r1_win={r1_win:.3f} ({(step - start_step)/max(dt,1e-3):.2f} step/s)",
                flush=True,
            )

        is_save = (args.save_every > 0 and step % args.save_every == 0) or step == args.steps
        if is_save:
            ckpt_p = out_dir / "apexgen_25m_stage5_phase2_aligned.pt"
            torch.save({"model_state": model.state_dict(), "cfg": cfg.__dict__, "steps": step}, ckpt_p)
            state_p = out_dir / "phase2_resume_state.pkl"
            _atomic_pickle_dump(
                {
                    "backend": "torch",
                    "step": step,
                    "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "opt_state": opt.state_dict(),
                },
                state_p,
            )
            prog_p = out_dir / "phase2_progress.json"
            _atomic_json_dump({"step": step, "total_steps": args.steps, "r1_win": r1_win, "ce": m_pos["ce"]}, prog_p)
            files = [
                (ckpt_p, "phase2/apexgen_25m_stage5_phase2_aligned.pt"),
                (state_p, "phase2/phase2_resume_state.pkl"),
                (prog_p, "phase2/phase2_progress.json"),
            ]
            hf_sync.submit(files, f"Stage 5 Phase-2 Torch step {step}/{args.steps}", wait=(step == args.steps))

    prefetch.close()
    hf_sync.close()
    print(f"[PHASE2 SAVED] {out_dir / 'apexgen_25m_stage5_phase2_aligned.pt'}", flush=True)


def _param_group_label(path: tuple[Any, ...]) -> str:
    keys = [str(getattr(k, "key", k)) for k in path]
    joined = "/".join(keys)
    for prefix in ("bridge", "enc_sphere_proj", "dec_sphere_proj"):
        if prefix in keys:
            return "bridge"
    for prefix in ("enc_4", "enc_5", "enc_norm", "dec_2", "dec_3", "dec_4", "dec_5", "dec_norm", "lm_head", "aux_elem_head", "aux_rdbe_head", "aux_fp_0", "aux_fp_2"):
        if prefix in keys or prefix in joined:
            return "adapt"
    return "freeze"


def train_jax(args: argparse.Namespace) -> None:
    import jax
    import jax.numpy as jnp
    import optax
    from jax.experimental import mesh_utils
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from training.apexgen_25m_jax import FlaxApexGen25M, export_flax_to_pytorch, import_pytorch_to_flax

    n_dev = jax.device_count()
    print(f"[PHASE2 JAX TPU] devices={n_dev} ({jax.devices()[0].platform})", flush=True)
    ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    cfg = ApexGen25MConfig(**ck.get("cfg", {}))
    model = FlaxApexGen25M(cfg, dtype=jnp.bfloat16)

    loader = Phase2CacheLoader(Path(args.cache_dir), batch_size=args.batch_size)
    prefetch = PrefetchLoader(loader, buffer_size=6)

    init_b = prefetch.next_batch()
    ref_params = model.init(jax.random.PRNGKey(2026), {k: jnp.asarray(v) for k, v in init_b.items()})
    params_np = import_pytorch_to_flax(args.init_ckpt, cfg, ref_params, zero_init_gates=True)

    decay = max(1, args.steps - args.warmup_steps)
    sched_bridge = optax.warmup_cosine_decay_schedule(
        init_value=1e-5, peak_value=args.lr_bridge, warmup_steps=args.warmup_steps, decay_steps=decay, end_value=1e-5
    )
    sched_adapt = optax.warmup_cosine_decay_schedule(
        init_value=5e-6, peak_value=args.lr_adapt, warmup_steps=args.warmup_steps, decay_steps=decay, end_value=5e-6
    )

    param_labels = jax.tree_util.tree_map_with_path(lambda path, _v: _param_group_label(path), ref_params)
    tx = optax.multi_transform(
        {
            "bridge": optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched_bridge, weight_decay=0.03, b1=0.9, b2=0.95)),
            "adapt": optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched_adapt, weight_decay=0.03, b1=0.9, b2=0.95)),
            "freeze": optax.set_to_zero(),
        },
        param_labels,
    )
    opt_state = tx.init(params_np)

    devices = mesh_utils.create_device_mesh((n_dev,))
    mesh = Mesh(devices, axis_names=("dp",))
    rep_sharding = NamedSharding(mesh, P())
    data_sharding = NamedSharding(mesh, P("dp"))

    params = jax.device_put(params_np, rep_sharding)
    opt_state = jax.device_put(opt_state, rep_sharding)
    ema_params = params
    swa_params = None
    swa_count = 0

    def loss_fn(p, batch):
        out = model.apply(p, batch)
        logits = out["logits"].astype(jnp.float32)
        tgt = batch["target_ids"]
        lmask = batch["loss_mask"].astype(jnp.float32)

        V = logits.shape[-1]
        log_p = jax.nn.log_softmax(logits, axis=-1)
        one_hot = jax.nn.one_hot(tgt, V)
        smooth = one_hot * 0.98 + (0.02 / V)
        tok_ce = -jnp.sum(smooth * log_p, axis=-1)
        per_mol_ce = jnp.sum(tok_ce * lmask, axis=-1) / jnp.maximum(jnp.sum(lmask, axis=-1), 1.0)
        loss_ce = jnp.mean(per_mol_ce)

        # Rank-1 SimPO margin vs same-formula hard negative isomer
        pos_tok_lp = jnp.sum(log_p * one_hot, axis=-1)
        mean_lp_pos = jnp.sum(pos_tok_lp * lmask, axis=-1) / jnp.maximum(jnp.sum(lmask, axis=-1), 1.0)

        neg_logits = out["neg_logits"].astype(jnp.float32)
        neg_log_p = jax.nn.log_softmax(neg_logits, axis=-1)
        neg_oh = jax.nn.one_hot(batch["neg_target_ids"], V)
        neg_m = batch["neg_loss_mask"].astype(jnp.float32)
        neg_tok_lp = jnp.sum(neg_log_p * neg_oh, axis=-1)
        mean_lp_neg = jnp.sum(neg_tok_lp * neg_m, axis=-1) / jnp.maximum(jnp.sum(neg_m, axis=-1), 1.0)

        margin = mean_lp_pos - mean_lp_neg
        loss_r1 = jnp.mean(jax.nn.softplus(2.5 * (0.25 - margin)))
        r1_win = jnp.mean((margin > 0.0).astype(jnp.float32))

        # Sharpened 2B InfoNCE (tau=0.05) with explicit hard isomer columns
        ze, zd, zd_neg = out["z_enc_sphere"], out["z_dec_sphere"], out["z_dec_neg_sphere"]
        B = ze.shape[0]
        z_all = jnp.concatenate([zd, zd_neg], axis=0)  # [2B, D]
        sim_2b = jnp.matmul(ze, z_all.T) / 0.05
        lbl_b = jnp.arange(B)
        nce_a = -jnp.mean(jnp.sum(jax.nn.one_hot(lbl_b, 2 * B) * jax.nn.log_softmax(sim_2b, axis=-1), axis=-1))
        sim_pos_t = sim_2b[:, :B].T
        nce_b = -jnp.mean(jnp.sum(jax.nn.one_hot(lbl_b, B) * jax.nn.log_softmax(sim_pos_t, axis=-1), axis=-1))
        loss_nce = 0.5 * (nce_a + nce_b)

        # VICReg anti-collapse
        std_e = jnp.sqrt(jnp.var(ze, axis=0) + 1e-4)
        std_d = jnp.sqrt(jnp.var(zd, axis=0) + 1e-4)
        var_loss = jnp.mean(jax.nn.relu(0.05 - std_e)) + jnp.mean(jax.nn.relu(0.05 - std_d))
        ze_c = ze - jnp.mean(ze, axis=0, keepdims=True)
        cov_e = jnp.matmul(ze_c.T, ze_c) / max(1, B - 1)
        off = cov_e - jnp.diag(jnp.diag(cov_e))
        loss_vic = var_loss + 0.04 * (jnp.sum(off * off) / ze.shape[1])

        # V-REx across tier_id
        tids = batch["tier_id"]
        t_means = []
        for tid in range(4):
            tm = (tids == tid).astype(jnp.float32)
            t_means.append(jnp.sum(per_mol_ce * tm) / jnp.maximum(jnp.sum(tm), 1.0))
        loss_vrex = jnp.var(jnp.stack(t_means))

        # Formula + RDBE + FP-4263
        tc = jnp.clip(batch["target_counts_10"], 0, 63)
        flp = jax.nn.log_softmax(out["aux_elem_logits"], axis=-1)
        loss_form = -jnp.mean(jnp.sum(jax.nn.one_hot(tc, 64) * flp, axis=-1))
        diff_r = jnp.abs(out["aux_rdbe"] - batch["target_rdbe"])
        loss_rdbe = jnp.mean(jnp.where(diff_r < 1.0, 0.5 * diff_r * diff_r, diff_r - 0.5))
        loss_fp = jnp.mean(optax.sigmoid_binary_cross_entropy(out["aux_fp_logits"], batch["fp_4263"]))

        total = (
            loss_ce
            + 0.35 * loss_r1
            + 0.30 * loss_nce
            + 0.10 * loss_vic
            + 0.15 * loss_vrex
            + 0.15 * loss_form
            + 0.05 * loss_rdbe
            + 0.20 * loss_fp
        )
        return total, {
            "total": total, "ce": loss_ce, "r1": loss_r1, "r1_win": r1_win,
            "nce": loss_nce, "form": loss_form, "fp": loss_fp,
        }

    @jax.jit
    def train_step(p, ema_p, opt_st, batch):
        (_loss_v, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(p, batch)
        updates, new_opt_st = tx.update(grads, opt_st, p)
        new_p = optax.apply_updates(p, updates)
        new_ema = jax.tree_util.tree_map(lambda e, x: 0.999 * e + 0.001 * x, ema_p, new_p)
        return new_p, new_ema, new_opt_st, metrics

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_sync = _HFCheckpointSync(args.hf_repo)

    start_step = 0
    resume_p = _resolve_phase2_resume(args.resume, out_dir, args.hf_repo)
    if resume_p is not None:
        with open(resume_p, "rb") as f:
            st = pickle.load(f)
        if st.get("backend") == "jax":
            params = jax.tree_util.tree_map(
                lambda ref, v: jax.device_put(np.asarray(v, dtype=ref.dtype), rep_sharding), params, st["params"]
            )
            ema_params = jax.tree_util.tree_map(
                lambda ref, v: jax.device_put(np.asarray(v, dtype=ref.dtype), rep_sharding), ema_params, st["ema_params"]
            )
            opt_state = jax.tree_util.tree_map(
                lambda ref, v: jax.device_put(np.asarray(v, dtype=ref.dtype), rep_sharding) if hasattr(ref, "dtype") else v,
                opt_state,
                st["opt_state"],
            )
            swa_params = st.get("swa_params", None)
            swa_count = int(st.get("swa_count", 0))
            start_step = int(st.get("step", 0))
            print(f"[PHASE2 JAX RESUME] loaded {resume_p} at step={start_step}", flush=True)

    t0 = time.perf_counter()
    last_metrics: Dict[str, float] = {}

    for step in range(start_step + 1, args.steps + 1):
        b_np = prefetch.next_batch()
        b_jax = {k: jax.device_put(jnp.asarray(v), data_sharding) for k, v in b_np.items()}
        params, ema_params, opt_state, metrics = train_step(params, ema_params, opt_state, b_jax)

        if step >= int(0.80 * args.steps) and step % 25 == 0:
            if swa_params is None:
                swa_params = jax.device_get(ema_params)
            else:
                cur_ema = jax.device_get(ema_params)
                swa_params = jax.tree_util.tree_map(
                    lambda a, b: (a * swa_count + b) / float(swa_count + 1), swa_params, cur_ema
                )
            swa_count += 1

        if step % args.log_every == 0 or step == start_step + 1 or step == args.steps:
            dt = time.perf_counter() - t0
            m_cpu = {k: float(v) for k, v in metrics.items()}
            last_metrics = m_cpu
            print(
                f"[P2-TPU step={step}/{args.steps}] total={m_cpu['total']:.4f} ce={m_cpu['ce']:.4f} "
                f"r1={m_cpu['r1']:.4f} win={m_cpu['r1_win']:.3f} nce={m_cpu['nce']:.3f} "
                f"({(step - start_step)/max(dt,1e-3):.2f} step/s)",
                flush=True,
            )

        is_save = (args.save_every > 0 and step % args.save_every == 0) or step == args.steps
        if is_save:
            export_p = swa_params if (swa_params is not None and step == args.steps) else jax.device_get(ema_params)
            pt_path = out_dir / "apexgen_25m_stage5_phase2_aligned.pt"
            export_flax_to_pytorch(export_p, cfg, str(pt_path))
            state_p = out_dir / "phase2_resume_state.pkl"
            _atomic_pickle_dump(
                {
                    "backend": "jax",
                    "step": step,
                    "params": jax.device_get(params),
                    "ema_params": jax.device_get(ema_params),
                    "opt_state": jax.device_get(opt_state),
                    "swa_params": swa_params,
                    "swa_count": swa_count,
                },
                state_p,
            )
            prog_p = out_dir / "phase2_progress.json"
            _atomic_json_dump(
                {
                    "step": step,
                    "total_steps": args.steps,
                    "steps_per_sec": round((step - start_step) / max(time.perf_counter() - t0, 1e-3), 3),
                    "metrics": last_metrics,
                },
                prog_p,
            )
            files = [
                (pt_path, "phase2/apexgen_25m_stage5_phase2_aligned.pt"),
                (state_p, "phase2/phase2_resume_state.pkl"),
                (prog_p, "phase2/phase2_progress.json"),
            ]
            hf_sync.submit(files, f"Stage 5 Phase-2 JAX TPU step {step}/{args.steps}", wait=(step == args.steps))
            print(f"[PHASE2 CHECKPOINT] step={step} -> {pt_path}", flush=True)

    prefetch.close()
    hf_sync.close()
    print(f"[PHASE2 EXPORTED] {out_dir / 'apexgen_25m_stage5_phase2_aligned.pt'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["jax", "torch"], default="jax")
    ap.add_argument("--init-ckpt", type=str, required=True)
    ap.add_argument("--cache-dir", type=str, default="/tmp/tpu_nvme/phase2_cache")
    ap.add_argument("--out-dir", type=str, default="/content/stage5_phase2_out")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr-bridge", type=float, default=3e-4)
    ap.add_argument("--lr-adapt", type=float, default=8e-5)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--hf-repo", type=str, default="")
    ap.add_argument("--resume", type=str, default="auto")
    args = ap.parse_args()

    if args.backend == "jax":
        train_jax(args)
    else:
        train_torch(args)


if __name__ == "__main__":
    main()
