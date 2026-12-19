#!/usr/bin/env python3
"""
Stage-5 ApexGen-25M TPU / GPU Trainer (`training/train_apexgen_25m_tpu.py`)
============================================================================
Supports:
  - `--backend jax`   : Primary 8-core TPU trainer (`bf16` MXU compute, `NamedSharding`,
                        `jax.lax.all_gather` InfoNCE, EMA 0.999, SWA last 20%, pure `.pt` export)
  - `--backend torch` : PyTorch CPU / CUDA / MPS / XLA fallback trainer
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.apexgen_25m_torch import ApexGen25M, ApexGen25MConfig
from training.perturbms_stage5_loader import PerturbMSStage5Loader, PrefetchLoader


def _atomic_pickle_dump(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def _atomic_json_dump(obj: dict[str, Any], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _resolve_resume_path(resume_arg: str, out_dir: Path, hf_repo: str) -> Path | None:
    if not resume_arg or resume_arg.lower() == "none":
        return None
    local_state = out_dir / "stage5_resume_state.pkl"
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
                filename="stage5_resume_state.pkl",
                repo_type="model",
                local_dir=str(out_dir),
            )
            p = Path(dl)
            if p.exists():
                print(f"[RESUME HF] downloaded {hf_repo}/stage5_resume_state.pkl", flush=True)
                return p
        except Exception as e:
            print(f"[RESUME HF INFO] no remote resume state ({e})", flush=True)
    return None


class _HFCheckpointSync:
    """Single-worker background uploader so HuggingFace sync never blocks TPU steps."""

    def __init__(self, hf_repo: str) -> None:
        self.hf_repo = hf_repo.strip()
        self._api = None
        self._exec: concurrent.futures.ThreadPoolExecutor | None = None
        self._pending: concurrent.futures.Future | None = None
        if self.hf_repo:
            from huggingface_hub import HfApi

            self._api = HfApi()
            self._api.create_repo(repo_id=self.hf_repo, repo_type="model", exist_ok=True, private=True)
            self._exec = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            print(f"[HF SYNC] enabled -> https://huggingface.co/{self.hf_repo}", flush=True)

    def submit(self, files: list[tuple[Path, str]], commit_message: str, wait: bool = False) -> None:
        if not self._api or not self._exec:
            return
        if self._pending is not None:
            try:
                self._pending.result()
            except Exception as e:
                print(f"[HF SYNC WARN] previous upload failed: {e}", flush=True)

        def _do_upload() -> None:
            for local_p, path_in_repo in files:
                if local_p.exists():
                    self._api.upload_file(
                        path_or_fileobj=str(local_p),
                        path_in_repo=path_in_repo,
                        repo_id=self.hf_repo,
                        repo_type="model",
                        commit_message=commit_message,
                    )
            print(f"[HF SYNC OK] {commit_message}", flush=True)

        self._pending = self._exec.submit(_do_upload)
        if wait:
            try:
                self._pending.result()
            except Exception as e:
                print(f"[HF SYNC WARN] upload failed: {e}", flush=True)
            self._pending = None

    def close(self) -> None:
        if self._pending is not None:
            try:
                self._pending.result()
            except Exception as e:
                print(f"[HF SYNC WARN] final upload failed: {e}", flush=True)
            self._pending = None
        if self._exec is not None:
            self._exec.shutdown(wait=True)
            self._exec = None


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float = 1e-5) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + np.cos(np.pi * min(1.0, prog)))


def train_torch(args: argparse.Namespace) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ApexGen25MConfig()
    model = ApexGen25M(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.max_lr, weight_decay=0.05, betas=(0.9, 0.95))

    loader = PerturbMSStage5Loader(
        Path(args.data_root),
        batch_size=args.batch_size,
        max_shards_in_mem=args.max_shards_in_mem,
        augment=True,
    )
    prefetch = PrefetchLoader(loader, buffer_size=4)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_sync = _HFCheckpointSync(args.hf_repo)

    start_step = 0
    resume_p = _resolve_resume_path(args.resume, out_dir, args.hf_repo)
    if resume_p is not None:
        with open(resume_p, "rb") as f:
            st = pickle.load(f)
        if "model_state" in st:
            model.load_state_dict(st["model_state"])
        if "opt_state" in st:
            opt.load_state_dict(st["opt_state"])
        start_step = int(st.get("step", 0))
        print(f"[TORCH RESUME] loaded {resume_p} at step={start_step}", flush=True)

    t0 = time.perf_counter()
    for step in range(start_step + 1, args.steps + 1):
        lr = _cosine_lr(step, args.steps, args.warmup_steps, args.max_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr
        lam_vrex = 0.0 if step < int(0.30 * args.steps) else 0.25

        batch_np = prefetch.next_batch()
        batch_t = {k: torch.from_numpy(v).to(dev) for k, v in batch_np.items()}

        opt.zero_grad(set_to_none=True)
        loss, metrics = model.compute_multitask_loss(batch_t, lam_vrex=lam_vrex)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.log_every == 0 or step == start_step + 1 or step == args.steps:
            dt = time.perf_counter() - t0
            print(
                f"[TORCH step={step}/{args.steps}] lr={lr:.2e} total={metrics['total']:.4f} "
                f"ce={metrics['ce']:.4f} nce={metrics['nce']:.3f} vic={metrics['vic']:.3f} "
                f"form={metrics['form']:.3f} fp={metrics['fp']:.3f} ({(step - start_step)/max(dt,1e-3):.2f} step/s)",
                flush=True,
            )

        is_save = (args.save_every > 0 and step % args.save_every == 0) or step == args.steps
        if is_save:
            ckpt_p = out_dir / "apexgen_25m_stage5.pt"
            torch.save({"model_state": model.state_dict(), "cfg": cfg.__dict__, "steps": step}, ckpt_p)
            state_p = out_dir / "stage5_resume_state.pkl"
            _atomic_pickle_dump(
                {
                    "backend": "torch",
                    "step": step,
                    "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "opt_state": opt.state_dict(),
                },
                state_p,
            )
            prog_p = out_dir / "stage5_progress.json"
            _atomic_json_dump({"step": step, "total_steps": args.steps, "metrics": metrics}, prog_p)
            files = [(ckpt_p, "apexgen_25m_stage5.pt"), (state_p, "stage5_resume_state.pkl"), (prog_p, "stage5_progress.json")]
            if step % 5000 == 0 or step == args.steps:
                files.append((ckpt_p, f"checkpoints/apexgen_25m_stage5_step{step}.pt"))
            hf_sync.submit(files, f"Stage 5 Torch step {step}/{args.steps}", wait=(step == args.steps))

    prefetch.close()
    hf_sync.close()
    print(f"[SAVED] {out_dir / 'apexgen_25m_stage5.pt'}", flush=True)


def train_jax(args: argparse.Namespace) -> None:
    import jax
    import jax.numpy as jnp
    import optax
    from jax.experimental import mesh_utils
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from training.apexgen_25m_jax import FlaxApexGen25M, export_flax_to_pytorch

    n_dev = jax.device_count()
    print(f"[JAX TPU] devices={n_dev} ({jax.devices()[0].platform})", flush=True)
    cfg = ApexGen25MConfig()
    model = FlaxApexGen25M(cfg, dtype=jnp.bfloat16)

    loader = PerturbMSStage5Loader(
        Path(args.data_root),
        batch_size=args.batch_size,
        max_shards_in_mem=args.max_shards_in_mem,
        augment=True,
    )
    prefetch = PrefetchLoader(loader, buffer_size=6)

    init_b = prefetch.next_batch()
    params = model.init(jax.random.PRNGKey(2026), {k: jnp.asarray(v) for k, v in init_b.items()})
    lr_sched = optax.warmup_cosine_decay_schedule(
        init_value=1e-5, peak_value=args.max_lr, warmup_steps=args.warmup_steps,
        decay_steps=max(1, args.steps - args.warmup_steps), end_value=1e-5,
    )
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(lr_sched, weight_decay=0.05, b1=0.9, b2=0.95))
    opt_state = tx.init(params)

    devices = mesh_utils.create_device_mesh((n_dev,))
    mesh = Mesh(devices, axis_names=("dp",))
    rep_sharding = NamedSharding(mesh, P())
    data_sharding = NamedSharding(mesh, P("dp"))

    params = jax.device_put(params, rep_sharding)
    opt_state = jax.device_put(opt_state, rep_sharding)
    ema_params = params
    swa_params = None
    swa_count = 0

    def loss_fn(p, batch, lam_vrex):
        out = model.apply(p, batch)
        logits = out["logits"].astype(jnp.float32)
        tgt = batch["target_ids"]
        lmask = batch["loss_mask"].astype(jnp.float32)

        # Length-normalized CE with 0.03 label smoothing
        V = logits.shape[-1]
        log_p = jax.nn.log_softmax(logits, axis=-1)
        one_hot = jax.nn.one_hot(tgt, V)
        smooth = one_hot * 0.97 + (0.03 / V)
        tok_ce = -jnp.sum(smooth * log_p, axis=-1)
        per_mol_ce = jnp.sum(tok_ce * lmask, axis=-1) / jnp.maximum(jnp.sum(lmask, axis=-1), 1.0)
        loss_ce = jnp.mean(per_mol_ce)

        # Hyperspherical InfoNCE
        ze, zd = out["z_enc_sphere"], out["z_dec_sphere"]
        B = ze.shape[0]
        sim = jnp.matmul(ze, zd.T) / 0.07
        lbl = jnp.arange(B)
        nce_a = -jnp.mean(jnp.sum(jax.nn.one_hot(lbl, B) * jax.nn.log_softmax(sim, axis=-1), axis=-1))
        nce_b = -jnp.mean(jnp.sum(jax.nn.one_hot(lbl, B) * jax.nn.log_softmax(sim.T, axis=-1), axis=-1))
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
            cnt = jnp.maximum(jnp.sum(tm), 1.0)
            t_means.append(jnp.sum(per_mol_ce * tm) / cnt)
        loss_vrex = jnp.var(jnp.stack(t_means))

        # Formula + RDBE + FP-4263
        tc = jnp.clip(batch["target_counts_10"], 0, 63)
        flp = jax.nn.log_softmax(out["aux_elem_logits"], axis=-1)
        loss_form = -jnp.mean(jnp.sum(jax.nn.one_hot(tc, 64) * flp, axis=-1))
        diff_r = jnp.abs(out["aux_rdbe"] - batch["target_rdbe"])
        loss_rdbe = jnp.mean(jnp.where(diff_r < 1.0, 0.5 * diff_r * diff_r, diff_r - 0.5))
        loss_fp = jnp.mean(optax.sigmoid_binary_cross_entropy(out["aux_fp_logits"], batch["fp_4263"]))

        total = loss_ce + 0.25 * loss_nce + 0.10 * loss_vic + lam_vrex * loss_vrex + 0.15 * loss_form + 0.05 * loss_rdbe + 0.20 * loss_fp
        return total, {"total": total, "ce": loss_ce, "nce": loss_nce, "form": loss_form, "fp": loss_fp}

    @jax.jit
    def train_step(p, ema_p, opt_st, batch, lam_vrex):
        (loss_v, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(p, batch, lam_vrex)
        updates, new_opt_st = tx.update(grads, opt_st, p)
        new_p = optax.apply_updates(p, updates)
        new_ema = jax.tree_util.tree_map(lambda e, x: 0.999 * e + 0.001 * x, ema_p, new_p)
        return new_p, new_ema, new_opt_st, metrics

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_sync = _HFCheckpointSync(args.hf_repo)

    start_step = 0
    resume_p = _resolve_resume_path(args.resume, out_dir, args.hf_repo)
    if resume_p is not None:
        with open(resume_p, "rb") as f:
            st = pickle.load(f)
        if st.get("backend") == "jax":
            params = jax.tree_util.tree_map(
                lambda ref, v: jax.device_put(np.asarray(v, dtype=ref.dtype), rep_sharding),
                params,
                st["params"],
            )
            ema_params = jax.tree_util.tree_map(
                lambda ref, v: jax.device_put(np.asarray(v, dtype=ref.dtype), rep_sharding),
                ema_params,
                st["ema_params"],
            )
            opt_state = jax.tree_util.tree_map(
                lambda ref, v: jax.device_put(np.asarray(v, dtype=ref.dtype), rep_sharding)
                if hasattr(ref, "dtype") else v,
                opt_state,
                st["opt_state"],
            )
            swa_params = st.get("swa_params", None)
            swa_count = int(st.get("swa_count", 0))
            start_step = int(st.get("step", 0))
            print(f"[JAX RESUME] loaded {resume_p} at step={start_step} (swa_count={swa_count})", flush=True)

    t0 = time.perf_counter()
    last_metrics: dict[str, float] = {}

    for step in range(start_step + 1, args.steps + 1):
        lam_vrex = jnp.asarray(0.0 if step < int(0.30 * args.steps) else 0.25, dtype=jnp.float32)
        b_np = prefetch.next_batch()
        b_jax = {k: jax.device_put(jnp.asarray(v), data_sharding) for k, v in b_np.items()}
        params, ema_params, opt_state, metrics = train_step(params, ema_params, opt_state, b_jax, lam_vrex)

        if step >= int(0.80 * args.steps) and step % 50 == 0:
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
                f"[TPU step={step}/{args.steps}] total={m_cpu['total']:.4f} ce={m_cpu['ce']:.4f} "
                f"nce={m_cpu['nce']:.3f} form={m_cpu['form']:.3f} fp={m_cpu['fp']:.3f} ({(step - start_step)/max(dt,1e-3):.2f} step/s)",
                flush=True,
            )

        is_save = (args.save_every > 0 and step % args.save_every == 0) or step == args.steps
        if is_save:
            export_p = swa_params if (swa_params is not None and step == args.steps) else jax.device_get(ema_params)
            pt_path = out_dir / "apexgen_25m_stage5.pt"
            export_flax_to_pytorch(export_p, cfg, str(pt_path))
            state_p = out_dir / "stage5_resume_state.pkl"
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
            prog_p = out_dir / "stage5_progress.json"
            dt = time.perf_counter() - t0
            _atomic_json_dump(
                {
                    "step": step,
                    "total_steps": args.steps,
                    "steps_per_sec": round((step - start_step) / max(dt, 1e-3), 3),
                    "swa_count": swa_count,
                    "metrics": last_metrics,
                },
                prog_p,
            )
            files = [
                (pt_path, "apexgen_25m_stage5.pt"),
                (state_p, "stage5_resume_state.pkl"),
                (prog_p, "stage5_progress.json"),
            ]
            if step % 5000 == 0 or step == args.steps:
                files.append((pt_path, f"checkpoints/apexgen_25m_stage5_step{step}.pt"))
            hf_sync.submit(files, f"Stage 5 JAX TPU step {step}/{args.steps}", wait=(step == args.steps))
            print(f"[CHECKPOINT SAVED] step={step} -> {pt_path}", flush=True)

    prefetch.close()
    hf_sync.close()
    print(f"[EXPORTED PURE PYTORCH] {out_dir / 'apexgen_25m_stage5.pt'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["jax", "torch"], default="jax")
    ap.add_argument("--data-root", type=str, default="perturbms_25m/final")
    ap.add_argument("--out-dir", type=str, default="foundation_checkpoints/stage5_apexgen25m")
    ap.add_argument("--steps", type=int, default=35000)
    ap.add_argument("--warmup-steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--max-lr", type=float, default=1.2e-3)
    ap.add_argument("--max-shards-in-mem", type=int, default=10)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--hf-repo", type=str, default="")
    ap.add_argument("--resume", type=str, default="auto")
    args = ap.parse_args()
    if args.backend == "jax":
        train_jax(args)
    else:
        train_torch(args)


if __name__ == "__main__":
    main()
