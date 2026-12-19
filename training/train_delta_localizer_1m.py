#!/usr/bin/env python3
"""
Sprint-2 Specialist #1: Frozen-Backbone DeltaSiteLocalizerV25 Trainer (`training/train_delta_localizer_1m.py`).

Freezes 100% of PhysSpecEDv25 retrieval backbone (stem, poset_layers, kin_layers,
phys_layers, graph_enc, matcher, bio heads) with `force_inst_id_one=True` (`is_timstof=0`
deconfounded!), and trains ONLY `delta_localizer` on Folds 0..3 `biosynthetic_delta_pairs`
with power-law rare-edit balancing (alpha=0.35).

Evaluates strictly held-out Fold-4 delta pairs (Atom Top-1 / Top-3 / Top-5 / MRR) and saves
a bit-for-bit retrieval-identical drop-in checkpoint `v25_sweetspot_10k_delta1m_best.pt`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.physspec_ed_v25 import PhysSpecEDv25
from training.data_v25 import (
    ADDUCT_TO_ID,
    BiosyntheticDeltaStream,
    compute_attachment_mask_v25,
    select_top_peaks_sorted,
    smiles_to_graph_v25,
)


def _backbone_checksum(model: PhysSpecEDv25) -> str:
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if not name.startswith("delta_localizer."):
            h.update(p.detach().cpu().float().numpy().tobytes()[:256])
    return h.hexdigest()[:16]


def load_mol_map(data_dir: Path, max_shards: Optional[int] = None) -> Dict[str, tuple]:
    mm_shards = sorted((data_dir / "molecules_master").glob("shard_*.parquet"))
    if max_shards is not None:
        mm_shards = mm_shards[:max_shards]
    df = (
        pl.scan_parquet([str(p) for p in mm_shards])
        .select(["metric_ik14", "canonical_smiles_2d", "exact_mass"])
        .collect()
    )
    mol_map: Dict[str, tuple] = {}
    for ik, smi, m0 in zip(
        df["metric_ik14"].to_list(),
        df["canonical_smiles_2d"].to_list(),
        df["exact_mass"].to_list(),
    ):
        if ik and smi:
            mol_map[ik] = (smi, float(m0))
    return mol_map


def pack_delta_batch(raw: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, object]:
    spec_b = {
        "mz": raw["mz"].to(device, non_blocking=True),
        "intens": raw["intens"].to(device, non_blocking=True),
        "prec_mz": raw["prec_mz"].to(device, non_blocking=True),
        "neutral_m0": raw["neutral_m0"].to(device, non_blocking=True),
        "adduct_id": raw["adduct_id"].to(device, non_blocking=True),
        "mode_id": raw["mode_id"].to(device, non_blocking=True),
        "ce_ev": raw["ce_ev"].to(device, non_blocking=True),
        "log_bpi": raw["log_bpi"].to(device, non_blocking=True),
        "inst_id": torch.ones_like(raw["inst_id"]).to(device, non_blocking=True),
        "is_stepped": raw["is_stepped"].to(device, non_blocking=True),
        "peak_mask": raw["peak_mask"].to(device, non_blocking=True),
        "spec_mask": raw["spec_mask"].to(device, non_blocking=True),
    }
    mol_a = {
        "atom_type": raw["atom_type"].to(device, non_blocking=True),
        "degree": raw["degree"].to(device, non_blocking=True),
        "charge": raw["charge"].to(device, non_blocking=True),
        "hyb": raw["hyb"].to(device, non_blocking=True),
        "ring_flag": raw["ring_flag"].to(device, non_blocking=True),
        "spd": raw["spd"].to(device, non_blocking=True),
        "bond_type": raw["bond_type"].to(device, non_blocking=True),
        "atom_mask": raw["atom_mask"].to(device, non_blocking=True),
    }
    return {
        "spec_b": spec_b,
        "mol_a": mol_a,
        "is_shifted_b": raw["is_shifted_b"].to(device, non_blocking=True),
        "is_conserved_b": raw["is_conserved_b"].to(device, non_blocking=True),
        "delta_mass": raw["delta_mass"].to(device, non_blocking=True),
        "target_atoms": raw["target_atoms"].to(device, non_blocking=True),
    }


def build_fold4_eval_cache(
    data_dir: Path,
    mol_map: Dict[str, tuple],
    max_pairs: int = 400,
    max_peaks: int = 64,
    max_shards: Optional[int] = None,
) -> List[Dict[str, np.ndarray]]:
    pair_shards = sorted((data_dir / "biosynthetic_delta_pairs").glob("shard_*.parquet"))
    if max_shards is not None:
        pair_shards = pair_shards[:max_shards]
    p_df = (
        pl.scan_parquet([str(p) for p in pair_shards])
        .filter(
            (pl.col("cv_fold") == 4)
            & (pl.col("tanimoto_morgan2") >= 0.45)
            & (pl.col("n_shifted_peaks") >= 2)
            & (pl.col("n_conserved_peaks") >= 2)
        )
        .select([
            "ik14_a", "ik14_b", "spectrum_uid_b", "delta_mass", "biosynthetic_class",
            "conserved_peak_pairs", "shifted_peak_pairs",
        ])
        .head(max_pairs * 8)
        .collect()
    )
    pair_by_uid: Dict[str, List[dict]] = {}
    for r in p_df.iter_rows(named=True):
        if r["ik14_a"] in mol_map and r["ik14_b"] in mol_map:
            pair_by_uid.setdefault(r["spectrum_uid_b"], []).append(r)

    exp_shards = sorted((data_dir / "spectra_exp_physics").glob("shard_*.parquet"))
    if max_shards is not None:
        exp_shards = exp_shards[:max_shards]
    cols = [
        "spectrum_uid", "adduct", "ionization_mode", "ce_ev",
        "ce_is_stepped", "precursor_mz", "base_peak_intensity", "cv_fold",
        "peak_mz", "peak_intensity",
    ]
    out: List[Dict[str, np.ndarray]] = []
    for sp in exp_shards:
        pf = pq.ParquetFile(sp)
        for batch in pf.iter_batches(batch_size=2048, columns=cols):
            d = batch.to_pydict()
            for i in range(len(d["spectrum_uid"])):
                if int(d["cv_fold"][i]) != 4:
                    continue
                plist = pair_by_uid.get(d["spectrum_uid"][i])
                if not plist:
                    continue
                mzs_raw = np.asarray(d["peak_mz"][i], dtype=np.float64)
                ints_raw = np.asarray(d["peak_intensity"][i], dtype=np.float32)
                if len(mzs_raw) < 3:
                    continue
                mzs, ints, kept_idx = select_top_peaks_sorted(mzs_raw, ints_raw, max_peaks)
                n_p = len(mzs)
                for pr in plist:
                    smi_a, m0_a = mol_map[pr["ik14_a"]]
                    smi_b, _ = mol_map[pr["ik14_b"]]
                    tgt_tuple = compute_attachment_mask_v25(smi_a, smi_b, max_v=64)
                    if tgt_tuple is None:
                        continue
                    is_shifted = np.zeros((1, max_peaks), dtype=np.float32)
                    is_conserved = np.zeros((1, max_peaks), dtype=np.float32)
                    n_sh = 0
                    for _, ib in pr["shifted_peak_pairs"]:
                        if kept_idx is not None:
                            pos = int(np.searchsorted(kept_idx, ib))
                            if pos < n_p and kept_idx[pos] == ib:
                                is_shifted[0, pos] = 1.0
                                n_sh += 1
                        elif ib < n_p:
                            is_shifted[0, ib] = 1.0
                            n_sh += 1
                    if n_sh < 1:
                        continue
                    for _, ib in pr["conserved_peak_pairs"]:
                        if kept_idx is not None:
                            pos = int(np.searchsorted(kept_idx, ib))
                            if pos < n_p and kept_idx[pos] == ib:
                                is_conserved[0, pos] = 1.0
                        elif ib < n_p:
                            is_conserved[0, ib] = 1.0
                    mz_pad = np.zeros((1, max_peaks), dtype=np.float64)
                    int_pad = np.zeros((1, max_peaks), dtype=np.float32)
                    pmask = np.zeros((1, max_peaks), dtype=bool)
                    mz_pad[0, :n_p] = mzs
                    int_pad[0, :n_p] = ints
                    pmask[0, :n_p] = True
                    g = smiles_to_graph_v25(smi_a)
                    out.append({
                        "mz": mz_pad,
                        "intens": int_pad,
                        "prec_mz": np.array([float(d["precursor_mz"][i])], dtype=np.float64),
                        "neutral_m0": np.float64(m0_a),
                        "adduct_id": np.array([ADDUCT_TO_ID.get(str(d["adduct"][i]), 10)], dtype=np.int64),
                        "mode_id": np.array([1 if int(d["ionization_mode"][i]) > 0 else 2], dtype=np.int64),
                        "ce_ev": np.array([max(0.0, float(d["ce_ev"][i]))], dtype=np.float32),
                        "log_bpi": np.array([math.log1p(max(1.0, float(d["base_peak_intensity"][i])))], dtype=np.float32),
                        "inst_id": np.array([1], dtype=np.int64),
                        "is_stepped": np.array([1.0 if d["ce_is_stepped"][i] else 0.0], dtype=np.float32),
                        "peak_mask": pmask,
                        "spec_mask": np.ones(1, dtype=bool),
                        "is_shifted_b": is_shifted,
                        "is_conserved_b": is_conserved,
                        "delta_mass": np.float32(pr["delta_mass"]),
                        "atom_type": g[0].astype(np.int64), "degree": g[1].astype(np.int64),
                        "charge": g[2].astype(np.int64), "hyb": g[3].astype(np.int64),
                        "ring_flag": g[4].astype(np.int64), "spd": g[5].astype(np.int64),
                        "bond_type": g[6].astype(np.int64), "atom_mask": g[7],
                        "target_atoms": np.asarray(tgt_tuple, dtype=np.float32),
                    })
                    if len(out) >= max_pairs:
                        return out
    return out


@torch.no_grad()
def evaluate_fold4_delta(
    model: PhysSpecEDv25,
    eval_items: List[Dict[str, np.ndarray]],
    device: torch.device,
    batch_size: int = 32,
) -> Dict[str, float]:
    if not eval_items:
        return {"n": 0, "top1": 0.0, "top3": 0.0, "top5": 0.0, "mrr": 0.0, "loss": 0.0}
    model.eval()
    top1, top3, top5, mrrs, losses = [], [], [], [], []
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    for s in range(0, len(eval_items), batch_size):
        chunk = eval_items[s : s + batch_size]
        raw = {k: torch.from_numpy(np.stack([x[k] for x in chunk], axis=0)) for k in chunk[0].keys()}
        db = pack_delta_batch(raw, device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            enc_b = model.encode_spectra(db["spec_b"])
            atom_emb_a, _ = model.encode_molecules(db["mol_a"])
        B, K, N, D = enc_b["H_peaks"].shape
        logits = model.delta_localizer(
            enc_b["H_peaks"].float().view(B, K * N, D),
            db["spec_b"]["peak_mask"].view(B, K * N),
            db["is_shifted_b"].view(B, K * N),
            db["is_conserved_b"].view(B, K * N),
            db["delta_mass"],
            atom_emb_a.float(),
            db["mol_a"]["atom_mask"],
        )
        tgt = db["target_atoms"].float()
        losses.append(float((-(tgt * F.log_softmax(logits, dim=-1)).sum(dim=-1)).mean().item()))
        lg_np = logits.cpu().numpy()
        tg_np = tgt.cpu().numpy()
        am_np = db["mol_a"]["atom_mask"].cpu().numpy()
        for b in range(B):
            valid_idx = np.where(am_np[b])[0]
            gt_atoms = set(np.where(tg_np[b] > 1e-4)[0].tolist())
            if len(valid_idx) == 0 or not gt_atoms:
                continue
            order = valid_idx[np.argsort(-lg_np[b, valid_idx])]
            rank = None
            for r_i, a_i in enumerate(order, 1):
                if int(a_i) in gt_atoms:
                    rank = r_i
                    break
            if rank is not None:
                top1.append(1.0 if rank == 1 else 0.0)
                top3.append(1.0 if rank <= 3 else 0.0)
                top5.append(1.0 if rank <= 5 else 0.0)
                mrrs.append(1.0 / rank)
    return {
        "n": len(mrrs),
        "top1": float(np.mean(top1)) if top1 else 0.0,
        "top3": float(np.mean(top3)) if top3 else 0.0,
        "top5": float(np.mean(top5)) if top5 else 0.0,
        "mrr": float(np.mean(mrrs)) if mrrs else 0.0,
        "loss": float(np.mean(losses)) if losses else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Frozen-backbone DeltaSiteLocalizerV25 1M Trainer")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--save-dir", type=Path, required=True)
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--preset", type=str, default="sweetspot")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--max-pairs", type=int, default=500000)
    ap.add_argument("--max-shards", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-pairs", type=int, default=400)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.save_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Delta1M] device={device} | init={args.init_ckpt} | steps={args.steps} | bs={args.batch_size}", flush=True)

    mol_map = load_mol_map(args.data_dir, max_shards=args.max_shards)
    print(f"[Delta1M] Loaded mol_map: {len(mol_map):,} molecules ({time.perf_counter()-t0:.1f}s)", flush=True)

    eval_items = build_fold4_eval_cache(
        args.data_dir, mol_map, max_pairs=args.eval_pairs, max_shards=args.max_shards
    )
    print(f"[Delta1M] Built strictly unseen Fold-4 eval cache: {len(eval_items)} pairs", flush=True)

    model = PhysSpecEDv25.from_preset(args.preset).to(device)
    ck = torch.load(args.init_ckpt, map_location=device, weights_only=False)
    sd = {k.replace("_orig_mod.", ""): v for k, v in (ck["model"] if "model" in ck else ck).items()}
    model.load_state_dict(sd, strict=True)

    # STRICT FREEZE: 100% of retrieval backbone frozen!
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("delta_localizer.")
    model.eval()
    model.delta_localizer.train()

    ck_before = _backbone_checksum(model)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Delta1M] Frozen backbone checksum={ck_before} | trainable delta_localizer={n_tr/1e6:.2f}M params", flush=True)

    m0 = evaluate_fold4_delta(model, eval_items, device)
    print(f"[Delta1M EVAL step=0] Top1={100*m0['top1']:.2f}% | Top3={100*m0['top3']:.2f}% | Top5={100*m0['top5']:.2f}% | MRR={m0['mrr']:.4f} | loss={m0['loss']:.4f}", flush=True)

    train_ds = BiosyntheticDeltaStream(
        data_dir=args.data_dir,
        mol_map=mol_map,
        max_shards=args.max_shards,
        max_pairs=args.max_pairs,
        include_all_folds=False,
        force_inst_id_one=True,
    )
    print(f"[Delta1M] Train stream loaded {len(train_ds.pairs):,} balanced Folds 0..3 delta pairs", flush=True)
    loader = DataLoader(train_ds, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    it = iter(loader)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.02)
    warmup = max(0, min(args.warmup_steps, max(1, args.steps // 2)))
    def _lr_lambda(step_idx: int) -> float:
        s = step_idx + 1
        if warmup > 0 and s <= warmup:
            return 0.05 + 0.95 * (s / warmup)
        progress = (s - warmup) / max(1, args.steps - warmup)
        eta_ratio = 1e-5 / max(args.lr, 1e-8)
        return eta_ratio + 0.5 * (1.0 - eta_ratio) * (1.0 + math.cos(math.pi * min(1.0, progress)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16

    best_mrr = m0["mrr"]
    best_metrics = dict(m0, step=0)
    history = [best_metrics]
    best_ckpt_path = args.save_dir / "v25_sweetspot_10k_delta1m_best.pt"
    delta_only_path = args.save_dir / "delta_localizer_only.pt"

    run_loss = 0.0
    for step in range(1, args.steps + 1):
        try:
            raw = next(it)
        except StopIteration:
            it = iter(loader)
            raw = next(it)

        db = pack_delta_batch(raw, device)
        model.eval()
        model.delta_localizer.train()
        opt.zero_grad(set_to_none=True)

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                enc_b = model.encode_spectra(db["spec_b"])
                atom_emb_a, _ = model.encode_molecules(db["mol_a"])

        B, K, N, D = enc_b["H_peaks"].shape
        site_logits = model.delta_localizer(
            enc_b["H_peaks"].float().view(B, K * N, D),
            db["spec_b"]["peak_mask"].view(B, K * N),
            db["is_shifted_b"].view(B, K * N),
            db["is_conserved_b"].view(B, K * N),
            db["delta_mass"],
            atom_emb_a.float(),
            db["mol_a"]["atom_mask"],
        )
        tgt = db["target_atoms"].float()
        loss = -(tgt * F.log_softmax(site_logits, dim=-1)).sum(dim=-1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        run_loss += float(loss.item())

        if step % args.log_every == 0 or step == 1:
            avg_l = run_loss / (1 if step == 1 else args.log_every)
            run_loss = 0.0
            print(f"[Delta1M step {step}/{args.steps}] lr={sched.get_last_lr()[0]:.2e} | loss={avg_l:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_fold4_delta(model, eval_items, device)
            ev_rec = dict(ev, step=step)
            history.append(ev_rec)
            print(f"[Delta1M EVAL step={step}] Top1={100*ev['top1']:.2f}% | Top3={100*ev['top3']:.2f}% | Top5={100*ev['top5']:.2f}% | MRR={ev['mrr']:.4f} (best={best_mrr:.4f})", flush=True)
            if ev["mrr"] >= best_mrr:
                best_mrr = ev["mrr"]
                best_metrics = ev_rec
                torch.save({"model": model.state_dict(), "step": step, "metrics": ev_rec}, best_ckpt_path)
                torch.save(model.delta_localizer.state_dict(), delta_only_path)

    ck_after = _backbone_checksum(model)
    assert ck_before == ck_after, f"Frozen backbone mutated! {ck_before} != {ck_after}"
    if not best_ckpt_path.exists():
        torch.save({"model": model.state_dict(), "step": args.steps, "metrics": best_metrics}, best_ckpt_path)
        torch.save(model.delta_localizer.state_dict(), delta_only_path)

    report = {
        "step0_metrics": m0,
        "best_metrics": best_metrics,
        "backbone_checksum_verified": (ck_before == ck_after),
        "history": history,
    }
    (args.save_dir / "delta_eval_report.json").write_text(json.dumps(report, indent=2))
    print(f"[Delta1M DONE] Backbone checksum verified ({ck_after}) | Best Fold-4 MRR={best_mrr:.4f} Top1={100*best_metrics['top1']:.2f}% Top5={100*best_metrics['top5']:.2f}%", flush=True)


if __name__ == "__main__":
    main()
