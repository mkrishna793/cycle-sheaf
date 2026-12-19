#!/usr/bin/env python3
"""
Phase-2 Curated Dual-Foundation & Hard-Isomer Cache Builder
===========================================================
Builds a strict zero-leak (`cv_fold != 4` asserted) `.npz` cache containing:
  - 60% Hard Formula-Matched Isomer Arenas (`isomer_arenas_class2`)
  - 40% Diverse Multi-Mass & Rare-Scaffold Class-B Spectra (`perturb_spectra` + transitions)

Extracts frozen zero-leak teacher representations in mini-batches (`batch_size=32`):
  - `PhysSpec-ED v2.5` (`v25_sweetspot_10k_best.pt`, `inst_id=1` locked):
      `m1_z [N, 640]`, `m1_fp_pred [N, 4263]`, `m1_elem_pred [N, 10]`
  - `CycleSheaf-MS v3 Stage-4 SWA` (`cyclesheaf_v3_deep_stage4_swa.pt`):
      `cs_z [N, 512]`, `cs_h [N, 64, 512]`, `cs_elem_pred [N, 10]`
  - 1:1 Peak-Aligned Spectrum Inputs (`peak_mz`, `peak_int`, `peak_mask` directly from `s_cs`)
  - Positive SMILES (`smi_pos`), Same-Formula Hard Negative (`smi_neg`), Edit Seed (`smi_seed`)
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "latest_code_v19") not in sys.path:
    sys.path.insert(0, str(ROOT / "latest_code_v19"))

from models import apexgen_25m_vocab as av  # noqa: E402
from training.perturbms_stage5_loader import ADDUCT_TO_ID  # noqa: E402

_TIER_MAP = {"M1": 0, "M2": 1, "M3": 2, "M4": 3, "M5": 3}


def _ensure_ckpt(local_path: Path, hf_repo: str, hf_filename: str) -> Path:
    if local_path.exists():
        return local_path
    from huggingface_hub import hf_hub_download

    local_path.parent.mkdir(parents=True, exist_ok=True)
    dl = hf_hub_download(
        repo_id=hf_repo,
        filename=hf_filename,
        repo_type="model",
        local_dir=str(local_path.parent),
    )
    return Path(dl)


def _stack_dicts(dicts: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    keys = dicts[0].keys()
    out: Dict[str, torch.Tensor] = {}
    for k in keys:
        ts = [d[k] for d in dicts]
        if ts[0].ndim == 3:
            max_k = max(t.shape[1] for t in ts)
            if any(t.shape[1] != max_k for t in ts):
                padded = []
                for t in ts:
                    if t.shape[1] < max_k:
                        pad_shape = (t.shape[0], max_k - t.shape[1], *t.shape[2:])
                        t = torch.cat([t, torch.zeros(pad_shape, dtype=t.dtype, device=t.device)], dim=1)
                    padded.append(t)
                ts = padded
        elif ts[0].ndim == 2 and k in {"prec_mz", "adduct_id", "mode_id", "ce_ev", "log_bpi", "inst_id", "is_stepped", "spec_mask"}:
            max_k = max(t.shape[1] for t in ts)
            if any(t.shape[1] != max_k for t in ts):
                padded = []
                for t in ts:
                    if t.shape[1] < max_k:
                        pad_shape = (t.shape[0], max_k - t.shape[1])
                        t = torch.cat([t, torch.zeros(pad_shape, dtype=t.dtype, device=t.device)], dim=1)
                    padded.append(t)
                ts = padded
        out[k] = torch.cat(ts, dim=0)
    return out


def _save_smoke_dummy_cache(cache_dir: Path, n_samples: int = 32) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    smis = [
        ("CCO", "COC", "CC"),
        ("COc1ccccc1", "Cc1ccccc1O", "c1ccccc1"),
        ("CC(=O)Oc1ccccc1C(=O)O", "COc1cc(C(=O)O)ccc1O", "Oc1ccccc1C(=O)O"),
        ("Nc1ccc(O)cc1", "Oc1cccc(N)c1", "c1ccc(O)cc1"),
    ]
    P = 64
    peak_mz = rng.uniform(55.0, 320.0, (n_samples, P)).astype(np.float32)
    peak_int = rng.uniform(0.05, 1.0, (n_samples, P)).astype(np.float32)
    peak_mask = np.ones((n_samples, P), dtype=bool)
    pos = np.array([smis[i % len(smis)][0] for i in range(n_samples)], dtype=object)
    neg = np.array([smis[i % len(smis)][1] for i in range(n_samples)], dtype=object)
    seed = np.array([smis[i % len(smis)][2] for i in range(n_samples)], dtype=object)
    counts = np.zeros((n_samples, 10), dtype=np.int16)
    counts[:, 0] = 7
    counts[:, 1] = 8
    counts[:, 3] = 2
    np.savez_compressed(
        cache_dir / "phase2_shard_0000.npz",
        peak_mz=peak_mz,
        peak_int=peak_int,
        peak_mask=peak_mask,
        prec_mz=np.full((n_samples,), 181.08, dtype=np.float32),
        neutral_m0=np.full((n_samples,), 180.07, dtype=np.float32),
        adduct_id=np.zeros((n_samples,), dtype=np.int32),
        mode_id=np.ones((n_samples,), dtype=np.int32),
        ce_ev=np.full((n_samples,), 25.0, dtype=np.float32),
        m1_z=rng.normal(0.0, 0.25, (n_samples, 640)).astype(np.float16),
        m1_fp_pred=rng.uniform(0.0, 1.0, (n_samples, 4263)).astype(np.float16),
        m1_elem_pred=counts,
        cs_z=rng.normal(0.0, 0.25, (n_samples, 512)).astype(np.float16),
        cs_h=rng.normal(0.0, 0.25, (n_samples, P, 512)).astype(np.float16),
        cs_elem_pred=counts,
        smi_pos=pos,
        smi_neg=neg,
        smi_seed=seed,
        target_counts_10=counts,
        target_rdbe=np.full((n_samples,), 4.0, dtype=np.float32),
        tier_id=np.array([i % 4 for i in range(n_samples)], dtype=np.int32),
    )
    print(f"[SMOKE CACHE] wrote {n_samples} samples -> {cache_dir / 'phase2_shard_0000.npz'}", flush=True)


def _collect_curated_records(data_root: Path, max_samples: int, seed: int = 2026) -> List[dict]:
    rng = np.random.default_rng(seed)

    # 1. Load molecules (strictly cv_fold != 4)
    mol_files = sorted((data_root / "perturb_molecules").glob("*.parquet"))
    mol_df = pl.concat([
        pl.read_parquet(p, columns=["metric_ik14", "canonical_smiles_2d", "formula", "atom_counts", "rdbe", "cv_fold"])
        for p in mol_files
    ]).filter(pl.col("cv_fold") != 4)
    assert int(mol_df.filter(pl.col("cv_fold") == 4).height) == 0, "Zero-leak violation in perturb_molecules!"

    ik_to_mol: Dict[str, Tuple[str, str, List[int], float]] = {}
    formula_to_iks: Dict[str, List[str]] = {}
    for row in mol_df.iter_rows(named=True):
        ik = row["metric_ik14"]
        smi = row["canonical_smiles_2d"]
        form = row["formula"]
        if not ik or not smi or len(smi) > av.MAX_SEQ_LEN - 8:
            continue
        ik_to_mol[ik] = (smi, form, list(row["atom_counts"]), float(row["rdbe"]))
        formula_to_iks.setdefault(form, []).append(ik)

    # 2. Load spectra index (strictly cv_fold != 4)
    spec_files = sorted((data_root / "perturb_spectra").glob("*.parquet"))
    uid_to_spec: Dict[str, dict] = {}
    ik_to_uids: Dict[str, List[str]] = {}
    all_uids: List[str] = []
    for p in spec_files:
        sdf = pl.read_parquet(
            p,
            columns=[
                "spec_uid", "metric_ik14", "spec_tier", "adduct",
                "ionization_mode", "ce_ev", "precursor_mz", "neutral_mass",
                "peak_mz", "peak_intensity", "cv_fold",
            ],
        ).filter(pl.col("cv_fold") != 4)
        assert int(sdf.filter(pl.col("cv_fold") == 4).height) == 0, "Zero-leak violation in perturb_spectra!"
        for row in sdf.iter_rows(named=True):
            ik = row["metric_ik14"]
            if ik not in ik_to_mol or not row["peak_mz"]:
                continue
            uid = row["spec_uid"]
            uid_to_spec[uid] = {
                "spec_uid": uid,
                "ik14": ik,
                "tier_id": _TIER_MAP.get(str(row["spec_tier"]), 1),
                "adduct": str(row["adduct"] or "[M+H]+"),
                "ionization_mode": int(row["ionization_mode"]),
                "ce_ev": float(row["ce_ev"] or 25.0),
                "prec_mz": float(row["precursor_mz"]),
                "neutral_m0": float(row["neutral_mass"]),
                "peak_mz": row["peak_mz"],
                "peak_intensity": row["peak_intensity"],
            }
            ik_to_uids.setdefault(ik, []).append(uid)
            all_uids.append(uid)

    # 3. Load transition edit neighbors (cv_fold != 4)
    dst_to_src_ik: Dict[str, str] = {}
    tr_files = sorted((data_root / "perturb_transitions_25m").glob("*.parquet"))
    for p in tr_files[:40]:
        tdf = pl.read_parquet(p, columns=["ik14_src", "ik14_dst", "cv_fold"]).filter(pl.col("cv_fold") != 4)
        for row in tdf.iter_rows(named=True):
            if row["ik14_src"] in ik_to_mol and row["ik14_dst"] in ik_to_mol and row["ik14_src"] != row["ik14_dst"]:
                dst_to_src_ik.setdefault(row["ik14_dst"], row["ik14_src"])

    # 4. 60% Hard Formula-Matched Isomer Arenas (cv_fold != 4)
    n_arena_target = int(0.60 * max_samples)
    records: List[dict] = []
    arena_files = sorted((data_root / "isomer_arenas_class2").glob("*.parquet"))
    for p in arena_files:
        adf = pl.read_parquet(p, columns=["anchor_ik14", "anchor_spec_uid", "twin_ik14s", "cv_fold"]).filter(pl.col("cv_fold") != 4)
        assert int(adf.filter(pl.col("cv_fold") == 4).height) == 0, "Zero-leak violation in isomer_arenas_class2!"
        rows = list(adf.iter_rows(named=True))
        rng.shuffle(rows)
        for row in rows:
            if len(records) >= n_arena_target:
                break
            uid = row["anchor_spec_uid"]
            ik_pos = row["anchor_ik14"]
            twins = row["twin_ik14s"] or []
            if uid not in uid_to_spec or ik_pos not in ik_to_mol or not twins:
                continue
            ik_neg = next((t for t in twins if t in ik_to_mol and t != ik_pos), None)
            if ik_neg is None:
                continue
            smi_pos, _, counts, rdbe = ik_to_mol[ik_pos]
            smi_neg = ik_to_mol[ik_neg][0]
            seed_ik = twins[1] if len(twins) > 1 and twins[1] in ik_to_mol else ik_neg
            smi_seed = ik_to_mol[seed_ik][0]
            records.append({
                **uid_to_spec[uid],
                "smi_pos": smi_pos,
                "smi_neg": smi_neg,
                "smi_seed": smi_seed,
                "counts": counts,
                "rdbe": rdbe,
            })

    # 5. 40% Diverse Multi-Mass & Class-B Spectra (cv_fold != 4)
    rng.shuffle(all_uids)
    for uid in all_uids:
        if len(records) >= max_samples:
            break
        sp = uid_to_spec[uid]
        ik_pos = sp["ik14"]
        smi_pos, form, counts, rdbe = ik_to_mol[ik_pos]
        same_f = [k for k in formula_to_iks.get(form, []) if k != ik_pos]
        if not same_f:
            continue
        ik_neg = same_f[int(rng.integers(0, len(same_f)))]
        smi_neg = ik_to_mol[ik_neg][0]
        src_ik = dst_to_src_ik.get(ik_pos, ik_neg)
        smi_seed = ik_to_mol.get(src_ik, (smi_neg,))[0]
        records.append({
            **sp,
            "smi_pos": smi_pos,
            "smi_neg": smi_neg,
            "smi_seed": smi_seed,
            "counts": counts,
            "rdbe": rdbe,
        })

    rng.shuffle(records)
    print(f"[COLLECT] curated={len(records)} records (arena_target={n_arena_target}, total_target={max_samples})", flush=True)
    return records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="perturbms_25m/final")
    ap.add_argument("--cache-dir", type=str, default="/tmp/tpu_nvme/phase2_cache")
    ap.add_argument("--max-samples", type=int, default=16000)
    ap.add_argument("--shard-size", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--m1-ckpt", type=str, default="foundation_checkpoints/v25_sweetspot_10k_best.pt")
    ap.add_argument("--cs-ckpt", type=str, default="foundation_checkpoints/cyclesheaf_v3/cyclesheaf_v3_deep_stage4_swa.pt")
    ap.add_argument("--smoke-dummy", action="store_true")
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    if args.smoke_dummy:
        _save_smoke_dummy_cache(cache_dir, n_samples=min(64, max(8, args.max_samples)))
        return

    torch.set_num_threads(min(16, os.cpu_count() or 8))
    from inference import physspec_apex_v15_engine as v15  # noqa: E402

    m1_path = _ensure_ckpt(Path(args.m1_ckpt), "itz-mohana/physspec-v25-ckpts", "v25_sweetspot_10k_best.pt")
    cs_path = _ensure_ckpt(Path(args.cs_ckpt), "itz-mohana/apexms-74m-cyclesheaf-v3", "cyclesheaf_v3_deep_stage4_swa.pt")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m1_eval = v15.PhysSpecEDEnsembleEvaluator(ckpt_paths=[m1_path], preset="sweetspot", device=dev)
    cs_eval = v15.CycleSheafV3EnsembleEvaluator(ckpt_paths=[cs_path], model_weights=[1.0], device=dev)
    m1_model = m1_eval.models[0]
    cs_model = cs_eval.models[0]
    m1_model.eval()
    cs_model.eval()

    records = _collect_curated_records(Path(args.data_root), max_samples=args.max_samples)
    cache_dir.mkdir(parents=True, exist_ok=True)

    P = 64
    shard_idx = 0
    buf: Dict[str, List[np.ndarray]] = {k: [] for k in (
        "peak_mz", "peak_int", "peak_mask", "prec_mz", "neutral_m0", "adduct_id", "mode_id", "ce_ev",
        "m1_z", "m1_fp_pred", "m1_elem_pred", "cs_z", "cs_h", "cs_elem_pred",
        "smi_pos", "smi_neg", "smi_seed", "target_counts_10", "target_rdbe", "tier_id",
    )}

    def _flush_shard() -> None:
        nonlocal shard_idx
        if not buf["smi_pos"]:
            return
        out_p = cache_dir / f"phase2_shard_{shard_idx:04d}.npz"
        arrays = {k: np.concatenate(v, axis=0) for k, v in buf.items()}
        np.savez_compressed(out_p, **arrays)
        print(f"[CACHE SHARD] {out_p.name} ({len(arrays['smi_pos'])} rows)", flush=True)
        shard_idx += 1
        for k in buf:
            buf[k].clear()

    n_done = 0
    for st in range(0, len(records), args.batch_size):
        chunk = records[st : st + args.batch_size]
        B = len(chunk)
        m1_specs = []
        cs_specs = []
        for r in chunk:
            sp_list = [{
                "peak_mz": r["peak_mz"],
                "peak_intensity": r["peak_intensity"],
                "ionization_mode": r["ionization_mode"],
                "ce_ev": r["ce_ev"],
                "precursor_mz": r["prec_mz"],
                "adduct": r["adduct"],
            }]
            m1_specs.append(v15._build_spec_tensor(sp_list, r["neutral_m0"], dev))
            cs_specs.append(cs_eval._build_spec_dict(sp_list, r["neutral_m0"]))

        spec_m1 = _stack_dicts(m1_specs)
        spec_cs = {k: v.to(dev) for k, v in _stack_dicts(cs_specs).items()}

        with torch.no_grad():
            enc_m1 = m1_model.encode_spectra(spec_m1)
            m1_z = enc_m1["z_pool"].float().cpu().numpy().astype(np.float16)
            m1_fp = torch.sigmoid(m1_model.fp_head(enc_m1["z_pool"])).float().cpu().numpy().astype(np.float16)
            m1_elem = np.stack([lg.argmax(dim=-1).cpu().numpy() for lg in enc_m1["formula"]["elem_logits"]], axis=-1).astype(np.int16)

            s_cs = cs_model.spec_enc(spec_cs)
            cs_z = s_cs["z_spec"].float().cpu().numpy().astype(np.float16)
            h_raw = s_cs["H_spec"].float().cpu().numpy()
            mz_raw = s_cs["mz_p"].float().cpu().numpy()
            int_raw = s_cs["int_p"].float().cpu().numpy()
            msk_raw = s_cs["mask_p"].cpu().numpy()

            cs_lg, _, _, _ = cs_model._formula_physics_per_sample(s_cs["z_spec"], spec_cs["neutral_m0"])
            cs_elem = np.stack([lg.argmax(dim=-1).cpu().numpy() for lg in cs_lg], axis=-1).astype(np.int16)

        p_len = min(P, h_raw.shape[1])
        cs_h = np.zeros((B, P, 512), dtype=np.float16)
        pk_mz = np.zeros((B, P), dtype=np.float32)
        pk_int = np.zeros((B, P), dtype=np.float32)
        pk_msk = np.zeros((B, P), dtype=bool)
        cs_h[:, :p_len, :] = h_raw[:, :p_len, :].astype(np.float16)
        pk_mz[:, :p_len] = mz_raw[:, :p_len]
        pk_int[:, :p_len] = int_raw[:, :p_len]
        pk_msk[:, :p_len] = msk_raw[:, :p_len]

        buf["peak_mz"].append(pk_mz)
        buf["peak_int"].append(pk_int)
        buf["peak_mask"].append(pk_msk)
        buf["prec_mz"].append(np.array([r["prec_mz"] for r in chunk], dtype=np.float32))
        buf["neutral_m0"].append(np.array([r["neutral_m0"] for r in chunk], dtype=np.float32))
        buf["adduct_id"].append(np.array([ADDUCT_TO_ID.get(r["adduct"], 11) for r in chunk], dtype=np.int32))
        buf["mode_id"].append(np.array([1 if r["ionization_mode"] > 0 else 2 for r in chunk], dtype=np.int32))
        buf["ce_ev"].append(np.array([r["ce_ev"] for r in chunk], dtype=np.float32))
        buf["m1_z"].append(m1_z)
        buf["m1_fp_pred"].append(m1_fp)
        buf["m1_elem_pred"].append(m1_elem)
        buf["cs_z"].append(cs_z)
        buf["cs_h"].append(cs_h)
        buf["cs_elem_pred"].append(cs_elem)
        buf["smi_pos"].append(np.array([r["smi_pos"] for r in chunk], dtype=object))
        buf["smi_neg"].append(np.array([r["smi_neg"] for r in chunk], dtype=object))
        buf["smi_seed"].append(np.array([r["smi_seed"] for r in chunk], dtype=object))
        buf["target_counts_10"].append(np.array([r["counts"] for r in chunk], dtype=np.int16))
        buf["target_rdbe"].append(np.array([r["rdbe"] for r in chunk], dtype=np.float32))
        buf["tier_id"].append(np.array([r["tier_id"] for r in chunk], dtype=np.int32))

        n_done += B
        if n_done % 1024 == 0 or st + args.batch_size >= len(records):
            print(f"[TEACHER CACHE] encoded {n_done}/{len(records)}", flush=True)
        if sum(len(x) for x in buf["smi_pos"]) >= args.shard_size:
            _flush_shard()

    _flush_shard()


if __name__ == "__main__":
    main()
