#!/usr/bin/env python3
"""Stage 3: Build Tier 2 (tier2_real_transport: 12,000,000 verified bidirectional transitions).

Starts from clean real biological experimental spectra (explained_tic >= 0.55,
non-e180, is_e180_only == False), deisotopes via deisotope_with_witness, generates
fold-pure Axis 1 / 2 / 3 perturbations (passing BioChemSanityGate), runs exact
4-case CausalDiffTransport + Dual-Simulator Consensus (fiora_OS + Q-TopCat v3),
and enforces explained_tic >= 0.65 & delta_spec_l1 >= 0.03.

Writes resumable chunked parts to staging/tier2_parts/ and Phase 1 milestone checkpoint.
"""

from __future__ import annotations

import importlib
import json
import logging
import multiprocessing
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("TORCH_NUM_THREADS", "1")
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import BRICS

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
STAGING_DIR = BASE_DIR / "staging"
T2_DIR = STAGING_DIR / "tier2_parts"
LOG_DIR = BASE_DIR / "logs"
T2_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
cp = importlib.import_module("00_common_perturb_physics")
fi = importlib.import_module("00_fiora_inproc")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "03_build_tier2_real_transport.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("tier2_transport")

TARGET_TOTAL = 12_000_000
CHUNK_PARENTS = 25  # fast ~30s checkpointing & minimal worker memory

MOL_PART_SCHEMA = pa.schema([
    ("metric_ik14", pa.string()),
    ("canonical_smiles_2d", pa.string()),
    ("exact_mass", pa.float64()),
    ("formula", pa.string()),
    ("atom_counts", pa.list_(pa.int16(), 10)),
    ("rdbe", pa.float32()),
    ("murcko_scaffold_ik14", pa.string()),
    ("brics_blocks", pa.list_(pa.string())),
    ("np_pathway", pa.string()),
    ("bio_kingdoms", pa.list_(pa.string())),
    ("is_natural_product", pa.bool_()),
    ("is_e180_only", pa.bool_()),
    ("is_perturbed_child", pa.bool_()),
    ("root_parent_ik14", pa.string()),
    ("cv_fold", pa.int8()),
    ("fp_4263_packed", pa.binary(533)),
])

SPEC_PART_SCHEMA = pa.schema([
    ("spec_uid", pa.string()),
    ("metric_ik14", pa.string()),
    ("spec_tier", pa.string()),
    ("adduct", pa.string()),
    ("ionization_mode", pa.int8()),
    ("ce_ev", pa.float32()),
    ("precursor_mz", pa.float64()),
    ("neutral_mass", pa.float64()),
    ("base_peak_intensity", pa.float32()),
    ("peak_mz", pa.list_(pa.float64())),
    ("peak_intensity", pa.list_(pa.float32())),
    ("peak_transport_tag", pa.list_(pa.int8())),
    ("explained_tic", pa.float32()),
    ("iso_witness_flags", pa.uint8()),
    ("cv_fold", pa.int8()),
])

TRANS_SCHEMA = pa.schema([
    ("pair_uid", pa.string()),
    ("ik14_src", pa.string()),
    ("ik14_dst", pa.string()),
    ("spec_uid_src", pa.string()),
    ("spec_uid_dst", pa.string()),
    ("perturbation_tier", pa.string()),
    ("perturb_axis", pa.int8()),
    ("perturb_name", pa.string()),
    ("n_hops", pa.int8()),
    ("delta_mass", pa.float64()),
    ("delta_formula_vec", pa.list_(pa.int16(), 10)),
    ("src_edit_atom_idx", pa.int16()),
    ("dst_edit_atom_idx", pa.int16()),
    ("edit_operator", pa.string()),
    ("n_conserved_peaks", pa.int16()),
    ("n_shifted_peaks", pa.int16()),
    ("n_regio_moved_peaks", pa.int16()),
    ("n_new_cleavage_peaks", pa.int16()),
    ("conserved_idx_pairs", pa.list_(pa.list_(pa.int16(), 2))),
    ("shifted_idx_pairs", pa.list_(pa.list_(pa.int16(), 2))),
    ("delta_spec_l1", pa.float32()),
    ("sim_consensus_score", pa.float32()),
    ("tanimoto_src_dst", pa.float32()),
    ("cv_fold", pa.int8()),
])

_LOCKED_IKS_ARR: np.ndarray = np.empty(0, dtype="S14")
_LOCKED_SCAFS_ARR: np.ndarray = np.empty(0, dtype="S14")
_KNOWN_BASE_ARR: np.ndarray = np.empty(0, dtype="S14")


def _in_sorted_s14(arr: np.ndarray, val: str) -> bool:
    if len(arr) == 0:
        return False
    key = np.bytes_(val.encode("ascii", errors="ignore")[:14])
    idx = int(np.searchsorted(arr, key))
    return idx < len(arr) and arr[idx] == key


def _init_worker(locked_iks_arr: np.ndarray, locked_scafs_arr: np.ndarray, known_iks_arr: np.ndarray):
    global _LOCKED_IKS_ARR, _LOCKED_SCAFS_ARR, _KNOWN_BASE_ARR
    _LOCKED_IKS_ARR = locked_iks_arr
    _LOCKED_SCAFS_ARR = locked_scafs_arr
    _KNOWN_BASE_ARR = known_iks_arr
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)
    fi.get_fiora_os()


def _assign_fold(ik14: str, scaf: str) -> int:
    if _in_sorted_s14(_LOCKED_IKS_ARR, ik14) or _in_sorted_s14(_LOCKED_SCAFS_ARR, scaf):
        return 4
    return cp.deterministic_fold_chembioms(scaf)


def _process_chunk(args: Tuple[int, List[dict]]) -> Tuple[int, int, Dict[int, int], int, int]:
    """Process one chunk of parent molecules + their clean spectra."""
    chunk_id, parents = args
    t_path = T2_DIR / f"trans_{chunk_id:05d}.parquet"
    s_path = T2_DIR / f"specs_{chunk_id:05d}.parquet"
    m_path = T2_DIR / f"mols_{chunk_id:05d}.parquet"
    done_flag = T2_DIR / f"done_{chunk_id:05d}.ok"
    if done_flag.exists() and t_path.exists():
        n_rows = pq.ParquetFile(t_path).metadata.num_rows
        return chunk_id, n_rows, {}, 0, 0

    mol_rows: Dict[str, dict] = {}
    spec_rows: List[dict] = []
    trans_rows: List[dict] = []
    ax_counts = {1: 0, 2: 0, 3: 0}
    n_attempted = 0
    n_passed = 0

    for p_idx, p in enumerate(parents):
        ik0 = p["ik14"]
        csmi0 = p["csmi"]
        cnt0 = np.asarray(p["atom_counts"], dtype=np.int16)
        fld0 = int(p["cv_fold"])
        pw0 = p["np_pathway"]
        kds0 = p["bio_kingdoms"]
        fp0 = p["fp_4263_packed"]
        specs0 = p["spectra"]  # list of (spec_uid, adduct, mode, ce_ev, prec_mz, mzs, ints)

        mc0 = fi.prepare_fiora_mol_cache(csmi0)
        if mc0 is None:
            continue
        lcomp0 = cp._build_light_topo_complex_cached(csmi0)
        if lcomp0 is None:
            continue

        # Collect unique (adduct, ce_ev) conditions to simulate on G_0 & G'
        conds = sorted({(s[1], round(float(s[3] if s[3] > 0 else 30.0), 0)) for s in specs0})
        fiora0_map = fi.simulate_fiora_conditions(mc0, conds)

        # Precompute Q-TopCat v3 complex & RRKM & deisotoped S_0 ONCE per parent spectrum!
        qcomp0_by_mode: Dict[bool, tuple] = {}
        rrkm0_by_mc: Dict[Tuple[bool, float], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        precomp_by_s: Dict[int, Optional[tuple]] = {}
        for s_idx, (_, add_s, mode_i, ce_f, pmz0, mzs0, ints0) in enumerate(specs0):
            is_pos = mode_i > 0
            if is_pos not in qcomp0_by_mode:
                qc0 = cp.build_qtopcat_v3_complex_cached(csmi0, is_pos=is_pos)
                if qc0 is not None:
                    qcomp0_by_mode[is_pos] = qc0
            ce_r = round(float(ce_f if ce_f > 0 else 30.0), 0)
            if is_pos in qcomp0_by_mode and (is_pos, ce_r) not in rrkm0_by_mc:
                rrkm0_by_mc[(is_pos, ce_r)] = cp.simulate_mobile_proton_rrkm(qcomp0_by_mode[is_pos], ce_ev=ce_r, is_pos=is_pos, return_peaks=True)
            ord0 = np.argsort(mzs0)
            cmz0, cint0, wit0 = cp.deisotope_with_witness(np.asarray(mzs0, np.float64)[ord0], np.asarray(ints0, np.float64)[ord0], prec_mz=pmz0, ppm_tol=15.0)
            if len(cmz0) < 3 or (is_pos, ce_r) not in rrkm0_by_mc:
                precomp_by_s[s_idx] = None
                continue
            wf0 = 0
            if wit0.get("frag_m1_ratios") or wit0.get("prec_m1_ratio", 0.0) > 0.0:
                wf0 |= 1 << 0
            if wit0.get("has_cl_br_m2"):
                wf0 |= 1 << 1
            if wit0.get("has_s_m2"):
                wf0 |= 1 << 2
            if wit0.get("n_13c_removed", 0) > 0:
                wf0 |= 1 << 3
            rh0, _, reach0, _, hpf0 = cp._fast_rooted_hit_mask_100pct(lcomp0, cmz0, cint0, is_pos, ppm_tol=15.0)
            qm0, qi0, pe0 = rrkm0_by_mc[(is_pos, ce_r)]
            precomp_by_s[s_idx] = (cmz0, cint0, wf0, rh0, hpf0, reach0, qm0, qi0, pe0)

        # Generate perturbations across Axes 1, 2, 3
        perts = cp.generate_perturbations_for_parent(
            csmi0, ik0, cnt0, max_axis1=14, max_axis2=18, max_axis3=8, rng_seed=chunk_id * 1000 + p_idx
        )
        # Filter strictly intra-fold so Gate 1 & Gate 2 hold 100.0%
        fold_pure_perts = []
        for pt in perts:
            if _assign_fold(pt["child_ik14"], pt["child_scaf_ik14"]) == fld0:
                fold_pure_perts.append(pt)
        if not fold_pure_perts:
            continue

        fiora1_caches = fi.prepare_fiora_mol_cache_batch([pt["child_csmi"] for pt in fold_pure_perts])
        for c_idx, pt in enumerate(fold_pure_perts):
            csmi1 = pt["child_csmi"]
            ik1 = pt["child_ik14"]
            mc1 = fiora1_caches.get(csmi1)
            if mc1 is None:
                continue
            fiora1_map = fi.simulate_fiora_conditions(mc1, conds)
            fp1 = None

            child_used = False
            for s_idx, (suid0, add_s, mode_i, ce_f, pmz0, mzs0, ints0) in enumerate(specs0):
                pre_s0 = precomp_by_s.get(s_idx)
                if pre_s0 is None:
                    continue
                is_pos = mode_i > 0
                qc0 = qcomp0_by_mode.get(is_pos)
                if qc0 is None:
                    continue
                ce_r = round(float(ce_f if ce_f > 0 else 30.0), 0)
                f0_m, f0_i = fiora0_map.get((add_s, ce_r), (np.empty(0), np.empty(0)))
                f1_m, f1_i = fiora1_map.get((add_s, ce_r), (np.empty(0), np.empty(0)))

                n_attempted += 1
                res = cp.run_causal_diff_transport(
                    csmi0, mzs0, ints0, pmz0, add_s, ce_r, is_pos, pt,
                    f0_m, f0_i, f1_m, f1_i, lcomp_0=lcomp0, qcomp_0=qc0, precomp_s0=pre_s0,
                )
                if res is None:
                    continue
                n_passed += 1
                child_used = True

                if fp1 is None:
                    fp1 = cp.pack_fp_4263(pt["child_mol"])
                tan = cp.tanimoto_packed_morgan2(fp0, fp1)

                suid1 = f"t2_{chunk_id:05d}_{p_idx:03d}_{c_idx:02d}_{s_idx:02d}"
                spec_rows.append({
                    "spec_uid": suid1,
                    "metric_ik14": ik1,
                    "spec_tier": "transport_verified",
                    "adduct": add_s,
                    "ionization_mode": int(mode_i),
                    "ce_ev": float(ce_r),
                    "precursor_mz": float(res["prec_mz_1"]),
                    "neutral_mass": float(pt["child_mass"]),
                    "base_peak_intensity": 10000.0,
                    "peak_mz": res["mzs_1"].tolist(),
                    "peak_intensity": res["ints_1"].tolist(),
                    "peak_transport_tag": res["tags_1"],
                    "explained_tic": float(res["explained_tic_1"]),
                    "iso_witness_flags": int(res["iso_witness_flags"]),
                    "cv_fold": fld0,
                })

                ax = int(pt["perturb_axis"])
                dm = float(pt["delta_mass"])
                dvec = pt["delta_formula_vec"]
                uid_base = f"t2_{chunk_id:05d}_{p_idx:03d}_{c_idx:02d}_{s_idx:02d}"

                # Forward: G_0 -> G'
                trans_rows.append({
                    "pair_uid": uid_base + "_fwd",
                    "ik14_src": ik0,
                    "ik14_dst": ik1,
                    "spec_uid_src": suid0,
                    "spec_uid_dst": suid1,
                    "perturbation_tier": "tier2_real_transport",
                    "perturb_axis": ax,
                    "perturb_name": pt["perturb_name"],
                    "n_hops": int(pt["n_hops"]),
                    "delta_mass": dm,
                    "delta_formula_vec": dvec,
                    "src_edit_atom_idx": int(pt["src_edit_atom_idx"]),
                    "dst_edit_atom_idx": int(pt["dst_edit_atom_idx"]),
                    "edit_operator": pt["edit_operator"] + "_fwd",
                    "n_conserved_peaks": int(res["n_conserved"]),
                    "n_shifted_peaks": int(res["n_shifted"]),
                    "n_regio_moved_peaks": int(res["n_regio"]),
                    "n_new_cleavage_peaks": int(res["n_new"]),
                    "conserved_idx_pairs": res["conserved_idx_pairs"],
                    "shifted_idx_pairs": res["shifted_idx_pairs"],
                    "delta_spec_l1": float(res["delta_spec_l1"]),
                    "sim_consensus_score": float(res["sim_consensus_score"]),
                    "tanimoto_src_dst": float(tan),
                    "cv_fold": fld0,
                })
                # Backward: G' -> G_0
                bwd_name = pt["perturb_name"] if ax != 2 else ("prune_" + pt["perturb_name"] if pt["edit_operator"].startswith("add_") else pt["perturb_name"])
                trans_rows.append({
                    "pair_uid": uid_base + "_bwd",
                    "ik14_src": ik1,
                    "ik14_dst": ik0,
                    "spec_uid_src": suid1,
                    "spec_uid_dst": suid0,
                    "perturbation_tier": "tier2_real_transport",
                    "perturb_axis": ax,
                    "perturb_name": bwd_name,
                    "n_hops": int(pt["n_hops"]),
                    "delta_mass": -dm,
                    "delta_formula_vec": [-x for x in dvec],
                    "src_edit_atom_idx": int(pt["dst_edit_atom_idx"]),
                    "dst_edit_atom_idx": int(pt["src_edit_atom_idx"]),
                    "edit_operator": pt["edit_operator"] + "_bwd",
                    "n_conserved_peaks": int(res["n_conserved"]),
                    "n_shifted_peaks": int(res["n_shifted"]),
                    "n_regio_moved_peaks": int(res["n_regio"]),
                    "n_new_cleavage_peaks": int(res["n_new"]),
                    "conserved_idx_pairs": [[b, a] for a, b in res["conserved_idx_pairs"]],
                    "shifted_idx_pairs": [[b, a] for a, b in res["shifted_idx_pairs"]],
                    "delta_spec_l1": float(res["delta_spec_l1"]),
                    "sim_consensus_score": float(res["sim_consensus_score"]),
                    "tanimoto_src_dst": float(tan),
                    "cv_fold": fld0,
                })
                ax_counts[ax] += 2

            if child_used and (not _in_sorted_s14(_KNOWN_BASE_ARR, ik1)) and ik1 not in mol_rows:
                cmol = pt["child_mol"]
                ccnts = pt["child_counts"]
                rdbe = float(ccnts[0] - (ccnts[1] + ccnts[6] + ccnts[7] + ccnts[8] + ccnts[9]) / 2.0 + (ccnts[2] + ccnts[4]) / 2.0 + 1.0)
                try:
                    brics = sorted(BRICS.BRICSDecompose(cmol, minFragmentSize=1, singlePass=True))
                except Exception:
                    brics = []
                mol_rows[ik1] = {
                    "metric_ik14": ik1,
                    "canonical_smiles_2d": csmi1,
                    "exact_mass": float(pt["child_mass"]),
                    "formula": cp.compute_atom_counts_and_mass(cmol)[2],
                    "atom_counts": ccnts.tolist(),
                    "rdbe": rdbe,
                    "murcko_scaffold_ik14": pt["child_scaf_ik14"],
                    "brics_blocks": brics,
                    "np_pathway": pw0,
                    "bio_kingdoms": kds0,
                    "is_natural_product": True,
                    "is_e180_only": False,
                    "is_perturbed_child": True,
                    "root_parent_ik14": ik0,
                    "cv_fold": fld0,
                    "fp_4263_packed": fp1,
                }

    if trans_rows:
        pq.write_table(pa.Table.from_pylist(trans_rows, schema=TRANS_SCHEMA), t_path, compression="zstd")
    if spec_rows:
        pq.write_table(pa.Table.from_pylist(spec_rows, schema=SPEC_PART_SCHEMA), s_path, compression="zstd")
    if mol_rows:
        pq.write_table(pa.Table.from_pylist(list(mol_rows.values()), schema=MOL_PART_SCHEMA), m_path, compression="zstd")
    if not t_path.exists():
        pq.write_table(pa.Table.from_pylist([], schema=TRANS_SCHEMA), t_path, compression="zstd")
    done_flag.write_text(str(len(trans_rows)))
    try:
        cp._build_light_topo_complex_cached.cache_clear()
        cp.build_qtopcat_v3_complex_cached.cache_clear()
    except Exception:
        pass
    import gc
    gc.collect()
    return chunk_id, len(trans_rows), ax_counts, n_attempted, n_passed


def main():
    t0 = time.time()
    # Count already completed parts if resuming
    existing_rows = 0
    for ok_f in T2_DIR.glob("done_*.ok"):
        existing_rows += int(ok_f.read_text().strip() or 0)
    if existing_rows >= TARGET_TOTAL:
        log.info(f"SKIP Tier 2: already have {existing_rows:,} >= {TARGET_TOTAL:,} transitions.")
        return

    log.info("Loading clean non-e180 real spectra (explained_tic >= 0.55) & parent metadata...")
    lock_df = pl.read_parquet(STAGING_DIR / "locked_holdout.parquet")
    locked_iks_arr = np.sort(np.asarray(lock_df.filter(pl.col("kind") == "ik14")["value"].to_list(), dtype="S14"))
    locked_scafs_arr = np.sort(np.asarray(lock_df.filter(pl.col("kind") == "scaf")["value"].to_list(), dtype="S14"))
    del lock_df

    bm = (
        pl.scan_parquet(str(STAGING_DIR / "base_molecules.parquet"))
        .filter(~pl.col("is_e180_only"))
        .select(["metric_ik14", "canonical_smiles_2d", "atom_counts", "np_pathway", "bio_kingdoms", "is_natural_product", "cv_fold", "fp_4263_packed"])
        .collect()
    )
    known_iks_arr = np.sort(np.asarray(
        pl.scan_parquet(str(STAGING_DIR / "base_molecules.parquet")).select("metric_ik14").collect()["metric_ik14"].to_list(),
        dtype="S14",
    ))
    bm_map = {r["metric_ik14"]: r for r in bm.iter_rows(named=True)}
    del bm

    sp = (
        pl.scan_parquet(str(STAGING_DIR / "real_spectra_pool.parquet"))
        .filter((pl.col("ingest_lib") != "enveda-180") & (pl.col("explained_tic") >= 0.55) & (pl.col("adduct").is_in(["[M+H]+", "[M-H]-"])))
        .select(["spec_uid", "metric_ik14", "adduct", "ionization_mode", "ce_ev", "precursor_mz", "peak_mz", "peak_intensity", "explained_tic"])
        .collect()
    )
    sp_by_mol: Dict[str, List[tuple]] = defaultdict(list)
    for r in sp.iter_rows(named=True):
        ik = r["metric_ik14"]
        if ik not in bm_map:
            continue
        sp_by_mol[ik].append((
            r["spec_uid"], r["adduct"], int(r["ionization_mode"]), float(r["ce_ev"]),
            float(r["precursor_mz"]), np.asarray(r["peak_mz"], dtype=np.float64),
            np.asarray(r["peak_intensity"], dtype=np.float32), float(r["explained_tic"]),
        ))
    del sp

    # Keep up to 12 diverse (adduct, ce) spectra per parent molecule, and stratify parents across all 7 pathways!
    parents_by_pw: Dict[str, List[dict]] = defaultdict(list)
    for ik, sl in sp_by_mol.items():
        # Deduplicate by (adduct, round(ce_ev/10)*10), keep highest explained_tic
        best_by_ac = {}
        for item in sl:
            k = (item[1], round(item[3] / 10.0) * 10)
            if k not in best_by_ac or item[7] > best_by_ac[k][7]:
                best_by_ac[k] = item
        chosen = sorted(best_by_ac.values(), key=lambda x: x[7], reverse=True)[:12]
        chosen_clean = [(x[0], x[1], x[2], x[3], x[4], x[5], x[6]) for x in chosen]
        info = bm_map[ik]
        parents_by_pw[info["np_pathway"]].append({
            "ik14": ik,
            "csmi": info["canonical_smiles_2d"],
            "atom_counts": info["atom_counts"],
            "np_pathway": info["np_pathway"],
            "bio_kingdoms": info["bio_kingdoms"],
            "is_natural_product": bool(info["is_natural_product"]),
            "cv_fold": info["cv_fold"],
            "fp_4263_packed": info["fp_4263_packed"],
            "spectra": chosen_clean,
        })
    del sp_by_mol, bm_map

    # Diversified stratified ordering within each pathway: prioritize kingdom-annotated NPs, then NPs, then non-NPs,
    # shuffled pseudo-randomly within each tier so single-spectrum rare NPs mix evenly with multi-CE standards!
    import random
    rng_order = random.Random(2026)
    for pw in parents_by_pw:
        lst = parents_by_pw[pw]
        tier_a = [x for x in lst if len(x["bio_kingdoms"]) > 0]
        tier_b = [x for x in lst if len(x["bio_kingdoms"]) == 0 and x["is_natural_product"]]
        tier_c = [x for x in lst if len(x["bio_kingdoms"]) == 0 and not x["is_natural_product"]]
        rng_order.shuffle(tier_a)
        rng_order.shuffle(tier_b)
        rng_order.shuffle(tier_c)
        parents_by_pw[pw] = tier_a + tier_b + tier_c
    interleaved: List[dict] = []
    idx_pw = {pw: 0 for pw in parents_by_pw}
    pws = sorted(parents_by_pw.keys())
    while True:
        added = False
        for pw in pws:
            i = idx_pw[pw]
            if i < len(parents_by_pw[pw]):
                interleaved.append(parents_by_pw[pw][i])
                idx_pw[pw] = i + 1
                added = True
        if not added:
            break
    del parents_by_pw

    log.info(f"Prepared {len(interleaved):,} stratified parent molecules for Tier 2 CausalDiffTransport.")
    chunks = [(cid, interleaved[i : i + CHUNK_PARENTS]) for cid, i in enumerate(range(0, len(interleaved), CHUNK_PARENTS))]
    del interleaved
    import gc
    gc.collect()

    total_rows = 0
    total_att = 0
    total_pass = 0
    tot_ax = {1: 0, 2: 0, 3: 0}
    n_workers = min(4, os.cpu_count() or 4) if sys.platform == "linux" else 5  # Match Kaggle 4-vCPU or MacBook Air 5-worker footprint

    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker,
        initargs=(locked_iks_arr, locked_scafs_arr, known_iks_arr),
    ) as ex:
        futs = []
        chunk_iter = iter(chunks)
        # Prime worker queue
        for _ in range(n_workers * 2):
            try:
                futs.append(ex.submit(_process_chunk, next(chunk_iter)))
            except StopIteration:
                break

        while futs:
            done_f = next(as_completed(futs))
            futs.remove(done_f)
            cid, n_r, ax_c, n_a, n_p = done_f.result()
            total_rows += n_r
            total_att += n_a
            total_pass += n_p
            for k in (1, 2, 3):
                tot_ax[k] += ax_c.get(k, 0)

            if cid % 10 == 0 or total_rows >= TARGET_TOTAL:
                dt = time.time() - t0
                log.info(
                    f"  Tier 2 chunk {cid}: total={total_rows:,}/{TARGET_TOTAL:,} "
                    f"ax=(1:{tot_ax[1]:,}, 2:{tot_ax[2]:,}, 3:{tot_ax[3]:,}) "
                    f"pass_rate={total_pass/max(1,total_att):.3f} ({total_rows/max(1,dt):,.0f} trans/s)"
                )

            if total_rows >= TARGET_TOTAL:
                break
            try:
                futs.append(ex.submit(_process_chunk, next(chunk_iter)))
            except StopIteration:
                pass

    # Save Phase 1 Checkpoint manifest (Tier 1 + Tier 2 + Tier 4)
    t1_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in STAGING_DIR.glob("tier1_*.parquet"))
    t4_files = list(STAGING_DIR.glob("tier4_fold_*.parquet"))
    if (STAGING_DIR / "tier4_gems_iso.parquet").exists():
        t4_files.append(STAGING_DIR / "tier4_gems_iso.parquet")
    t4_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in t4_files)
    phase1 = {
        "phase": "phase1_complete",
        "tier1_real_exp": t1_rows,
        "tier2_real_transport": total_rows,
        "tier4_exp_physics": t4_rows,
        "phase1_total": t1_rows + total_rows + t4_rows,
        "sim_consensus_pass_rate": round(total_pass / max(1, total_att), 4),
    }
    (STAGING_DIR / "phase1_checkpoint.json").write_text(json.dumps(phase1, indent=2))
    log.info(f"DONE Tier 2 & Phase 1 Checkpoint: {json.dumps(phase1)}")


if __name__ == "__main__":
    main()
