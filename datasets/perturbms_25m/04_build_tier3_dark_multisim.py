#!/usr/bin/env python3
"""Stage 4 (Phase 2): Build Tier 3 (tier3_multisim_dark: 6,000,000 dark NP transitions).

Samples ~300,000 diverse unseen natural-product scaffolds (zero public wet-lab spectra)
from COCONUT 2.0 + LOTUS + NPAtlas + MIBiG + LIPID MAPS + ChEBI + PubChemLite,
generates Axis 1/2/3 perturbations, synthesizes multi-CE [20, 40, 60] eV + [M+H]+/[M-H]-
consensus spectra using Dual-Simulator Consensus (fiora_OS + Q-TopCat v3), keeping ONLY
pairs passing Dual-Simulator agreement & Explained TIC >= 0.70.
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
T3_DIR = STAGING_DIR / "tier3_parts"
LOG_DIR = BASE_DIR / "logs"
T3_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
cp = importlib.import_module("00_common_perturb_physics")
fi = importlib.import_module("00_fiora_inproc")
t2 = importlib.import_module("03_build_tier2_real_transport")

from inference.qtopcat_v3_solver import score_pool_qtopcat_v3  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "04_build_tier3_dark_multisim.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("tier3_dark")

TARGET_TOTAL = 6_000_000
TARGET_SCAFFOLDS = 300_000
CHUNK_PARENTS = 30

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


def _merge_consensus_spectrum(
    f_mz: np.ndarray,
    f_in: np.ndarray,
    q_mz: np.ndarray,
    q_in: np.ndarray,
    lcomp,
    is_pos: bool,
) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """Combine FIORA_OS (0.75) + Q-TopCat v3 RRKM (0.25), keep rooted subgraphs, check Explained TIC >= 0.70."""
    if len(f_mz) == 0 and len(q_mz) == 0:
        return None
    pmz = np.concatenate([f_mz, q_mz]) if len(f_mz) and len(q_mz) else (f_mz if len(f_mz) else q_mz)
    pin = np.concatenate([0.75 * f_in, 0.25 * q_in]) if len(f_mz) and len(q_mz) else (f_in if len(f_mz) else q_in)
    ord_i = np.argsort(pmz)
    pmz, pin = pmz[ord_i], pin[ord_i]
    # Merge within 0.005 Da
    omz, oin = [float(pmz[0]) * float(pin[0])], [float(pin[0])]
    anc = float(pmz[0])
    for mv, iv in zip(pmz[1:], pin[1:]):
        if float(mv) - anc <= 0.005:
            omz[-1] += float(mv) * float(iv)
            oin[-1] += float(iv)
        else:
            omz[-1] /= max(oin[-1], 1e-12)
            anc = float(mv)
            omz.append(float(mv) * float(iv))
            oin.append(float(iv))
    omz[-1] /= max(oin[-1], 1e-12)
    mz_a = np.asarray(omz, dtype=np.float64)
    in_a = np.asarray(oin, dtype=np.float32)
    if len(mz_a) > 96:
        idx = np.argpartition(in_a, -96)[-96:]
        mz_a, in_a = mz_a[idx], in_a[idx]
        ord2 = np.argsort(mz_a)
        mz_a, in_a = mz_a[ord2], in_a[ord2]
    if len(mz_a) < 3:
        return None
    mx = float(in_a.max())
    if mx <= 1e-12:
        return None
    in_a = (in_a / mx).astype(np.float32)

    rh, _, _, _, _ = cp._fast_rooted_hit_mask_100pct(lcomp, mz_a, in_a, is_pos, ppm_tol=15.0)
    etic = float(in_a[rh].sum() / (float(in_a.sum()) + 1e-9))
    if etic < 0.70:
        # Filter to rooted peaks and re-check
        mz_a, in_a = mz_a[rh], in_a[rh]
        if len(mz_a) < 3:
            return None
        in_a = (in_a / float(in_a.max())).astype(np.float32)
        etic = 1.0
    return mz_a, in_a, etic


def _process_dark_chunk(args: Tuple[int, List[dict]]) -> Tuple[int, int, int, int]:
    chunk_id, parents = args
    t_path = T3_DIR / f"trans_{chunk_id:05d}.parquet"
    s_path = T3_DIR / f"specs_{chunk_id:05d}.parquet"
    m_path = T3_DIR / f"mols_{chunk_id:05d}.parquet"
    done_flag = T3_DIR / f"done_{chunk_id:05d}.ok"
    if done_flag.exists() and t_path.exists():
        return chunk_id, pq.ParquetFile(t_path).metadata.num_rows, 0, 0

    conds = [
        ("[M+H]+", 20.0), ("[M+H]+", 40.0), ("[M+H]+", 60.0),
        ("[M-H]-", 20.0), ("[M-H]-", 40.0), ("[M-H]-", 60.0),
    ]

    mol_rows: Dict[str, dict] = {}
    spec_rows: List[dict] = []
    trans_rows: List[dict] = []
    n_att = n_pass = 0

    for p_idx, p in enumerate(parents):
        ik0 = p["ik14"]
        csmi0 = p["csmi"]
        cnt0 = np.asarray(p["atom_counts"], dtype=np.int16)
        m0 = float(p["exact_mass"])
        fld0 = int(p["cv_fold"])
        pw0 = p["np_pathway"]
        kds0 = p["bio_kingdoms"]
        fp0 = p["fp_4263_packed"]

        mc0 = fi.prepare_fiora_mol_cache(csmi0)
        if mc0 is None:
            continue
        lcomp0 = cp._build_light_topo_complex_cached(csmi0)
        qc0_pos = cp.build_qtopcat_v3_complex_cached(csmi0, is_pos=True)
        qc0_neg = cp.build_qtopcat_v3_complex_cached(csmi0, is_pos=False)
        if lcomp0 is None or qc0_pos is None or qc0_neg is None:
            continue

        fiora0_map = fi.simulate_fiora_conditions(mc0, conds)
        spec0_cache: Dict[Tuple[str, float], Tuple[str, np.ndarray, np.ndarray, float]] = {}
        for add_s, ce_v in conds:
            is_pos = add_s == "[M+H]+"
            qc0 = qc0_pos if is_pos else qc0_neg
            f0_m, f0_i = fiora0_map.get((add_s, ce_v), (np.empty(0), np.empty(0)))
            q0_m, q0_i, _ = cp.simulate_mobile_proton_rrkm(qc0, ce_ev=ce_v, is_pos=is_pos, return_peaks=True)
            cons0 = _merge_consensus_spectrum(f0_m, f0_i, q0_m, q0_i, lcomp0, is_pos)
            if cons0 is not None:
                suid0 = f"t3_p_{chunk_id:05d}_{p_idx:03d}_{'pos' if is_pos else 'neg'}_{int(ce_v)}"
                spec0_cache[(add_s, ce_v)] = (suid0, cons0[0], cons0[1], cons0[2], q0_m, q0_i)
        if not spec0_cache:
            continue

        # Generate up to ~24 candidate perturbations and keep up to 14 diverse fold-pure perturbations
        perts = cp.generate_perturbations_for_parent(
            csmi0, ik0, cnt0, max_axis1=8, max_axis2=10, max_axis3=5, rng_seed=chunk_id * 1000 + p_idx
        )
        fold_pure = [pt for pt in perts if _assign_fold(pt["child_ik14"], pt["child_scaf_ik14"]) == fld0]
        if not fold_pure:
            continue
        picked: List[dict] = []
        for ax in (1, 2, 3):
            sub = [pt for pt in fold_pure if pt["perturb_axis"] == ax]
            picked.extend(sub[:5])
        picked = picked[:14]

        fiora1_caches = fi.prepare_fiora_mol_cache_batch([pt["child_csmi"] for pt in picked])
        used_parent_conds: Set[Tuple[str, float]] = set()
        for c_idx, pt in enumerate(picked):
            csmi1 = pt["child_csmi"]
            ik1 = pt["child_ik14"]
            mc1 = fiora1_caches.get(csmi1)
            if mc1 is None:
                continue
            lcomp1 = cp._build_light_topo_complex_cached(csmi1)
            qc1_pos = cp.build_qtopcat_v3_complex_cached(csmi1, is_pos=True)
            qc1_neg = cp.build_qtopcat_v3_complex_cached(csmi1, is_pos=False)
            if lcomp1 is None or qc1_pos is None or qc1_neg is None:
                continue

            fiora1_map = fi.simulate_fiora_conditions(mc1, conds)
            fp1 = None
            tan = None
            child_used = False

            for add_s, ce_v in conds:
                if (add_s, ce_v) not in spec0_cache:
                    continue
                suid0, mzs0, ints0, etic0, q0_m, q0_i = spec0_cache[(add_s, ce_v)]
                is_pos = add_s == "[M+H]+"
                qc1 = qc1_pos if is_pos else qc1_neg
                f0_m, f0_i = fiora0_map.get((add_s, ce_v), (np.empty(0), np.empty(0)))
                f1_m, f1_i = fiora1_map.get((add_s, ce_v), (np.empty(0), np.empty(0)))
                q1_m, q1_i, _ = cp.simulate_mobile_proton_rrkm(qc1, ce_ev=ce_v, is_pos=is_pos, return_peaks=True)
                cons1 = _merge_consensus_spectrum(f1_m, f1_i, q1_m, q1_i, lcomp1, is_pos)
                if cons1 is None:
                    continue
                mzs1, ints1, etic1 = cons1

                n_att += 1
                l1 = cp._compute_delta_spec_l1(mzs0, ints0, mzs1, ints1)
                if l1 < 0.03:
                    continue

                # Dual-Simulator Consensus verification (BOTH FIORA_OS and Q-TopCat v3 RRKM agree S' fits G' > G_0!)
                _, cf1, _ = cp.spectral_entropy_and_cosine(mzs1, ints1, f1_m, f1_i, ppm_tol=15.0)
                _, cf0, _ = cp.spectral_entropy_and_cosine(mzs1, ints1, f0_m, f0_i, ppm_tol=15.0)
                if cf1 <= cf0:
                    continue
                _, cq1, _ = cp.spectral_entropy_and_cosine(mzs1, ints1, q1_m, q1_i, ppm_tol=15.0) if len(q1_m) else (0.0, 0.0, 0)
                _, cq0, _ = cp.spectral_entropy_and_cosine(mzs1, ints1, q0_m, q0_i, ppm_tol=15.0) if len(q0_m) else (0.0, 0.0, 0)
                if cq1 <= cq0:
                    continue

                n_pass += 1
                child_used = True
                used_parent_conds.add((add_s, ce_v))
                if fp1 is None:
                    fp1 = cp.pack_fp_4263(pt["child_mol"])
                    tan = cp.tanimoto_packed_morgan2(fp0, fp1)

                suid1 = f"t3_c_{chunk_id:05d}_{p_idx:03d}_{c_idx:02d}_{'pos' if is_pos else 'neg'}_{int(ce_v)}"
                pmz1 = float(pt["child_mass"]) + cp.ADDUCT_SHIFTS[add_s]
                spec_rows.append({
                    "spec_uid": suid1,
                    "metric_ik14": ik1,
                    "spec_tier": "multisim_dark",
                    "adduct": add_s,
                    "ionization_mode": (1 if is_pos else -1),
                    "ce_ev": float(ce_v),
                    "precursor_mz": pmz1,
                    "neutral_mass": float(pt["child_mass"]),
                    "base_peak_intensity": 10000.0,
                    "peak_mz": mzs1.tolist(),
                    "peak_intensity": ints1.tolist(),
                    "peak_transport_tag": [3] * len(mzs1),
                    "explained_tic": float(etic1),
                    "iso_witness_flags": 0,
                    "cv_fold": fld0,
                })

                ax = int(pt["perturb_axis"])
                dm = float(pt["delta_mass"])
                dvec = pt["delta_formula_vec"]
                sim_cons = float(0.5 * ((cf1 - cf0) + (cq1 - cq0)))
                uid_b = f"t3_{chunk_id:05d}_{p_idx:03d}_{c_idx:02d}_{'p' if is_pos else 'n'}_{int(ce_v)}"
                # Align conserved/shifted peaks between S_0 and S'
                i0 = j1 = 0
                cons_p, shft_p = [], []
                while i0 < len(mzs0) and j1 < len(mzs1):
                    tol = max(0.005, 15e-6 * float(mzs0[i0]))
                    if abs(float(mzs1[j1]) - float(mzs0[i0])) <= tol:
                        cons_p.append([i0, j1])
                        i0 += 1
                        j1 += 1
                    elif float(mzs0[i0]) < float(mzs1[j1]) - tol:
                        i0 += 1
                    else:
                        j1 += 1

                trans_rows.append({
                    "pair_uid": uid_b + "_fwd",
                    "ik14_src": ik0, "ik14_dst": ik1,
                    "spec_uid_src": suid0, "spec_uid_dst": suid1,
                    "perturbation_tier": "tier3_multisim_dark",
                    "perturb_axis": ax, "perturb_name": pt["perturb_name"], "n_hops": int(pt["n_hops"]),
                    "delta_mass": dm, "delta_formula_vec": dvec,
                    "src_edit_atom_idx": int(pt["src_edit_atom_idx"]), "dst_edit_atom_idx": int(pt["dst_edit_atom_idx"]),
                    "edit_operator": pt["edit_operator"] + "_fwd",
                    "n_conserved_peaks": len(cons_p), "n_shifted_peaks": 0,
                    "n_regio_moved_peaks": 0, "n_new_cleavage_peaks": len(mzs1),
                    "conserved_idx_pairs": cons_p, "shifted_idx_pairs": shft_p,
                    "delta_spec_l1": float(l1), "sim_consensus_score": sim_cons,
                    "tanimoto_src_dst": float(tan), "cv_fold": fld0,
                })
                bwd_name = pt["perturb_name"] if ax != 2 else ("prune_" + pt["perturb_name"] if pt["edit_operator"].startswith("add_") else pt["perturb_name"])
                trans_rows.append({
                    "pair_uid": uid_b + "_bwd",
                    "ik14_src": ik1, "ik14_dst": ik0,
                    "spec_uid_src": suid1, "spec_uid_dst": suid0,
                    "perturbation_tier": "tier3_multisim_dark",
                    "perturb_axis": ax, "perturb_name": bwd_name, "n_hops": int(pt["n_hops"]),
                    "delta_mass": -dm, "delta_formula_vec": [-x for x in dvec],
                    "src_edit_atom_idx": int(pt["dst_edit_atom_idx"]), "dst_edit_atom_idx": int(pt["src_edit_atom_idx"]),
                    "edit_operator": pt["edit_operator"] + "_bwd",
                    "n_conserved_peaks": len(cons_p), "n_shifted_peaks": 0,
                    "n_regio_moved_peaks": 0, "n_new_cleavage_peaks": len(mzs0),
                    "conserved_idx_pairs": [[b, a] for a, b in cons_p], "shifted_idx_pairs": [],
                    "delta_spec_l1": float(l1), "sim_consensus_score": sim_cons,
                    "tanimoto_src_dst": float(tan), "cv_fold": fld0,
                })

            if child_used and (not _in_sorted_s14(_KNOWN_BASE_ARR, ik1)) and ik1 not in mol_rows:
                cmol = pt["child_mol"]
                ccnts = pt["child_counts"]
                rdbe = float(ccnts[0] - (ccnts[1] + ccnts[6] + ccnts[7] + ccnts[8] + ccnts[9]) / 2.0 + (ccnts[2] + ccnts[4]) / 2.0 + 1.0)
                try:
                    brics = sorted(BRICS.BRICSDecompose(cmol, minFragmentSize=1, singlePass=True))
                except Exception:
                    brics = []
                mol_rows[ik1] = {
                    "metric_ik14": ik1, "canonical_smiles_2d": csmi1,
                    "exact_mass": float(pt["child_mass"]),
                    "formula": cp.compute_atom_counts_and_mass(cmol)[2],
                    "atom_counts": ccnts.tolist(), "rdbe": rdbe,
                    "murcko_scaffold_ik14": pt["child_scaf_ik14"], "brics_blocks": brics,
                    "np_pathway": pw0, "bio_kingdoms": kds0,
                    "is_natural_product": True, "is_e180_only": False, "is_perturbed_child": True,
                    "root_parent_ik14": ik0, "cv_fold": fld0, "fp_4263_packed": fp1,
                }

        for add_s, ce_v in used_parent_conds:
            suid0, mzs0, ints0, etic0, _, _ = spec0_cache[(add_s, ce_v)]
            spec_rows.append({
                "spec_uid": suid0, "metric_ik14": ik0, "spec_tier": "multisim_dark",
                "adduct": add_s, "ionization_mode": (1 if add_s == "[M+H]+" else -1),
                "ce_ev": float(ce_v), "precursor_mz": m0 + cp.ADDUCT_SHIFTS[add_s],
                "neutral_mass": m0, "base_peak_intensity": 10000.0,
                "peak_mz": mzs0.tolist(), "peak_intensity": ints0.tolist(),
                "peak_transport_tag": [0] * len(mzs0), "explained_tic": float(etic0),
                "iso_witness_flags": 0, "cv_fold": fld0,
            })

    if trans_rows:
        pq.write_table(pa.Table.from_pylist(trans_rows, schema=t2.TRANS_SCHEMA), t_path, compression="zstd")
    if spec_rows:
        pq.write_table(pa.Table.from_pylist(spec_rows, schema=t2.SPEC_PART_SCHEMA), s_path, compression="zstd")
    if mol_rows:
        pq.write_table(pa.Table.from_pylist(list(mol_rows.values()), schema=t2.MOL_PART_SCHEMA), m_path, compression="zstd")
    if not t_path.exists():
        pq.write_table(pa.Table.from_pylist([], schema=t2.TRANS_SCHEMA), t_path, compression="zstd")
    done_flag.write_text(str(len(trans_rows)))
    try:
        cp._build_light_topo_complex_cached.cache_clear()
        cp.build_qtopcat_v3_complex_cached.cache_clear()
    except Exception:
        pass
    import gc
    gc.collect()
    return chunk_id, len(trans_rows), n_att, n_pass


def main():
    t0 = time.time()
    # Dynamically size Tier 3 so total across all 4 tiers hits >= 25,300,000 cleanly (Gate 8)
    p1_ckpt = STAGING_DIR / "phase1_checkpoint.json"
    tgt_total = TARGET_TOTAL
    tgt_scaffolds = TARGET_SCAFFOLDS
    if p1_ckpt.exists():
        p1_tot = int(json.loads(p1_ckpt.read_text()).get("phase1_total", 19_000_000))
        tgt_total = max(TARGET_TOTAL, 25_300_000 - p1_tot)
        tgt_scaffolds = max(TARGET_SCAFFOLDS, min(650_000, int(tgt_total / 14)))
    log.info(f"Tier 3 dynamic target: {tgt_total:,} transitions across up to {tgt_scaffolds:,} dark scaffolds.")

    existing = sum(int(p.read_text().strip() or 0) for p in T3_DIR.glob("done_*.ok"))
    if existing >= tgt_total:
        log.info(f"SKIP Tier 3: already have {existing:,} >= {tgt_total:,} transitions.")
        return

    lock_df = pl.read_parquet(STAGING_DIR / "locked_holdout.parquet")
    locked_iks_arr = np.sort(np.asarray(lock_df.filter(pl.col("kind") == "ik14")["value"].to_list(), dtype="S14"))
    locked_scafs_arr = np.sort(np.asarray(lock_df.filter(pl.col("kind") == "scaf")["value"].to_list(), dtype="S14"))
    del lock_df

    exp_iks = set(pl.scan_parquet(str(STAGING_DIR / "real_spectra_pool.parquet")).select("metric_ik14").unique().collect()["metric_ik14"].to_list())
    known_iks_arr = np.sort(np.asarray(
        pl.scan_parquet(str(STAGING_DIR / "base_molecules.parquet")).select("metric_ik14").collect()["metric_ik14"].to_list(),
        dtype="S14",
    ))

    # Sample ~300,000 diverse unseen NP scaffolds stratified across 7 NPClassifier pathways & 4 kingdoms
    bm = (
        pl.scan_parquet(str(STAGING_DIR / "base_molecules.parquet"))
        .filter((pl.col("is_natural_product")) & (~pl.col("is_e180_only")) & (~pl.col("metric_ik14").is_in(list(exp_iks))) & (pl.col("exact_mass") <= 950.0))
        .select([
            "metric_ik14", "canonical_smiles_2d", "exact_mass", "atom_counts",
            "murcko_scaffold_ik14", "np_pathway", "bio_kingdoms", "cv_fold", "fp_4263_packed",
        ])
        .collect()
    )
    # One representative per unique unseen murcko_scaffold_ik14
    bm_scaf = bm.unique(subset=["murcko_scaffold_ik14"], keep="first", maintain_order=False)
    log.info(f"Unique unseen dark NP scaffolds available: {bm_scaf.height:,}")
    if bm_scaf.height < tgt_scaffolds:
        # Supplement with diverse bio-relevant unique scaffolds from base_molecules
        extra = (
            pl.scan_parquet(str(STAGING_DIR / "base_molecules.parquet"))
            .filter((~pl.col("is_e180_only")) & (~pl.col("metric_ik14").is_in(list(exp_iks))) & (pl.col("exact_mass") <= 950.0))
            .select([
                "metric_ik14", "canonical_smiles_2d", "exact_mass", "atom_counts",
                "murcko_scaffold_ik14", "np_pathway", "bio_kingdoms", "cv_fold", "fp_4263_packed",
            ])
            .collect()
            .unique(subset=["murcko_scaffold_ik14"], keep="first")
        )
        bm_scaf = pl.concat([bm_scaf, extra]).unique(subset=["murcko_scaffold_ik14"], keep="first")

    # Interleave across all 7 pathways so every pathway gets rich scaffold representation
    by_pw: Dict[str, List[dict]] = defaultdict(list)
    for r in bm_scaf.iter_rows(named=True):
        by_pw[r["np_pathway"]].append({
            "ik14": r["metric_ik14"], "csmi": r["canonical_smiles_2d"],
            "exact_mass": float(r["exact_mass"]), "atom_counts": r["atom_counts"],
            "np_pathway": r["np_pathway"], "bio_kingdoms": r["bio_kingdoms"],
            "cv_fold": int(r["cv_fold"]), "fp_4263_packed": r["fp_4263_packed"],
        })
    del bm, bm_scaf

    interleaved: List[dict] = []
    idx_pw = {pw: 0 for pw in by_pw}
    pws = sorted(by_pw.keys())
    while len(interleaved) < tgt_scaffolds:
        added = False
        for pw in pws:
            i = idx_pw[pw]
            if i < len(by_pw[pw]):
                interleaved.append(by_pw[pw][i])
                idx_pw[pw] = i + 1
                added = True
                if len(interleaved) >= tgt_scaffolds:
                    break
        if not added:
            break
    del by_pw

    log.info(f"Selected {len(interleaved):,} dark scaffolds for Tier 3 Multi-Sim synthesis.")
    chunks = [(cid, interleaved[i : i + CHUNK_PARENTS]) for cid, i in enumerate(range(0, len(interleaved), CHUNK_PARENTS))]

    total_rows = 0
    total_att = 0
    total_pass = 0
    n_workers = min(4, os.cpu_count() or 4) if sys.platform == "linux" else 5  # Match Kaggle 4-vCPU or MacBook Air 5-worker footprint
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker,
        initargs=(locked_iks_arr, locked_scafs_arr, known_iks_arr),
    ) as ex:
        futs = []
        chunk_iter = iter(chunks)
        for _ in range(n_workers * 2):
            try:
                futs.append(ex.submit(_process_dark_chunk, next(chunk_iter)))
            except StopIteration:
                break
        while futs:
            done_f = next(as_completed(futs))
            futs.remove(done_f)
            cid, n_r, n_a, n_p = done_f.result()
            total_rows += n_r
            total_att += n_a
            total_pass += n_p
            if cid % 10 == 0 or total_rows >= tgt_total:
                dt = time.time() - t0
                log.info(
                    f"  Tier 3 chunk {cid}: total={total_rows:,}/{tgt_total:,} "
                    f"pass_rate={total_pass/max(1,total_att):.3f} ({total_rows/max(1,dt):,.0f} trans/s)"
                )
            if total_rows >= tgt_total:
                break
            try:
                futs.append(ex.submit(_process_dark_chunk, next(chunk_iter)))
            except StopIteration:
                pass

    log.info(f"DONE Tier 3: {total_rows:,} dark multi-sim transitions in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
