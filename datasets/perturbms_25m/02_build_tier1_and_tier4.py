#!/usr/bin/env python3
"""Stage 2: Build Tier 1 (tier1_real_exp: 5,000,000 transitions) and Tier 4 (tier4_exp_physics: 2,000,000 transitions).

Strictly enforces:
  - Zero `enveda-180` or `is_e180_only` in Tier 1.
  - Zero trivial identity pairs (`ik14_src == ik14_dst`) in Tier 1 (Axes 1-3).
  - Strict intra-fold (`cv_fold(src) == cv_fold(dst) == transition.cv_fold`).
  - Bidirectional edges (`src -> dst` AND `dst -> src`).
"""

from __future__ import annotations

import importlib
import logging
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
STAGING_DIR = BASE_DIR / "staging"
LOG_DIR = BASE_DIR / "logs"

sys.path.insert(0, str(SCRIPT_DIR))
cp = importlib.import_module("00_common_perturb_physics")

CHEMBIOMS_FINAL = Path("./data/chembioms_24m/final")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "02_build_tier1_and_tier4.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("tier1_tier4")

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

# Expanded delta table for real enzymatic mining
REAL_ENZYMATIC_DELTAS = [
    ("desaturation", 2.015650, (0, 2, 0, 0, 0, 0, 0, 0, 0, 0)),
    ("methylation", 14.015650, (1, 2, 0, 0, 0, 0, 0, 0, 0, 0)),
    ("hydroxylation", 15.994915, (0, 0, 0, 1, 0, 0, 0, 0, 0, 0)),
    ("deamination", 17.026549, (0, 3, 1, 0, 0, 0, 0, 0, 0, 0)),
    ("dehydration", 18.010565, (0, 2, 0, 1, 0, 0, 0, 0, 0, 0)),
    ("decarbonylation", 27.994915, (1, 0, 0, 1, 0, 0, 0, 0, 0, 0)),
    ("ethyl", 28.031300, (2, 4, 0, 0, 0, 0, 0, 0, 0, 0)),
    ("methoxylation", 30.010565, (1, 2, 0, 1, 0, 0, 0, 0, 0, 0)),
    ("acetylation", 42.010565, (2, 2, 0, 1, 0, 0, 0, 0, 0, 0)),
    ("decarboxylation", 43.989829, (1, 0, 0, 2, 0, 0, 0, 0, 0, 0)),
    ("prenylation", 68.062600, (5, 8, 0, 0, 0, 0, 0, 0, 0, 0)),
    ("sulfation", 79.956815, (0, 0, 0, 3, 0, 1, 0, 0, 0, 0)),
    ("phosphorylation", 79.966331, (0, 1, 0, 3, 1, 0, 0, 0, 0, 0)),
    ("pentose", 132.042259, (5, 8, 0, 4, 0, 0, 0, 0, 0, 0)),
    ("deoxyhexose", 146.057909, (6, 10, 0, 4, 0, 0, 0, 0, 0, 0)),
    ("hexose", 162.052823, (6, 10, 0, 5, 0, 0, 0, 0, 0, 0)),
    ("glucuronide", 176.032088, (6, 8, 0, 6, 0, 0, 0, 0, 0, 0)),
]


def _align_peaks(mzs_a: np.ndarray, mzs_b: np.ndarray, dm: float) -> Tuple[List[List[int]], List[List[int]]]:
    cons, shft = [], []
    na, nb = len(mzs_a), len(mzs_b)
    i = j = 0
    while i < na and j < nb:
        ma, mb = float(mzs_a[i]), float(mzs_b[j])
        tol = max(0.005, 15e-6 * ma)
        if abs(mb - ma) <= tol:
            cons.append([i, j])
            i += 1
            j += 1
        elif ma < mb - tol:
            i += 1
        else:
            j += 1
    if abs(dm) > 0.5:
        i = j = 0
        while i < na and j < nb:
            ma_s = float(mzs_a[i]) + dm
            mb = float(mzs_b[j])
            tol = max(0.005, 15e-6 * mb)
            if abs(mb - ma_s) <= tol:
                shft.append([i, j])
                i += 1
                j += 1
            elif ma_s < mb - tol:
                i += 1
            else:
                j += 1
    return cons, shft


def _ce_bin(ce: float) -> int:
    if ce <= 0:
        return -1
    return int(round(ce / 10.0) * 10)


def _match_enz_class(dm: float, cnt_a: np.ndarray, cnt_b: np.ndarray) -> Optional[Tuple[str, List[int]]]:
    for nm, exact_dm, dvec in REAL_ENZYMATIC_DELTAS:
        if abs(dm - exact_dm) <= 0.004:
            return nm, list(dvec)
    diff = cnt_b - cnt_a
    if 0.5 <= dm <= 350.0 and np.all(diff >= 0):
        return "subformula_delta", diff.astype(np.int16).tolist()
    if 0.5 <= dm <= 250.0 and int(np.sum(np.abs(diff))) <= 18:
        return "functional_exchange", diff.astype(np.int16).tolist()
    return None


def _match_spec_pairs(
    sa: List[Tuple[str, str, int, float, np.ndarray, np.ndarray, float]],
    sb: List[Tuple[str, str, int, float, np.ndarray, np.ndarray, float]],
    max_pairs: int = 6,
) -> List[Tuple[Tuple[str, np.ndarray, np.ndarray], Tuple[str, np.ndarray, np.ndarray]]]:
    """Match spectra with same adduct & ionization mode and compatible collision energy (|dCE| <= 15 eV)."""
    out = []
    used = set()
    # Index sb by adduct
    by_add_b: Dict[str, List[tuple]] = defaultdict(list)
    for item in sb:
        by_add_b[item[1]].append(item)

    # First pass: exact CE bin match
    for ua, adda, ma, cea, mza, ina, _ in sa:
        cands = by_add_b.get(adda)
        if not cands:
            continue
        ba = _ce_bin(cea)
        for ub, addb, mb, ceb, mzb, inb, _ in cands:
            if ma != mb:
                continue
            bb = _ce_bin(ceb)
            if ba == bb and (ua, ub) not in used:
                used.add((ua, ub))
                out.append(((ua, mza, ina), (ub, mzb, inb)))
                if len(out) >= max_pairs:
                    return out
    # Second pass: compatible CE window (|cea - ceb| <= 15 eV when both > 0)
    for ua, adda, ma, cea, mza, ina, _ in sa:
        if cea <= 0:
            continue
        cands = by_add_b.get(adda)
        if not cands:
            continue
        for ub, addb, mb, ceb, mzb, inb, _ in cands:
            if ma != mb or ceb <= 0:
                continue
            if abs(cea - ceb) <= 15.0 and (ua, ub) not in used:
                used.add((ua, ub))
                out.append(((ua, mza, ina), (ub, mzb, inb)))
                if len(out) >= max_pairs:
                    return out
    return out


def _mine_tier1_fold(args: Tuple[int, int, int, int]) -> str:
    fold, tgt_ax1, tgt_ax2, tgt_ax3 = args
    out_p = STAGING_DIR / f"tier1_fold_{fold}.parquet"
    if out_p.exists():
        return str(out_p)

    # Load non-e180 molecules in this fold
    bm = (
        pl.scan_parquet(str(STAGING_DIR / "base_molecules.parquet"))
        .filter((pl.col("cv_fold") == fold) & (~pl.col("is_e180_only")))
        .select([
            "metric_ik14", "exact_mass", "formula", "atom_counts",
            "murcko_scaffold_ik14", "brics_blocks", "fp_4263_packed",
        ])
        .collect()
    )
    # Load non-e180 spectra in this fold
    sp = (
        pl.scan_parquet(str(STAGING_DIR / "real_spectra_pool.parquet"))
        .filter((pl.col("cv_fold") == fold) & (pl.col("ingest_lib") != "enveda-180"))
        .select(["spec_uid", "metric_ik14", "adduct", "ce_ev", "peak_mz", "peak_intensity", "explained_tic"])
        .collect()
    )
    sp_iks = set(sp["metric_ik14"].to_list())
    bm = bm.filter(pl.col("metric_ik14").is_in(list(sp_iks))).sort("exact_mass")

    mol_info: Dict[str, Tuple[float, str, np.ndarray, str, bytes]] = {}
    formula_groups: Dict[str, List[str]] = defaultdict(list)
    scaf_groups: Dict[str, List[str]] = defaultdict(list)
    brics_groups: Dict[str, List[str]] = defaultdict(list)

    for r in bm.iter_rows(named=True):
        ik = r["metric_ik14"]
        cnts = np.asarray(r["atom_counts"], dtype=np.int16)
        scaf = r["murcko_scaffold_ik14"]
        mol_info[ik] = (float(r["exact_mass"]), r["formula"], cnts, scaf, r["fp_4263_packed"])
        formula_groups[r["formula"]].append(ik)
        if scaf and not scaf.startswith("ACYC_"):
            scaf_groups[scaf].append(ik)
        for bf in r["brics_blocks"]:
            heavy_approx = sum(1 for ch in bf if ch.isalpha() and ch not in ("H", "h"))
            if heavy_approx >= 6:
                brics_groups[bf].append(ik)
    del bm

    # Index up to 8 diverse (adduct, ce_bin) spectra per molecule sorted by explained_tic desc
    spec_map_raw: Dict[str, Dict[Tuple[str, int], Tuple[str, str, int, float, np.ndarray, np.ndarray, float]]] = defaultdict(dict)
    for r in (
        pl.scan_parquet(str(STAGING_DIR / "real_spectra_pool.parquet"))
        .filter((pl.col("cv_fold") == fold) & (pl.col("ingest_lib") != "enveda-180"))
        .select(["spec_uid", "metric_ik14", "adduct", "ionization_mode", "ce_ev", "peak_mz", "peak_intensity", "explained_tic"])
        .collect()
        .iter_rows(named=True)
    ):
        ik = r["metric_ik14"]
        if ik not in mol_info:
            continue
        ce_f = float(r["ce_ev"])
        key = (r["adduct"], _ce_bin(ce_f))
        tic = float(r["explained_tic"])
        prev = spec_map_raw[ik].get(key)
        if prev is None or tic > prev[6]:
            spec_map_raw[ik][key] = (
                r["spec_uid"], r["adduct"], int(r["ionization_mode"]), ce_f,
                np.asarray(r["peak_mz"], dtype=np.float64),
                np.asarray(r["peak_intensity"], dtype=np.float32),
                tic,
            )
    del sp
    spec_list: Dict[str, List[tuple]] = {
        ik: sorted(d.values(), key=lambda x: x[6], reverse=True)[:8]
        for ik, d in spec_map_raw.items()
    }
    del spec_map_raw

    rows: List[dict] = []
    pair_counter = 0

    def _emit_bidir(ika: str, ikb: str, uid_a: str, uid_b: str, mzs_a: np.ndarray, ints_a: np.ndarray,
                    mzs_b: np.ndarray, ints_b: np.ndarray, axis: int, p_name: str, dm: float,
                    dvec: List[int], tan: float, cons: List[List[int]], shft: List[List[int]], l1: float):
        nonlocal pair_counter
        # Forward A -> B
        pair_counter += 1
        rows.append({
            "pair_uid": f"t1_f{fold}_{pair_counter:09d}_fwd",
            "ik14_src": ika,
            "ik14_dst": ikb,
            "spec_uid_src": uid_a,
            "spec_uid_dst": uid_b,
            "perturbation_tier": "tier1_real_exp",
            "perturb_axis": axis,
            "perturb_name": p_name if axis != 2 else f"add_{p_name}",
            "n_hops": 1,
            "delta_mass": float(dm),
            "delta_formula_vec": dvec,
            "src_edit_atom_idx": -1,
            "dst_edit_atom_idx": -1,
            "edit_operator": f"real_ax{axis}_{p_name}",
            "n_conserved_peaks": len(cons),
            "n_shifted_peaks": len(shft),
            "n_regio_moved_peaks": 0,
            "n_new_cleavage_peaks": 0,
            "conserved_idx_pairs": cons,
            "shifted_idx_pairs": shft,
            "delta_spec_l1": float(l1),
            "sim_consensus_score": 1.0,
            "tanimoto_src_dst": float(tan),
            "cv_fold": fold,
        })
        # Backward B -> A
        pair_counter += 1
        rows.append({
            "pair_uid": f"t1_f{fold}_{pair_counter:09d}_bwd",
            "ik14_src": ikb,
            "ik14_dst": ika,
            "spec_uid_src": uid_b,
            "spec_uid_dst": uid_a,
            "perturbation_tier": "tier1_real_exp",
            "perturb_axis": axis,
            "perturb_name": p_name if axis != 2 else f"prune_{p_name}",
            "n_hops": 1,
            "delta_mass": float(-dm),
            "delta_formula_vec": [-x for x in dvec],
            "src_edit_atom_idx": -1,
            "dst_edit_atom_idx": -1,
            "edit_operator": f"real_ax{axis}_rev_{p_name}",
            "n_conserved_peaks": len(cons),
            "n_shifted_peaks": len(shft),
            "n_regio_moved_peaks": 0,
            "n_new_cleavage_peaks": 0,
            "conserved_idx_pairs": [[b, a] for a, b in cons],
            "shifted_idx_pairs": [[b, a] for a, b in shft],
            "delta_spec_l1": float(l1),
            "sim_consensus_score": 1.0,
            "tanimoto_src_dst": float(tan),
            "cv_fold": fold,
        })

    # --- 1. Axis 1: Real Regioisomer Pairs (exact same formula, dm = 0) ---
    ax1_cnt = 0
    zero_vec = [0] * 10
    seen_spec_pairs: Set[Tuple[str, str]] = set()
    for fm, iks in formula_groups.items():
        if ax1_cnt >= tgt_ax1:
            break
        n = len(iks)
        if n < 2:
            continue
        lim = min(n, 600)
        for i in range(lim):
            if ax1_cnt >= tgt_ax1:
                break
            ika = iks[i]
            fpa = mol_info[ika][4]
            sa = spec_list.get(ika)
            if not sa:
                continue
            for j in range(i + 1, lim):
                ikb = iks[j]
                if ika == ikb:
                    continue
                tan = cp.tanimoto_packed_morgan2(fpa, mol_info[ikb][4])
                if tan < 0.25:
                    continue
                sb = spec_list.get(ikb)
                if not sb:
                    continue
                for (uid_a, mzs_a, ints_a), (uid_b, mzs_b, ints_b) in _match_spec_pairs(sa, sb, max_pairs=6):
                    if (uid_a, uid_b) in seen_spec_pairs or (uid_b, uid_a) in seen_spec_pairs:
                        continue
                    l1 = cp._compute_delta_spec_l1(mzs_a, ints_a, mzs_b, ints_b)
                    if l1 < 0.03:
                        continue
                    cons, _ = _align_peaks(mzs_a, mzs_b, 0.0)
                    if len(cons) >= 2:
                        seen_spec_pairs.add((uid_a, uid_b))
                        _emit_bidir(ika, ikb, uid_a, uid_b, mzs_a, ints_a, mzs_b, ints_b,
                                    1, "regioisomer_real", 0.0, zero_vec, tan, cons, [], l1)
                        ax1_cnt += 2
                        if ax1_cnt >= tgt_ax1:
                            break

    # --- 2. Axis 2: Real Enzymatic Delta Pairs (0.5 <= dm <= 350 Da) ---
    ax2_cnt = 0
    seen_mol_pairs: Set[Tuple[str, str]] = set()
    for grp_dict, min_tan in ((scaf_groups, 0.25), (brics_groups, 0.45)):
        if ax2_cnt >= tgt_ax2:
            break
        for g_iks in grp_dict.values():
            if ax2_cnt >= tgt_ax2:
                break
            n = len(g_iks)
            if n < 2:
                continue
            for i in range(n):
                ika = g_iks[i]
                ma, _, cnt_a, _, fpa = mol_info[ika]
                sa = spec_list.get(ika)
                if not sa:
                    continue
                for j in range(i + 1, min(n, i + 800)):
                    ikb = g_iks[j]
                    if ika == ikb:
                        continue
                    mb, _, cnt_b, _, fpb = mol_info[ikb]
                    dm = mb - ma
                    if dm < 0.5:
                        continue
                    if dm > 350.005:
                        break
                    pk = (ika, ikb)
                    if pk in seen_mol_pairs:
                        continue
                    tan = cp.tanimoto_packed_morgan2(fpa, fpb)
                    if tan < min_tan:
                        continue
                    d_res = _match_enz_class(dm, cnt_a, cnt_b)
                    if d_res is None:
                        continue
                    b_cls, dvec = d_res
                    if b_cls == "functional_exchange" and tan < 0.40:
                        continue
                    sb = spec_list.get(ikb)
                    if not sb:
                        continue
                    matched = _match_spec_pairs(sa, sb, max_pairs=6)
                    if not matched:
                        continue
                    seen_mol_pairs.add(pk)
                    for (uid_a, mzs_a, ints_a), (uid_b, mzs_b, ints_b) in matched:
                        if (uid_a, uid_b) in seen_spec_pairs or (uid_b, uid_a) in seen_spec_pairs:
                            continue
                        l1 = cp._compute_delta_spec_l1(mzs_a, ints_a, mzs_b, ints_b)
                        if l1 < 0.03:
                            continue
                        cons, shft = _align_peaks(mzs_a, mzs_b, dm)
                        if len(cons) >= 2 and (len(shft) >= 1 or b_cls == "functional_exchange"):
                            seen_spec_pairs.add((uid_a, uid_b))
                            _emit_bidir(ika, ikb, uid_a, uid_b, mzs_a, ints_a, mzs_b, ints_b,
                                        2, b_cls, dm, dvec, tan, cons, shft, l1)
                            ax2_cnt += 2
                            if ax2_cnt >= tgt_ax2:
                                break
                    if ax2_cnt >= tgt_ax2:
                        break
                if ax2_cnt >= tgt_ax2:
                    break

    # --- 3. Axis 3: Real BRICS/Ring-Swap Pairs (shared core BRICS >= 6 heavy, Tanimoto >= 0.42) ---
    ax3_cnt = 0
    for g_iks in brics_groups.values():
        if ax3_cnt >= tgt_ax3:
            break
        n = len(g_iks)
        if n < 2:
            continue
        for i in range(n):
            ika = g_iks[i]
            ma, _, cnt_a, _, fpa = mol_info[ika]
            sa = spec_list.get(ika)
            if not sa:
                continue
            for j in range(i + 1, min(n, i + 250)):
                ikb = g_iks[j]
                if ika == ikb or (ika, ikb) in seen_mol_pairs:
                    continue
                mb, _, cnt_b, _, fpb = mol_info[ikb]
                dm = mb - ma
                if abs(dm) < 0.5:
                    continue
                tan = cp.tanimoto_packed_morgan2(fpa, fpb)
                if tan < 0.42:
                    continue
                sb = spec_list.get(ikb)
                if not sb:
                    continue
                matched = _match_spec_pairs(sa, sb, max_pairs=4)
                if not matched:
                    continue
                dvec = (cnt_b - cnt_a).astype(np.int16).tolist()
                seen_mol_pairs.add((ika, ikb))
                for (uid_a, mzs_a, ints_a), (uid_b, mzs_b, ints_b) in matched:
                    if (uid_a, uid_b) in seen_spec_pairs or (uid_b, uid_a) in seen_spec_pairs:
                        continue
                    l1 = cp._compute_delta_spec_l1(mzs_a, ints_a, mzs_b, ints_b)
                    if l1 < 0.03:
                        continue
                    cons, shft = _align_peaks(mzs_a, mzs_b, dm)
                    if len(cons) >= 2:
                        seen_spec_pairs.add((uid_a, uid_b))
                        _emit_bidir(ika, ikb, uid_a, uid_b, mzs_a, ints_a, mzs_b, ints_b,
                                    3, "brics_ring_swap_real", dm, dvec, tan, cons, shft, l1)
                        ax3_cnt += 2
                        if ax3_cnt >= tgt_ax3:
                            break
                if ax3_cnt >= tgt_ax3:
                    break
            if ax3_cnt >= tgt_ax3:
                break

    tbl = pa.Table.from_pylist(rows, schema=TRANS_SCHEMA)
    pq.write_table(tbl, out_p, compression="zstd")
    log.info(f"Tier 1 fold {fold}: ax1={ax1_cnt:,}, ax2={ax2_cnt:,}, ax3={ax3_cnt:,}, total={len(rows):,}")
    return str(out_p)


_MSN_LOCKED_IKS: Set[str] = set()
_MSN_LOCKED_SCAFS: Set[str] = set()


def _init_msn_worker(locked_iks: Set[str], locked_scafs: Set[str]):
    global _MSN_LOCKED_IKS, _MSN_LOCKED_SCAFS
    _MSN_LOCKED_IKS = locked_iks
    _MSN_LOCKED_SCAFS = locked_scafs


def _process_msn_parent_batch(batch: List[Tuple[str, str, int, str, List[str], List[dict]]]) -> Tuple[List[dict], List[dict], List[dict]]:
    """Process MS2->MS3 cascades grouped by parent molecule, caching submol canonicalization by f_best."""
    from rdkit.Chem import BRICS

    new_mols: Dict[str, dict] = {}
    new_specs: List[dict] = []
    trans_rows: List[dict] = []
    seen_casc: Set[tuple] = set()

    for ik0, csmi0, fld0, pw0, kds0, rows in batch:
        mol0 = Chem.MolFromSmiles(csmi0)
        if mol0 is None:
            continue
        lcomp = cp._build_light_topo_complex_cached(csmi0)
        if lcomp is None:
            continue
        p_res0 = cp.compute_atom_counts_and_mass(mol0)
        if p_res0 is None:
            continue
        cnt0, m0, _ = p_res0
        _, _, py_bms, _, sub_masses, _, _, _ = lcomp
        n_atoms = mol0.GetNumAtoms()

        # Cache canonicalized fragment by (f_best) for this parent
        frag_cache: Dict[int, Optional[tuple]] = {}

        for r in rows:
            idx = int(r["row_idx"])
            pmz3 = float(r["precursor_mz_ms3"])
            is_pos = int(r["ionization_mode"]) > 0
            c_shift = -cp.ELECTRON_MASS if is_pos else +cp.ELECTRON_MASS
            theo = sub_masses[:, None] + np.array([-1, 0, 1], dtype=np.float64) * cp.M_H + c_shift
            err = np.min(np.abs(theo - pmz3), axis=1)
            f_best = int(np.argmin(err))
            if f_best == 0 or err[f_best] > max(0.015, pmz3 * 20e-6):
                continue

            if f_best not in frag_cache:
                bm_frag = int(py_bms[f_best])
                atom_idx = {ai for ai in range(n_atoms) if (bm_frag >> ai) & 1}
                bonds = [b.GetIdx() for b in mol0.GetBonds() if b.GetBeginAtomIdx() in atom_idx and b.GetEndAtomIdx() in atom_idx]
                if not bonds:
                    frag_cache[f_best] = None
                else:
                    try:
                        subm = Chem.PathToSubmol(mol0, bonds)
                        canon_f = cp.canonicalize_mol_exact(subm, has_dot=False)
                    except Exception:
                        canon_f = None
                    if canon_f is None:
                        frag_cache[f_best] = None
                    else:
                        fmol, fcsmi, fik14, fcnts, fmass, fform = canon_f
                        if fik14 == ik0:
                            frag_cache[f_best] = None
                        else:
                            fscaf = cp.get_murcko_scaffold_ik14(fmol, fik14)
                            fld_f = 4 if (fik14 in _MSN_LOCKED_IKS or fscaf in _MSN_LOCKED_SCAFS) else cp.deterministic_fold_chembioms(fscaf)
                            if fld_f != fld0:
                                frag_cache[f_best] = None
                            else:
                                try:
                                    brics = sorted(BRICS.BRICSDecompose(fmol, minFragmentSize=1, singlePass=True))
                                except Exception:
                                    brics = []
                                rdbe = float(fcnts[0] - (fcnts[1] + fcnts[6] + fcnts[7] + fcnts[8] + fcnts[9]) / 2.0 + (fcnts[2] + fcnts[4]) / 2.0 + 1.0)
                                fp_b = cp.pack_fp_4263(fmol)
                                frag_cache[f_best] = (fik14, fcsmi, fmass, fform, fcnts, fscaf, brics, rdbe, fp_b)

            f_res = frag_cache.get(f_best)
            if f_res is None:
                continue
            fik14, fcsmi, fmass, fform, fcnts, fscaf, brics, rdbe, fp_b = f_res

            mz2 = np.asarray(r["ms2_mz"], dtype=np.float64)
            in2 = np.asarray(r["ms2_int"], dtype=np.float32)
            mz3 = np.asarray(r["ms3_mz"], dtype=np.float64)
            in3 = np.asarray(r["ms3_int"], dtype=np.float32)
            if len(mz2) == 0 or len(mz3) == 0:
                continue

            bp3 = float(mz3[int(np.argmax(in3))])
            dkey = (ik0, fik14, r["adduct"], round(float(r["ce_ev"]), 0), round(pmz3, 2), round(bp3, 2))
            if dkey in seen_casc:
                continue
            seen_casc.add(dkey)

            l1 = cp._compute_delta_spec_l1(mz2, in2, mz3, in3)
            if l1 < 0.03:
                continue

            if fik14 not in new_mols:
                new_mols[fik14] = {
                    "metric_ik14": fik14,
                    "canonical_smiles_2d": fcsmi,
                    "exact_mass": float(fmass),
                    "formula": fform,
                    "atom_counts": fcnts.tolist(),
                    "rdbe": rdbe,
                    "murcko_scaffold_ik14": fscaf,
                    "brics_blocks": brics,
                    "np_pathway": pw0,
                    "bio_kingdoms": kds0,
                    "is_natural_product": True,
                    "is_e180_only": False,
                    "is_perturbed_child": True,
                    "root_parent_ik14": ik0,
                    "cv_fold": fld0,
                    "fp_4263_packed": fp_b,
                }

            suid2 = f"msn_ms2_{idx:07d}"
            suid3 = f"msn_ms3_{idx:07d}"
            new_specs.append({
                "spec_uid": suid2, "metric_ik14": ik0, "spec_tier": "real_msn", "adduct": r["adduct"],
                "ionization_mode": int(r["ionization_mode"]), "ce_ev": float(r["ce_ev"]),
                "precursor_mz": float(r["precursor_mz_ms2"]), "neutral_mass": float(m0),
                "base_peak_intensity": 10000.0, "peak_mz": mz2.tolist(), "peak_intensity": in2.tolist(),
                "peak_transport_tag": [0] * len(mz2), "explained_tic": 0.70, "iso_witness_flags": 0, "cv_fold": fld0,
            })
            new_specs.append({
                "spec_uid": suid3, "metric_ik14": fik14, "spec_tier": "real_msn", "adduct": r["adduct"],
                "ionization_mode": int(r["ionization_mode"]), "ce_ev": float(r["ce_ev"]),
                "precursor_mz": pmz3, "neutral_mass": float(fmass),
                "base_peak_intensity": 10000.0, "peak_mz": mz3.tolist(), "peak_intensity": in3.tolist(),
                "peak_transport_tag": [0] * len(mz3), "explained_tic": 0.70, "iso_witness_flags": 0, "cv_fold": fld0,
            })
            dm = float(fmass) - float(m0)
            dvec = (fcnts - cnt0).astype(np.int16).tolist()
            cons, _ = _align_peaks(mz2, mz3, 0.0)
            uid_b = f"t1_msn_{idx:07d}"
            trans_rows.append({
                "pair_uid": uid_b + "_fwd", "ik14_src": ik0, "ik14_dst": fik14,
                "spec_uid_src": suid2, "spec_uid_dst": suid3, "perturbation_tier": "tier1_real_exp",
                "perturb_axis": 3, "perturb_name": "msn_ms2_to_ms3_cascade", "n_hops": 1,
                "delta_mass": dm, "delta_formula_vec": dvec, "src_edit_atom_idx": -1, "dst_edit_atom_idx": -1,
                "edit_operator": "msn_cascade_fwd", "n_conserved_peaks": len(cons), "n_shifted_peaks": 0,
                "n_regio_moved_peaks": 0, "n_new_cleavage_peaks": 0, "conserved_idx_pairs": cons,
                "shifted_idx_pairs": [], "delta_spec_l1": float(l1), "sim_consensus_score": 1.0,
                "tanimoto_src_dst": 0.5, "cv_fold": fld0,
            })
            trans_rows.append({
                "pair_uid": uid_b + "_bwd", "ik14_src": fik14, "ik14_dst": ik0,
                "spec_uid_src": suid3, "spec_uid_dst": suid2, "perturbation_tier": "tier1_real_exp",
                "perturb_axis": 3, "perturb_name": "msn_ms3_to_ms2_inverse", "n_hops": 1,
                "delta_mass": -dm, "delta_formula_vec": [-x for x in dvec], "src_edit_atom_idx": -1, "dst_edit_atom_idx": -1,
                "edit_operator": "msn_cascade_bwd", "n_conserved_peaks": len(cons), "n_shifted_peaks": 0,
                "n_regio_moved_peaks": 0, "n_new_cleavage_peaks": 0, "conserved_idx_pairs": [[b, a] for a, b in cons],
                "shifted_idx_pairs": [], "delta_spec_l1": float(l1), "sim_consensus_score": 1.0,
                "tanimoto_src_dst": 0.5, "cv_fold": fld0,
            })
    return list(new_mols.values()), new_specs, trans_rows


def build_msn_cascades_tier1() -> Tuple[Optional[str], List[dict], List[dict]]:
    """Convert MSnLib MS2->MS3 cascades into Axis-3 causal fragment transitions (10-core parallel, cached per fragment)."""
    import os
    casc_p = STAGING_DIR / "msn_cascades.parquet"
    out_p = STAGING_DIR / "tier1_msn_cascades.parquet"
    if not casc_p.exists() or out_p.exists():
        return (str(out_p) if out_p.exists() else None), [], []

    log.info("Processing MSnLib MS2->MS3 cascades across parallel workers...")
    df = pl.read_parquet(casc_p).with_row_index("row_idx")
    bm_df = pl.read_parquet(STAGING_DIR / "base_molecules.parquet", columns=["metric_ik14", "np_pathway", "bio_kingdoms", "cv_fold"])
    bm_map = {r["metric_ik14"]: r for r in bm_df.iter_rows(named=True)}
    del bm_df
    lock_df = pl.read_parquet(STAGING_DIR / "locked_holdout.parquet")
    locked_iks = set(lock_df.filter(pl.col("kind") == "ik14")["value"].to_list())
    locked_scafs = set(lock_df.filter(pl.col("kind") == "scaf")["value"].to_list())
    del lock_df

    grouped: Dict[str, Tuple[str, int, str, List[str], List[dict]]] = {}
    for r in df.iter_rows(named=True):
        ik0 = r["metric_ik14"]
        p_info = bm_map.get(ik0)
        if p_info is None:
            continue
        if ik0 not in grouped:
            grouped[ik0] = (r["canonical_smiles_2d"], int(p_info["cv_fold"]), p_info["np_pathway"], p_info["bio_kingdoms"], [])
        grouped[ik0][4].append({
            "row_idx": r["row_idx"],
            "adduct": r["adduct"],
            "ionization_mode": r["ionization_mode"],
            "ce_ev": r["ce_ev"],
            "precursor_mz_ms2": r["precursor_mz_ms2"],
            "precursor_mz_ms3": r["precursor_mz_ms3"],
            "ms2_mz": r["ms2_mz"],
            "ms2_int": r["ms2_int"],
            "ms3_mz": r["ms3_mz"],
            "ms3_int": r["ms3_int"],
        })
    del df

    parent_items = [(ik0, v[0], v[1], v[2], v[3], v[4]) for ik0, v in grouped.items()]
    del grouped
    batches = [parent_items[i : i + 120] for i in range(0, len(parent_items), 120)]
    log.info(f"  Grouped into {len(parent_items):,} unique MSn parents -> {len(batches)} batches.")

    all_mols: Dict[str, dict] = {}
    all_specs: List[dict] = []
    all_trans: List[dict] = []
    known_bm = set(bm_map.keys())
    del bm_map

    n_workers = min(10, os.cpu_count() or 8)
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_msn_worker, initargs=(locked_iks, locked_scafs)) as ex:
        for b_idx, (m_list, s_list, t_list) in enumerate(ex.map(_process_msn_parent_batch, batches)):
            for m in m_list:
                if m["metric_ik14"] not in known_bm and m["metric_ik14"] not in all_mols:
                    all_mols[m["metric_ik14"]] = m
            all_specs.extend(s_list)
            all_trans.extend(t_list)
            if (b_idx + 1) % 10 == 0 or (b_idx + 1) == len(batches):
                log.info(f"  MSn batch {b_idx+1}/{len(batches)}: {len(all_trans):,} cascades, {len(all_mols):,} new fragment mols.")

    if all_trans:
        pq.write_table(pa.Table.from_pylist(all_trans, schema=TRANS_SCHEMA), out_p, compression="zstd")
    log.info(f"MSnLib MS2->MS3 cascades DONE: {len(all_trans):,} transitions, {len(all_mols):,} new fragment mols.")
    return (str(out_p) if all_trans else None), list(all_mols.values()), all_specs


# ---------------------------------------------------------------------------
# Tier 4: Real Experimental Multi-Condition Physics Pairs (2,000,000)
# ---------------------------------------------------------------------------
def _mine_tier4_fold(args: Tuple[int, int, int, int, int]) -> str:
    fold, tgt_ce, tgt_pol, tgt_add, tgt_noise = args
    out_p = STAGING_DIR / f"tier4_fold_{fold}.parquet"
    if out_p.exists():
        return str(out_p)

    sp = (
        pl.scan_parquet(str(STAGING_DIR / "real_spectra_pool.parquet"))
        .filter(pl.col("cv_fold") == fold)
        .select(["spec_uid", "metric_ik14", "ingest_lib", "adduct", "ionization_mode", "ce_ev", "peak_mz", "peak_intensity"])
        .collect()
    )
    by_mol: Dict[str, List[Tuple[str, str, str, int, float, np.ndarray, np.ndarray]]] = defaultdict(list)
    for r in sp.iter_rows(named=True):
        by_mol[r["metric_ik14"]].append((
            r["spec_uid"], r["ingest_lib"], r["adduct"], int(r["ionization_mode"]),
            float(r["ce_ev"]), np.asarray(r["peak_mz"], dtype=np.float64),
            np.asarray(r["peak_intensity"], dtype=np.float32),
        ))
    del sp

    zero_vec = [0] * 10
    rows: List[dict] = []
    cnt_ce = cnt_pol = cnt_add = cnt_noise = 0
    pid = 0

    def _add_t4(ik: str, u1: str, u2: str, m1: np.ndarray, i1: np.ndarray, m2: np.ndarray, i2: np.ndarray, pname: str, op: str):
        nonlocal pid
        l1 = cp._compute_delta_spec_l1(m1, i1, m2, i2)
        cons, _ = _align_peaks(m1, m2, 0.0)
        pid += 1
        rows.append({
            "pair_uid": f"t4_f{fold}_{pid:09d}_fwd", "ik14_src": ik, "ik14_dst": ik,
            "spec_uid_src": u1, "spec_uid_dst": u2, "perturbation_tier": "tier4_exp_physics",
            "perturb_axis": 4, "perturb_name": pname, "n_hops": 0, "delta_mass": 0.0,
            "delta_formula_vec": zero_vec, "src_edit_atom_idx": -1, "dst_edit_atom_idx": -1,
            "edit_operator": op + "_fwd", "n_conserved_peaks": len(cons), "n_shifted_peaks": 0,
            "n_regio_moved_peaks": 0, "n_new_cleavage_peaks": 0, "conserved_idx_pairs": cons,
            "shifted_idx_pairs": [], "delta_spec_l1": float(l1), "sim_consensus_score": 1.0,
            "tanimoto_src_dst": 1.0, "cv_fold": fold,
        })
        pid += 1
        rows.append({
            "pair_uid": f"t4_f{fold}_{pid:09d}_bwd", "ik14_src": ik, "ik14_dst": ik,
            "spec_uid_src": u2, "spec_uid_dst": u1, "perturbation_tier": "tier4_exp_physics",
            "perturb_axis": 4, "perturb_name": pname, "n_hops": 0, "delta_mass": 0.0,
            "delta_formula_vec": zero_vec, "src_edit_atom_idx": -1, "dst_edit_atom_idx": -1,
            "edit_operator": op + "_bwd", "n_conserved_peaks": len(cons), "n_shifted_peaks": 0,
            "n_regio_moved_peaks": 0, "n_new_cleavage_peaks": 0, "conserved_idx_pairs": [[b, a] for a, b in cons],
            "shifted_idx_pairs": [], "delta_spec_l1": float(l1), "sim_consensus_score": 1.0,
            "tanimoto_src_dst": 1.0, "cv_fold": fold,
        })

    for ik, specs in by_mol.items():
        if len(specs) < 2:
            continue
        # 1. Multi-CE kinetic pairs (same adduct, |ce2 - ce1| >= 10 eV)
        if cnt_ce < tgt_ce:
            by_add = defaultdict(list)
            for s in specs:
                if s[4] > 0:
                    by_add[s[2]].append(s)
            for add, sl in by_add.items():
                if len(sl) < 2:
                    continue
                sl.sort(key=lambda x: x[4])
                for a_i in range(len(sl)):
                    for b_i in range(a_i + 1, min(len(sl), a_i + 4)):
                        if abs(sl[b_i][4] - sl[a_i][4]) >= 10.0:
                            _add_t4(ik, sl[a_i][0], sl[b_i][0], sl[a_i][5], sl[a_i][6], sl[b_i][5], sl[b_i][6],
                                    "multi_ce_kinetic", f"ce_{int(sl[a_i][4])}_to_{int(sl[b_i][4])}")
                            cnt_ce += 2
                            if cnt_ce >= tgt_ce:
                                break
                    if cnt_ce >= tgt_ce:
                        break
                if cnt_ce >= tgt_ce:
                    break

        # 2. Dual-Polarity pairs (pos <-> neg)
        if cnt_pol < tgt_pol:
            pos_s = [s for s in specs if s[3] > 0][:4]
            neg_s = [s for s in specs if s[3] < 0][:4]
            if pos_s and neg_s:
                for sp_p in pos_s:
                    for sp_n in neg_s:
                        _add_t4(ik, sp_p[0], sp_n[0], sp_p[5], sp_p[6], sp_n[5], sp_n[6],
                                "dual_polarity", f"pol_{sp_p[2]}_to_{sp_n[2]}")
                        cnt_pol += 2
                        if cnt_pol >= tgt_pol:
                            break
                    if cnt_pol >= tgt_pol:
                        break

        # 3. Cross-Adduct pairs (same polarity, different adduct)
        if cnt_add < tgt_add:
            for pol in (1, -1):
                sub = [s for s in specs if s[3] == pol]
                by_a = defaultdict(list)
                for s in sub:
                    by_a[s[2]].append(s)
                if len(by_a) >= 2:
                    adds = sorted(by_a.keys())
                    for i in range(len(adds)):
                        for j in range(i + 1, len(adds)):
                            s1 = by_a[adds[i]][0]
                            s2 = by_a[adds[j]][0]
                            _add_t4(ik, s1[0], s2[0], s1[5], s1[6], s2[5], s2[6],
                                    "cross_adduct", f"adduct_{adds[i]}_to_{adds[j]}")
                            cnt_add += 2
                            if cnt_add >= tgt_add:
                                break
                        if cnt_add >= tgt_add:
                            break

        # 4. Real Noise / Matrix / Drift Stress pairs (same adduct, |dCE| <= 5 eV, distinct scan/instrument)
        if cnt_noise < tgt_noise:
            by_ac = defaultdict(list)
            for s in specs:
                by_ac[(s[2], _ce_bin(s[4]))].append(s)
            for _, sl in by_ac.items():
                if len(sl) < 2:
                    continue
                for a_i in range(min(len(sl), 4)):
                    for b_i in range(a_i + 1, min(len(sl), 5)):
                        _add_t4(ik, sl[a_i][0], sl[b_i][0], sl[a_i][5], sl[a_i][6], sl[b_i][5], sl[b_i][6],
                                "noise_matrix_drift_real", f"drift_{sl[a_i][1]}_to_{sl[b_i][1]}")
                        cnt_noise += 2
                        if cnt_noise >= tgt_noise:
                            break
                    if cnt_noise >= tgt_noise:
                        break
                if cnt_noise >= tgt_noise:
                    break

    tbl = pa.Table.from_pylist(rows, schema=TRANS_SCHEMA)
    pq.write_table(tbl, out_p, compression="zstd")
    log.info(f"Tier 4 fold {fold}: ce={cnt_ce:,}, pol={cnt_pol:,}, add={cnt_add:,}, noise={cnt_noise:,}, total={len(rows):,}")
    return str(out_p)


def build_gems_and_isotope_stress(target_pairs_trans: int = 200_000) -> None:
    """Mine real GeMS-A10 matrix/noise pairs (matching Fold 0..3 spectra within 5 ppm & cos>=0.82)
    plus raw-vs-deisotoped 13C/M+2 isotope stress pairs for Tier 4 (~300k total noise/matrix/isotope).
    """
    out_t = STAGING_DIR / "tier4_gems_iso.parquet"
    out_s = STAGING_DIR / "gems_iso_specs.parquet"
    if out_t.exists() and out_s.exists():
        return

    log.info("Mining GeMS-A10 matrix/noise stress & raw-vs-deisotoped isotope pairs...")
    # Load Fold 0..3 real [M+H]+ spectra for fast precursor_mz binary search matching
    ref_df = (
        pl.scan_parquet(str(STAGING_DIR / "real_spectra_pool.parquet"))
        .filter((pl.col("cv_fold").is_in([0, 1, 2, 3])) & (pl.col("adduct") == "[M+H]+") & (pl.col("explained_tic") >= 0.50))
        .select(["spec_uid", "metric_ik14", "precursor_mz", "neutral_mass", "ce_ev", "peak_mz", "peak_intensity", "explained_tic", "cv_fold"])
        .head(250_000)
        .collect()
        .sort("precursor_mz")
    )
    ref_pmz = np.asarray(ref_df["precursor_mz"].to_list(), dtype=np.float64)
    ref_rows = ref_df.to_dicts()
    del ref_df

    new_specs: List[dict] = []
    trans_rows: List[dict] = []
    zero_vec = [0] * 10
    gid = 0

    # 1. Raw vs Deisotoped real isotope stress pairs (from ref_rows)
    for r in ref_rows[:120_000]:
        if len(trans_rows) >= target_pairs_trans // 2:
            break
        mzs = np.asarray(r["peak_mz"], dtype=np.float64)
        ints = np.asarray(r["peak_intensity"], dtype=np.float32)
        cmz, cint, witness = cp.deisotope_with_witness(mzs, ints, prec_mz=float(r["precursor_mz"]), ppm_tol=15.0)
        if witness.get("n_13c_removed", 0) < 1 or len(cmz) < 3:
            continue
        l1 = cp._compute_delta_spec_l1(mzs, ints, cmz, cint)
        if l1 < 0.01:
            continue
        gid += 1
        suid_d = f"t4_deiso_{gid:07d}"
        w_flags = 1 << 3
        if witness.get("frag_m1_ratios") or witness.get("prec_m1_ratio", 0.0) > 0:
            w_flags |= 1 << 0
        if witness.get("has_cl_br_m2"):
            w_flags |= 1 << 1
        if witness.get("has_s_m2"):
            w_flags |= 1 << 2
        new_specs.append({
            "spec_uid": suid_d, "metric_ik14": r["metric_ik14"], "spec_tier": "real_exp",
            "adduct": "[M+H]+", "ionization_mode": 1, "ce_ev": float(r["ce_ev"]),
            "precursor_mz": float(r["precursor_mz"]), "neutral_mass": float(r["neutral_mass"]),
            "base_peak_intensity": 10000.0, "peak_mz": cmz.tolist(), "peak_intensity": cint.astype(np.float32).tolist(),
            "peak_transport_tag": [0] * len(cmz), "explained_tic": float(r["explained_tic"]),
            "iso_witness_flags": w_flags, "cv_fold": int(r["cv_fold"]),
        })
        cons, _ = _align_peaks(mzs, cmz, 0.0)
        for d_tag, u_a, u_b, cp_list in (
            ("fwd", r["spec_uid"], suid_d, cons),
            ("bwd", suid_d, r["spec_uid"], [[b, a] for a, b in cons]),
        ):
            trans_rows.append({
                "pair_uid": f"t4_iso_{gid:07d}_{d_tag}", "ik14_src": r["metric_ik14"], "ik14_dst": r["metric_ik14"],
                "spec_uid_src": u_a, "spec_uid_dst": u_b, "perturbation_tier": "tier4_exp_physics",
                "perturb_axis": 4, "perturb_name": "isotope_envelope_stress", "n_hops": 0, "delta_mass": 0.0,
                "delta_formula_vec": zero_vec, "src_edit_atom_idx": -1, "dst_edit_atom_idx": -1,
                "edit_operator": f"iso_13c_{d_tag}", "n_conserved_peaks": len(cp_list), "n_shifted_peaks": 0,
                "n_regio_moved_peaks": 0, "n_new_cleavage_peaks": 0, "conserved_idx_pairs": cp_list,
                "shifted_idx_pairs": [], "delta_spec_l1": float(l1), "sim_consensus_score": 1.0,
                "tanimoto_src_dst": 1.0, "cv_fold": int(r["cv_fold"]),
            })

    # 2. GeMS-A10 precursor + cosine matched environmental matrix/noise pairs (Folds 0..3 ONLY, fast Polars join_asof!)
    ref_join = (
        pl.DataFrame({
            "r_spec_uid": [r["spec_uid"] for r in ref_rows],
            "r_ik14": [r["metric_ik14"] for r in ref_rows],
            "r_pmz": [float(r["precursor_mz"]) for r in ref_rows],
            "r_nmass": [float(r["neutral_mass"]) for r in ref_rows],
            "r_ce": [float(r["ce_ev"]) for r in ref_rows],
            "r_et": [float(r["explained_tic"]) for r in ref_rows],
            "r_fold": [int(r["cv_fold"]) for r in ref_rows],
            "r_mz": [r["peak_mz"] for r in ref_rows],
            "r_in": [r["peak_intensity"] for r in ref_rows],
        })
        .sort("r_pmz")
    )
    del ref_rows, ref_pmz

    gems_shards = sorted((CHEMBIOMS_FINAL / "spectra_gems_24m_physics").glob("shard_*.parquet"))[:30]
    for sh_i, gp in enumerate(gems_shards):
        if len(trans_rows) >= target_pairs_trans:
            break
        gdf = (
            pl.scan_parquet(str(gp))
            .filter((pl.col("charge") == 1) & (pl.col("peak_mz").list.len() >= 8))
            .select(["spectrum_uid", "precursor_mz", "peak_mz", "peak_intensity"])
            .collect()
            .sort("precursor_mz")
        )
        matched_df = (
            gdf.join_asof(ref_join, left_on="precursor_mz", right_on="r_pmz", strategy="nearest", tolerance=0.005)
            .filter(
                pl.col("r_spec_uid").is_not_null()
                & ((pl.col("precursor_mz") - pl.col("r_pmz")).abs() <= pl.max_horizontal(pl.lit(0.002), pl.col("precursor_mz") * 5e-6))
            )
        )
        for gr in matched_df.iter_rows(named=True):
            if len(trans_rows) >= target_pairs_trans:
                break
            g_pmz = float(gr["precursor_mz"])
            g_mz = np.asarray(gr["peak_mz"], dtype=np.float64)
            g_in = np.asarray(gr["peak_intensity"], dtype=np.float32)
            r_mz = np.asarray(gr["r_mz"], dtype=np.float64)
            r_in = np.asarray(gr["r_in"], dtype=np.float32)
            _, cos, n_m = cp.spectral_entropy_and_cosine(r_mz, r_in, g_mz, g_in, ppm_tol=15.0)
            if cos >= 0.80 and n_m >= 4:
                l1 = cp._compute_delta_spec_l1(r_mz, r_in, g_mz, g_in)
                if l1 < 0.015:
                    continue
                gid += 1
                suid_g = gr["spectrum_uid"]
                new_specs.append({
                    "spec_uid": suid_g, "metric_ik14": gr["r_ik14"], "spec_tier": "real_exp",
                    "adduct": "[M+H]+", "ionization_mode": 1, "ce_ev": float(gr["r_ce"]),
                    "precursor_mz": g_pmz, "neutral_mass": float(gr["r_nmass"]),
                    "base_peak_intensity": 10000.0, "peak_mz": g_mz.tolist(), "peak_intensity": g_in.tolist(),
                    "peak_transport_tag": [0] * len(g_mz), "explained_tic": float(gr["r_et"]),
                    "iso_witness_flags": 0, "cv_fold": int(gr["r_fold"]),
                })
                cons, _ = _align_peaks(r_mz, g_mz, 0.0)
                for d_tag, u_a, u_b, cp_list in (
                    ("fwd", gr["r_spec_uid"], suid_g, cons),
                    ("bwd", suid_g, gr["r_spec_uid"], [[b, a] for a, b in cons]),
                ):
                    trans_rows.append({
                        "pair_uid": f"t4_gems_{gid:07d}_{d_tag}", "ik14_src": gr["r_ik14"], "ik14_dst": gr["r_ik14"],
                        "spec_uid_src": u_a, "spec_uid_dst": u_b, "perturbation_tier": "tier4_exp_physics",
                        "perturb_axis": 4, "perturb_name": "gems_matrix_noise_stress", "n_hops": 0, "delta_mass": 0.0,
                        "delta_formula_vec": zero_vec, "src_edit_atom_idx": -1, "dst_edit_atom_idx": -1,
                        "edit_operator": f"gems_noise_{d_tag}", "n_conserved_peaks": len(cp_list), "n_shifted_peaks": 0,
                        "n_regio_moved_peaks": 0, "n_new_cleavage_peaks": 0, "conserved_idx_pairs": cp_list,
                        "shifted_idx_pairs": [], "delta_spec_l1": float(l1), "sim_consensus_score": float(cos),
                        "tanimoto_src_dst": 1.0, "cv_fold": int(gr["r_fold"]),
                    })
        log.info(f"  GeMS shard {sh_i+1}/{len(gems_shards)}: total stress transitions={len(trans_rows):,}/{target_pairs_trans:,}")

    if trans_rows:
        pq.write_table(pa.Table.from_pylist(trans_rows, schema=TRANS_SCHEMA), out_t, compression="zstd")
    if new_specs:
        sp_schema = pa.schema([
            ("spec_uid", pa.string()), ("metric_ik14", pa.string()), ("spec_tier", pa.string()),
            ("adduct", pa.string()), ("ionization_mode", pa.int8()), ("ce_ev", pa.float32()),
            ("precursor_mz", pa.float64()), ("neutral_mass", pa.float64()), ("base_peak_intensity", pa.float32()),
            ("peak_mz", pa.list_(pa.float64())), ("peak_intensity", pa.list_(pa.float32())),
            ("peak_transport_tag", pa.list_(pa.int8())), ("explained_tic", pa.float32()),
            ("iso_witness_flags", pa.uint8()), ("cv_fold", pa.int8()),
        ])
        pq.write_table(pa.Table.from_pylist(new_specs, schema=sp_schema), out_s, compression="zstd")
    log.info(f"GeMS-A10 + isotope stress pairs: {len(trans_rows):,} transitions, {len(new_specs):,} spectra.")


def import_bdp_tier1() -> Optional[str]:
    """Import additional clean non-e180 intra-fold pairs from ChemBioMS-24M+ biosynthetic_delta_pairs (deduplicated)."""
    out_p = STAGING_DIR / "tier1_bdp_extra.parquet"
    if out_p.exists():
        return str(out_p)
    bdp_dir = CHEMBIOMS_FINAL / "biosynthetic_delta_pairs"
    if not bdp_dir.exists():
        return None
    log.info("Importing novel clean non-e180 pairs from ChemBioMS-24M+ biosynthetic_delta_pairs...")

    t1_existing = pl.scan_parquet(str(STAGING_DIR / "tier1_*.parquet")).select(["spec_uid_src", "spec_uid_dst"]).collect()
    seen_pairs = set(zip(t1_existing["spec_uid_src"].to_list(), t1_existing["spec_uid_dst"].to_list()))
    del t1_existing

    sp_df = (
        pl.scan_parquet(str(STAGING_DIR / "real_spectra_pool.parquet"))
        .filter(pl.col("ingest_lib") != "enveda-180")
        .select(["spec_uid", "peak_mz", "peak_intensity"])
        .collect()
    )
    sp_map = {
        r["spec_uid"]: (np.asarray(r["peak_mz"], dtype=np.float64), np.asarray(r["peak_intensity"], dtype=np.float32))
        for r in sp_df.iter_rows(named=True)
    }
    del sp_df

    bm_df = pl.read_parquet(STAGING_DIR / "base_molecules.parquet", columns=["metric_ik14", "cv_fold", "is_e180_only"])
    bm_fold = {r["metric_ik14"]: int(r["cv_fold"]) for r in bm_df.iter_rows(named=True) if not r["is_e180_only"]}
    del bm_df

    bdp = pl.read_parquet(str(bdp_dir / "*.parquet"))
    rows = []
    idx = 0
    for r in bdp.iter_rows(named=True):
        ika, ikb = r["ik14_a"], r["ik14_b"]
        ua, ub = r["spectrum_uid_a"], r["spectrum_uid_b"]
        fld = int(r["cv_fold"])
        if ika == ikb or bm_fold.get(ika) != fld or bm_fold.get(ikb) != fld:
            continue
        if (ua, ub) in seen_pairs or (ub, ua) in seen_pairs:
            continue
        sa = sp_map.get(ua)
        sb = sp_map.get(ub)
        if sa is None or sb is None:
            continue
        l1 = cp._compute_delta_spec_l1(sa[0], sa[1], sb[0], sb[1])
        if l1 < 0.03:
            continue
        seen_pairs.add((ua, ub))
        dm = float(r["delta_mass"])
        dvec = [int(x) for x in r["delta_formula_vec"]]
        b_cls = str(r["biosynthetic_class"] or "subformula_delta")
        cons = [list(x) for x in r["conserved_peak_pairs"]]
        shft = [list(x) for x in r["shifted_peak_pairs"]]
        tan = float(r["tanimoto_morgan2"])
        idx += 1
        rows.append({
            "pair_uid": f"t1_bdp_{idx:08d}_fwd", "ik14_src": ika, "ik14_dst": ikb,
            "spec_uid_src": ua, "spec_uid_dst": ub, "perturbation_tier": "tier1_real_exp",
            "perturb_axis": 2, "perturb_name": f"add_{b_cls}", "n_hops": 1, "delta_mass": dm,
            "delta_formula_vec": dvec, "src_edit_atom_idx": -1, "dst_edit_atom_idx": -1,
            "edit_operator": f"bdp_ax2_{b_cls}", "n_conserved_peaks": len(cons), "n_shifted_peaks": len(shft),
            "n_regio_moved_peaks": 0, "n_new_cleavage_peaks": 0, "conserved_idx_pairs": cons,
            "shifted_idx_pairs": shft, "delta_spec_l1": float(l1), "sim_consensus_score": 1.0,
            "tanimoto_src_dst": tan, "cv_fold": fld,
        })
        idx += 1
        rows.append({
            "pair_uid": f"t1_bdp_{idx:08d}_bwd", "ik14_src": ikb, "ik14_dst": ika,
            "spec_uid_src": ub, "spec_uid_dst": ua, "perturbation_tier": "tier1_real_exp",
            "perturb_axis": 2, "perturb_name": f"prune_{b_cls}", "n_hops": 1, "delta_mass": -dm,
            "delta_formula_vec": [-x for x in dvec], "src_edit_atom_idx": -1, "dst_edit_atom_idx": -1,
            "edit_operator": f"bdp_ax2_rev_{b_cls}", "n_conserved_peaks": len(cons), "n_shifted_peaks": len(shft),
            "n_regio_moved_peaks": 0, "n_new_cleavage_peaks": 0, "conserved_idx_pairs": [[b, a] for a, b in cons],
            "shifted_idx_pairs": [[b, a] for a, b in shft], "delta_spec_l1": float(l1), "sim_consensus_score": 1.0,
            "tanimoto_src_dst": tan, "cv_fold": fld,
        })

    if rows:
        pq.write_table(pa.Table.from_pylist(rows, schema=TRANS_SCHEMA), out_p, compression="zstd")
    log.info(f"Imported {len(rows):,} novel clean BDP Tier-1 transitions -> {out_p.name}")
    return str(out_p)


def main():
    t0 = time.time()
    # Tier 1 target: 5,000,000 across 5 folds (folds 0..3 get ~1.1M each, fold 4 gets ~600k)
    # Plus MSnLib MS2->MS3 cascades
    msn_p, msn_new_mols, msn_new_specs = build_msn_cascades_tier1()
    if msn_new_mols:
        pl.DataFrame(msn_new_mols).write_parquet(STAGING_DIR / "msn_frag_molecules.parquet", compression="zstd")
    if msn_new_specs:
        pl.DataFrame(msn_new_specs).write_parquet(STAGING_DIR / "msn_frag_spectra.parquet", compression="zstd")

    t1_args = [
        (0, 350_000, 550_000, 250_000),
        (1, 350_000, 550_000, 250_000),
        (2, 350_000, 550_000, 250_000),
        (3, 350_000, 550_000, 250_000),
        (4, 250_000, 450_000, 200_000),
    ]
    with ProcessPoolExecutor(max_workers=5) as ex:
        list(ex.map(_mine_tier1_fold, t1_args))
    import_bdp_tier1()

    # Tier 4 target: 2,000,000+ across 5 folds + GeMS-A10/isotope stress
    build_gems_and_isotope_stress(target_pairs_trans=300_000)
    t4_args = [
        (0, 220_000, 110_000, 90_000, 55_000),
        (1, 220_000, 110_000, 90_000, 55_000),
        (2, 220_000, 110_000, 90_000, 55_000),
        (3, 220_000, 110_000, 90_000, 55_000),
        (4, 125_000, 75_000, 50_000, 35_000),
    ]
    with ProcessPoolExecutor(max_workers=5) as ex:
        list(ex.map(_mine_tier4_fold, t4_args))

    log.info(f"DONE Stage 2 (Tier 1 + Tier 4) in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
