#!/usr/bin/env python3
"""
Zero-dependency CycleSheaf-MS v3 molecular graph featurization & profile peak centroiding.
Extracted from train_cyclesheaf_v3_modal.py for offline Kaggle inference.
"""
from __future__ import annotations

from collections import deque
from functools import lru_cache
import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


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


