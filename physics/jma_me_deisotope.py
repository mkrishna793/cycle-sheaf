#!/usr/bin/env python3
"""
JMA-ME (Joint Multi-Adduct / Multi-Energy) & Isotope Physics Engine (`jma_me_deisotope.py`).

Implements:
  1. deisotope_with_witness:
       - Harvests 13C M+1 (+1.003355 Da) fragment & precursor ratios BEFORE stripping
       - Harvests M+2 Halogen/Sulfur witnesses (+1.99705 Cl, +1.99795 Br, +1.99580 S)
       - Strips 13C M+1 (+1.003355 Da) & 13C2 M+2 (+2.006710 Da) isotope peaks and re-normalizes max=1.0
  2. compute_spectrum_info_weights:
       - Information-theoretic spectrum weights W_s = sqrt(min(n_pk, 40)) * (0.40 + 0.60 * h_norm) * (log1p(bpi) ** 0.25)
  3. score_pool_jma_me_joint:
       - Stage 1: _build_light_topo_complex_cached + _fast_rooted_hit_mask_100pct on all C candidates
       - Stage 2: build_qtopcat_v3_complex_cached + simulate_mobile_proton_rrkm on Top-K survivors (+ ties if C <= 150)
       - 4 Physical Laws:
           (1) Info-weighted jma_tree, jma_qalign, jma_comp
           (2) Cross-Polarity Dual & Complementary Duality (jma_xpol_closure)
           (3) Cross-CE Energy-Centroid Monotonicity (jma_ce_mono)
           (4) Isotope Witness Score (jma_iso_score: fragment C-fraction + M+2 Cl/Br/S consistency)
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

try:
    from inference.qtopcat_v3_solver import (
        _build_light_topo_complex_cached,
        _fast_rooted_hit_mask_100pct,
        build_qtopcat_v3_complex_cached,
        simulate_mobile_proton_rrkm,
    )
except ImportError:
    from qtopcat_v3_solver import (
        _build_light_topo_complex_cached,
        _fast_rooted_hit_mask_100pct,
        build_qtopcat_v3_complex_cached,
        simulate_mobile_proton_rrkm,
    )

DM_13C = 1.003355
DM_13C2 = 2.006710
DM_37CL = 1.99705
DM_81BR = 1.99795
DM_34S = 1.99580


def deisotope_with_witness(
    mzs: np.ndarray,
    intens: np.ndarray,
    prec_mz: Optional[float] = None,
    ppm_tol: float = 15.0,
    max_iso_ratio: float = 0.75,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Assumes `mzs` is sorted ascending.
    Harvests 13C M+1 ratios and M+2 Cl/Br/S isotope witnesses BEFORE stripping
    13C M+1 (+1.003355 Da) and 13C2 M+2 (+2.006710 Da) peaks, then re-normalizes max=1.0.
    """
    mz_arr = np.asarray(mzs, dtype=np.float64)
    in_arr = np.asarray(intens, dtype=np.float64)
    empty_witness: Dict[str, Any] = {
        "frag_m1_ratios": [],
        "prec_m1_ratio": 0.0,
        "has_cl_br_m2": False,
        "has_s_m2": False,
        "n_13c_removed": 0,
    }
    n = len(mz_arr)
    if n == 0 or n != len(in_arr):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), empty_witness

    valid = np.isfinite(mz_arr) & np.isfinite(in_arr) & (mz_arr > 0.0) & (in_arr > 0.0)
    if not np.all(valid):
        mz_arr = mz_arr[valid]
        in_arr = in_arr[valid]
        n = len(mz_arr)
        if n == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), empty_witness

    max_int = float(in_arr.max())
    if max_int <= 1e-12:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), empty_witness

    frag_m1_ratios: List[Tuple[float, float]] = []
    has_cl_br_m2 = False
    has_s_m2 = False
    strip_mask = np.zeros(n, dtype=bool)
    prec_m1_ratio = 0.0
    prec_tol = max(0.005, float(prec_mz) * ppm_tol * 1e-6) if (prec_mz is not None and prec_mz > 0.0) else 0.0

    for i in range(n):
        if strip_mask[i]:
            continue
        mi = float(mz_arr[i])
        ii = float(in_arr[i])
        if ii <= 1e-12:
            continue

        # 1. Harvest & strip 13C M+1 (+1.003355 Da), distinct from +1.007825 H-transfer
        tol_13c = min(0.0032, max(0.0020, mi * 10e-6))
        target_m1 = mi + DM_13C
        lo1 = int(np.searchsorted(mz_arr, target_m1 - tol_13c, side="left"))
        hi1 = int(np.searchsorted(mz_arr, target_m1 + tol_13c, side="right"))
        best_j = -1
        best_err = tol_13c + 1.0
        for j in range(lo1, hi1):
            if j <= i or strip_mask[j]:
                continue
            err = abs(float(mz_arr[j]) - target_m1)
            if err < best_err:
                best_err = err
                best_j = j
        if best_j >= 0:
            ratio_m1 = float(in_arr[best_j]) / ii
            if 0.0 < ratio_m1 <= max_iso_ratio:
                frag_m1_ratios.append((mi, ratio_m1))
                strip_mask[best_j] = True
                if prec_mz is not None and prec_mz > 0.0 and abs(mi - float(prec_mz)) <= prec_tol:
                    prec_m1_ratio = ratio_m1

        # 2. Strip 13C2 M+2 (+2.006710 Da)
        tol_13c2 = min(0.0042, max(0.0022, mi * 12e-6))
        target_m2_c = mi + DM_13C2
        lo2c = int(np.searchsorted(mz_arr, target_m2_c - tol_13c2, side="left"))
        hi2c = int(np.searchsorted(mz_arr, target_m2_c + tol_13c2, side="right"))
        best_k = -1
        best_err2c = tol_13c2 + 1.0
        for k in range(lo2c, hi2c):
            if k <= i or strip_mask[k]:
                continue
            err = abs(float(mz_arr[k]) - target_m2_c)
            if err < best_err2c:
                best_err2c = err
                best_k = k
        if best_k >= 0:
            ratio_m2c = float(in_arr[best_k]) / ii
            if 0.0 < ratio_m2c <= max_iso_ratio:
                strip_mask[best_k] = True

        # 3. M+2 Halogen / Sulfur Witness (only on reliable parent peaks >= 2% BPI)
        if ii >= 0.02 * max_int:
            tol_m2 = max(0.0025, mi * 12e-6)
            lo2h = int(np.searchsorted(mz_arr, mi + 1.99580 - tol_m2, side="left"))
            hi2h = int(np.searchsorted(mz_arr, mi + 1.99795 + tol_m2, side="right"))
            for k in range(lo2h, hi2h):
                if k <= i:
                    continue
                dm = float(mz_arr[k]) - mi
                # Must be closer to Cl/Br/S M+2 than to 13C2 (+2.006710 Da)
                err_cl_br = min(abs(dm - DM_37CL), abs(dm - DM_81BR))
                err_s = abs(dm - DM_34S)
                err_c2 = abs(dm - DM_13C2)
                if min(err_cl_br, err_s) > tol_m2 or min(err_cl_br, err_s) >= err_c2:
                    continue
                r_m2 = float(in_arr[k]) / ii
                if 0.18 <= r_m2 <= 1.50 and err_cl_br <= tol_m2:
                    has_cl_br_m2 = True
                elif 0.015 <= r_m2 < 0.18 and err_s <= tol_m2:
                    has_s_m2 = True

    if prec_m1_ratio <= 0.0 and frag_m1_ratios:
        prec_m1_ratio = float(np.median([r for _, r in frag_m1_ratios]))

    keep = ~strip_mask
    clean_mz = mz_arr[keep]
    clean_int = in_arr[keep]
    if len(clean_int) > 0:
        cm = float(clean_int.max())
        if cm > 1e-12:
            clean_int = clean_int / cm

    witness: Dict[str, Any] = {
        "frag_m1_ratios": frag_m1_ratios,
        "prec_m1_ratio": float(prec_m1_ratio),
        "has_cl_br_m2": bool(has_cl_br_m2),
        "has_s_m2": bool(has_s_m2),
        "n_13c_removed": int(np.count_nonzero(strip_mask)),
    }
    return clean_mz, clean_int, witness


def compute_spectrum_info_weights(spectra: List[Any]) -> np.ndarray:
    """
    Computes information-theoretic per-spectrum weights:
      W_s = sqrt(min(n_pk, 40)) * (0.40 + 0.60 * h_norm) * (log1p(bpi) ** 0.25)
    normalized to sum to 1.0. Supports both dict spectra and (mz, int, ...) tuples.
    """
    n_sp = len(spectra)
    if n_sp == 0:
        return np.empty(0, dtype=np.float64)

    weights = np.zeros(n_sp, dtype=np.float64)
    for idx, sp in enumerate(spectra):
        if isinstance(sp, dict):
            intens_raw = sp.get("peak_intensity")
            if intens_raw is None:
                intens_raw = sp.get("ms2_normalized_intensities", [])
        else:
            intens_raw = sp[1] if len(sp) >= 2 else []
        in_arr = np.asarray(intens_raw, dtype=np.float64)
        in_arr = in_arr[np.isfinite(in_arr) & (in_arr > 0.0)]
        n_pk = len(in_arr)
        if n_pk == 0:
            continue
        bpi = float(in_arr.max())
        tot = float(in_arr.sum())
        if tot <= 1e-12:
            continue
        if n_pk == 1:
            h_norm = 0.0
        else:
            p = in_arr / tot
            h = -float(np.sum(p * np.log(np.maximum(p, 1e-15))))
            h_norm = float(np.clip(h / math.log(n_pk), 0.0, 1.0))
        w = math.sqrt(min(n_pk, 40)) * (0.40 + 0.60 * h_norm) * (math.log1p(bpi) ** 0.25)
        if math.isfinite(w) and w > 0.0:
            weights[idx] = w

    w_sum = float(weights.sum())
    if w_sum > 1e-12:
        weights /= w_sum
    else:
        weights[:] = 1.0 / n_sp
    return weights


def _z_norm(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    s = float(x.std())
    return (x - float(x.mean())) / (s + 1e-6) if s > 1e-8 else np.zeros_like(x)


def score_pool_jma_me_joint(
    cand_smiles: List[str],
    raw_spectra: List[dict],
    ppm_tol: float = 10.0,
    top_quantum_k: int = 18,
    max_spectra: int = 8,
) -> List[Dict[str, float]]:
    """
    Joint Multi-Adduct / Multi-Energy & Isotope Physics scorer across candidate pool.
    """
    C = len(cand_smiles)
    empty = {
        "jma_stree": 0.0,
        "jma_complement": 0.0,
        "jma_xpol_closure": 0.0,
        "jma_ce_mono": 0.0,
        "jma_iso_score": 0.0,
    }
    if C == 0 or not raw_spectra:
        return [dict(empty) for _ in range(C)]

    # Pre-process & deisotope spectra while preserving raw BPI for info weights
    prep_specs: List[Tuple[np.ndarray, np.ndarray, bool, float, Dict[str, Any]]] = []
    raw_valid_for_w: List[dict] = []
    for sp in raw_spectra[:max_spectra]:
        try:
            obs_mz = np.asarray(sp.get("peak_mz", []), dtype=np.float64)
            obs_int = np.asarray(sp.get("peak_intensity", []), dtype=np.float64)
            if len(obs_mz) < 2 or len(obs_mz) != len(obs_int) or obs_int.sum() <= 1e-12:
                continue
            order = np.argsort(obs_mz)
            obs_mz = obs_mz[order]
            obs_int = obs_int[order]
            im_val = sp.get("ionization_mode", 1)
            try:
                is_pos = (int(im_val) if im_val is not None else 1) > 0
            except (TypeError, ValueError):
                is_pos = str(im_val).strip().lower().startswith("pos")
            ce_raw = sp.get("ce_ev", 30.0)
            try:
                ce_ev = float(ce_raw) if ce_raw is not None else 30.0
            except (TypeError, ValueError):
                ce_ev = 30.0
            if not math.isfinite(ce_ev) or ce_ev <= 0.0:
                ce_ev = 30.0
            pmz = sp.get("precursor_mz")
            try:
                pmz_f = float(pmz) if pmz is not None else 0.0
            except (TypeError, ValueError):
                pmz_f = 0.0
            prec_mz = pmz_f if (math.isfinite(pmz_f) and pmz_f > 0.0) else None
            empty_w = {
                "frag_m1_ratios": [],
                "prec_m1_ratio": 0.0,
                "has_cl_br_m2": False,
                "has_s_m2": False,
                "n_13c_removed": 0,
            }
            try:
                clean_mz, clean_int, witness = deisotope_with_witness(
                    obs_mz, obs_int, prec_mz=prec_mz, ppm_tol=max(15.0, ppm_tol)
                )
                if len(clean_mz) == 0 or clean_int.sum() <= 1e-12:
                    clean_mz, clean_int, witness = obs_mz, obs_int, empty_w
            except Exception:
                clean_mz, clean_int, witness = obs_mz, obs_int, empty_w
            if len(clean_mz) < 2 or clean_int.sum() <= 1e-12:
                continue
            raw_valid_for_w.append({"peak_intensity": obs_int})
            prep_specs.append((clean_mz, clean_int, is_pos, ce_ev, witness))
        except Exception:
            continue

    n_valid = len(prep_specs)
    if n_valid == 0:
        return [dict(empty) for _ in range(C)]

    W_s = compute_spectrum_info_weights(raw_valid_for_w)

    jma_tree = np.zeros(C, dtype=np.float64)
    jma_qalign = np.zeros(C, dtype=np.float64)
    jma_comp = np.zeros(C, dtype=np.float64)
    jma_xpol_closure = np.zeros(C, dtype=np.float64)
    jma_ce_mono = np.zeros(C, dtype=np.float64)
    jma_iso_score = np.zeros(C, dtype=np.float64)

    has_pos_sp = any(item[2] for item in prep_specs)
    has_neg_sp = any(not item[2] for item in prep_specs)
    has_both_pol = has_pos_sp and has_neg_sp

    ces_seen = [item[3] for item in prep_specs]
    has_ce_span = (len(set(round(c, 1) for c in ces_seen)) >= 2) and ((max(ces_seen) - min(ces_seen)) >= 10.0)

    pos_bm_sets: List[Set[int]] = [set() for _ in range(C)] if has_both_pol else []
    neg_bm_sets: List[Set[int]] = [set() for _ in range(C)] if has_both_pol else []
    root_bms: List[int] = [0] * C

    ce_e1_num = np.zeros(C, dtype=np.float64)
    ce_e1_den = np.zeros(C, dtype=np.float64)
    ce_e2_num = np.zeros(C, dtype=np.float64)
    ce_e2_den = np.zeros(C, dtype=np.float64)

    any_cl_br_m2 = any(item[4]["has_cl_br_m2"] for item in prep_specs)
    any_s_m2 = any(item[4]["has_s_m2"] for item in prep_specs)
    iso_c_num = np.zeros(C, dtype=np.float64)
    iso_c_den = np.zeros(C, dtype=np.float64)

    # Cache light_comp per candidate across spectra
    lcomp_cache: List[Any] = [None] * C
    for ci, smi in enumerate(cand_smiles):
        try:
            lc = _build_light_topo_complex_cached(smi)
            lcomp_cache[ci] = lc
            if lc is not None:
                root_bms[ci] = lc[2][0]
        except Exception:
            lcomp_cache[ci] = None

    for s_idx, (clean_mz, clean_int, is_pos, ce_ev, witness) in enumerate(prep_specs):
        w_sp = float(W_s[s_idx])
        P = len(clean_mz)
        hit_mat = np.zeros((C, P), dtype=bool)
        gauss_mat = np.zeros((C, P), dtype=np.float64)
        comp_arr = np.zeros(C, dtype=np.float64)
        s1_cache: List[Optional[Tuple[np.ndarray, np.ndarray]]] = [None] * C

        # Stage 1: Lightweight 100%-retention Rooted Tree on ALL C candidates
        for ci in range(C):
            lcomp = lcomp_cache[ci]
            if lcomp is None:
                continue
            try:
                rh, gb, rf, cc, hpf = _fast_rooted_hit_mask_100pct(lcomp, clean_mz, clean_int, is_pos, ppm_tol)
                hit_mat[ci] = rh
                gauss_mat[ci] = np.nan_to_num(gb, nan=0.0, posinf=0.0, neginf=0.0)
                comp_arr[ci] = float(cc) if math.isfinite(cc) else 0.0
                s1_cache[ci] = (rf, hpf)

                _, _, py_bms, _, sub_masses, sub_counts, cut_order, _ = lcomp
                if has_both_pol or has_ce_span:
                    act_f = np.where(rf & hpf.any(axis=0))[0]
                    for f in act_f.tolist():
                        if f == 0:
                            continue
                        if has_both_pol:
                            if is_pos:
                                pos_bm_sets[ci].add(py_bms[f])
                            else:
                                neg_bm_sets[ci].add(py_bms[f])
                        if has_ce_span:
                            pk_int = float(clean_int[hpf[:, f]].max())
                            if cut_order[f] <= 1.1:
                                ce_e1_num[ci] += ce_ev * pk_int
                                ce_e1_den[ci] += pk_int
                            else:
                                ce_e2_num[ci] += ce_ev * pk_int
                                ce_e2_den[ci] += pk_int

                # Isotope fragment C-fraction agreement
                prec_m1 = float(witness["prec_m1_ratio"])
                frag_m1s = witness["frag_m1_ratios"]
                n_c_mol = int(sub_counts[0, 0])
                if prec_m1 > 0.01 and n_c_mol > 0 and frag_m1s:
                    f_active = np.where(rf)[0]
                    if len(f_active) > 1:
                        f_sub = f_active[1:]
                        m_sub = sub_masses[f_sub]
                        c_sub = sub_counts[f_sub, 0]
                        for mono_mz, m1_ratio in frag_m1s:
                            tol_m = max(0.004, mono_mz * ppm_tol * 1e-6)
                            # Match fragment neutral/ion mass within +/- 2 H
                            dm_min = np.min(np.abs((mono_mz - m_sub[:, None]) - np.array([[-2.01565, -1.007825, 0.0, 1.007825, 2.01565]])), axis=1)
                            best_idx = int(np.argmin(dm_min))
                            if dm_min[best_idx] <= tol_m:
                                exp_frac = float(c_sub[best_idx]) / float(n_c_mol)
                                obs_frac = min(1.5, max(0.0, float(m1_ratio) / prec_m1))
                                agree = math.exp(-abs(obs_frac - exp_frac) / 0.25)
                                iso_c_num[ci] += w_sp * agree
                                iso_c_den[ci] += w_sp
            except Exception:
                continue

        n_exp_p = hit_mat.sum(axis=0).astype(np.float64)
        icdf_p = np.log((C + 1.5) / (n_exp_p + 0.5))
        w_info_p = np.sqrt(np.maximum(clean_int, 0.0)) * (0.35 + 0.65 * (icdf_p / (icdf_p.max() + 1e-9)))
        w_info_norm = float(w_info_p.sum()) + 1e-9

        s1_tree = (gauss_mat * w_info_p[None, :]).sum(axis=1) / w_info_norm
        jma_tree += w_sp * s1_tree
        jma_comp += w_sp * comp_arr

        # Stage 2: Full EHT + Mobile-Proton RRKM ONLY on Top-K survivors (+ nonzero ties if C <= 150)
        top_k = min(C, top_quantum_k)
        comb_s1 = s1_tree + 0.15 * comp_arr
        top_set = set(np.argsort(comb_s1)[::-1][:top_k].tolist())
        if C <= 150 and len(top_set) < C:
            round_map: Dict[float, List[int]] = {}
            for ci_t in range(C):
                if s1_tree[ci_t] > 1e-6:
                    round_map.setdefault(round(float(s1_tree[ci_t]), 7), []).append(ci_t)
            for grp_idx in round_map.values():
                if len(grp_idx) > 1:
                    top_set.update(grp_idx)

        for ci in sorted(top_set):
            if s1_cache[ci] is None:
                continue
            try:
                smi = cand_smiles[ci]
                qcomp = build_qtopcat_v3_complex_cached(smi, is_pos=is_pos)
                if qcomp is None:
                    continue
                rf, hpf = s1_cache[ci]
                _, _, p_ens = simulate_mobile_proton_rrkm(
                    qcomp, ce_ev=ce_ev, is_pos=is_pos, return_peaks=False
                )
                rrkm_idx = qcomp[6]
                if len(rrkm_idx) > 1:
                    f_arr = np.asarray(rrkm_idx[1:], dtype=np.int32)
                    active_m = rf[f_arr] & hpf[:, f_arr].any(axis=0)
                    if active_m.any():
                        sel_f = f_arr[active_m]
                        sel_p = p_ens[1:][active_m]
                        pk_w_arr = (hpf[:, sel_f] * w_info_p[:, None]).max(axis=0)
                        q_al = float((pk_w_arr * np.log1p(5.0 * sel_p)).sum())
                        if math.isfinite(q_al):
                            jma_qalign[ci] += w_sp * (q_al / w_info_norm)
            except Exception:
                continue

    # Post-loop Physical Laws 2, 3, 4
    for ci in range(C):
        try:
            if has_both_pol:
                pb, nb = pos_bm_sets[ci], neg_bm_sets[ci]
                rb = root_bms[ci]
                if pb and nb and rb:
                    n_dual = len(pb & nb)
                    n_comp_xpol = sum(1 for b in pb if (rb ^ b) in nb)
                    jma_xpol_closure[ci] = math.log1p(n_dual) * 0.35 + math.log1p(n_comp_xpol) * 0.65

            if has_ce_span and ce_e1_den[ci] > 1e-12 and ce_e2_den[ci] > 1e-12:
                mean_e1 = ce_e1_num[ci] / ce_e1_den[ci]
                mean_e2 = ce_e2_num[ci] / ce_e2_den[ci]
                jma_ce_mono[ci] = math.tanh((mean_e2 - mean_e1) / 15.0)

            iso_val = (iso_c_num[ci] / iso_c_den[ci]) if iso_c_den[ci] > 1e-12 else 0.0
            lcomp = lcomp_cache[ci]
            if lcomp is not None:
                sub_counts = lcomp[5]
                has_s = int(sub_counts[0, 5]) > 0
                has_cl_br = (int(sub_counts[0, 7]) + int(sub_counts[0, 8])) > 0
                if any_cl_br_m2:
                    iso_val += 0.50 if has_cl_br else -0.50
                if any_s_m2:
                    iso_val += 0.25 if has_s else -0.15
            jma_iso_score[ci] = iso_val
        except Exception:
            continue

    jma_stree = 0.85 * _z_norm(jma_tree + 0.25 * jma_qalign) + 0.15 * _z_norm(jma_comp)

    def _clean(v: float) -> float:
        return float(v) if math.isfinite(v) else 0.0

    return [
        {
            "jma_stree": _clean(jma_stree[i]),
            "jma_complement": _clean(jma_comp[i]),
            "jma_xpol_closure": _clean(jma_xpol_closure[i]),
            "jma_ce_mono": _clean(jma_ce_mono[i]),
            "jma_iso_score": _clean(jma_iso_score[i]),
        }
        for i in range(C)
    ]
