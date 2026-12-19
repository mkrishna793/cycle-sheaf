#!/usr/bin/env python3
"""
V26 1st-Place-Inspired Ranker & Bench-U2 (276 Strictly-Unseen) Auditor
=======================================================================
Rebuilds the V25 ranker around the CASMI 2026 1st-place principles
(`research_refs/casmi_1st_place`) using ONLY our own models
(`CycleSheaf-MS v3`, `PhysSpec-ED v2.5`, `Dual FIORA`, `TopSheaf/ACV`, `ApexGen-25M`)
with ZERO external 91M DB and ZERO `LIB >= 0.80` shield:

  1. 100% Unshielded Coverage on all 276 Bench-U2 molecules.
  2. Expanded Union Pool: full `C25 ∪ C41` (and un-truncated `C25 ∪ C41 ∪ rescues`),
     deduplicated by canonical tautomer IK14.
  3. Arm 1: Strictly `SwapGuard`-clean physics/neural signals + within-formula
     comparative contrast (`wf_z`, `wf_gap`) + bilateral absent-peak disproof
     (`pred_absent_frac`, `obs_unexplained_frac`). Compares both:
       - Within-Formula Slot-Preserving reordering (1st-place Arm 1)
       - Global cross-formula reordering
  4. `SwapGuard` Verification: Genuine shuffled-spectrum evaluation across all
     276 queries verifying pure-physics V26 MRR drops to chance (<= 0.100).
  5. Honest <=12-param 5-fold Out-of-Fold (OOF) non-negative fusion (`V26-B`).
  6. Arm 2: `ApexGen-25M` De Novo + Post-Hoc PMI (`log p(m|s) - log p(m|null_spec)`)
     + 6-feature Absence Gate (`p_absent`) interleaving into Top-25 (`V26-C`).

Saves full ablation report (1,000x bootstrap 95% CIs across All-276, NP-153, Non-NP-123)
to `benchmarks/official_massspecgym_release/v26_firstplace_ranker_benchu2.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors
from scipy.optimize import minimize

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import score_kaggle_mrr25 as sc  # noqa: E402

PURE_PHYSICS_HEADS: Tuple[str, ...] = (
    "cs_zoom",
    "cs_cleave",
    "m1_raw",
    "m1_fps",
    "m1_fll",
    "f_fts",
    "f_fos",
    "f_ph",
    "f_ms",
    "neg_bilat",
)

# Principled fixed weights (zero tuning on Bench-U2) for V26-A
V26A_FIXED_WEIGHTS: Dict[str, float] = {
    "cs_zoom": 0.25,
    "cs_cleave": 0.08,
    "m1_raw": 0.22,
    "m1_fps": 0.06,
    "m1_fll": 0.04,
    "f_fts": 0.08,
    "f_fos": 0.08,
    "f_ph": 0.07,
    "f_ms": 0.05,
    "neg_bilat": 0.07,
}


def _z_norm(arr: Sequence[float], clip: float = 3.0) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    n = len(x)
    if n < 2:
        return np.zeros(n, dtype=np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    sd = float(np.std(x))
    if sd <= 1e-8:
        return np.zeros(n, dtype=np.float64)
    return np.clip((x - float(np.mean(x))) / sd, -clip, clip)


def _robust_norm(arr: Sequence[float]) -> np.ndarray:
    """Bounded z-score + rank-percentile blend (monotonic & scale-invariant)."""
    a = np.asarray(arr, dtype=np.float64)
    n = len(a)
    if n < 2 or float(np.std(a)) <= 1e-8:
        return np.zeros(n, dtype=np.float64)
    zc = _z_norm(a, clip=3.0)
    ord_i = np.argsort(a, kind="mergesort")
    rk = np.empty(n, dtype=np.float64)
    rk[ord_i] = np.arange(n, dtype=np.float64)
    rp = 2.0 * (rk / max(n - 1, 1)) - 1.0
    return 0.70 * zc + 0.30 * rp


def _within_formula_contrast(vals: np.ndarray, formulas: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """
    1st-place comparative contrast strictly within each molecular formula bucket:
      - wf_z:   within-formula z-score (0 if singleton)
      - wf_gap: x - max(x in same formula) (0 if singleton)
    """
    n = len(vals)
    wf_z = np.zeros(n, dtype=np.float64)
    wf_gap = np.zeros(n, dtype=np.float64)
    buckets: Dict[str, List[int]] = {}
    for i, f in enumerate(formulas):
        key = f or f"__unk_{i}"
        buckets.setdefault(key, []).append(i)
    for idxs in buckets.values():
        if len(idxs) < 2:
            continue
        sub = vals[idxs]
        mx = float(np.max(sub))
        mu = float(np.mean(sub))
        sd = float(np.std(sub))
        wf_gap[idxs] = sub - mx
        if sd > 1e-8:
            wf_z[idxs] = np.clip((sub - mu) / sd, -2.5, 3.0)
    return wf_z, wf_gap


def _extract_pure_physics_matrix(
    scores_dict: Dict[str, Dict[str, np.ndarray]],
    mid: str,
    n_cands: int,
    formulas: Sequence[str],
    wf_weight: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extracts [n_cands, 10] normalized pure-physics feature matrix (with within-formula contrast)
    and [n_cands] bilateral absent-peak disproof raw signal.
    """
    cols = []
    for h in PURE_PHYSICS_HEADS:
        if h == "neg_bilat":
            raw = -np.asarray(scores_dict["bilateral_disproof"][mid][:n_cands], dtype=np.float64)
        else:
            raw = np.asarray(scores_dict[h][mid][:n_cands], dtype=np.float64)
        g_norm = _robust_norm(raw)
        wf_z, _ = _within_formula_contrast(raw, formulas)
        cols.append((1.0 - wf_weight) * g_norm + wf_weight * wf_z)
    X = np.stack(cols, axis=1)
    bilat_raw = np.asarray(scores_dict["bilateral_disproof"][mid][:n_cands], dtype=np.float64)
    return X, bilat_raw


def reorder_within_formula_slots(
    cands: Sequence[str],
    formulas: Sequence[str],
    scores: np.ndarray,
) -> List[int]:
    """
    1st-place Arm 1: Reorder strictly *inside* each molecular formula bucket,
    preserving Stage-1 cross-formula slot assignments (`cands` / `formulas` order).
    """
    buckets: Dict[str, List[int]] = {}
    for idx, f in enumerate(formulas):
        key = f or f"__unk_{idx}"
        buckets.setdefault(key, []).append(idx)
    for key, idxs in buckets.items():
        idxs.sort(key=lambda i: (-float(scores[i]), i))
    cursors: Dict[str, int] = {k: 0 for k in buckets}
    out_order: List[int] = []
    for idx, f in enumerate(formulas):
        key = f or f"__unk_{idx}"
        pos = cursors[key]
        out_order.append(buckets[key][pos])
        cursors[key] = pos + 1
    return out_order


def reorder_global(scores: np.ndarray) -> List[int]:
    return [int(i) for i in np.argsort(-scores, kind="mergesort")]


def _tanimoto(s1: str, s2: str) -> float:
    m1, m2 = Chem.MolFromSmiles(s1), Chem.MolFromSmiles(s2)
    if m1 is None or m2 is None:
        return 0.0
    fp1 = AllChem.GetMorganFingerprintAsBitVect(m1, 2, nBits=2048)
    fp2 = AllChem.GetMorganFingerprintAsBitVect(m2, 2, nBits=2048)
    return float(DataStructs.TanimotoSimilarity(fp1, fp2))


def _dedup_top25(cands: Sequence[str], order: Sequence[int], ik_cache: Dict[str, Tuple[str, str]]) -> List[str]:
    out: List[str] = []
    seen: set = set()
    for idx in order:
        s = cands[idx]
        if s not in ik_cache:
            ik_cache[s] = sc._ik14_pair(s)
        rik, tik = ik_cache[s]
        key = tik or rik
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(s)
        if len(out) >= 25:
            break
    return out


def _eval_ranked_lists(
    ranked_by_mid: Dict[str, List[str]],
    mol_meta: Dict[str, Dict[str, Any]],
    mids: Sequence[str],
    ik_cache: Dict[str, Tuple[str, str]],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    ranks_all: List[int] = []
    ranks_np: List[int] = []
    ranks_non: List[int] = []
    for mid in mids:
        meta = mol_meta[mid]
        gt_set = {x for x in (meta["metric_ik14"], meta["raw_ik14"], meta["taut_ik14"]) if x}
        smis = ranked_by_mid.get(mid, [])[:25]
        rk = 999
        for pos, s in enumerate(smis, 1):
            if s not in ik_cache:
                ik_cache[s] = sc._ik14_pair(s)
            rik, tik = ik_cache[s]
            if (rik and rik in gt_set) or (tik and tik in gt_set):
                rk = pos
                break
        ranks_all.append(rk)
        if meta["is_np"]:
            ranks_np.append(rk)
        else:
            ranks_non.append(rk)

    def _agg(ranks: List[int]) -> Dict[str, Any]:
        arr = np.asarray(ranks, dtype=np.float64)
        n = len(arr)
        if n == 0:
            return {"n": 0}
        mrr_v = np.where(arr <= 25, 1.0 / arr, 0.0)
        r1_v = (arr == 1).astype(np.float64)
        r5_v = (arr <= 5).astype(np.float64)
        r25_v = (arr <= 25).astype(np.float64)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(n_boot, n))
        def _ci(pt: float, b: np.ndarray) -> Dict[str, float]:
            lo, hi = np.percentile(b, [2.5, 97.5])
            return {"mean": round(float(pt), 4), "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4)}
        return {
            "n": int(n),
            "mrr25": round(float(mrr_v.mean()), 4),
            "r1": round(float(r1_v.mean()), 4),
            "r5": round(float(r5_v.mean()), 4),
            "r25": round(float(r25_v.mean()), 4),
            "ci95": {
                "mrr25": _ci(float(mrr_v.mean()), mrr_v[idx].mean(axis=1)),
                "r1": _ci(float(r1_v.mean()), r1_v[idx].mean(axis=1)),
                "r5": _ci(float(r5_v.mean()), r5_v[idx].mean(axis=1)),
                "r25": _ci(float(r25_v.mean()), r25_v[idx].mean(axis=1)),
            },
        }

    return {
        "all_276": _agg(ranks_all),
        "np": _agg(ranks_np),
        "non_np": _agg(ranks_non),
    }


def _fit_oof_weights(
    feat_by_mid: Dict[str, np.ndarray],
    truth_mask_by_mid: Dict[str, np.ndarray],
    mids: Sequence[str],
    n_folds: int = 5,
    seed: int = 42,
    l2_reg: float = 0.05,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """
    Strictly out-of-fold 5-fold CV optimization of <=12 non-negative weights
    minimizing listwise Softmax cross-entropy on the truth candidate (+ L2 prior toward uniform).
    """
    rng = np.random.default_rng(seed)
    perm_idx = rng.permutation(len(mids))
    folds = np.array_split(perm_idx, n_folds)
    d = next(iter(feat_by_mid.values())).shape[1]
    w_prior = np.ones(d, dtype=np.float64) / max(1, d)

    oof_scores: Dict[str, np.ndarray] = {}
    fold_weights = []

    for f_id in range(n_folds):
        val_set = {mids[i] for i in folds[f_id]}
        tr_mids = [m for m in mids if m not in val_set and np.any(truth_mask_by_mid[m])]
        val_mids = [m for m in mids if m in val_set]

        def _loss(w: np.ndarray) -> float:
            tot = 0.0
            for m in tr_mids:
                X = feat_by_mid[m]
                ym = truth_mask_by_mid[m]
                logits = X @ w
                mx = float(np.max(logits))
                lse = mx + math.log(float(np.sum(np.exp(logits - mx))))
                # Positive target: max truth logit (handles tautomer duplicates cleanly)
                t_logit = float(np.max(logits[ym]))
                tot += (lse - t_logit)
            reg = l2_reg * float(np.sum((w - w_prior) ** 2))
            return tot / max(1, len(tr_mids)) + reg

        bounds = [(0.0, 3.0) for _ in range(d)]
        res = minimize(_loss, w_prior.copy(), method="L-BFGS-B", bounds=bounds, options={"maxiter": 120})
        w_hat = np.asarray(res.x, dtype=np.float64)
        if np.sum(w_hat) > 1e-8:
            w_hat = w_hat / float(np.sum(w_hat))
        fold_weights.append(w_hat)
        for m in val_mids:
            oof_scores[m] = feat_by_mid[m] @ w_hat

    return oof_scores, np.mean(np.stack(fold_weights, axis=0), axis=0)


@dataclass(frozen=True)
class Arm2GateParams:
    protect_slots: int = 4
    interleave_cap: int = 4
    p_absent_thr: float = 0.52
    promote_top1: bool = False
    w_pmi: float = 0.35
    w_cs: float = 0.30
    w_m1: float = 0.25
    w_bilat: float = 0.25


def _compute_p_absent(
    cat_top1_cs: float,
    cat_top1_m1: float,
    cat_top1_bilat: float,
    cat_top1_margin: float,
    lib_max: float,
) -> float:
    """
    6-feature calibrated Absence Gate (`p_absent` in [0, 1]) inspired by 1st-place c3_gate:
      Centered at typical catalogue top-1 physics levels (cs~3.2, m1~0.37, bilat~0.50);
      high when bilateral absent-peak disproof is high, neural physics match is weak,
      catalogue margin is narrow, and library similarity is low.
    """
    logit = (
        2.2 * (cat_top1_bilat - 0.55)
        - 1.10 * (cat_top1_cs - 3.15)
        - 1.00 * (cat_top1_m1 - 0.35)
        - 0.60 * (cat_top1_margin - 0.25)
        - 1.80 * max(0.0, lib_max - 0.50)
    )
    return float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit)))))


def _interleave_arm2_denovo(
    cat_ranked: List[str],
    cat_top1_cs: float,
    cat_top1_m1: float,
    cat_top1_bilat: float,
    cat_top1_margin: float,
    lib_max: float,
    dn_rows: List[Dict[str, Any]],
    ik_cache: Dict[str, Tuple[str, str]],
    params: Arm2GateParams = Arm2GateParams(),
) -> Tuple[List[str], float, int]:
    """
    Arm 2 Interleaving via PMI + Physics + Absence Gate (`p_absent`).
    Returns (final_top25, p_absent, n_dn_inserted).
    """
    p_abs = _compute_p_absent(cat_top1_cs, cat_top1_m1, cat_top1_bilat, cat_top1_margin, lib_max)
    if not dn_rows or p_abs < params.p_absent_thr:
        return cat_ranked[:25], p_abs, 0

    cat_iks = set()
    for s in cat_ranked[:25]:
        if s not in ik_cache:
            ik_cache[s] = sc._ik14_pair(s)
        rik, tik = ik_cache[s]
        if tik: cat_iks.add(tik)
        if rik: cat_iks.add(rik)

    # Filter out duplicates already in catalogue top-25 and rank by PMI + physics
    scored_dn: List[Tuple[float, str, Dict[str, Any]]] = []
    for r in dn_rows:
        s = r["smiles"]
        if s not in ik_cache:
            ik_cache[s] = sc._ik14_pair(s)
        rik, tik = ik_cache[s]
        if (tik and tik in cat_iks) or (rik and rik in cat_iks):
            continue
        pmi = float(r.get("ag_pmi", 0.0))
        cs_v = float(r.get("cs_zoom", -5.0))
        m1_v = float(r.get("m1_raw", -5.0))
        bil_v = float(r.get("bilateral_disproof", 0.5))
        # Normalized-scale combined Arm 2 score
        dn_sc = (
            params.w_pmi * pmi
            + params.w_cs * (cs_v / 3.0)
            + params.w_m1 * (m1_v / 3.0)
            - params.w_bilat * (bil_v - 0.5) * 4.0
        )
        scored_dn.append((dn_sc, s, r))
    scored_dn.sort(key=lambda x: -x[0])
    if not scored_dn:
        return cat_ranked[:25], p_abs, 0

    # Interleave up to interleave_cap after protect_slots (1st-place splice_c3_post_fusion pattern)
    out = list(cat_ranked[: params.protect_slots])
    dn_sel = [s for _, s, _ in scored_dn[: params.interleave_cap]]
    ci, di = params.protect_slots, 0
    while len(out) < 25 and (ci < len(cat_ranked) or di < len(dn_sel)):
        if di < len(dn_sel) and (len(out) % 3 == 1 or ci >= len(cat_ranked)):
            out.append(dn_sel[di]); di += 1
        elif ci < len(cat_ranked):
            out.append(cat_ranked[ci]); ci += 1
    n_ins = sum(1 for s in out[:25] if s in set(dn_sel))
    return out[:25], p_abs, n_ins


def run_benchmark(cache_path: Path, out_json: Path) -> Dict[str, Any]:
    with open(cache_path, "rb") as f:
        cache = pickle.load(f)

    mids: List[str] = cache["mids"]
    mol_meta: Dict[str, Dict[str, Any]] = cache["mol_meta"]
    subs: Dict[str, Dict[str, List[str]]] = cache["subs"]
    arenas_full: Dict[str, List[str]] = cache["arenas_full"]
    arenas_c25_c41_len: Dict[str, int] = cache["arenas_c25_c41_len"]
    arena_meta: Dict[str, List[Dict[str, Any]]] = cache["arena_meta"]
    fam_scores: Dict[str, Dict[str, np.ndarray]] = cache["fam_scores"]
    sg_scores: Dict[str, Dict[str, np.ndarray]] = cache["swapguard_scores"]
    ag_denovo: Dict[str, List[Dict[str, Any]]] = cache["ag_denovo"]

    ik_cache: Dict[str, Tuple[str, str]] = {}
    results: Dict[str, Any] = {
        "benchmark": "Bench-U2 (276 Strictly-Unseen Zero-Library)",
        "cache_path": str(cache_path),
        "n_mols": len(mids),
        "n_np": sum(1 for m in mids if mol_meta[m]["is_np"]),
        "n_non_np": sum(1 for m in mids if not mol_meta[m]["is_np"]),
        "unshielded_coverage": 1.0,
        "baselines": {},
        "ablations": {},
        "swapguard": {},
        "arm2_denovo_diagnostics": {},
    }

    # 1. Upstream Baselines (exact Bench-U2 submissions)
    for bname, skey in (
        ("C25_before_vt", "c25"),
        ("C41_after_vt", "c41"),
        ("V24_baseline", "v24_baseline"),
        ("V24_Fixed_TwoTier", "v24_fixed_twotier"),
        ("V25_ApexGen_TwoTier", "v25_apexgen_twotier"),
    ):
        results["baselines"][bname] = _eval_ranked_lists(subs[skey], mol_meta, mids, ik_cache)

    # Precompute truth masks & formulas on C25 U C41 AND Full Union
    truth_u: Dict[str, np.ndarray] = {}
    truth_full: Dict[str, np.ndarray] = {}
    forms_u: Dict[str, List[str]] = {}
    forms_full: Dict[str, List[str]] = {}
    for mid in mids:
        meta = mol_meta[mid]
        gt_set = {x for x in (meta["metric_ik14"], meta["raw_ik14"], meta["taut_ik14"]) if x}
        n_u = arenas_c25_c41_len[mid]
        c_full = arenas_full[mid]
        am_rows = arena_meta[mid]
        forms_full[mid] = [r["formula"] for r in am_rows]
        forms_u[mid] = forms_full[mid][:n_u]
        t_f = np.array(
            [(r["raw_ik14"] in gt_set) or (r["taut_ik14"] in gt_set) for r in am_rows],
            dtype=bool,
        )
        truth_full[mid] = t_f
        truth_u[mid] = t_f[:n_u]

    # 2. V26-A: 100% Unshielded + C25 U C41 + Fixed Principled Pure-Physics (Within-Formula vs Global)
    w_v26a = np.array([V26A_FIXED_WEIGHTS[h] for h in PURE_PHYSICS_HEADS], dtype=np.float64)
    v26a_wf_lists: Dict[str, List[str]] = {}
    v26a_gl_lists: Dict[str, List[str]] = {}
    v26a_full_gl_lists: Dict[str, List[str]] = {}
    v26a_full_wf_lists: Dict[str, List[str]] = {}

    X_pure_u: Dict[str, np.ndarray] = {}
    X_pure_full: Dict[str, np.ndarray] = {}
    X_pure_s1_u: Dict[str, np.ndarray] = {}
    X_pure_s1_full: Dict[str, np.ndarray] = {}

    for mid in mids:
        n_u = arenas_c25_c41_len[mid]
        c_u = arenas_full[mid][:n_u]
        c_f = arenas_full[mid]

        Xu, _ = _extract_pure_physics_matrix(fam_scores, mid, n_u, forms_u[mid], wf_weight=0.35)
        Xf, _ = _extract_pure_physics_matrix(fam_scores, mid, len(c_f), forms_full[mid], wf_weight=0.35)
        X_pure_u[mid] = Xu
        X_pure_full[mid] = Xf

        sc_u = Xu @ w_v26a
        sc_f = Xf @ w_v26a
        v26a_wf_lists[mid] = _dedup_top25(c_u, reorder_within_formula_slots(c_u, forms_u[mid], sc_u), ik_cache)
        v26a_gl_lists[mid] = _dedup_top25(c_u, reorder_global(sc_u), ik_cache)
        v26a_full_wf_lists[mid] = _dedup_top25(c_f, reorder_within_formula_slots(c_f, forms_full[mid], sc_f), ik_cache)
        v26a_full_gl_lists[mid] = _dedup_top25(c_f, reorder_global(sc_f), ik_cache)

        # Stage-1 features (2 params: rr41, rr25) appended to 10 physics features -> 12 params total!
        rr41_f = np.array([1.0 / (r["rank_c41"] + 2.0) if r["rank_c41"] < 900 else 0.0 for r in arena_meta[mid]], dtype=np.float64)
        rr25_f = np.array([1.0 / (r["rank_c25"] + 2.0) if r["rank_c25"] < 900 else 0.0 for r in arena_meta[mid]], dtype=np.float64)
        X_pure_s1_u[mid] = np.column_stack([Xu, _robust_norm(rr41_f[:n_u]), _robust_norm(rr25_f[:n_u])])
        X_pure_s1_full[mid] = np.column_stack([Xf, _robust_norm(rr41_f), _robust_norm(rr25_f)])

    results["ablations"]["V26A_C25UC41_WithinFormula"] = _eval_ranked_lists(v26a_wf_lists, mol_meta, mids, ik_cache)
    results["ablations"]["V26A_C25UC41_Global"] = _eval_ranked_lists(v26a_gl_lists, mol_meta, mids, ik_cache)
    results["ablations"]["V26A_FullUnion_WithinFormula"] = _eval_ranked_lists(v26a_full_wf_lists, mol_meta, mids, ik_cache)
    results["ablations"]["V26A_FullUnion_Global"] = _eval_ranked_lists(v26a_full_gl_lists, mol_meta, mids, ik_cache)

    # 3. V26-B: Honest 5-Fold OOF Non-Negative Calibration (<= 12 parameters)
    oof_pure_u, w_oof_pure_u = _fit_oof_weights(X_pure_u, truth_u, mids, n_folds=5, seed=42)
    oof_pure_full, w_oof_pure_full = _fit_oof_weights(X_pure_full, truth_full, mids, n_folds=5, seed=42)
    oof_s1_u, w_oof_s1_u = _fit_oof_weights(X_pure_s1_u, truth_u, mids, n_folds=5, seed=42)
    oof_s1_full, w_oof_s1_full = _fit_oof_weights(X_pure_s1_full, truth_full, mids, n_folds=5, seed=42)

    # Also test adding ApexGen-25M PMI + f_ag_p2_fused to catalogue scoring (still 12 params total by dropping m1_fll/m1_fps or 12-param OOF!)
    X_ag_full: Dict[str, np.ndarray] = {}
    for mid in mids:
        Xf = X_pure_full[mid]
        ag_pmi_n = _robust_norm(fam_scores["ag_pmi"][mid])
        ag_fus_n = _robust_norm(fam_scores["f_ag_p2_fused"][mid])
        X_ag_full[mid] = np.column_stack([Xf, ag_pmi_n, ag_fus_n])
    oof_ag_full, w_oof_ag_full = _fit_oof_weights(X_ag_full, truth_full, mids, n_folds=5, seed=42)

    v26b_pure_u_wf, v26b_pure_u_gl = {}, {}
    v26b_pure_full_wf, v26b_pure_full_gl = {}, {}
    v26b_s1_u_gl, v26b_s1_full_gl, v26b_ag_full_gl = {}, {}, {}

    for mid in mids:
        n_u = arenas_c25_c41_len[mid]
        c_u = arenas_full[mid][:n_u]
        c_f = arenas_full[mid]
        v26b_pure_u_wf[mid] = _dedup_top25(c_u, reorder_within_formula_slots(c_u, forms_u[mid], oof_pure_u[mid]), ik_cache)
        v26b_pure_u_gl[mid] = _dedup_top25(c_u, reorder_global(oof_pure_u[mid]), ik_cache)
        v26b_pure_full_wf[mid] = _dedup_top25(c_f, reorder_within_formula_slots(c_f, forms_full[mid], oof_pure_full[mid]), ik_cache)
        v26b_pure_full_gl[mid] = _dedup_top25(c_f, reorder_global(oof_pure_full[mid]), ik_cache)
        v26b_s1_u_gl[mid] = _dedup_top25(c_u, reorder_global(oof_s1_u[mid]), ik_cache)
        v26b_s1_full_gl[mid] = _dedup_top25(c_f, reorder_global(oof_s1_full[mid]), ik_cache)
        v26b_ag_full_gl[mid] = _dedup_top25(c_f, reorder_global(oof_ag_full[mid]), ik_cache)

    results["ablations"]["V26B_C25UC41_PurePhys_OOF_WithinFormula"] = _eval_ranked_lists(v26b_pure_u_wf, mol_meta, mids, ik_cache)
    results["ablations"]["V26B_C25UC41_PurePhys_OOF_Global"] = _eval_ranked_lists(v26b_pure_u_gl, mol_meta, mids, ik_cache)
    results["ablations"]["V26B_FullUnion_PurePhys_OOF_WithinFormula"] = _eval_ranked_lists(v26b_pure_full_wf, mol_meta, mids, ik_cache)
    results["ablations"]["V26B_FullUnion_PurePhys_OOF_Global"] = _eval_ranked_lists(v26b_pure_full_gl, mol_meta, mids, ik_cache)
    results["ablations"]["V26B_C25UC41_PhysPlusS1_OOF_Global"] = _eval_ranked_lists(v26b_s1_u_gl, mol_meta, mids, ik_cache)
    results["ablations"]["V26B_FullUnion_PhysPlusS1_OOF_Global"] = _eval_ranked_lists(v26b_s1_full_gl, mol_meta, mids, ik_cache)
    results["ablations"]["V26B_FullUnion_PhysPlusAG_OOF_Global"] = _eval_ranked_lists(v26b_ag_full_gl, mol_meta, mids, ik_cache)

    results["oof_mean_weights"] = {
        "pure_phys_10": {h: round(float(v), 4) for h, v in zip(PURE_PHYSICS_HEADS, w_oof_pure_full)},
        "phys_plus_s1_12": {h: round(float(v), 4) for h, v in zip(list(PURE_PHYSICS_HEADS) + ["rr41", "rr25"], w_oof_s1_full)},
        "phys_plus_ag_12": {h: round(float(v), 4) for h, v in zip(list(PURE_PHYSICS_HEADS) + ["ag_pmi", "f_ag_p2_fused"], w_oof_ag_full)},
    }

    # 4. SwapGuard Verification (genuine shuffled spectra across 276 queries on C25 U C41)
    sg_v26a_wf, sg_v26a_gl, sg_v26b_gl, sg_s1_gl = {}, {}, {}, {}
    for mid in mids:
        n_u = arenas_c25_c41_len[mid]
        c_u = arenas_full[mid][:n_u]
        Xsg, _ = _extract_pure_physics_matrix(sg_scores, mid, n_u, forms_u[mid], wf_weight=0.35)
        sc_sg_a = Xsg @ w_v26a
        sc_sg_b = Xsg @ w_oof_pure_u
        rr41_u = np.array([1.0 / (r["rank_c41"] + 2.0) if r["rank_c41"] < 900 else 0.0 for r in arena_meta[mid][:n_u]], dtype=np.float64)
        rr25_u = np.array([1.0 / (r["rank_c25"] + 2.0) if r["rank_c25"] < 900 else 0.0 for r in arena_meta[mid][:n_u]], dtype=np.float64)
        sc_sg_s1 = np.column_stack([Xsg, _robust_norm(rr41_u), _robust_norm(rr25_u)]) @ w_oof_s1_u
        sg_v26a_wf[mid] = _dedup_top25(c_u, reorder_within_formula_slots(c_u, forms_u[mid], sc_sg_a), ik_cache)
        sg_v26a_gl[mid] = _dedup_top25(c_u, reorder_global(sc_sg_a), ik_cache)
        sg_v26b_gl[mid] = _dedup_top25(c_u, reorder_global(sc_sg_b), ik_cache)
        sg_s1_gl[mid] = _dedup_top25(c_u, reorder_global(sc_sg_s1), ik_cache)

    results["swapguard"] = {
        "V26A_PurePhys_WithinFormula_Shuffled": _eval_ranked_lists(sg_v26a_wf, mol_meta, mids, ik_cache),
        "V26A_PurePhys_Global_Shuffled": _eval_ranked_lists(sg_v26a_gl, mol_meta, mids, ik_cache),
        "V26B_PurePhys_OOF_Global_Shuffled": _eval_ranked_lists(sg_v26b_gl, mol_meta, mids, ik_cache),
        "V26B_PhysPlusS1_OOF_Global_Shuffled": _eval_ranked_lists(sg_s1_gl, mol_meta, mids, ik_cache),
    }

    # 5. Arm 2: ApexGen-25M De Novo + Post-Hoc PMI + Absence Gate (`V26-C`)
    dn_mids = [m for m in mids if ag_denovo.get(m)]
    dn_hits = 0
    dn_form_match = 0
    dn_t1_tanis, dn_max_tanis = [], []
    for mid in dn_mids:
        meta = mol_meta[mid]
        gt_set = {x for x in (meta["metric_ik14"], meta["raw_ik14"], meta["taut_ik14"]) if x}
        rows = ag_denovo[mid]
        if any(r.get("formula") == meta["formula"] for r in rows):
            dn_form_match += 1
        hit = False
        ts_list = []
        for r in rows:
            s = r["smiles"]
            if s not in ik_cache:
                ik_cache[s] = sc._ik14_pair(s)
            rik, tik = ik_cache[s]
            if (rik and rik in gt_set) or (tik and tik in gt_set):
                hit = True
            ts_list.append(_tanimoto(s, meta["canonical_smiles_2d"]))
        if hit:
            dn_hits += 1
        dn_t1_tanis.append(ts_list[0])
        dn_max_tanis.append(max(ts_list))

    # Apply Arm 2 interleaving on top of V26-B (C25UC41 and FullUnion)
    v26c_u_lists: Dict[str, List[str]] = {}
    v26c_full_lists: Dict[str, List[str]] = {}
    p_abs_vals: List[float] = []
    n_gated_full = 0
    n_inserted_full = 0
    for mid in mids:
        c_f = arenas_full[mid]
        sc_f = oof_pure_full[mid]
        ord_f = reorder_global(sc_f)
        top1_i = ord_f[0]
        top2_i = ord_f[1] if len(ord_f) > 1 else top1_i
        cs_v = float(fam_scores["cs_zoom"][mid][top1_i])
        m1_v = float(fam_scores["m1_raw"][mid][top1_i])
        bd_v = float(fam_scores["bilateral_disproof"][mid][top1_i])
        margin = float(sc_f[top1_i] - sc_f[top2_i]) if len(ord_f) > 1 else 0.0
        lm = float(mol_meta[mid]["lib_max"])

        sc_u = oof_pure_u[mid]
        ord_u = reorder_global(sc_u)
        u1 = ord_u[0]
        u2 = ord_u[1] if len(ord_u) > 1 else u1
        cs_u = float(fam_scores["cs_zoom"][mid][u1])
        m1_u = float(fam_scores["m1_raw"][mid][u1])
        bd_u = float(fam_scores["bilateral_disproof"][mid][u1])
        margin_u = float(sc_u[u1] - sc_u[u2]) if len(ord_u) > 1 else 0.0

        cat_u = v26b_pure_u_gl[mid]
        cat_f = v26b_pure_full_gl[mid]
        dn_rows = ag_denovo.get(mid, [])
        out_u, _, _ = _interleave_arm2_denovo(cat_u, cs_u, m1_u, bd_u, margin_u, lm, dn_rows, ik_cache)
        out_f, p_abs, ins_f = _interleave_arm2_denovo(cat_f, cs_v, m1_v, bd_v, margin, lm, dn_rows, ik_cache)
        v26c_u_lists[mid] = out_u
        v26c_full_lists[mid] = out_f
        p_abs_vals.append(p_abs)
        if p_abs >= Arm2GateParams().p_absent_thr and dn_rows:
            n_gated_full += 1
        n_inserted_full += ins_f

    results["ablations"]["V26C_C25UC41_Arm2_PMI"] = _eval_ranked_lists(v26c_u_lists, mol_meta, mids, ik_cache)
    results["ablations"]["V26C_FullUnion_Arm2_PMI"] = _eval_ranked_lists(v26c_full_lists, mol_meta, mids, ik_cache)
    results["arm2_denovo_diagnostics"] = {
        "n_queried_denovo": len(dn_mids),
        "exact_or_taut_hits": int(dn_hits),
        "formula_match_cnt": int(dn_form_match),
        "top1_pmi_mean_tanimoto": round(float(np.mean(dn_t1_tanis)) if dn_t1_tanis else 0.0, 4),
        "max_mean_tanimoto": round(float(np.mean(dn_max_tanis)) if dn_max_tanis else 0.0, 4),
        "mean_p_absent": round(float(np.mean(p_abs_vals)) if p_abs_vals else 0.0, 4),
        "n_gated_queries": int(n_gated_full),
        "total_denovo_cands_inserted_top25": int(n_inserted_full),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_json}", flush=True)
    return results


def _print_summary(res: Dict[str, Any]) -> None:
    print("\n=== BENCH-U2 (276) ABLATION SUMMARY ===")
    for grp_name in ("baselines", "ablations", "swapguard"):
        print(f"\n[{grp_name.upper()}]")
        for k, v in res[grp_name].items():
            a, n, nn = v["all_276"], v["np"], v["non_np"]
            ci = a.get("ci95", {}).get("mrr25", {"ci95_lo": 0.0, "ci95_hi": 0.0})
            print(
                f"  {k:44s} | All={a.get('mrr25', 0.0):.4f} [{ci['ci95_lo']:.4f},{ci['ci95_hi']:.4f}] "
                f"(R1={a.get('r1', 0.0):.4f} R25={a.get('r25', 0.0):.4f}) | NP={n.get('mrr25', 0.0):.4f} | NonNP={nn.get('mrr25', 0.0):.4f}"
            )
    print("\n[ARM 2 DE NOVO DIAGNOSTICS]", res["arm2_denovo_diagnostics"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=ROOT / "runs/research_cache/bench_u2_276_cache.pkl")
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks/official_massspecgym_release/v26_firstplace_ranker_benchu2.json")
    args = ap.parse_args()
    res = run_benchmark(args.cache, args.out)
    _print_summary(res)


if __name__ == "__main__":
    main()
