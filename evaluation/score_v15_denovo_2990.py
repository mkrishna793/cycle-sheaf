#!/usr/bin/env python3
"""
Local 10-Core CPU Scorer for MassSpecGym v1.5 Full 2,990 De Novo (Top-1 / Top-10).

Computes official metrics against `MassSpecGym1.5.tsv` RDKit-canonicalized ground truth:
  - Chemical validity (%)
  - Exact molecular formula match (%)
  - Top-1 & Top-10 InChIKey-14 exact match (raw & tautomer-canonical)
  - Top-1 & Top-10 max Morgan Tanimoto (r=2, 2048-bit)
  - Top-1 & Top-10 min Bond-MCES (RDKit rdFMCS approximate, clearly labeled)
  - 1,000x bootstrap 95% CIs across Full (N), v1.5 `tani070`, and `min_MCES >= 10`!
"""
from __future__ import annotations

import csv
import glob
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import polars as pl
from huggingface_hub import hf_hub_download
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdFMCS, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[2]
IN_DIR = ROOT / "paper" / "data" / "kaggle_v15_denovo"
NOV_PARQUET = ROOT / "benchmarks" / "official_massspecgym_release" / "msg_2990_structural_novelty.parquet"
OUT_JSON = ROOT / "paper" / "data" / "massspecgym_v15_denovo_2990_results.json"

_TAUT = None
_FP = None


def _init_worker():
    global _TAUT, _FP
    RDLogger.DisableLog("rdApp.*")
    _TAUT = rdMolStandardize.TautomerEnumerator()
    _FP = AllChem.GetMorganGenerator(radius=2, fpSize=2048) if hasattr(AllChem, "GetMorganGenerator") else None


def _fp(mol):
    if _FP is not None:
        return _FP.GetFingerprint(mol)
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)


def _ik14_raw_taut(mol) -> Tuple[Optional[str], Optional[str]]:
    try:
        raw = Chem.MolToInchiKey(mol)[:14]
    except Exception:
        raw = None
    try:
        taut = Chem.MolToInchiKey(_TAUT.Canonicalize(mol))[:14]
    except Exception:
        taut = raw
    return raw, taut


def _bond_mces(mol_a, mol_b, timeout_s: float = 0.5) -> float:
    """Symmetric bond-based MCES distance: |E(a)| + |E(b)| - 2*|E(MCS)|."""
    try:
        res = rdFMCS.FindMCS(
            [mol_a, mol_b],
            timeout=max(1, int(round(timeout_s))),
            ringMatchesRingOnly=False,
            completeRingsOnly=False,
        )
        eb = mol_a.GetNumBonds() + mol_b.GetNumBonds()
        return float(eb - 2 * res.numBonds) if res.numBonds >= 0 else float(eb)
    except Exception:
        return float(mol_a.GetNumBonds() + mol_b.GetNumBonds())


def _score_one(item: Tuple[dict, dict]) -> dict:
    rec, gt_info = item
    gt_smi = gt_info["smiles"]
    gt_ik_raw = gt_info["ik14"]
    gt_formula = gt_info["formula"]
    gt_mol = Chem.MolFromSmiles(gt_smi)
    if gt_mol is None:
        return {"identifier": rec["identifier"], "valid": False}
    _, gt_ik_taut = _ik14_raw_taut(gt_mol)
    gt_fp = _fp(gt_mol)

    beams = rec.get("beams") or []
    valid_top1 = False
    formula_top1 = False
    hit1_raw = False
    hit1_taut = False
    hit10_raw = False
    hit10_taut = False
    tani_list = []
    mces_list = []

    for bi, b in enumerate(beams[:10]):
        smi = b[0] if isinstance(b, (list, tuple)) else str(b)
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        if bi == 0:
            valid_top1 = True
            formula_top1 = (rdMolDescriptors.CalcMolFormula(m) == gt_formula)
        r_ik, t_ik = _ik14_raw_taut(m)
        if r_ik == gt_ik_raw:
            hit10_raw = True
            if bi == 0:
                hit1_raw = True
        if t_ik == gt_ik_taut or r_ik == gt_ik_raw:
            hit10_taut = True
            if bi == 0:
                hit1_taut = True
        tani = float(DataStructs.TanimotoSimilarity(gt_fp, _fp(m)))
        tani_list.append(tani)
        mces_list.append(_bond_mces(gt_mol, m, timeout_s=1.0) if bi < 10 else 0.0)

    return {
        "identifier": rec["identifier"],
        "valid_top1": valid_top1,
        "formula_top1": formula_top1,
        "hit1_raw": hit1_raw,
        "hit1_taut": hit1_taut,
        "hit10_raw": hit10_raw,
        "hit10_taut": hit10_taut,
        "top1_tani": tani_list[0] if (valid_top1 and tani_list) else 0.0,
        "top10_max_tani": max(tani_list) if tani_list else 0.0,
        "top1_mces": mces_list[0] if (valid_top1 and mces_list) else 100.0,
        "top10_min_mces": min(mces_list) if mces_list else 100.0,
    }


def boot_ci(arr: np.ndarray, scale: float = 1.0, seed: int = 42, n_boot: int = 1000) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1) * scale
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "point": round(float(arr.mean() * scale), 4 if scale == 1.0 else 2),
        "ci95_lo": round(float(lo), 4 if scale == 1.0 else 2),
        "ci95_hi": round(float(hi), 4 if scale == 1.0 else 2),
    }


def summarize_rows(rows: List[dict]) -> dict:
    def col(k): return np.array([float(r[k]) for r in rows], dtype=np.float64)
    return {
        "n": len(rows),
        "valid_top1_pct": boot_ci(col("valid_top1"), scale=100.0),
        "formula_exact_top1_pct": boot_ci(col("formula_top1"), scale=100.0),
        "top1_ik14_raw_pct": boot_ci(col("hit1_raw"), scale=100.0),
        "top1_ik14_taut_pct": boot_ci(col("hit1_taut"), scale=100.0),
        "top10_ik14_raw_pct": boot_ci(col("hit10_raw"), scale=100.0),
        "top10_ik14_taut_pct": boot_ci(col("hit10_taut"), scale=100.0),
        "top1_tanimoto": boot_ci(col("top1_tani"), scale=1.0),
        "top10_max_tanimoto": boot_ci(col("top10_max_tani"), scale=1.0),
        "top1_bond_mces": boot_ci(col("top1_mces"), scale=1.0),
        "top10_min_bond_mces": boot_ci(col("top10_min_mces"), scale=1.0),
    }


def main():
    t0 = time.time()
    p_tsv15 = hf_hub_download("roman-bushuiev/MassSpecGym", "data/MassSpecGym1.5.tsv", repo_type="dataset")
    v15_map = {}
    with open(p_tsv15) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r.get("fold") == "test" and r["identifier"] not in v15_map:
                v15_map[r["identifier"]] = {"smiles": r["smiles"], "ik14": r["inchikey"][:14], "formula": r["formula"]}

    nov_df = pl.read_parquet(NOV_PARQUET)
    nov_map = {r["identifier"]: r for r in nov_df.iter_rows(named=True)}

    out = {"modes": {}}
    for mode, pattern in (("cs_only_teacher", "denovo_cs_gpu*.pkl"), ("raw_spec_only", "denovo_raw_gpu*.pkl")):
        files = sorted(glob.glob(str(IN_DIR / pattern)))
        if not files:
            print(f"[SKIP] No files matching {pattern} in {IN_DIR}")
            continue
        recs = {}
        for fp in files:
            data = pickle.load(open(fp, "rb"))
            rows_fp = data["records"] if (isinstance(data, dict) and "records" in data) else (data if isinstance(data, list) else data.values())
            for r in rows_fp:
                recs[r["identifier"]] = r
        rec_list = [recs[k] for k in sorted(recs.keys()) if k in v15_map]
        print(f"Scoring {mode}: {len(rec_list)} molecules across 10 CPU cores...")
        with ProcessPoolExecutor(max_workers=10, initializer=_init_worker) as ex:
            scored = list(ex.map(_score_one, [(r, v15_map[r["identifier"]]) for r in rec_list], chunksize=25))

        tani070 = [r for r in scored if float(nov_map[r["identifier"]]["max_tanimoto_train"]) < 0.70]
        mces10 = [r for r in scored if float(nov_map[r["identifier"]]["min_mces_train"]) >= 10.0]
        out["modes"][mode] = {
            "full": summarize_rows(scored),
            "v15_tani070": summarize_rows(tani070),
            "min_mces_ge_10": summarize_rows(mces10),
        }
        s = out["modes"][mode]["full"]
        print(
            f"  {mode:18s} (N={s['n']}) | Valid={s['valid_top1_pct']['point']:.1f}% | "
            f"Formula={s['formula_exact_top1_pct']['point']:.1f}% | "
            f"Top1={s['top1_ik14_raw_pct']['point']:.2f}% Top10={s['top10_ik14_raw_pct']['point']:.2f}% | "
            f"Tani={s['top1_tanimoto']['point']:.3f}/{s['top10_max_tanimoto']['point']:.3f} | "
            f"MCES={s['top1_bond_mces']['point']:.2f}/{s['top10_min_bond_mces']['point']:.2f}"
        )

    out["runtime_sec"] = round(time.time() - t0, 2)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
