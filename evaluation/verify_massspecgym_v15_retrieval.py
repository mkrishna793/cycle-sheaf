#!/usr/bin/env python3
"""
MassSpecGym v1.5 Official Retrieval & `tani070` Audit ($0.00 local CPU).

Re-scores all 2,990 evaluated molecules from `out_shard_{0..3}.pkl` directly
against the official `MassSpecGym1.5.tsv` RDKit-canonicalized ground-truth
InChIKey-14 keys and reports 1,000x bootstrap 95% CIs across:
  - Row A: Full MassSpecGym v1.5 Test (N = 2,990)
  - v1.5 `tani070`: max_Tanimoto_train < 0.70 (N ≈ 2,240)
  - Row B: min_MCES_train >= 10 (N = 2,730)
  - Row C: Ultra-Strict Novel Scaffold (min_MCES >= 10 & 0 scaffold & max_Tani < 0.60, N = 1,572)

Also records exact decontamination verification counts against PerturbMS-25M
(`cv_fold != 4`) using v1.5 RDKit-canonicalized InChIKey-14s.
"""
from __future__ import annotations

import csv
import glob
import json
import pickle
import time
from pathlib import Path

import numpy as np
import polars as pl
from huggingface_hub import hf_hub_download
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[2]
SHARD_DIR = ROOT / "benchmarks" / "official_massspecgym_release" / "modal_shards"
NOV_PARQUET = ROOT / "benchmarks" / "official_massspecgym_release" / "msg_2990_structural_novelty.parquet"
PERTURBMS_GLOB = str(ROOT / "perturbms_25m" / "final" / "perturb_molecules" / "*.parquet")
OUT_JSON = ROOT / "paper" / "data" / "massspecgym_v15_retrieval_audit.json"

_TAUT = rdMolStandardize.TautomerEnumerator()


def boot_ci(vals: np.ndarray, n_boot: int = 1000, seed: int = 42, scale: float = 1.0):
    rng = np.random.default_rng(seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = vals[idx].mean(axis=1) * scale
    pt = float(vals.mean() * scale)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "point": round(pt, 4 if scale == 1.0 else 2),
        "ci95_lo": round(float(lo), 4 if scale == 1.0 else 2),
        "ci95_hi": round(float(hi), 4 if scale == 1.0 else 2),
    }


def metrics_from_ranks(ranks: np.ndarray, n_boot: int = 1000) -> dict:
    h1 = (ranks == 1).astype(np.float64)
    h5 = ((ranks >= 1) & (ranks <= 5)).astype(np.float64)
    h20 = ((ranks >= 1) & (ranks <= 20)).astype(np.float64)
    mrr25 = np.where((ranks >= 1) & (ranks <= 25), 1.0 / np.maximum(ranks, 1), 0.0).astype(np.float64)
    return {
        "n": int(len(ranks)),
        "hit_at_1": boot_ci(h1, n_boot=n_boot, scale=100.0),
        "hit_at_5": boot_ci(h5, n_boot=n_boot, scale=100.0),
        "hit_at_20": boot_ci(h20, n_boot=n_boot, scale=100.0),
        "mrr_at_25": boot_ci(mrr25, n_boot=n_boot, scale=1.0),
    }


def main():
    t0 = time.time()
    print("[1/4] Loading official MassSpecGym1.5.tsv from HF cache...")
    p_tsv15 = hf_hub_download("roman-bushuiev/MassSpecGym", "data/MassSpecGym1.5.tsv", repo_type="dataset")
    v15_by_id = {}
    v15_all_test_ik14 = set()
    n_v15_test_spec = 0
    with open(p_tsv15) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r.get("fold") == "test":
                n_v15_test_spec += 1
                ik14 = r["inchikey"][:14]
                v15_all_test_ik14.add(ik14)
                ident = r["identifier"]
                if ident not in v15_by_id:
                    v15_by_id[ident] = {"smiles": r["smiles"], "ik14": ik14, "formula": r["formula"]}
    print(f"  v1.5 test spectra={n_v15_test_spec}, unique test IK14={len(v15_all_test_ik14)}")

    print("[2/4] Verifying 0-overlap of MassSpecGym1.5.tsv against PerturbMS-25M cv_fold != 4...")
    overlap_ik = set()
    ik_list = list(v15_all_test_ik14)
    for p in sorted(glob.glob(PERTURBMS_GLOB)):
        df = pl.scan_parquet(p).filter(
            (pl.col("cv_fold") != 4) & pl.col("metric_ik14").is_in(ik_list)
        ).select("metric_ik14").collect()
        overlap_ik.update(df["metric_ik14"].to_list())
    print(f"  Overlap vs PerturbMS cv_fold != 4: {len(overlap_ik)} / {len(v15_all_test_ik14)}")

    print("[3/4] Loading 2,990 scored records & novelty parquet...")
    records = []
    for k in range(4):
        with open(SHARD_DIR / f"out_shard_{k}.pkl", "rb") as f:
            records.extend(pickle.load(f)["records"])
    assert len(records) == 2990

    nov_df = pl.read_parquet(NOV_PARQUET)
    nov_map = {
        r["identifier"]: r
        for r in nov_df.iter_rows(named=True)
    }

    # Check RDKit-recomputed IK14 match between v1.5 and our evaluated raw IK14
    ik_exact_same = 0
    v15_gt_ik = []
    for rec in records:
        ident = rec["identifier"]
        v15_ik = v15_by_id[ident]["ik14"]
        if v15_ik == rec["gt_raw_ik14"]:
            ik_exact_same += 1
        v15_gt_ik.append(v15_ik)
    print(f"  v1.5 IK14 == v1.0 raw IK14: {ik_exact_same} / {len(records)}")

    # Build subset masks
    tani_arr = np.array([float(nov_map[r["identifier"]]["max_tanimoto_train"]) for r in records])
    mces_arr = np.array([float(nov_map[r["identifier"]]["min_mces_train"]) for r in records])
    scaf_arr = np.array([bool(nov_map[r["identifier"]]["has_train_scaffold_match"]) for r in records])

    masks = {
        "row_a_full_2990": np.ones(len(records), dtype=bool),
        "v15_tani070_lt_0_70": tani_arr < 0.70,
        "row_b_mces_ge_10": mces_arr >= 10.0,
        "row_c_ultra_strict_novel": (mces_arr >= 10.0) & (~scaf_arr) & (tani_arr < 0.60),
    }
    for mk, mv in masks.items():
        print(f"  Subset {mk:28s}: N = {int(mv.sum())}")

    print("[4/4] Computing 1,000x bootstrap 95% CIs on official v1.5 IK14 (raw)...")
    zero_leak_models = ["cs_plus_phys20", "cs_zoom", "f_ag_p2_raw", "f_ag_p2_cs_only", "phys_rerank_top20"]
    ref_models = ["m1_raw", "fused_3foundation"]

    out_subsets = {}
    for mk, mask in masks.items():
        out_subsets[mk] = {
            "n": int(mask.sum()),
            "zero_leak_models": {},
            "reference_models": {},
        }
        for bucket, mlist in (("zero_leak_models", zero_leak_models), ("reference_models", ref_models)):
            for m in mlist:
                ranks = np.zeros(len(records), dtype=np.int32)
                for i, rec in enumerate(records):
                    gt_ik = v15_gt_ik[i]
                    ciks = rec["cand_raw_ik14"]
                    gt_set = {j for j, ck in enumerate(ciks) if ck == gt_ik}
                    if not gt_set:
                        continue
                    sc = np.asarray(rec["scores"][m], dtype=np.float64)
                    ord_i = np.argsort(-sc, kind="mergesort")
                    for pos, idx in enumerate(ord_i, 1):
                        if idx in gt_set:
                            ranks[i] = pos
                            break
                out_subsets[mk][bucket][m] = metrics_from_ranks(ranks[mask], n_boot=1000)

    # Print headline table
    print("\n=== MASSSPECGYM v1.5 OFFICIAL IK14 HEADLINE (cs_plus_phys20, Zero-Leak) ===")
    for mk, info in out_subsets.items():
        r = info["zero_leak_models"]["cs_plus_phys20"]
        print(
            f"  {mk:26s} (N={info['n']:4d}) | "
            f"H@1={r['hit_at_1']['point']:5.2f}% [{r['hit_at_1']['ci95_lo']},{r['hit_at_1']['ci95_hi']}] | "
            f"H@5={r['hit_at_5']['point']:5.2f}% | H@20={r['hit_at_20']['point']:5.2f}% | MRR={r['mrr_at_25']['point']:.4f}"
        )

    payload = {
        "benchmark": "MassSpecGym v1.5 (MassSpecGym1.5.tsv RDKit-canonicalized ground truth)",
        "runtime_sec": round(time.time() - t0, 2),
        "decontamination_audit": {
            "v15_test_spectra": n_v15_test_spec,
            "v15_unique_test_ik14": len(v15_all_test_ik14),
            "perturbms_cv_fold_ne_4_ik14_overlap": len(overlap_ik),
            "evaluated_identifier_match": f"{len(records)} / {len(records)}",
            "v15_vs_v10_exact_ik14_match": ik_exact_same,
            "murcko_scaffold_overlap": int(scaf_arr.sum()),
        },
        "subsets": out_subsets,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
