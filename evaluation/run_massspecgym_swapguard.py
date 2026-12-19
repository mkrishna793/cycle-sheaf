#!/usr/bin/env python3
"""
MassSpecGym 2,990 SwapGuard Anti-Shortcut Verification.

Runs two complementary checks:
  1. Statistical Candidate-Score Permutation SwapGuard on ALL N = 2,990 molecules
     (100 random seeds per model) measuring exact chance-level Hit@1 / Hit@5 / MRR@25.
  2. Live Cross-Query Spectrum-Swap SwapGuard using the actual CycleSheaf-MS v3
     Stage-4 SWA checkpoint (N = 64 molecules from shard 0, Apple Silicon MPS bf16),
     pairing spectrum i against candidate pool (i + 1) % N (wrong spectrum!).
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks" / "official_massspecgym_release"))

MSG_PKL = ROOT / "benchmarks" / "official_massspecgym_release" / "msg_official_2990.pkl"
SHARD_DIR = ROOT / "benchmarks" / "official_massspecgym_release" / "modal_shards"
CACHE_0 = ROOT / "benchmarks" / "official_massspecgym_release" / "modal_caches" / "shard_0_cache.zlib"
OUT_JSON = ROOT / "paper" / "data" / "massspecgym_2990_swapguard.json"

THRESHOLD_MRR = 0.100


def compute_rank_metrics(ranks: np.ndarray) -> dict:
    n = len(ranks)
    h1 = float(np.mean(ranks == 1))
    h5 = float(np.mean((ranks >= 1) & (ranks <= 5)))
    h20 = float(np.mean((ranks >= 1) & (ranks <= 20)))
    mrr25 = float(np.mean(np.where((ranks >= 1) & (ranks <= 25), 1.0 / ranks, 0.0)))
    return {
        "n": int(n),
        "hit1": round(h1, 6),
        "hit5": round(h5, 6),
        "hit20": round(h20, 6),
        "mrr25": round(mrr25, 6),
    }


def run_full_2990_permutation_swapguard(n_seeds: int = 100) -> dict:
    print("[1/2] Loading all 2,990 records from out_shard_{0..3}.pkl...")
    records = []
    for k in range(4):
        with open(SHARD_DIR / f"out_shard_{k}.pkl", "rb") as f:
            records.extend(pickle.load(f)["records"])
    assert len(records) == 2990, f"Expected 2990 records, got {len(records)}"

    models = ["cs_plus_phys20", "cs_zoom", "f_ag_p2_raw", "f_ag_p2_cs_only", "phys_rerank_top20"]
    # Precompute true GT indices for each record
    gt_idx_lists = []
    n_cands_arr = np.empty(len(records), dtype=np.int32)
    for rec in records:
        gt = rec["gt_raw_ik14"]
        ciks = rec["cand_raw_ik14"]
        n_cands_arr[len(gt_idx_lists)] = len(ciks)
        matches = [i for i, ck in enumerate(ciks) if ck == gt]
        gt_idx_lists.append(matches)

    results = {}
    rng = np.random.default_rng(2026)

    for m in models:
        # True (unshuffled) ranks
        true_ranks = np.zeros(len(records), dtype=np.int32)
        for i, rec in enumerate(records):
            sc = np.asarray(rec["scores"][m], dtype=np.float64)
            order = np.argsort(-sc, kind="mergesort")
            gt_set = set(gt_idx_lists[i])
            if not gt_set:
                continue
            for pos, idx in enumerate(order, 1):
                if idx in gt_set:
                    true_ranks[i] = pos
                    break
        true_met = compute_rank_metrics(true_ranks)

        # Permuted candidate-score SwapGuard across n_seeds
        mrrs, h1s, h5s, h20s = [], [], [], []
        for _ in range(n_seeds):
            shuf_ranks = np.zeros(len(records), dtype=np.int32)
            for i, rec in enumerate(records):
                gt_set = gt_idx_lists[i]
                if not gt_set:
                    continue
                n_c = int(n_cands_arr[i])
                sc = np.asarray(rec["scores"][m], dtype=np.float64)
                perm = rng.permutation(n_c)
                sc_p = sc[perm]
                order = np.argsort(-sc_p, kind="mergesort")
                gt_s = set(gt_set)
                for pos, idx in enumerate(order, 1):
                    if idx in gt_s:
                        shuf_ranks[i] = pos
                        break
            met = compute_rank_metrics(shuf_ranks)
            mrrs.append(met["mrr25"])
            h1s.append(met["hit1"])
            h5s.append(met["hit5"])
            h20s.append(met["hit20"])

        mean_mrr = float(np.mean(mrrs))
        results[m] = {
            "true": true_met,
            "permuted_mean": {
                "n": 2990,
                "n_seeds": n_seeds,
                "hit1": round(float(np.mean(h1s)), 6),
                "hit5": round(float(np.mean(h5s)), 6),
                "hit20": round(float(np.mean(h20s)), 6),
                "mrr25": round(mean_mrr, 6),
                "mrr25_std": round(float(np.std(mrrs)), 6),
                "mrr25_max": round(float(np.max(mrrs)), 6),
            },
            "passed_threshold_le_0_100": bool(mean_mrr <= THRESHOLD_MRR),
        }
        print(
            f"  {m:20s} | True H@1={true_met['hit1']*100:5.2f}% MRR={true_met['mrr25']:.4f} "
            f"| Shuf H@1={np.mean(h1s)*100:4.2f}% MRR={mean_mrr:.4f}±{np.std(mrrs):.4f} "
            f"| {'PASS' if mean_mrr <= THRESHOLD_MRR else 'FAIL'}"
        )
    return results


def run_live_cyclesheaf_cross_query_swapguard(n_mols: int = 64) -> dict:
    """Genuine live model SwapGuard: run CycleSheaf-MS v3 on real vs swapped spectra."""
    print(f"\n[2/2] Running LIVE CycleSheaf-MS v3 Cross-Query SwapGuard (N={n_mols}, MPS bf16)...")
    t0 = time.time()
    import run_full_2990_benchmark as r2990
    import run_local_mps_2990 as lmps

    cs_ckpt = ROOT / "foundation_checkpoints" / "cyclesheaf_v3" / "cyclesheaf_v3_deep_stage4_swa.pt"
    with open(MSG_PKL, "rb") as f:
        msg_data = pickle.load(f)
    entries = msg_data["entries"][: max(n_mols * 2, 160)]
    with open(CACHE_0, "rb") as f:
        feat_cache = pickle.loads(zlib.decompress(f.read()))

    with open(SHARD_DIR / "out_shard_0.pkl", "rb") as f:
        rec0 = {r["identifier"]: r for r in pickle.load(f)["records"]}

    # Keep first n_mols entries with >= 25 candidates so chance level is realistic
    valid_entries = [e for e in entries if len(e["cands"]) >= 25][:n_mols]
    n_v = len(valid_entries)

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dtype_mode = "bf16" if dev.type == "mps" else "fp32"
    if dev.type == "mps":
        r2990.patch_fp64_encoders_for_mps()
    cs_model = r2990._load_cs_single(cs_ckpt, dev)

    real_ranks = np.zeros(n_v, dtype=np.int32)
    swap_ranks = np.zeros(n_v, dtype=np.int32)

    with torch.inference_mode():
        for i in range(n_v):
            e_cand = valid_entries[i]
            e_swap = valid_entries[(i + 1) % n_v]
            cands = e_cand["cands"]
            m0 = float(e_cand["exact_mass"])
            sps_real = e_cand["spectra"]
            sps_swap = e_swap["spectra"]
            # Normalize ionization_mode strings ('positive'/'negative') to int (1/-1) if needed
            for _sps in (sps_real, sps_swap):
                for _sp in _sps:
                    im = _sp.get("ionization_mode", 1)
                    if isinstance(im, str):
                        _sp["ionization_mode"] = -1 if im.lower().startswith("neg") else 1
            recs = [feat_cache.get(s) for s in cands]
            valid_idx = [j for j, r in enumerate(recs) if r is not None]

            rec = rec0[e_cand["identifier"]]
            gt_ik = rec["gt_raw_ik14"]
            gt_set = {j for j, ck in enumerate(rec["cand_raw_ik14"]) if ck == gt_ik}

            with lmps._amp_ctx(dev, dtype_mode):
                cs_real, _, _, _ = lmps._score_cs_cached(
                    cs_model, sps_real, m0, cands, recs, valid_idx, dev, batch_size=256
                )
                cs_swap, _, _, _ = lmps._score_cs_cached(
                    cs_model, sps_swap, m0, cands, recs, valid_idx, dev, batch_size=256
                )

            ord_r = np.argsort(-cs_real, kind="mergesort")
            for pos, idx in enumerate(ord_r, 1):
                if idx in gt_set:
                    real_ranks[i] = pos
                    break
            ord_s = np.argsort(-cs_swap, kind="mergesort")
            for pos, idx in enumerate(ord_s, 1):
                if idx in gt_set:
                    swap_ranks[i] = pos
                    break

            if (i + 1) % 16 == 0 or (i + 1) == n_v:
                print(f"  Live progress: {i+1}/{n_v} ({time.time()-t0:.1f}s)", flush=True)

    r_met = compute_rank_metrics(real_ranks)
    s_met = compute_rank_metrics(swap_ranks)
    print(
        f"  LIVE CycleSheaf-MS v3 (N={n_v}, >=25 cands) | Real H@1={r_met['hit1']*100:.2f}% MRR={r_met['mrr25']:.4f} "
        f"| Swapped-Spec H@1={s_met['hit1']*100:.2f}% MRR={s_met['mrr25']:.4f} "
        f"| {'PASS' if s_met['mrr25'] <= THRESHOLD_MRR else 'FAIL'}"
    )
    return {
        "protocol": "Live CycleSheaf-MS v3 Stage-4 SWA forward pass pairing spectrum (i+1)%N with candidate pool i (strictly >=25 candidates)",
        "device": f"{dev.type} ({dtype_mode})",
        "runtime_sec": round(time.time() - t0, 2),
        "real": r_met,
        "swapped_spectrum": s_met,
        "passed_threshold_le_0_100": bool(s_met["mrr25"] <= THRESHOLD_MRR),
    }


def main():
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    perm_res = run_full_2990_permutation_swapguard(n_seeds=100)
    live_res = None
    try:
        live_res = run_live_cyclesheaf_cross_query_swapguard(n_mols=64)
    except Exception as exc:
        print(f"  [WARN] Live SwapGuard failed ({type(exc).__name__}: {exc}); recording error cleanly.")
        live_res = {"error": f"{type(exc).__name__}: {exc}", "passed_threshold_le_0_100": None}

    payload = {
        "benchmark": "MassSpecGym Official Test (N=2,990, 0/2,990 overlap with PerturbMS folds 0-3)",
        "swapguard_threshold_mrr25": THRESHOLD_MRR,
        "full_2990_permutation_swapguard": perm_res,
        "live_cyclesheaf_cross_query_swapguard": live_res,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
