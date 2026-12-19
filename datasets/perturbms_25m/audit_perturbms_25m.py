#!/usr/bin/env python3
"""Stage 6: 8 Mandatory Automated Verification Gates & Context-Safe Final Audit Reports.

Asserts ALL 8 gates (failing loudly if any fail!):
  1. Zero Cross-Fold & Holdout Leakage (0 shared ik14 AND 0 shared murcko_scaffold_ik14 vs LOCKED_TEST)
  2. Transition Fold Purity (100.0% cv_fold(ik14_src) == cv_fold(ik14_dst) == transition.cv_fold)
  3. 100.0% RDKit 2026.03.3 Canonical Idempotency (20,000 random rows) + 0 trivial identity pairs in Axes 1-3
  4. Exact Mass-Conservation Proof (max |ExactMolWt(dst)-ExactMolWt(src)-delta_mass| <= 1e-4 Da across 50,000 rows)
  5. Bio-Chemical Sanity Proof (0 invalid mols, 0 newly introduced peroxides/azides/O-Hal/allenes across 50,000 perturbed children)
  6. Physical Spectral Integrity Proof (0 NaN/Inf, 0 unsorted peak_mz, mean explained_tic >= 0.72 on Tier 2 & 3, min delta_spec_l1 >= 0.03 on Axes 1-3)
  7. Diversity Balance Proof (all 7 NPClassifier pathways, all 3 axes, rare edits >= 100,000 each)
  8. Scale Target Proof (>= 25,000,000 verified bidirectional transitions)

Writes:
  - final/PERTURBMS_25M_AUDIT.json (< 10 KB)
  - final/PERTURBMS_SCHEMA_PREVIEW.md (< 10 KB)
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import rdkit
from rdkit import Chem
from rdkit.Chem import Descriptors

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
STAGING_DIR = BASE_DIR / "staging"
FINAL_DIR = BASE_DIR / "final"
RAW_DIR = BASE_DIR / "raw"

sys.path.insert(0, str(SCRIPT_DIR))
cp = importlib.import_module("00_common_perturb_physics")

AUDIT_JSON = FINAL_DIR / "PERTURBMS_25M_AUDIT.json"
PREVIEW_MD = FINAL_DIR / "PERTURBMS_SCHEMA_PREVIEW.md"


def dir_stats(d: Path) -> dict:
    files = sorted(d.glob("shard_*.parquet"))
    if not files:
        files = sorted(d.glob("*.parquet"))
    total_b = sum(f.stat().st_size for f in files)
    total_r = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    return {"shards": len(files), "rows": int(total_r), "disk_gb": round(total_b / 1e9, 3), "files": files}


def main():
    assert rdkit.__version__ == "2026.03.3", f"RDKit mismatch: {rdkit.__version__}"

    mol_s = dir_stats(FINAL_DIR / "perturb_molecules")
    spec_s = dir_stats(FINAL_DIR / "perturb_spectra")
    trans_s = dir_stats(FINAL_DIR / "perturb_transitions_25m")
    arena_s = dir_stats(FINAL_DIR / "isomer_arenas_class2")
    eval_s = dir_stats(FINAL_DIR / "eval_5mirrors_locked")

    mol_lf = pl.scan_parquet(str(FINAL_DIR / "perturb_molecules" / "shard_*.parquet"))
    spec_lf = pl.scan_parquet(str(FINAL_DIR / "perturb_spectra" / "shard_*.parquet"))
    trans_lf = pl.scan_parquet(str(FINAL_DIR / "perturb_transitions_25m" / "shard_*.parquet"))

    # -----------------------------------------------------------------------
    # Gate 1: Zero Cross-Fold & Holdout Leakage
    # -----------------------------------------------------------------------
    lock_df = pl.read_parquet(STAGING_DIR / "locked_holdout.parquet")
    locked_iks = set(lock_df.filter(pl.col("kind") == "ik14")["value"].to_list())
    locked_scafs = set(lock_df.filter(pl.col("kind") == "scaf")["value"].to_list())

    mm_meta = mol_lf.select([
        "metric_ik14", "murcko_scaffold_ik14", "canonical_smiles_2d", "exact_mass",
        "np_pathway", "bio_kingdoms", "is_perturbed_child", "root_parent_ik14", "is_e180_only", "cv_fold",
    ]).collect()

    ik_fold_dups = mm_meta.group_by("metric_ik14").agg(pl.col("cv_fold").n_unique().alias("nf")).filter(pl.col("nf") > 1).height
    scaf_fold_dups = mm_meta.group_by("murcko_scaffold_ik14").agg(pl.col("cv_fold").n_unique().alias("nf")).filter(pl.col("nf") > 1).height

    train_mols = mm_meta.filter(pl.col("cv_fold").is_in([0, 1, 2, 3]))
    train_iks = set(train_mols["metric_ik14"].to_list())
    train_scafs = set(train_mols["murcko_scaffold_ik14"].to_list())
    f4_mols = mm_meta.filter(pl.col("cv_fold") == 4)
    f4_iks = set(f4_mols["metric_ik14"].to_list())
    f4_scafs = set(f4_mols["murcko_scaffold_ik14"].to_list())

    leak_ik = len(train_iks & (locked_iks | f4_iks))
    leak_scaf = len(train_scafs & (locked_scafs | f4_scafs))
    gate1 = (ik_fold_dups == 0 and scaf_fold_dups == 0 and leak_ik == 0 and leak_scaf == 0)

    mol_fold_map = dict(zip(mm_meta["metric_ik14"].to_list(), mm_meta["cv_fold"].to_list()))
    mol_smi_map = dict(zip(mm_meta["metric_ik14"].to_list(), mm_meta["canonical_smiles_2d"].to_list()))
    mol_mass_map = dict(zip(mm_meta["metric_ik14"].to_list(), mm_meta["exact_mass"].to_list()))
    mol_pw_map = dict(zip(mm_meta["metric_ik14"].to_list(), mm_meta["np_pathway"].to_list()))
    mol_kd_map = dict(zip(mm_meta["metric_ik14"].to_list(), mm_meta["bio_kingdoms"].to_list()))

    # -----------------------------------------------------------------------
    # Gate 2 & Stats Collection (streamed shard-by-shard to keep RAM bounded < 4 GB!)
    # -----------------------------------------------------------------------
    t_cols = [
        "ik14_src", "ik14_dst", "perturbation_tier", "perturb_axis", "perturb_name",
        "delta_mass", "delta_spec_l1", "cv_fold",
    ]
    fold_mismatch = 0
    identity_ax123 = 0
    max_dm_err = 0.0
    max_ax1_err = 0.0
    ax123_l1_min = float("inf")
    l1_sum = 0.0
    l1_count = 0

    pw_counts: Dict[str, int] = {pw: 0 for pw in cp.NP_PATHWAYS}
    kd_counts: Dict[str, int] = {kd: 0 for kd in cp.BIO_KINGDOMS_4}
    rare_counts = {rn: 0 for rn in cp.RARE_EDIT_NAMES}
    tier_counts: Dict[str, int] = {}
    axis_counts: Dict[str, int] = {}
    fold_counts: Dict[str, int] = {}

    # Deterministically sample ~50,000 rows evenly across all shards for Gate 4 mass check
    n_t_files = max(1, len(trans_s["files"]))
    sample_per_shard = max(1, (50_000 + n_t_files - 1) // n_t_files)

    for sh_idx, tf in enumerate(trans_s["files"]):
        td = pl.read_parquet(tf, columns=t_cols)
        n_rows_sh = td.height
        if n_rows_sh == 0:
            continue

        # Aggregate tier / axis / fold via fast Polars C++ group_by
        for r in td.group_by("perturbation_tier").len().iter_rows(named=True):
            k = str(r["perturbation_tier"])
            tier_counts[k] = tier_counts.get(k, 0) + int(r["len"])
        for r in td.group_by("perturb_axis").len().iter_rows(named=True):
            k = str(r["perturb_axis"])
            axis_counts[k] = axis_counts.get(k, 0) + int(r["len"])
        for r in td.group_by("cv_fold").len().iter_rows(named=True):
            k = str(r["cv_fold"])
            fold_counts[k] = fold_counts.get(k, 0) + int(r["len"])

        l1_arr = td["delta_spec_l1"].to_numpy()
        l1_sum += float(np.sum(l1_arr))
        l1_count += int(n_rows_sh)
        td_ax123 = td.filter(pl.col("perturb_axis").is_in([1, 2, 3]))
        if td_ax123.height > 0:
            sh_min = float(td_ax123["delta_spec_l1"].min() or float("inf"))
            if sh_min < ax123_l1_min:
                ax123_l1_min = sh_min

        s_iks = td["ik14_src"].to_list()
        d_iks = td["ik14_dst"].to_list()
        axes_l = td["perturb_axis"].to_list()
        flds_l = td["cv_fold"].to_list()
        pnames_l = td["perturb_name"].to_list()

        for s_ik, d_ik, ax, fld in zip(s_iks, d_iks, axes_l, flds_l):
            if mol_fold_map.get(s_ik) != fld or mol_fold_map.get(d_ik) != fld:
                fold_mismatch += 1
            if ax in (1, 2, 3) and s_ik == d_ik:
                identity_ax123 += 1

        for ik in s_iks:
            pw = mol_pw_map.get(ik, "")
            if pw in pw_counts:
                pw_counts[pw] += 1
            for k in mol_kd_map.get(ik, []):
                if k in kd_counts:
                    kd_counts[k] += 1

        for pn in pnames_l:
            pl_low = (pn or "").lower()
            for rn in cp.RARE_EDIT_NAMES:
                if rn in pl_low:
                    if rn == "hexose" and "deoxyhexose" in pl_low:
                        continue
                    rare_counts[rn] += 1

        td_samp = td.sample(n=min(sample_per_shard, n_rows_sh), seed=42 + sh_idx)
        for s_ik, d_ik, ax, dm in zip(
            td_samp["ik14_src"].to_list(), td_samp["ik14_dst"].to_list(),
            td_samp["perturb_axis"].to_list(), td_samp["delta_mass"].to_list(),
        ):
            ms = mol_mass_map.get(s_ik)
            md = mol_mass_map.get(d_ik)
            if ms is None or md is None:
                max_dm_err = 999.0
                continue
            err = abs((md - ms) - float(dm))
            if err > max_dm_err:
                max_dm_err = err
            if ax == 1 and abs(md - ms) > max_ax1_err:
                max_ax1_err = abs(md - ms)

        del td, td_ax123, td_samp, s_iks, d_iks, axes_l, flds_l, pnames_l

    fold_counts = {str(k): fold_counts[str(k)] for k in sorted(fold_counts, key=int)}
    if ax123_l1_min == float("inf"):
        ax123_l1_min = 0.0
    mean_l1 = l1_sum / max(1, l1_count)
    gate2 = (fold_mismatch == 0)

    # -----------------------------------------------------------------------
    # Gate 3: 100.0% RDKit 2026.03.3 Canonical Idempotency (20,000 random rows)
    # -----------------------------------------------------------------------
    mm_samp = mm_meta.sample(n=min(20_000, mm_meta.height), seed=42)
    canon_ok = 0
    for ik, smi in zip(mm_samp["metric_ik14"].to_list(), mm_samp["canonical_smiles_2d"].to_list()):
        r = cp.canonicalize_smiles_exact(smi)
        if r is not None and r[2] == ik:
            canon_ok += 1
    canon_pct = round(100.0 * canon_ok / max(1, mm_samp.height), 4)
    gate3 = (canon_ok == mm_samp.height and identity_ax123 == 0)

    # -----------------------------------------------------------------------
    # Gate 4: Exact Mass-Conservation Proof (sampled ~50,000 rows across all shards)
    # -----------------------------------------------------------------------
    gate4 = (max_dm_err <= 1e-4 and max_ax1_err <= 1e-4)

    # -----------------------------------------------------------------------
    # Gate 5: Bio-Chemical Sanity Proof (50,000 sampled perturbed children vs parent G_0)
    # -----------------------------------------------------------------------
    children = mm_meta.filter(pl.col("is_perturbed_child"))
    c_samp = children.sample(n=min(50_000, children.height), seed=42)
    bad_mols = 0
    bad_artifacts = 0
    for smi, p_ik in zip(c_samp["canonical_smiles_2d"].to_list(), c_samp["root_parent_ik14"].to_list()):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            bad_mols += 1
        elif p_ik and p_ik in mol_smi_map:
            pm = Chem.MolFromSmiles(mol_smi_map[p_ik])
            if pm is None or not cp.check_biochem_sanity_gate(pm, m):
                bad_artifacts += 1
        elif not cp.check_biochem_sanity_standalone(m):
            bad_artifacts += 1
    gate5 = (c_samp.height > 0 and bad_mols == 0 and bad_artifacts == 0)

    # -----------------------------------------------------------------------
    # Gate 6: Physical Spectral Integrity Proof
    # -----------------------------------------------------------------------
    sp_meta = spec_lf.select(["spec_tier", "explained_tic"]).collect()
    t23_etic = sp_meta.filter(pl.col("spec_tier").is_in(["transport_verified", "multisim_dark"]))["explained_tic"]
    mean_t23_etic = float(t23_etic.mean() or 0.0)

    nan_inf = 0
    unsorted_mz = 0
    checked_sp = 0
    for sf in spec_s["files"][:: max(1, len(spec_s["files"]) // 8)][:8]:
        sdf = pl.read_parquet(sf, columns=["peak_mz", "peak_intensity"])
        if sdf.height > 5000:
            sdf = sdf.sample(n=5000, seed=42)
        for mzs, ints in zip(sdf["peak_mz"].to_list(), sdf["peak_intensity"].to_list()):
            checked_sp += 1
            am = np.asarray(mzs, dtype=np.float64)
            ai = np.asarray(ints, dtype=np.float32)
            if len(am) == 0 or not (np.all(np.isfinite(am)) and np.all(np.isfinite(ai))):
                nan_inf += 1
            if np.any(np.diff(am) < 0):
                unsorted_mz += 1

    gate6 = (checked_sp > 0 and nan_inf == 0 and unsorted_mz == 0 and mean_t23_etic >= 0.72 and ax123_l1_min >= 0.03)

    # -----------------------------------------------------------------------
    # Gate 7: Diversity Balance Proof
    # -----------------------------------------------------------------------

    gate7 = (
        all(v > 0 for v in pw_counts.values())
        and all(axis_counts.get(str(a), 0) > 0 for a in (1, 2, 3))
        and all(v >= 100_000 for v in rare_counts.values())
    )

    # -----------------------------------------------------------------------
    # Gate 8: Scale Target Proof (>= 25,000,000)
    # -----------------------------------------------------------------------
    gate8 = (trans_s["rows"] >= 25_000_000)

    all_passed = bool(gate1 and gate2 and gate3 and gate4 and gate5 and gate6 and gate7 and gate8)
    total_disk_gb = round(mol_s["disk_gb"] + spec_s["disk_gb"] + trans_s["disk_gb"] + arena_s["disk_gb"] + eval_s["disk_gb"], 3)

    warnings_list = []
    dl_m_p = RAW_DIR / "download_manifest.json"
    if dl_m_p.exists():
        dl_m = json.loads(dl_m_p.read_text())
        for k, v in dl_m.items():
            if isinstance(v, dict) and v.get("status") not in (None, "ok"):
                warnings_list.append(f"{k}: {v.get('status')} ({v.get('note', '')})")

    p1_p = STAGING_DIR / "phase1_checkpoint.json"
    p1_rate = json.loads(p1_p.read_text()).get("sim_consensus_pass_rate", 0.0) if p1_p.exists() else 0.0

    report = {
        "rdkit_version": rdkit.__version__,
        "total_disk_gb": total_disk_gb,
        "tables": {
            "perturb_molecules": {"rows": mol_s["rows"], "shards": mol_s["shards"], "disk_gb": mol_s["disk_gb"]},
            "perturb_spectra": {"rows": spec_s["rows"], "shards": spec_s["shards"], "disk_gb": spec_s["disk_gb"]},
            "perturb_transitions_25m": {"rows": trans_s["rows"], "shards": trans_s["shards"], "disk_gb": trans_s["disk_gb"]},
            "isomer_arenas_class2": {"rows": arena_s["rows"], "shards": arena_s["shards"], "disk_gb": arena_s["disk_gb"]},
            "eval_5mirrors_locked": {"rows": eval_s["rows"], "shards": eval_s["shards"], "disk_gb": eval_s["disk_gb"]},
        },
        "counts_by_tier": tier_counts,
        "counts_by_axis": axis_counts,
        "counts_by_np_pathway": pw_counts,
        "counts_by_bio_kingdom": kd_counts,
        "counts_by_cv_fold": fold_counts,
        "rare_biological_edits": rare_counts,
        "metrics": {
            "mean_explained_tic_t2_t3": round(mean_t23_etic, 4),
            "mean_delta_spec_l1": round(mean_l1, 4),
            "min_delta_spec_l1_ax123": round(ax123_l1_min, 4),
            "sim_consensus_pass_rate": p1_rate,
            "canonical_idempotency_pct": canon_pct,
            "max_mass_conservation_err_da": round(max_dm_err, 7),
        },
        "verification_gates": {
            "gate1_zero_leakage": gate1,
            "gate2_transition_fold_purity": gate2,
            "gate3_canonical_idempotency_and_zero_id": gate3,
            "gate4_mass_conservation": gate4,
            "gate5_biochem_sanity": gate5,
            "gate6_spectral_integrity": gate6,
            "gate7_diversity_balance": gate7,
            "gate8_scale_25m": gate8,
        },
        "all_gates_passed": all_passed,
        "warnings": warnings_list,
    }

    AUDIT_JSON.write_text(json.dumps(report, indent=2))
    assert AUDIT_JSON.stat().st_size < 10240, f"Audit JSON too large: {AUDIT_JSON.stat().st_size}"

    # Build PERTURBMS_SCHEMA_PREVIEW.md (< 10 KB)
    def _san(v):
        if isinstance(v, bytes):
            return f"<bytes len={len(v)} hex={v[:6].hex()}...>"
        if isinstance(v, list):
            return ([_san(x) for x in v[:4]] + [f"...(+{len(v)-4})"]) if len(v) > 4 else [_san(x) for x in v]
        if isinstance(v, str) and len(v) > 55:
            return v[:52] + "..."
        return v

    lines = ["# PerturbMS-25M Schema & Sample Preview\n"]
    for tname, sample_p in [
        ("perturb_molecules", FINAL_DIR / "perturb_molecules" / "shard_0000.parquet"),
        ("perturb_spectra", FINAL_DIR / "perturb_spectra" / "shard_0000.parquet"),
        ("perturb_transitions_25m", FINAL_DIR / "perturb_transitions_25m" / "shard_0000.parquet"),
        ("isomer_arenas_class2", FINAL_DIR / "isomer_arenas_class2" / "shard_0000.parquet"),
    ]:
        if not sample_p.exists():
            continue
        df1 = pl.read_parquet(sample_p, n_rows=1)
        lines.append(f"## `{tname}`\n")
        lines.append("| Column | Polars Dtype |")
        lines.append("| :--- | :--- |")
        for c, dt in df1.schema.items():
            lines.append(f"| `{c}` | `{dt}` |")
        row = {k: _san(v) for k, v in df1.to_dicts()[0].items()}
        lines.append("\n```json\n" + json.dumps(row, indent=2) + "\n```\n")

    md_txt = "\n".join(lines)
    if len(md_txt.encode("utf-8")) > 9800:
        md_txt = md_txt[:9700] + "\n...\n"
    PREVIEW_MD.write_text(md_txt)

    print(json.dumps(report, indent=2))
    assert all_passed, f"AUDIT FAILED: {report['verification_gates']}"
    print(f"ALL 8 GATES PASSED! Wrote {AUDIT_JSON} ({AUDIT_JSON.stat().st_size} B) and {PREVIEW_MD} ({PREVIEW_MD.stat().st_size} B)")


if __name__ == "__main__":
    main()
