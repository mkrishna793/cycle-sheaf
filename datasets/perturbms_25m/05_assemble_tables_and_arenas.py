#!/usr/bin/env python3
"""Stage 5: Assemble final normalized relational Parquet tables in ./perturbms_25m/final/:
  1. perturb_molecules/ (sorted by exact_mass, 250k-row zstd shards, incl. EHT Fukui-/+, bond orders, has_ortho_ts)
  2. perturb_spectra/ (deduplicated unique spectra, 250k-row zstd shards)
  3. perturb_transitions_25m/ (100+ shards x 250,000 rows >= 25,000,000 transitions)
  4. isomer_arenas_class2/ (~250,000 hard same-formula regioisomer groups strictly intra-fold)
"""

from __future__ import annotations

import importlib
import logging
import multiprocessing
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import shutil
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
STAGING_DIR = BASE_DIR / "staging"
FINAL_DIR = BASE_DIR / "final"
LOG_DIR = BASE_DIR / "logs"

MOL_DIR = FINAL_DIR / "perturb_molecules"
SPEC_DIR = FINAL_DIR / "perturb_spectra"
TRANS_DIR = FINAL_DIR / "perturb_transitions_25m"
ARENA_DIR = FINAL_DIR / "isomer_arenas_class2"

for d in (MOL_DIR, SPEC_DIR, TRANS_DIR, ARENA_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
cp = importlib.import_module("00_common_perturb_physics")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "05_assemble_tables_and_arenas.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("assemble")

SHARD_SIZE = 250_000

MOL_FINAL_SCHEMA = pa.schema([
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
    ("eht_fukui_minus", pa.list_(pa.float16())),
    ("eht_fukui_plus", pa.list_(pa.float16())),
    ("eht_bond_orders", pa.list_(pa.float16())),
    ("has_ortho_ts", pa.bool_()),
])

SPEC_FINAL_SCHEMA = pa.schema([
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

ARENA_SCHEMA = pa.schema([
    ("arena_uid", pa.string()),
    ("anchor_ik14", pa.string()),
    ("anchor_spec_uid", pa.string()),
    ("formula", pa.string()),
    ("np_pathway", pa.string()),
    ("twin_ik14s", pa.list_(pa.string())),
    ("twin_tanimotos", pa.list_(pa.float32())),
    ("n_twins", pa.int16()),
    ("cv_fold", pa.int8()),
])


def _worker_eht_batch(pairs: List[Tuple[str, str]]) -> List[Tuple[bool, List[float], List[float], List[float], bool]]:
    out = []
    for ik, s in pairs:
        res = cp.canonicalize_smiles_exact(s)
        if res is None or res[2] != ik:
            out.append((False, [0.0], [0.0], [], False))
            continue
        mol = res[0]
        fm, fp, bo, ot = cp.compute_eht_descriptors(mol)
        out.append((True, fm, fp, bo, ot))
    return out


def _shard_writer(files: List[Path], out_dir: Path, schema: pa.Schema, extra_col_fn=None) -> int:
    for old in out_dir.glob("shard_*.parquet"):
        old.unlink()
    shard_idx = 0
    total = 0
    carry: pl.DataFrame | None = None
    for fp in files:
        if not fp.exists():
            continue
        df = pl.read_parquet(fp)
        if df.height == 0:
            continue
        if extra_col_fn is not None:
            df = extra_col_fn(df)
        if carry is not None and carry.height > 0:
            df = pl.concat([carry, df])
            carry = None
        off = 0
        while off + SHARD_SIZE <= df.height:
            ch = df.slice(off, SHARD_SIZE)
            pq.write_table(ch.to_arrow().cast(schema), out_dir / f"shard_{shard_idx:04d}.parquet", compression="zstd")
            total += ch.height
            shard_idx += 1
            off += SHARD_SIZE
        if off < df.height:
            carry = df.slice(off, df.height - off)
    if carry is not None and carry.height > 0:
        pq.write_table(carry.to_arrow().cast(schema), out_dir / f"shard_{shard_idx:04d}.parquet", compression="zstd")
        total += carry.height
        shard_idx += 1
    return total


def assemble_transitions() -> Tuple[Set[str], Set[str]]:
    log.info("Assembling perturb_transitions_25m/ from all 4 tiers...")
    t4_files = sorted(STAGING_DIR.glob("tier4_fold_*.parquet"))
    if (STAGING_DIR / "tier4_gems_iso.parquet").exists():
        t4_files.append(STAGING_DIR / "tier4_gems_iso.parquet")
    t_files = (
        sorted(STAGING_DIR.glob("tier1_*.parquet"))
        + sorted((STAGING_DIR / "tier2_parts").glob("trans_*.parquet"))
        + sorted((STAGING_DIR / "tier3_parts").glob("trans_*.parquet"))
        + t4_files
    )
    schema = pq.ParquetFile(t_files[0]).schema_arrow
    for old in TRANS_DIR.glob("shard_*.parquet"):
        old.unlink()

    used_iks: Set[str] = set()
    used_specs: Set[str] = set()
    shard_idx = 0
    total = 0
    carry: pl.DataFrame | None = None

    for fp in t_files:
        df = pl.read_parquet(fp)
        if df.height == 0:
            continue
        used_iks.update(df["ik14_src"].to_list())
        used_iks.update(df["ik14_dst"].to_list())
        used_specs.update(df["spec_uid_src"].to_list())
        used_specs.update(df["spec_uid_dst"].to_list())

        if carry is not None and carry.height > 0:
            df = pl.concat([carry, df])
            carry = None
        off = 0
        while off + SHARD_SIZE <= df.height:
            ch = df.slice(off, SHARD_SIZE)
            pq.write_table(ch.to_arrow().cast(schema), TRANS_DIR / f"shard_{shard_idx:04d}.parquet", compression="zstd")
            total += ch.height
            shard_idx += 1
            off += SHARD_SIZE
        if off < df.height:
            carry = df.slice(off, df.height - off)

    if carry is not None and carry.height > 0:
        pq.write_table(carry.to_arrow().cast(schema), TRANS_DIR / f"shard_{shard_idx:04d}.parquet", compression="zstd")
        total += carry.height
        shard_idx += 1

    log.info(f"DONE perturb_transitions_25m/: {shard_idx} shards, {total:,} transitions (used {len(used_iks):,} mols, {len(used_specs):,} specs).")
    return used_iks, used_specs


def assemble_molecules(used_iks: Set[str]) -> Dict[str, int]:
    log.info("Assembling perturb_molecules/ (base + new perturbed children, sorted by exact_mass, + EHT descriptors)...")
    mol_files = [STAGING_DIR / "base_molecules.parquet"]
    if (STAGING_DIR / "msn_frag_molecules.parquet").exists():
        mol_files.append(STAGING_DIR / "msn_frag_molecules.parquet")
    mol_files.extend(sorted((STAGING_DIR / "tier2_parts").glob("mols_*.parquet")))
    mol_files.extend(sorted((STAGING_DIR / "tier3_parts").glob("mols_*.parquet")))

    base_schema_pa = pq.ParquetFile(STAGING_DIR / "base_molecules.parquet").schema_arrow

    def _align_mol_df(df_in: pl.DataFrame) -> pl.DataFrame:
        return pl.from_arrow(df_in.select(base_schema_pa.names).to_arrow().cast(base_schema_pa))

    dfs: List[pl.DataFrame] = []
    for fp in mol_files:
        if not fp.exists():
            continue
        d = pl.read_parquet(fp)
        if d.height == 0:
            continue
        if fp.name == "base_molecules.parquet":
            keep_base = [
                bool(is_np or (ik in used_iks) or (not is_e180))
                for is_np, ik, is_e180 in zip(
                    d["is_natural_product"].to_list(),
                    d["metric_ik14"].to_list(),
                    d["is_e180_only"].to_list(),
                )
            ]
            d = d.filter(pl.Series(keep_base))
        if d.height > 0:
            dfs.append(_align_mol_df(d))
            if len(dfs) >= 512:
                dfs = [pl.concat(dfs)]

    full_df = (
        pl.concat(dfs)
        .sort(["is_perturbed_child", "metric_ik14"])
        .unique(subset=["metric_ik14"], keep="first")
        .sort("exact_mass")
    )
    del dfs
    log.info(f"Total unique molecules in perturb_molecules/: {full_df.height:,}. Computing EHT Fukui/bond-orders...")

    # Compute EHT descriptors & filter non-idempotent canonical outliers across workers
    for old in MOL_DIR.glob("shard_*.parquet"):
        old.unlink()
    n_workers = min(8, os.cpu_count() or 8)
    n_tot = full_df.height
    shard_idx = 0
    mol_fold_map: Dict[str, int] = {}
    dropped_iks: Set[str] = set()
    dropped_non_idem = 0
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        for off in range(0, n_tot, SHARD_SIZE):
            ch = full_df.slice(off, min(SHARD_SIZE, n_tot - off))
            iks_l = ch["metric_ik14"].to_list()
            smis_l = ch["canonical_smiles_2d"].to_list()
            pairs = list(zip(iks_l, smis_l))
            sub_chunks = [pairs[i : i + 2500] for i in range(0, len(pairs), 2500)]
            keep_l, fm_l, fp_l, bo_l, ot_l = [], [], [], [], []
            for res in ex.map(_worker_eht_batch, sub_chunks):
                for ok, fm, fp, bo, ot in res:
                    keep_l.append(ok)
                    fm_l.append(fm)
                    fp_l.append(fp)
                    bo_l.append(bo)
                    ot_l.append(ot)
            ch_eht = ch.with_columns([
                pl.Series("_canon_ok", keep_l, dtype=pl.Boolean),
                pl.Series("eht_fukui_minus", fm_l, dtype=pl.List(pl.Float32)),
                pl.Series("eht_fukui_plus", fp_l, dtype=pl.List(pl.Float32)),
                pl.Series("eht_bond_orders", bo_l, dtype=pl.List(pl.Float32)),
                pl.Series("has_ortho_ts", ot_l, dtype=pl.Boolean),
            ])
            dropped_non_idem += ch_eht.filter(~pl.col("_canon_ok")).height
            bad_ch = ch_eht.filter(~pl.col("_canon_ok"))["metric_ik14"].to_list()
            if bad_ch:
                dropped_iks.update(bad_ch)
            ch_eht = ch_eht.filter(pl.col("_canon_ok")).drop("_canon_ok")
            for ik_k, fl_v in zip(ch_eht["metric_ik14"].to_list(), ch_eht["cv_fold"].to_list()):
                mol_fold_map[ik_k] = int(fl_v)
            pq.write_table(ch_eht.to_arrow().cast(MOL_FINAL_SCHEMA), MOL_DIR / f"shard_{shard_idx:04d}.parquet", compression="zstd")
            log.info(f"  Wrote perturb_molecules/shard_{shard_idx:04d}.parquet ({ch_eht.height:,} rows)")
            shard_idx += 1
    if dropped_iks:
        # Remove any perturbed child whose root parent was dropped as a non-idempotent outlier
        for mf in sorted(MOL_DIR.glob("shard_*.parquet")):
            mdf = pl.read_parquet(mf)
            keep_m = [not (bool(ic) and bool(rp) and (rp in dropped_iks)) for ic, rp in zip(mdf["is_perturbed_child"].to_list(), mdf["root_parent_ik14"].to_list())]
            if not all(keep_m):
                for ik_rem in mdf.filter(~pl.Series(keep_m))["metric_ik14"].to_list():
                    mol_fold_map.pop(ik_rem, None)
                mdf = mdf.filter(pl.Series(keep_m))
                tmp_m = mf.with_suffix(".clean.tmp")
                pq.write_table(mdf.to_arrow().cast(MOL_FINAL_SCHEMA), tmp_m, compression="zstd")
                shutil.move(str(tmp_m), str(mf))
    log.info(f"DONE perturb_molecules/: {shard_idx} shards, {len(mol_fold_map):,} molecules (dropped {dropped_non_idem} non-idempotent outliers).")
    return mol_fold_map


def filter_transitions_purity(mol_fold_map: Dict[str, int]) -> None:
    """Enforce 100.0% fold purity and valid idempotent molecules across perturb_transitions_25m/."""
    t_files = sorted(TRANS_DIR.glob("shard_*.parquet"))
    if not t_files:
        return
    schema = pq.ParquetFile(t_files[0]).schema_arrow
    tmp_dir = FINAL_DIR / "_trans_clean_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    shard_idx = 0
    total = 0
    dropped = 0
    carry: pl.DataFrame | None = None
    for tf in t_files:
        df = pl.read_parquet(tf)
        keep_m = [
            (s in mol_fold_map) and (d in mol_fold_map) and (mol_fold_map[s] == mol_fold_map[d] == int(fld))
            for s, d, fld in zip(df["ik14_src"].to_list(), df["ik14_dst"].to_list(), df["cv_fold"].to_list())
        ]
        dropped += len(keep_m) - sum(1 for x in keep_m if x)
        df = df.filter(pl.Series(keep_m))
        if df.height == 0:
            continue
        if carry is not None and carry.height > 0:
            df = pl.concat([carry, df])
            carry = None
        off = 0
        while off + SHARD_SIZE <= df.height:
            ch = df.slice(off, SHARD_SIZE)
            pq.write_table(ch.to_arrow().cast(schema), tmp_dir / f"shard_{shard_idx:04d}.parquet", compression="zstd")
            total += ch.height
            shard_idx += 1
            off += SHARD_SIZE
        if off < df.height:
            carry = df.slice(off, df.height - off)
    if carry is not None and carry.height > 0:
        pq.write_table(carry.to_arrow().cast(schema), tmp_dir / f"shard_{shard_idx:04d}.parquet", compression="zstd")
        total += carry.height
        shard_idx += 1

    for old in TRANS_DIR.glob("shard_*.parquet"):
        old.unlink()
    for nf in sorted(tmp_dir.glob("shard_*.parquet")):
        shutil.move(str(nf), str(TRANS_DIR / nf.name))
    shutil.rmtree(tmp_dir, ignore_errors=True)
    log.info(f"Transition purity filter: kept {total:,} pure transitions across {shard_idx} shards (dropped {dropped} cross-fold/outlier rows).")


def assemble_spectra(used_specs: Set[str]):
    log.info("Assembling perturb_spectra/ (real + transport + multisim_dark, deduplicated)...")
    for old in SPEC_DIR.glob("shard_*.parquet"):
        old.unlink()

    shard_idx = 0
    total = 0
    seen_uids: Set[str] = set()
    carry: List[pl.DataFrame] = []
    carry_rows = 0

    def _flush_carry():
        nonlocal shard_idx, total, carry, carry_rows
        if not carry:
            return
        df_c = pl.concat(carry)
        carry = []
        carry_rows = 0
        off = 0
        while off + SHARD_SIZE <= df_c.height:
            ch = df_c.slice(off, SHARD_SIZE)
            pq.write_table(ch.to_arrow().cast(SPEC_FINAL_SCHEMA), SPEC_DIR / f"shard_{shard_idx:04d}.parquet", compression="zstd")
            total += ch.height
            shard_idx += 1
            off += SHARD_SIZE
        if off < df_c.height:
            rem = df_c.slice(off, df_c.height - off)
            carry = [rem]
            carry_rows = rem.height

    # 1. Real spectra pool (O(1) Python set filter + cast cleanly to SPEC_FINAL_SCHEMA)
    real_p = STAGING_DIR / "real_spectra_pool.parquet"
    if real_p.exists():
        pf = pq.ParquetFile(real_p)
        for batch in pf.iter_batches(batch_size=250_000):
            d = pl.from_arrow(batch)
            uids = d["spec_uid"].to_list()
            etics = d["explained_tic"].to_list()
            keep_mask = [((u in used_specs) or ((et or 0.0) >= 0.35)) and (u not in seen_uids) for u, et in zip(uids, etics)]
            for u, k in zip(uids, keep_mask):
                if k:
                    seen_uids.add(u)
            d = d.filter(pl.Series(keep_mask))
            if d.height == 0:
                continue
            n_rows = d.height
            mzs_col = d["peak_mz"].to_arrow()
            offsets = mzs_col.offsets
            tot_pks = int(offsets[-1].as_py()) if n_rows > 0 else 0
            tag_arr = pa.ListArray.from_arrays(offsets, pa.array(np.zeros(tot_pks, dtype=np.int8), type=pa.int8()))
            d = d.with_columns([
                pl.col("peak_mz").list.eval(pl.element().cast(pl.Float64)).alias("peak_mz"),
                pl.col("peak_intensity").list.eval(pl.element().cast(pl.Float32)).alias("peak_intensity"),
                pl.Series("peak_transport_tag", tag_arr),
                pl.lit(0, dtype=pl.UInt8).alias("iso_witness_flags"),
            ]).select(SPEC_FINAL_SCHEMA.names)
            d = pl.from_arrow(d.to_arrow().cast(SPEC_FINAL_SCHEMA))
            if d.height > 0:
                carry.append(d)
                carry_rows += d.height
                if carry_rows >= SHARD_SIZE:
                    _flush_carry()

    # 2. Generated Tier 1 MSn, Tier 2, Tier 3 spectra
    sp_files = []
    if (STAGING_DIR / "msn_frag_spectra.parquet").exists():
        sp_files.append(STAGING_DIR / "msn_frag_spectra.parquet")
    if (STAGING_DIR / "gems_iso_specs.parquet").exists():
        sp_files.append(STAGING_DIR / "gems_iso_specs.parquet")
    elif (STAGING_DIR / "tier4_gems_iso_specs.parquet").exists():
        sp_files.append(STAGING_DIR / "tier4_gems_iso_specs.parquet")
    sp_files.extend(sorted((STAGING_DIR / "tier2_parts").glob("specs_*.parquet")))
    sp_files.extend(sorted((STAGING_DIR / "tier3_parts").glob("specs_*.parquet")))

    for fp in sp_files:
        d = pl.read_parquet(fp)
        if d.height == 0:
            continue
        uids = d["spec_uid"].to_list()
        keep_mask = [(u in used_specs) and (u not in seen_uids) for u in uids]
        for u, k in zip(uids, keep_mask):
            if k:
                seen_uids.add(u)
        d = d.filter(pl.Series(keep_mask))
        if d.height == 0:
            continue
        d = pl.from_arrow(d.select(SPEC_FINAL_SCHEMA.names).to_arrow().cast(SPEC_FINAL_SCHEMA))
        if d.height > 0:
            carry.append(d)
            carry_rows += d.height
            if carry_rows >= SHARD_SIZE:
                _flush_carry()

    _flush_carry()
    if carry:
        df_rem = pl.concat(carry)
        pq.write_table(df_rem.to_arrow().cast(SPEC_FINAL_SCHEMA), SPEC_DIR / f"shard_{shard_idx:04d}.parquet", compression="zstd")
        total += df_rem.height
        shard_idx += 1

    log.info(f"DONE perturb_spectra/: {shard_idx} shards, {total:,} unique spectra.")


def build_isomer_arenas():
    """Build ~250,000 hard same-formula regioisomer groups strictly intra-fold for Rank-1 Iso-DiffAttn."""
    log.info("Building isomer_arenas_class2/ (~250,000 hard same-formula arenas strictly intra-fold)...")
    for old in ARENA_DIR.glob("shard_*.parquet"):
        old.unlink()

    mol_df = pl.scan_parquet(str(MOL_DIR / "shard_*.parquet")).select([
        "metric_ik14", "formula", "np_pathway", "cv_fold", "fp_4263_packed", "is_natural_product", "is_e180_only"
    ]).collect()
    sp_df = pl.scan_parquet(str(SPEC_DIR / "shard_*.parquet")).filter(
        pl.col("spec_tier").is_in(["real_exp", "real_msn", "transport_verified"])
    ).select(["spec_uid", "metric_ik14", "explained_tic"]).sort("explained_tic", descending=True).unique(subset=["metric_ik14"], keep="first").collect()

    spec_by_ik = dict(zip(sp_df["metric_ik14"].to_list(), sp_df["spec_uid"].to_list()))
    del sp_df

    # Index molecules by (cv_fold, formula)
    by_fold_fm: Dict[Tuple[int, str], List[Tuple[str, bytes, str]]] = defaultdict(list)
    anchors = []
    for r in mol_df.iter_rows(named=True):
        ik = r["metric_ik14"]
        if r["is_e180_only"]:
            continue
        by_fold_fm[(int(r["cv_fold"]), r["formula"])].append((ik, r["fp_4263_packed"], r["np_pathway"]))
        if r["is_natural_product"] and ik in spec_by_ik:
            anchors.append((ik, int(r["cv_fold"]), r["formula"], r["fp_4263_packed"], r["np_pathway"]))
    del mol_df

    arenas = []
    for idx, (ik, fld, fm, fp, pw) in enumerate(anchors):
        if len(arenas) >= 250_000:
            break
        pool = by_fold_fm.get((fld, fm), [])
        if len(pool) < 5:
            continue
        # Pick 12-24 hardest same-formula constitutional & Axis-1 twins (highest Tanimoto!)
        scored = []
        for tik, tfp, _ in pool[:250]:
            if tik == ik:
                continue
            scored.append((cp.tanimoto_packed_morgan2(fp, tfp), tik))
        if len(scored) < 4:
            continue
        scored.sort(reverse=True)
        chosen = scored[:24]
        arenas.append({
            "arena_uid": f"arena_{len(arenas):07d}",
            "anchor_ik14": ik,
            "anchor_spec_uid": spec_by_ik[ik],
            "formula": fm,
            "np_pathway": pw,
            "twin_ik14s": [x[1] for x in chosen],
            "twin_tanimotos": [float(x[0]) for x in chosen],
            "n_twins": len(chosen),
            "cv_fold": fld,
        })

    if arenas:
        tbl = pa.Table.from_pylist(arenas, schema=ARENA_SCHEMA)
        pq.write_table(tbl, ARENA_DIR / "shard_0000.parquet", compression="zstd")
    log.info(f"DONE isomer_arenas_class2/: {len(arenas):,} same-formula arenas.")


def main():
    t0 = time.time()
    used_iks, used_specs = assemble_transitions()
    mol_fold_map = assemble_molecules(used_iks)
    filter_transitions_purity(mol_fold_map)
    assemble_spectra(used_specs)
    build_isomer_arenas()
    log.info(f"DONE Stage 5 full assembly in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
