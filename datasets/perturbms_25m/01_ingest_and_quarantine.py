#!/usr/bin/env python3
"""Stage 1: Ingest local ChemBioMS-24M+ + new open sources (MSnLib, MassSpecGym, MIBiG 4.0,
PubChemLite, MassBank, CASMI 2016/2022), enforce Zero-Leakage Global Fold Quarantine (LOCKED_TEST),
build staging/base_molecules.parquet, staging/real_spectra_pool.parquet, staging/msn_cascades.parquet,
and build final/eval_5mirrors_locked/.
"""

from __future__ import annotations

import csv
import importlib
import json
import logging
import re
import sys
import tarfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from rdkit import Chem

csv.field_size_limit(min(sys.maxsize, 100_000_000))

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
RAW_DIR = BASE_DIR / "raw"
STAGING_DIR = BASE_DIR / "staging"
FINAL_DIR = BASE_DIR / "final"
EVAL_DIR = FINAL_DIR / "eval_5mirrors_locked"
LOG_DIR = BASE_DIR / "logs"

for d in (STAGING_DIR, EVAL_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPT_DIR))
cp = importlib.import_module("00_common_perturb_physics")

CHEMBIOMS_FINAL = Path("./data/chembioms_24m/final")
CHEMBIOMS_RAW = Path("./data/chembioms_24m/raw")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "01_ingest_and_quarantine.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("ingest_quarantine")


# ---------------------------------------------------------------------------
# Helpers: Parse MGF, MSP, CASMI, MIBiG
# ---------------------------------------------------------------------------
def _parse_ce_num(val) -> float:
    if val is None:
        return 30.0
    if isinstance(val, (int, float)):
        v = float(val)
        return v if np.isfinite(v) and v > 0 else 30.0
    s = str(val).strip()
    m = re.findall(r"[-+]?\d*\.?\d+", s)
    if not m:
        return 30.0
    vals = [float(x) for x in m if 1.0 <= float(x) <= 200.0]
    return float(np.mean(vals)) if vals else 30.0


def _norm_adduct(add_raw: str, ion_mode: int) -> str:
    a = (add_raw or "").strip()
    if a in cp.ADDUCT_SHIFTS:
        return a
    if a in ("[M+H]+", "M+H", "[M+H]1+"):
        return "[M+H]+"
    if a in ("[M-H]-", "M-H", "[M-H]1-"):
        return "[M-H]-"
    if a in ("[M+Na]+", "M+Na"):
        return "[M+Na]+"
    if a in ("[M+NH4]+", "M+NH4"):
        return "[M+NH4]+"
    if a in ("[M+K]+", "M+K"):
        return "[M+K]+"
    if a in ("[M-H2O+H]+", "[M+H-H2O]+"):
        return "[M-H2O+H]+"
    if a in ("[M+HCOO]-", "[M+CH2O2-H]-", "[M+FA-H]-"):
        return "[M+CH2O2-H]-"
    if a in ("[M+Cl]-",):
        return "[M+Cl]-"
    return "[M+H]+" if ion_mode > 0 else "[M-H]-"


def _worker_canonicalize_smiles(smis: List[str]) -> Dict[str, Tuple[str, str, List[int], float, str, str, List[str], bytes]]:
    """Canonicalize raw SMILES -> (ik14, csmi, counts[10], mass, formula, scaf_ik14, brics_blocks, fp_4263_packed)."""
    from rdkit.Chem import BRICS
    out: Dict[str, Tuple[str, str, List[int], float, str, str, List[str], bytes]] = {}
    for s in smis:
        res = cp.canonicalize_smiles_exact(s)
        if res is None:
            continue
        mol, csmi, ik14, cnts, mass, form = res
        scaf = cp.get_murcko_scaffold_ik14(mol, ik14)
        try:
            brics = sorted(BRICS.BRICSDecompose(mol, minFragmentSize=1, singlePass=True))
        except Exception:
            brics = []
        fp_packed = cp.pack_fp_4263(mol)
        out[s] = (ik14, csmi, cnts.tolist(), mass, form, scaf, brics, fp_packed)
    return out


def _batch_canonicalize(unique_smis: List[str], n_workers: int = 8) -> Dict[str, Tuple[str, str, List[int], float, str, str, List[str], bytes]]:
    if not unique_smis:
        return {}
    out = {}
    chunks = [unique_smis[i : i + 2500] for i in range(0, len(unique_smis), 2500)]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_worker_canonicalize_smiles, chunks):
            out.update(res)
    return out


def _parse_casmi_files() -> Tuple[List[dict], Set[str]]:
    """Extract ground-truth CASMI 2016/2022 benchmark molecules & spectra for LOCKED_TEST + Mirror 5.
    Explicitly excludes retrieval decoy folders (candidates/, candidates_pc/)."""
    cdir = RAW_DIR / "casmi"
    records: List[dict] = []
    raw_smis: Set[str] = set()

    # Load CASMI 2022 .msp spectra and CASMI 2016 spectra/*.txt
    spec_by_stem: Dict[str, Tuple[List[float], List[float], float]] = {}
    for msp_p in cdir.rglob("*.msp"):
        try:
            mzs, ints = [], []
            pmz_v = 0.0
            with open(msp_p, "rt", encoding="utf-8", errors="replace") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    if s.upper().startswith("PRECURSORMZ:"):
                        try:
                            pmz_v = float(s.split(":", 1)[1].strip())
                        except Exception:
                            pass
                    elif s[0].isdigit():
                        parts = s.split()
                        if len(parts) >= 2:
                            mzs.append(float(parts[0]))
                            ints.append(float(parts[1]))
            if mzs:
                spec_by_stem[msp_p.stem] = (mzs, ints, pmz_v)
        except Exception:
            continue

    c16_spec_dir = cdir / "casmi_2016" / "casmi_2016" / "spectra"
    if c16_spec_dir.exists():
        for txt_p in c16_spec_dir.glob("*.txt"):
            try:
                mzs, ints = [], []
                with open(txt_p, "rt", encoding="utf-8", errors="replace") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 2:
                            mzs.append(float(parts[0]))
                            ints.append(float(parts[1]))
                if mzs:
                    spec_by_stem[txt_p.stem] = (mzs, ints, 0.0)
            except Exception:
                continue

    gt_csvs = [
        ("casmi2016", cdir / "solutions_casmi2016_cat2and3.csv"),
        ("casmi2016", cdir / "casmi_2016" / "casmi_2016" / "challenge_solutions.csv"),
        ("casmi2016", cdir / "casmi_2016" / "casmi_2016" / "training.csv"),
        ("casmi2022", cdir / "casmi_2022" / "casmi_2022" / "all_meta_results.csv"),
    ]
    for src_tag, csv_p in gt_csvs:
        if not csv_p.exists():
            continue
        try:
            with open(csv_p, "rt", encoding="utf-8", errors="replace") as f:
                first_l = f.readline()
            skip = 1 if "DO NOT SHARE" in first_l else 0
            df = pl.read_csv(csv_p, separator=",", skip_rows=skip, ignore_errors=True, truncate_ragged_lines=True)
            cols = {c.lower(): c for c in df.columns}
            smi_c = cols.get("smiles") or cols.get("canonical_smiles")
            if not smi_c:
                continue
            name_c = cols.get("file") or cols.get("challengename")
            add_c = cols.get("adduct")
            ion_c = cols.get("ion_mode")
            pmz_c = cols.get("precursor_mz") or cols.get("precursor m/z (da)")
            for idx, r in enumerate(df.iter_rows(named=True)):
                smi = str(r.get(smi_c) or "").strip()
                if not smi:
                    continue
                raw_smis.add(smi)
                stem = str(r.get(name_c) or "").strip() if name_c else ""
                mzs, ints, msp_pmz = spec_by_stem.get(stem, ([], [], 0.0))
                ion_s = str(r.get(ion_c) or "").lower() if ion_c else ""
                add_s = str(r.get(add_c) or "").strip() if add_c else ("[M-H]-" if "neg" in ion_s else "[M+H]+")
                pmz_val = float(r.get(pmz_c) or msp_pmz or 0.0) if pmz_c else msp_pmz
                records.append({
                    "casmi_id": f"{src_tag}_{stem or csv_p.stem}_{idx}",
                    "smiles": smi,
                    "adduct": add_s or "[M+H]+",
                    "precursor_mz": pmz_val,
                    "ce_ev": 30.0,
                    "mzs": mzs,
                    "ints": ints,
                    "source": src_tag,
                })
        except Exception:
            continue

    log.info(f"Parsed ground-truth CASMI 2016/2022: {len(records):,} records, {len(raw_smis):,} unique SMILES.")
    return records, raw_smis


def _parse_mibig_compounds() -> List[Tuple[str, str, str]]:
    """Return list of (smiles, np_pathway, kingdom) from MIBiG 4.0."""
    mpath = RAW_DIR / "mibig" / "mibig_json_4.0.tar.gz"
    if not mpath.exists():
        log.warning("MIBiG 4.0 tarball missing; skipping.")
        return []
    out: List[Tuple[str, str, str]] = []
    with tarfile.open(mpath, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.name.endswith(".json"):
                continue
            try:
                obj = json.loads(tf.extractfile(member).read())
            except Exception:
                continue
            classes = (obj.get("biosynthesis") or {}).get("classes") or []
            raw_cls = classes[0].get("class", "") if classes else ""
            pw = cp.normalize_np_pathway(raw_cls)
            tax_name = str(((obj.get("taxonomy") or {}).get("name")) or "").lower()
            kd = "Fungi" if any(x in tax_name for x in ("asperg", "penicill", "fusar", "trichod", "fung")) else "Bacteria"
            for comp in obj.get("compounds") or []:
                smi = comp.get("structure") or ""
                if smi:
                    out.append((smi, pw, kd))
    log.info(f"Parsed MIBiG 4.0: {len(out):,} microbial BGC compounds.")
    return out


def _parse_pubchemlite() -> List[Tuple[str, str]]:
    pcl = RAW_DIR / "pubchemlite" / "PubChemLite_CCSbase_20250430.csv"
    if not pcl.exists():
        log.warning("PubChemLite CSV missing; skipping.")
        return []
    out: List[Tuple[str, str]] = []
    with open(pcl, "rt", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        fnames = reader.fieldnames or []
        smi_c = next((c for c in fnames if c.lower() in ("smiles", "canonical_smiles", "isomeric_smiles")), None)
        if not smi_c:
            return []
        bio_c = next((c for c in fnames if "biopath" in c.lower() or "agro" in c.lower() or "nat" in c.lower()), None)
        for row in reader:
            s = (row.get(smi_c) or "").strip()
            if s:
                out.append((s, (row.get(bio_c) or "") if bio_c else ""))
    log.info(f"Parsed PubChemLite: {len(out):,} molecules.")
    return out


def _parse_massbank_msp() -> List[dict]:
    mb_p = RAW_DIR / "massbank" / "MassBank_RIKENformat.msp"
    if not mb_p.exists():
        log.warning("MassBank MSP missing; skipping.")
        return []
    recs: List[dict] = []
    cur: dict = {"mzs": [], "ints": []}
    with open(mb_p, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                if cur.get("smiles") and len(cur["mzs"]) >= 3:
                    recs.append(cur)
                cur = {"mzs": [], "ints": []}
                continue
            if ":" in s and not s[0].isdigit():
                k, v = s.split(":", 1)
                ku = k.strip().upper()
                v = v.strip()
                if ku == "SMILES":
                    cur["smiles"] = v
                elif ku == "PRECURSORMZ":
                    try:
                        cur["precursor_mz"] = float(v)
                    except Exception:
                        pass
                elif ku == "PRECURSORTYPE":
                    cur["adduct"] = v
                elif ku == "IONMODE":
                    cur["ion_mode"] = -1 if "neg" in v.lower() else 1
                elif ku == "INSTRUMENTTYPE":
                    cur["instrument_type"] = v
                elif ku == "COLLISIONENERGY":
                    cur["ce_ev"] = _parse_ce_num(v)
                elif ku == "COMMENT":
                    if "CE=" in v:
                        cur["ce_ev"] = _parse_ce_num(v.split("CE=", 1)[1].split(";")[0])
                    cur["comment"] = v
            elif s[0].isdigit():
                parts = s.split()
                if len(parts) >= 2:
                    try:
                        cur["mzs"].append(float(parts[0]))
                        cur["ints"].append(float(parts[1]))
                    except Exception:
                        pass
    if cur.get("smiles") and len(cur["mzs"]) >= 3:
        recs.append(cur)
    log.info(f"Parsed MassBank: {len(recs):,} open spectra.")
    return recs


def _parse_msnlib_mgf_cascades() -> Tuple[List[dict], List[dict]]:
    """Parse MSnLib *_msn.mgf files into MS2 spectra + MS2->MS3 multistage cascade pairs."""
    ldir = RAW_DIR / "msnlib"
    mgfs = sorted(ldir.glob("*_msn.mgf"))
    ms2_specs: List[dict] = []
    cascades: List[dict] = []
    for mp in mgfs:
        # Track entries by (inchikey/smiles, root_precursor_mz, ms_level)
        by_mol_prec = defaultdict(list)
        cur: dict = {"mzs": [], "ints": []}
        with open(mp, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if s == "BEGIN IONS":
                    cur = {"mzs": [], "ints": [], "lib_file": mp.name}
                elif s == "END IONS":
                    if cur.get("smiles") and len(cur["mzs"]) >= 3:
                        lvl = int(cur.get("ms_level", 2))
                        if lvl == 2:
                            ms2_specs.append(cur)
                        key = (cur["smiles"], cur.get("adduct", "[M+H]+"))
                        by_mol_prec[key].append(cur)
                    cur = {"mzs": [], "ints": []}
                elif "=" in s:
                    k, v = s.split("=", 1)
                    ku = k.strip().upper()
                    v = v.strip()
                    if ku == "SMILES":
                        cur["smiles"] = v
                    elif ku == "MSLEVEL":
                        try:
                            cur["ms_level"] = int(float(v))
                        except Exception:
                            cur["ms_level"] = 2
                    elif ku == "PEPMASS":
                        cur.setdefault("precursor_mz", float(v.split()[0]))
                    elif ku == "PRECURSOR_MZ":
                        cur["precursor_mz"] = float(v.split()[0])
                    elif ku == "MSN_PRECURSOR_MZS":
                        vals = re.findall(r"[-+]?\d*\.?\d+", v)
                        if vals:
                            cur["msn_last_prec_mz"] = float(vals[-1])
                            cur["msn_root_prec_mz"] = float(vals[0])
                    elif ku in ("ADDUCT", "PRECURSOR_TYPE"):
                        cur["adduct"] = v
                    elif ku == "CHARGE":
                        cur["ion_mode"] = -1 if "-" in v else 1
                    elif ku in ("COLLISION_ENERGY", "CE"):
                        cur["ce_ev"] = _parse_ce_num(v)
                    elif ku in ("SPECTRUMID", "FEATURE_ID", "TITLE", "SCANS"):
                        cur["spec_id"] = v
                elif s and s[0].isdigit():
                    parts = s.split()
                    if len(parts) >= 2:
                        try:
                            cur["mzs"].append(float(parts[0]))
                            cur["ints"].append(float(parts[1]))
                        except Exception:
                            pass
        # Pair MS2 -> MS3 where MS3 isolated precursor (MSn_precursor_mzs[-1]) matches a peak in MS2!
        for (smi, add), items in by_mol_prec.items():
            ms2s = [x for x in items if int(x.get("ms_level", 2)) == 2]
            ms3s = [x for x in items if int(x.get("ms_level", 2)) >= 3]
            if not ms2s or not ms3s:
                continue
            for sp3 in ms3s:
                pmz3 = float(sp3.get("msn_last_prec_mz") or sp3.get("precursor_mz") or 0.0)
                if pmz3 <= 20.0:
                    continue
                sp3["precursor_mz"] = pmz3
                for sp2 in ms2s:
                    m2_arr = np.asarray(sp2["mzs"], dtype=np.float64)
                    if len(m2_arr) > 0 and np.min(np.abs(m2_arr - pmz3)) <= max(0.02, pmz3 * 30e-6):
                        cascades.append({"smiles": smi, "adduct": add, "ms2": sp2, "ms3": sp3})
                        break
    log.info(f"Parsed MSnLib MGFs ({len(mgfs)} files): {len(ms2_specs):,} MS2 spectra, {len(cascades):,} MS2->MS3 cascades.")
    return ms2_specs, cascades


# ---------------------------------------------------------------------------
# NPClassifier Inference on Unlabeled Packed FPs
# ---------------------------------------------------------------------------
def _predict_np_pathways_batch(packed_fps: List[bytes]) -> List[str]:
    ckpt_p = STAGING_DIR / "npclassifier_7pw.pt"
    if not ckpt_p.exists() or not packed_fps:
        return ["Shikimates and Phenylpropanoids"] * len(packed_fps)
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    pathways = ck["pathways"]
    model = nn.Sequential(nn.Linear(4263, 256), nn.ReLU(), nn.Dropout(0.15), nn.Linear(256, 7))
    model.load_state_dict(ck["state_dict"])
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = model.to(dev).eval()
    out: List[str] = []
    bs = 4096
    with torch.no_grad():
        for i in range(0, len(packed_fps), bs):
            chunk = packed_fps[i : i + bs]
            arr = np.frombuffer(b"".join(chunk), dtype=np.uint8).reshape(len(chunk), 533)
            bits = np.unpackbits(arr, axis=1, bitorder="little")[:, :4263].astype(np.float32)
            logits = model(torch.from_numpy(bits).to(dev))
            preds = logits.argmax(dim=-1).cpu().tolist()
            out.extend(pathways[p] for p in preds)
    return out


# ---------------------------------------------------------------------------
# Clean Spectrum Helper + Rooted TIC Computation
# ---------------------------------------------------------------------------
def _worker_ext_tic(items: List[Tuple[str, np.ndarray, np.ndarray, bool]]) -> List[float]:
    out_t = []
    for csmi, mzs, ints, is_p in items:
        lc = cp._build_light_topo_complex_cached(csmi)
        if lc is not None:
            rh, _, _, _, _ = cp._fast_rooted_hit_mask_100pct(lc, mzs, ints, is_p, ppm_tol=15.0)
            out_t.append(float(ints[rh].sum() / (float(ints.sum()) + 1e-9)))
        else:
            out_t.append(0.0)
    return out_t


def _clean_peak_arrays(mzs_in, ints_in, prec_mz: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    mzs = np.asarray(mzs_in, dtype=np.float64)
    ints = np.asarray(ints_in, dtype=np.float32)
    if len(mzs) != len(ints) or len(mzs) < 3:
        return None
    valid = np.isfinite(mzs) & np.isfinite(ints) & (mzs >= 20.0) & (mzs <= prec_mz + 2.0) & (ints > 0.0)
    mzs, ints = mzs[valid], ints[valid]
    if len(mzs) < 3:
        return None
    mx = float(ints.max())
    if mx <= 1e-12:
        return None
    ints = (ints / mx).astype(np.float32)
    keep = ints >= 0.002
    mzs, ints = mzs[keep], ints[keep]
    if len(mzs) < 3:
        return None
    if len(mzs) > 96:
        idx = np.argpartition(ints, -96)[-96:]
        mzs, ints = mzs[idx], ints[idx]
    ord_i = np.argsort(mzs)
    mzs, ints = mzs[ord_i], ints[ord_i]
    ints = (ints / float(ints.max())).astype(np.float32)
    return mzs, ints


def main():
    # -----------------------------------------------------------------------
    # 1. Build LOCKED_TEST_IK14 & LOCKED_TEST_SCAFFOLDS (Invariant 3)
    # -----------------------------------------------------------------------
    locked_p = STAGING_DIR / "locked_holdout.parquet"
    casmi_recs, casmi_raw_smis = _parse_casmi_files()
    msg_tsv = RAW_DIR / "massspecgym" / "MassSpecGym.tsv"
    msg_test_smis: Set[str] = set()
    msg_test_iks_raw: Set[str] = set()
    if msg_tsv.exists():
        msg_meta_df = pl.read_csv(msg_tsv, separator="\t", columns=["smiles", "inchikey", "fold"], ignore_errors=True)
        msg_test_df = msg_meta_df.filter(pl.col("fold") == "test")
        msg_test_smis = set(x for x in msg_test_df["smiles"].to_list() if x)
        msg_test_iks_raw = set(str(x)[:14] for x in msg_test_df["inchikey"].to_list() if x)
        log.info(f"MassSpecGym test split: {len(msg_test_df):,} spectra, {len(msg_test_smis):,} unique SMILES.")

    if not locked_p.exists():
        log.info("Constructing immutable LOCKED_TEST_IK14 & LOCKED_TEST_SCAFFOLDS...")
        locked_ik_src: Dict[str, str] = {}
        locked_scaf_src: Dict[str, str] = {}

        # (a) ChemBioMS-24M+ cv_fold == 4 + eval_benchmarks
        mm_f4 = (
            pl.scan_parquet(str(CHEMBIOMS_FINAL / "molecules_master" / "shard_*.parquet"))
            .filter(pl.col("cv_fold") == 4)
            .select(["metric_ik14", "murcko_scaffold_ik14"])
            .collect()
        )
        for ik, sc in zip(mm_f4["metric_ik14"].to_list(), mm_f4["murcko_scaffold_ik14"].to_list()):
            locked_ik_src[ik] = "chembioms_fold4"
            locked_scaf_src[sc] = "chembioms_fold4"

        for ep in sorted((CHEMBIOMS_FINAL / "eval_benchmarks").glob("*.parquet")):
            edf = pl.read_parquet(ep, columns=["metric_ik14", "murcko_scaffold_ik14"])
            for ik, sc in zip(edf["metric_ik14"].to_list(), edf["murcko_scaffold_ik14"].to_list()):
                locked_ik_src.setdefault(ik, ep.stem)
                locked_scaf_src.setdefault(sc, ep.stem)

        # (b) + (c) Canonicalize MassSpecGym test + CASMI 2016/2022 under rdkit==2026.03.3
        to_canon = sorted(msg_test_smis | casmi_raw_smis)
        canon_map = _batch_canonicalize(to_canon)
        for s in msg_test_smis:
            if s in canon_map:
                ik14, _, _, _, _, scaf, _, _ = canon_map[s]
                locked_ik_src[ik14] = "massspecgym_test"
                locked_scaf_src[scaf] = "massspecgym_test"
        for ikr in msg_test_iks_raw:
            locked_ik_src.setdefault(ikr, "massspecgym_test_rawik")
        for s in casmi_raw_smis:
            if s in canon_map:
                ik14, _, _, _, _, scaf, _, _ = canon_map[s]
                locked_ik_src[ik14] = "casmi_ext"
                locked_scaf_src[scaf] = "casmi_ext"

        # Propagate: ANY ChemBioMS-24M+ molecule sharing a locked scaffold or ik14 gets locked too
        mm_all_folds = (
            pl.scan_parquet(str(CHEMBIOMS_FINAL / "molecules_master" / "shard_*.parquet"))
            .select(["metric_ik14", "murcko_scaffold_ik14"])
            .collect()
        )
        for ik, sc in zip(mm_all_folds["metric_ik14"].to_list(), mm_all_folds["murcko_scaffold_ik14"].to_list()):
            if ik in locked_ik_src or sc in locked_scaf_src:
                locked_ik_src.setdefault(ik, "scaffold_quarantine")
                locked_scaf_src.setdefault(sc, "scaffold_quarantine")

        lock_rows = [{"kind": "ik14", "value": k, "source": v} for k, v in locked_ik_src.items()] + [
            {"kind": "scaf", "value": k, "source": v} for k, v in locked_scaf_src.items()
        ]
        pl.DataFrame(lock_rows).write_parquet(locked_p, compression="zstd")
        log.info(f"Saved {locked_p}: {len(locked_ik_src):,} locked IK14s, {len(locked_scaf_src):,} locked scaffolds.")

    lock_df = pl.read_parquet(locked_p)
    locked_iks = set(lock_df.filter(pl.col("kind") == "ik14")["value"].to_list())
    locked_scafs = set(lock_df.filter(pl.col("kind") == "scaf")["value"].to_list())

    def assign_fold(ik14: str, scaf_ik14: str) -> int:
        if ik14 in locked_iks or scaf_ik14 in locked_scafs:
            return 4
        return cp.deterministic_fold_chembioms(scaf_ik14)

    # -----------------------------------------------------------------------
    # 2. Build Base Molecules Table (staging/base_molecules.parquet)
    # -----------------------------------------------------------------------
    base_mol_p = STAGING_DIR / "base_molecules.parquet"
    if not base_mol_p.exists():
        log.info("Building staging/base_molecules.parquet reusing ChemBioMS-24M+ + new open sources...")
        # Load existing ChemBioMS-24M+ molecules_master in lightweight columns
        mm = (
            pl.scan_parquet(str(CHEMBIOMS_FINAL / "molecules_master" / "shard_*.parquet"))
            .select([
                "metric_ik14", "canonical_smiles_2d", "exact_mass", "formula", "atom_counts",
                "rdbe", "murcko_scaffold_ik14", "brics_fragments",
                "fp_morgan_r2_2048", "fp_rdkit_2048", "fp_maccs_167",
                "source_flags", "is_natural_product", "is_synthetic_only",
                "bio_kingdoms", "np_pathway",
            ])
            .collect()
        )
        # Convert packed 256+256+21 fps -> single 533-byte fp_4263_packed!
        iks = mm["metric_ik14"].to_list()
        csmis = mm["canonical_smiles_2d"].to_list()
        masses = mm["exact_mass"].to_list()
        forms = mm["formula"].to_list()
        acnts = mm["atom_counts"].to_list()
        rdbes = mm["rdbe"].to_list()
        scafs = mm["murcko_scaffold_ik14"].to_list()
        brics_l = mm["brics_fragments"].to_list()
        sflags = mm["source_flags"].to_list()
        is_nps = mm["is_natural_product"].to_list()
        kds_l = mm["bio_kingdoms"].to_list()
        pws_l = mm["np_pathway"].to_list()

        m2_l = mm["fp_morgan_r2_2048"].to_list()
        rd_l = mm["fp_rdkit_2048"].to_list()
        mc_l = mm["fp_maccs_167"].to_list()
        del mm

        mol_dict: Dict[str, dict] = {}
        need_pw_iks: List[str] = []
        need_pw_fps: List[bytes] = []

        for idx in range(len(iks)):
            ik = iks[idx]
            # Pack 4263 bits cleanly into 533 bytes (exact match to cp.pack_fp_4263!)
            b_m2 = np.unpackbits(np.frombuffer(m2_l[idx], dtype=np.uint8), bitorder="little")[:2048]
            b_rd = np.unpackbits(np.frombuffer(rd_l[idx], dtype=np.uint8), bitorder="little")[:2048]
            b_mc = np.unpackbits(np.frombuffer(mc_l[idx], dtype=np.uint8), bitorder="little")[:167]
            fp533 = np.packbits(np.concatenate([b_m2, b_rd, b_mc]), bitorder="little").tobytes()

            sf = int(sflags[idx])
            is_np = bool(is_nps[idx])
            # Invariant 4: is_e180_only = ONLY from train_e180 (or synthetic without NP/train_np)
            is_e180_only = bool((sf & (1 << 1)) > 0 and (not is_np) and ((sf & (1 << 0)) == 0))
            raw_pw = pws_l[idx] or ""
            pw = raw_pw if raw_pw in cp.NP_PATHWAYS else ""
            if not pw:
                # Check direct LIPID MAPS / ChEBI mapping first
                if raw_pw in cp._DIRECT_PW_MAP:
                    pw = cp._DIRECT_PW_MAP[raw_pw]
                else:
                    need_pw_iks.append(ik)
                    need_pw_fps.append(fp533)

            kds = cp.normalize_kingdoms(kds_l[idx])
            fld = assign_fold(ik, scafs[idx])
            mol_dict[ik] = {
                "metric_ik14": ik,
                "canonical_smiles_2d": csmis[idx],
                "exact_mass": float(masses[idx]),
                "formula": forms[idx],
                "atom_counts": acnts[idx],
                "rdbe": float(rdbes[idx]),
                "murcko_scaffold_ik14": scafs[idx],
                "brics_blocks": brics_l[idx],
                "np_pathway": pw,
                "bio_kingdoms": kds,
                "is_natural_product": is_np,
                "is_e180_only": is_e180_only,
                "is_perturbed_child": False,
                "root_parent_ik14": ik,
                "cv_fold": fld,
                "fp_4263_packed": fp533,
            }

        del m2_l, rd_l, mc_l, iks, csmis, masses, forms, acnts, rdbes, scafs, brics_l, sflags, is_nps, kds_l, pws_l
        log.info(f"Loaded {len(mol_dict):,} ChemBioMS-24M+ molecules. Classifying {len(need_pw_iks):,} unlabeled pathways...")
        pred_pws = _predict_np_pathways_batch(need_pw_fps)
        for ik, ppw in zip(need_pw_iks, pred_pws):
            mol_dict[ik]["np_pathway"] = ppw
        del need_pw_iks, need_pw_fps, pred_pws

        # Collect ALL new molecules from MIBiG, PubChemLite, MassSpecGym, MSnLib, MassBank, CASMI
        extra_meta: List[Tuple[str, bool, str, str]] = []  # (raw_smiles, is_np, raw_pw, kingdom)
        for smi, pw, kd in _parse_mibig_compounds():
            extra_meta.append((smi, True, pw, kd))
        for smi, bio_tag in _parse_pubchemlite():
            extra_meta.append((smi, True, "", ""))

        if msg_tsv.exists():
            mdf = pl.read_csv(msg_tsv, separator="\t", columns=["smiles"], ignore_errors=True)
            for s in set(mdf["smiles"].to_list()):
                if s:
                    extra_meta.append((s, True, "", ""))

        msn_parq = RAW_DIR / "msnlib" / "msnlib_ms2.parquet"
        if msn_parq.exists():
            ndf = pl.read_parquet(msn_parq, columns=["smiles"])
            for s in set(ndf["smiles"].to_list()):
                if s:
                    extra_meta.append((s, True, "", ""))

        mb_recs = _parse_massbank_msp()
        for r in mb_recs:
            extra_meta.append((r["smiles"], True, "", ""))

        msn_mgf_specs, msn_cascades = _parse_msnlib_mgf_cascades()
        for r in msn_mgf_specs:
            extra_meta.append((r["smiles"], True, "", ""))
        for r in casmi_recs:
            extra_meta.append((r["smiles"], True, "", ""))

        uniq_extra_smis = list({x[0] for x in extra_meta})
        log.info(f"Canonicalizing {len(uniq_extra_smis):,} unique SMILES from new open sources...")
        c_extra = _batch_canonicalize(uniq_extra_smis)

        new_need_pw_iks: List[str] = []
        new_need_pw_fps: List[bytes] = []
        for raw_s, is_np_src, raw_pw, kd in extra_meta:
            c = c_extra.get(raw_s)
            if c is None:
                continue
            ik14, csmi, cnts, mass, form, scaf, brics, fp533 = c
            if ik14 in mol_dict:
                # Biological source clears is_e180_only!
                if is_np_src:
                    mol_dict[ik14]["is_e180_only"] = False
                    mol_dict[ik14]["is_natural_product"] = True
                if kd:
                    kset = set(mol_dict[ik14]["bio_kingdoms"]) | set(cp.normalize_kingdoms([kd]))
                    mol_dict[ik14]["bio_kingdoms"] = sorted(kset)
                continue
            c_arr = np.asarray(cnts, dtype=np.int16)
            rdbe = float(c_arr[0] - (c_arr[1] + c_arr[6] + c_arr[7] + c_arr[8] + c_arr[9]) / 2.0 + (c_arr[2] + c_arr[4]) / 2.0 + 1.0)
            pw = raw_pw if raw_pw in cp.NP_PATHWAYS else ""
            if not pw:
                new_need_pw_iks.append(ik14)
                new_need_pw_fps.append(fp533)
            mol_dict[ik14] = {
                "metric_ik14": ik14,
                "canonical_smiles_2d": csmi,
                "exact_mass": float(mass),
                "formula": form,
                "atom_counts": cnts,
                "rdbe": rdbe,
                "murcko_scaffold_ik14": scaf,
                "brics_blocks": brics,
                "np_pathway": pw,
                "bio_kingdoms": cp.normalize_kingdoms([kd]) if kd else [],
                "is_natural_product": is_np_src,
                "is_e180_only": False,
                "is_perturbed_child": False,
                "root_parent_ik14": ik14,
                "cv_fold": assign_fold(ik14, scaf),
                "fp_4263_packed": fp533,
            }

        if new_need_pw_iks:
            preds_new = _predict_np_pathways_batch(new_need_pw_fps)
            for ik, ppw in zip(new_need_pw_iks, preds_new):
                mol_dict[ik]["np_pathway"] = ppw

        log.info(f"Writing {len(mol_dict):,} base molecules to {base_mol_p}...")
        base_schema = pa.schema([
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
        ])
        all_rows = sorted(mol_dict.values(), key=lambda x: x["exact_mass"])
        pq.write_table(pa.Table.from_pylist(all_rows, schema=base_schema), base_mol_p, compression="zstd")
        log.info(f"DONE base_molecules.parquet: {len(all_rows):,} unique molecules.")
    else:
        mb_recs = _parse_massbank_msp()
        msn_mgf_specs, msn_cascades = _parse_msnlib_mgf_cascades()

    # Load fast ik14 -> (csmi, mass, cv_fold, is_e180_only) map
    bm_df = pl.read_parquet(base_mol_p, columns=["metric_ik14", "canonical_smiles_2d", "exact_mass", "cv_fold", "is_e180_only", "np_pathway"])
    ik_info = {
        r["metric_ik14"]: (r["canonical_smiles_2d"], float(r["exact_mass"]), int(r["cv_fold"]), bool(r["is_e180_only"]))
        for r in bm_df.iter_rows(named=True)
    }
    del bm_df

    # -----------------------------------------------------------------------
    # 3. Build staging/real_spectra_pool.parquet + MSnLib cascades + 5 Mirrors
    # -----------------------------------------------------------------------
    real_sp_p = STAGING_DIR / "real_spectra_pool.parquet"
    casc_p = STAGING_DIR / "msn_cascades.parquet"
    SPEC_SCHEMA = pa.schema([
        ("spec_uid", pa.string()),
        ("metric_ik14", pa.string()),
        ("spec_tier", pa.string()),
        ("ingest_lib", pa.string()),
        ("adduct", pa.string()),
        ("ionization_mode", pa.int8()),
        ("ce_ev", pa.float32()),
        ("precursor_mz", pa.float64()),
        ("neutral_mass", pa.float64()),
        ("base_peak_intensity", pa.float32()),
        ("peak_mz", pa.list_(pa.float64())),
        ("peak_intensity", pa.list_(pa.float32())),
        ("explained_tic", pa.float32()),
        ("cv_fold", pa.int8()),
    ])

    if not real_sp_p.exists():
        log.info("Building staging/real_spectra_pool.parquet from ChemBioMS-24M+ + MassSpecGym + MSnLib + MassBank...")
        writer = pq.ParquetWriter(real_sp_p, SPEC_SCHEMA, compression="zstd")
        total_sp = 0

        # 3A. Reuse ChemBioMS-24M+ spectra_exp_physics (2.34M spectra) with updated locked cv_fold!
        for sp_file in sorted((CHEMBIOMS_FINAL / "spectra_exp_physics").glob("shard_*.parquet")):
            df = pl.read_parquet(
                sp_file,
                columns=[
                    "spectrum_uid", "metric_ik14", "ingest_lib", "adduct", "ionization_mode",
                    "ce_ev", "precursor_mz", "deconvolved_neutral_mass", "base_peak_intensity",
                    "peak_mz", "peak_intensity", "explained_tic_fraction",
                ],
            )
            out_batch = []
            for r in df.iter_rows(named=True):
                ik = r["metric_ik14"]
                info = ik_info.get(ik)
                if info is None:
                    continue
                _, m0, fld, _ = info
                out_batch.append({
                    "spec_uid": r["spectrum_uid"],
                    "metric_ik14": ik,
                    "spec_tier": "real_exp",
                    "ingest_lib": r["ingest_lib"],
                    "adduct": _norm_adduct(r["adduct"], int(r["ionization_mode"])),
                    "ionization_mode": int(r["ionization_mode"]),
                    "ce_ev": float(r["ce_ev"]),
                    "precursor_mz": float(r["precursor_mz"]),
                    "neutral_mass": m0,
                    "base_peak_intensity": float(r["base_peak_intensity"]),
                    "peak_mz": r["peak_mz"],
                    "peak_intensity": r["peak_intensity"],
                    "explained_tic": float(r["explained_tic_fraction"]),
                    "cv_fold": fld,
                })
            if out_batch:
                writer.write_table(pa.Table.from_pylist(out_batch, schema=SPEC_SCHEMA))
                total_sp += len(out_batch)
        log.info(f"  Added ChemBioMS-24M+ spectra: {total_sp:,}")

        # 3B. Helper to process external spectra with parallel explained_tic calculation
        def _ingest_external_records(records_iter: List[dict], spec_tier: str, default_lib: str) -> int:
            raw_smis = list({r["smiles"] for r in records_iter if r.get("smiles")})
            cmap = _batch_canonicalize(raw_smis) if raw_smis else {}
            staged = []
            for r in records_iter:
                c = cmap.get(r.get("smiles", ""))
                if c is None:
                    continue
                ik14, csmi, _, m0, _, _, _, _ = c
                info = ik_info.get(ik14)
                if info is None:
                    continue
                _, _, fld, _ = info
                add_raw = str(r.get("adduct") or "[M+H]+")
                mode = int(r.get("ion_mode") or (-1 if add_raw.endswith("-") else 1))
                add = _norm_adduct(add_raw, mode)
                pmz = float(r.get("precursor_mz") or (m0 + cp.ADDUCT_SHIFTS.get(add, 1.0072765)))
                cl = _clean_peak_arrays(r["mzs"], r["ints"], pmz)
                if cl is None:
                    continue
                mzs, ints = cl
                staged.append((ik14, csmi, fld, add, mode, float(r.get("ce_ev", 30.0)), pmz, m0,
                               float(r.get("bpi", 10000.0)), str(r.get("ingest_lib", default_lib)), mzs, ints))
            if not staged:
                return 0
            # Sort by ik14 so worker LRU caches hit every repeat molecule
            staged.sort(key=lambda x: x[0])
            tic_inputs = [(x[1], x[10], x[11], x[4] > 0) for x in staged]
            etics: List[float] = []
            chunks = [tic_inputs[i : i + 5000] for i in range(0, len(tic_inputs), 5000)]
            with ProcessPoolExecutor(max_workers=8) as ex:
                for res in ex.map(_worker_ext_tic, chunks):
                    etics.extend(res)

            added = 0
            buf = []
            for item, etic in zip(staged, etics):
                ik14, _, fld, add, mode, ce_v, pmz, m0, bpi, ilib, mzs, ints = item
                buf.append({
                    "spec_uid": f"{default_lib}_{total_sp + added:08d}",
                    "metric_ik14": ik14,
                    "spec_tier": spec_tier,
                    "ingest_lib": ilib,
                    "adduct": add,
                    "ionization_mode": mode,
                    "ce_ev": ce_v,
                    "precursor_mz": pmz,
                    "neutral_mass": m0,
                    "base_peak_intensity": bpi,
                    "peak_mz": mzs.tolist(),
                    "peak_intensity": ints.tolist(),
                    "explained_tic": etic,
                    "cv_fold": fld,
                })
                added += 1
                if len(buf) >= 50_000:
                    writer.write_table(pa.Table.from_pylist(buf, schema=SPEC_SCHEMA))
                    buf.clear()
            if buf:
                writer.write_table(pa.Table.from_pylist(buf, schema=SPEC_SCHEMA))
            return added

        # MassSpecGym train/val/test
        if msg_tsv.exists():
            msg_df = pl.read_csv(msg_tsv, separator="\t", ignore_errors=True)
            msg_recs = []
            msg_test_rows = []
            for r in msg_df.iter_rows(named=True):
                try:
                    mzs = [float(x) for x in str(r["mzs"]).split(",") if x]
                    ints = [float(x) for x in str(r["intensities"]).split(",") if x]
                except Exception:
                    continue
                rec = {
                    "smiles": r["smiles"],
                    "adduct": r["adduct"],
                    "precursor_mz": float(r["precursor_mz"] or 0.0),
                    "ce_ev": _parse_ce_num(r["collision_energy"]),
                    "mzs": mzs,
                    "ints": ints,
                    "ingest_lib": f"massspecgym_{r['fold']}",
                    "fold": r["fold"],
                }
                if r["fold"] == "test":
                    msg_test_rows.append(rec)
                else:
                    msg_recs.append(rec)
            n_msg = _ingest_external_records(msg_recs, "real_exp", "massspecgym")
            total_sp += n_msg
            log.info(f"  Added MassSpecGym train+val spectra: {n_msg:,} (quarantined {len(msg_test_rows):,} official test rows)")

        # MSnLib MS2 parquet
        msn_parq = RAW_DIR / "msnlib" / "msnlib_ms2.parquet"
        if msn_parq.exists():
            ndf = pl.read_parquet(msn_parq)
            msn_recs = []
            for r in ndf.iter_rows(named=True):
                mzs = r.get("mzs")
                ints = r.get("intensities")
                if isinstance(mzs, str):
                    mzs = [float(x) for x in mzs.split(",") if x]
                    ints = [float(x) for x in ints.split(",") if x]
                if not mzs or not ints:
                    continue
                msn_recs.append({
                    "smiles": r.get("smiles", ""),
                    "adduct": r.get("adduct", "[M+H]+"),
                    "precursor_mz": float(r.get("precursor_mz") or 0.0),
                    "ce_ev": _parse_ce_num(r.get("collision_energy")),
                    "mzs": mzs,
                    "ints": ints,
                    "ingest_lib": "msnlib_ms2",
                })
            n_msn = _ingest_external_records(msn_recs, "real_msn", "msnlib_ms2")
            total_sp += n_msn
            log.info(f"  Added MSnLib parquet MS2 spectra: {n_msn:,}")

        # MSnLib MGF MS2
        if msn_mgf_specs:
            n_mgf = _ingest_external_records(msn_mgf_specs, "real_msn", "msnlib_mgf")
            total_sp += n_mgf
            log.info(f"  Added MSnLib MGF MS2 spectra: {n_mgf:,}")

        # MassBank
        if mb_recs:
            n_mb = _ingest_external_records(mb_recs, "real_exp", "massbank_2026")
            total_sp += n_mb
            log.info(f"  Added MassBank 2026.11 spectra: {n_mb:,}")

        writer.close()
        log.info(f"DONE real_spectra_pool.parquet: {total_sp:,} total spectra.")

    # Save MSnLib MS2->MS3 cascades cleanly
    if not casc_p.exists() and msn_cascades:
        c_smis = list({c["smiles"] for c in msn_cascades})
        cmap = _batch_canonicalize(c_smis)
        c_rows = []
        for idx, c in enumerate(msn_cascades):
            res = cmap.get(c["smiles"])
            if res is None:
                continue
            ik14, csmi, _, m0, _, _, _, _ = res
            info = ik_info.get(ik14)
            if info is None:
                continue
            _, _, fld, _ = info
            add = _norm_adduct(c["adduct"], 1 if not str(c["adduct"]).endswith("-") else -1)
            mode = 1 if not add.endswith("-") else -1
            pmz2 = float(c["ms2"].get("precursor_mz") or (m0 + cp.ADDUCT_SHIFTS.get(add, 1.0072765)))
            pmz3 = float(c["ms3"].get("precursor_mz") or pmz2)
            cl2 = _clean_peak_arrays(c["ms2"]["mzs"], c["ms2"]["ints"], pmz2)
            cl3 = _clean_peak_arrays(c["ms3"]["mzs"], c["ms3"]["ints"], pmz3)
            if cl2 is None or cl3 is None:
                continue
            c_rows.append({
                "cascade_id": f"msn_casc_{idx:07d}",
                "metric_ik14": ik14,
                "canonical_smiles_2d": csmi,
                "adduct": add,
                "ionization_mode": mode,
                "ce_ev": float(c["ms2"].get("ce_ev", 30.0)),
                "precursor_mz_ms2": pmz2,
                "precursor_mz_ms3": pmz3,
                "ms2_mz": cl2[0].tolist(),
                "ms2_int": cl2[1].tolist(),
                "ms3_mz": cl3[0].tolist(),
                "ms3_int": cl3[1].tolist(),
                "cv_fold": fld,
            })
        if c_rows:
            pl.DataFrame(c_rows).write_parquet(casc_p, compression="zstd")
            log.info(f"Saved {len(c_rows):,} MS2->MS3 cascades to {casc_p}")

    # -----------------------------------------------------------------------
    # 4. Build eval_5mirrors_locked/ (5 Immutable Zero-Leakage Eval Mirrors!)
    # -----------------------------------------------------------------------
    m1_p = EVAL_DIR / "mirror1_enveda_timstof_fold4.parquet"
    m2_p = EVAL_DIR / "mirror2_rare_class2_fold4.parquet"
    m3_p = EVAL_DIR / "mirror3_blind_class3_fold4.parquet"
    m4_p = EVAL_DIR / "mirror4_massspecgym_official_test.parquet"
    m5_p = EVAL_DIR / "mirror5_casmi_external.parquet"

    if not m1_p.exists():
        # Mirror 1: Fold-4 enveda-np-examples (N=36 molecules)
        m1_df = (
            pl.scan_parquet(str(CHEMBIOMS_FINAL / "spectra_exp_physics" / "shard_*.parquet"))
            .filter((pl.col("ingest_lib") == "enveda-np-examples") & (pl.col("cv_fold") == 4))
            .collect()
        )
        m1_iks = m1_df["metric_ik14"].unique(maintain_order=True).to_list()[:36]
        m1_df.filter(pl.col("metric_ik14").is_in(m1_iks)).write_parquet(m1_p, compression="zstd")
        log.info(f"Saved Mirror 1: {m1_p.name} ({len(m1_iks)} molecules)")

    if not m2_p.exists():
        # Mirror 2: Rare Class-2 Fold 4 (N=200 molecules)
        c2 = pl.read_parquet(CHEMBIOMS_FINAL / "eval_benchmarks" / "val_class2_known_struct_no_spec.parquet")
        c2_rare = c2.filter((pl.col("is_common_np") == False) & (pl.col("cv_fold") == 4))
        m2_iks = c2_rare["metric_ik14"].unique(maintain_order=True).to_list()[:200]
        c2_rare.filter(pl.col("metric_ik14").is_in(m2_iks)).write_parquet(m2_p, compression="zstd")
        log.info(f"Saved Mirror 2: {m2_p.name} ({len(m2_iks)} molecules)")

    if not m3_p.exists():
        # Mirror 3: Blind Class-3 Novel Scaffold Fold 4 (N=200 molecules)
        c3 = pl.read_parquet(CHEMBIOMS_FINAL / "eval_benchmarks" / "val_class3_novel_scaffold.parquet").filter(pl.col("cv_fold") == 4)
        m3_iks = c3["metric_ik14"].unique(maintain_order=True).to_list()[:200]
        c3.filter(pl.col("metric_ik14").is_in(m3_iks)).write_parquet(m3_p, compression="zstd")
        log.info(f"Saved Mirror 3: {m3_p.name} ({len(m3_iks)} molecules)")

    if not m4_p.exists() and msg_tsv.exists():
        msg_df_t = pl.read_csv(msg_tsv, separator="\t", ignore_errors=True).filter(pl.col("fold") == "test")
        smis_t = list(set(msg_df_t["smiles"].to_list()))
        cmap_t = _batch_canonicalize(smis_t)
        rows_m4 = []
        for r in msg_df_t.iter_rows(named=True):
            c = cmap_t.get(r["smiles"])
            if c is None:
                continue
            ik14, csmi, _, m0, form, scaf, _, _ = c
            rows_m4.append({
                "identifier": r["identifier"],
                "metric_ik14": ik14,
                "canonical_smiles_2d": csmi,
                "murcko_scaffold_ik14": scaf,
                "exact_mass": m0,
                "formula": form,
                "adduct": str(r["adduct"]),
                "precursor_mz": float(r["precursor_mz"] or 0.0),
                "ce_ev": _parse_ce_num(r["collision_energy"]),
                "mzs": [float(x) for x in str(r["mzs"]).split(",") if x],
                "intensities": [float(x) for x in str(r["intensities"]).split(",") if x],
                "cv_fold": 4,
            })
        pl.DataFrame(rows_m4).write_parquet(m4_p, compression="zstd")
        log.info(f"Saved Mirror 4: {m4_p.name} ({len(rows_m4):,} spectra)")

    if not m5_p.exists() and casmi_recs:
        c_smis = list({r["smiles"] for r in casmi_recs})
        cmap_c = _batch_canonicalize(c_smis)
        rows_m5 = []
        for r in casmi_recs:
            c = cmap_c.get(r["smiles"])
            if c is None:
                continue
            ik14, csmi, _, m0, form, scaf, _, _ = c
            rows_m5.append({
                "casmi_id": r["casmi_id"],
                "source": r["source"],
                "metric_ik14": ik14,
                "canonical_smiles_2d": csmi,
                "murcko_scaffold_ik14": scaf,
                "exact_mass": m0,
                "formula": form,
                "adduct": str(r["adduct"]),
                "precursor_mz": float(r["precursor_mz"] or 0.0),
                "ce_ev": float(r["ce_ev"]),
                "mzs": r["mzs"],
                "intensities": r["ints"],
                "cv_fold": 4,
            })
        pl.DataFrame(rows_m5).write_parquet(m5_p, compression="zstd")
        log.info(f"Saved Mirror 5: {m5_p.name} ({len(rows_m5):,} records)")

    log.info("DONE Stage 1 (ingest_and_quarantine).")


if __name__ == "__main__":
    main()
