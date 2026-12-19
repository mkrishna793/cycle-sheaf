#!/usr/bin/env python3
"""Download open MS/MS and natural product sources into ./perturbms_25m/raw/.

Reuses already-downloaded local files in ./data/chembioms_24m/
whenever present so zero bandwidth is wasted.
"""

from __future__ import annotations

import json
import logging
import sys
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "raw"
LOG_DIR = BASE_DIR / "logs"
RAW_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

CHEMBIOMS_DIR = Path("./data/chembioms_24m")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "00_download_open_sources.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("download_open")


def download_stream(url: str, dest: Path, min_bytes: int = 1024, max_retries: int = 8) -> bool:
    import subprocess
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        log.info(f"SKIP (exists): {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
        return True
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, max_retries + 1):
        cmd = [
            "curl", "-fSL", "-C", "-", "--connect-timeout", "30", "--speed-time", "30",
            "--speed-limit", "10000", "--retry", "3", "--retry-delay", "2",
            "-A", "PerturbMS-25M-DataBuilder/1.0", "-o", str(tmp), url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and tmp.exists() and tmp.stat().st_size >= min_bytes:
            tmp.rename(dest)
            log.info(f"DONE: {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
            return True
        if "403" in res.stderr or "404" in res.stderr:
            log.warning(f"HTTP error for {url}: {res.stderr.strip()[:200]}")
            return False
        log.warning(f"Attempt {attempt} for {dest.name} (rc={res.returncode}, size={tmp.stat().st_size if tmp.exists() else 0}): {res.stderr.strip()[-160:]}")
        time.sleep(2 * attempt)
    return False


def download_massspecgym() -> dict:
    mdir = RAW_DIR / "massspecgym"
    mdir.mkdir(parents=True, exist_ok=True)
    files_to_pull = [
        "data/MassSpecGym.tsv",
        "data/MassSpecGym1.5.tsv",
        "data/auxiliary/MassSpecGym_classyfire_all.tsv",
    ]
    pulled = []
    for fn in files_to_pull:
        target = mdir / Path(fn).name
        if target.exists() and target.stat().st_size > 1_000_000:
            log.info(f"SKIP MassSpecGym: {target.name}")
            pulled.append(target.name)
            continue
        try:
            p = hf_hub_download(
                repo_id="roman-bushuiev/MassSpecGym",
                filename=fn,
                repo_type="dataset",
                local_dir=str(mdir / "hf_cache"),
            )
            src = Path(p)
            if src.exists():
                target.write_bytes(src.read_bytes()) if target.exists() else None
                if not target.exists():
                    import shutil
                    shutil.copy2(src, target)
                pulled.append(target.name)
                log.info(f"DONE MassSpecGym: {target.name} ({target.stat().st_size / 1e6:.1f} MB)")
        except Exception as e:
            log.warning(f"MassSpecGym HF pull failed for {fn}: {e}")
            url = f"https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/resolve/main/{fn}"
            if download_stream(url, target, min_bytes=1_000_000):
                pulled.append(target.name)
    return {"status": "ok" if pulled else "failed", "files": pulled}


def download_msnlib() -> dict:
    ldir = RAW_DIR / "msnlib"
    ldir.mkdir(parents=True, exist_ok=True)
    # 1. MSnLib MS2 parquet (MassSpecGym format, derived from MSnLib v8)
    targets = [
        ("https://zenodo.org/api/records/23494858/files/msnlib_ms2.parquet/content", ldir / "msnlib_ms2.parquet", 50_000_000),
        # 2. MSnLib multistage MS2/MSn libraries (NP & bioactive libraries for real MS2->MS3 cascades)
        ("https://zenodo.org/api/records/21105617/files/20250828_targetmol_hts_np_pos_msn.mgf/content", ldir / "20250828_targetmol_hts_np_pos_msn.mgf", 10_000_000),
        ("https://zenodo.org/api/records/21105617/files/20250828_targetmol_hts_np_neg_msn.mgf/content", ldir / "20250828_targetmol_hts_np_neg_msn.mgf", 10_000_000),
        ("https://zenodo.org/api/records/21105617/files/20241003_nihnp_pos_msn.mgf/content", ldir / "20241003_nihnp_pos_msn.mgf", 10_000_000),
        ("https://zenodo.org/api/records/21105617/files/20241003_nihnp_neg_msn.mgf/content", ldir / "20241003_nihnp_neg_msn.mgf", 10_000_000),
    ]
    ok_files = []
    with ThreadPoolExecutor(max_workers=1) as ex:
        futs = [(dest.name, ex.submit(download_stream, url, dest, mb)) for url, dest, mb in targets]
        for name, fut in futs:
            if fut.result():
                ok_files.append(name)
    return {"status": "ok" if ok_files else "failed", "files": ok_files}


def download_mibig() -> dict:
    mdir = RAW_DIR / "mibig"
    mdir.mkdir(parents=True, exist_ok=True)
    # Check both mibig_json_4.0.tar.gz and mibig_json_4.0_all_jsons.tar.xz
    p_xz = mdir / "mibig_json_4.0_all_jsons.tar.xz"
    p_gz = mdir / "mibig_json_4.0.tar.gz"
    ok1 = download_stream("https://dl.secondarymetabolites.org/mibig/mibig_json_4.0.tar.gz", p_gz, min_bytes=500_000)
    ok2 = download_stream("https://dl.secondarymetabolites.org/mibig/mibig_json_4.0_all_jsons.tar.xz", p_xz, min_bytes=500_000)
    return {"status": "ok" if (ok1 or ok2) else "failed", "gz": ok1, "xz": ok2}


def download_pubchemlite() -> dict:
    pdir = RAW_DIR / "pubchemlite"
    dest = pdir / "PubChemLite_CCSbase_20250430.csv"
    ok = download_stream(
        "https://zenodo.org/api/records/15309951/files/PubChemLite_CCSbase_20250430.csv/content",
        dest,
        min_bytes=50_000_000,
    )
    return {"status": "ok" if ok else "failed", "path": str(dest)}


def download_massbank() -> dict:
    mbdir = RAW_DIR / "massbank"
    dest_msp = mbdir / "MassBank_RIKENformat.msp"
    ok = download_stream(
        "https://github.com/MassBank/MassBank-data/releases/download/2026.11/MassBank_RIKENformat.msp",
        dest_msp,
        min_bytes=50_000_000,
    )
    return {"status": "ok" if ok else "failed", "path": str(dest_msp)}


def download_casmi() -> dict:
    cdir = RAW_DIR / "casmi"
    cdir.mkdir(parents=True, exist_ok=True)
    items = [
        ("https://zenodo.org/api/records/8399738/files/casmi_2016.tgz/content", cdir / "casmi_2016.tgz", 1_000_000),
        ("https://zenodo.org/api/records/8399738/files/casmi_2022.tgz/content", cdir / "casmi_2022.tgz", 1_000_000),
        ("https://zenodo.org/api/records/4146957/files/solutions_casmi2016_cat2and3.csv/content", cdir / "solutions_casmi2016_cat2and3.csv", 1_000),
    ]
    pulled = []
    for url, dest, mb in items:
        if download_stream(url, dest, min_bytes=mb):
            pulled.append(dest.name)
            if dest.suffix == ".tgz":
                extract_dir = cdir / dest.stem
                if not extract_dir.exists():
                    extract_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        with tarfile.open(dest, "r:gz") as tf:
                            tf.extractall(extract_dir)
                    except Exception as e:
                        log.warning(f"Extract failed for {dest.name}: {e}")
    return {"status": "ok" if pulled else "failed", "files": pulled}


def check_foodb() -> dict:
    fdir = RAW_DIR / "foodb"
    dest = fdir / "foodb_2020_04_07_csv.tar.gz"
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return {"status": "ok", "path": str(dest)}
    # Check official open downloads cleanly without bypassing any anti-bot block
    for url in [
        "https://foodb.ca/public/system/downloads/foodb_2020_04_07_csv.tar.gz",
        "https://foodb.ca/public/system/downloads/foodb_2020_04_07_json.tar.gz",
    ]:
        if download_stream(url, dest, min_bytes=1_000_000, max_retries=2):
            return {"status": "ok", "path": str(dest)}
    return {
        "status": "skipped_blocked_403",
        "note": "foodb.ca returned HTTP 403 for automated download; skipped gracefully per specification.",
    }


def main():
    # Verify reusable chembioms_24m local files
    reused = {
        "molecules_master": (CHEMBIOMS_DIR / "final" / "molecules_master").exists(),
        "spectra_exp_physics": (CHEMBIOMS_DIR / "final" / "spectra_exp_physics").exists(),
        "biosynthetic_delta_pairs": (CHEMBIOMS_DIR / "final" / "biosynthetic_delta_pairs").exists(),
        "spectra_gems_24m_physics": (CHEMBIOMS_DIR / "final" / "spectra_gems_24m_physics").exists(),
        "eval_benchmarks": (CHEMBIOMS_DIR / "final" / "eval_benchmarks").exists(),
        "gems_hdf5": (CHEMBIOMS_DIR / "raw" / "gems" / "data" / "GeMS_A" / "GeMS_A10.hdf5").exists(),
    }
    log.info(f"Reusing local chembioms_24m tables: {reused}")

    manifest = {"reused_chembioms_24m": reused}
    with ThreadPoolExecutor(max_workers=1) as ex:
        f_msg = ex.submit(download_massspecgym)
        f_msn = ex.submit(download_msnlib)
        f_mib = ex.submit(download_mibig)
        f_pcl = ex.submit(download_pubchemlite)
        f_mb = ex.submit(download_massbank)
        f_cas = ex.submit(download_casmi)
        f_foo = ex.submit(check_foodb)

        manifest["massspecgym"] = f_msg.result()
        manifest["msnlib"] = f_msn.result()
        manifest["mibig4"] = f_mib.result()
        manifest["pubchemlite"] = f_pcl.result()
        manifest["massbank"] = f_mb.result()
        manifest["casmi"] = f_cas.result()
        manifest["foodb"] = f_foo.result()

    mp = RAW_DIR / "download_manifest.json"
    mp.write_text(json.dumps(manifest, indent=2))
    log.info(f"Download manifest written to {mp}")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
