#!/usr/bin/env python3
"""
Colab A100 Stage-3 Launcher for CycleSheaf-MS v3 (ApexMS-Deep, 91.6M params).

1. Loads HF_TOKEN silently from env or /root/.cache/huggingface/token.
2. Installs missing runtime dependencies if absent.
3. Configures A100 TF32 / high-precision matmul and VRAM-tiered batch/ckpt settings.
4. Fast-syncs `itz-mohana/perturbms-25m` into `/tmp/perturbms_nvme/final` (max_workers=16).
5. Runs Stage-3 (`preset="deep"`, 50/50 Model Soup warm-start, `max_steps=20000`, `lr=2.5e-5`).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Tuple

HF_REPO = "itz-mohana/apexms-74m-cyclesheaf-v3"
HF_DATASET = "itz-mohana/perturbms-25m"
DATA_FINAL_DIR = Path("/tmp/perturbms_nvme/final")
CKPT_DIR = Path("/content/apexms_deep")
TOKEN_CACHE_PATH = Path("/root/.cache/huggingface/token")


def _find_repo_root() -> Path:
    here = Path(__file__).resolve().parent.parent
    for cand in (here, Path("/content/repo"), Path.cwd(), Path.cwd().parent):
        if (cand / "models" / "cyclesheaf_ms_v3.py").exists() and (cand / "training" / "train_cyclesheaf_v3_modal.py").exists():
            return cand
    raise RuntimeError("Could not locate repo root containing models/cyclesheaf_ms_v3.py and training/train_cyclesheaf_v3_modal.py")


def _load_hf_token() -> str:
    """Silently load HF_TOKEN from env or /root/.cache/huggingface/token."""
    for key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = (os.environ.get(key) or "").strip()
        if val:
            os.environ["HF_TOKEN"] = val
            return val
    if TOKEN_CACHE_PATH.exists():
        val = TOKEN_CACHE_PATH.read_text(encoding="utf-8").strip()
        if val:
            os.environ["HF_TOKEN"] = val
            return val
    raise RuntimeError(
        f"Missing HF_TOKEN: neither HF_TOKEN/HUGGINGFACE_HUB_TOKEN env var nor {TOKEN_CACHE_PATH} is present."
    )


def _ensure_packages() -> None:
    """Install required runtime packages if not already installed."""
    needed = {
        "polars": "polars",
        "rdkit": "rdkit",
        "huggingface_hub": "huggingface_hub",
        "pyarrow": "pyarrow",
        "pandas": "pandas",
        "sklearn": "scikit-learn",
    }
    missing = []
    for mod, pip_name in needed.items():
        try:
            __import__(mod)
        except Exception:
            missing.append(pip_name)
    if missing:
        print(f"[Setup] Installing missing packages: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def _select_vram_tier(vram_gb: float) -> Tuple[int, int, bool, bool, int]:
    """Return (micro_bs, grad_accum, use_grad_ckpt, use_sheaf_ckpt, eval_bs) for GPU VRAM."""
    if vram_gb >= 70.0:
        return 16, 2, False, False, 16
    if vram_gb >= 35.0:
        return 16, 2, False, True, 8
    return 8, 4, True, True, 4


def _fast_sync_dataset(token: str) -> None:
    """Sync PerturbMS-25M into /tmp/perturbms_nvme/final with 16 threads if not already present."""
    from huggingface_hub import snapshot_download
    from training.train_cyclesheaf_v3_modal import _find_parquet_sources, build_fast_mol_catalog_cache

    DATA_FINAL_DIR.mkdir(parents=True, exist_ok=True)
    existing = _find_parquet_sources(DATA_FINAL_DIR, val_fold=4)
    have_all = (
        len(existing["perturb_trans"]) >= 100
        and len(existing["perturb_mols"]) >= 20
        and len(existing["perturb_specs"]) >= 56
        and len(existing["arenas"]) >= 1
        and len(existing["eval_mirrors"]) >= 5
    )
    if not have_all:
        print(f"[HF Dataset] Fast-syncing {HF_DATASET} -> {DATA_FINAL_DIR} (max_workers=16)...", flush=True)
        t0 = time.perf_counter()
        snapshot_download(
            repo_id=HF_DATASET,
            repo_type="dataset",
            local_dir=str(DATA_FINAL_DIR),
            token=token,
            max_workers=16,
        )
        print(f"[HF Dataset] Synced {HF_DATASET} in {time.perf_counter() - t0:.1f}s", flush=True)
    else:
        print(f"[HF Dataset] Found complete local dataset at {DATA_FINAL_DIR}", flush=True)

    sources = _find_parquet_sources(DATA_FINAL_DIR, val_fold=4)
    print(f"[HF Dataset] Verified sources: { {k: len(v) for k, v in sources.items()} }", flush=True)
    if not (sources["perturb_trans"] and sources["perturb_mols"] and sources["perturb_specs"] and sources["eval_mirrors"]):
        raise RuntimeError(f"Incomplete dataset under {DATA_FINAL_DIR}: { {k: len(v) for k, v in sources.items()} }")
    build_fast_mol_catalog_cache(DATA_FINAL_DIR, val_fold=4)


def main() -> int:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    token = _load_hf_token()
    _ensure_packages()

    repo = _find_repo_root()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    print(f"[Setup] Repo root: {repo}", flush=True)

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected; Stage-3 launcher requires a CUDA GPU.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    props = torch.cuda.get_device_properties(0)
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = props.total_memory / (1024 ** 3)
    bf16_ok = torch.cuda.is_bf16_supported()
    micro_bs, grad_accum, use_grad_ckpt, use_sheaf_ckpt, eval_bs = _select_vram_tier(vram_gb)

    print(
        f"[GPU] {gpu_name} | VRAM={vram_gb:.2f} GB | sm={props.major}.{props.minor} | bf16={bf16_ok} | tf32=True",
        flush=True,
    )
    print(
        f"[Auto-Config] micro_bs={micro_bs} grad_accum={grad_accum} eff_bs={micro_bs * grad_accum} "
        f"use_grad_ckpt={use_grad_ckpt} use_sheaf_ckpt={use_sheaf_ckpt} eval_bs={eval_bs}",
        flush=True,
    )

    from models.cyclesheaf_ms_v3 import CycleSheafV3Config
    import training.train_cyclesheaf_v3_modal as tm

    _orig_from_preset = CycleSheafV3Config.from_preset.__func__

    @classmethod
    def _configured_from_preset(cls, name: str = "apex74"):
        cfg = _orig_from_preset(cls, name)
        cfg.use_grad_ckpt = use_grad_ckpt
        cfg.use_sheaf_ckpt = use_sheaf_ckpt
        return cfg

    CycleSheafV3Config.from_preset = _configured_from_preset

    _orig_eval = tm.evaluate_dark_chem_400

    def _configured_eval(*args, **kwargs):
        if kwargs.get("eval_bs") is None:
            kwargs["eval_bs"] = eval_bs
        kwargs["use_ttt"] = False
        return _orig_eval(*args, **kwargs)

    tm.evaluate_dark_chem_400 = _configured_eval

    _fast_sync_dataset(token)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    num_workers = min(4, max(2, (os.cpu_count() or 4) // 2))

    res = tm.run_training_session(
        data_dir=DATA_FINAL_DIR,
        ckpt_dir=CKPT_DIR,
        stage=3,
        max_steps=20000,
        batch_size=micro_bs,
        grad_accum=grad_accum,
        lr=2.5e-5,
        preset="deep",
        num_workers=num_workers,
        save_every=1000,
        eval_every=2500,
        eval_samples=200,
        hf_repo=HF_REPO,
        hf_dataset=HF_DATASET,
        device="cuda",
        commit_modal=False,
        max_wall_hours=11.0,
        max_a=96,
        max_e=144,
        max_peaks=96,
        m_cand=24,
    )
    print(f"[Stage 3 Complete] {res}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
