#!/usr/bin/env python3
"""
Colab A100 Stage-4 De-Novo-First Launcher for CycleSheaf-MS v3 (ApexMS-Deep, 91.7M params).

1. Loads HF_TOKEN silently from env or /root/.cache/huggingface/token.
2. Installs missing runtime dependencies if absent.
3. Configures A100 TF32 / high-precision matmul and VRAM-tiered batch/ckpt settings.
4. Fast-syncs `itz-mohana/perturbms-25m` into `/tmp/perturbms_nvme/final` (max_workers=16).
5. Optionally runs `--eval-stage3-showdown` (`eval_seed=42`) comparing `stage3_best`, `stage3_swa`,
   and the `50/50` Balanced Soup (default True when `stage4_latest.pt` does not yet exist).
6. Runs Stage-4 (`preset="deep"`, `max_steps=10000`, `lr=1.5e-5`, `eval_every=2500`,
   `hf_sync_every=1000`, `max_wall_hours=11.0`, `use_ttt=False`, `m_cand=24`,
   `max_a=96`, `max_e=144`, `max_peaks=96`, `num_workers=4`).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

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


def _extract_state(ckpt_path: Path) -> Dict[str, Any]:
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    w_key = "ema_state" if (ckpt.get("ema_state") is not None) else "model_state"
    return ckpt[w_key]


def _run_stage3_showdown(eval_bs: int, eval_samples: int = 200) -> Dict[str, Any]:
    """Locked-seed (`eval_seed=42`) showdown of stage3_best, stage3_swa, and 50/50 Balanced Soup."""
    import torch
    from models.cyclesheaf_ms_v3 import CycleSheafMSv3, CycleSheafV3Config
    import training.train_cyclesheaf_v3_modal as tm

    best_p = CKPT_DIR / "cyclesheaf_v3_deep_stage3_best.pt"
    swa_p = CKPT_DIR / "cyclesheaf_v3_deep_stage3_swa.pt"
    if not best_p.exists():
        tm._download_ckpt_from_hf(HF_REPO, best_p.name, best_p)
    if not swa_p.exists():
        tm._download_ckpt_from_hf(HF_REPO, swa_p.name, swa_p)

    candidates: Dict[str, Dict[str, torch.Tensor]] = {}
    if best_p.exists():
        candidates["stage3_best"] = _extract_state(best_p)
    if swa_p.exists():
        candidates["stage3_swa"] = _extract_state(swa_p)
    if "stage3_best" in candidates and "stage3_swa" in candidates:
        sd_a, sd_b = candidates["stage3_best"], candidates["stage3_swa"]
        soup = {
            k: (0.5 * v.float() + 0.5 * sd_b[k].float()) if (k in sd_b and sd_b[k].shape == v.shape and v.is_floating_point()) else v
            for k, v in sd_a.items()
        }
        for k_b, v_b in sd_b.items():
            if k_b not in soup:
                soup[k_b] = v_b
        candidates["stage3_soup_50_50"] = soup

    if not candidates:
        print("[Stage-3 Showdown] No stage3_best or stage3_swa found; skipping showdown.", flush=True)
        return {}

    sources = tm._find_parquet_sources(DATA_FINAL_DIR, val_fold=4)
    eval_mol_cat = tm.MolCatalog(sources["perturb_mols"], val_fold=None, include_val_fold=True) if sources["perturb_mols"] else None
    eval_arena_cat = tm.ArenaCatalog(sources["arenas"], val_fold=None, max_twins=128) if sources["arenas"] else None

    cfg = CycleSheafV3Config.from_preset("deep")
    model = CycleSheafMSv3(cfg).to("cuda")
    results: Dict[str, Any] = {}
    for label, sd in candidates.items():
        model.load_state_dict(sd, strict=False)
        res = tm.evaluate_dark_chem_400(
            model,
            DATA_FINAL_DIR,
            device="cuda",
            val_fold=4,
            n_class_a=eval_samples,
            n_class_b=eval_samples,
            m_cand=256,
            max_peaks=96,
            max_a=96,
            max_e=144,
            eval_seed=42,
            eval_mol_catalog=eval_mol_cat,
            eval_arena_catalog=eval_arena_cat,
            use_ttt=False,
            eval_bs=eval_bs,
        )
        results[label] = res
        ov = res.get("overall", {})
        ca = res.get("classA", {})
        cb = res.get("classB", {})
        bm = res.get("by_mirror", {})
        m3 = bm.get("mirror3", {})
        m5 = bm.get("mirror5", {})
        print(
            f"[Showdown eval_seed=42 | {label}] gen={res.get('gen_score')} | "
            f"open_set={res.get('open_set_auroc')} | "
            f"m32_mrr={ov.get('mrr25_m32')} | m256_mrr={ov.get('mrr25_ttt0')} | "
            f"classA_r1={ca.get('rank1_zoom20')} | classB_r1={cb.get('rank1_zoom20')} | "
            f"m3(m32={m3.get('mrr25_m32')}, z20={m3.get('mrr25_zoom20')}) | "
            f"m5(m32={m5.get('mrr25_m32')}, z20={m5.get('mrr25_zoom20')}) | "
            f"form_con={ov.get('formula_exact_acc_constrained')} | bond_f1={ov.get('bond_pos_f1')} | "
            f"rdkit_valid={ov.get('bond_rdkit_valid_rate')}",
            flush=True,
        )

    out_p = CKPT_DIR / "stage3_showdown_deep.json"
    out_p.write_text(json.dumps(results, indent=2, default=str))
    tm.push_checkpoint_to_hf(out_p, repo_id=HF_REPO, path_in_repo=out_p.name, commit_message="Stage-3 locked-seed showdown")
    del model, candidates, eval_mol_cat, eval_arena_cat
    torch.cuda.empty_cache()
    return results


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Colab A100 Stage-4 De-Novo-First Launcher for CycleSheaf-MS v3")
    parser.add_argument(
        "--eval-stage3-showdown",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run locked-seed (42) showdown of stage3_best, stage3_swa, and 50/50 Soup before Step 1 (default: True if stage4_latest.pt does not exist).",
    )
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--eval-every", type=int, default=2500)
    parser.add_argument("--hf-sync-every", type=int, default=1000)
    parser.add_argument("--max-wall-hours", type=float, default=11.0)
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    token = _load_hf_token()
    _ensure_packages()

    repo = _find_repo_root()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    print(f"[Setup] Repo root: {repo}", flush=True)

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected; Stage-4 launcher requires a CUDA GPU.")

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

    def _configured_eval(*ev_args, **ev_kwargs):
        if ev_kwargs.get("eval_bs") is None:
            ev_kwargs["eval_bs"] = eval_bs
        ev_kwargs["use_ttt"] = False
        return _orig_eval(*ev_args, **ev_kwargs)

    tm.evaluate_dark_chem_400 = _configured_eval

    _fast_sync_dataset(token)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    s4_latest_p = CKPT_DIR / "cyclesheaf_v3_deep_stage4_latest.pt"
    if not s4_latest_p.exists():
        tm._download_ckpt_from_hf(HF_REPO, s4_latest_p.name, s4_latest_p)

    do_showdown = (not s4_latest_p.exists()) if args.eval_stage3_showdown is None else bool(args.eval_stage3_showdown)
    if do_showdown:
        _run_stage3_showdown(eval_bs=eval_bs, eval_samples=200)

    res = tm.run_training_session(
        data_dir=DATA_FINAL_DIR,
        ckpt_dir=CKPT_DIR,
        stage=4,
        max_steps=args.max_steps,
        batch_size=micro_bs,
        grad_accum=grad_accum,
        lr=args.lr,
        preset="deep",
        num_workers=args.num_workers,
        save_every=args.hf_sync_every,
        eval_every=args.eval_every,
        eval_samples=200,
        hf_repo=HF_REPO,
        hf_dataset=HF_DATASET,
        device="cuda",
        commit_modal=False,
        max_wall_hours=args.max_wall_hours,
        max_a=96,
        max_e=144,
        max_peaks=96,
        m_cand=24,
    )
    print(f"[Stage 4 Complete] {res}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
