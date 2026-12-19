#!/usr/bin/env python3
"""
Phase-2 Foundation Adapter Alignment (`training/align_apexgen_foundation_adapter.py`)
====================================================================================
Freezes `CycleSheaf-MS v3 Stage-4 SWA`, `PhysSpec-ED v2.5`, and core `ApexGen-25M` weights,
and fine-tunes ONLY `DualFoundationBridge` (~1.4M params) so `ApexGen-25M` consumes live
`CycleSheaf H_spec [512] / z_spec [512]` and `PhysSpec-ED fp_4263 / z_pool [640]` seamlessly.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "latest_code_v19") not in sys.path:
    sys.path.insert(0, str(ROOT / "latest_code_v19"))

from models.apexgen_25m_torch import ApexGen25M, ApexGen25MConfig
from training.perturbms_stage5_loader import PerturbMSStage5Loader


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apexgen-ckpt", type=str, required=True)
    ap.add_argument("--data-root", type=str, default="perturbms_25m/final")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out-ckpt", type=str, default="foundation_checkpoints/stage5_apexgen25m/apexgen_25m_stage5_aligned.pt")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.apexgen_ckpt, map_location="cpu", weights_only=False)
    cfg = ApexGen25MConfig(**ck.get("cfg", {}))
    model = ApexGen25M(cfg).to(dev)
    model.load_state_dict(ck["model_state"], strict=True)

    # Freeze everything EXCEPT `bridge` + `dec_norm` + `lm_head`
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("bridge.") or name.startswith("dec_norm.") or name.startswith("lm_head.")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[ALIGN] Trainable bridge params: {trainable:,}", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

    loader = PerturbMSStage5Loader(Path(args.data_root), batch_size=args.batch_size, max_shards_in_mem=4, augment=True)
    for step in range(1, args.steps + 1):
        b_np = loader.sample_batch()
        b_t = {k: torch.from_numpy(v).to(dev) for k, v in b_np.items()}
        opt.zero_grad(set_to_none=True)
        loss, metrics = model.compute_multitask_loss(b_t, lam_vrex=0.10)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == 1 or step == args.steps:
            print(f"[ALIGN step={step}/{args.steps}] ce={metrics['ce']:.4f} total={metrics['total']:.4f}", flush=True)

    out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "cfg": cfg.__dict__}, out_p)
    print(f"[ALIGN SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
