#!/usr/bin/env python3
"""Train a fast, compact 7-pathway NPClassifier MLP on fp_4263_packed from ChemBioMS-24M+ molecules_master."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
STAGING_DIR = BASE_DIR / "staging"
STAGING_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SCRIPT_DIR))
import importlib
cp = importlib.import_module("00_common_perturb_physics")

CHEMBIOMS_MOL = Path("./data/chembioms_24m/final/molecules_master")
OUT_CKPT = STAGING_DIR / "npclassifier_7pw.pt"


def main():
    if OUT_CKPT.exists():
        print(f"SKIP: {OUT_CKPT} already exists.")
        return

    t0 = time.time()
    pw_to_idx = {pw: i for i, pw in enumerate(cp.NP_PATHWAYS)}
    df = (
        pl.scan_parquet(str(CHEMBIOMS_MOL / "shard_*.parquet"))
        .filter(pl.col("np_pathway").is_in(list(cp.NP_PATHWAYS)))
        .select([
            "fp_morgan_r2_2048", "fp_rdkit_2048", "fp_maccs_167", "np_pathway", "cv_fold"
        ])
        .collect()
    )
    print(f"Loaded {df.height:,} labeled NPClassifier molecules in {time.time()-t0:.1f}s.")
    print(df.group_by("np_pathway").len().sort("len", descending=True))

    # Balance-sample up to 25k per pathway for train (folds 0..3) and evaluate on fold 4
    dfs = []
    for pw in cp.NP_PATHWAYS:
        sub = df.filter(pl.col("np_pathway") == pw)
        if sub.height > 30_000:
            sub = sub.sample(n=30_000, seed=42)
        dfs.append(sub)
    bal = pl.concat(dfs).sample(fraction=1.0, shuffle=True, seed=42)

    def _rows_to_x(sub_df: pl.DataFrame) -> np.ndarray:
        n = sub_df.height
        x = np.zeros((n, 4263), dtype=np.float32)
        for i, (m2, rd, mc) in enumerate(zip(
            sub_df["fp_morgan_r2_2048"].to_list(),
            sub_df["fp_rdkit_2048"].to_list(),
            sub_df["fp_maccs_167"].to_list(),
        )):
            x[i, :2048] = np.unpackbits(np.frombuffer(m2, dtype=np.uint8), bitorder="little")[:2048]
            x[i, 2048:4096] = np.unpackbits(np.frombuffer(rd, dtype=np.uint8), bitorder="little")[:2048]
            x[i, 4096:4263] = np.unpackbits(np.frombuffer(mc, dtype=np.uint8), bitorder="little")[:167]
        return x

    tr_df = bal.filter(pl.col("cv_fold") != 4)
    va_df = bal.filter(pl.col("cv_fold") == 4)
    X_tr = torch.from_numpy(_rows_to_x(tr_df))
    y_tr = torch.tensor([pw_to_idx[p] for p in tr_df["np_pathway"].to_list()], dtype=torch.long)
    X_va = torch.from_numpy(_rows_to_x(va_df))
    y_va = torch.tensor([pw_to_idx[p] for p in va_df["np_pathway"].to_list()], dtype=torch.long)

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = nn.Sequential(
        nn.Linear(4263, 256),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(256, 7),
    ).to(dev)

    # Class weights for balanced recall on Carbohydrates / Amino acids
    counts = torch.bincount(y_tr, minlength=7).float().clamp(min=1.0)
    weights = (counts.max() / counts).pow(0.4).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(weight=weights)

    X_tr_d, y_tr_d = X_tr.to(dev), y_tr.to(dev)
    X_va_d, y_va_d = X_va.to(dev), y_va.to(dev)
    bs = 1024
    best_acc = 0.0
    best_sd = None
    for ep in range(1, 13):
        model.train()
        perm = torch.randperm(X_tr_d.size(0), device=dev)
        for i in range(0, X_tr_d.size(0), bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            loss = crit(model(X_tr_d[idx]), y_tr_d[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            preds = model(X_va_d).argmax(dim=-1)
            acc = float((preds == y_va_d).float().mean())
            if acc > best_acc:
                best_acc = acc
                best_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        print(f"Epoch {ep:02d}: fold4_val_acc={acc:.4f}")

    torch.save({"state_dict": best_sd, "pathways": list(cp.NP_PATHWAYS), "val_acc": best_acc}, OUT_CKPT)
    print(f"Saved {OUT_CKPT} (best fold4_val_acc={best_acc:.4f}) in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
