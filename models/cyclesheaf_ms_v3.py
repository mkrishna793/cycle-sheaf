#!/usr/bin/env python3
"""
CycleSheaf-MS v3 ("ApexMS-74M", ~74M params, ~41 effective layers, <12 GB VRAM on Modal GPU):
Memory-Efficient, Ultra-Generalizing, Test-Time-Adaptive Bidirectional Encoder-Decoder
for Class-2 Hard Regioisomers, Class-3 Analog & Zero-Analog De Novo, and Dark Chemistry.

Upgrades & Fixes (v3 Apex):
  - 4:1 Grouped-Query Attention (GQA) + PyTorch Fused SDPA -> faster & lower KV VRAM
  - Activation-Checkpointed Truncated-Depth Equilibrium BCCA (up to 24 eff. Peak<->Bond-Cut layers)
  - Cross-Polarity 3-Peak Complementary Triad Hyperedges (m_pos + m_neg == M0!) with PAD=0 guard
  - Quantum-Conductance Gated Adaptive Cellular Sheaf (AdaSheaf v3)
  - Fused GQA Cross-Attention BondFlowDecoder (zero MultiheadAttention backward NaN risk)
  - Edge-case-safe IsoDiffArenaV3 (handles 1-candidate & empty padding rows cleanly)
  - JEPA Latent Causal World-Model Predictor + Built-in `adapt_at_test_time()` (TTT-Energy)
  - `enable_ojasx()` per-backbone compiler hook for OjasX v0.20.0 (`ojasx3.compile`)
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# Element order: [C, H, N, O, P, S, F, Cl, Br, I]
IUPAC_MASSES = torch.tensor(
    [
        12.0000000,
        1.00782503,
        14.00307400,
        15.99491462,
        30.97376200,
        31.97207117,
        18.99840316,
        34.96885268,
        78.91833760,
        126.90447190,
    ],
    dtype=torch.float32,
)
ELEM_MAX_COUNTS = [96, 192, 32, 56, 10, 20, 52, 20, 12, 8]
# Max standard covalent valence by atom type index [PAD, C, N, O, P, S, F, Cl, Br, I, other]
ATOM_MAX_VALENCE = torch.tensor(
    [0.0, 4.0, 3.0, 2.0, 5.0, 6.0, 1.0, 1.0, 1.0, 1.0, 4.0, 4.0], dtype=torch.float32
)
M_H = 1.00782503


@dataclass
class CycleSheafV3Config:
    d: int = 512                 # Scaled hidden dim (8 Q-heads x 64, 2 KV-heads -> GQA 4:1)
    n_q_heads: int = 8
    n_kv_heads: int = 2          # 4x smaller KV memory & faster fused SDPA
    ffn_h: int = 1408            # Exact multiple of 64 for Tensor Cores
    r_sheaf: int = 24            # Low-rank Adaptive Cellular Sheaf rank
    n_spec_layers: int = 4
    n_sheaf_layers: int = 5
    n_bcca_rec_layers: int = 3   # Weight-tied x T cycles -> up to 24+ eff. layers
    n_iso_layers: int = 3        # Cross-Isomer Comparative Differential Attention
    n_flow_layers: int = 3       # Formula-Constrained Discrete Bond-Flow Decoder
    bcca_t_warm: int = 2
    bcca_t_grad: int = 3
    bcca_max_t: int = 8
    top_p: int = 64
    n_edit_classes: int = 256
    edit_emb_dim: int = 128
    diff_spec_bins: int = 1024
    n_adducts: int = 12
    dropout: float = 0.08
    drop_path: float = 0.0
    use_grad_ckpt: bool = True
    use_sheaf_ckpt: bool = False

    @classmethod
    def from_preset(cls, name: str = "apex74") -> "CycleSheafV3Config":
        """Factory for standard (`apex74`) and deep Modal-L4 (`deep`) pretraining presets."""
        key = (name or "apex74").strip().lower()
        if key == "deep":
            return cls(
                n_spec_layers=6,
                n_sheaf_layers=6,
                n_bcca_rec_layers=3,
                n_iso_layers=4,
                n_flow_layers=4,
                bcca_t_warm=4,
                bcca_t_grad=4,
                bcca_max_t=10,
                dropout=0.10,
                drop_path=0.08,
                use_grad_ckpt=True,
                use_sheaf_ckpt=True,
            )
        return cls()


def _drop_path(res: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    """Per-sample stochastic depth scaling during training."""
    if not training or drop_prob <= 0.0:
        return res
    keep = 1.0 - drop_prob
    shape = (res.shape[0],) + (1,) * (res.ndim - 1)
    mask = res.new_empty(shape).bernoulli_(keep)
    return res * (mask / keep)


class RMSNorm(nn.Module):
    """Root Mean Square normalization computed safely in fp32."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block with Tensor Core friendly hidden dimension."""

    def __init__(self, d: int, hidden: int = 1408, dropout: float = 0.08):
        super().__init__()
        self.w12 = nn.Linear(d, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, g = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(u * F.silu(g)))


class ExactFp64MassEncoder(nn.Module):
    """Continuous fp64 mass + centered mass defect + Kendrick slope encoder."""

    def __init__(self, out_dim: int, n_macro: int = 20, n_defect: int = 14):
        super().__init__()
        self.register_buffer("w_macro", torch.logspace(-3.5, 0.4, n_macro, dtype=torch.float64) * 2.0 * math.pi)
        self.register_buffer("w_defect", (2.0 ** torch.arange(n_defect, dtype=torch.float64)) * 2.0 * math.pi)
        in_dim = 2 * (n_macro + n_defect) + 3
        self.net = nn.Sequential(nn.Linear(in_dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim), RMSNorm(out_dim))

    def forward(self, mass: torch.Tensor, ref_mass: Optional[torch.Tensor] = None) -> torch.Tensor:
        m = mass.double().clamp(min=0.0).unsqueeze(-1)
        ref = torch.full_like(m, 500.0) if ref_mass is None else ref_mass.double().unsqueeze(-1).clamp(min=1.0)
        c_def = m - torch.round(m)
        feats = torch.cat(
            [
                torch.log1p(m),
                m / ref,
                c_def / (m.clamp(min=10.0) / 100.0),
                torch.sin(m * self.w_macro),
                torch.cos(m * self.w_macro),
                torch.sin(c_def * self.w_defect),
                torch.cos(c_def * self.w_defect),
            ],
            dim=-1,
        ).to(self.net[0].weight.dtype)
        return self.net(feats)


# ==============================================================================
# FUSED GQA DIFFERENTIAL & CROSS ATTENTION BLOCKS
# ==============================================================================
class GQADiffSelfAttnBlock(nn.Module):
    """4:1 Grouped-Query Differential Self-Attention block with safe finite key masking."""

    def __init__(self, d: int, n_q: int = 8, n_kv: int = 2, ffn_h: int = 1408, idx: int = 0, dropout: float = 0.08, drop_path: float = 0.0):
        super().__init__()
        assert d % n_q == 0 and n_q % n_kv == 0
        self.n_q, self.n_kv, self.groups = n_q, n_kv, n_q // n_kv
        self.d_h = d // n_q
        self.drop_path = drop_path
        self.norm1 = RMSNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, n_kv * self.d_h, bias=False)
        self.wv = nn.Linear(d, n_kv * self.d_h, bias=False)
        self.q_norm = RMSNorm(self.d_h)
        self.k_norm = RMSNorm(self.d_h)
        self.sub_norm = RMSNorm(self.d_h)
        self.wo = nn.Linear(d, d, bias=False)

        lam_init = 0.8 - 0.6 * math.exp(-0.3 * idx)
        self.lam_logit = nn.Parameter(torch.full((n_q,), math.log(lam_init / (1.0 - lam_init))))
        self.register_buffer("lam_init", torch.tensor(lam_init))
        self.norm2 = RMSNorm(d)
        self.ffn = SwiGLU(d, hidden=ffn_h, dropout=dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, attn_bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, d = x.shape
        xn = self.norm1(x)
        q = self.q_norm(self.wq(xn).view(B, L, self.n_q, self.d_h)).transpose(1, 2)
        k = self.k_norm(self.wk(xn).view(B, L, self.n_kv, self.d_h)).transpose(1, 2)
        v = self.wv(xn).view(B, L, self.n_kv, self.d_h).transpose(1, 2)
        q1, q2 = q.chunk(2, dim=-1)
        k1, k2 = k.chunk(2, dim=-1)

        # Strict finite masking so padded keys cannot be unmasked by positive attn_bias or yield NaN in softmax
        kmask_4d = mask.unsqueeze(1).unsqueeze(2)
        key_pen = torch.where(kmask_4d, 0.0, -1e4).to(q.dtype)
        m1 = key_pen if attn_bias is None else attn_bias.to(q.dtype).masked_fill(~kmask_4d, -1e4)
        k1, k2, v = k1.to(q1.dtype), k2.to(q2.dtype), v.to(q1.dtype)
        o1 = F.scaled_dot_product_attention(q1, k1, v, attn_mask=m1, enable_gqa=True)
        o2 = F.scaled_dot_product_attention(q2, k2, v, attn_mask=key_pen, enable_gqa=True)

        lam = (torch.sigmoid(self.lam_logit) * 0.9).view(1, self.n_q, 1, 1).to(o1.dtype)
        out = self.sub_norm(o1 - lam * o2) * (1.0 - self.lam_init.to(o1.dtype))
        out = self.wo(out.transpose(1, 2).contiguous().view(B, L, d))
        mf = mask.unsqueeze(-1).to(x.dtype)
        x = (x + _drop_path(out.to(x.dtype), self.drop_path, self.training)) * mf
        x = (x + _drop_path(self.ffn(self.norm2(x)).to(x.dtype), self.drop_path, self.training)) * mf
        return x


class GQACrossAttnBlock(nn.Module):
    """Fused GQA Cross-Attention with NaN-free finite key padding mask."""

    def __init__(self, d: int, n_q: int = 8, n_kv: int = 2, dropout: float = 0.08):
        super().__init__()
        assert d % n_q == 0 and n_q % n_kv == 0
        self.n_q, self.n_kv, self.groups = n_q, n_kv, n_q // n_kv
        self.d_h = d // n_q
        self.nq, self.nk = RMSNorm(d), RMSNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, n_kv * self.d_h, bias=False)
        self.wv = nn.Linear(d, n_kv * self.d_h, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, kv: torch.Tensor, mask_q: torch.Tensor, mask_kv: torch.Tensor) -> torch.Tensor:
        B, Lq, d = x.shape
        Lk = kv.size(1)
        xn, kvn = self.nq(x), self.nk(kv)
        q = self.wq(xn).view(B, Lq, self.n_q, self.d_h).transpose(1, 2)
        k = self.wk(kvn).view(B, Lk, self.n_kv, self.d_h).transpose(1, 2).to(q.dtype)
        v = self.wv(kvn).view(B, Lk, self.n_kv, self.d_h).transpose(1, 2).to(q.dtype)
        kv_pen = torch.where(mask_kv.unsqueeze(1).unsqueeze(2), 0.0, -1e4).to(q.dtype)
        c_out = F.scaled_dot_product_attention(q, k, v, attn_mask=kv_pen, enable_gqa=True)
        c_out = self.wo(c_out.transpose(1, 2).contiguous().view(B, Lq, d))
        return self.drop(c_out).to(x.dtype) * mask_q.unsqueeze(-1).to(x.dtype)


# ==============================================================================
# 1. HYPERSPEC ENCODER V3 (CROSS-POLARITY TRIAD HYPEREDGES + SHANNON MULTI-CE)
# ==============================================================================
class HyperSpecEncoderV3(nn.Module):
    """Multi-CE, multi-polarity MS/MS encoder with complementary 3-peak triad hyperedges."""

    def __init__(self, cfg: CycleSheafV3Config):
        super().__init__()
        d = cfg.d
        self.top_p = cfg.top_p
        self.mz_enc = ExactFp64MassEncoder(d // 2)
        self.nl_enc = ExactFp64MassEncoder(d // 2)
        self.adduct_emb = nn.Embedding(cfg.n_adducts, 64)
        self.mode_emb = nn.Embedding(3, 32)
        self.peak_in = nn.Sequential(nn.Linear(d + 10, d), nn.SiLU(), nn.Linear(d, d), RMSNorm(d))
        self.cond_net = nn.Sequential(nn.Linear(64 + 32 + 4, d), nn.SiLU(), nn.Linear(d, d), RMSNorm(d))
        self.pair_bias = nn.Sequential(nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, cfg.n_q_heads))
        self.layers = nn.ModuleList(
            [
                GQADiffSelfAttnBlock(
                    d,
                    cfg.n_q_heads,
                    cfg.n_kv_heads,
                    cfg.ffn_h,
                    idx=i,
                    dropout=cfg.dropout,
                    drop_path=cfg.drop_path * (i + 1) / max(1, cfg.n_spec_layers),
                )
                for i in range(cfg.n_spec_layers)
            ]
        )

    def forward(self, spec: Dict[str, torch.Tensor], delta_c: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        mz = spec["mz"].clamp(min=0.0)
        intens = spec["intens"]
        pm = spec["peak_mask"]
        prec_mz = spec["prec_mz"].clamp(min=0.0)
        m0 = spec["neutral_m0"].clamp(min=1.0)
        adduct_id = spec["adduct_id"].clamp(0, self.adduct_emb.num_embeddings - 1)
        mode_id = spec["mode_id"].clamp(0, 2)
        B, K, N = mz.shape

        # Shannon-information weight W_s per spectrum
        i_f = intens.float().clamp(min=0.0) * pm.float()
        tic = i_f.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        p_norm = i_f / tic
        n_pk = pm.float().sum(dim=-1).clamp(min=1.0)
        h_s = -(p_norm * torch.log(p_norm.clamp(min=1e-8))).sum(dim=-1) / torch.log(n_pk + 1.0).clamp(min=1e-4)
        w_s = torch.sqrt(n_pk.clamp(max=40.0)) * (0.4 + 0.6 * h_s) * spec["spec_mask"].float()
        w_s = w_s / w_s.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        # Select Top-P peaks across ALL K spectra -> [B, P]
        P = min(self.top_p, K * N)
        score_sel = (i_f.sqrt() * w_s.unsqueeze(-1)).reshape(B, K * N).masked_fill(~pm.reshape(B, K * N), -1.0)
        top_v, top_idx = torch.topk(score_sel, k=P, dim=-1)
        mask_p = top_v > 0.0

        def _g(t: torch.Tensor) -> torch.Tensor:
            return torch.gather(t.reshape(B, K * N), 1, top_idx)

        def _g_spec(t: torch.Tensor) -> torch.Tensor:
            return torch.gather(t, 1, top_idx // N)

        mz_p = _g(mz) * mask_p.to(mz.dtype)
        int_p = _g(i_f)
        prec_p = _g_spec(prec_mz)
        nl_p = (prec_p - mz_p).clamp(min=0.0) * mask_p.float()
        ce_p = _g_spec(spec["ce_ev"])
        mode_p = _g_spec(mode_id)
        tic_p = _g(i_f / tic)
        iso = spec.get("iso_wit", torch.zeros(B, K, N, 2, device=mz.device, dtype=torch.float32))
        iso1_p, iso2_p = _g(iso[..., 0]), _g(iso[..., 1])

        # Peak-derived M+1 (13C) and M+2 (34S/37Cl/81Br) isotopic witnesses (fp32 fast, test-time consistent!)
        mz_pf = mz_p.float()
        dm_iso = mz_pf.unsqueeze(-2) - mz_pf.unsqueeze(-1)  # [B, P, P]: mz_j - mz_i
        same_pol_iso = (mode_p.unsqueeze(-1) == mode_p.unsqueeze(-2)) & mask_p.unsqueeze(-1) & mask_p.unsqueeze(-2) & (mode_p.unsqueeze(-1) > 0)
        valid_ratio = (int_p.unsqueeze(-2) <= int_p.unsqueeze(-1) * 1.1) & (int_p.unsqueeze(-1) > 1e-6)
        rel_j = (int_p.unsqueeze(-2) / int_p.unsqueeze(-1).clamp(min=1e-6)).clamp(0.0, 1.0)
        m1_mask = same_pol_iso & valid_ratio & ((dm_iso - 1.00335).abs() <= 0.015)
        m2_mask = same_pol_iso & valid_ratio & (((dm_iso - 1.9970).abs() <= 0.014) | ((dm_iso - 2.0055).abs() <= 0.012))
        m1_peak = (rel_j * m1_mask.float()).max(dim=-1).values
        m2_peak = (rel_j * m2_mask.float()).max(dim=-1).values
        iso1_p = torch.maximum(iso1_p, m1_peak.float())
        iso2_p = torch.maximum(iso2_p, m2_peak.float())

        # Same-polarity and cross-polarity 3-peak triad closure (PAD mode_p==0 and i==j strictly excluded!)
        m_sign = torch.where(mode_p == 1, 1.0, torch.where(mode_p == 2, -1.0, 0.0))
        neut_p = mz_pf - m_sign * M_H
        sum_neut = neut_p.unsqueeze(-1) + neut_p.unsqueeze(-2)
        valid_modes = mode_p > 0
        off_diag_p = ~torch.eye(P, dtype=torch.bool, device=mz.device).unsqueeze(0)
        vp = mask_p.unsqueeze(-1) & mask_p.unsqueeze(-2) & off_diag_p
        same_pol_triad = ((sum_neut - m0.float().view(B, 1, 1)).abs() <= 0.020) & vp & valid_modes.unsqueeze(-1) & valid_modes.unsqueeze(-2)
        xpol_triad = same_pol_triad & (mode_p.unsqueeze(-1) != mode_p.unsqueeze(-2))
        triad_same = (same_pol_triad.float() * int_p.unsqueeze(1)).max(dim=-1).values
        triad_xpol = (xpol_triad.float() * int_p.unsqueeze(1)).max(dim=-1).values

        ref_p = m0.view(B, 1).expand(B, P)
        f_mz, f_nl = self.mz_enc(mz_p, ref_p), self.nl_enc(nl_p, ref_p)
        sc = torch.stack(
            [
                int_p,
                int_p.sqrt(),
                torch.log1p(100.0 * int_p) / 5.0,
                tic_p,
                ce_p.float() / 100.0,
                m_sign,
                triad_same,
                triad_xpol,
                iso1_p,
                iso2_p,
            ],
            dim=-1,
        ).to(f_mz.dtype)
        H = self.peak_in(torch.cat([f_mz, f_nl, sc], dim=-1))

        # Global experimental condition vector c_exp [B, d] (+ optional TTT-Energy delta_c)
        add_e = (self.adduct_emb(adduct_id) * w_s.unsqueeze(-1)).sum(dim=1)
        mod_e = (self.mode_emb(mode_id) * w_s.unsqueeze(-1)).sum(dim=1)
        mean_ce = (spec["ce_ev"].float() * w_s).sum(dim=1) / 100.0
        max_ce = (spec["ce_ev"].float() * spec["spec_mask"].float()).max(dim=1).values / 100.0
        has_dual = ((mode_id == 1).any(dim=1) & (mode_id == 2).any(dim=1)).float()
        c_exp = self.cond_net(
            torch.cat(
                [add_e, mod_e, torch.stack([mean_ce, max_ce, has_dual, torch.log1p(m0.float()) / 8.0], dim=-1).to(add_e.dtype)],
                dim=-1,
            )
        )
        if delta_c is not None:
            c_exp = c_exp + delta_c.to(c_exp.dtype)
        H = (H + c_exp.unsqueeze(1)) * mask_p.unsqueeze(-1).to(H.dtype)

        # Pairwise physics attention bias [B, n_q, P, P]
        dm = mz_pf.unsqueeze(-1) - mz_pf.unsqueeze(-2)
        d_ce = (ce_p.float().unsqueeze(-1) - ce_p.float().unsqueeze(-2)) / 100.0
        same_m = ((mode_p.unsqueeze(-1) == mode_p.unsqueeze(-2)) & valid_modes.unsqueeze(-1)).float()
        pb = self.pair_bias(
            torch.stack(
                [
                    torch.log1p(dm.abs()) / 7.0,
                    dm - torch.round(dm),
                    (dm > 0.002).float(),
                    d_ce,
                    same_m,
                ],
                dim=-1,
            ).to(H.dtype)
        ).permute(0, 3, 1, 2)
        pb = pb.masked_fill(~(mask_p.unsqueeze(-1) & mask_p.unsqueeze(-2)).unsqueeze(1), 0.0)

        for layer in self.layers:
            H = layer(H, mask_p, attn_bias=pb)

        w_top = int_p.sqrt() * mask_p.float()
        w_top = w_top / w_top.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        z_spec = (H.float() * w_top.unsqueeze(-1)).sum(dim=1).to(H.dtype)
        return {"H_spec": H, "z_spec": z_spec, "c_exp": c_exp, "mz_p": mz_p, "w_p": w_top, "mask_p": mask_p, "int_p": int_p}


# ==============================================================================
# 2. QUANTUM-GATED ADAPTIVE CELLULAR SHEAF MOLECULE ENCODER (AdaSheaf v3)
# ==============================================================================
class QuantumGatedAdaSheafLayer(nn.Module):
    """HyperNetwork-modulated adaptive cellular sheaf message passing over atoms & bond cuts."""

    def __init__(self, d: int, r_sheaf: int = 24, ffn_h: int = 1024, dropout: float = 0.08, drop_path: float = 0.0):
        super().__init__()
        self.d, self.r, self.drop_path = d, r_sheaf, drop_path
        self.norm_a, self.norm_b = RMSNorm(d), RMSNorm(d)
        self.hyper_u = nn.Sequential(nn.Linear(2 * d, d // 2), nn.SiLU(), nn.Linear(d // 2, d + r_sheaf))
        self.hyper_v = nn.Sequential(nn.Linear(2 * d, d // 2), nn.SiLU(), nn.Linear(d // 2, d + r_sheaf))
        self.to_r, self.from_r = nn.Linear(d, r_sheaf, bias=False), nn.Linear(r_sheaf, d, bias=False)
        self.conductance = nn.Linear(2 * d, 1)
        self.bond_upd = nn.Sequential(nn.Linear(3 * d, d), nn.SiLU(), nn.Linear(d, d))
        self.ffn_a = SwiGLU(d, hidden=ffn_h, dropout=dropout)
        self.ffn_b = SwiGLU(d, hidden=ffn_h, dropout=dropout)
        self.na2, self.nb2 = RMSNorm(d), RMSNorm(d)
        self.ls = nn.Parameter(torch.full((d,), 0.1))

    def forward(self, X_a, X_b, bond_u, bond_v, c_exp_bm, atom_mask, bond_mask):
        BM, A, d = X_a.shape
        E = X_b.size(1)
        xa, xb = self.norm_a(X_a), self.norm_b(X_b)
        bu = bond_u.clamp(0, A - 1)
        bv = bond_v.clamp(0, A - 1)
        hu = torch.gather(xa, 1, bu.unsqueeze(-1).expand(BM, E, d))
        hv = torch.gather(xa, 1, bv.unsqueeze(-1).expand(BM, E, d))
        c_e = c_exp_bm.unsqueeze(1).expand(BM, E, d)
        bc_cat = torch.cat([xb, c_e], dim=-1)

        gu_d, gu_r = self.hyper_u(bc_cat).split([d, self.r], dim=-1)
        gv_d, gv_r = self.hyper_v(bc_cat).split([d, self.r], dim=-1)
        tu = hu * (1.0 + 0.3 * torch.tanh(gu_d)) + self.from_r(self.to_r(hu) * torch.tanh(gu_r))
        tv = hv * (1.0 + 0.3 * torch.tanh(gv_d)) + self.from_r(self.to_r(hv) * torch.tanh(gv_r))

        bm_f = bond_mask.unsqueeze(-1).to(X_a.dtype)
        w_e = (0.2 + 1.8 * torch.sigmoid(self.conductance(bc_cat))) * bm_f.to(bc_cat.dtype)
        # Perform sparse scatter aggregation strictly in fp32 to prevent Float/Half mismatch and fp16 overflow
        tu_f, tv_f, w_ef = tu.float(), tv.float(), w_e.float()
        agg = torch.zeros((BM, A, d), device=X_a.device, dtype=torch.float32)
        w_deg = torch.zeros((BM, A, 1), device=X_a.device, dtype=torch.float32)
        agg.scatter_add_(1, bu.unsqueeze(-1).expand(BM, E, d), (tv_f - tu_f) * w_ef)
        agg.scatter_add_(1, bv.unsqueeze(-1).expand(BM, E, d), (tu_f - tv_f) * w_ef)
        w_deg.scatter_add_(1, bu.unsqueeze(-1), w_ef)
        w_deg.scatter_add_(1, bv.unsqueeze(-1), w_ef)

        am_f = atom_mask.unsqueeze(-1).to(X_a.dtype)
        ls = self.ls.to(X_a.dtype)
        X_a = (X_a + _drop_path(ls * (agg / w_deg.clamp(min=1e-4)).to(X_a.dtype), self.drop_path, self.training)) * am_f
        X_a = (X_a + _drop_path(ls * self.ffn_a(self.na2(X_a)).to(X_a.dtype), self.drop_path, self.training)) * am_f
        X_b = (X_b + _drop_path(ls * self.bond_upd(torch.cat([xb, tu.to(xb.dtype), tv.to(xb.dtype)], dim=-1)).to(X_b.dtype), self.drop_path, self.training)) * bm_f.to(X_b.dtype)
        X_b = (X_b + _drop_path(ls * self.ffn_b(self.nb2(X_b)).to(X_b.dtype), self.drop_path, self.training)) * bm_f.to(X_b.dtype)
        return X_a, X_b


class AdaSheafMolEncoderV3(nn.Module):
    """Conditioned molecular encoder combining atomic/EHT features and explicit bond-cut half-masses."""

    def __init__(self, cfg: CycleSheafV3Config):
        super().__init__()
        d = cfg.d
        self.use_sheaf_ckpt = cfg.use_sheaf_ckpt
        self.atom_in = nn.Sequential(nn.Linear(16, d), nn.SiLU(), nn.Linear(d, d), RMSNorm(d))
        self.ml_enc, self.mr_enc = ExactFp64MassEncoder(d // 2), ExactFp64MassEncoder(d // 2)
        self.bond_in = nn.Sequential(nn.Linear(d + 10, d), nn.SiLU(), nn.Linear(d, d), RMSNorm(d))
        self.layers = nn.ModuleList(
            [
                QuantumGatedAdaSheafLayer(
                    d, cfg.r_sheaf, 1024, cfg.dropout, drop_path=cfg.drop_path * (i + 1) / max(1, cfg.n_sheaf_layers)
                )
                for i in range(cfg.n_sheaf_layers)
            ]
        )

    def forward(self, mol_b: Dict[str, torch.Tensor], c_exp_bm: torch.Tensor, ref_m0_bm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        X_a = self.atom_in(mol_b["atom_feat"].to(c_exp_bm.dtype)) * mol_b["atom_mask"].unsqueeze(-1).to(c_exp_bm.dtype)
        E = mol_b["bond_feat"].size(1)
        ref_e = ref_m0_bm.unsqueeze(-1).expand(-1, E)
        X_b = self.bond_in(
            torch.cat(
                [self.ml_enc(mol_b["cut_m_left"], ref_e).to(X_a.dtype), self.mr_enc(mol_b["cut_m_right"], ref_e).to(X_a.dtype), mol_b["bond_feat"].to(X_a.dtype)],
                dim=-1,
            )
        )
        X_b = X_b * mol_b["bond_mask"].unsqueeze(-1).to(X_b.dtype)
        for layer in self.layers:
            if self.use_sheaf_ckpt and self.training and torch.is_grad_enabled():
                X_a, X_b = checkpoint(
                    layer, X_a, X_b, mol_b["bond_u"], mol_b["bond_v"], c_exp_bm, mol_b["atom_mask"], mol_b["bond_mask"],
                    use_reentrant=False,
                )
            else:
                X_a, X_b = layer(X_a, X_b, mol_b["bond_u"], mol_b["bond_v"], c_exp_bm, mol_b["atom_mask"], mol_b["bond_mask"])
        return X_a, X_b


# ==============================================================================
# 3. FUSED GQA EQUILIBRIUM MASS-GATED PEAK <-> BOND-CUT CROSS-ATTENTION (BCCA V3)
# ==============================================================================
class GQAMassGatedBCCABlock(nn.Module):
    """Bidirectional Peak <-> Bond-Cut GQA cross-attention weighted by Gaussian mass alignment."""

    def __init__(self, d: int, n_q: int = 8, n_kv: int = 2, ffn_h: int = 1024, dropout: float = 0.08):
        super().__init__()
        self.n_q, self.n_kv, self.groups, self.d_h = n_q, n_kv, n_q // n_kv, d // n_q
        self.np1, self.ne1 = RMSNorm(d), RMSNorm(d)
        self.qp = nn.Linear(d, d, bias=False)
        self.ke = nn.Linear(d, n_kv * self.d_h, bias=False)
        self.ve = nn.Linear(d, n_kv * self.d_h, bias=False)
        self.qe = nn.Linear(d, d, bias=False)
        self.kp = nn.Linear(d, n_kv * self.d_h, bias=False)
        self.vp = nn.Linear(d, n_kv * self.d_h, bias=False)
        self.qn, self.kn = RMSNorm(self.d_h), RMSNorm(self.d_h)
        self.op, self.oe = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.phys_alpha = nn.Parameter(torch.full((n_q,), 2.0))
        self.ffn_p, self.ffn_e = SwiGLU(d, ffn_h, dropout), SwiGLU(d, ffn_h, dropout)
        self.np2, self.ne2 = RMSNorm(d), RMSNorm(d)

    def forward(self, H_p, X_e, log_g, mask_p, mask_e):
        BM, P, d = H_p.shape
        E = X_e.size(1)
        hp, xe = self.np1(H_p), self.ne1(X_e)
        phys_b = log_g.unsqueeze(1) * self.phys_alpha.clamp(0.0, 6.0).view(1, self.n_q, 1, 1).to(log_g.dtype)

        # Peak -> Bond-Cut
        q = self.qn(self.qp(hp).view(BM, P, self.n_q, self.d_h)).transpose(1, 2)
        k = self.kn(self.ke(xe).view(BM, E, self.n_kv, self.d_h)).transpose(1, 2).to(q.dtype)
        v = self.ve(xe).view(BM, E, self.n_kv, self.d_h).transpose(1, 2).to(q.dtype)
        m_e = phys_b.to(q.dtype).masked_fill(~mask_e.unsqueeze(1).unsqueeze(2), -1e4)
        up = self.op(F.scaled_dot_product_attention(q, k, v, attn_mask=m_e, enable_gqa=True).transpose(1, 2).contiguous().view(BM, P, d))

        # Bond-Cut -> Peak
        q2 = self.qn(self.qe(xe).view(BM, E, self.n_q, self.d_h)).transpose(1, 2)
        k2 = self.kn(self.kp(hp).view(BM, P, self.n_kv, self.d_h)).transpose(1, 2).to(q2.dtype)
        v2 = self.vp(hp).view(BM, P, self.n_kv, self.d_h).transpose(1, 2).to(q2.dtype)
        m_p = phys_b.transpose(-1, -2).to(q2.dtype).masked_fill(~mask_p.unsqueeze(1).unsqueeze(2), -1e4)
        ue = self.oe(F.scaled_dot_product_attention(q2, k2, v2, attn_mask=m_p, enable_gqa=True).transpose(1, 2).contiguous().view(BM, E, d))

        mp, me = mask_p.unsqueeze(-1).to(H_p.dtype), mask_e.unsqueeze(-1).to(X_e.dtype)
        H_p = (H_p + up.to(H_p.dtype)) * mp
        H_p = (H_p + self.ffn_p(self.np2(H_p)).to(H_p.dtype)) * mp
        X_e = (X_e + ue.to(X_e.dtype)) * me
        X_e = (X_e + self.ffn_e(self.ne2(X_e)).to(X_e.dtype)) * me
        return H_p, X_e


class EquilibriumBCCACoreV3(nn.Module):
    """Weight-tied Equilibrium BCCA with warmup cycles, grad checkpointing, and eval halting."""

    def __init__(self, cfg: CycleSheafV3Config):
        super().__init__()
        self.use_ckpt = cfg.use_grad_ckpt
        self.default_t_warm = cfg.bcca_t_warm
        self.default_t_grad = cfg.bcca_t_grad
        self.default_max_t = cfg.bcca_max_t
        self.blocks = nn.ModuleList(
            [GQAMassGatedBCCABlock(cfg.d, cfg.n_q_heads, cfg.n_kv_heads, 1024, cfg.dropout) for _ in range(cfg.n_bcca_rec_layers)]
        )
        self.gate_p = nn.Linear(3 * cfg.d, cfg.d)
        nn.init.constant_(self.gate_p.bias, -1.5)
        self.gate_e = nn.Linear(3 * cfg.d, cfg.d)
        nn.init.constant_(self.gate_e.bias, -1.5)
        self.anch_p = nn.Parameter(torch.full((cfg.d,), 0.2))
        self.anch_e = nn.Parameter(torch.full((cfg.d,), 0.2))
        self.np, self.ne = RMSNorm(cfg.d), RMSNorm(cfg.d)
        self.register_buffer("dh", torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float32) * M_H)

    def _log_mass_gate(
        self,
        mz_p: torch.Tensor,
        m_left: torch.Tensor,
        m_right: torch.Tensor,
        in_ring: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        p_f = mz_p.float().unsqueeze(-1).unsqueeze(-1)
        dh = self.dh
        err = torch.minimum(
            (p_f - (m_left.float().unsqueeze(1).unsqueeze(-1) + dh)).abs().min(dim=-1).values,
            (p_f - (m_right.float().unsqueeze(1).unsqueeze(-1) + dh)).abs().min(dim=-1).values,
        )
        log_g = torch.log(torch.exp(-0.5 * (err / 0.015).pow(2)) + 1e-3)
        if in_ring is not None:
            log_g = torch.where(in_ring.bool().unsqueeze(1), torch.full_like(log_g, math.log(1e-3)), log_g)
        return log_g

    def _cycle(self, H_p, X_e, H_ev, E_ev, log_g, mask_p, mask_e):
        Up, Ue = H_p, X_e
        for blk in self.blocks:
            Up, Ue = blk(Up, Ue, log_g, mask_p, mask_e)
        gp = torch.sigmoid(self.gate_p(torch.cat([H_p, Up.to(H_p.dtype), H_ev.to(H_p.dtype)], dim=-1))).to(H_p.dtype)
        ge = torch.sigmoid(self.gate_e(torch.cat([X_e, Ue.to(X_e.dtype), E_ev.to(X_e.dtype)], dim=-1))).to(X_e.dtype)
        Hn = self.np((1.0 - gp) * H_p + gp * (Up.to(H_p.dtype) + self.anch_p.to(H_p.dtype) * H_ev.to(H_p.dtype))) * mask_p.unsqueeze(-1).to(H_p.dtype)
        En = self.ne((1.0 - ge) * X_e + ge * (Ue.to(X_e.dtype) + self.anch_e.to(X_e.dtype) * E_ev.to(X_e.dtype))) * mask_e.unsqueeze(-1).to(X_e.dtype)
        return Hn, En

    def forward(
        self,
        H_ev,
        E_ev,
        mz_p,
        m_left,
        m_right,
        mask_p,
        mask_e,
        t_warm: Optional[int] = None,
        t_grad: Optional[int] = None,
        max_t: Optional[int] = None,
        in_ring: Optional[torch.Tensor] = None,
    ):
        tw = self.default_t_warm if t_warm is None else t_warm
        tg = self.default_t_grad if t_grad is None else t_grad
        mt = self.default_max_t if max_t is None else max_t
        log_g = self._log_mass_gate(mz_p, m_left, m_right, in_ring=in_ring).to(H_ev.dtype)
        H_p, X_e = H_ev, E_ev
        if self.training:
            with torch.no_grad():
                for _ in range(tw):
                    H_p, X_e = self._cycle(H_p, X_e, H_ev, E_ev, log_g, mask_p, mask_e)
            for _ in range(tg):
                if self.use_ckpt and torch.is_grad_enabled():
                    H_p, X_e = checkpoint(self._cycle, H_p, X_e, H_ev, E_ev, log_g, mask_p, mask_e, use_reentrant=False)
                else:
                    H_p, X_e = self._cycle(H_p, X_e, H_ev, E_ev, log_g, mask_p, mask_e)
        else:
            for t in range(mt):
                Hn, En = self._cycle(H_p, X_e, H_ev, E_ev, log_g, mask_p, mask_e)
                rel_p = (Hn - H_p).norm() / Hn.norm().clamp(min=1e-6)
                rel_e = (En - X_e).norm() / En.norm().clamp(min=1e-6)
                H_p, X_e = Hn, En
                if t >= 4 and rel_p < 2e-3 and rel_e < 2e-3:
                    break
        return H_p, X_e


# ==============================================================================
# 4. FORMULA-CONSTRAINED DISCRETE BOND-FLOW DECODER (ZERO-ANALOG CLASS 3!)
# ==============================================================================
class BondFlowDecoder(nn.Module):
    """
    Zero-Analog Formula-Constrained Discrete Graph Flow Decoder:
      - Heavy atom types [B, A] are fixed by solved formula.
      - Denoises symmetric bond-order matrix A_t -> logits [B, A, A, 5] (NONE,1,2,3,AROM)
        with differentiable valence conservation & GQA cross-attention to spectra.
    """

    def __init__(self, cfg: CycleSheafV3Config):
        super().__init__()
        d = cfg.d
        self.register_buffer("max_val", ATOM_MAX_VALENCE)
        self.register_buffer("bo_orders", torch.tensor([0.0, 1.0, 2.0, 3.0, 1.5], dtype=torch.float32))
        self.atom_emb = nn.Embedding(12, d)
        self.atom_slot_emb = nn.Embedding(96, d)
        self.bond_emb = nn.Embedding(6, cfg.n_q_heads)  # 0..4 + 5=MASK
        self.time_mlp = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.self_layers = nn.ModuleList(
            [
                GQADiffSelfAttnBlock(
                    d,
                    cfg.n_q_heads,
                    cfg.n_kv_heads,
                    1024,
                    idx=i,
                    dropout=cfg.dropout,
                    drop_path=cfg.drop_path * (i + 1) / max(1, cfg.n_flow_layers),
                )
                for i in range(cfg.n_flow_layers)
            ]
        )
        self.cross_layers = nn.ModuleList([GQACrossAttnBlock(d, cfg.n_q_heads, cfg.n_kv_heads, dropout=cfg.dropout) for _ in range(cfg.n_flow_layers)])
        self.pair_u = nn.Linear(d, d // 2, bias=False)
        self.pair_v = nn.Linear(d, d // 2, bias=False)
        self.bond_head = nn.Sequential(nn.Linear(d // 2, d // 4), nn.SiLU(), nn.Linear(d // 4, 5))
        with torch.no_grad():
            self.bond_head[2].bias.copy_(torch.tensor([1.0, -0.2, -0.5, -0.8, -0.4]))

    def forward(self, atom_types, noisy_adj, atom_mask, t_flow, H_spec, mask_p):
        B, A = atom_types.shape
        edge_valid = atom_mask.unsqueeze(-1) & atom_mask.unsqueeze(-2)
        diag = torch.eye(A, dtype=torch.bool, device=atom_types.device).unsqueeze(0)
        b_bias = self.bond_emb(noisy_adj.clamp(0, 5)).permute(0, 3, 1, 2)
        b_bias = b_bias.masked_fill(~(edge_valid & ~diag).unsqueeze(1), 0.0)

        t_emb = self.time_mlp(t_flow.view(B, 1, 1).to(self.time_mlp[0].weight.dtype))
        emb_a = self.atom_emb(atom_types.clamp(0, 11)).to(t_emb.dtype)
        slot_idx = torch.arange(A, device=atom_types.device).clamp(0, 95)
        emb_slot = self.atom_slot_emb(slot_idx).unsqueeze(0).to(t_emb.dtype)
        x = (emb_a + emb_slot + t_emb) * atom_mask.unsqueeze(-1).to(t_emb.dtype)
        h_kv = H_spec.to(x.dtype)
        for s_layer, c_layer in zip(self.self_layers, self.cross_layers):
            x = s_layer(x, atom_mask, attn_bias=b_bias)
            x = (x + 0.3 * c_layer(x, h_kv, atom_mask, mask_p)) * atom_mask.unsqueeze(-1).to(x.dtype)

        # Native bf16 pairwise matmuls -> cast only final logits to fp32 for valence & softmax stability
        pu = self.pair_u(x)
        pv = self.pair_v(x)
        pair = pu.unsqueeze(2) * pv.unsqueeze(1) + pv.unsqueeze(2) * pu.unsqueeze(1)
        raw_logits = self.bond_head(pair)
        with torch.amp.autocast(x.device.type, enabled=False):
            logits = raw_logits.float().masked_fill(diag.unsqueeze(-1), 0.0)
            probs = F.softmax(logits, dim=-1)
            exp_bo = (probs * self.bo_orders).sum(dim=-1)
            off_diag = (~diag).float()
            exp_deg = (exp_bo * off_diag * atom_mask.float().unsqueeze(1)).sum(dim=-1)
            max_v = self.max_val[atom_types.clamp(0, 11)]
            n_val = atom_mask.float().sum(dim=-1).clamp(min=1.0)
            has_multi = (n_val > 1.5).float()
            over_pen = (F.relu(exp_deg - max_v) * atom_mask.float()).sum(dim=-1) / n_val
            iso_pen = ((F.relu(1.0 - exp_deg) * atom_mask.float()).sum(dim=-1) / n_val) * has_multi
            valence_pen = (over_pen + 0.35 * iso_pen).mean()
        return logits, valence_pen

    @torch.no_grad()
    def sample_adjacency(
        self,
        atom_types,
        atom_mask,
        H_spec,
        mask_p,
        n_steps: int = 16,
        enforce_valence: bool = True,
    ) -> torch.Tensor:
        """Iterative confidence-guided symmetric discrete bond-flow decoding from MASK=5 with optional valence masking."""
        B, A = atom_types.shape
        dev = atom_types.device
        diag = torch.eye(A, dtype=torch.bool, device=dev).unsqueeze(0)
        valid_pair = atom_mask.unsqueeze(1) & atom_mask.unsqueeze(2) & (~diag)
        adj = torch.where(
            valid_pair,
            torch.full((B, A, A), 5, dtype=torch.long, device=dev),
            torch.zeros((B, A, A), dtype=torch.long, device=dev),
        )
        triu_mask = torch.triu(torch.ones((A, A), dtype=torch.bool, device=dev), diagonal=1).unsqueeze(0)
        triu_valid = valid_pair & triu_mask
        total_pairs = triu_valid.sum(dim=(1, 2))
        if B == 0 or int(total_pairs.max().item()) == 0:
            return adj

        max_v = self.max_val[atom_types.clamp(0, 11)].float()
        deg = torch.zeros((B, A), dtype=torch.float32, device=dev)
        bo_orders_cpu = self.bo_orders.detach().cpu().tolist()
        max_v_cpu = max_v.detach().cpu().numpy()
        deg_cpu = np.zeros((B, A), dtype=np.float32) if enforce_valence else None
        adj_cpu = adj.detach().cpu().numpy() if enforce_valence else None
        total_pairs_list = total_pairs.detach().cpu().tolist()

        for step in range(max(1, int(n_steps))):
            t_val = 1.0 - (step / float(max(1, n_steps)))
            t_flow = torch.full((B,), t_val, device=dev, dtype=torch.float32)
            logits, _ = self.forward(atom_types, adj, atom_mask, t_flow, H_spec, mask_p)
            logits_f = logits.float()

            if enforce_valence:
                rem_val = (max_v - deg).clamp(min=0.0)
                pair_rem = torch.minimum(rem_val.unsqueeze(2), rem_val.unsqueeze(1))
                allowed_bo = self.bo_orders.view(1, 1, 1, 5) <= (pair_rem.unsqueeze(-1) + 1e-6)
                masked_logits = logits_f.masked_fill(~allowed_bo, -1e9)
            else:
                masked_logits = logits_f

            preds = masked_logits.argmax(dim=-1)
            probs = F.softmax(masked_logits, dim=-1).max(dim=-1).values
            still_masked = (adj == 5) & triu_valid
            if not still_masked.any():
                break

            is_last = step == max(1, int(n_steps)) - 1
            if not enforce_valence:
                if is_last:
                    commit = still_masked
                else:
                    frac = 1.0 - 0.5 * (1.0 + math.cos(math.pi * float(step + 1) / float(n_steps)))
                    n_rem = int(still_masked.sum(dim=(1, 2)).max().item())
                    n_tot = int(total_pairs.max().item())
                    already = max(0, n_tot - n_rem)
                    target_c = math.ceil(n_tot * frac)
                    k_keep = max(1, target_c - already)
                    scores = probs.masked_fill(~still_masked, -1.0).view(B, -1)
                    _, topk_i = torch.topk(scores, k=min(k_keep, scores.size(1)), dim=-1)
                    commit = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, topk_i, True).view(B, A, A) & still_masked
                upd = torch.where(commit, preds, adj)
                adj = torch.where(triu_mask, upd, upd.transpose(1, 2))
                adj.masked_fill_(~valid_pair, 0)
                continue

            # Sequential valence-safe commitment per sample so simultaneous edges never overshoot atom max_val
            assert deg_cpu is not None and adj_cpu is not None
            frac = 1.0 if is_last else (1.0 - 0.5 * (1.0 + math.cos(math.pi * float(step + 1) / float(n_steps))))
            preds_cpu = preds.detach().cpu().numpy()
            probs_cpu = probs.detach().cpu().numpy()
            still_cpu = still_masked.detach().cpu().numpy()
            logits_cpu = masked_logits.detach().cpu().numpy() if is_last else None

            for b_i in range(B):
                ii, jj = np.where(still_cpu[b_i])
                n_rem = len(ii)
                if n_rem == 0:
                    continue
                n_tot = int(total_pairs_list[b_i])
                already = n_tot - n_rem
                k_step = n_rem if is_last else max(1, math.ceil(n_tot * frac) - already)
                sc_b = probs_cpu[b_i, ii, jj]
                order = np.argsort(-sc_b)
                committed = 0
                for idx_o in order:
                    if not is_last and committed >= k_step:
                        break
                    u = int(ii[idx_o])
                    v = int(jj[idx_o])
                    rem_u = float(max_v_cpu[b_i, u] - deg_cpu[b_i, u])
                    rem_v = float(max_v_cpu[b_i, v] - deg_cpu[b_i, v])
                    rem_pair = min(rem_u, rem_v)
                    bo_cls = int(preds_cpu[b_i, u, v])
                    bo_val = float(bo_orders_cpu[bo_cls])
                    if bo_val > rem_pair + 1e-6:
                        if not is_last:
                            continue
                        assert logits_cpu is not None
                        lg_uv = logits_cpu[b_i, u, v]
                        best_cls = 0
                        best_lg = float(lg_uv[0])
                        for cand_cls in (1, 2, 3, 4):
                            if float(bo_orders_cpu[cand_cls]) <= rem_pair + 1e-6 and float(lg_uv[cand_cls]) > best_lg:
                                best_lg = float(lg_uv[cand_cls])
                                best_cls = cand_cls
                        bo_cls = best_cls
                        bo_val = float(bo_orders_cpu[bo_cls])
                    adj_cpu[b_i, u, v] = bo_cls
                    adj_cpu[b_i, v, u] = bo_cls
                    if bo_val > 0.0:
                        deg_cpu[b_i, u] += bo_val
                        deg_cpu[b_i, v] += bo_val
                    committed += 1

            adj = torch.from_numpy(adj_cpu).to(device=dev, dtype=torch.long)
            adj.masked_fill_(~valid_pair, 0)
            deg = torch.from_numpy(deg_cpu).to(device=dev, dtype=torch.float32)

        return adj


_ATOM_TYPE_TO_Z = {1: 6, 2: 7, 3: 8, 4: 15, 5: 16, 6: 9, 7: 17, 8: 35, 9: 53, 10: 6, 11: 6}


def bond_matrix_to_rdkit_smiles(atom_types_1d, atom_mask_1d, adj_2d) -> Optional[str]:
    """Convert predicted discrete atom types + symmetric bond-order matrix into a sanitized single-component SMILES."""
    try:
        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")
        at = atom_types_1d.detach().cpu().numpy() if torch.is_tensor(atom_types_1d) else np.asarray(atom_types_1d)
        am = atom_mask_1d.detach().cpu().numpy().astype(bool) if torch.is_tensor(atom_mask_1d) else np.asarray(atom_mask_1d, dtype=bool)
        adj = adj_2d.detach().cpu().numpy() if torch.is_tensor(adj_2d) else np.asarray(adj_2d)

        valid_idx = np.where(am)[0]
        if len(valid_idx) == 0:
            return None

        rw = Chem.RWMol()
        idx_map: Dict[int, int] = {}
        for orig_i in valid_idx.tolist():
            z = _ATOM_TYPE_TO_Z.get(int(at[orig_i]))
            if z is None:
                return None
            idx_map[orig_i] = rw.AddAtom(Chem.Atom(z))

        bond_map = {
            1: Chem.BondType.SINGLE,
            2: Chem.BondType.DOUBLE,
            3: Chem.BondType.TRIPLE,
            4: Chem.BondType.AROMATIC,
        }
        n_v = len(valid_idx)
        for p_i in range(n_v):
            u = int(valid_idx[p_i])
            for p_j in range(p_i + 1, n_v):
                v = int(valid_idx[p_j])
                bo = int(adj[u, v])
                if bo == 0:
                    continue
                btype = bond_map.get(bo)
                if btype is None:
                    return None
                rw.AddBond(idx_map[u], idx_map[v], btype)
                if bo == 4:
                    rw.GetAtomWithIdx(idx_map[u]).SetIsAromatic(True)
                    rw.GetAtomWithIdx(idx_map[v]).SetIsAromatic(True)

        mol = rw.GetMol()
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        Chem.SanitizeMol(mol)
        if len(Chem.GetMolFrags(mol)) != 1:
            return None
        return Chem.MolToSmiles(mol, isomericSmiles=False)
    except Exception:
        return None


# ==============================================================================
# 5. FULL UNIFIED MODEL: CycleSheafMSv3 ("ApexMS-74M") + JEPA + TTT-ENERGY
# ==============================================================================
class IsoDiffArenaV3(nn.Module):
    """Cross-Isomer Comparative Differential Attention over M same-formula candidates."""

    def __init__(self, cfg: CycleSheafV3Config):
        super().__init__()
        d = cfg.d
        self.diff_proj = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), RMSNorm(d))
        self.mol_pool_proj = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), RMSNorm(d))
        self.cand_layers = nn.ModuleList(
            [
                GQADiffSelfAttnBlock(
                    d,
                    cfg.n_q_heads,
                    cfg.n_kv_heads,
                    cfg.ffn_h,
                    idx=i,
                    dropout=cfg.dropout,
                    drop_path=cfg.drop_path * (i + 1) / max(1, cfg.n_iso_layers),
                )
                for i in range(cfg.n_iso_layers)
            ]
        )
        self.final_norm = RMSNorm(d)
        self.score_head = nn.Linear(d, 1)

    def forward(
        self,
        H_p_bm,
        w_p,
        mask_cand,
        B: int,
        M: int,
        X_a_bm: Optional[torch.Tensor] = None,
        atom_mask_bm: Optional[torch.Tensor] = None,
        X_b_bm: Optional[torch.Tensor] = None,
        bond_mask_bm: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        P, d = H_p_bm.size(1), H_p_bm.size(2)
        H = H_p_bm.view(B, M, P, d)
        cm = mask_cand.float().view(B, M, 1, 1)
        n_other = (cm.sum(dim=1, keepdim=True) - cm).clamp(min=1.0)
        others = ((H * cm).sum(dim=1, keepdim=True) - H * cm) / n_other
        has_other = (cm.sum(dim=1, keepdim=True) - cm) > 0.5
        delta = torch.where(has_other, H - others, torch.zeros_like(H))
        delta_H = self.diff_proj(torch.cat([H, delta], dim=-1))
        cv = (delta_H.float() * w_p.view(B, 1, P, 1)).sum(dim=2).to(H.dtype)
        if X_a_bm is not None and X_b_bm is not None and atom_mask_bm is not None and bond_mask_bm is not None:
            am_f = atom_mask_bm.float().unsqueeze(-1)
            bm_f = bond_mask_bm.float().unsqueeze(-1)
            xa_pool = ((X_a_bm.float() * am_f).sum(dim=1) / am_f.sum(dim=1).clamp(min=1.0)).view(B, M, d).to(H.dtype)
            xb_pool = ((X_b_bm.float() * bm_f).sum(dim=1) / bm_f.sum(dim=1).clamp(min=1.0)).view(B, M, d).to(H.dtype)
            cv = cv + 0.5 * self.mol_pool_proj(torch.cat([xa_pool, xb_pool], dim=-1))
        for layer in self.cand_layers:
            cv = layer(cv, mask_cand)
        cv = self.final_norm(cv)
        with torch.amp.autocast(cv.device.type, enabled=False):
            scores = F.linear(cv.float(), self.score_head.weight.float(), self.score_head.bias.float()).squeeze(-1)
        return scores.masked_fill(~mask_cand, -1e4), cv


class CycleSheafMSv3(nn.Module):
    """Unified ApexMS-74M Bidirectional Molecular-Spectral Foundation Architecture."""

    def __init__(self, cfg: Optional[CycleSheafV3Config] = None):
        super().__init__()
        self.cfg = cfg or CycleSheafV3Config()
        d = self.cfg.d
        self.ojasx_enabled = False
        self.register_buffer("iupac_masses", IUPAC_MASSES)

        self.spec_enc = HyperSpecEncoderV3(self.cfg)
        self.mol_enc = AdaSheafMolEncoderV3(self.cfg)
        self.bcca_core = EquilibriumBCCACoreV3(self.cfg)
        self.iso_arena = IsoDiffArenaV3(self.cfg)
        self.bond_flow = BondFlowDecoder(self.cfg)

        self.fwd_cleave_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.fwd_diff_spec_head = nn.Linear(2 * d, self.cfg.diff_spec_bins)
        self.jepa_world_pred = nn.Sequential(
            nn.Linear(2 * d + self.cfg.edit_emb_dim, d), RMSNorm(d), nn.SiLU(), nn.Linear(d, d)
        )
        self.edit_action_emb = nn.Embedding(self.cfg.n_edit_classes, self.cfg.edit_emb_dim)

        self.inv_axis_head = nn.Linear(2 * d, 4)
        self.inv_edit_head = nn.Linear(2 * d, self.cfg.n_edit_classes)
        self.inv_delta_formula_head = nn.Linear(2 * d, 10)
        self.inv_site_q = nn.Linear(2 * d, d)
        self.inv_src_site = nn.Linear(2 * d, 1)
        self.inv_dst_site = nn.Linear(2 * d, 1)
        self.formula_m0_enc = ExactFp64MassEncoder(d)
        self.formula_m0_gate = nn.Linear(d, d)
        nn.init.zeros_(self.formula_m0_gate.weight)
        nn.init.zeros_(self.formula_m0_gate.bias)
        self.elem_heads = nn.ModuleList([nn.Linear(d, mc + 1) for mc in ELEM_MAX_COUNTS])
        self.phys_rerank_gate = nn.Linear(4, 1)
        nn.init.zeros_(self.phys_rerank_gate.weight)
        nn.init.zeros_(self.phys_rerank_gate.bias)
        max_bins = max(ELEM_MAX_COUNTS) + 1
        self.register_buffer("_elem_bins", torch.arange(max_bins, dtype=torch.float32))
        with torch.no_grad():
            for idx_e, head in enumerate(self.elem_heads):
                bins_e = torch.arange(ELEM_MAX_COUNTS[idx_e] + 1, dtype=torch.float32)
                # Mild uniform tail decay across all 10 elements (zero bias against halogens/P/S/dark chemistry)
                head.bias.copy_(-0.015 * bins_e)

    def count_params_by_pillar(self) -> Dict[str, int]:
        """Exact parameter count broken down by architectural pillar."""
        spec_p = sum(p.numel() for p in self.spec_enc.parameters())
        mol_p = sum(p.numel() for p in self.mol_enc.parameters())
        bcca_p = sum(p.numel() for p in self.bcca_core.parameters())
        iso_p = sum(p.numel() for p in self.iso_arena.parameters())
        total_p = sum(p.numel() for p in self.parameters())
        heads_p = total_p - (spec_p + mol_p + bcca_p + iso_p)
        return {
            "1_HyperSpecEncoderV3": spec_p,
            "2_AdaSheafMolEncoderV3": mol_p,
            "3_EquilibriumBCCACoreV3": bcca_p,
            "4_IsoDiffArenaV3": iso_p,
            "5_DualDecoders_JEPA_Formula": heads_p,
            "TOTAL": total_p,
        }

    def enable_ojasx(self, verbose: bool = True) -> Dict[str, bool]:
        """Compile compute-heavy transformer/sheaf/BCCA blocks with OjasX v0.20.0 (`ojasx3`)."""
        status: Dict[str, bool] = {}
        try:
            import ojasx3
        except Exception as exc:
            if verbose:
                print(f"[ojasx3] Unavailable ({exc}); keeping vanilla PyTorch.", flush=True)
            self.ojasx_enabled = False
            return {"ojasx3_imported": False}

        def _try_compile_list(name: str, mlist: nn.ModuleList) -> nn.ModuleList:
            try:
                out = nn.ModuleList([ojasx3.compile(m) for m in mlist])
                status[name] = True
                return out
            except Exception as exc:
                status[name] = False
                if verbose:
                    print(f"[ojasx3] {name} compile skipped ({exc}); using eager.", flush=True)
                return mlist

        self.spec_enc.layers = _try_compile_list("spec_enc.layers", self.spec_enc.layers)
        self.mol_enc.layers = _try_compile_list("mol_enc.layers", self.mol_enc.layers)
        self.bcca_core.blocks = _try_compile_list("bcca_core.blocks", self.bcca_core.blocks)
        self.iso_arena.cand_layers = _try_compile_list("iso_arena.cand_layers", self.iso_arena.cand_layers)
        self.bond_flow.self_layers = _try_compile_list("bond_flow.self_layers", self.bond_flow.self_layers)
        self.bond_flow.cross_layers = _try_compile_list("bond_flow.cross_layers", self.bond_flow.cross_layers)
        try:
            self.jepa_world_pred = ojasx3.compile(self.jepa_world_pred)
            status["jepa_world_pred"] = True
        except Exception as exc:
            status["jepa_world_pred"] = False
            if verbose:
                print(f"[ojasx3] jepa_world_pred skipped ({exc}).", flush=True)

        self.ojasx_enabled = any(status.values())
        if verbose:
            print(f"[ojasx3 v{getattr(ojasx3, '__version__', '?')}] compile status: {status}", flush=True)
        return status

    def _formula_physics_per_sample(self, z_spec: torch.Tensor, neutral_m0: torch.Tensor):
        with torch.amp.autocast(z_spec.device.type, enabled=False):
            m0_emb = self.formula_m0_enc(neutral_m0.float().clamp(min=0.0)).to(z_spec.dtype)
            z_form = z_spec + self.formula_m0_gate(m0_emb.to(self.formula_m0_gate.weight.dtype)).to(z_spec.dtype)
            zf = z_form.float()
            elem_logits, exp_c = [], []
            for head, mc in zip(self.elem_heads, ELEM_MAX_COUNTS):
                lg = F.linear(zf, head.weight.float(), head.bias.float())
                elem_logits.append(lg)
                bins = self._elem_bins[: mc + 1]
                exp_c.append((F.softmax(lg, dim=-1) * bins).sum(dim=-1))
            exp_counts = torch.stack(exp_c, dim=-1)
            c, h, n, _, p, _, f, cl, br, i = exp_counts.unbind(dim=-1)
            exp_rdbe = c - (h + f + cl + br + i) / 2.0 + (n + p) / 2.0 + 1.0
            rdbe_ps = torch.sin(math.pi * exp_rdbe).pow(2) + F.relu(-exp_rdbe)
            mass_err = (exp_counts * self.iupac_masses).sum(dim=-1) - neutral_m0.float()
        return elem_logits, exp_counts, mass_err, rdbe_ps

    def _formula_physics(self, z_spec: torch.Tensor, neutral_m0: torch.Tensor):
        elem_logits, exp_counts, mass_err, rdbe_ps = self._formula_physics_per_sample(z_spec, neutral_m0)
        return elem_logits, exp_counts, mass_err, rdbe_ps.mean()

    def adapt_at_test_time(self, spec: Dict[str, torch.Tensor], n_steps: int = 5, lr: float = 0.05) -> torch.Tensor:
        """TTT-Energy: batch-size-invariant per-molecule physics adaptation (`delta_c`) with frozen model weights."""
        B = spec["neutral_m0"].size(0)
        dev_type = spec["neutral_m0"].device.type
        delta_c = torch.zeros((B, self.cfg.d), device=spec["neutral_m0"].device, dtype=torch.float32, requires_grad=True)
        with torch.enable_grad(), torch.amp.autocast(dev_type, enabled=False):
            for _ in range(n_steps):
                s_out = self.spec_enc(spec, delta_c=delta_c)
                _, _, mass_err, rdbe_ps = self._formula_physics_per_sample(s_out["z_spec"], spec["neutral_m0"])
                energy = (
                    F.huber_loss(mass_err, torch.zeros_like(mass_err), delta=0.5, reduction="sum")
                    + 0.5 * rdbe_ps.sum()
                    + 0.15 * delta_c.pow(2).mean(dim=-1).sum()
                )
                grad = torch.autograd.grad(energy, delta_c)[0]
                delta_c = (delta_c - lr * grad.clamp(-2.0, 2.0)).detach().requires_grad_(True)
        return delta_c.detach()

    def _compute_phys_rerank_features(
        self,
        spec: Dict[str, torch.Tensor],
        flat: Dict[str, torch.Tensor],
        fwd_cleave: torch.Tensor,
        cand_mask: torch.Tensor,
        B: int,
        M: int,
    ) -> torch.Tensor:
        """Compute fp32 physics cleavage, neutral-loss TIC, peak coverage, and relative margin [B, M, 4]."""
        dev = fwd_cleave.device
        with torch.amp.autocast(dev.type, enabled=False):
            mz_p = spec["mz"].float().reshape(B, -1)
            int_p = spec["intens"].float().clamp(min=0.0).reshape(B, -1)
            mask_p = spec["peak_mask"].bool().reshape(B, -1)
            K, N = spec["mz"].shape[1], spec["mz"].shape[2]
            mode_p = spec["mode_id"].unsqueeze(-1).expand(B, K, N).reshape(B, -1)
            m_sign = torch.where(mode_p == 1, 1.0, torch.where(mode_p == 2, -1.0, 0.0))
            m0 = spec["neutral_m0"].float().view(B, 1)

            w_raw = int_p * mask_p.float()
            w_int = w_raw / w_raw.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            neut_p = (mz_p - m_sign * M_H).clamp(min=0.0)
            nl_p = (m0 - neut_p).clamp(min=0.0)

            E = flat["cut_m_left"].size(-1)
            bm_all = flat["bond_mask"].view(B, M, E).float()
            bf_key = "bond_in" if "bond_in" in flat else ("bond_feat" if "bond_feat" in flat else None)
            if bf_key is not None:
                acyc_m = bm_all * (flat[bf_key][:, :, 2].view(B, M, E).float() < 0.5).float()
            else:
                acyc_m = bm_all
            p_clv_all = fwd_cleave.float() * acyc_m
            ml_all = flat["cut_m_left"].float().view(B, M, E)
            mr_all = flat["cut_m_right"].float().view(B, M, E)

            P_all = mz_p.size(1)
            neut_e = neut_p.view(B, 1, P_all, 1)
            nl_e = nl_p.view(B, 1, P_all, 1)
            mp_e = mask_p.view(B, 1, P_all, 1)
            w_int_u = w_int.unsqueeze(1)

            f1_chunks: List[torch.Tensor] = []
            f2_chunks: List[torch.Tensor] = []
            f3_chunks: List[torch.Tensor] = []
            chunk_m = 32 if M > 32 else M
            for s_m in range(0, M, chunk_m):
                e_m = min(M, s_m + chunk_m)
                m_c = e_m - s_m
                ml_e = ml_all[:, s_m:e_m].unsqueeze(2)
                mr_e = mr_all[:, s_m:e_m].unsqueeze(2)
                p_clv_c = p_clv_all[:, s_m:e_m].unsqueeze(2)
                acyc_c = acyc_m[:, s_m:e_m].unsqueeze(2) > 0.5
                valid_pe = (mp_e & acyc_c).float()

                err_frag = torch.full((B, m_c, P_all, E), 1e6, device=dev, dtype=torch.float32)
                err_nl = torch.full((B, m_c, P_all, E), 1e6, device=dev, dtype=torch.float32)
                for dh in (-M_H, 0.0, M_H):
                    err_frag = torch.minimum(err_frag, torch.minimum((neut_e - (ml_e + dh)).abs(), (neut_e - (mr_e + dh)).abs()))
                    err_nl = torch.minimum(err_nl, torch.minimum((nl_e - (ml_e + dh)).abs(), (nl_e - (mr_e + dh)).abs()))

                frag_match_pe = torch.exp(-0.5 * (err_frag / 0.025).pow(2)) * valid_pe
                nl_match_pe = torch.exp(-0.5 * (err_nl / 0.025).pow(2)) * valid_pe

                peak_hit = (frag_match_pe * p_clv_c).max(dim=-1).values
                nl_hit = (nl_match_pe * p_clv_c).max(dim=-1).values
                f1_chunks.append((peak_hit * w_int_u).sum(dim=-1))
                f2_chunks.append((nl_hit * w_int_u).sum(dim=-1))
                f3_chunks.append(((peak_hit > 0.25).float() * w_int_u).sum(dim=-1))

            f1_cleave_tic = torch.cat(f1_chunks, dim=1)
            f2_nl_tic = torch.cat(f2_chunks, dim=1)
            f3_peak_cov = torch.cat(f3_chunks, dim=1)

            cm_f = cand_mask.float()
            f1_mean = (f1_cleave_tic * cm_f).sum(dim=-1, keepdim=True) / cm_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            f4_rel_margin = (f1_cleave_tic - f1_mean) * cm_f
            return torch.stack([f1_cleave_tic, f2_nl_tic, f3_peak_cov, f4_rel_margin], dim=-1) * cm_f.unsqueeze(-1)

    def forward_class2_arena(
        self,
        spec: Dict[str, torch.Tensor],
        cand_mols: Dict[str, torch.Tensor],
        cand_mask: torch.Tensor,
        use_ttt: bool = False,
        return_zoom_cache: bool = False,
    ):
        delta_c = self.adapt_at_test_time(spec) if (use_ttt and not self.training) else None
        grad_ctx = contextlib.nullcontext() if self.training else torch.no_grad()
        with grad_ctx:
            s_out = self.spec_enc(spec, delta_c=delta_c)
            B, M = cand_mask.shape
            P, d = s_out["H_spec"].size(1), self.cfg.d
            flat = {k: v.reshape(B * M, *v.shape[2:]) for k, v in cand_mols.items()}
            bf_key = "bond_in" if "bond_in" in flat else ("bond_feat" if "bond_feat" in flat else None)
            c_bm = s_out["c_exp"].unsqueeze(1).expand(B, M, d).reshape(B * M, d)
            m0_bm = spec["neutral_m0"].unsqueeze(1).expand(B, M).reshape(B * M)

            Hp_bm = s_out["H_spec"].unsqueeze(1).expand(B, M, P, d).reshape(B * M, P, d)
            mz_bm = s_out["mz_p"].unsqueeze(1).expand(B, M, P).reshape(B * M, P)
            mp_bm = s_out["mask_p"].unsqueeze(1).expand(B, M, P).reshape(B * M, P)
            if (not self.training) and (B * M > 256):
                chunk_sz = 256
                xa_parts, hp_parts, xb_parts = [], [], []
                for s_i in range(0, B * M, chunk_sz):
                    e_i = min(B * M, s_i + chunk_sz)
                    f_ch = {k: v[s_i:e_i] for k, v in flat.items()}
                    in_ring_ch = (f_ch[bf_key][:, :, 2] >= 0.5) if bf_key is not None else None
                    xa_c, xb_c = self.mol_enc(f_ch, c_bm[s_i:e_i], m0_bm[s_i:e_i])
                    hp_c, xbe_c = self.bcca_core(
                        Hp_bm[s_i:e_i], xb_c, mz_bm[s_i:e_i],
                        f_ch["cut_m_left"], f_ch["cut_m_right"], mp_bm[s_i:e_i], f_ch["bond_mask"],
                        in_ring=in_ring_ch,
                    )
                    xa_parts.append(xa_c)
                    hp_parts.append(hp_c)
                    xb_parts.append(xbe_c)
                X_a = torch.cat(xa_parts, dim=0)
                Hp_eq = torch.cat(hp_parts, dim=0)
                Xb_eq = torch.cat(xb_parts, dim=0)
            else:
                X_a, X_b = self.mol_enc(flat, c_bm, m0_bm)
                in_ring_all = (flat[bf_key][:, :, 2] >= 0.5) if bf_key is not None else None
                Hp_eq, Xb_eq = self.bcca_core(
                    Hp_bm, X_b, mz_bm, flat["cut_m_left"], flat["cut_m_right"], mp_bm, flat["bond_mask"],
                    in_ring=in_ring_all,
                )

            arena_scores, cand_vec = self.iso_arena(
                Hp_eq,
                s_out["w_p"],
                cand_mask,
                B,
                M,
                X_a_bm=X_a,
                atom_mask_bm=flat["atom_mask"],
                X_b_bm=Xb_eq,
                bond_mask_bm=flat["bond_mask"],
            )
            with torch.amp.autocast(Xb_eq.device.type, enabled=False):
                fwd_cleave_logits = F.linear(
                    F.silu(F.linear(Xb_eq.float(), self.fwd_cleave_head[0].weight.float(), self.fwd_cleave_head[0].bias.float())),
                    self.fwd_cleave_head[2].weight.float(),
                    self.fwd_cleave_head[2].bias.float(),
                ).view(B, M, -1)
            fwd_cleave = torch.sigmoid(fwd_cleave_logits)
            phys_feats = self._compute_phys_rerank_features(spec, flat, fwd_cleave, cand_mask, B, M)
            with torch.amp.autocast(arena_scores.device.type, enabled=False):
                phys_delta = F.linear(
                    phys_feats.float(),
                    self.phys_rerank_gate.weight.float(),
                    self.phys_rerank_gate.bias.float(),
                ).squeeze(-1) * cand_mask.float()
                arena_scores = (arena_scores.float() + phys_delta).masked_fill(~cand_mask, -1e4)
            elem_logits, exp_counts, mass_err, rdbe_ps = self._formula_physics_per_sample(s_out["z_spec"], spec["neutral_m0"])
            out = {
                "arena_scores": arena_scores,
                "cand_vec": cand_vec,
                "fwd_cleave": fwd_cleave,
                "fwd_cleave_logits": fwd_cleave_logits,
                "phys_feats": phys_feats,
                "phys_cleave_tic": phys_feats[..., 0],
                "elem_logits": elem_logits,
                "exp_counts": exp_counts,
                "mass_err_da": mass_err,
                "rdbe_loss": rdbe_ps.mean(),
                "rdbe_ps": rdbe_ps,
                "z_spec": s_out["z_spec"],
                "c_exp": s_out["c_exp"],
                "H_spec": s_out["H_spec"],
                "mask_p": s_out["mask_p"],
                "w_p": s_out["w_p"],
            }
            if return_zoom_cache:
                out["_zoom_cache"] = (X_a, Hp_eq, Xb_eq, flat)
            return out

    def forward_class2_arena_zoom(
        self,
        spec: Dict[str, torch.Tensor],
        cand_mols: Dict[str, torch.Tensor],
        cand_mask: torch.Tensor,
        top_k: int = 20,
        use_ttt: bool = False,
    ):
        """Two-stage coarse-to-fine isomer arena re-scoring over top-k candidates."""
        out = self.forward_class2_arena(spec, cand_mols, cand_mask, use_ttt=use_ttt, return_zoom_cache=True)
        B, M = cand_mask.shape
        X_a, Hp_eq, Xb_eq, flat = out.pop("_zoom_cache")
        if M <= top_k:
            out["arena_scores_zoom"] = out["arena_scores"]
            return out

        k_sel = min(int(top_k), M)
        coarse_scores = out["arena_scores"].float()
        coarse_top, top_idx = torch.topk(coarse_scores, k=k_sel, dim=-1)
        sub_mask = torch.gather(cand_mask, 1, top_idx)

        def _gather_bm(t_bm: torch.Tensor) -> torch.Tensor:
            t_view = t_bm.view(B, M, *t_bm.shape[1:])
            idx_exp = top_idx.view(B, k_sel, *([1] * (t_view.ndim - 2))).expand(B, k_sel, *t_view.shape[2:])
            return torch.gather(t_view, 1, idx_exp).reshape(B * k_sel, *t_bm.shape[1:])

        grad_ctx = contextlib.nullcontext() if self.training else torch.no_grad()
        with grad_ctx:
            fine_raw, _ = self.iso_arena(
                _gather_bm(Hp_eq),
                out["w_p"],
                sub_mask,
                B,
                k_sel,
                X_a_bm=_gather_bm(X_a),
                atom_mask_bm=_gather_bm(flat["atom_mask"]),
                X_b_bm=_gather_bm(Xb_eq),
                bond_mask_bm=_gather_bm(flat["bond_mask"]),
            )
            sub_phys_feats = torch.gather(out["phys_feats"], 1, top_idx.unsqueeze(-1).expand(B, k_sel, 4))
            with torch.amp.autocast(fine_raw.device.type, enabled=False):
                sub_delta = F.linear(
                    sub_phys_feats.float(),
                    self.phys_rerank_gate.weight.float(),
                    self.phys_rerank_gate.bias.float(),
                ).squeeze(-1)
                if float(self.phys_rerank_gate.weight.detach().abs().max().item()) < 1e-6:
                    sub_delta = sub_delta + 0.15 * sub_phys_feats[..., 0].float()
            fine_top = (fine_raw.float() + sub_delta) * sub_mask.float()
            blended_top = 0.45 * coarse_top + 0.55 * fine_top

            in_top = torch.zeros_like(cand_mask).scatter_(1, top_idx, True)
            non_top_valid = cand_mask & (~in_top)
            non_top_scores = coarse_scores.masked_fill(~non_top_valid, -1e9)
            has_non_top = non_top_valid.any(dim=-1, keepdim=True)
            non_top_max = torch.where(
                has_non_top,
                non_top_scores.max(dim=-1, keepdim=True).values,
                torch.zeros((B, 1), device=coarse_scores.device, dtype=coarse_scores.dtype),
            )
            min_top_valid = blended_top.masked_fill(~sub_mask, 1e9).min(dim=-1, keepdim=True).values
            shift = torch.where(has_non_top, (non_top_max + 1.0 - min_top_valid).clamp(min=0.0), torch.zeros_like(min_top_valid))
            shifted_top = (blended_top + shift).masked_fill(~sub_mask, -1e4)
            zoom_scores = coarse_scores.clone().scatter(1, top_idx, shifted_top).masked_fill(~cand_mask, -1e4)

        out["arena_scores_zoom"] = zoom_scores
        return out

    def forward_perturbation_jepa(
        self,
        spec_src: Dict[str, torch.Tensor],
        spec_dst: Dict[str, torch.Tensor],
        mol_src: Dict[str, torch.Tensor],
        edit_id: torch.Tensor,
        s_dst_precomputed: Optional[Dict[str, torch.Tensor]] = None,
    ):
        s0 = self.spec_enc(spec_src)
        s1 = s_dst_precomputed if s_dst_precomputed is not None else self.spec_enc(spec_dst)
        X_a, _ = self.mol_enc(mol_src, s1["c_exp"], spec_src["neutral_m0"])
        am_f = mol_src["atom_mask"].unsqueeze(-1).to(X_a.dtype)
        z_mol0 = (X_a * am_f).sum(dim=1) / am_f.sum(dim=1).clamp(min=1.0)

        edit_emb = self.edit_action_emb(edit_id.clamp(0, self.cfg.n_edit_classes - 1)).to(X_a.dtype)
        z_dst_pred = self.jepa_world_pred(torch.cat([s0["z_spec"], z_mol0, edit_emb], dim=-1))

        dz = torch.cat([s1["z_spec"], s1["z_spec"] - s0["z_spec"]], dim=-1)
        am = mol_src["atom_mask"]
        with torch.amp.autocast(dz.device.type, enabled=False):
            dz_f = dz.float()
            A = X_a.size(1)
            site_q = F.linear(dz_f, self.inv_site_q.weight.float(), self.inv_site_q.bias.float())
            atom_ctx = torch.cat([X_a.float(), site_q.unsqueeze(1).expand(-1, A, -1)], dim=-1)
            return {
                "z_dst_pred": z_dst_pred.float(),
                "z_dst_true": s1["z_spec"].float(),
                "axis_logits": F.linear(dz_f, self.inv_axis_head.weight.float(), self.inv_axis_head.bias.float()),
                "edit_logits": F.linear(dz_f, self.inv_edit_head.weight.float(), self.inv_edit_head.bias.float()),
                "delta_formula_pred": F.linear(dz_f, self.inv_delta_formula_head.weight.float(), self.inv_delta_formula_head.bias.float()),
                "delta_spec_pred": F.linear(dz_f, self.fwd_diff_spec_head.weight.float(), self.fwd_diff_spec_head.bias.float()),
                "src_site": F.linear(atom_ctx, self.inv_src_site.weight.float(), self.inv_src_site.bias.float()).squeeze(-1).clamp(-50, 50).masked_fill(~am, -50.0),
                "dst_site": F.linear(atom_ctx, self.inv_dst_site.weight.float(), self.inv_dst_site.bias.float()).squeeze(-1).clamp(-50, 50).masked_fill(~am, -50.0),
            }


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CycleSheafMSv3().to(dev)
    counts = model.count_params_by_pillar()
    n_p = counts["TOTAL"]
    print(f"[CycleSheaf-MS v3 ApexMS-74M] Device={dev} | Total params: {n_p / 1e6:.2f} M (~{n_p * 2 / 1e9:.3f} GB bf16)")
    for k, v in counts.items():
        print(f"  - {k}: {v / 1e6:.2f} M")

    B, K, N, M_c, A, E = 2, 3, 24, 6, 20, 28
    spec = {
        "mz": torch.rand(B, K, N, device=dev) * 400 + 50,
        "intens": torch.rand(B, K, N, device=dev),
        "peak_mask": torch.ones(B, K, N, dtype=torch.bool, device=dev),
        "spec_mask": torch.ones(B, K, dtype=torch.bool, device=dev),
        "prec_mz": torch.full((B, K), 350.12, device=dev),
        "neutral_m0": torch.full((B,), 349.11, device=dev),
        "adduct_id": torch.zeros(B, K, dtype=torch.long, device=dev),
        "mode_id": torch.tensor([[1, 1, 2]] * B, device=dev),
        "ce_ev": torch.tensor([[20.0, 40.0, 60.0]] * B, device=dev),
    }
    mols = {
        "atom_feat": torch.randn(B, M_c, A, 16, device=dev),
        "atom_mask": torch.ones(B, M_c, A, dtype=torch.bool, device=dev),
        "bond_feat": torch.randn(B, M_c, E, 10, device=dev),
        "bond_u": torch.randint(0, A, (B, M_c, E), device=dev),
        "bond_v": torch.randint(0, A, (B, M_c, E), device=dev),
        "cut_m_left": torch.rand(B, M_c, E, device=dev) * 200 + 40,
        "cut_m_right": torch.rand(B, M_c, E, device=dev) * 200 + 40,
        "bond_mask": torch.ones(B, M_c, E, dtype=torch.bool, device=dev),
    }
    cm = torch.ones(B, M_c, dtype=torch.bool, device=dev)
    o2 = model.forward_class2_arena(spec, mols, cm)
    o3 = model.forward_perturbation_jepa(spec, spec, {k: v[:, 0] for k, v in mols.items()}, torch.zeros(B, dtype=torch.long, device=dev))
    bf_l, bf_val = model.bond_flow(
        torch.ones(B, A, dtype=torch.long, device=dev),
        torch.full((B, A, A), 5, dtype=torch.long, device=dev),
        mols["atom_mask"][:, 0],
        torch.rand(B, device=dev),
        o2["H_spec"],
        o2["mask_p"],
    )
    loss = o2["arena_scores"].sum() + o2["rdbe_loss"] + o3["z_dst_pred"].pow(2).mean() + bf_l.sum() * 1e-3 + bf_val
    loss.backward()
    assert torch.isfinite(loss), "Non-finite loss!"
    for pname, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {pname}!"

    model.eval()
    o_ttt = model.forward_class2_arena(spec, mols, cm, use_ttt=True)
    assert torch.isfinite(o_ttt["arena_scores"]).all()
    assert not o_ttt["arena_scores"].requires_grad, "Eval TTT leaked autograd graph!"
    spec_b1 = {k: v[:1] for k, v in spec.items()}
    mols_b1 = {k: v[:1] for k, v in mols.items()}
    o_ttt_b1 = model.forward_class2_arena(spec_b1, mols_b1, cm[:1], use_ttt=True)
    ttt_diff = float((o_ttt["arena_scores"][0] - o_ttt_b1["arena_scores"][0]).abs().max().item())
    assert ttt_diff < 1e-4, f"TTT batch-size invariance failed: max_diff={ttt_diff}"
    deep_m = CycleSheafMSv3(CycleSheafV3Config.from_preset("deep")).to(dev)
    deep_p = sum(p.numel() for p in deep_m.parameters())
    deep_o2 = deep_m.forward_class2_arena(spec, mols, cm)
    (deep_o2["arena_scores"].sum() + deep_o2["rdbe_loss"]).backward()
    assert torch.isfinite(deep_o2["arena_scores"]).all(), "Non-finite deep preset arena_scores!"
    print(f"[PASS] Forward + Backward + JEPA + BondFlow + TTT-Energy (no-graph-leak, batch-invariant diff={ttt_diff:.2e}) VERIFIED! (deep preset={deep_p / 1e6:.2f} M params)")
