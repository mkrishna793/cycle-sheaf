"""PhysSpec-ED: Physics-Aware Non-Autoregressive Encoder-Decoder for LC-MS/MS Molecule ID.

Implements:
- ContinuousDecimalEncoder (fp64 mass 0-1500+ Da, circular mass defect, Kendrick slope)
- PhysSpecStem (all 10 adducts, continuous CE, polarity, SNR, timsTOF, directed 18-delta RBFs)
- DirectedPosetDiffBlock (6 layers: QK-RMSNorm, directed pairwise bias, Differential Attention, SwiGLU)
- CrossCEKineticBlock (2 layers: fragment-aligned cross-energy & dual-polarity attention)
- AdductPhysicsRefinementBlock (2 layers, strict fp32: adduct-shifted formula + subformula conservation)
- GraphormerLite (bond-order + 2D shortest-path distance bias) & DeltaSiteLocalizer
- PhysSpecLoss (strict fp32 Stage-1 & Stage-2 physics-aware losses)
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Exact IUPAC 2021 monoisotopic atomic masses [C, H, N, O, P, S, F, Cl, Br, I]
IUPAC_MASSES = torch.tensor(
    [
        12.0000000,
        1.007825032,
        14.003074004,
        15.994914620,
        30.973761998,
        31.972071174,
        18.998403163,
        34.968852682,
        78.918337600,
        126.904471900,
    ],
    dtype=torch.float32,
)

# 18 canonical exact chemical / biosynthetic loss masses (Da)
CHEM_DELTA_CENTERS = torch.tensor(
    [
        1.007825,
        2.015650,
        14.015650,
        15.994915,
        17.026549,
        18.010565,
        27.994915,
        28.031300,
        30.010565,
        42.010565,
        43.989829,
        68.062600,
        79.956815,
        79.966331,
        132.042259,
        146.057909,
        162.052823,
        176.032088,
    ],
    dtype=torch.float32,
)

# 10 competition adducts + unknown (index 10) + pad (index 11)
ADDUCT_LIST = [
    "[M+H]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+Na]+",
    "[M+K]+",
    "[M-H]-",
    "[M-H2O-H]-",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
]
ADDUCT_TO_ID = {a: i for i, a in enumerate(ADDUCT_LIST)}

# Adduct formula deltas [C, H, N, O, P, S, F, Cl, Br, I] relative to neutral parent
ADDUCT_FORMULA_DELTAS = torch.tensor(
    [
        [0, 1, 0, 0, 0, 0, 0, 0, 0, 0],    # [M+H]+
        [0, 4, 1, 0, 0, 0, 0, 0, 0, 0],    # [M+NH4]+
        [0, -1, 0, -1, 0, 0, 0, 0, 0, 0],  # [M-H2O+H]+
        [0, -3, 0, -2, 0, 0, 0, 0, 0, 0],  # [M-2H2O+H]+
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],    # [M+Na]+
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],    # [M+K]+
        [0, -1, 0, 0, 0, 0, 0, 0, 0, 0],   # [M-H]-
        [0, -3, 0, -1, 0, 0, 0, 0, 0, 0],  # [M-H2O-H]-
        [1, 1, 0, 2, 0, 0, 0, 0, 0, 0],    # [M+CH2O2-H]-
        [0, 0, 0, 0, 0, 0, 0, 1, 0, 0],    # [M+Cl]-
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],    # unknown
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],    # pad
    ],
    dtype=torch.float32,
)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)


class ContinuousDecimalEncoder(nn.Module):
    """fp64 continuous mass (0-1500+ Da) + circular centered defect + Kendrick slope."""

    def __init__(self, out_dim: int, n_macro: int = 24, n_defect: int = 15):
        super().__init__()
        self.register_buffer("w_macro", torch.logspace(-3.6, 0.4, n_macro, dtype=torch.float64) * 2.0 * math.pi)
        self.register_buffer("w_defect", (2.0 ** torch.arange(n_defect, dtype=torch.float64)) * 2.0 * math.pi)
        in_dim = 2 * (n_macro + n_defect) + 3
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
            RMSNorm(out_dim),
        )

    def forward(self, mass_fp64: torch.Tensor, ref_mass_fp64: torch.Tensor) -> torch.Tensor:
        m = mass_fp64.double().unsqueeze(-1)
        ref = ref_mass_fp64.double().unsqueeze(-1).clamp(min=1.0)
        centered_defect = m - torch.round(m)
        log_m = torch.log1p(m.clamp(min=0.0))
        ratio = m / ref
        kendrick_slope = centered_defect / (m.clamp(min=10.0) / 100.0)

        macro = torch.cat([torch.sin(m * self.w_macro), torch.cos(m * self.w_macro)], dim=-1)
        fine = torch.cat([torch.sin(centered_defect * self.w_defect), torch.cos(centered_defect * self.w_defect)], dim=-1)
        feats = torch.cat([log_m, ratio, kendrick_slope, macro, fine], dim=-1).to(self.net[0].weight.dtype)
        return self.net(feats)


class PhysSpecStem(nn.Module):
    """Encodes peak m/z, neutral loss, metadata, and compact directed pairwise bias [B, K, H, N, N]."""

    def __init__(self, d: int = 512, n_heads: int = 8, n_adducts: int = 12, sigma: float = 0.0035):
        super().__init__()
        self.n_heads = n_heads
        self.sigma = sigma
        self.mz_enc = ContinuousDecimalEncoder(d // 2)
        self.nl_enc = ContinuousDecimalEncoder(d // 2)
        self.m0_enc = ContinuousDecimalEncoder(d // 4)
        self.adduct_emb = nn.Embedding(n_adducts, 64)
        self.mode_emb = nn.Embedding(3, 32)
        self.ce_proj = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 32))
        self.register_buffer("ce_freqs", torch.tensor([0.05, 0.1, 0.25, 0.5], dtype=torch.float32))

        self.node_proj = nn.Sequential(
            nn.Linear(d + d // 4 + 64 + 32 + 32 + 7, d),
            nn.SiLU(),
            nn.Linear(d, d),
            RMSNorm(d),
        )

        self.register_buffer("centers", CHEM_DELTA_CENTERS)
        # Compact directed pairwise bias: 18 RBFs (down) + 18 RBFs (up) + log_ir + sign + is_dag = 39
        self.pair_bias_proj = nn.Linear(len(CHEM_DELTA_CENTERS) * 2 + 3, n_heads, bias=False)

    def forward(
        self,
        mz: torch.Tensor,
        intens: torch.Tensor,
        prec_mz: torch.Tensor,
        neutral_m0: torch.Tensor,
        adduct_id: torch.Tensor,
        mode_id: torch.Tensor,
        ce_ev: torch.Tensor,
        log_bpi: torch.Tensor,
        is_timstof: torch.Tensor,
        is_stepped: torch.Tensor,
        peak_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, K, N = mz.shape
        ref = neutral_m0.view(B, 1, 1).expand(B, K, N)
        nl = (prec_mz.unsqueeze(-1) - mz).clamp(min=0.0)

        f_mz = self.mz_enc(mz, ref)
        f_nl = self.nl_enc(nl, ref)
        f_m0 = self.m0_enc(ref, ref)

        tic = (intens * peak_mask.float()).sum(dim=-1, keepdim=True).clamp(min=1e-6)
        rel_tic = intens / tic
        i_feats = torch.stack(
            [
                intens.float(),
                torch.sqrt(intens.float().clamp(min=0.0)),
                torch.log1p(intens.float().clamp(min=0.0) * 100.0),
                rel_tic.float(),
                (log_bpi.float() / 20.0).unsqueeze(-1).expand(B, K, N),
                is_timstof.float().unsqueeze(-1).expand(B, K, N),
                is_stepped.float().unsqueeze(-1).expand(B, K, N),
            ],
            dim=-1,
        ).to(f_mz.dtype)

        ce_scaled = ce_ev.float().clamp(min=0.0).unsqueeze(-1) * self.ce_freqs
        ce_feat = self.ce_proj(torch.cat([torch.sin(ce_scaled), torch.cos(ce_scaled)], dim=-1).to(f_mz.dtype))
        ce_feat = ce_feat.unsqueeze(2).expand(B, K, N, -1)

        add_e = self.adduct_emb(adduct_id).unsqueeze(2).expand(B, K, N, -1)
        mod_e = self.mode_emb(mode_id).unsqueeze(2).expand(B, K, N, -1)

        H0 = self.node_proj(torch.cat([f_mz, f_nl, f_m0, add_e, mod_e, ce_feat, i_feats], dim=-1))
        H0 = H0 * peak_mask.unsqueeze(-1).to(H0.dtype)

        # Compact directed pairwise bias [B, K, H, N, N] (64x less VRAM than 5D edge tensor)
        diff = mz.float().unsqueeze(-1) - mz.float().unsqueeze(-2)
        abs_d = diff.abs().unsqueeze(-1)
        rbf = torch.exp(-0.5 * ((abs_d - self.centers) / self.sigma) ** 2)
        down_mask = (diff > 1e-4).float().unsqueeze(-1)
        up_mask = (diff < -1e-4).float().unsqueeze(-1)
        sign = torch.tanh(diff * 10.0).unsqueeze(-1)
        log_ir = (
            torch.log(intens.float().clamp(min=1e-4).unsqueeze(-1))
            - torch.log(intens.float().clamp(min=1e-4).unsqueeze(-2))
        ).clamp(-10.0, 10.0).unsqueeze(-1)

        pair_feats = torch.cat([rbf * down_mask, rbf * up_mask, down_mask, sign, log_ir], dim=-1).to(H0.dtype)
        pair_bias = self.pair_bias_proj(pair_feats).permute(0, 1, 4, 2, 3)  # [B, K, H, N, N]
        return H0, pair_bias


class DirectedPosetDiffBlock(nn.Module):
    """Pre-Norm Transformer block with QK-RMSNorm, directed pairwise bias, and Differential Attention."""

    def __init__(self, d: int = 512, n_heads: int = 8, idx: int = 0):
        super().__init__()
        self.n_heads = n_heads
        self.d_h = d // n_heads
        self.d_sub = self.d_h // 2

        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.q_norm = RMSNorm(self.d_h)
        self.k_norm = RMSNorm(self.d_h)
        self.sub_norm = RMSNorm(self.d_h)
        self.out_proj = nn.Linear(d, d, bias=False)

        lam_init = 0.8 - 0.6 * math.exp(-0.3 * idx)
        self.lam_logit = nn.Parameter(torch.full((n_heads,), math.log(lam_init / (1.0 - lam_init))))
        self.register_buffer("lam_init", torch.tensor(lam_init))

        self.norm2 = RMSNorm(d)
        h_ff = int(d * 8 / 3)
        self.w12 = nn.Linear(d, 2 * h_ff, bias=False)
        self.w3 = nn.Linear(h_ff, d, bias=False)

    def forward(self, H: torch.Tensor, pair_bias: torch.Tensor, peak_mask: torch.Tensor) -> torch.Tensor:
        B, K, N, d = H.shape
        h_n = self.norm1(H)
        q, k, v = self.qkv(h_n).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, K, N, self.n_heads, self.d_h)).transpose(-3, -2)
        k = self.k_norm(k.view(B, K, N, self.n_heads, self.d_h)).transpose(-3, -2)
        v = v.view(B, K, N, self.n_heads, self.d_h).transpose(-3, -2)

        q1, q2 = q.chunk(2, dim=-1)
        k1, k2 = k.chunk(2, dim=-1)
        scale = 1.0 / math.sqrt(self.d_sub)

        s1 = torch.matmul(q1, k1.transpose(-1, -2)) * scale + pair_bias
        s2 = torch.matmul(q2, k2.transpose(-1, -2)) * scale

        key_valid = peak_mask.unsqueeze(2).unsqueeze(3)
        qry_valid = peak_mask.unsqueeze(2).unsqueeze(-1)
        s1 = s1.masked_fill(~key_valid, -1e9)
        s2 = s2.masked_fill(~key_valid, -1e9)

        kv_f = (key_valid & qry_valid).to(s1.dtype)
        A1 = F.softmax(s1, dim=-1) * kv_f
        A2 = F.softmax(s2, dim=-1) * kv_f
        lam = torch.sigmoid(self.lam_logit).view(1, 1, self.n_heads, 1, 1) * 0.9

        attn_out = self.sub_norm(torch.matmul(A1 - lam * A2, v)) * (1.0 - self.lam_init)
        attn_out = self.out_proj(attn_out.transpose(-3, -2).contiguous().view(B, K, N, d))
        pm_f = peak_mask.unsqueeze(-1).to(H.dtype)
        H = (H + attn_out) * pm_f

        u, g = self.w12(self.norm2(H)).chunk(2, dim=-1)
        H = (H + self.w3(u * F.silu(g))) * pm_f
        return H


class CrossCEKineticBlock(nn.Module):
    """Flattens top-M peaks across K spectra and attends across energies with (d_mz, d_CE, d_I, polarity) bias."""

    def __init__(self, d: int = 512, n_heads: int = 8, top_m: int = 48):
        super().__init__()
        self.n_heads = n_heads
        self.d_h = d // n_heads
        self.top_m = top_m

        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.kin_bias = nn.Sequential(nn.Linear(4, n_heads * 2), nn.SiLU(), nn.Linear(n_heads * 2, n_heads))
        self.out_proj = nn.Linear(d, d, bias=False)

        self.norm2 = RMSNorm(d)
        h_ff = int(d * 8 / 3)
        self.w12 = nn.Linear(d, 2 * h_ff, bias=False)
        self.w3 = nn.Linear(h_ff, d, bias=False)

    def forward(
        self,
        H: torch.Tensor,
        mz: torch.Tensor,
        intens: torch.Tensor,
        ce_ev: torch.Tensor,
        mode_id: torch.Tensor,
        peak_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, K, N, d = H.shape
        if K == 1:
            return H

        M = min(self.top_m, N)
        # Select top-M peaks by intensity per spectrum, preserving original indices to scatter back
        scores = intens.masked_fill(~peak_mask, -1.0)
        top_idx = torch.topk(scores, k=M, dim=-1).indices  # [B, K, M]

        H_sub = torch.gather(H, dim=2, index=top_idx.unsqueeze(-1).expand(B, K, M, d)).reshape(B, K * M, d)
        mz_sub = torch.gather(mz, dim=2, index=top_idx).reshape(B, K * M)
        int_sub = torch.gather(intens, dim=2, index=top_idx).reshape(B, K * M)
        pm_sub = torch.gather(peak_mask, dim=2, index=top_idx).reshape(B, K * M)
        ce_sub = ce_ev.unsqueeze(-1).expand(B, K, M).reshape(B, K * M)
        pol_sub = mode_id.unsqueeze(-1).expand(B, K, M).reshape(B, K * M)

        hn = self.norm1(H_sub)
        q, k, v = self.qkv(hn).chunk(3, dim=-1)
        q = q.view(B, K * M, self.n_heads, self.d_h).transpose(1, 2)
        k = k.view(B, K * M, self.n_heads, self.d_h).transpose(1, 2)
        v = v.view(B, K * M, self.n_heads, self.d_h).transpose(1, 2)

        d_mz = torch.exp(-((mz_sub.float().unsqueeze(-1) - mz_sub.float().unsqueeze(-2)) / 0.02) ** 2)
        d_ce = (ce_sub.float().unsqueeze(-1) - ce_sub.float().unsqueeze(-2)) / 50.0
        d_int = (int_sub.float().unsqueeze(-1) - int_sub.float().unsqueeze(-2))
        same_pol = (pol_sub.unsqueeze(-1) == pol_sub.unsqueeze(-2)).float()

        kb = self.kin_bias(torch.stack([d_mz, d_ce, d_int, same_pol], dim=-1).to(H.dtype)).permute(0, 3, 1, 2)
        logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_h) + kb

        kv = pm_sub.unsqueeze(1).unsqueeze(2)
        qv = pm_sub.unsqueeze(1).unsqueeze(-1)
        logits = logits.masked_fill(~kv, -1e4)
        attn = F.softmax(logits, dim=-1) * (kv & qv).to(logits.dtype)
        out = self.out_proj(torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, K * M, d))
        out = out.view(B, K, M, d)

        H_upd = H.clone()
        H_upd.scatter_add_(2, top_idx.unsqueeze(-1).expand(B, K, M, d), out)
        pm_f = peak_mask.unsqueeze(-1).to(H.dtype)
        H_upd = H_upd * pm_f

        u, g = self.w12(self.norm2(H_upd)).chunk(2, dim=-1)
        return (H_upd + self.w3(u * F.silu(g))) * pm_f


class AdductPhysicsRefinementBlock(nn.Module):
    """Strict fp32 adduct-aware formula + subformula conservation residual injection."""

    def __init__(self, d: int = 512):
        super().__init__()
        self.register_buffer("iupac_masses", IUPAC_MASSES)
        self.register_buffer("adduct_deltas", ADDUCT_FORMULA_DELTAS)
        self.norm = RMSNorm(d)
        self.parent_head = nn.Linear(d, 10)
        self.rdbe_head = nn.Linear(d, 1)
        self.alpha_head = nn.Linear(d, 10)
        self.eps_h_head = nn.Linear(d, 1)
        self.res_proj = nn.Linear(4, d)

    def forward(
        self,
        H: torch.Tensor,
        nl_mz: torch.Tensor,
        neutral_m0: torch.Tensor,
        adduct_id: torch.Tensor,
        peak_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, K, N, d = H.shape
        pm_f = peak_mask.float()
        h_n = self.norm(H)
        z_pool = (h_n * pm_f.unsqueeze(-1).to(h_n.dtype)).sum(dim=(1, 2)) / pm_f.sum(dim=(1, 2)).clamp(min=1.0).unsqueeze(-1)

        with torch.amp.autocast(device_type=H.device.type, enabled=False):
            zp32 = z_pool.float()
            hn32 = h_n.float()
            m0_32 = neutral_m0.float()
            nl32 = nl_mz.float()

            c_parent = F.softplus(self.parent_head(zp32), beta=2.0)  # [B, 10]
            p_rdbe = self.rdbe_head(zp32).squeeze(-1)

            # Adduct-shifted precursor ion formula + CID H-slack eps_h in [-2, +2]
            add_delta = self.adduct_deltas[adduct_id]  # [B, K, 10]
            c_prec = (c_parent.unsqueeze(1) + add_delta).clamp(min=0.0)  # [B, K, 10]
            eps_h = 2.0 * torch.tanh(self.eps_h_head(hn32).squeeze(-1))  # [B, K, N]

            alpha = torch.sigmoid(self.alpha_head(hn32))  # [B, K, N, 10]
            c_ion = alpha * c_prec.unsqueeze(2)
            c_ion_adj = c_ion.clone()
            c_ion_adj[..., 1] = torch.minimum(
                (c_ion_adj[..., 1] + eps_h).clamp(min=0.0),
                c_prec.unsqueeze(2)[..., 1],
            )
            c_nl = (c_prec.unsqueeze(2) - c_ion_adj).clamp(min=0.0)

            d_mass_parent = m0_32 - (c_parent * self.iupac_masses).sum(dim=-1)
            calc_nl_mass = (c_nl * self.iupac_masses).sum(dim=-1)
            d_mass_nl = (nl32 - calc_nl_mass) * pm_f

            c, h, n, _, p, _, f, cl, br, i_cnt = c_parent.unbind(dim=-1)
            calc_rdbe = c - (h + f + cl + br + i_cnt) / 2.0 + (n + p) / 2.0 + 1.0
            d_rdbe = p_rdbe - calc_rdbe
            rdbe_parity_err = torch.sin(math.pi * calc_rdbe).pow(2)

            res_vec = torch.stack(
                [
                    (d_mass_parent / 100.0).clamp(-5.0, 5.0).view(B, 1, 1).expand(B, K, N),
                    d_rdbe.clamp(-10.0, 10.0).view(B, 1, 1).expand(B, K, N),
                    rdbe_parity_err.view(B, 1, 1).expand(B, K, N),
                    (d_mass_nl / 100.0).clamp(-5.0, 5.0),
                ],
                dim=-1,
            )

        R = self.res_proj(res_vec.to(H.dtype))
        H_out = (H + 0.1 * R) * peak_mask.unsqueeze(-1).to(H.dtype)
        phys = {
            "c_parent": c_parent,
            "c_prec": c_prec,
            "c_ion": c_ion_adj,
            "c_nl": c_nl,
            "delta_mass_parent": d_mass_parent,
            "delta_mass_nl": d_mass_nl,
            "delta_rdbe": d_rdbe,
            "rdbe_parity_err": rdbe_parity_err,
        }
        return H_out, phys


class GraphormerLite(nn.Module):
    """Bond-aware 2D molecular graph encoder (uses bond-order + 2D distance bias inside attention)."""

    def __init__(self, d: int = 512, n_atom_types: int = 12, n_layers: int = 4, n_heads: int = 8):
        super().__init__()
        self.n_heads = n_heads
        self.d_h = d // n_heads
        self.atom_emb = nn.Embedding(n_atom_types, d)
        self.deg_emb = nn.Embedding(8, d)
        self.ring_emb = nn.Embedding(4, d)
        self.bond_bias = nn.Embedding(6, n_heads)   # 0=none, 1=single, 2=double, 3=triple, 4=aromatic
        self.dist_bias = nn.Embedding(16, n_heads)  # clamped 2D shortest-path distance

        self.layers = nn.ModuleList([nn.ModuleDict({
            "norm1": RMSNorm(d),
            "qkv": nn.Linear(d, 3 * d, bias=False),
            "out": nn.Linear(d, d, bias=False),
            "norm2": RMSNorm(d),
            "w12": nn.Linear(d, 2 * d * 2, bias=False),
            "w3": nn.Linear(d * 2, d, bias=False),
        }) for _ in range(n_layers)])
        self.norm = RMSNorm(d)
        self.mol_proj = nn.Linear(d, d)

    def forward(
        self,
        atom_types: torch.Tensor,
        degrees: torch.Tensor,
        ring_flags: torch.Tensor,
        bond_orders: torch.Tensor,
        spd_dist: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, V = atom_types.shape
        X = self.atom_emb(atom_types) + self.deg_emb(degrees.clamp(0, 7)) + self.ring_emb(ring_flags.clamp(0, 3))
        edge_bias = (self.bond_bias(bond_orders.clamp(0, 5)) + self.dist_bias(spd_dist.clamp(0, 15))).permute(0, 3, 1, 2)
        kv = atom_mask.unsqueeze(1).unsqueeze(2)
        qv = atom_mask.unsqueeze(1).unsqueeze(-1)
        am_f = atom_mask.unsqueeze(-1).to(X.dtype)

        for lyr in self.layers:
            xn = lyr["norm1"](X)
            q, k, v = lyr["qkv"](xn).chunk(3, dim=-1)
            q = q.view(B, V, self.n_heads, self.d_h).transpose(1, 2)
            k = k.view(B, V, self.n_heads, self.d_h).transpose(1, 2)
            v = v.view(B, V, self.n_heads, self.d_h).transpose(1, 2)
            logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_h) + edge_bias
            logits = logits.masked_fill(~kv, -1e4)
            attn = F.softmax(logits, dim=-1) * (kv & qv).to(logits.dtype)
            out = lyr["out"](torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, V, -1))
            X = (X + out) * am_f
            u, g = lyr["w12"](lyr["norm2"](X)).chunk(2, dim=-1)
            X = (X + lyr["w3"](u * F.silu(g))) * am_f

        X = self.norm(X) * am_f
        z_mol = F.normalize(self.mol_proj((X * am_f).sum(dim=1) / am_f.sum(dim=1).clamp(min=1.0)).float(), dim=-1)
        return X, z_mol.to(X.dtype)


class DeltaSiteLocalizer(nn.Module):
    """Branch B: Peak-to-atom cross-attention for Class-3 biosynthetic attachment-site localization."""

    def __init__(self, d: int = 512):
        super().__init__()
        self.peak_q = nn.Linear(d, d)
        self.atom_k = nn.Linear(d, d)

    def forward(
        self,
        H_peaks: torch.Tensor,
        V_atoms: torch.Tensor,
        shifted_mask: torch.Tensor,
        conserved_mask: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q = self.peak_q(H_peaks.float())
        k = self.atom_k(V_atoms.float())
        M_kv = torch.sigmoid(torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.size(-1))).clamp(1e-5, 1.0 - 1e-5)
        s_edit = (
            shifted_mask.unsqueeze(-1).float() * torch.log(M_kv)
            + conserved_mask.unsqueeze(-1).float() * torch.log(1.0 - M_kv)
        ).sum(dim=1)
        return s_edit.masked_fill(~atom_mask, -1e9), M_kv


class PhysSpecED(nn.Module):
    """Complete ~45M-param PhysSpec-ED Architecture."""

    def __init__(self, d: int = 512, n_heads: int = 8, n_poset_layers: int = 6, n_kin_layers: int = 2, n_phys_layers: int = 2):
        super().__init__()
        self.stem = PhysSpecStem(d, n_heads)
        self.poset_layers = nn.ModuleList([DirectedPosetDiffBlock(d, n_heads, idx=i) for i in range(n_poset_layers)])
        self.kin_layers = nn.ModuleList([CrossCEKineticBlock(d, n_heads) for _ in range(n_kin_layers)])
        self.phys_layers = nn.ModuleList([AdductPhysicsRefinementBlock(d) for _ in range(n_phys_layers)])

        # Stage 1 Pretraining Heads
        self.mask_intens_head = nn.Linear(d, 1)
        self.mask_defect_head = nn.Linear(d, 2)  # sin(2*pi*d), cos(2*pi*d)
        self.nl_flag_head = nn.Linear(d, 14)
        self.rep_flag_head = nn.Linear(d, 14)
        self.step_delta_head = nn.Linear(d, 17)

        # Stage 2 & 3 Non-Autoregressive Dual Decoder Heads
        self.bond_cut_head = nn.Linear(d, 4)
        self.fp_head = nn.Linear(d, 4263)  # Morgan r2 (2048) + RDKit (2048) + MACCS (167)
        self.spec_joint_proj = nn.Linear(d, d)
        self.graph_enc = GraphormerLite(d=d, n_layers=4, n_heads=n_heads)
        self.delta_localizer = DeltaSiteLocalizer(d=d)

    def encode_spectra(
        self,
        mz: torch.Tensor,
        intens: torch.Tensor,
        prec_mz: torch.Tensor,
        neutral_m0: torch.Tensor,
        adduct_id: torch.Tensor,
        mode_id: torch.Tensor,
        ce_ev: torch.Tensor,
        log_bpi: torch.Tensor,
        is_timstof: torch.Tensor,
        is_stepped: torch.Tensor,
        peak_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        nl_mz = (prec_mz.unsqueeze(-1) - mz).clamp(min=0.0)
        H, pair_bias = self.stem(
            mz, intens, prec_mz, neutral_m0, adduct_id, mode_id, ce_ev, log_bpi, is_timstof, is_stepped, peak_mask
        )
        for blk in self.poset_layers:
            H = blk(H, pair_bias, peak_mask)
        for blk in self.kin_layers:
            H = blk(H, mz, intens, ce_ev, mode_id, peak_mask)

        phys_last = None
        for blk in self.phys_layers:
            H, phys_last = blk(H, nl_mz, neutral_m0, adduct_id, peak_mask)

        pm_f = peak_mask.unsqueeze(-1).to(H.dtype)
        z_pool = (H * pm_f).sum(dim=(1, 2)) / pm_f.sum(dim=(1, 2)).clamp(min=1.0)
        z_spec = F.normalize(self.spec_joint_proj(z_pool).float(), dim=-1).to(H.dtype)

        return {
            "H": H,
            "z_pool": z_pool,
            "z_spec": z_spec,
            "fp_logits": self.fp_head(z_pool),
            "bond_cut_logits": self.bond_cut_head(H),
            "mask_intens_pred": torch.sigmoid(self.mask_intens_head(H).float()).squeeze(-1),
            "mask_defect_pred": self.mask_defect_head(H).float(),
            "nl_logits": self.nl_flag_head(z_pool),
            "rep_logits": self.rep_flag_head(z_pool),
            "step_pred": F.softplus(self.step_delta_head(z_pool).float()),
            "phys": phys_last,
        }

    forward = encode_spectra


class PhysSpecLoss(nn.Module):
    """Strict fp32 physics-aware loss suite for Stage 1 and Stage 2."""

    def __init__(self, temp: float = 0.07):
        super().__init__()
        self.temp = temp

    def stage1_loss(
        self,
        out: Dict[str, torch.Tensor],
        target_intens: torch.Tensor,
        target_mz: torch.Tensor,
        masked_pos: torch.Tensor,
        nl_flags: torch.Tensor,
        rep_flags: torch.Tensor,
        step_counts: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        with torch.amp.autocast(device_type=target_intens.device.type, enabled=False):
            m_f = masked_pos.float()
            denom = m_f.sum().clamp(min=1.0)

            l_int = (F.smooth_l1_loss(out["mask_intens_pred"].float(), target_intens.float(), reduction="none") * m_f).sum() / denom
            defect = ((target_mz.double() - torch.round(target_mz.double())) * (2.0 * math.pi)).float()
            tgt_def = torch.stack([torch.sin(defect), torch.cos(defect)], dim=-1)
            l_def = (F.smooth_l1_loss(out["mask_defect_pred"].float(), tgt_def, reduction="none") * m_f.unsqueeze(-1)).sum() / denom

            l_nl = F.binary_cross_entropy_with_logits(out["nl_logits"].float(), nl_flags.float())
            l_rep = F.binary_cross_entropy_with_logits(out["rep_logits"].float(), rep_flags.float())
            l_step = F.smooth_l1_loss(torch.log1p(out["step_pred"].float()), torch.log1p(step_counts.float().clamp(min=0.0)))

            phys = out["phys"]
            l_mass = phys["delta_mass_parent"].float().abs().mean() * 0.005
            l_nl_mass = phys["delta_mass_nl"].float().abs().mean() * 0.005
            l_rdbe = phys["rdbe_parity_err"].float().mean() * 0.05

            total = l_int + 0.5 * l_def + 0.5 * l_nl + 0.5 * l_rep + 0.25 * l_step + l_mass + l_nl_mass + l_rdbe
            return {
                "total": total, "l_int": l_int, "l_def": l_def, "l_nl": l_nl,
                "l_rep": l_rep, "l_step": l_step, "l_mass": l_mass, "l_rdbe": l_rdbe,
            }

    def stage2_loss(
        self,
        out: Dict[str, torch.Tensor],
        target_atom_counts: torch.Tensor,
        target_fp: torch.Tensor,
        z_mol_pos: torch.Tensor,
        z_mol_hard_neg: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        with torch.amp.autocast(device_type=target_fp.device.type, enabled=False):
            phys = out["phys"]
            l_form = F.smooth_l1_loss(phys["c_parent"].float(), target_atom_counts.float())
            l_mass = phys["delta_mass_parent"].float().abs().mean() * 0.01
            l_nl_mass = phys["delta_mass_nl"].float().abs().mean() * 0.01
            l_rdbe = phys["rdbe_parity_err"].float().mean() * 0.1
            l_fp = F.binary_cross_entropy_with_logits(out["fp_logits"].float(), target_fp.float())

            z_s = F.normalize(out["z_spec"].float(), dim=-1)
            z_p = F.normalize(z_mol_pos.float(), dim=-1)
            logits = torch.matmul(z_s, z_p.T) / self.temp
            if z_mol_hard_neg is not None:
                z_hn = F.normalize(z_mol_hard_neg.float(), dim=-1)
                hn_logits = (z_s * z_hn).sum(dim=-1, keepdim=True) / self.temp
                logits = torch.cat([logits, hn_logits], dim=-1)
            labels = torch.arange(z_s.size(0), device=z_s.device)
            l_nce = F.cross_entropy(logits, labels)

            total = l_fp + 0.5 * l_nce + 0.2 * l_form + l_mass + l_nl_mass + l_rdbe
            return {"total": total, "l_fp": l_fp, "l_nce": l_nce, "l_form": l_form, "l_mass": l_mass}


if __name__ == "__main__":
    torch.manual_seed(42)
    model = PhysSpecED(d=256, n_heads=8, n_poset_layers=2, n_kin_layers=1, n_phys_layers=1)
    loss_fn = PhysSpecLoss()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"PhysSpecED test params: {n_params / 1e6:.2f}M")

    B, K, N = 2, 4, 32
    mz = torch.rand(B, K, N, dtype=torch.float64) * 1100.0 + 50.0
    intens = torch.rand(B, K, N)
    prec_mz = torch.tensor([[1181.70, 1181.70, 1181.70, 1181.70], [303.05, 303.05, 301.03, 301.03]], dtype=torch.float64)
    neutral_m0 = torch.tensor([1180.6927, 302.0427], dtype=torch.float64)
    adduct_id = torch.tensor([[0, 0, 0, 0], [0, 0, 6, 6]])
    mode_id = torch.tensor([[1, 1, 1, 1], [1, 1, 2, 2]])
    ce_ev = torch.tensor([[15.0, 30.0, 45.0, 60.0], [15.0, 30.0, 15.0, 30.0]])
    log_bpi = torch.full((B, K), 10.0)
    is_timstof = torch.ones(B, K)
    is_stepped = torch.zeros(B, K)
    peak_mask = torch.ones(B, K, N, dtype=torch.bool)

    out = model.encode_spectra(mz, intens, prec_mz, neutral_m0, adduct_id, mode_id, ce_ev, log_bpi, is_timstof, is_stepped, peak_mask)
    l1 = loss_fn.stage1_loss(out, intens, mz, peak_mask, torch.zeros(B, 14), torch.zeros(B, 14), torch.zeros(B, 17))
    assert torch.isfinite(l1["total"]), "Stage 1 loss is not finite"
    l1["total"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    model.zero_grad()

    V = 12
    _, z_mol = model.graph_enc(
        torch.randint(0, 6, (B, V)),
        torch.randint(1, 4, (B, V)),
        torch.randint(0, 2, (B, V)),
        torch.randint(0, 4, (B, V, V)),
        torch.randint(0, 6, (B, V, V)),
        torch.ones(B, V, dtype=torch.bool),
    )
    out2 = model.encode_spectra(mz, intens, prec_mz, neutral_m0, adduct_id, mode_id, ce_ev, log_bpi, is_timstof, is_stepped, peak_mask)
    l2 = loss_fn.stage2_loss(out2, torch.ones(B, 10) * 5.0, torch.zeros(B, 4263), z_mol, z_mol)
    assert torch.isfinite(l2["total"]), "Stage 2 loss is not finite"
    l2["total"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    print(f"[PASS] Stage 1 loss={l1['total'].item():.4f} | Stage 2 loss={l2['total'].item():.4f} | Zero NaNs/Infs!")
