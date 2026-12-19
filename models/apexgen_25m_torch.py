#!/usr/bin/env python3
"""
ApexGen-25M Unified Foundation De Novo & Generative Scoring Model (PyTorch)
===========================================================================
~24.8M-parameter custom encoder-decoder fusing:
  - DoubleSingleMassEmbed (fp32 exact mass + mass defect + multi-scale harmonics)
  - MassDiffSheafAttention (pairwise delta-m/z & complementary-ion bias + QK-Norm + 3:1 GQA)
  - DualFoundationBridge (PhysSpec-ED fp_4263/z_pool + CycleSheaf S4 H_spec/z_spec)
  - StoichiometricStateEncoder + AdaRMSNorm (running remaining atom/RDBE/ring budget)
  - DualStreamChemicalCrossAttention (per-head gated Peak-Stream vs Global-Chemistry-Stream)
  - Hyperspherical InfoNCE + VICReg + V-REx + Length-Normalized CE + Formula/FP Aux Heads
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem

from models import apexgen_25m_vocab as av


@dataclass
class ApexGen25MConfig:
    d_model: int = 384
    n_q: int = 6
    n_kv: int = 2
    d_head: int = 64
    d_ff: int = 1024
    n_enc_layers: int = 6
    n_dec_layers: int = 6
    max_peaks: int = 64
    max_seq_len: int = av.MAX_SEQ_LEN  # 192
    vocab_size: int = av.VOCAB_SIZE     # 64
    n_fp_tokens: int = 16
    fp_dim: int = 4263
    cs_dim: int = 512
    m1_dim: int = 640
    n_adducts: int = 16
    n_modes: int = 4
    stoich_dim: int = 16
    sphere_dim: int = 256
    dropout: float = 0.05


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(x.dtype) * self.weight


class AdaRMSNorm(nn.Module):
    """Stoichiometric-state-modulated RMSNorm: predicts (scale, shift) from 16-dim state."""

    def __init__(self, dim: int, cond_dim: int = 16, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.cond_proj = nn.Linear(cond_dim, 2 * dim)
        nn.init.zeros_(self.cond_proj.weight)
        nn.init.zeros_(self.cond_proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight
        ss = self.cond_proj(cond)
        scale, shift = ss.chunk(2, dim=-1)
        return normed * (1.0 + scale) + shift


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.drop(F.silu(self.w_gate(x)) * self.w_up(x)))


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, D], cos/sin: [1, 1, L, D//2]
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.cat([out1, out2], dim=-1)


class DoubleSingleMassEmbed(nn.Module):
    """
    Pure fp32 Double-Single Exact Mass Encoder: splits m/z and neutral loss into
    integer Dalton + exact mass defect + log1p + 16 multi-scale sin/cos harmonics.
    """

    def __init__(self, cfg: ApexGen25MConfig) -> None:
        super().__init__()
        freqs = torch.tensor([2.0 ** k for k in range(-6, 10)], dtype=torch.float32)  # 16 freqs
        self.register_buffer("freqs", freqs, persistent=False)
        # Per scalar (mz and nl): 3 + 32 = 35 -> 70 + 6 peak scalars = 76
        self.adduct_emb = nn.Embedding(cfg.n_adducts, 32)
        self.mode_emb = nn.Embedding(cfg.n_modes, 16)
        in_dim = 76 + 32 + 16
        self.proj = nn.Sequential(
            nn.Linear(in_dim, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.prec_proj = nn.Linear(35 + 32 + 16 + 1, cfg.d_model)

    def _encode_mass_scalar(self, m: torch.Tensor) -> torch.Tensor:
        mf = m.float().clamp(min=0.0)
        m_int = torch.round(mf)
        m_def = (mf - m_int).clamp(-0.5, 0.5)
        ang = mf.unsqueeze(-1) * self.freqs * (2.0 * math.pi * 0.01)
        return torch.cat([
            (m_int / 500.0).unsqueeze(-1),
            m_def.unsqueeze(-1),
            (torch.log1p(mf) / 7.0).unsqueeze(-1),
            torch.sin(ang),
            torch.cos(ang),
        ], dim=-1)

    def forward(
        self,
        peak_mz: torch.Tensor,       # [B, P]
        peak_int: torch.Tensor,      # [B, P] (relative 0..1)
        peak_mask: torch.Tensor,     # [B, P] bool
        iso_flags: torch.Tensor,     # [B, P, 2]
        prec_mz: torch.Tensor,       # [B]
        neutral_m0: torch.Tensor,    # [B]
        adduct_id: torch.Tensor,     # [B]
        mode_id: torch.Tensor,       # [B]
        ce_ev: torch.Tensor,         # [B]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, P = peak_mz.shape
        nl = (prec_mz.unsqueeze(-1) - peak_mz).clamp(min=0.0)
        mz_feat = self._encode_mass_scalar(peak_mz)
        nl_feat = self._encode_mass_scalar(nl)

        # Rank-normalized intensity (instrument-agnostic!)
        int_f = peak_int.float().clamp(min=0.0)
        int_masked = int_f.masked_fill(~peak_mask, -1.0)
        ranks = torch.argsort(torch.argsort(int_masked, dim=-1), dim=-1).float()
        n_valid = peak_mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        rank_norm = (ranks / n_valid).masked_fill(~peak_mask, 0.0)

        ce_norm = (ce_ev.float().unsqueeze(-1).expand(B, P) / 100.0).clamp(0.0, 2.0)
        p_scalars = torch.stack([
            torch.sqrt(int_f.clamp(max=1.0)),
            torch.log1p(int_f * 10.0) / 2.5,
            rank_norm,
            iso_flags[..., 0].float(),
            iso_flags[..., 1].float(),
            ce_norm,
        ], dim=-1)

        add_e = self.adduct_emb(adduct_id.clamp(0, self.adduct_emb.num_embeddings - 1))
        mod_e = self.mode_emb(mode_id.clamp(0, self.mode_emb.num_embeddings - 1))
        add_p = add_e.unsqueeze(1).expand(B, P, -1)
        mod_p = mod_e.unsqueeze(1).expand(B, P, -1)

        x = torch.cat([mz_feat, nl_feat, p_scalars, add_p, mod_p], dim=-1)
        peak_emb = self.proj(x) * peak_mask.unsqueeze(-1).float()

        m0_feat = self._encode_mass_scalar(neutral_m0)
        ce_g = (ce_ev.float().unsqueeze(-1) / 100.0).clamp(0.0, 2.0)
        g_in = torch.cat([m0_feat, add_e, mod_e, ce_g], dim=-1)
        prec_tok = self.prec_proj(g_in)
        return peak_emb, prec_tok


class MassDiffSheafAttention(nn.Module):
    """Custom Encoder Attention with pairwise delta-m/z, mass-defect bias, and complementary-ion gate."""

    def __init__(self, cfg: ApexGen25MConfig) -> None:
        super().__init__()
        self.n_q = cfg.n_q
        self.n_kv = cfg.n_kv
        self.d_head = cfg.d_head
        self.rep = cfg.n_q // cfg.n_kv

        self.wq = nn.Linear(cfg.d_model, cfg.n_q * cfg.d_head, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv * cfg.d_head, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv * cfg.d_head, bias=False)
        self.wo = nn.Linear(cfg.n_q * cfg.d_head, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(cfg.d_head)
        self.k_norm = RMSNorm(cfg.d_head)
        self.edge_mlp = nn.Sequential(
            nn.Linear(2, 16),
            nn.SiLU(),
            nn.Linear(16, cfg.n_q),
        )
        self.comp_gain = nn.Parameter(torch.full((1, cfg.n_q, 1, 1), 0.5))
        self.drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,           # [B, P, D]
        peak_mz: torch.Tensor,     # [B, P]
        prec_mz: torch.Tensor,     # [B]
        peak_mask: torch.Tensor,   # [B, P]
    ) -> torch.Tensor:
        B, P, _ = x.shape
        q = self.q_norm(self.wq(x).view(B, P, self.n_q, self.d_head)).transpose(1, 2)
        k = self.k_norm(self.wk(x).view(B, P, self.n_kv, self.d_head)).transpose(1, 2)
        v = self.wv(x).view(B, P, self.n_kv, self.d_head).transpose(1, 2)
        if self.rep > 1:
            k = k.repeat_interleave(self.rep, dim=1)
            v = v.repeat_interleave(self.rep, dim=1)

        dm = torch.abs(peak_mz.unsqueeze(2) - peak_mz.unsqueeze(1))
        ddef = dm - torch.round(dm)
        edge_in = torch.stack([torch.log1p(dm) / 6.0, ddef], dim=-1)
        b_chem = self.edge_mlp(edge_in).permute(0, 3, 1, 2)

        # Complementary-ion pair indicator: mz_i + mz_j ~= prec_mz + 1.007276
        pair_sum = peak_mz.unsqueeze(2) + peak_mz.unsqueeze(1)
        target_sum = (prec_mz + 1.007276).view(B, 1, 1)
        comp_hit = (torch.abs(pair_sum - target_sum) < 0.015).float().unsqueeze(1)
        b_chem = b_chem + self.comp_gain * comp_hit

        attn_logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head) + b_chem
        attn_logits = attn_logits.masked_fill(~peak_mask.view(B, 1, 1, P), -1e9)
        attn_w = self.drop(F.softmax(attn_logits.float(), dim=-1).to(x.dtype))
        out = (attn_w @ v).transpose(1, 2).contiguous().view(B, P, self.n_q * self.d_head)
        return self.wo(out)


class EncoderBlock(nn.Module):
    def __init__(self, cfg: ApexGen25MConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = MassDiffSheafAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, cfg.dropout)

    def forward(self, x: torch.Tensor, peak_mz: torch.Tensor, prec_mz: torch.Tensor, peak_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), peak_mz, prec_mz, peak_mask)
        x = x + self.ffn(self.norm2(x))
        return x


class DualFoundationBridge(nn.Module):
    """Fuses raw encoder peaks with PhysSpec-ED fp_4263/z_pool + CycleSheaf S4 H_spec/z_spec."""

    def __init__(self, cfg: ApexGen25MConfig) -> None:
        super().__init__()
        self.n_fp_tokens = cfg.n_fp_tokens
        self.fp_bot = nn.Sequential(
            nn.Linear(cfg.fp_dim, 256),
            nn.SiLU(),
            nn.Linear(256, cfg.d_model),
        )
        self.fp_slots = nn.Parameter(torch.randn(1, cfg.n_fp_tokens, cfg.d_model) * 0.02)
        self.fp_slot_proj = nn.Linear(cfg.d_model, cfg.d_model)

        self.cs_h_proj = nn.Linear(cfg.cs_dim, cfg.d_model)
        self.cs_z_proj = nn.Linear(cfg.cs_dim, cfg.d_model)
        self.m1_z_proj = nn.Linear(cfg.m1_dim, cfg.d_model)
        self.alpha_cs = nn.Parameter(torch.tensor(0.25))
        self.alpha_m1 = nn.Parameter(torch.tensor(0.25))

        self.formula_proj = nn.Linear(11, cfg.d_model)  # 10 normalized atom counts + rdbe
        self.delta_proj = nn.Linear(12, cfg.d_model)    # delta_mass + delta_formula_vec[10] + is_edit

    def forward(
        self,
        h_enc: torch.Tensor,        # [B, P, D]
        z_enc: torch.Tensor,        # [B, D]
        fp_4263: torch.Tensor,      # [B, 4263]
        has_fp: torch.Tensor,       # [B] float
        formula_vec: torch.Tensor,  # [B, 11]
        delta_vec: torch.Tensor,    # [B, 12]
        cs_h: Optional[torch.Tensor] = None,
        cs_z: Optional[torch.Tensor] = None,
        has_cs: Optional[torch.Tensor] = None,
        m1_z: Optional[torch.Tensor] = None,
        has_m1: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = h_enc.shape[0]
        if cs_h is not None and has_cs is not None:
            g_cs = torch.tanh(self.alpha_cs) * has_cs.view(B, 1, 1).float()
            h_enc = h_enc + g_cs * self.cs_h_proj(cs_h)
        if cs_z is not None and has_cs is not None:
            z_enc = z_enc + torch.tanh(self.alpha_cs) * has_cs.view(B, 1).float() * self.cs_z_proj(cs_z)
        if m1_z is not None and has_m1 is not None:
            z_enc = z_enc + torch.tanh(self.alpha_m1) * has_m1.view(B, 1).float() * self.m1_z_proj(m1_z)

        fp_ctx = self.fp_bot(fp_4263) * has_fp.view(B, 1).float()  # [B, D]
        fp_toks = self.fp_slot_proj(self.fp_slots.expand(B, -1, -1) + fp_ctx.unsqueeze(1))  # [B, 16, D]
        form_tok = self.formula_proj(formula_vec).unsqueeze(1)
        delta_tok = self.delta_proj(delta_vec).unsqueeze(1)
        m_glob = torch.cat([z_enc.unsqueeze(1), form_tok, delta_tok, fp_toks], dim=1)  # [B, 19, D]
        return h_enc, m_glob


class CausalGQAAttention(nn.Module):
    def __init__(self, cfg: ApexGen25MConfig) -> None:
        super().__init__()
        self.n_q = cfg.n_q
        self.n_kv = cfg.n_kv
        self.d_head = cfg.d_head
        self.rep = cfg.n_q // cfg.n_kv
        self.wq = nn.Linear(cfg.d_model, cfg.n_q * cfg.d_head, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv * cfg.d_head, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv * cfg.d_head, bias=False)
        self.wo = nn.Linear(cfg.n_q * cfg.d_head, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(cfg.d_head)
        self.k_norm = RMSNorm(cfg.d_head)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        q = _apply_rope(self.q_norm(self.wq(x).view(B, L, self.n_q, self.d_head)).transpose(1, 2), cos, sin)
        k = _apply_rope(self.k_norm(self.wk(x).view(B, L, self.n_kv, self.d_head)).transpose(1, 2), cos, sin)
        v = self.wv(x).view(B, L, self.n_kv, self.d_head).transpose(1, 2)
        if self.rep > 1:
            k = k.repeat_interleave(self.rep, dim=1)
            v = v.repeat_interleave(self.rep, dim=1)
        causal = torch.triu(torch.ones((L, L), dtype=torch.bool, device=x.device), diagonal=1)
        logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        logits = logits.masked_fill(causal.view(1, 1, L, L), -1e9)
        w = self.drop(F.softmax(logits.float(), dim=-1).to(x.dtype))
        out = (w @ v).transpose(1, 2).contiguous().view(B, L, self.n_q * self.d_head)
        return self.wo(out)


class DualStreamChemicalCrossAttention(nn.Module):
    """Per-head gated cross-attention fusing Stream 1 (Peak H_enc) and Stream 2 (Global M_glob)."""

    def __init__(self, cfg: ApexGen25MConfig) -> None:
        super().__init__()
        self.n_q = cfg.n_q
        self.n_kv = cfg.n_kv
        self.d_head = cfg.d_head
        self.rep = cfg.n_q // cfg.n_kv

        self.wq = nn.Linear(cfg.d_model, cfg.n_q * cfg.d_head, bias=False)
        self.wk1 = nn.Linear(cfg.d_model, cfg.n_kv * cfg.d_head, bias=False)
        self.wv1 = nn.Linear(cfg.d_model, cfg.n_kv * cfg.d_head, bias=False)
        self.wk2 = nn.Linear(cfg.d_model, cfg.n_kv * cfg.d_head, bias=False)
        self.wv2 = nn.Linear(cfg.d_model, cfg.n_kv * cfg.d_head, bias=False)
        self.q_norm = RMSNorm(cfg.d_head)
        self.k1_norm = RMSNorm(cfg.d_head)
        self.k2_norm = RMSNorm(cfg.d_head)
        self.gate_proj = nn.Linear(cfg.d_model, cfg.n_q)
        self.wo = nn.Linear(cfg.n_q * cfg.d_head, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def _xattn(
        self, q: torch.Tensor, k_proj: nn.Linear, v_proj: nn.Linear, k_norm: RMSNorm,
        mem: torch.Tensor, mem_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        B, M, _ = mem.shape
        k = k_norm(k_proj(mem).view(B, M, self.n_kv, self.d_head)).transpose(1, 2)
        v = v_proj(mem).view(B, M, self.n_kv, self.d_head).transpose(1, 2)
        if self.rep > 1:
            k = k.repeat_interleave(self.rep, dim=1)
            v = v.repeat_interleave(self.rep, dim=1)
        logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if mem_mask is not None:
            logits = logits.masked_fill(~mem_mask.view(B, 1, 1, M), -1e9)
        w = self.drop(F.softmax(logits.float(), dim=-1).to(q.dtype))
        return w @ v  # [B, n_q, L, d_head]

    def forward(
        self,
        x: torch.Tensor,
        h_enc: torch.Tensor,
        peak_mask: torch.Tensor,
        m_glob: torch.Tensor,
    ) -> torch.Tensor:
        B, L, _ = x.shape
        q = self.q_norm(self.wq(x).view(B, L, self.n_q, self.d_head)).transpose(1, 2)
        o1 = self._xattn(q, self.wk1, self.wv1, self.k1_norm, h_enc, peak_mask)
        o2 = self._xattn(q, self.wk2, self.wv2, self.k2_norm, m_glob, None)
        gate = torch.sigmoid(self.gate_proj(x)).transpose(1, 2).unsqueeze(-1)  # [B, n_q, L, 1]
        fused = (gate * o1 + (1.0 - gate) * o2).transpose(1, 2).contiguous().view(B, L, self.n_q * self.d_head)
        return self.wo(fused)


class DecoderBlock(nn.Module):
    def __init__(self, cfg: ApexGen25MConfig) -> None:
        super().__init__()
        self.norm1 = AdaRMSNorm(cfg.d_model, cfg.stoich_dim)
        self.self_attn = CausalGQAAttention(cfg)
        self.norm2 = AdaRMSNorm(cfg.d_model, cfg.stoich_dim)
        self.cross_attn = DualStreamChemicalCrossAttention(cfg)
        self.norm3 = AdaRMSNorm(cfg.d_model, cfg.stoich_dim)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        stoich_state: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        h_enc: torch.Tensor,
        peak_mask: torch.Tensor,
        m_glob: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x, stoich_state), cos, sin)
        x = x + self.cross_attn(self.norm2(x, stoich_state), h_enc, peak_mask, m_glob)
        x = x + self.ffn(self.norm3(x, stoich_state))
        return x


class ApexGen25M(nn.Module):
    def __init__(self, cfg: Optional[ApexGen25MConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or ApexGen25MConfig()
        c = self.cfg

        # Encoder
        self.peak_embed = DoubleSingleMassEmbed(c)
        self.enc_layers = nn.ModuleList([EncoderBlock(c) for _ in range(c.n_enc_layers)])
        self.enc_norm = RMSNorm(c.d_model)
        self.bridge = DualFoundationBridge(c)

        # Decoder
        self.tok_emb = nn.Embedding(c.vocab_size, c.d_model)
        self.dec_layers = nn.ModuleList([DecoderBlock(c) for _ in range(c.n_dec_layers)])
        self.dec_norm = RMSNorm(c.d_model)
        self.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=False)

        # Hyperspherical Latent Alignment + Aux Generalization Heads
        self.enc_sphere_proj = nn.Linear(c.d_model, c.sphere_dim)
        self.dec_sphere_proj = nn.Linear(c.d_model, c.sphere_dim)
        self.aux_elem_head = nn.Linear(c.d_model, 10 * 64)
        self.aux_rdbe_head = nn.Linear(c.d_model, 1)
        self.aux_fp_head = nn.Sequential(
            nn.Linear(c.d_model, 256),
            nn.SiLU(),
            nn.Linear(256, c.fp_dim),
        )

        # Precompute RoPE table
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, c.d_head, 2, dtype=torch.float32) / c.d_head))
        pos = torch.arange(c.max_seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("rope_cos", torch.cos(freqs)[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", torch.sin(freqs)[None, None, :, :], persistent=False)

    def encode(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        h_in, prec_tok = self.peak_embed(
            batch["peak_mz"],
            batch["peak_int"],
            batch["peak_mask"],
            batch["iso_flags"],
            batch["prec_mz"],
            batch["neutral_m0"],
            batch["adduct_id"],
            batch["mode_id"],
            batch["ce_ev"],
        )
        h = h_in
        for blk in self.enc_layers:
            h = blk(h, batch["peak_mz"], batch["prec_mz"], batch["peak_mask"])
        h = self.enc_norm(h)

        # Intensity-weighted global encoder summary + precursor token
        wts = (batch["peak_int"].float().clamp(min=0.0) * batch["peak_mask"].float()).unsqueeze(-1)
        z_pool = (h * wts).sum(dim=1) / wts.sum(dim=1).clamp(min=1e-6)
        z_enc = z_pool + prec_tok

        h_enc, m_glob = self.bridge(
            h, z_enc,
            batch["fp_4263"], batch["has_fp"],
            batch["formula_vec"], batch["delta_vec"],
            batch.get("cs_h"), batch.get("cs_z"), batch.get("has_cs"),
            batch.get("m1_z"), batch.get("has_m1"),
        )
        return {"h_enc": h_enc, "z_enc": z_enc, "m_glob": m_glob, "peak_mask": batch["peak_mask"]}

    def decode(
        self,
        input_ids: torch.Tensor,
        stoich_state: torch.Tensor,
        enc_out: Dict[str, torch.Tensor],
        loss_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B, L = input_ids.shape
        x = self.tok_emb(input_ids.clamp(0, self.cfg.vocab_size - 1))
        cos = self.rope_cos[:, :, :L, :].to(x.dtype)
        sin = self.rope_sin[:, :, :L, :].to(x.dtype)
        for blk in self.dec_layers:
            x = blk(x, stoich_state, cos, sin, enc_out["h_enc"], enc_out["peak_mask"], enc_out["m_glob"])
        x = self.dec_norm(x)
        logits = self.lm_head(x)

        if loss_mask is not None:
            m = loss_mask.float().unsqueeze(-1)
            dec_pool = (x.float() * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        else:
            dec_pool = x.float().mean(dim=1)

        z_enc_sphere = F.normalize(self.enc_sphere_proj(enc_out["z_enc"].float()), dim=-1)
        z_dec_sphere = F.normalize(self.dec_sphere_proj(dec_pool), dim=-1)
        return {
            "logits": logits,
            "z_enc_sphere": z_enc_sphere,
            "z_dec_sphere": z_dec_sphere,
            "aux_elem_logits": self.aux_elem_head(enc_out["z_enc"]).view(B, 10, 64),
            "aux_rdbe": self.aux_rdbe_head(enc_out["z_enc"]).squeeze(-1),
            "aux_fp_logits": self.aux_fp_head(enc_out["z_enc"]),
        }

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        enc_out = self.encode(batch)
        return self.decode(batch["input_ids"], batch["stoich_state"], enc_out, batch.get("loss_mask"))

    def compute_multitask_loss(
        self,
        batch: Dict[str, torch.Tensor],
        lam_vrex: float = 0.25,
        label_smoothing: float = 0.03,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        out = self.forward(batch)
        logits = out["logits"].float()
        tgt = batch["target_ids"].long()
        lmask = batch["loss_mask"].float()

        # 1. Length-normalized per-molecule SMILES Cross-Entropy (equal weight for <150 Da and >800 Da!)
        B, L, V = logits.shape
        ce_tok = F.cross_entropy(logits.view(B * L, V), tgt.view(B * L), reduction="none", label_smoothing=label_smoothing).view(B, L)
        per_mol_ce = (ce_tok * lmask).sum(dim=1) / lmask.sum(dim=1).clamp(min=1.0)
        loss_ce = per_mol_ce.mean()

        # 2. Hyperspherical In-Batch InfoNCE (tau = 0.07)
        ze, zd = out["z_enc_sphere"], out["z_dec_sphere"]
        sim = (ze @ zd.T) / 0.07
        labels = torch.arange(B, device=logits.device)
        loss_nce = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))

        # 3. VICReg Variance + Covariance Anti-Collapse
        std_e = torch.sqrt(ze.var(dim=0) + 1e-4)
        std_d = torch.sqrt(zd.var(dim=0) + 1e-4)
        var_loss = F.relu(0.05 - std_e).mean() + F.relu(0.05 - std_d).mean()
        ze_c = ze - ze.mean(dim=0, keepdim=True)
        cov_e = (ze_c.T @ ze_c) / max(1, B - 1)
        off_diag = cov_e - torch.diag(torch.diag(cov_e))
        cov_loss = (off_diag.pow(2).sum() / ze.shape[1])
        loss_vic = var_loss + 0.04 * cov_loss

        # 4. V-REx Domain-Variance Penalty across spec_tier (0..3)
        loss_vrex = torch.tensor(0.0, device=logits.device)
        if "tier_id" in batch and lam_vrex > 0.0:
            tids = batch["tier_id"].long()
            tier_means = []
            for tid in range(4):
                tm = tids == tid
                if tm.any():
                    tier_means.append(per_mol_ce[tm].mean())
            if len(tier_means) >= 2:
                loss_vrex = torch.stack(tier_means).var(unbiased=False)

        # 5. Formula + RDBE + FP-4263 Auxiliary Heads
        tgt_c = batch["target_counts_10"].long().clamp(0, 63)
        loss_form = F.cross_entropy(out["aux_elem_logits"].float().view(B * 10, 64), tgt_c.view(B * 10))
        loss_rdbe = F.smooth_l1_loss(out["aux_rdbe"].float(), batch["target_rdbe"].float())
        loss_fp = F.binary_cross_entropy_with_logits(out["aux_fp_logits"].float(), batch["fp_4263"].float())

        total = loss_ce + 0.25 * loss_nce + 0.10 * loss_vic + lam_vrex * loss_vrex + 0.15 * loss_form + 0.05 * loss_rdbe + 0.20 * loss_fp
        metrics = {
            "total": float(total.detach().item()),
            "ce": float(loss_ce.detach().item()),
            "nce": float(loss_nce.detach().item()),
            "vic": float(loss_vic.detach().item()),
            "vrex": float(loss_vrex.detach().item()),
            "form": float(loss_form.detach().item()),
            "fp": float(loss_fp.detach().item()),
        }
        return total, metrics

    @torch.no_grad()
    def score_candidates_logp(
        self,
        spec_batch_1: Dict[str, torch.Tensor],
        cand_smiles: Sequence[str],
        formula_counts_10: Sequence[int],
        rdbe: float,
    ) -> Dict[str, np.ndarray]:
        """Batched teacher-forced generative log-likelihood `log P_gen(SMILES | spec)` for Class 1/2/3A."""
        n_c = len(cand_smiles)
        if n_c == 0:
            return {"logp_mean": np.zeros(0), "logp_sum": np.zeros(0), "sphere_cos": np.zeros(0)}
        dev = next(self.parameters()).device
        enc_1 = self.encode(spec_batch_1)
        enc_b = {
            "h_enc": enc_1["h_enc"].expand(n_c, -1, -1),
            "z_enc": enc_1["z_enc"].expand(n_c, -1),
            "m_glob": enc_1["m_glob"].expand(n_c, -1, -1),
            "peak_mask": enc_1["peak_mask"].expand(n_c, -1),
        }
        inps, tgts, msks, sts = [], [], [], []
        for smi in cand_smiles:
            inp, tgt, msk = av.encode_gen_sequence(str(smi), max_len=self.cfg.max_seq_len)
            st = av.compute_stoichiometric_state(inp, formula_counts_10, rdbe, is_edit=False)
            inps.append(inp); tgts.append(tgt); msks.append(msk); sts.append(st)

        inp_t = torch.from_numpy(np.stack(inps)).to(dev)
        tgt_t = torch.from_numpy(np.stack(tgts)).long().to(dev)
        msk_t = torch.from_numpy(np.stack(msks)).to(dev)
        st_t = torch.from_numpy(np.stack(sts)).to(dev)

        dec = self.decode(inp_t, st_t, enc_b, msk_t)
        lp = F.log_softmax(dec["logits"].float(), dim=-1)
        tok_lp = torch.gather(lp, dim=-1, index=tgt_t.unsqueeze(-1)).squeeze(-1) * msk_t
        lp_sum = tok_lp.sum(dim=1)
        lp_mean = lp_sum / msk_t.sum(dim=1).clamp(min=1.0)
        sp_cos = (dec["z_enc_sphere"] * dec["z_dec_sphere"]).sum(dim=-1)
        return {
            "logp_mean": lp_mean.cpu().numpy().astype(np.float64),
            "logp_sum": lp_sum.cpu().numpy().astype(np.float64),
            "sphere_cos": sp_cos.cpu().numpy().astype(np.float64),
        }

    @torch.no_grad()
    def generate_formula_constrained(
        self,
        spec_batch_1: Dict[str, torch.Tensor],
        formula_counts_10: Sequence[int],
        rdbe: float,
        beam_size: int = 16,
        mode: str = "gen",
        src_smiles: Optional[str] = None,
        max_new_tokens: int = 140,
    ) -> List[Tuple[str, float]]:
        """Formula-constrained beam search enforcing zero heavy-atom overflow at every token."""
        dev = next(self.parameters()).device
        enc_1 = self.encode(spec_batch_1)
        tc = np.asarray(formula_counts_10, dtype=np.int64)
        is_edit = (mode == "edit" and bool(src_smiles))
        if is_edit and src_smiles:
            prefix = [av.BOS_ID, av.EDIT_ID] + av.tokenize_smiles(src_smiles)[:80] + [av.SEP_ID]
        else:
            prefix = [av.BOS_ID, av.GEN_ID]

        # Beam state: (score, tokens, emitted_10, open_paren, open_rings, ring_active)
        beams: List[Tuple[float, List[int], np.ndarray, int, int, List[bool]]] = [
            (0.0, list(prefix), np.zeros(10, dtype=np.int64), 0, 0, [False] * 12)
        ]
        completed: List[Tuple[float, List[int]]] = []

        for _step in range(min(max_new_tokens, self.cfg.max_seq_len - len(prefix) - 1)):
            if not beams:
                break
            B_cur = len(beams)
            L_cur = len(beams[0][1])
            inp_np = np.array([b[1] for b in beams], dtype=np.int32)
            st_np = np.stack([av.compute_stoichiometric_state(b[1], tc, rdbe, is_edit=is_edit) for b in beams])
            enc_b = {
                "h_enc": enc_1["h_enc"].expand(B_cur, -1, -1),
                "z_enc": enc_1["z_enc"].expand(B_cur, -1),
                "m_glob": enc_1["m_glob"].expand(B_cur, -1, -1),
                "peak_mask": enc_1["peak_mask"].expand(B_cur, -1),
            }
            dec = self.decode(torch.from_numpy(inp_np).to(dev), torch.from_numpy(st_np).to(dev), enc_b)
            next_lp = F.log_softmax(dec["logits"][:, L_cur - 1, :].float(), dim=-1).cpu().numpy()

            next_beams: List[Tuple[float, List[int], np.ndarray, int, int, List[bool]]] = []
            for bi, (sc, toks, em, op, orng, ract) in enumerate(beams):
                allow = av.compute_formula_logit_mask(em, tc, op, orng)
                masked_lp = np.where(allow, next_lp[bi], -1e9)
                top_ids = np.argsort(-masked_lp)[: min(beam_size, 8)]
                for tid_np in top_ids:
                    tid = int(tid_np)
                    lp_val = float(masked_lp[tid])
                    if lp_val < -1e8:
                        continue
                    new_sc = sc + lp_val
                    if tid == av.EOS_ID:
                        gen_len = max(1, len(toks) - len(prefix))
                        completed.append((new_sc / gen_len, toks[len(prefix):]))
                        continue
                    new_em = em.copy()
                    e = int(av.TOKEN_HEAVY_ELEM[tid])
                    if e >= 0:
                        new_em[e] += 1
                    new_op = op + (1 if tid == av._OPEN_PAREN_ID else (-1 if tid == av._CLOSE_PAREN_ID else 0))
                    new_ract = list(ract)
                    new_orng = orng
                    if tid in av._RING_IDS:
                        ri = av._RING_IDS[tid]
                        if new_ract[ri]:
                            new_ract[ri] = False
                            new_orng = max(0, new_orng - 1)
                        else:
                            new_ract[ri] = True
                            new_orng += 1
                    next_beams.append((new_sc, toks + [tid], new_em, max(0, new_op), new_orng, new_ract))

            next_beams.sort(key=lambda x: -x[0])
            beams = next_beams[:beam_size]
            if len(completed) >= beam_size * 2:
                break

        seen_ik = set()
        out: List[Tuple[str, float]] = []
        for norm_sc, gen_toks in sorted(completed, key=lambda x: -x[0]):
            smi_raw = av.detokenize_smiles(gen_toks)
            mol = Chem.MolFromSmiles(smi_raw)
            if mol is None or len(Chem.GetMolFrags(mol)) != 1:
                continue
            can_smi = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
            ik14 = Chem.MolToInchiKey(mol)[:14]
            if ik14 not in seen_ik:
                seen_ik.add(ik14)
                out.append((can_smi, float(norm_sc)))
        return out
