#!/usr/bin/env python3
"""
ApexGen-25M JAX/Flax Linen Mirror + Pure PyTorch Exporter (`training/apexgen_25m_jax.py`)
==========================================================================================
1:1 parameter-matched Flax Linen implementation for 8-core TPU (`bf16` MXU compute,
`fp32` mass encoding / softmax / norms / master weights), with deterministic
Flax -> PyTorch `state_dict` export (ZERO JAX runtime dependency on Kaggle T4!).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from models.apexgen_25m_torch import ApexGen25M, ApexGen25MConfig

try:
    import jax
    import jax.numpy as jnp
    from flax import linen as nn
    HAS_JAX = True
except Exception:
    HAS_JAX = False
    jax = None  # type: ignore
    jnp = None  # type: ignore
    nn = None   # type: ignore


if HAS_JAX:
    class FlaxRMSNorm(nn.Module):
        dim: int
        eps: float = 1e-6

        @nn.compact
        def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
            w = self.param("weight", nn.initializers.ones, (self.dim,), jnp.float32)
            xf = x.astype(jnp.float32)
            rms = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
            return (xf * rms).astype(x.dtype) * w.astype(x.dtype)


    class FlaxAdaRMSNorm(nn.Module):
        dim: int
        cond_dim: int = 16
        eps: float = 1e-6

        @nn.compact
        def __call__(self, x: jnp.ndarray, cond: jnp.ndarray) -> jnp.ndarray:
            w = self.param("weight", nn.initializers.ones, (self.dim,), jnp.float32)
            xf = x.astype(jnp.float32)
            normed = (xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + self.eps)).astype(x.dtype) * w.astype(x.dtype)
            ss = nn.Dense(2 * self.dim, name="cond_proj", kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros)(cond)
            scale, shift = jnp.split(ss, 2, axis=-1)
            return normed * (1.0 + scale) + shift


    class FlaxSwiGLU(nn.Module):
        d_model: int
        d_ff: int
        dtype: Any = jnp.bfloat16

        @nn.compact
        def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
            g = nn.Dense(self.d_ff, use_bias=False, dtype=self.dtype, name="w_gate")(x)
            u = nn.Dense(self.d_ff, use_bias=False, dtype=self.dtype, name="w_up")(x)
            return nn.Dense(self.d_model, use_bias=False, dtype=self.dtype, name="w_down")(nn.silu(g) * u)


    def _jax_rope(x: jnp.ndarray, cos: jnp.ndarray, sin: jnp.ndarray) -> jnp.ndarray:
        d2 = x.shape[-1] // 2
        x1, x2 = x[..., :d2], x[..., d2:]
        return jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


    class FlaxDoubleSingleMassEmbed(nn.Module):
        cfg: ApexGen25MConfig
        dtype: Any = jnp.bfloat16

        def _enc_m(self, m: jnp.ndarray) -> jnp.ndarray:
            mf = jnp.maximum(m.astype(jnp.float32), 0.0)
            m_int = jnp.round(mf)
            m_def = jnp.clip(mf - m_int, -0.5, 0.5)
            freqs = jnp.array([2.0 ** k for k in range(-6, 10)], dtype=jnp.float32)
            ang = mf[..., None] * freqs * (2.0 * math.pi * 0.01)
            return jnp.concatenate([
                (m_int / 500.0)[..., None],
                m_def[..., None],
                (jnp.log1p(mf) / 7.0)[..., None],
                jnp.sin(ang),
                jnp.cos(ang),
            ], axis=-1)

        @nn.compact
        def __call__(
            self, peak_mz, peak_int, peak_mask, iso_flags, prec_mz, neutral_m0, adduct_id, mode_id, ce_ev
        ) -> Tuple[jnp.ndarray, jnp.ndarray]:
            B, P = peak_mz.shape
            nl = jnp.maximum(prec_mz[:, None] - peak_mz, 0.0)
            mz_f = self._enc_m(peak_mz)
            nl_f = self._enc_m(nl)

            int_f = jnp.maximum(peak_int.astype(jnp.float32), 0.0)
            int_m = jnp.where(peak_mask, int_f, -1.0)
            ranks = jnp.argsort(jnp.argsort(int_m, axis=-1), axis=-1).astype(jnp.float32)
            n_val = jnp.maximum(jnp.sum(peak_mask.astype(jnp.float32), axis=-1, keepdims=True), 1.0)
            rank_norm = jnp.where(peak_mask, ranks / n_val, 0.0)

            ce_norm = jnp.clip(jnp.broadcast_to(ce_ev.astype(jnp.float32)[:, None] / 100.0, (B, P)), 0.0, 2.0)
            p_sc = jnp.stack([
                jnp.sqrt(jnp.minimum(int_f, 1.0)),
                jnp.log1p(int_f * 10.0) / 2.5,
                rank_norm,
                iso_flags[..., 0].astype(jnp.float32),
                iso_flags[..., 1].astype(jnp.float32),
                ce_norm,
            ], axis=-1)

            add_e = nn.Embed(self.cfg.n_adducts, 32, name="adduct_emb")(jnp.clip(adduct_id, 0, self.cfg.n_adducts - 1))
            mod_e = nn.Embed(self.cfg.n_modes, 16, name="mode_emb")(jnp.clip(mode_id, 0, self.cfg.n_modes - 1))
            add_p = jnp.broadcast_to(add_e[:, None, :], (B, P, 32))
            mod_p = jnp.broadcast_to(mod_e[:, None, :], (B, P, 16))

            x = jnp.concatenate([mz_f, nl_f, p_sc, add_p, mod_p], axis=-1).astype(self.dtype)
            x = nn.Dense(self.cfg.d_model, dtype=self.dtype, name="proj_0")(x)
            x = nn.silu(x)
            peak_emb = nn.Dense(self.cfg.d_model, dtype=self.dtype, name="proj_2")(x) * peak_mask[..., None].astype(self.dtype)

            m0_f = self._enc_m(neutral_m0)
            ce_g = jnp.clip(ce_ev.astype(jnp.float32)[:, None] / 100.0, 0.0, 2.0)
            g_in = jnp.concatenate([m0_f, add_e.astype(jnp.float32), mod_e.astype(jnp.float32), ce_g], axis=-1).astype(self.dtype)
            prec_tok = nn.Dense(self.cfg.d_model, dtype=self.dtype, name="prec_proj")(g_in)
            return peak_emb, prec_tok


    class FlaxMassDiffSheafAttention(nn.Module):
        cfg: ApexGen25MConfig
        dtype: Any = jnp.bfloat16

        @nn.compact
        def __call__(self, x, peak_mz, prec_mz, peak_mask) -> jnp.ndarray:
            B, P, _ = x.shape
            c = self.cfg
            rep = c.n_q // c.n_kv
            q = FlaxRMSNorm(c.d_head, name="q_norm")(nn.Dense(c.n_q * c.d_head, use_bias=False, dtype=self.dtype, name="wq")(x).reshape(B, P, c.n_q, c.d_head)).transpose(0, 2, 1, 3)
            k = FlaxRMSNorm(c.d_head, name="k_norm")(nn.Dense(c.n_kv * c.d_head, use_bias=False, dtype=self.dtype, name="wk")(x).reshape(B, P, c.n_kv, c.d_head)).transpose(0, 2, 1, 3)
            v = nn.Dense(c.n_kv * c.d_head, use_bias=False, dtype=self.dtype, name="wv")(x).reshape(B, P, c.n_kv, c.d_head).transpose(0, 2, 1, 3)
            if rep > 1:
                k = jnp.repeat(k, rep, axis=1)
                v = jnp.repeat(v, rep, axis=1)

            dm = jnp.abs(peak_mz[:, :, None] - peak_mz[:, None, :]).astype(jnp.float32)
            ddef = dm - jnp.round(dm)
            edge_in = jnp.stack([jnp.log1p(dm) / 6.0, ddef], axis=-1).astype(self.dtype)
            eh = nn.silu(nn.Dense(16, dtype=self.dtype, name="edge_0")(edge_in))
            b_chem = nn.Dense(c.n_q, dtype=self.dtype, name="edge_2")(eh).transpose(0, 3, 1, 2).astype(jnp.float32)

            pair_sum = (peak_mz[:, :, None] + peak_mz[:, None, :]).astype(jnp.float32)
            target_sum = (prec_mz.astype(jnp.float32) + 1.007276)[:, None, None]
            comp_hit = (jnp.abs(pair_sum - target_sum) < 0.015).astype(jnp.float32)[:, None, :, :]
            comp_gain = self.param("comp_gain", lambda rng, sh: jnp.full(sh, 0.5, jnp.float32), (1, c.n_q, 1, 1))
            b_chem = b_chem + comp_gain * comp_hit

            logits = jnp.matmul(q.astype(jnp.float32), k.astype(jnp.float32).transpose(0, 1, 3, 2)) / math.sqrt(c.d_head) + b_chem
            logits = jnp.where(peak_mask[:, None, None, :], logits, -1e9)
            w = jax.nn.softmax(logits, axis=-1).astype(self.dtype)
            out = jnp.matmul(w, v).transpose(0, 2, 1, 3).reshape(B, P, c.n_q * c.d_head)
            return nn.Dense(c.d_model, use_bias=False, dtype=self.dtype, name="wo")(out)


    class FlaxEncoderBlock(nn.Module):
        cfg: ApexGen25MConfig
        dtype: Any = jnp.bfloat16

        @nn.compact
        def __call__(self, x, peak_mz, prec_mz, peak_mask):
            x = x + FlaxMassDiffSheafAttention(self.cfg, self.dtype, name="attn")(FlaxRMSNorm(self.cfg.d_model, name="norm1")(x), peak_mz, prec_mz, peak_mask)
            x = x + FlaxSwiGLU(self.cfg.d_model, self.cfg.d_ff, self.dtype, name="ffn")(FlaxRMSNorm(self.cfg.d_model, name="norm2")(x))
            return x


    class FlaxDualFoundationBridge(nn.Module):
        cfg: ApexGen25MConfig
        dtype: Any = jnp.bfloat16

        @nn.compact
        def __call__(
            self,
            h_enc,
            z_enc,
            fp_4263,
            has_fp,
            formula_vec,
            delta_vec,
            cs_h=None,
            cs_z=None,
            has_cs=None,
            m1_z=None,
            has_m1=None,
        ):
            B, P, _ = h_enc.shape
            c = self.cfg
            cs_h_proj = nn.Dense(c.d_model, dtype=self.dtype, name="cs_h_proj")
            cs_z_proj = nn.Dense(c.d_model, dtype=self.dtype, name="cs_z_proj")
            m1_z_proj = nn.Dense(c.d_model, dtype=self.dtype, name="m1_z_proj")
            alpha_cs = self.param("alpha_cs", nn.initializers.constant(0.25), (), jnp.float32)
            alpha_m1 = self.param("alpha_m1", nn.initializers.constant(0.25), (), jnp.float32)

            if cs_h is None:
                cs_h = jnp.zeros((B, P, c.cs_dim), dtype=self.dtype)
            if cs_z is None:
                cs_z = jnp.zeros((B, c.cs_dim), dtype=self.dtype)
            if has_cs is None:
                has_cs = jnp.zeros((B,), dtype=jnp.float32)
            if m1_z is None:
                m1_z = jnp.zeros((B, c.m1_dim), dtype=self.dtype)
            if has_m1 is None:
                has_m1 = jnp.zeros((B,), dtype=jnp.float32)

            g_cs = (jnp.tanh(alpha_cs) * has_cs.astype(jnp.float32)).astype(self.dtype)
            g_m1 = (jnp.tanh(alpha_m1) * has_m1.astype(jnp.float32)).astype(self.dtype)
            h_enc = h_enc + g_cs[:, None, None] * cs_h_proj(cs_h.astype(self.dtype))
            z_enc = z_enc + g_cs[:, None] * cs_z_proj(cs_z.astype(self.dtype))
            z_enc = z_enc + g_m1[:, None] * m1_z_proj(m1_z.astype(self.dtype))

            fh = nn.silu(nn.Dense(256, dtype=self.dtype, name="fp_0")(fp_4263.astype(self.dtype)))
            fp_ctx = nn.Dense(c.d_model, dtype=self.dtype, name="fp_2")(fh) * has_fp[:, None].astype(self.dtype)
            fp_slots = self.param("fp_slots", nn.initializers.normal(0.02), (1, c.n_fp_tokens, c.d_model), jnp.float32).astype(self.dtype)
            fp_toks = nn.Dense(c.d_model, dtype=self.dtype, name="fp_slot_proj")(
                jnp.broadcast_to(fp_slots, (B, c.n_fp_tokens, c.d_model)) + fp_ctx[:, None, :]
            )
            form_tok = nn.Dense(c.d_model, dtype=self.dtype, name="formula_proj")(formula_vec.astype(self.dtype))[:, None, :]
            delta_tok = nn.Dense(c.d_model, dtype=self.dtype, name="delta_proj")(delta_vec.astype(self.dtype))[:, None, :]
            m_glob = jnp.concatenate([z_enc[:, None, :], form_tok, delta_tok, fp_toks], axis=1)
            return h_enc, m_glob


    class FlaxCausalGQA(nn.Module):
        cfg: ApexGen25MConfig
        dtype: Any = jnp.bfloat16

        @nn.compact
        def __call__(self, x, cos, sin):
            B, L, _ = x.shape
            c = self.cfg
            rep = c.n_q // c.n_kv
            q = _jax_rope(FlaxRMSNorm(c.d_head, name="q_norm")(nn.Dense(c.n_q * c.d_head, use_bias=False, dtype=self.dtype, name="wq")(x).reshape(B, L, c.n_q, c.d_head)).transpose(0, 2, 1, 3), cos, sin)
            k = _jax_rope(FlaxRMSNorm(c.d_head, name="k_norm")(nn.Dense(c.n_kv * c.d_head, use_bias=False, dtype=self.dtype, name="wk")(x).reshape(B, L, c.n_kv, c.d_head)).transpose(0, 2, 1, 3), cos, sin)
            v = nn.Dense(c.n_kv * c.d_head, use_bias=False, dtype=self.dtype, name="wv")(x).reshape(B, L, c.n_kv, c.d_head).transpose(0, 2, 1, 3)
            if rep > 1:
                k = jnp.repeat(k, rep, axis=1)
                v = jnp.repeat(v, rep, axis=1)
            causal = jnp.triu(jnp.ones((L, L), dtype=bool), k=1)[None, None, :, :]
            logits = jnp.matmul(q.astype(jnp.float32), k.astype(jnp.float32).transpose(0, 1, 3, 2)) / math.sqrt(c.d_head)
            logits = jnp.where(causal, -1e9, logits)
            w = jax.nn.softmax(logits, axis=-1).astype(self.dtype)
            out = jnp.matmul(w, v).transpose(0, 2, 1, 3).reshape(B, L, c.n_q * c.d_head)
            return nn.Dense(c.d_model, use_bias=False, dtype=self.dtype, name="wo")(out)


    class FlaxDualStreamCrossAttn(nn.Module):
        cfg: ApexGen25MConfig
        dtype: Any = jnp.bfloat16

        @nn.compact
        def __call__(self, x, h_enc, peak_mask, m_glob):
            B, L, _ = x.shape
            c = self.cfg
            rep = c.n_q // c.n_kv
            q = FlaxRMSNorm(c.d_head, name="q_norm")(nn.Dense(c.n_q * c.d_head, use_bias=False, dtype=self.dtype, name="wq")(x).reshape(B, L, c.n_q, c.d_head)).transpose(0, 2, 1, 3)

            def _xa(mem, mem_mask, k_name, v_name, kn_name):
                M = mem.shape[1]
                k = FlaxRMSNorm(c.d_head, name=kn_name)(nn.Dense(c.n_kv * c.d_head, use_bias=False, dtype=self.dtype, name=k_name)(mem).reshape(B, M, c.n_kv, c.d_head)).transpose(0, 2, 1, 3)
                v = nn.Dense(c.n_kv * c.d_head, use_bias=False, dtype=self.dtype, name=v_name)(mem).reshape(B, M, c.n_kv, c.d_head).transpose(0, 2, 1, 3)
                if rep > 1:
                    k = jnp.repeat(k, rep, axis=1)
                    v = jnp.repeat(v, rep, axis=1)
                lg = jnp.matmul(q.astype(jnp.float32), k.astype(jnp.float32).transpose(0, 1, 3, 2)) / math.sqrt(c.d_head)
                if mem_mask is not None:
                    lg = jnp.where(mem_mask[:, None, None, :], lg, -1e9)
                return jnp.matmul(jax.nn.softmax(lg, axis=-1).astype(self.dtype), v)

            o1 = _xa(h_enc, peak_mask, "wk1", "wv1", "k1_norm")
            o2 = _xa(m_glob, None, "wk2", "wv2", "k2_norm")
            gate = jax.nn.sigmoid(nn.Dense(c.n_q, dtype=self.dtype, name="gate_proj")(x)).transpose(0, 2, 1)[..., None]
            fused = (gate * o1 + (1.0 - gate) * o2).transpose(0, 2, 1, 3).reshape(B, L, c.n_q * c.d_head)
            return nn.Dense(c.d_model, use_bias=False, dtype=self.dtype, name="wo")(fused)


    class FlaxDecoderBlock(nn.Module):
        cfg: ApexGen25MConfig
        dtype: Any = jnp.bfloat16

        @nn.compact
        def __call__(self, x, stoich_state, cos, sin, h_enc, peak_mask, m_glob):
            c = self.cfg
            x = x + FlaxCausalGQA(c, self.dtype, name="self_attn")(FlaxAdaRMSNorm(c.d_model, c.stoich_dim, name="norm1")(x, stoich_state), cos, sin)
            x = x + FlaxDualStreamCrossAttn(c, self.dtype, name="cross_attn")(FlaxAdaRMSNorm(c.d_model, c.stoich_dim, name="norm2")(x, stoich_state), h_enc, peak_mask, m_glob)
            x = x + FlaxSwiGLU(c.d_model, c.d_ff, self.dtype, name="ffn")(FlaxAdaRMSNorm(c.d_model, c.stoich_dim, name="norm3")(x, stoich_state))
            return x


    class FlaxApexGen25M(nn.Module):
        cfg: ApexGen25MConfig
        dtype: Any = jnp.bfloat16

        @nn.compact
        def __call__(self, batch: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
            c = self.cfg
            h, prec_tok = FlaxDoubleSingleMassEmbed(c, self.dtype, name="peak_embed")(
                batch["peak_mz"], batch["peak_int"], batch["peak_mask"], batch["iso_flags"],
                batch["prec_mz"], batch["neutral_m0"], batch["adduct_id"], batch["mode_id"], batch["ce_ev"],
            )
            for li in range(c.n_enc_layers):
                h = FlaxEncoderBlock(c, self.dtype, name=f"enc_{li}")(h, batch["peak_mz"], batch["prec_mz"], batch["peak_mask"])
            h = FlaxRMSNorm(c.d_model, name="enc_norm")(h)

            wts = (jnp.maximum(batch["peak_int"].astype(jnp.float32), 0.0) * batch["peak_mask"].astype(jnp.float32))[..., None]
            z_pool = (jnp.sum(h.astype(jnp.float32) * wts, axis=1) / jnp.maximum(jnp.sum(wts, axis=1), 1e-6)).astype(self.dtype)
            z_enc = z_pool + prec_tok

            h_enc, m_glob = FlaxDualFoundationBridge(c, self.dtype, name="bridge")(
                h,
                z_enc,
                batch["fp_4263"],
                batch["has_fp"],
                batch["formula_vec"],
                batch["delta_vec"],
                cs_h=batch.get("cs_h"),
                cs_z=batch.get("cs_z"),
                has_cs=batch.get("has_cs"),
                m1_z=batch.get("m1_z"),
                has_m1=batch.get("has_m1"),
            )

            L = batch["input_ids"].shape[1]
            inv_freq = 1.0 / (10000.0 ** (jnp.arange(0, c.d_head, 2, dtype=jnp.float32) / c.d_head))
            freqs = jnp.outer(jnp.arange(L, dtype=jnp.float32), inv_freq)
            cos = jnp.cos(freqs)[None, None, :, :].astype(self.dtype)
            sin = jnp.sin(freqs)[None, None, :, :].astype(self.dtype)

            tok_emb = nn.Embed(c.vocab_size, c.d_model, dtype=self.dtype, name="tok_emb")
            dec_blocks = [FlaxDecoderBlock(c, self.dtype, name=f"dec_{li}") for li in range(c.n_dec_layers)]
            dec_norm = FlaxRMSNorm(c.d_model, name="dec_norm")
            lm_head = nn.Dense(c.vocab_size, use_bias=False, dtype=self.dtype, name="lm_head")
            dec_sphere_proj = nn.Dense(c.sphere_dim, dtype=jnp.float32, name="dec_sphere_proj")

            def _decode(ids, stoich, loss_mask):
                x = tok_emb(jnp.clip(ids, 0, c.vocab_size - 1))
                for blk in dec_blocks:
                    x = blk(x, stoich.astype(self.dtype), cos, sin, h_enc, batch["peak_mask"], m_glob)
                x = dec_norm(x)
                lg = lm_head(x)
                lm = loss_mask.astype(jnp.float32)[..., None]
                dp = jnp.sum(x.astype(jnp.float32) * lm, axis=1) / jnp.maximum(jnp.sum(lm, axis=1), 1.0)
                zd_raw = dec_sphere_proj(dp)
                zd_n = zd_raw / jnp.maximum(jnp.linalg.norm(zd_raw, axis=-1, keepdims=True), 1e-8)
                return lg, zd_n

            logits, zd = _decode(batch["input_ids"], batch["stoich_state"], batch["loss_mask"])

            ze = nn.Dense(c.sphere_dim, dtype=jnp.float32, name="enc_sphere_proj")(z_enc.astype(jnp.float32))
            ze = ze / jnp.maximum(jnp.linalg.norm(ze, axis=-1, keepdims=True), 1e-8)

            aux_elem = nn.Dense(10 * 64, dtype=jnp.float32, name="aux_elem_head")(z_enc.astype(jnp.float32)).reshape(-1, 10, 64)
            aux_rdbe = nn.Dense(1, dtype=jnp.float32, name="aux_rdbe_head")(z_enc.astype(jnp.float32)).squeeze(-1)
            afp_h = nn.silu(nn.Dense(256, dtype=self.dtype, name="aux_fp_0")(z_enc))
            aux_fp = nn.Dense(c.fp_dim, dtype=jnp.float32, name="aux_fp_2")(afp_h.astype(jnp.float32))
            out_dict = {
                "logits": logits, "z_enc_sphere": ze, "z_dec_sphere": zd,
                "aux_elem_logits": aux_elem, "aux_rdbe": aux_rdbe, "aux_fp_logits": aux_fp,
            }
            if "neg_input_ids" in batch:
                neg_lg, neg_zd = _decode(batch["neg_input_ids"], batch["neg_stoich_state"], batch["neg_loss_mask"])
                out_dict["neg_logits"] = neg_lg
                out_dict["z_dec_neg_sphere"] = neg_zd
            return out_dict


def export_flax_to_pytorch(flax_params: Dict[str, Any], cfg: ApexGen25MConfig, out_pt_path: str) -> ApexGen25M:
    """Maps Flax Linen params 1:1 into PyTorch `ApexGen25M` and saves clean `.pt` checkpoint."""
    pt = ApexGen25M(cfg)
    sd = pt.state_dict()
    fp = flax_params.get("params", flax_params)

    def _copy_linear(pt_prefix: str, fl_node: Dict[str, Any]) -> None:
        sd[f"{pt_prefix}.weight"].copy_(torch.from_numpy(np.asarray(fl_node["kernel"]).T.copy()))
        if f"{pt_prefix}.bias" in sd and "bias" in fl_node:
            sd[f"{pt_prefix}.bias"].copy_(torch.from_numpy(np.asarray(fl_node["bias"]).copy()))

    def _copy_norm(pt_prefix: str, fl_node: Dict[str, Any]) -> None:
        sd[f"{pt_prefix}.weight"].copy_(torch.from_numpy(np.asarray(fl_node["weight"]).copy()))
        if "cond_proj" in fl_node:
            _copy_linear(f"{pt_prefix}.cond_proj", fl_node["cond_proj"])

    # Peak embed
    pe = fp["peak_embed"]
    sd["peak_embed.adduct_emb.weight"].copy_(torch.from_numpy(np.asarray(pe["adduct_emb"]["embedding"]).copy()))
    sd["peak_embed.mode_emb.weight"].copy_(torch.from_numpy(np.asarray(pe["mode_emb"]["embedding"]).copy()))
    _copy_linear("peak_embed.proj.0", pe["proj_0"])
    _copy_linear("peak_embed.proj.2", pe["proj_2"])
    _copy_linear("peak_embed.prec_proj", pe["prec_proj"])

    # Encoder
    for li in range(cfg.n_enc_layers):
        eb = fp[f"enc_{li}"]
        _copy_norm(f"enc_layers.{li}.norm1", eb["norm1"])
        _copy_norm(f"enc_layers.{li}.norm2", eb["norm2"])
        at = eb["attn"]
        for k in ("wq", "wk", "wv", "wo"):
            _copy_linear(f"enc_layers.{li}.attn.{k}", at[k])
        _copy_norm(f"enc_layers.{li}.attn.q_norm", at["q_norm"])
        _copy_norm(f"enc_layers.{li}.attn.k_norm", at["k_norm"])
        _copy_linear(f"enc_layers.{li}.attn.edge_mlp.0", at["edge_0"])
        _copy_linear(f"enc_layers.{li}.attn.edge_mlp.2", at["edge_2"])
        sd[f"enc_layers.{li}.attn.comp_gain"].copy_(torch.from_numpy(np.asarray(at["comp_gain"]).copy()))
        for k in ("w_gate", "w_up", "w_down"):
            _copy_linear(f"enc_layers.{li}.ffn.{k}", eb["ffn"][k])
    _copy_norm("enc_norm", fp["enc_norm"])

    # Bridge
    br = fp["bridge"]
    _copy_linear("bridge.fp_bot.0", br["fp_0"])
    _copy_linear("bridge.fp_bot.2", br["fp_2"])
    sd["bridge.fp_slots"].copy_(torch.from_numpy(np.asarray(br["fp_slots"]).copy()))
    _copy_linear("bridge.fp_slot_proj", br["fp_slot_proj"])
    _copy_linear("bridge.formula_proj", br["formula_proj"])
    _copy_linear("bridge.delta_proj", br["delta_proj"])
    if "cs_h_proj" in br:
        _copy_linear("bridge.cs_h_proj", br["cs_h_proj"])
        _copy_linear("bridge.cs_z_proj", br["cs_z_proj"])
        _copy_linear("bridge.m1_z_proj", br["m1_z_proj"])
        sd["bridge.alpha_cs"].copy_(torch.from_numpy(np.asarray(br["alpha_cs"]).copy()))
        sd["bridge.alpha_m1"].copy_(torch.from_numpy(np.asarray(br["alpha_m1"]).copy()))

    # Decoder
    sd["tok_emb.weight"].copy_(torch.from_numpy(np.asarray(fp["tok_emb"]["embedding"]).copy()))
    for li in range(cfg.n_dec_layers):
        db = fp[f"dec_{li}"]
        for ni in ("norm1", "norm2", "norm3"):
            _copy_norm(f"dec_layers.{li}.{ni}", db[ni])
        sa = db["self_attn"]
        for k in ("wq", "wk", "wv", "wo"):
            _copy_linear(f"dec_layers.{li}.self_attn.{k}", sa[k])
        _copy_norm(f"dec_layers.{li}.self_attn.q_norm", sa["q_norm"])
        _copy_norm(f"dec_layers.{li}.self_attn.k_norm", sa["k_norm"])
        ca = db["cross_attn"]
        for k in ("wq", "wk1", "wv1", "wk2", "wv2", "gate_proj", "wo"):
            _copy_linear(f"dec_layers.{li}.cross_attn.{k}", ca[k])
        for kn in ("q_norm", "k1_norm", "k2_norm"):
            _copy_norm(f"dec_layers.{li}.cross_attn.{kn}", ca[kn])
        for k in ("w_gate", "w_up", "w_down"):
            _copy_linear(f"dec_layers.{li}.ffn.{k}", db["ffn"][k])
    _copy_norm("dec_norm", fp["dec_norm"])
    _copy_linear("lm_head", fp["lm_head"])

    # Heads
    _copy_linear("enc_sphere_proj", fp["enc_sphere_proj"])
    _copy_linear("dec_sphere_proj", fp["dec_sphere_proj"])
    _copy_linear("aux_elem_head", fp["aux_elem_head"])
    _copy_linear("aux_rdbe_head", fp["aux_rdbe_head"])
    _copy_linear("aux_fp_head.0", fp["aux_fp_0"])
    _copy_linear("aux_fp_head.2", fp["aux_fp_2"])

    pt.load_state_dict(sd, strict=True)
    if out_pt_path:
        torch.save({"model_state": pt.state_dict(), "cfg": cfg.__dict__}, out_pt_path)
    return pt


def import_pytorch_to_flax(
    pt_ckpt_path: str,
    cfg: ApexGen25MConfig,
    ref_flax_params: Dict[str, Any],
    zero_init_gates: bool = False,
) -> Dict[str, Any]:
    """Loads a PyTorch `ApexGen25M` `.pt` checkpoint into a Flax Linen parameter pytree."""
    ck = torch.load(pt_ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["model_state"] if isinstance(ck, dict) and "model_state" in ck else ck
    out = jax.tree_util.tree_map(lambda x: np.array(x, copy=True), ref_flax_params)
    fp = out["params"] if "params" in out else out

    def _load_linear(pt_prefix: str, fl_node: Dict[str, Any]) -> None:
        w = sd[f"{pt_prefix}.weight"].detach().cpu().float().numpy().T.copy()
        fl_node["kernel"] = w.astype(fl_node["kernel"].dtype)
        if "bias" in fl_node and f"{pt_prefix}.bias" in sd:
            b = sd[f"{pt_prefix}.bias"].detach().cpu().float().numpy().copy()
            fl_node["bias"] = b.astype(fl_node["bias"].dtype)

    def _load_norm(pt_prefix: str, fl_node: Dict[str, Any]) -> None:
        w = sd[f"{pt_prefix}.weight"].detach().cpu().float().numpy().copy()
        fl_node["weight"] = w.astype(fl_node["weight"].dtype)
        if "cond_proj" in fl_node:
            _load_linear(f"{pt_prefix}.cond_proj", fl_node["cond_proj"])

    pe = fp["peak_embed"]
    pe["adduct_emb"]["embedding"] = sd["peak_embed.adduct_emb.weight"].detach().cpu().float().numpy().astype(pe["adduct_emb"]["embedding"].dtype)
    pe["mode_emb"]["embedding"] = sd["peak_embed.mode_emb.weight"].detach().cpu().float().numpy().astype(pe["mode_emb"]["embedding"].dtype)
    _load_linear("peak_embed.proj.0", pe["proj_0"])
    _load_linear("peak_embed.proj.2", pe["proj_2"])
    _load_linear("peak_embed.prec_proj", pe["prec_proj"])

    for li in range(cfg.n_enc_layers):
        eb = fp[f"enc_{li}"]
        _load_norm(f"enc_layers.{li}.norm1", eb["norm1"])
        _load_norm(f"enc_layers.{li}.norm2", eb["norm2"])
        at = eb["attn"]
        for k in ("wq", "wk", "wv", "wo"):
            _load_linear(f"enc_layers.{li}.attn.{k}", at[k])
        _load_norm(f"enc_layers.{li}.attn.q_norm", at["q_norm"])
        _load_norm(f"enc_layers.{li}.attn.k_norm", at["k_norm"])
        _load_linear(f"enc_layers.{li}.attn.edge_mlp.0", at["edge_0"])
        _load_linear(f"enc_layers.{li}.attn.edge_mlp.2", at["edge_2"])
        at["comp_gain"] = sd[f"enc_layers.{li}.attn.comp_gain"].detach().cpu().float().numpy().astype(at["comp_gain"].dtype)
        for k in ("w_gate", "w_up", "w_down"):
            _load_linear(f"enc_layers.{li}.ffn.{k}", eb["ffn"][k])
    _load_norm("enc_norm", fp["enc_norm"])

    br = fp["bridge"]
    _load_linear("bridge.fp_bot.0", br["fp_0"])
    _load_linear("bridge.fp_bot.2", br["fp_2"])
    br["fp_slots"] = sd["bridge.fp_slots"].detach().cpu().float().numpy().astype(br["fp_slots"].dtype)
    _load_linear("bridge.fp_slot_proj", br["fp_slot_proj"])
    _load_linear("bridge.formula_proj", br["formula_proj"])
    _load_linear("bridge.delta_proj", br["delta_proj"])
    if "cs_h_proj" in br and "bridge.cs_h_proj.weight" in sd:
        _load_linear("bridge.cs_h_proj", br["cs_h_proj"])
        _load_linear("bridge.cs_z_proj", br["cs_z_proj"])
        _load_linear("bridge.m1_z_proj", br["m1_z_proj"])
        br["alpha_cs"] = np.array(0.0, dtype=br["alpha_cs"].dtype) if zero_init_gates else sd["bridge.alpha_cs"].detach().cpu().float().numpy().astype(br["alpha_cs"].dtype)
        br["alpha_m1"] = np.array(0.0, dtype=br["alpha_m1"].dtype) if zero_init_gates else sd["bridge.alpha_m1"].detach().cpu().float().numpy().astype(br["alpha_m1"].dtype)

    fp["tok_emb"]["embedding"] = sd["tok_emb.weight"].detach().cpu().float().numpy().astype(fp["tok_emb"]["embedding"].dtype)
    for li in range(cfg.n_dec_layers):
        db = fp[f"dec_{li}"]
        for ni in ("norm1", "norm2", "norm3"):
            _load_norm(f"dec_layers.{li}.{ni}", db[ni])
        sa = db["self_attn"]
        for k in ("wq", "wk", "wv", "wo"):
            _load_linear(f"dec_layers.{li}.self_attn.{k}", sa[k])
        _load_norm(f"dec_layers.{li}.self_attn.q_norm", sa["q_norm"])
        _load_norm(f"dec_layers.{li}.self_attn.k_norm", sa["k_norm"])
        ca = db["cross_attn"]
        for k in ("wq", "wk1", "wv1", "wk2", "wv2", "gate_proj", "wo"):
            _load_linear(f"dec_layers.{li}.cross_attn.{k}", ca[k])
        for kn in ("q_norm", "k1_norm", "k2_norm"):
            _load_norm(f"dec_layers.{li}.cross_attn.{kn}", ca[kn])
        for k in ("w_gate", "w_up", "w_down"):
            _load_linear(f"dec_layers.{li}.ffn.{k}", db["ffn"][k])
    _load_norm("dec_norm", fp["dec_norm"])
    _load_linear("lm_head", fp["lm_head"])

    _load_linear("enc_sphere_proj", fp["enc_sphere_proj"])
    _load_linear("dec_sphere_proj", fp["dec_sphere_proj"])
    _load_linear("aux_elem_head", fp["aux_elem_head"])
    _load_linear("aux_rdbe_head", fp["aux_rdbe_head"])
    _load_linear("aux_fp_head.0", fp["aux_fp_0"])
    _load_linear("aux_fp_head.2", fp["aux_fp_2"])
    return out


def verify_flax_torch_parity(cfg: Optional[ApexGen25MConfig] = None) -> float:
    """Initializes FlaxApexGen25M (fp32), exports to PyTorch, and asserts logit diff < 1e-3."""
    if not HAS_JAX:
        raise RuntimeError("JAX/Flax not installed in this environment")
    c = cfg or ApexGen25MConfig()
    rng = np.random.default_rng(123)
    B, P, L = 2, 16, 24
    batch_np = {
        "peak_mz": rng.uniform(60, 400, (B, P)).astype(np.float32),
        "peak_int": rng.uniform(0.05, 1.0, (B, P)).astype(np.float32),
        "peak_mask": np.ones((B, P), dtype=bool),
        "iso_flags": np.zeros((B, P, 2), dtype=np.float32),
        "prec_mz": np.array([350.2, 220.1], dtype=np.float32),
        "neutral_m0": np.array([349.19, 219.09], dtype=np.float32),
        "adduct_id": np.array([0, 1], dtype=np.int32),
        "mode_id": np.array([1, 2], dtype=np.int32),
        "ce_ev": np.array([25.0, 35.0], dtype=np.float32),
        "fp_4263": rng.binomial(1, 0.05, (B, c.fp_dim)).astype(np.float32),
        "has_fp": np.ones((B,), dtype=np.float32),
        "cs_h": rng.normal(0, 0.3, (B, P, c.cs_dim)).astype(np.float32),
        "cs_z": rng.normal(0, 0.3, (B, c.cs_dim)).astype(np.float32),
        "has_cs": np.ones((B,), dtype=np.float32),
        "m1_z": rng.normal(0, 0.3, (B, c.m1_dim)).astype(np.float32),
        "has_m1": np.ones((B,), dtype=np.float32),
        "formula_vec": rng.uniform(0, 1, (B, 11)).astype(np.float32),
        "delta_vec": np.zeros((B, 12), dtype=np.float32),
        "input_ids": rng.integers(0, c.vocab_size, (B, L), dtype=np.int32),
        "stoich_state": rng.normal(0, 0.5, (B, L, c.stoich_dim)).astype(np.float32),
        "loss_mask": np.ones((B, L), dtype=np.float32),
    }
    flax_mod = FlaxApexGen25M(c, dtype=jnp.float32)
    params = flax_mod.init(jax.random.PRNGKey(0), {k: jnp.asarray(v) for k, v in batch_np.items()})
    fl_out = flax_mod.apply(params, {k: jnp.asarray(v) for k, v in batch_np.items()})
    pt_mod = export_flax_to_pytorch(params, c, out_pt_path="")
    pt_mod.eval()
    with torch.no_grad():
        pt_out = pt_mod({k: torch.from_numpy(v) for k, v in batch_np.items()})
    diff = float(np.max(np.abs(np.asarray(fl_out["logits"]) - pt_out["logits"].numpy())))
    assert diff < 1e-3, f"Parity diff too large: {diff}"
    return diff
