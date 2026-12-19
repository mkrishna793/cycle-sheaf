"""PhysSpec-ED v2.5: Production Physics/Chemistry/Biology-Aware Architecture.

Implements all 3 Urgent Pre-Launch Audit fixes:
  1. ExactFormulaPhysicsBlock:
     - Deleted round(M_0) Nitrogen Rule term (corrupts lipids >= 65 H above ~620 Da).
     - Exact sin^2(pi * RDBE) parity loss (exact Nitrogen Rule up to infinity Da).
     - ELEM_MAX_COUNTS = [90, 180, 24, 52, 8, 8, 20, 12, 8, 6] (handles C75H146O6 at 1143 Da!).
  2. DirectedPosetDiffBlockV25:
     - RMSNorm(d_r) on edge_u and edge_v, scaled by 1/sqrt(d_r), masked on padded tokens.
  3. BidirectionalColBERTMatcher:
     - Strict fp32 s_p2a + 0.30 * s_a2p + 0.35 * s_glob + learnable logit_scale + Z-loss.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.phys_spec_ed import (
    ADDUCT_FORMULA_DELTAS,
    IUPAC_MASSES,
    CrossCEKineticBlock,
    PhysSpecStem,
    RMSNorm,
)

# Raised caps for large natural products / lipids / saponins up to 1,500+ Da
ELEM_MAX_COUNTS = [90, 180, 24, 52, 8, 8, 20, 12, 8, 6]


@dataclass
class PhysSpecV25Config:
    d: int = 512
    n_heads: int = 8
    n_poset_layers: int = 6
    n_kin_layers: int = 2
    n_phys_layers: int = 2
    n_graph_layers: int = 4
    fp_bits: int = 4263
    ssl_mass_bins: int = 2048
    nl_rep_dim: int = 64


class DirectedPosetDiffBlockV25(nn.Module):
    """Differential Attention + normalized low-rank dynamic pairwise bias update."""

    def __init__(self, d: int = 512, n_heads: int = 8, idx: int = 0, d_r: int = 8):
        super().__init__()
        self.n_heads = n_heads
        self.d_h = d // n_heads
        self.d_sub = self.d_h // 2
        self.d_r = d_r

        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.q_norm = RMSNorm(self.d_h)
        self.k_norm = RMSNorm(self.d_h)
        self.sub_norm = RMSNorm(self.d_h)
        self.out_proj = nn.Linear(d, d, bias=False)

        # Low-rank dynamic pairwise bias update with RMSNorm(d_r) stability
        self.edge_u = nn.Linear(d, n_heads * d_r, bias=False)
        self.edge_v = nn.Linear(d, n_heads * d_r, bias=False)
        self.edge_u_norm = RMSNorm(d_r)
        self.edge_v_norm = RMSNorm(d_r)
        self.edge_gamma = nn.Parameter(torch.full((n_heads,), 0.05))

        lam_init = 0.8 - 0.6 * math.exp(-0.3 * idx)
        self.lam_logit = nn.Parameter(torch.full((n_heads,), math.log(lam_init / (1.0 - lam_init))))
        self.register_buffer("lam_init", torch.tensor(lam_init))

        self.norm2 = RMSNorm(d)
        h_ff = int(d * 8 / 3)
        self.w12 = nn.Linear(d, 2 * h_ff, bias=False)
        self.w3 = nn.Linear(h_ff, d, bias=False)

    def forward(
        self,
        H: torch.Tensor,
        pair_bias: torch.Tensor,
        peak_mask: torch.Tensor,
        spec_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, K, N, d = H.shape
        if spec_mask is not None:
            valid_mask = peak_mask & spec_mask.unsqueeze(-1)
        else:
            valid_mask = peak_mask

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

        key_valid = valid_mask.unsqueeze(2).unsqueeze(3)
        qry_valid = valid_mask.unsqueeze(2).unsqueeze(-1)
        s1 = s1.masked_fill(~key_valid, -1e4)
        s2 = s2.masked_fill(~key_valid, -1e4)

        kv_f = (key_valid & qry_valid).to(s1.dtype)
        A1 = F.softmax(s1, dim=-1) * kv_f
        A2 = F.softmax(s2, dim=-1) * kv_f
        lam = torch.sigmoid(self.lam_logit).view(1, 1, self.n_heads, 1, 1) * 0.9

        attn_out = self.sub_norm(torch.matmul(A1 - lam * A2, v)) * (1.0 - self.lam_init)
        attn_out = self.out_proj(attn_out.transpose(-3, -2).contiguous().view(B, K, N, d))
        pm_f = valid_mask.unsqueeze(-1).to(H.dtype)
        H = (H + attn_out) * pm_f

        u, g = self.w12(self.norm2(H)).chunk(2, dim=-1)
        H = (H + self.w3(u * F.silu(g))) * pm_f

        # Normalized low-rank dynamic pairwise bias update (masked on padded tokens)
        eu = self.edge_u_norm(self.edge_u(H).view(B, K, N, self.n_heads, self.d_r)).transpose(-3, -2)
        ev = self.edge_v_norm(self.edge_v(H).view(B, K, N, self.n_heads, self.d_r)).transpose(-3, -2)
        delta_b = (torch.matmul(eu, ev.transpose(-1, -2)) / math.sqrt(self.d_r)) * kv_f
        pair_bias = pair_bias + self.edge_gamma.view(1, 1, self.n_heads, 1, 1) * torch.tanh(delta_b)
        return H, pair_bias


class ExactFormulaPhysicsBlock(nn.Module):
    """Strict fp32 discrete per-element formula + exact RDBE parity + subformula conservation."""

    def __init__(self, d: int = 512):
        super().__init__()
        self.register_buffer("iupac_masses", IUPAC_MASSES)
        self.register_buffer("adduct_deltas", ADDUCT_FORMULA_DELTAS)
        self.norm = RMSNorm(d)
        self.elem_heads = nn.ModuleList([nn.Linear(d, k + 1) for k in ELEM_MAX_COUNTS])
        for i, k in enumerate(ELEM_MAX_COUNTS):
            self.register_buffer(f"bins_{i}", torch.arange(k + 1, dtype=torch.float32))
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
        B, K, N, _ = H.shape
        pm_f = peak_mask.float()
        h_n = self.norm(H)
        z_pool = (h_n * pm_f.unsqueeze(-1).to(h_n.dtype)).sum(dim=(1, 2)) / pm_f.sum(dim=(1, 2)).clamp(min=1.0).unsqueeze(-1)

        with torch.amp.autocast(device_type=H.device.type, enabled=False):
            zp32 = z_pool.float()
            hn32 = h_n.float()
            m0_32 = neutral_m0.float()
            nl32 = nl_mz.float()

            elem_logits: List[torch.Tensor] = []
            c_elems: List[torch.Tensor] = []
            z_loss_terms: List[torch.Tensor] = []
            for i, head in enumerate(self.elem_heads):
                lg = head(zp32)
                elem_logits.append(lg)
                z_loss_terms.append(torch.logsumexp(lg, dim=-1).pow(2).mean())
                probs = F.softmax(lg, dim=-1)
                bins = getattr(self, f"bins_{i}")
                c_elems.append((probs * bins).sum(dim=-1))
            c_parent = torch.stack(c_elems, dim=-1)  # [B, 10]
            formula_z_loss = sum(z_loss_terms) / len(z_loss_terms)
            p_rdbe = self.rdbe_head(zp32).squeeze(-1)

            add_delta = self.adduct_deltas[adduct_id]
            c_prec = (c_parent.unsqueeze(1) + add_delta).clamp(min=0.0)
            eps_h = 2.0 * torch.tanh(self.eps_h_head(hn32).squeeze(-1))

            alpha = torch.sigmoid(self.alpha_head(hn32))
            c_ion = alpha * c_prec.unsqueeze(2)
            c_ion_adj = c_ion.clone()
            c_ion_adj[..., 1] = torch.minimum(
                (c_ion_adj[..., 1] + eps_h).clamp(min=0.0),
                c_prec.unsqueeze(2)[..., 1],
            )
            c_nl = (c_prec.unsqueeze(2) - c_ion_adj).clamp(min=0.0)

            # Mask mass error when neutral_m0 <= 0 (Regime 2 Blind Precursor)
            has_m0 = (m0_32 > 1.0).float()
            d_mass_parent = (m0_32 - (c_parent * self.iupac_masses).sum(dim=-1)) * has_m0
            calc_nl_mass = (c_nl * self.iupac_masses).sum(dim=-1)
            d_mass_nl = (nl32 - calc_nl_mass) * pm_f * has_m0.view(B, 1, 1)

            c, h, n, _, p, _, f, cl, br, i_cnt = c_parent.unbind(dim=-1)
            calc_rdbe = c - (h + f + cl + br + i_cnt) / 2.0 + (n + p) / 2.0 + 1.0
            d_rdbe = p_rdbe - calc_rdbe
            # Exact Nitrogen Rule across all masses (0 Da to infinity): integer RDBE parity!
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
            "elem_logits": elem_logits,
            "formula_z_loss": formula_z_loss,
            "c_prec": c_prec,
            "c_ion": c_ion_adj,
            "peak_subf": c_ion_adj,
            "c_nl": c_nl,
            "mass_err_da": d_mass_parent,
            "delta_mass_nl": d_mass_nl,
            "delta_rdbe": d_rdbe,
            "rdbe_parity_loss": rdbe_parity_err.mean(),
        }
        return H_out, phys


class GraphormerV25(nn.Module):
    """2D molecular graph encoder supporting atom_type, degree, charge, hyb, ring_flag, spd, bond_type."""

    def __init__(self, d: int = 512, n_layers: int = 4, n_heads: int = 8):
        super().__init__()
        self.n_heads = n_heads
        self.d_h = d // n_heads
        self.atom_emb = nn.Embedding(16, d)
        self.deg_emb = nn.Embedding(8, d)
        self.chg_emb = nn.Embedding(9, d)   # charge + 4 clamped [0, 8]
        self.hyb_emb = nn.Embedding(8, d)
        self.ring_emb = nn.Embedding(4, d)
        self.bond_bias = nn.Embedding(6, n_heads)
        self.dist_bias = nn.Embedding(16, n_heads)

        self.layers = nn.ModuleList([nn.ModuleDict({
            "norm1": RMSNorm(d),
            "qkv": nn.Linear(d, 3 * d, bias=False),
            "out": nn.Linear(d, d, bias=False),
            "norm2": RMSNorm(d),
            "w12": nn.Linear(d, 4 * d, bias=False),
            "w3": nn.Linear(2 * d, d, bias=False),
        }) for _ in range(n_layers)])
        self.norm = RMSNorm(d)
        self.mol_proj = nn.Linear(d, d)

    def forward(self, mol: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        atom_type = mol["atom_type"]
        B, A = atom_type.shape
        X = (
            self.atom_emb(atom_type.clamp(0, 15))
            + self.deg_emb(mol["degree"].clamp(0, 7))
            + self.chg_emb((mol["charge"] + 4).clamp(0, 8))
            + self.hyb_emb(mol["hyb"].clamp(0, 7))
            + self.ring_emb(mol["ring_flag"].clamp(0, 3))
        )
        edge_bias = (self.bond_bias(mol["bond_type"].clamp(0, 5)) + self.dist_bias(mol["spd"].clamp(0, 15))).permute(0, 3, 1, 2)
        atom_mask = mol["atom_mask"]
        kv = atom_mask.unsqueeze(1).unsqueeze(2)
        qv = atom_mask.unsqueeze(1).unsqueeze(-1)
        am_f = atom_mask.unsqueeze(-1).to(X.dtype)

        for lyr in self.layers:
            xn = lyr["norm1"](X)
            q, k, v = lyr["qkv"](xn).chunk(3, dim=-1)
            q = q.view(B, A, self.n_heads, self.d_h).transpose(1, 2)
            k = k.view(B, A, self.n_heads, self.d_h).transpose(1, 2)
            v = v.view(B, A, self.n_heads, self.d_h).transpose(1, 2)
            logits = (torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_h) + edge_bias).masked_fill(~kv, -1e4)
            attn = F.softmax(logits, dim=-1) * (kv & qv).to(logits.dtype)
            out = lyr["out"](torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, A, -1))
            X = (X + out) * am_f
            u, g = lyr["w12"](lyr["norm2"](X)).chunk(2, dim=-1)
            X = (X + lyr["w3"](u * F.silu(g))) * am_f

        X = self.norm(X) * am_f
        z_mol = F.normalize(self.mol_proj((X * am_f).sum(dim=1) / am_f.sum(dim=1).clamp(min=1.0)).float(), dim=-1)
        return X, z_mol.to(X.dtype)


class BidirectionalColBERTMatcher(nn.Module):
    """Urgent Fix 3b: Strict fp32 Bidirectional Late Interaction + Global Cosine + Z-loss."""

    def __init__(self, d: int = 512, proj_dim: int = 128):
        super().__init__()
        self.peak_proj = nn.Linear(d, proj_dim, bias=False)
        self.atom_proj = nn.Linear(d, proj_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def forward(
        self,
        H_peaks: torch.Tensor,
        intens: torch.Tensor,
        peak_mask: torch.Tensor,
        z_spec: torch.Tensor,
        V_cands: torch.Tensor,
        z_cands: torch.Tensor,
        cand_atom_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """H_peaks: [B, K, N, D], V_cands: [B, C, A, D], z_cands: [B, C, D]."""
        with torch.amp.autocast(device_type=H_peaks.device.type, enabled=False):
            B, K, N, _ = H_peaks.shape
            _, C, A, _ = V_cands.shape
            u = F.normalize(self.peak_proj(H_peaks.float()).view(B, K * N, -1), dim=-1)  # [B, P, d_p]
            w = F.normalize(self.atom_proj(V_cands.float()), dim=-1)                     # [B, C, A, d_p]

            iw = (torch.sqrt(intens.float().clamp(min=0.0)) * peak_mask.float()).view(B, K * N)
            iw = iw / iw.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            p_valid = peak_mask.view(B, K * N)

            # [B, C, P, A]
            sim = torch.einsum("bpd,bcad->bcpa", u, w)
            sim_a = sim.masked_fill(~cand_atom_mask.unsqueeze(2), -1e4)
            s_p2a = (sim_a.max(dim=-1).values * iw.unsqueeze(1)).sum(dim=-1)  # [B, C]

            sim_p = sim.masked_fill(~p_valid.view(B, 1, K * N, 1), -1e4)
            am_f = cand_atom_mask.float()
            s_a2p = (sim_p.max(dim=2).values * am_f).sum(dim=-1) / am_f.sum(dim=-1).clamp(min=1.0)

            s_glob = torch.bmm(F.normalize(z_cands.float(), dim=-1), F.normalize(z_spec.float(), dim=-1).unsqueeze(-1)).squeeze(-1)
            raw_score = s_p2a + 0.30 * s_a2p + 0.35 * s_glob
            scale = self.logit_scale.float().clamp(max=math.log(50.0)).exp()
            logits = raw_score * scale
            z_loss = torch.logsumexp(logits, dim=-1).pow(2).mean()
            return {"logits": logits, "raw_score": raw_score, "s_p2a": s_p2a, "s_a2p": s_a2p, "s_glob": s_glob, "z_loss": z_loss}


class DeltaSiteLocalizerV25(nn.Module):
    """Strict fp32 delta_mass-conditioned peak-to-atom attachment-site localizer."""

    def __init__(self, d: int = 512):
        super().__init__()
        self.peak_q = nn.Linear(d, d)
        self.atom_k = nn.Linear(d, d)
        self.dm_proj = nn.Linear(1, d)

    def forward(
        self,
        H_peaks: torch.Tensor,
        peak_mask: torch.Tensor,
        is_shifted: torch.Tensor,
        is_conserved: torch.Tensor,
        delta_mass: torch.Tensor,
        V_atoms: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=H_peaks.device.type, enabled=False):
            dm_emb = self.dm_proj((delta_mass.float() / 200.0).unsqueeze(-1)).unsqueeze(1)
            q = self.peak_q(H_peaks.float()) + dm_emb
            k = self.atom_k(V_atoms.float())
            M_kv = torch.sigmoid(torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.size(-1))).clamp(1e-5, 1.0 - 1e-5)
            pm = peak_mask.float().unsqueeze(-1)
            s_edit = (
                (is_shifted.float().unsqueeze(-1) * torch.log(M_kv) + is_conserved.float().unsqueeze(-1) * torch.log(1.0 - M_kv)) * pm
            ).sum(dim=1)
            return s_edit.clamp(min=-50.0, max=50.0).masked_fill(~atom_mask, -1e9)


class PhysSpecEDv25(nn.Module):
    """Complete PhysSpec-ED v2.5 Architecture."""

    def __init__(self, cfg: PhysSpecV25Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        self.stem = PhysSpecStem(d, cfg.n_heads)
        self.poset_layers = nn.ModuleList([DirectedPosetDiffBlockV25(d, cfg.n_heads, idx=i) for i in range(cfg.n_poset_layers)])
        self.kin_layers = nn.ModuleList([CrossCEKineticBlock(d, cfg.n_heads) for _ in range(cfg.n_kin_layers)])
        self.phys_layers = nn.ModuleList([ExactFormulaPhysicsBlock(d) for _ in range(cfg.n_phys_layers)])

        # 4-Regime SSL Heads
        self.ssl_band_head = nn.Linear(d, cfg.ssl_mass_bins)
        self.ssl_nl_rep_head = nn.Linear(d, cfg.nl_rep_dim)
        self.ssl_blind_prec_head = nn.Linear(d, 2)
        self.ssl_proj = nn.Linear(d, d)

        # Supervised + Biological Heads
        self.fp_head = nn.Linear(d, cfg.fp_bits)
        self.is_np_head = nn.Linear(d, 1)
        self.np_like_head = nn.Linear(d, 1)
        self.spec_joint_proj = nn.Linear(d, d)

        self.graph_enc = GraphormerV25(d=d, n_layers=cfg.n_graph_layers, n_heads=cfg.n_heads)
        self.matcher = BidirectionalColBERTMatcher(d=d, proj_dim=128)
        self.delta_localizer = DeltaSiteLocalizerV25(d=d)

    @classmethod
    def from_preset(cls, preset: str = "base") -> "PhysSpecEDv25":
        if preset == "large":
            return cls(PhysSpecV25Config(d=768, n_heads=12, n_poset_layers=8, n_kin_layers=3, n_phys_layers=2, n_graph_layers=6))
        if preset == "sweetspot":
            return cls(PhysSpecV25Config(d=640, n_heads=10, n_poset_layers=8, n_kin_layers=2, n_phys_layers=2, n_graph_layers=5))
        return cls(PhysSpecV25Config(d=512, n_heads=8, n_poset_layers=6, n_kin_layers=2, n_phys_layers=2, n_graph_layers=4))

    def enable_ojasx(self) -> None:
        """Compile transformer backbones and stem MLPs with ojasx3 for faster, lower-VRAM training."""
        try:
            import ojasx3
            self.poset_layers = nn.ModuleList([ojasx3.compile(b) for b in self.poset_layers])
            self.kin_layers = nn.ModuleList([ojasx3.compile(b) for b in self.kin_layers])
            self.graph_enc = ojasx3.compile(self.graph_enc)
            stem_compiled = False
            try:
                self.stem.node_proj = ojasx3.compile(self.stem.node_proj)
                stem_compiled = True
            except Exception as stem_exc:
                print(f"ojasx3.compile stem fallback ({stem_exc}); keeping stem eager.", flush=True)
            self.ojasx_enabled = True
            print(f"ojasx3.compile enabled on poset_layers, kin_layers, graph_enc (stem={stem_compiled}).", flush=True)
        except Exception as exc:
            self.ojasx_enabled = False
            print(f"ojasx3.compile unavailable ({exc}); running vanilla PyTorch.", flush=True)

    def encode_spectra(self, spec: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        mz = spec["mz"]
        intens = spec["intens"]
        prec_mz = spec["prec_mz"]
        neutral_m0 = spec["neutral_m0"]
        adduct_id = spec["adduct_id"]
        mode_id = spec["mode_id"]
        ce_ev = spec["ce_ev"]
        log_bpi = spec["log_bpi"]
        is_timstof = (spec["inst_id"] == 0).float() if "inst_id" in spec else spec["is_timstof"]
        is_stepped = spec["is_stepped"]
        peak_mask = spec["peak_mask"]
        spec_mask = spec.get("spec_mask", None)

        nl_mz = (prec_mz.unsqueeze(-1) - mz).clamp(min=0.0)
        H, pair_bias = self.stem(
            mz, intens, prec_mz, neutral_m0, adduct_id, mode_id, ce_ev, log_bpi, is_timstof, is_stepped, peak_mask
        )
        for blk in self.poset_layers:
            H, pair_bias = blk(H, pair_bias, peak_mask, spec_mask)
        for blk in self.kin_layers:
            H = blk(H, mz, intens, ce_ev, mode_id, peak_mask)

        phys_last = None
        for blk in self.phys_layers:
            H, phys_last = blk(H, nl_mz, neutral_m0, adduct_id, peak_mask)

        pm_f = peak_mask.unsqueeze(-1).to(H.dtype)
        z_pool = (H * pm_f).sum(dim=(1, 2)) / pm_f.sum(dim=(1, 2)).clamp(min=1.0)
        z_spec = F.normalize(self.spec_joint_proj(z_pool).float(), dim=-1).to(H.dtype)
        return {"H_peaks": H, "z_pool": z_pool, "z_spec": z_spec, "formula": phys_last}

    def forward_ssl(self, spec: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        enc = self.encode_spectra(spec)
        zp = enc["z_pool"]
        return {
            "band_logits": self.ssl_band_head(zp).float(),
            "nl_rep_logits": self.ssl_nl_rep_head(zp).float(),
            "blind_prec_pred": self.ssl_blind_prec_head(zp).float(),
            "ssl_emb": F.normalize(self.ssl_proj(zp).float(), dim=-1),
        }

    def encode_molecules(self, mol: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.graph_enc(mol)

    def forward_supervised(self, spec: Dict[str, torch.Tensor], cand_mols: Dict[str, torch.Tensor]) -> Dict[str, Dict[str, torch.Tensor]]:
        enc = self.encode_spectra(spec)
        B, C, A = cand_mols["atom_type"].shape
        flat_mol = {
            "atom_type": cand_mols["atom_type"].view(B * C, A),
            "degree": cand_mols["degree"].view(B * C, A),
            "charge": cand_mols["charge"].view(B * C, A),
            "hyb": cand_mols["hyb"].view(B * C, A),
            "ring_flag": cand_mols["ring_flag"].view(B * C, A),
            "spd": cand_mols["spd"].view(B * C, A, A),
            "bond_type": cand_mols["bond_type"].view(B * C, A, A),
            "atom_mask": cand_mols["atom_mask"].view(B * C, A),
        }
        v_flat, z_flat = self.graph_enc(flat_mol)
        v_cands = v_flat.view(B, C, A, -1)
        z_cands = z_flat.view(B, C, -1)

        match = self.matcher(
            enc["H_peaks"], spec["intens"], spec["peak_mask"], enc["z_spec"],
            v_cands, z_cands, cand_mols["atom_mask"],
        )
        match["z_spec"] = enc["z_spec"]
        match["z_true"] = z_cands[:, 0, :]
        zp = enc["z_pool"]
        bio = {
            "fp_logits": self.fp_head(zp).float(),
            "is_np_logit": self.is_np_head(zp).squeeze(-1).float(),
            "np_likeness": self.np_like_head(zp).squeeze(-1).float(),
        }
        return {"match": match, "formula": enc["formula"], "bio": bio}
