#!/usr/bin/env python3
"""
TopSheaf-DPO v2 (`inference/topsheaf_dpo_engine.py`):
  1) Bitwise Topological Sheaf Complex (1-cut & 2-cut connected subgraphs + boundary degrees)
  2) Sheaf Cohomology Features (cleavage-boundary charge, nested poset H1, complement 0-cocycle closure)
  3) Active Categorical Double-Pushout De Novo (DPO-DeNovo + RDKit tautomer canonicalization)
"""
from __future__ import annotations

import itertools
import time
from functools import lru_cache
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
M_H, M_E = 1.00782503, 0.00054858

try:
    _TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
except Exception:
    _TAUT_ENUM = None

# Curated biological functional groups / ring fragments for DPO-DeNovo replacement
_BIO_BRICKS = [
    ("OH", "O", 17.00274),
    ("OMe", "OC", 31.01839),
    ("OEt", "OCC", 45.03404),
    ("Me", "C", 15.02347),
    ("Et", "CC", 29.03912),
    ("NH2", "N", 16.01872),
    ("NMe2", "N(C)C", 44.05002),
    ("COOH", "C(=O)O", 44.99765),
    ("Ac", "C(=O)C", 43.01839),
    ("CHO", "C=O", 29.00274),
    ("F", "F", 18.99840),
    ("Cl", "Cl", 34.96885),
    ("CH2OH", "CO", 31.01839),
    ("CONH2", "C(=O)N", 44.01364),
    ("Ph", "c1ccccc1", 77.03912),
    ("Hexose", "OC1OC(CO)C(O)C(O)C1O", 179.05556),
    ("Prenyl", "CC=C(C)C", 69.07043),
    ("Deoxyhexose", "OC1OC(C)C(O)C(O)C1O", 163.06065),
    ("Pentose", "OC1OCC(O)C(O)C1O", 149.04500),
    ("Glucuronide", "OC1OC(C(=O)O)C(O)C(O)C1O", 193.03483),
    ("Sulfate", "OS(=O)(=O)O", 96.95955),
    ("Phosphate", "OP(=O)(O)O", 96.96907),
    ("Malonyl", "C(=O)CC(=O)O", 87.00822),
    ("Benzoyl", "C(=O)c1ccccc1", 105.03404),
    ("SH", "S", 32.97990),
    ("SMe", "SC", 46.99555),
]

_ENZYMATIC_SMARTS: Tuple[Tuple[str, float, str], ...] = (
    ("+O_hydroxyl", 15.99491462, "[C,c;H1,H2,H3:1]>>[*:1][OH]"),
    ("-O_dehydroxyl", -15.99491462, "[C,c:1][OX2H1]>>[*:1]"),
    ("+CH2_methyl", 14.01565006, "[O,N;H1,H2:1]>>[*:1]C"),
    ("-CH2_demethyl", -14.01565006, "[O,N:1][CH3]>>[*:1]"),
    ("+H2_reduce", 2.01565006, "[C:1]=[C:2]>>[C:1][C:2]"),
    ("-H2_desat", -2.01565006, "[CH1,CH2:1]-[CH1,CH2:2]>>[*:1]=[*:2]"),
    ("+H2O_hydrate", 18.01056468, "[C:1]=[C:2]>>[C:1]([OH])[C:2]"),
    ("-H2O_dehydr", -18.01056468, "[C:1]([OH])-[CH1,CH2:2]>>[C:1]=[*:2]"),
    ("+C2H2O_acetyl", 42.01056468, "[OX2H1,NX3H1,NX3H2:1]>>[*:1]C(=O)C"),
    ("-C2H2O_deacetyl", -42.01056468, "[O,N:1]C(=O)[CH3]>>[*:1]"),
    ("+SO3_sulfate", 79.95681486, "[OX2H1:1]>>[*:1]S(=O)(=O)O"),
    ("+C6H10O5_hexose", 162.05282342, "[OX2H1:1]>>[*:1]C1OC(CO)C(O)C(O)C1O"),
    ("+C5H8_prenyl", 68.06260026, "[OX2H1,cH1:1]>>[*:1]CC=C(C)C"),
)

_COMPILED_RXNS: Optional[List[Tuple[str, float, object]]] = None
_PAIR_DELTAS_CACHE: Optional[Tuple[List[Tuple[float, int, int]], np.ndarray]] = None


def _get_enzymatic_rxns_and_pairs() -> Tuple[List[Tuple[str, float, object]], List[Tuple[float, int, int]], np.ndarray]:
    global _COMPILED_RXNS, _PAIR_DELTAS_CACHE
    if _COMPILED_RXNS is None:
        rxns: List[Tuple[str, float, object]] = []
        for name, dm, smarts in _ENZYMATIC_SMARTS:
            try:
                rxn = AllChem.ReactionFromSmarts(smarts)
                if rxn is not None:
                    rxns.append((name, float(dm), rxn))
            except Exception:
                continue
        _COMPILED_RXNS = rxns
        pairs: List[Tuple[float, int, int]] = []
        n_r = len(rxns)
        for i in range(n_r):
            ni, di, _ = rxns[i]
            for j in range(n_r):
                nj, dj, _ = rxns[j]
                if abs(di + dj) < 0.05 and ni[1:] == nj[1:]:
                    continue
                pairs.append((di + dj, i, j))
        pairs.sort(key=lambda x: x[0])
        _PAIR_DELTAS_CACHE = (pairs, np.array([p[0] for p in pairs], dtype=np.float64))
    assert _PAIR_DELTAS_CACHE is not None
    return _COMPILED_RXNS, _PAIR_DELTAS_CACHE[0], _PAIR_DELTAS_CACHE[1]


def _canonicalize_tautomer(mol: Chem.Mol) -> Optional[str]:
    try:
        if _TAUT_ENUM is not None:
            mol = _TAUT_ENUM.Canonicalize(mol)
        return Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    except Exception:
        try:
            return Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
        except Exception:
            return None


@lru_cache(maxsize=32768)
def extract_topological_sheaf_complex_cached(
    smiles: str,
) -> Optional[Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
    """
    Extracts connected subgraph sheaf complex for a SMILES:
      returns (n_atoms, bitmasks, cut_order, boundary_deg, atom_counts, sub_masses, parent_mass)
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    n_atoms = mol.GetNumAtoms()
    if n_atoms == 0:
        return None

    parent_mass = float(Descriptors.ExactMolWt(mol))
    full_mask = (1 << n_atoms) - 1

    records: Dict[int, Tuple[int, int, int, float]] = {
        full_mask: (0, 0, n_atoms, parent_mass)
    }

    def _add_frags(bond_ids: List[int], c_ord: int) -> None:
        try:
            frag_mol = Chem.FragmentOnBonds(mol, bond_ids, addDummies=False)
            frags_atoms = Chem.GetMolFrags(frag_mol, asMols=False, sanitizeFrags=False)
        except Exception:
            return
        need_idx = []
        masks_list = []
        for idx_f, a_tup in enumerate(frags_atoms):
            if len(a_tup) < 2:
                masks_list.append(0)
                continue
            mask = 0
            for ai in a_tup:
                mask |= 1 << int(ai)
            masks_list.append(mask)
            prev = records.get(mask)
            if prev is None or c_ord < prev[0]:
                need_idx.append(idx_f)
        if not need_idx:
            return
        try:
            frags_mols = Chem.GetMolFrags(frag_mol, asMols=True, sanitizeFrags=False)
        except Exception:
            return
        for idx_f in need_idx:
            a_tup = frags_atoms[idx_f]
            mask = masks_list[idx_f]
            fm = frags_mols[idx_f]
            try:
                mass = float(Descriptors.ExactMolWt(fm))
            except Exception:
                continue
            b_deg = 0
            a_set = set(a_tup)
            for ai in a_tup:
                for nb in mol.GetAtomWithIdx(int(ai)).GetNeighbors():
                    if nb.GetIdx() not in a_set:
                        b_deg += 1
            prev = records.get(mask)
            if prev is None or c_ord < prev[0]:
                records[mask] = (c_ord, b_deg, len(a_tup), mass)

    single_b = [b.GetIdx() for b in mol.GetBonds() if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE]
    for b1 in single_b:
        _add_frags([b1], 1)

    ring_b = [b.GetIdx() for b in mol.GetBonds() if b.IsInRing() and not b.GetIsAromatic()][:16]
    if not ring_b:
        ring_b = [b.GetIdx() for b in mol.GetBonds() if b.IsInRing()][:12]
    for b1, b2 in itertools.combinations((single_b + ring_b)[:18], 2):
        _add_frags([b1, b2], 2)

    masks = np.array(list(records.keys()), dtype=object)
    vals = list(records.values())
    cut_order = np.array([v[0] for v in vals], dtype=np.int32)
    boundary_deg = np.array([v[1] for v in vals], dtype=np.int32)
    atom_counts = np.array([v[2] for v in vals], dtype=np.int32)
    sub_masses = np.array([v[3] for v in vals], dtype=np.float64)
    return n_atoms, masks, cut_order, boundary_deg, atom_counts, sub_masses, parent_mass


def compute_topsheaf_cohomology_features(
    smiles: str,
    obs_mzs: np.ndarray,
    obs_ints: np.ndarray,
    is_pos: bool = True,
    ppm_tol: float = 15.0,
) -> Dict[str, float]:
    """
    Computes Topological Sheaf Cohomology scores for a candidate against observed MS2 peaks:
      - sheaf_boundary_score
      - sheaf_poset_h1
      - sheaf_complement_closure
      - sheaf_composite
    """
    zero_out = {
        "sheaf_boundary_score": 0.0,
        "sheaf_poset_h1": 0.0,
        "sheaf_complement_closure": 0.0,
        "sheaf_composite": 0.0,
    }
    obs_mzs = np.asarray(obs_mzs, dtype=np.float64)
    obs_ints = np.asarray(obs_ints, dtype=np.float64)
    if len(obs_mzs) == 0:
        return zero_out
    comp = extract_topological_sheaf_complex_cached(smiles)
    if comp is None:
        return zero_out
    n_atoms, masks, cut_order, boundary_deg, _, sub_masses, _ = comp
    if len(sub_masses) <= 1:
        return zero_out

    c_shift = -M_E if is_pos else +M_E
    h_shifts = np.array([-1, 0, 1], dtype=np.float64) * M_H + c_shift
    theo = sub_masses[:, None] + h_shifts[None, :]  # [F, 3]
    tol = np.maximum(0.005, obs_mzs * ppm_tol * 1e-6)  # [P]

    # Distance matrix [F, P]
    diff = np.min(np.abs(theo[:, None, :] - obs_mzs[None, :, None]), axis=-1)
    hit_fp = diff <= tol[None, :]
    obs_f = hit_fp.any(axis=1)
    n_obs = int(obs_f.sum())
    if n_obs == 0:
        return zero_out

    # 1. Cleavage-boundary charge amplification
    tot_int = float(obs_ints.sum()) + 1e-9
    pk_hit = hit_fp.any(axis=0)
    b_weights = np.where(cut_order > 0, np.clip(boundary_deg, 1, 4) / (1.0 + 0.5 * cut_order), 0.5)
    f_peak_int = np.where(hit_fp, obs_ints[None, :], 0.0).max(axis=1)
    sheaf_boundary = float((f_peak_int * b_weights).sum() / (tot_int * 2.0))
    sheaf_boundary = float(np.clip(sheaf_boundary, 0.0, 1.0))

    # 2. Bitwise Poset 1-Cohomology (strict nested chains U_c subset U_p)
    obs_masks = [int(masks[i]) for i in np.where(obs_f)[0]]
    obs_mask_set = set(obs_masks)
    full_mask = (1 << n_atoms) - 1
    in_chain = 0
    comp_hits = 0
    for m_u in obs_masks:
        if m_u == full_mask:
            continue
        if (full_mask ^ m_u) in obs_mask_set:
            comp_hits += 1
        for m_p in obs_masks:
            if m_p != m_u and (m_u & m_p) == m_u:
                in_chain += 1
                break
    denom = max(1, len(obs_masks) - (1 if full_mask in obs_mask_set else 0))
    poset_h1 = float(in_chain / denom)
    comp_closure = float(comp_hits / denom)

    # Blend with overall matched peak intensity fraction
    matched_tic = float(obs_ints[pk_hit].sum() / tot_int)
    composite = float(0.40 * sheaf_boundary + 0.30 * poset_h1 + 0.15 * comp_closure + 0.15 * matched_tic)
    return {
        "sheaf_boundary_score": sheaf_boundary,
        "sheaf_poset_h1": poset_h1,
        "sheaf_complement_closure": comp_closure,
        "sheaf_composite": composite,
    }


def synthesize_dpo_denovo_candidates(
    analog_smiles: str,
    target_m0: float,
    site_probs: np.ndarray,
    mass_tol: float = 0.018,
    max_out: int = 8,
) -> List[Tuple[str, float, str]]:
    """
    Active Categorical Double-Pushout De Novo synthesis:
      1) Ranks attachment sites by site_probs
      2) Cleaves terminal substituent L (or attaches directly to H-bearing atom)
      3) Glues biological brick R_m whose net delta matches target_m0 within +-mass_tol
      4) Canonicalizes tautomers & deduplicates
    """
    mol = Chem.MolFromSmiles(analog_smiles)
    if mol is None:
        return []
    m_a = float(Descriptors.ExactMolWt(mol))
    dm_needed = target_m0 - m_a
    if abs(dm_needed) < 0.5 or abs(dm_needed) > 220.0:
        return []

    n_atoms = mol.GetNumAtoms()
    if len(site_probs) < n_atoms:
        sp = np.ones(n_atoms, dtype=np.float32) / max(1, n_atoms)
    else:
        sp = np.asarray(site_probs[:n_atoms], dtype=np.float32)
    top_sites = np.argsort(-sp)[: min(6, n_atoms)]

    out: Dict[str, Tuple[float, str]] = {}

    # Case A: Direct addition of brick R_m - H (dm_needed ~ m_brick - 1.007825)
    for b_name, b_smi, b_mass in _BIO_BRICKS:
        net_dm = b_mass - M_H
        if abs(net_dm - dm_needed) <= mass_tol:
            b_mol = Chem.MolFromSmiles(b_smi)
            if b_mol is None:
                continue
            for ai in top_sites:
                atom = mol.GetAtomWithIdx(int(ai))
                if atom.GetTotalNumHs() < 1:
                    continue
                try:
                    rw = Chem.RWMol(Chem.CombineMols(mol, b_mol))
                    rw.AddBond(int(ai), n_atoms, Chem.BondType.SINGLE)
                    cand = rw.GetMol()
                    Chem.SanitizeMol(cand)
                    if abs(float(Descriptors.ExactMolWt(cand)) - target_m0) > mass_tol:
                        continue
                    csmi = _canonicalize_tautomer(cand)
                    if csmi and "." not in csmi:
                        conf = float(sp[int(ai)])
                        if csmi not in out or conf > out[csmi][0]:
                            out[csmi] = (conf, f"add_{b_name}")
                except Exception:
                    continue

    # Case B: Swap a 1-bond terminal group at top_sites with H (hydrogenolysis) or another brick
    for ai in top_sites:
        atom = mol.GetAtomWithIdx(int(ai))
        for bond in atom.GetBonds():
            if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
                continue
            try:
                em = Chem.FragmentOnBonds(mol, [bond.GetIdx()], addDummies=False)
                frags = Chem.GetMolFrags(em, asMols=False, sanitizeFrags=False)
                frag_mols = Chem.GetMolFrags(em, asMols=True, sanitizeFrags=False)
                if len(frags) != 2:
                    continue
                keep_idx = 0 if int(ai) in frags[0] else 1
                core_mol = frag_mols[keep_idx]
                core_atoms = frags[keep_idx]
                if core_mol.GetNumAtoms() < 4:
                    continue
                try:
                    Chem.SanitizeMol(core_mol)
                except Exception:
                    continue
                attach_idx = list(core_atoms).index(int(ai))
                core_mass = float(Descriptors.ExactMolWt(core_mol))
                if abs(core_mass - target_m0) <= mass_tol:
                    c_h = Chem.Mol(core_mol)
                    Chem.SanitizeMol(c_h)
                    if abs(float(Descriptors.ExactMolWt(c_h)) - target_m0) <= mass_tol:
                        csmi = _canonicalize_tautomer(c_h)
                        if csmi and "." not in csmi:
                            conf = float(sp[int(ai)]) * 1.05
                            if csmi not in out or conf > out[csmi][0]:
                                out[csmi] = (conf, "cleave_H")
                for b_name, b_smi, b_mass in _BIO_BRICKS:
                    # core_mass already carries +M_H at attach_idx, so gluing b_smi removes M_H
                    if abs((core_mass + b_mass - M_H) - target_m0) <= mass_tol:
                        b_mol = Chem.MolFromSmiles(b_smi)
                        if b_mol is None:
                            continue
                        rw = Chem.RWMol(Chem.CombineMols(core_mol, b_mol))
                        rw.AddBond(attach_idx, core_mol.GetNumAtoms(), Chem.BondType.SINGLE)
                        cand = rw.GetMol()
                        Chem.SanitizeMol(cand)
                        if abs(float(Descriptors.ExactMolWt(cand)) - target_m0) > mass_tol:
                            continue
                        csmi = _canonicalize_tautomer(cand)
                        if csmi and "." not in csmi:
                            conf = float(sp[int(ai)]) * 1.1
                            if csmi not in out or conf > out[csmi][0]:
                                out[csmi] = (conf, f"swap_{b_name}")
            except Exception:
                continue

    ranked = sorted([(smi, cf, rl) for smi, (cf, rl) in out.items()], key=lambda x: x[1], reverse=True)
    return ranked[:max_out]


def _apply_smarts_weighted(
    mol: Chem.Mol,
    rxn: object,
    site_probs: Optional[np.ndarray] = None,
    max_prods: int = 8,
) -> List[Tuple[str, Chem.Mol, float, float]]:
    out: List[Tuple[str, Chem.Mol, float, float]] = []
    seen: Dict[str, int] = {}
    try:
        prods = rxn.RunReactants((mol,))
    except Exception:
        return out
    n_at = mol.GetNumAtoms()
    has_sp = site_probs is not None and len(site_probs) >= n_at and n_at > 0
    mean_prob = float(np.mean(site_probs[:n_at])) if has_sp else 0.5
    matched_sites: List[int] = []
    if has_sp:
        try:
            tmpl = rxn.GetReactantTemplate(0)
            for match in mol.GetSubstructMatches(tmpl):
                if match:
                    matched_sites.append(int(match[0]))
        except Exception:
            matched_sites = []

    for prod_idx, tup in enumerate(prods):
        if not tup or prod_idx >= 32:
            break
        pm = tup[0]
        try:
            site_conf = mean_prob
            if has_sp:
                r_idxs = [
                    a.GetIntProp("react_atom_idx")
                    for a in pm.GetAtoms()
                    if a.HasProp("react_atom_idx") and 0 <= a.GetIntProp("react_atom_idx") < n_at
                ]
                if prod_idx < len(matched_sites) and 0 <= matched_sites[prod_idx] < n_at:
                    site_conf = float(site_probs[matched_sites[prod_idx]])
                elif r_idxs:
                    site_conf = float(max(site_probs[ri] for ri in r_idxs))
            Chem.SanitizeMol(pm)
            Chem.Kekulize(Chem.Mol(pm))
            smi = _canonicalize_tautomer(pm)
            if not smi or "." in smi:
                continue
            if smi in seen:
                idx_prev = seen[smi]
                if site_conf > out[idx_prev][3]:
                    out[idx_prev] = (smi, out[idx_prev][1], out[idx_prev][2], site_conf)
                continue
            pm_can = Chem.MolFromSmiles(smi) or pm
            mw = float(Descriptors.ExactMolWt(pm_can))
            seen[smi] = len(out)
            out.append((smi, pm_can, mw, site_conf))
        except Exception:
            continue
    out.sort(key=lambda x: -x[3])
    return out[:max_prods]


def synthesize_dpo_denovo_2hop(
    analog_smiles: str,
    target_m0: float,
    site_probs: np.ndarray,
    site_predictor: Optional[Callable[[str, float], np.ndarray]] = None,
    mass_tol: float = 0.018,
    max_out: int = 10,
    beam_k: int = 6,
    max_wall_sec: float = 0.25,
) -> List[Tuple[str, float, str]]:
    """
    2-Hop DeltaLocalizer-guided Enzymatic + DPO Beam Search for Class-3 De Novo recovery.
    Combines fixed 1-hop DPO, 1-hop enzymatic SMARTS, and binary-searched 2-hop SMARTS pairs.
    """
    t0 = time.perf_counter()
    mol = Chem.MolFromSmiles(analog_smiles)
    if mol is None or target_m0 <= 50.0:
        return []
    m_seed = float(Descriptors.ExactMolWt(mol))
    dm_needed = target_m0 - m_seed
    if abs(dm_needed) < 0.5 or abs(dm_needed) > 260.0:
        return []

    out: Dict[str, Tuple[float, str]] = {}
    seen_ik: set = set()

    def _record(csmi: str, conf: float, label: str, cmol: Optional[Chem.Mol] = None) -> None:
        if not csmi or "." in csmi:
            return
        m_chk = cmol or Chem.MolFromSmiles(csmi)
        if m_chk is None:
            return
        if abs(float(Descriptors.ExactMolWt(m_chk)) - target_m0) > mass_tol:
            return
        try:
            ik14 = Chem.MolToInchiKey(m_chk)[:14]
        except Exception:
            ik14 = ""
        if ik14 and ik14 in seen_ik and csmi not in out:
            return
        if ik14:
            seen_ik.add(ik14)
        if csmi not in out or conf > out[csmi][0]:
            out[csmi] = (conf, label)

    # 1. Fixed 1-hop DPO (addition + swap + hydrogenolysis)
    for dsmi, dconf, dlab in synthesize_dpo_denovo_candidates(
        analog_smiles, target_m0, site_probs, mass_tol=mass_tol, max_out=max_out
    ):
        _record(dsmi, float(dconf), dlab)

    rxns, pair_deltas, pair_arr = _get_enzymatic_rxns_and_pairs()
    if not rxns:
        ranked = sorted([(s, c, l) for s, (c, l) in out.items()], key=lambda x: -x[1])
        return ranked[:max_out]

    # 2. 1-hop SMARTS (captures redox/hydration/glycosylation/prenylation)
    for r_name, r_dm, rxn in rxns:
        if time.perf_counter() - t0 > max_wall_sec:
            break
        if abs(r_dm - dm_needed) <= mass_tol:
            for csmi, cmol, _, prob in _apply_smarts_weighted(mol, rxn, site_probs, max_prods=4):
                _record(csmi, float(prob) * 1.02, f"smarts1_{r_name}", cmol)

    # 3. Binary-searched 2-hop beam over enzymatic SMARTS pairs
    if len(pair_arr) > 0 and (time.perf_counter() - t0) < max_wall_sec:
        lo = int(np.searchsorted(pair_arr, dm_needed - mass_tol, side="left"))
        hi = int(np.searchsorted(pair_arr, dm_needed + mass_tol, side="right"))
        by_first: Dict[int, List[int]] = {}
        for idx in range(lo, hi):
            _, i1, i2 = pair_deltas[idx]
            by_first.setdefault(i1, []).append(i2)

        for i1, i2_list in by_first.items():
            if time.perf_counter() - t0 > max_wall_sec:
                break
            n1, _, rxn1 = rxns[i1]
            inters = _apply_smarts_weighted(mol, rxn1, site_probs, max_prods=beam_k)
            if not inters:
                continue
            inters.sort(key=lambda x: -x[3])
            for _, inter_mol, inter_mw, h1_conf in inters[:beam_k]:
                if time.perf_counter() - t0 > max_wall_sec:
                    break
                sp2: Optional[np.ndarray] = None
                if site_predictor is not None and (time.perf_counter() - t0) < (max_wall_sec * 0.85):
                    try:
                        sp2 = site_predictor(Chem.MolToSmiles(inter_mol), float(target_m0 - inter_mw))
                    except Exception:
                        sp2 = None
                for i2 in i2_list:
                    if time.perf_counter() - t0 > max_wall_sec:
                        break
                    n2, _, rxn2 = rxns[i2]
                    for csmi2, cmol2, _, h2_conf in _apply_smarts_weighted(inter_mol, rxn2, sp2, max_prods=4):
                        _record(csmi2, 0.85 * float(h1_conf) * float(h2_conf), f"2hop_{n1}__{n2}", cmol2)

    ranked = sorted([(smi, cf, rl) for smi, (cf, rl) in out.items()], key=lambda x: x[1], reverse=True)
    return ranked[:max_out]
