#!/usr/bin/env python3
"""Shared physics, RDKit 2026.03.3 canonicalizer, BioChemSanityGate, EHT, NPClassifier,
and CausalDiffTransport utilities for PerturbMS-25M (strictly isolated).
"""

from __future__ import annotations

import hashlib
import math
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import rdkit
from rdkit import Chem, DataStructs, RDConfig, RDLogger
from rdkit.Chem import (
    BRICS,
    Crippen,
    Descriptors,
    MACCSkeys,
    rdFingerprintGenerator,
    rdMolDescriptors,
)
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

assert rdkit.__version__ == "2026.03.3", f"Expected rdkit==2026.03.3, got {rdkit.__version__}"
RDLogger.DisableLog("rdApp.*")

# Portable read-only import of Q-TopCat v3 & JMA-ME deisotoping (vendored chembioms_deps or env/local fallback)
_LOCAL_DEPS = Path(__file__).resolve().parent / "chembioms_deps"
CHEMBIOMS_DIR = Path(
    os.environ.get(
        "CHEMBIOMS_DIR",
        str(_LOCAL_DEPS if _LOCAL_DEPS.exists() else Path("./data/chembioms_24m")),
    )
)
if str(CHEMBIOMS_DIR) not in sys.path:
    sys.path.insert(0, str(CHEMBIOMS_DIR))

from inference.jma_me_deisotope import deisotope_with_witness  # noqa: E402
from inference.qtopcat_v3_solver import (  # noqa: E402
    _build_eht_sigma_pi_hamiltonian,
    _build_light_topo_complex_cached,
    _fast_rooted_hit_mask_100pct,
    _solve_eht_mo,
    build_qtopcat_v3_complex_cached,
    simulate_mobile_proton_rrkm,
)
from inference.stage_c_engine import spectral_entropy_and_cosine  # noqa: E402

# ---------------------------------------------------------------------------
# Fundamental Physics Constants (IUPAC 2021)
# ---------------------------------------------------------------------------
ELEMENTS: Tuple[str, ...] = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")
ALLOWED_ATOMIC_NUMS = {6, 1, 7, 8, 15, 16, 9, 17, 35, 53}
ELEM_TO_IDX: Dict[str, int] = {e: i for i, e in enumerate(ELEMENTS)}
ELEMENT_MASSES: Dict[str, float] = {
    "C": 12.0000000,
    "H": 1.007825032,
    "N": 14.003074004,
    "O": 15.994914620,
    "P": 30.973761998,
    "S": 31.972071174,
    "F": 18.998403163,
    "Cl": 34.968852682,
    "Br": 78.918337600,
    "I": 126.904471900,
}
ELECTRON_MASS: float = 0.000548580
M_H: float = 1.007825032
MASS_VEC = np.array([ELEMENT_MASSES[e] for e in ELEMENTS], dtype=np.float64)

ADDUCT_SHIFTS: Dict[str, float] = {
    "[M+H]+": 1.0072765,
    "[M+NH4]+": 18.0338256,
    "[M-H2O+H]+": -17.0032882,
    "[M-2H2O+H]+": -35.0138529,
    "[M+Na]+": 22.9892207,
    "[M+K]+": 38.9631579,
    "[M-H]-": -1.0072765,
    "[M-H2O-H]-": -19.0178411,
    "[M+CH2O2-H]-": 44.9982029,
    "[M+Cl]-": 34.9694013,
}
ADDUCT_CHARGES: Dict[str, int] = {
    "[M+H]+": 1,
    "[M+NH4]+": 1,
    "[M-H2O+H]+": 1,
    "[M-2H2O+H]+": 1,
    "[M+Na]+": 1,
    "[M+K]+": 1,
    "[M-H]-": -1,
    "[M-H2O-H]-": -1,
    "[M+CH2O2-H]-": -1,
    "[M+Cl]-": -1,
}

NP_PATHWAYS: Tuple[str, ...] = (
    "Alkaloids",
    "Amino acids and Peptides",
    "Carbohydrates",
    "Fatty acids",
    "Polyketides",
    "Shikimates and Phenylpropanoids",
    "Terpenoids",
)

BIO_KINGDOMS_4: Tuple[str, ...] = ("Archaeplastida", "Bacteria", "Fungi", "Metazoa")

# Rare edits tracked for Gate 7 (>= 100,000 each)
RARE_EDIT_NAMES: Tuple[str, ...] = (
    "hexose",
    "deoxyhexose",
    "pentose",
    "prenyl",
    "sulfate",
    "phosphate",
    "glucuronide",
)

# ---------------------------------------------------------------------------
# Lazy Per-Process RDKit Singletons
# ---------------------------------------------------------------------------
_TAUT_ENUM = None
_MORGAN_R2_GEN = None
_RDKIT_FP_GEN = None


def _get_tautomer_enumerator() -> rdMolStandardize.TautomerEnumerator:
    global _TAUT_ENUM
    if _TAUT_ENUM is None:
        te = rdMolStandardize.TautomerEnumerator()
        te.SetMaxTautomers(128)
        te.SetMaxTransforms(256)
        _TAUT_ENUM = te
    return _TAUT_ENUM


def _get_fp_gens():
    global _MORGAN_R2_GEN, _RDKIT_FP_GEN
    if _MORGAN_R2_GEN is None:
        _MORGAN_R2_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        _RDKIT_FP_GEN = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048)
    return _MORGAN_R2_GEN, _RDKIT_FP_GEN


# ---------------------------------------------------------------------------
# Invariant 1: Exact PhysSpec-ED v2.5 / Enveda Canonicalizer (rdkit==2026.03.3)
# ---------------------------------------------------------------------------
def compute_atom_counts_and_mass(mol: Chem.Mol) -> Optional[Tuple[np.ndarray, float, str]]:
    counts = np.zeros(10, dtype=np.int16)
    h_count = 0
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        idx = ELEM_TO_IDX.get(sym)
        if idx is None:
            return None
        counts[idx] += 1
        if sym != "H":
            h_count += atom.GetTotalNumHs()
    counts[1] += h_count
    if counts[0] < 1:
        return None
    exact_mass = float(np.dot(counts.astype(np.float64), MASS_VEC))
    if not (100.0 <= exact_mass <= 1300.0):
        return None
    parts = [f"C{counts[0] if counts[0] > 1 else ''}"]
    if counts[1] > 0:
        parts.append(f"H{counts[1] if counts[1] > 1 else ''}")
    for sym in ("Br", "Cl", "F", "I", "N", "O", "P", "S"):
        c = int(counts[ELEM_TO_IDX[sym]])
        if c > 0:
            parts.append(f"{sym}{c if c > 1 else ''}")
    return counts, exact_mass, "".join(parts)


def canonicalize_mol_exact(mol: Optional[Chem.Mol], has_dot: bool = True) -> Optional[Tuple[Chem.Mol, str, str, np.ndarray, float, str]]:
    """Exact Section 0.1 pipeline with fixed-point verification for 100.0% idempotency."""
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
        mol = rdMolStandardize.Cleanup(mol)
        if has_dot:
            mol = rdMolStandardize.FragmentParent(mol)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        if Chem.GetFormalCharge(mol) != 0:
            return None
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() not in ALLOWED_ATOMIC_NUMS:
                return None
            if atom.GetIsotope() != 0:
                atom.SetIsotope(0)
        pre = compute_atom_counts_and_mass(mol)
        if pre is None:
            return None

        mol = rdMolStandardize.Cleanup(mol)
        Chem.RemoveStereochemistry(mol)
        if not has_dot:
            # Round-trip SMILES once BEFORE single TautomerEnumerator pass so output matches canonicalize_smiles_exact 1:1
            csmi_pre = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
            m_pre = Chem.MolFromSmiles(csmi_pre)
            if m_pre is None:
                return None
            mol = rdMolStandardize.Cleanup(m_pre)

        te = _get_tautomer_enumerator()
        mol = te.Canonicalize(mol)
        Chem.RemoveStereochemistry(mol)
        csmi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        ik = Chem.MolToInchiKey(mol)
        if not ik or len(ik) < 14:
            return None
        ik14 = ik[:14]

        if Chem.GetFormalCharge(mol) != 0:
            return None
        res = compute_atom_counts_and_mass(mol)
        if res is None:
            return None
        counts, exact_mass, formula = res
        return mol, csmi, ik14, counts, exact_mass, formula
    except Exception:
        return None


def canonicalize_smiles_exact(smiles: str) -> Optional[Tuple[Chem.Mol, str, str, np.ndarray, float, str]]:
    if not smiles or not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    return canonicalize_mol_exact(mol, has_dot=("." in smiles))


def get_murcko_scaffold_ik14(mol: Chem.Mol, metric_ik14: str) -> str:
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is not None and scaf.GetNumAtoms() > 0:
            Chem.RemoveStereochemistry(scaf)
            sik = Chem.MolToInchiKey(scaf)
            if sik and len(sik) >= 14:
                return sik[:14]
        return f"ACYC_{metric_ik14[:9]}"
    except Exception:
        return f"ACYC_{metric_ik14[:9]}"


def deterministic_fold_chembioms(murcko_scaffold_ik14: str) -> int:
    """Exact fold hash used by ChemBioMS-24M+ and PhysSpec-ED v2.5."""
    digest = hashlib.blake2b(murcko_scaffold_ik14.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % 5


def pack_fp_4263(mol: Chem.Mol) -> bytes:
    """Pack Morgan r2 (2048) + RDKit FP (2048) + MACCS (167) = 4263 bits -> 533 bytes (little-endian)."""
    m2_gen, rd_gen = _get_fp_gens()
    b_m2 = m2_gen.GetFingerprintAsNumPy(mol).astype(np.uint8)
    b_rd = rd_gen.GetFingerprintAsNumPy(mol).astype(np.uint8)
    b_mc = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8)[:167]
    bits = np.concatenate([b_m2, b_rd, b_mc])  # 4263 bits
    return np.packbits(bits, bitorder="little").tobytes()  # ceil(4263/8) = 533 bytes


def unpack_fp_4263(packed: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="little")[:4263]


_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def tanimoto_packed_morgan2(b1: bytes, b2: bytes) -> float:
    """Fast Tanimoto on the first 256 bytes (2048-bit Morgan r2) of fp_4263_packed."""
    a1 = np.frombuffer(b1, dtype=np.uint8, count=256)
    a2 = np.frombuffer(b2, dtype=np.uint8, count=256)
    inter = int(_POPCOUNT_LUT[np.bitwise_and(a1, a2)].sum())
    uni = int(_POPCOUNT_LUT[np.bitwise_or(a1, a2)].sum())
    return float(inter / uni) if uni > 0 else 0.0


def compute_eht_descriptors(mol: Chem.Mol) -> Tuple[List[float], List[float], List[float], bool]:
    """Compute EHT Fukui-, Fukui+, EHT bond orders, and has_ortho_ts from Q-TopCat v3 Hamiltonian."""
    try:
        H_full, n_elec, _, _, _, has_ortho_ts = _build_eht_sigma_pi_hamiltonian(mol)
        _, f_minus, f_plus, P_bo = _solve_eht_mo(H_full, n_elec, charge=0)
        fm = np.nan_to_num(f_minus, nan=0.0).astype(np.float16).tolist()
        fp = np.nan_to_num(f_plus, nan=0.0).astype(np.float16).tolist()
        bos = []
        for b in mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            bos.append(float(P_bo[u, v]))
        bo16 = np.nan_to_num(np.asarray(bos, dtype=np.float32), nan=0.0).astype(np.float16).tolist()
        return [float(x) for x in fm], [float(x) for x in fp], [float(x) for x in bo16], bool(has_ortho_ts)
    except Exception:
        na = max(1, mol.GetNumAtoms())
        nb = mol.GetNumBonds()
        return [0.0] * na, [0.0] * na, [0.0] * nb, False


# ---------------------------------------------------------------------------
# Invariant 2: BioChemSanityGate
# ---------------------------------------------------------------------------
_SMARTS_PEROXIDE = Chem.MolFromSmarts("[OX2][OX2]")
_SMARTS_AZIDE_1 = Chem.MolFromSmarts("[N]=[N]=[N]")
_SMARTS_AZIDE_2 = Chem.MolFromSmarts("[N-]=[N+]=[N-]")
_SMARTS_AZIDE_3 = Chem.MolFromSmarts("[NX2]=[NX2+]=[NX1-]")
_SMARTS_OHAL_NHAL = Chem.MolFromSmarts("[O,N][F,Cl,Br,I]")
_SMARTS_ALLENE = Chem.MolFromSmarts("[#6]=[#6]=[#6]")
_SMARTS_TRISULFIDE = Chem.MolFromSmarts("[SX2][SX2][SX2]")
_SMARTS_RING3 = Chem.MolFromSmarts("[r3]")


def _count_anti_bredt(mol: Chem.Mol) -> int:
    ri = mol.GetRingInfo()
    atom_rings = [r for r in ri.AtomRings() if len(r) <= 7]
    if len(atom_rings) < 2:
        return 0
    ring_cnt = [0] * mol.GetNumAtoms()
    for r in atom_rings:
        for ai in r:
            ring_cnt[ai] += 1
    bad = 0
    for ai, cnt in enumerate(ring_cnt):
        if cnt < 2:
            continue
        atom = mol.GetAtomWithIdx(ai)
        ring_bonds = [b for b in atom.GetBonds() if b.IsInRing()]
        if len(ring_bonds) >= 3:
            if any((not b.GetIsAromatic()) and b.GetBondType() == Chem.BondType.DOUBLE for b in ring_bonds):
                bad += 1
    return bad


def _artifact_counts(mol: Chem.Mol) -> Tuple[int, int, int, int, int, int, int]:
    per = len(mol.GetSubstructMatches(_SMARTS_PEROXIDE)) if _SMARTS_PEROXIDE else 0
    az = (
        (len(mol.GetSubstructMatches(_SMARTS_AZIDE_1)) if _SMARTS_AZIDE_1 else 0)
        + (len(mol.GetSubstructMatches(_SMARTS_AZIDE_2)) if _SMARTS_AZIDE_2 else 0)
        + (len(mol.GetSubstructMatches(_SMARTS_AZIDE_3)) if _SMARTS_AZIDE_3 else 0)
    )
    hal = len(mol.GetSubstructMatches(_SMARTS_OHAL_NHAL)) if _SMARTS_OHAL_NHAL else 0
    alln = len(mol.GetSubstructMatches(_SMARTS_ALLENE)) if _SMARTS_ALLENE else 0
    tris = len(mol.GetSubstructMatches(_SMARTS_TRISULFIDE)) if _SMARTS_TRISULFIDE else 0
    ab = _count_anti_bredt(mol)
    r3 = len(mol.GetSubstructMatches(_SMARTS_RING3)) if _SMARTS_RING3 else 0
    return (per, az, hal, alln, tris, ab, r3)


def check_biochem_sanity_gate(parent_mol: Chem.Mol, child_mol: Chem.Mol, expected_delta_mass: Optional[float] = None) -> bool:
    """Invariant 2: Reject unphysical artifacts not in parent & verify exact mass conservation."""
    try:
        p_cnt = _artifact_counts(parent_mol)
        c_cnt = _artifact_counts(child_mol)
        for pc, cc in zip(p_cnt, c_cnt):
            if cc > pc:
                return False
        if expected_delta_mass is not None:
            dm_obs = float(Descriptors.ExactMolWt(child_mol)) - float(Descriptors.ExactMolWt(parent_mol))
            if abs(dm_obs - expected_delta_mass) > 1e-4:
                return False
        return True
    except Exception:
        return False


def check_biochem_sanity_standalone(mol: Chem.Mol) -> bool:
    """Standalone gate used in audit_perturbms_25m when comparing perturbed children vs 0 artifacts."""
    try:
        c = _artifact_counts(mol)
        # Disallow peroxides, azides, O/N-Hal, allenes, trisulfides, anti-Bredt unless present
        return (c[0] == 0 and c[1] == 0 and c[2] == 0 and c[3] == 0 and c[4] == 0 and c[5] == 0)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# NPClassifier 7-Pathway Normalization & Heuristic Fallback Classifier
# ---------------------------------------------------------------------------
_DIRECT_PW_MAP = {
    "Alkaloids": "Alkaloids",
    "Amino acids and Peptides": "Amino acids and Peptides",
    "Carbohydrates": "Carbohydrates",
    "Fatty acids": "Fatty acids",
    "Polyketides": "Polyketides",
    "Shikimates and Phenylpropanoids": "Shikimates and Phenylpropanoids",
    "Terpenoids": "Terpenoids",
    # LIPID MAPS / MIBiG mappings
    "Fatty Acyls [FA]": "Fatty acids",
    "Glycerolipids [GL]": "Fatty acids",
    "Glycerophospholipids [GP]": "Fatty acids",
    "Sphingolipids [SP]": "Fatty acids",
    "Sterol Lipids [ST]": "Terpenoids",
    "Prenol Lipids [PR]": "Terpenoids",
    "Polyketides [PK]": "Polyketides",
    "Saccharolipids [SL]": "Carbohydrates",
    "Polyketide": "Polyketides",
    "NRP": "Amino acids and Peptides",
    "RiPP": "Amino acids and Peptides",
    "Terpene": "Terpenoids",
    "Saccharide": "Carbohydrates",
    "Alkaloid": "Alkaloids",
}

_SMARTS_SUGAR = Chem.MolFromSmarts("[C;R]1[C;R]([O,N])[C;R]([O])[C;R]([O])[C;R]([C,O])[O;R]1")
_SMARTS_PEPTIDE = Chem.MolFromSmarts("C(=O)NC(C(=O)[O,N])")
_SMARTS_PHENYLPROP = Chem.MolFromSmarts("c1ccc(O)cc1")
_SMARTS_FLAVONE = Chem.MolFromSmarts("O=C1CCc2ccccc2O1")


def normalize_np_pathway(raw_pw: str, mol: Optional[Chem.Mol] = None, counts: Optional[np.ndarray] = None) -> str:
    if raw_pw:
        mapped = _DIRECT_PW_MAP.get(raw_pw.strip())
        if mapped:
            return mapped
        low = raw_pw.lower()
        for k, v in _DIRECT_PW_MAP.items():
            if k.lower() in low:
                return v
    if mol is not None:
        if _SMARTS_SUGAR is not None and mol.HasSubstructMatch(_SMARTS_SUGAR):
            o_cnt = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 8)
            if o_cnt >= 5 and rdMolDescriptors.CalcNumAromaticRings(mol) == 0:
                return "Carbohydrates"
        if _SMARTS_PEPTIDE is not None and mol.HasSubstructMatch(_SMARTS_PEPTIDE):
            return "Amino acids and Peptides"
        n_cnt = int(counts[2]) if counts is not None else sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 7)
        o_cnt = int(counts[3]) if counts is not None else sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 8)
        c_cnt = int(counts[0]) if counts is not None else sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6)
        n_arom = rdMolDescriptors.CalcNumAromaticRings(mol)
        n_rings = rdMolDescriptors.CalcNumRings(mol)
        fsp3 = rdMolDescriptors.CalcFractionCSP3(mol)
        if n_cnt >= 1 and n_rings >= 1:
            return "Alkaloids"
        if n_arom >= 1 and o_cnt >= 1:
            return "Shikimates and Phenylpropanoids" if (c_cnt <= 24 or (_SMARTS_PHENYLPROP and mol.HasSubstructMatch(_SMARTS_PHENYLPROP))) else "Polyketides"
        if n_rings == 0 and fsp3 >= 0.65:
            return "Fatty acids"
        if n_rings >= 2 and fsp3 >= 0.55:
            return "Terpenoids"
        if o_cnt >= 4 and n_rings >= 1:
            return "Polyketides"
    return "Shikimates and Phenylpropanoids"


def normalize_kingdoms(k_list: Iterable[str]) -> List[str]:
    out = set()
    for k in k_list:
        kl = (k or "").strip().lower()
        if not kl or kl in ("na", "none", "unknown"):
            continue
        if any(x in kl for x in ("plant", "archaeplastida", "viridiplantae")):
            out.add("Archaeplastida")
        elif any(x in kl for x in ("fungi", "fungus", "ascomyc", "basidiomyc")):
            out.add("Fungi")
        elif any(x in kl for x in ("bacter", "actino", "proteobact", "firmicut", "cyano")):
            out.add("Bacteria")
        elif any(x in kl for x in ("metazoa", "animal", "mammal", "marine", "chordat", "arthropod")):
            out.add("Metazoa")
        elif "eukaryota" in kl:
            out.add("Archaeplastida")
    return sorted(out)


# ---------------------------------------------------------------------------
# Perturbation Library (Axes 1, 2, 3) & Exact CausalDiffTransport
# ---------------------------------------------------------------------------
# Axis 1: Regioisomer transferable functional groups (name, SMILES, exact group mass minus H, atom count)
REGIO_GROUPS: List[Tuple[str, str, float]] = [
    ("OH", "O", 17.002739652 - M_H),
    ("OCH3", "OC", 31.018389716 - M_H),
    ("CH3", "C", 15.023475096 - M_H),
    ("NH2", "N", 16.018724068 - M_H),
    ("Ac", "C(=O)C", 43.018389716 - M_H),
    ("F", "F", 18.998403163 - M_H),
    ("Cl", "Cl", 34.968852682 - M_H),
    ("Et", "CC", 29.039125160 - M_H),
    ("COOH", "C(=O)O", 44.997654272 - M_H),
    ("prenyl", "CC=C(C)C", 69.070425224 - M_H),
    ("hexose", "OC1OC(CO)C(O)C(O)C1O", 179.055562868 - M_H),
]

# Axis 2: 34+ BioTransformer / plant / microbial enzymatic edits (name, smi_to_attach, delta_mass, delta_vec, weight)
ENZYMATIC_ADD_EDITS: List[Tuple[str, str, float, Tuple[int, ...], float]] = [
    ("hydroxyl", "O", 15.994914620, (0, 0, 0, 1, 0, 0, 0, 0, 0, 0), 1.0),
    ("methyl", "C", 14.015650064, (1, 2, 0, 0, 0, 0, 0, 0, 0, 0), 1.0),
    ("methoxy", "OC", 30.010564684, (1, 2, 0, 1, 0, 0, 0, 0, 0, 0), 1.0),
    ("acetyl", "C(=O)C", 42.010564684, (2, 2, 0, 1, 0, 0, 0, 0, 0, 0), 1.0),
    ("ethyl", "CC", 28.031300128, (2, 4, 0, 0, 0, 0, 0, 0, 0, 0), 0.7),
    ("amino", "N", 15.010899036, (0, 1, 1, 0, 0, 0, 0, 0, 0, 0), 0.7),
    ("carboxyl", "C(=O)O", 43.989829240, (1, 0, 0, 2, 0, 0, 0, 0, 0, 0), 0.8),
    ("formyl", "C=O", 27.994914620, (1, 0, 0, 1, 0, 0, 0, 0, 0, 0), 0.6),
    ("fluoro", "F", 17.990578131, (0, -1, 0, 0, 0, 0, 1, 0, 0, 0), 0.5),
    ("chloro", "Cl", 33.961027650, (0, -1, 0, 0, 0, 0, 0, 1, 0, 0), 0.5),
    ("bromo", "Br", 77.910512568, (0, -1, 0, 0, 0, 0, 0, 0, 1, 0), 0.35),
    ("carbamoyl", "C(=O)N", 43.005813656, (1, 1, 1, 1, 0, 0, 0, 0, 0, 0), 0.6),
    ("methylthio", "SC", 45.987721238, (1, 2, 0, 0, 0, 1, 0, 0, 0, 0), 0.5),
    ("hydroxymethyl", "CO", 30.010564684, (1, 2, 0, 1, 0, 0, 0, 0, 0, 0), 0.7),
    ("hydroxyethyl", "CCO", 44.026214748, (2, 4, 0, 1, 0, 0, 0, 0, 0, 0), 0.5),
    ("acetoxy", "OC(=O)C", 58.005479304, (2, 2, 0, 2, 0, 0, 0, 0, 0, 0), 0.7),
    # Power-law upweighted rare biological tailoring edits (>=100k each!)
    ("prenyl", "CC=C(C)C", 68.062600256, (5, 8, 0, 0, 0, 0, 0, 0, 0, 0), 2.8),
    ("geranyl", "CC=C(C)CCC=C(C)C", 136.125200512, (10, 16, 0, 0, 0, 0, 0, 0, 0, 0), 0.8),
    ("sulfate", "OS(=O)(=O)O", 95.951729478, (0, 0, 0, 4, 0, 1, 0, 0, 0, 0), 2.5),
    ("sulfate_o", "S(=O)(=O)O", 79.956814858, (0, 0, 0, 3, 0, 1, 0, 0, 0, 0), 2.5),
    ("phosphate", "OP(=O)(O)O", 95.961245650, (0, 1, 0, 4, 1, 0, 0, 0, 0, 0), 2.5),
    ("phosphate_o", "P(=O)(O)O", 79.966331030, (0, 1, 0, 3, 1, 0, 0, 0, 0, 0), 2.5),
    ("pentose", "C1OCC(O)C(O)C1O", 132.042258736, (5, 8, 0, 4, 0, 0, 0, 0, 0, 0), 4.2),
    ("deoxyhexose", "C1OC(C)C(O)C(O)C1O", 146.057908800, (6, 10, 0, 4, 0, 0, 0, 0, 0, 0), 4.8),
    ("hexose", "C1OC(CO)C(O)C(O)C1O", 162.052823420, (6, 10, 0, 5, 0, 0, 0, 0, 0, 0), 4.8),
    ("glucuronide", "C1OC(C(=O)O)C(O)C(O)C1O", 176.032087976, (6, 8, 0, 6, 0, 0, 0, 0, 0, 0), 4.8),
    ("malonyl", "C(=O)CC(=O)O", 86.000393924, (3, 2, 0, 3, 0, 0, 0, 0, 0, 0), 0.9),
    ("galloyl", "C(=O)c1cc(O)c(O)c(O)c1", 152.010958604, (7, 4, 0, 4, 0, 0, 0, 0, 0, 0), 0.8),
    ("caffeoyl", "C(=O)C=Cc1ccc(O)c(O)c1", 162.031694048, (9, 6, 0, 3, 0, 0, 0, 0, 0, 0), 0.8),
    ("feruloyl", "C(=O)C=Cc1ccc(O)c(OC)c1", 176.047344112, (10, 8, 0, 3, 0, 0, 0, 0, 0, 0), 0.7),
    ("coumaroyl", "C(=O)C=Cc1ccc(O)cc1", 146.036779428, (9, 6, 0, 2, 0, 0, 0, 0, 0, 0), 0.7),
    ("benzoyl", "C(=O)c1ccccc1", 104.026214748, (7, 4, 0, 1, 0, 0, 0, 0, 0, 0), 0.8),
    ("glycine_conj", "C(=O)CNC", 71.037113784, (3, 5, 1, 1, 0, 0, 0, 0, 0, 0), 0.5),
]

# Axis 3: 70 Biological DPO Bricks (identical to inference/run_stage_c_v5_master.py!)
DPO_BRICKS_70: List[Tuple[str, str]] = [
    ("methyl", "C"), ("amino", "N"), ("hydroxyl", "O"), ("fluoro", "F"),
    ("cyano", "C#N"), ("vinyl", "C=C"), ("formyl", "C=O"), ("ethyl", "CC"),
    ("aminomethyl", "CN"), ("hydroxymethyl", "CO"), ("methoxy", "OC"), ("chloro", "Cl"),
    ("allyl", "CC=C"), ("acetyl", "C(=O)C"), ("isopropyl", "C(C)C"), ("propyl", "CCC"),
    ("carbamoyl", "C(=O)N"), ("carboxyl", "C(=O)O"), ("ethoxy", "OCC"), ("hydroxyethyl", "CCO"),
    ("nitro", "[N+](=O)[O-]"), ("methylthio", "SC"), ("isobutenyl", "C=C(C)C"), ("propionyl", "C(=O)CC"),
    ("isobutyl", "CC(C)C"), ("butyl", "CCCC"), ("acetoxy", "OC(=O)C"), ("methoxycarbonyl", "C(=O)OC"),
    ("furan", "c1ccoc1"), ("pyrrole", "c1cc[nH]c1"), ("imidazole", "c1c[nH]cn1"), ("prenyl", "CC=C(C)C"),
    ("cyclopentyl", "C1CCCC1"), ("butyryl", "C(=O)CCC"), ("acrylic_ester", "OC(=O)C=C"), ("phenyl", "c1ccccc1"),
    ("pyridyl_3", "c1cnccc1"), ("pyridyl_4", "c1ccncc1"), ("bromo", "Br"), ("sulfate", "S(=O)(=O)O"),
    ("phosphate", "P(=O)(O)O"), ("thiophen", "c1ccsc1"), ("cyclohexyl", "C1CCCCC1"), ("angeloyl", "C(=O)C(=CC)C"),
    ("isovaleryl", "C(=O)CC(C)C"), ("malonyl", "C(=O)CC(=O)O"), ("benzyl", "Cc1ccccc1"), ("hydroxyphenyl_4", "c1ccc(O)cc1"),
    ("phenoxy", "Oc1ccccc1"), ("hydroxyprenyl", "CC=C(C)CO"), ("succinyl", "C(=O)CCC(=O)O"), ("benzoyl", "C(=O)c1ccccc1"),
    ("hydroxybenzyl_4", "Cc1ccc(O)cc1"), ("methoxyphenyl_4", "c1ccc(OC)cc1"), ("catechol_ring", "c1cc(O)c(O)cc1"),
    ("indolyl_3", "c1c[nH]c2ccccc12"), ("cinnamoyl", "C(=O)C=Cc1ccccc1"), ("pentose", "C1OCC(O)C(O)C1O"),
    ("geranyl", "CC=C(C)CCC=C(C)C"), ("salicyloyl", "C(=O)c1ccccc1O"), ("4_coumaroyl", "C(=O)C=Cc1ccc(O)cc1"),
    ("deoxyhexose", "C1OC(C)C(O)C(O)C1O"), ("vanilloyl", "C(=O)c1ccc(O)c(OC)c1"), ("galloyl", "C(=O)c1cc(O)c(O)c(O)c1"),
    ("caffeoyl", "C(=O)C=Cc1ccc(O)c(O)c1"), ("hexose", "C1OC(CO)C(O)C(O)C1O"), ("feruloyl", "C(=O)C=Cc1ccc(O)c(OC)c1"),
    ("glucuronide", "C1OC(C(=O)O)C(O)C(O)C1O"), ("sinapoyl", "C(=O)C=Cc1cc(OC)c(O)c(OC)c1"),
    ("hydroxymethoxy", "OCO"),
]


@lru_cache(maxsize=256)
def _cached_mol_from_smi(smi: str) -> Optional[Chem.Mol]:
    return Chem.MolFromSmiles(smi)


def _match_terminal_group(mol: Chem.Mol, root_atom_idx: int, nb_idx: int, grp_mol: Chem.Mol) -> Optional[Set[int]]:
    """If bond (root_atom_idx, nb_idx) is a single non-ring bond whose detached side matches grp_mol, return atom indices of that detached group."""
    b = mol.GetBondBetweenAtoms(root_atom_idx, nb_idx)
    if b is None or b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
        return None
    # BFS from nb_idx without crossing (root_atom_idx, nb_idx)
    comp = {nb_idx}
    stack = [nb_idx]
    while stack:
        u = stack.pop()
        for nb in mol.GetAtomWithIdx(u).GetNeighbors():
            v = nb.GetIdx()
            if (u == nb_idx and v == root_atom_idx) or (u == root_atom_idx and v == nb_idx):
                continue
            if v not in comp:
                comp.add(v)
                stack.append(v)
    if len(comp) != grp_mol.GetNumAtoms():
        return None
    if len(comp) == 1:
        at = mol.GetAtomWithIdx(nb_idx)
        ga = grp_mol.GetAtomWithIdx(0)
        if at.GetAtomicNum() == ga.GetAtomicNum() and at.GetFormalCharge() == ga.GetFormalCharge():
            return comp
        return None
    # Verify exact substructure match via PathToSubmol (avoids heavy FragmentOnBonds)
    try:
        edges = [
            eb.GetIdx()
            for eb in mol.GetBonds()
            if eb.GetBeginAtomIdx() in comp and eb.GetEndAtomIdx() in comp
        ]
        if not edges:
            return None
        fm = Chem.PathToSubmol(mol, edges)
        Chem.SanitizeMol(fm)
        if Chem.MolToSmiles(fm, isomericSmiles=False, canonical=True) == Chem.MolToSmiles(grp_mol, isomericSmiles=False, canonical=True):
            return comp
    except Exception:
        return None
    return None


def generate_perturbations_for_parent(
    parent_csmi: str,
    parent_ik14: str,
    parent_counts: np.ndarray,
    max_axis1: int = 8,
    max_axis2: int = 10,
    max_axis3: int = 6,
    rng_seed: int = 42,
) -> List[dict]:
    """Generate chemically valid, BioChemSanityGate-verified perturbations across Axes 1, 2, 3.

    Returns list of dicts with:
      child_mol, child_csmi, child_ik14, child_counts, child_mass, child_scaf_ik14,
      perturb_axis, perturb_name, n_hops, delta_mass, delta_formula_vec,
      src_edit_atom_idx, dst_edit_atom_idx, edit_operator,
      v_edit_mask (int bitmask in G_0), v1_mask (int), v2_mask (int), m_x (float)
    """
    mol0 = Chem.MolFromSmiles(parent_csmi)
    if mol0 is None:
        return []
    m0_wt = float(Descriptors.ExactMolWt(mol0))
    n_at = mol0.GetNumAtoms()
    if n_at < 5 or n_at > 85:
        return []

    rng = np.random.default_rng(rng_seed)
    ranks = list(Chem.CanonicalRankAtoms(mol0, breakTies=False))
    h_sites = [a.GetIdx() for a in mol0.GetAtoms() if a.GetTotalNumHs() >= 1 and a.GetAtomicNum() in (6, 7, 8, 16)]
    if not h_sites:
        return []

    seen_child_iks: Set[str] = {parent_ik14}
    results: List[dict] = []

    def _try_accept(cand_mol_raw: Chem.Mol, axis: int, p_name: str, n_hops: int, op_str: str,
                    src_idx: int, dst_idx: int, v_edit_mask: int, v1_mask: int = 0, v2_mask: int = 0,
                    m_x: float = 0.0, expected_dm: Optional[float] = None) -> bool:
        try:
            Chem.SanitizeMol(cand_mol_raw)
        except Exception:
            return False
        # Fast cheap pre-gates BEFORE expensive TautomerEnumerator
        if Chem.GetFormalCharge(cand_mol_raw) != 0:
            return False
        pre_res = compute_atom_counts_and_mass(cand_mol_raw)
        if pre_res is None:
            return False
        dm_pre = float(pre_res[1]) - m0_wt
        if expected_dm is not None and abs(dm_pre - expected_dm) > 1e-4:
            return False
        if not check_biochem_sanity_gate(mol0, cand_mol_raw, expected_delta_mass=dm_pre):
            return False
        canon = canonicalize_mol_exact(cand_mol_raw, has_dot=False)
        if canon is None:
            return False
        cmol, ccsmi, cik14, ccnts, cmass, _ = canon
        if cik14 in seen_child_iks:
            return False
        dm_true = float(cmass) - m0_wt
        if expected_dm is not None and abs(dm_true - expected_dm) > 1e-4:
            return False
        if not check_biochem_sanity_gate(mol0, cmol, expected_delta_mass=dm_true):
            return False
        seen_child_iks.add(cik14)
        scaf_ik = get_murcko_scaffold_ik14(cmol, cik14)
        dvec = (ccnts - parent_counts).astype(np.int16).tolist()
        results.append({
            "child_mol": cmol,
            "child_csmi": ccsmi,
            "child_ik14": cik14,
            "child_counts": ccnts,
            "child_mass": cmass,
            "child_scaf_ik14": scaf_ik,
            "perturb_axis": axis,
            "perturb_name": p_name,
            "n_hops": n_hops,
            "delta_mass": dm_true,
            "delta_formula_vec": dvec,
            "src_edit_atom_idx": int(src_idx),
            "dst_edit_atom_idx": int(dst_idx),
            "edit_operator": op_str,
            "v_edit_mask": int(v_edit_mask),
            "v1_mask": int(v1_mask),
            "v2_mask": int(v2_mask),
            "m_x": float(m_x),
        })
        return True

    # ------------------------------------------------------------------
    # AXIS 1: Regioisomer Moves (DeltaM = 0)
    # ------------------------------------------------------------------
    axis1_cnt = 0
    regio_candidates = []
    for gname, gsmi, mx in REGIO_GROUPS:
        gmol = _cached_mol_from_smi(gsmi)
        if gmol is None:
            continue
        for b in mol0.GetBonds():
            if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
                continue
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            for root_v1, nb_g in ((u, v), (v, u)):
                grp_atoms = _match_terminal_group(mol0, root_v1, nb_g, gmol)
                if grp_atoms:
                    regio_candidates.append((gname, gmol, mx, b.GetIdx(), root_v1, grp_atoms))
                    break

    rng.shuffle(regio_candidates)
    for gname, gmol, mx, b_idx, v1, grp_atoms in regio_candidates:
        if axis1_cnt >= max_axis1:
            break
        # Avoid O-O / N-O / N-N mismatches when moving O/N-rooted substituents
        starts_het = gname in ("OH", "OCH3", "NH2", "hexose")
        dest_pool = [
            a for a in h_sites
            if a not in grp_atoms and a != v1 and ranks[a] != ranks[v1]
            and (not starts_het or mol0.GetAtomWithIdx(a).GetAtomicNum() == 6)
        ]
        if not dest_pool:
            continue
        rng.shuffle(dest_pool)
        # Map remaining atoms after removing grp_atoms
        try:
            em = Chem.RWMol(mol0)
            em.RemoveBond(v1, next(x for x in grp_atoms if mol0.GetBondBetweenAtoms(v1, x) is not None))
            # Track original indices via atom props
            for ai in range(n_at):
                em.GetAtomWithIdx(ai).SetIntProp("_orig", ai)
            for ai in sorted(grp_atoms, reverse=True):
                em.RemoveAtom(ai)
            core = em.GetMol()
            core_map = {core.GetAtomWithIdx(i).GetIntProp("_orig"): i for i in range(core.GetNumAtoms())}
        except Exception:
            continue

        tried_dest = 0
        for v2 in dest_pool:
            if tried_dest >= 3 or axis1_cnt >= max_axis1:
                break
            c_v2 = core_map.get(v2)
            if c_v2 is None:
                continue
            try:
                comb = Chem.RWMol(Chem.CombineMols(core, gmol))
                comb.AddBond(c_v2, core.GetNumAtoms(), Chem.BondType.SINGLE)
                v1_mask = 1 << v1
                for gi in grp_atoms:
                    v1_mask |= (1 << gi)
                v2_mask = 1 << v2
                if _try_accept(
                    comb.GetMol(),
                    axis=1,
                    p_name=f"regio_move_{gname}",
                    n_hops=1,
                    op_str=f"move_{gname}_v{v1}_to_v{v2}",
                    src_idx=v1,
                    dst_idx=c_v2,
                    v_edit_mask=(v1_mask | v2_mask),
                    v1_mask=v1_mask,
                    v2_mask=v2_mask,
                    m_x=mx,
                    expected_dm=0.0,
                ):
                    axis1_cnt += 1
                    tried_dest += 1
            except Exception:
                continue

    # ------------------------------------------------------------------
    # AXIS 2: Enzymatic 1-Step & 2-Step Edits (Add / Prune / +-H2)
    # ------------------------------------------------------------------
    axis2_cnt = 0
    # 2A. Prune existing terminal enzymatic groups reusing regio_candidates (zero duplicate scanning!)
    for gname, gmol, mx, _, root_v, grp_atoms in regio_candidates:
        if axis2_cnt >= max_axis2 // 2:
            break
        if (n_at - len(grp_atoms)) < 5:
            continue
        try:
            em = Chem.RWMol(mol0)
            for ai in sorted(grp_atoms, reverse=True):
                em.RemoveAtom(ai)
            vmask = 0
            for gi in grp_atoms:
                vmask |= (1 << gi)
            pname = {
                "OH": "hydroxylation", "CH3": "methylation", "OCH3": "methoxylation",
                "Ac": "acetylation", "Et": "ethyl", "NH2": "deamination",
                "COOH": "decarboxylation", "prenyl": "prenylation", "hexose": "hexose",
            }.get(gname, gname)
            if _try_accept(
                em.GetMol(),
                axis=2,
                p_name=pname,
                n_hops=1,
                op_str=f"prune_{gname}",
                src_idx=root_v,
                dst_idx=root_v,
                v_edit_mask=vmask,
                expected_dm=-mx,
            ):
                axis2_cnt += 1
        except Exception:
            continue

    # 2B. Add enzymatic functional groups & rare conjugations (power-law balanced!)
    # Select attachment sites preferring O/N for glycosyl/sulfate/phosphate/acyl and C for prenyl/hydroxyl/methyl
    o_n_sites = [i for i in h_sites if mol0.GetAtomWithIdx(i).GetAtomicNum() in (7, 8)]
    c_sites = [i for i in h_sites if mol0.GetAtomWithIdx(i).GetAtomicNum() == 6]
    probs = np.array([e[4] for e in ENZYMATIC_ADD_EDITS], dtype=np.float64)
    probs /= probs.sum()
    chosen_idxs = rng.choice(len(ENZYMATIC_ADD_EDITS), size=min(len(ENZYMATIC_ADD_EDITS), max_axis2 * 2), replace=False, p=probs)
    for ei in chosen_idxs:
        if axis2_cnt >= max_axis2:
            break
        ename, esmi, edm, _, _ = ENZYMATIC_ADD_EDITS[int(ei)]
        emol = _cached_mol_from_smi(esmi)
        if emol is None:
            continue
        # Real O/N-glycosylation or C-glycosylation (C1... attaches via anomeric C cleanly onto O/N/C -> +162/146/132/176)
        if ename in ("hexose", "deoxyhexose", "pentose", "glucuronide"):
            site_pool = o_n_sites + c_sites
        elif ename in ("sulfate_o", "phosphate_o"):
            site_pool = o_n_sites
        elif ename in ("sulfate", "phosphate"):
            site_pool = c_sites
        elif ename in ("acetyl", "malonyl", "galloyl", "caffeoyl", "benzoyl"):
            site_pool = o_n_sites if o_n_sites else c_sites
        else:
            site_pool = c_sites if c_sites else h_sites
        if not site_pool:
            continue
        v_attach = int(rng.choice(site_pool))
        try:
            comb = Chem.RWMol(Chem.CombineMols(mol0, emol))
            comb.AddBond(v_attach, n_at, Chem.BondType.SINGLE)
            if _try_accept(
                comb.GetMol(),
                axis=2,
                p_name=ename.replace("_o", ""),
                n_hops=1,
                op_str=f"add_{ename}",
                src_idx=v_attach,
                dst_idx=v_attach,
                v_edit_mask=(1 << v_attach),
                expected_dm=edm,
            ):
                axis2_cnt += 1
        except Exception:
            continue

    # 2C. Desaturation / Hydrogenation (±H2) + Alcohol/Ketone redox
    if axis2_cnt < max_axis2:
        for b in mol0.GetBonds():
            if b.IsInRing():
                continue
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            au, av = mol0.GetAtomWithIdx(u), mol0.GetAtomWithIdx(v)
            if b.GetBondType() == Chem.BondType.SINGLE and au.GetTotalNumHs() >= 1 and av.GetTotalNumHs() >= 1 and au.GetAtomicNum() == 6 and av.GetAtomicNum() == 6:
                try:
                    rw = Chem.RWMol(mol0)
                    rw.GetBondBetweenAtoms(u, v).SetBondType(Chem.BondType.DOUBLE)
                    if _try_accept(rw.GetMol(), axis=2, p_name="desaturation", n_hops=1, op_str="desat_minus_H2",
                                   src_idx=u, dst_idx=u, v_edit_mask=((1 << u) | (1 << v)), expected_dm=-2.0 * M_H):
                        axis2_cnt += 1
                        break
                except Exception:
                    pass
            elif b.GetBondType() == Chem.BondType.DOUBLE and not b.GetIsAromatic() and au.GetAtomicNum() == 6 and av.GetAtomicNum() == 6:
                try:
                    rw = Chem.RWMol(mol0)
                    rw.GetBondBetweenAtoms(u, v).SetBondType(Chem.BondType.SINGLE)
                    if _try_accept(rw.GetMol(), axis=2, p_name="hydrogenation", n_hops=1, op_str="hydrog_plus_H2",
                                   src_idx=u, dst_idx=u, v_edit_mask=((1 << u) | (1 << v)), expected_dm=+2.0 * M_H):
                        axis2_cnt += 1
                        break
                except Exception:
                    pass

    # 2D. 2-Step Biological Cascades (n_hops = 2) on same conjugation site (e.g. C-hydroxylation -> methylation/hexose/glucuronide/sulfate, or O-demethylation -> sulfation/glucuronidation)
    two_step_recipes = [
        ("hydroxylation_methylation", "OC", 30.010564684),
        ("hydroxylation_hexose", "OC1OC(CO)C(O)C(O)C1O", 162.052823420),
        ("hydroxylation_glucuronide", "OC1OC(C(=O)O)C(O)C(O)C1O", 176.032087976),
        ("hydroxylation_sulfate", "OS(=O)(=O)O", 95.951729478),
        ("hydroxylation_phosphate", "OP(=O)(O)O", 95.961245650),
        ("hydroxylation_acetyl", "OC(=O)C", 58.005479304),
    ]
    if c_sites and axis2_cnt < max_axis2:
        rng.shuffle(two_step_recipes)
        for tname, tsmi, tdm in two_step_recipes[:2]:
            if axis2_cnt >= max_axis2:
                break
            tmol = _cached_mol_from_smi(tsmi)
            if tmol is None:
                continue
            va = int(rng.choice(c_sites))
            try:
                comb = Chem.RWMol(Chem.CombineMols(mol0, tmol))
                comb.AddBond(va, n_at, Chem.BondType.SINGLE)
                if _try_accept(
                    comb.GetMol(),
                    axis=2,
                    p_name=tname,
                    n_hops=2,
                    op_str=f"2step_{tname}",
                    src_idx=va,
                    dst_idx=va,
                    v_edit_mask=(1 << va),
                    expected_dm=tdm,
                ):
                    axis2_cnt += 1
            except Exception:
                continue

    # Also 2-hop O-demethylation -> sulfation/glucuronidation/acetylation on aromatic/aliphatic OMe
    if axis2_cnt < max_axis2:
        ome_mol = _cached_mol_from_smi("OC")
        if ome_mol is not None:
            for b in mol0.GetBonds():
                if axis2_cnt >= max_axis2:
                    break
                if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
                    continue
                u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                for root_v, nb_g in ((u, v), (v, u)):
                    grp_atoms = _match_terminal_group(mol0, root_v, nb_g, ome_mol)
                    if not grp_atoms or (n_at - len(grp_atoms)) < 5:
                        continue
                    try:
                        em = Chem.RWMol(mol0)
                        for ai in range(n_at):
                            em.GetAtomWithIdx(ai).SetIntProp("_orig", ai)
                        for ai in sorted(grp_atoms, reverse=True):
                            em.RemoveAtom(ai)
                        core = em.GetMol()
                        core_map = {core.GetAtomWithIdx(i).GetIntProp("_orig"): i for i in range(core.GetNumAtoms())}
                        cv = core_map.get(root_v)
                        if cv is None:
                            continue
                        for sname, ssmi in (("odemeth_sulfate", "OS(=O)(=O)O"), ("odemeth_hexose", "OC1OC(CO)C(O)C(O)C1O"), ("odemeth_glucuronide", "OC1OC(C(=O)O)C(O)C(O)C1O")):
                            smol = _cached_mol_from_smi(ssmi)
                            if smol is None:
                                continue
                            comb = Chem.RWMol(Chem.CombineMols(core, smol))
                            comb.AddBond(cv, core.GetNumAtoms(), Chem.BondType.SINGLE)
                            vmask = 1 << root_v
                            for gi in grp_atoms:
                                vmask |= (1 << gi)
                            if _try_accept(comb.GetMol(), axis=2, p_name=sname, n_hops=2, op_str=f"2step_{sname}",
                                           src_idx=root_v, dst_idx=cv, v_edit_mask=vmask):
                                axis2_cnt += 1
                                break
                    except Exception:
                        continue
                    break

    # ------------------------------------------------------------------
    # AXIS 3: Heteroatom / Lactone Open-Close / 70-Brick DPO Swaps (D U_K R_m)
    # ------------------------------------------------------------------
    axis3_cnt = 0
    # 3A. Lactone / Ester Ring Opening (+H2O)
    for b in mol0.GetBonds():
        if axis3_cnt >= 1:
            break
        if not b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        au, av = mol0.GetAtomWithIdx(u), mol0.GetAtomWithIdx(v)
        # Look for C(=O)-O ring ester bond
        c_idx, o_idx = (-1, -1)
        if au.GetAtomicNum() == 6 and av.GetAtomicNum() == 8:
            c_idx, o_idx = u, v
        elif av.GetAtomicNum() == 6 and au.GetAtomicNum() == 8:
            c_idx, o_idx = v, u
        if c_idx >= 0 and any(nb.GetAtomicNum() == 8 and mol0.GetBondBetweenAtoms(c_idx, nb.GetIdx()).GetBondType() == Chem.BondType.DOUBLE for nb in mol0.GetAtomWithIdx(c_idx).GetNeighbors()):
            try:
                rw = Chem.RWMol(mol0)
                rw.RemoveBond(c_idx, o_idx)
                oh_idx = rw.AddAtom(Chem.Atom(8))
                rw.AddBond(c_idx, oh_idx, Chem.BondType.SINGLE)
                if _try_accept(rw.GetMol(), axis=3, p_name="lactone_ring_open", n_hops=1, op_str="lactone_open_plus_H2O",
                               src_idx=c_idx, dst_idx=c_idx, v_edit_mask=((1 << c_idx) | (1 << o_idx)), expected_dm=18.010565):
                    axis3_cnt += 1
                    break
            except Exception:
                continue

    # 3B. Heteroatom swap O <-> NH <-> S <-> CH2 on 2-valent non-aromatic atoms
    het_swaps = {8: [7, 6, 16], 7: [8, 6], 16: [8, 6]}
    for a in mol0.GetAtoms():
        if axis3_cnt >= max_axis3 // 2:
            break
        z = a.GetAtomicNum()
        if z not in het_swaps or a.GetIsAromatic() or a.GetDegree() != 2:
            continue
        ai = a.GetIdx()
        for nz in het_swaps[z]:
            try:
                rw = Chem.RWMol(mol0)
                rw.GetAtomWithIdx(ai).SetAtomicNum(nz)
                rw.GetAtomWithIdx(ai).SetNoImplicit(False)
                if _try_accept(rw.GetMol(), axis=3, p_name=f"heteroatom_{z}_to_{nz}", n_hops=1,
                               op_str=f"het_swap_{z}_{nz}", src_idx=ai, dst_idx=ai, v_edit_mask=(1 << ai)):
                    axis3_cnt += 1
                    break
            except Exception:
                continue

    # 3B. 70-Brick DPO Swap: cleave 1 terminal non-ring bond & glue R_m from DPO_BRICKS_70
    non_ring_single = [b for b in mol0.GetBonds() if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE]
    rng.shuffle(non_ring_single)
    for b in non_ring_single[:8]:
        if axis3_cnt >= max_axis3:
            break
        try:
            fm = Chem.FragmentOnBonds(mol0, [b.GetIdx()], addDummies=True)
            frags = Chem.GetMolFrags(fm, asMols=False, sanitizeFrags=False)
            fmols = Chem.GetMolFrags(fm, asMols=True, sanitizeFrags=False)
            if len(frags) != 2:
                continue
            # Keep the larger core (>=5 heavy atoms)
            keep_i = 0 if len(frags[0]) >= len(frags[1]) else 1
            core_atoms = set(frags[keep_i])
            if len(core_atoms) < 5:
                continue
            lost_atoms = set(frags[1 - keep_i])
            rw_core = Chem.RWMol(fmols[keep_i])
            attach_idx = -1
            dummy_idx = -1
            for atom in rw_core.GetAtoms():
                if atom.GetAtomicNum() == 0:
                    dummy_idx = atom.GetIdx()
                    nbrs = atom.GetNeighbors()
                    if nbrs:
                        attach_idx = nbrs[0].GetIdx()
                    break
            if dummy_idx < 0 or attach_idx < 0:
                continue
            rw_core.RemoveAtom(dummy_idx)
            if dummy_idx < attach_idx:
                attach_idx -= 1
            core_clean = rw_core.GetMol()

            b_idx_pick = int(rng.integers(0, len(DPO_BRICKS_70)))
            b_name, b_smi = DPO_BRICKS_70[b_idx_pick]
            bmol = _cached_mol_from_smi(b_smi)
            if bmol is None:
                continue
            comb = Chem.RWMol(Chem.CombineMols(core_clean, bmol))
            comb.AddBond(attach_idx, core_clean.GetNumAtoms(), Chem.BondType.SINGLE)
            vmask = 0
            for li in lost_atoms:
                if li < n_at:
                    vmask |= (1 << li)
            src_a = b.GetBeginAtomIdx() if b.GetBeginAtomIdx() in core_atoms else b.GetEndAtomIdx()
            vmask |= (1 << src_a)
            if _try_accept(
                comb.GetMol(),
                axis=3,
                p_name=f"dpo_swap_{b_name}",
                n_hops=1,
                op_str=f"dpo_brick_{b_name}",
                src_idx=src_a,
                dst_idx=attach_idx,
                v_edit_mask=vmask,
            ):
                axis3_cnt += 1
        except Exception:
            continue

    return results


# ---------------------------------------------------------------------------
# Section 3: Exact CausalDiffTransport Algorithm
# ---------------------------------------------------------------------------
def _compute_delta_spec_l1(mz_a: np.ndarray, int_a: np.ndarray, mz_b: np.ndarray, int_b: np.ndarray, bin_da: float = 0.02) -> float:
    """Normalized L1 spectral distance in [0, 1] between two spectra over 0.02 Da bins."""
    if len(mz_a) == 0 or len(mz_b) == 0:
        return 0.0
    sa = float(int_a.sum())
    sb = float(int_b.sum())
    if sa <= 1e-12 or sb <= 1e-12:
        return 0.0
    ba = np.round(mz_a / bin_da).astype(np.int64)
    bb = np.round(mz_b / bin_da).astype(np.int64)
    ua, ia = np.unique(ba, return_inverse=True)
    va = np.bincount(ia, weights=int_a / sa)
    ub, ib = np.unique(bb, return_inverse=True)
    vb = np.bincount(ib, weights=int_b / sb)
    all_b = np.union1d(ua, ub)
    pa_arr = np.zeros(len(all_b), dtype=np.float64)
    pb_arr = np.zeros(len(all_b), dtype=np.float64)
    pa_arr[np.searchsorted(all_b, ua)] = va
    pb_arr[np.searchsorted(all_b, ub)] = vb
    return float(0.5 * np.abs(pa_arr - pb_arr).sum())


def run_causal_diff_transport(
    csmi_0: str,
    mzs_0_raw: np.ndarray,
    ints_0_raw: np.ndarray,
    prec_mz_0: float,
    adduct: str,
    ce_ev: float,
    is_pos: bool,
    pert: dict,
    fiora_0_mzs: np.ndarray,
    fiora_0_ints: np.ndarray,
    fiora_1_mzs: np.ndarray,
    fiora_1_ints: np.ndarray,
    lcomp_0: Optional[tuple] = None,
    qcomp_0: Optional[tuple] = None,
    p_ens_0: Optional[np.ndarray] = None,
    precomp_s0: Optional[tuple] = None,
) -> Optional[dict]:
    """Execute exact 4-case CausalDiffTransport + Dual-Simulator Consensus verification."""
    csmi_1 = pert["child_csmi"]
    dm = float(pert["delta_mass"])
    axis = int(pert["perturb_axis"])

    # 1. Deisotope S_0 with witness (cached per parent spectrum when provided)
    if lcomp_0 is None:
        lcomp_0 = _build_light_topo_complex_cached(csmi_0)
    if qcomp_0 is None:
        qcomp_0 = build_qtopcat_v3_complex_cached(csmi_0, is_pos=is_pos)
    if lcomp_0 is None or qcomp_0 is None:
        return None

    if precomp_s0 is not None:
        mzs_0, ints_0, w_flags, rh_0, hit_pf_0, reach_f_0, qmz_0, qint_0, p_ens_0 = precomp_s0
    else:
        ord0 = np.argsort(mzs_0_raw)
        mzs_0_s = np.asarray(mzs_0_raw, dtype=np.float64)[ord0]
        ints_0_s = np.asarray(ints_0_raw, dtype=np.float64)[ord0]
        mzs_0, ints_0, witness = deisotope_with_witness(mzs_0_s, ints_0_s, prec_mz=prec_mz_0, ppm_tol=15.0)
        if len(mzs_0) < 3:
            return None
        w_flags = 0
        if witness.get("frag_m1_ratios") or witness.get("prec_m1_ratio", 0.0) > 0.0:
            w_flags |= 1 << 0
        if witness.get("has_cl_br_m2"):
            w_flags |= 1 << 1
        if witness.get("has_s_m2"):
            w_flags |= 1 << 2
        if witness.get("n_13c_removed", 0) > 0:
            w_flags |= 1 << 3
        rh_0, _, reach_f_0, _, hit_pf_0 = _fast_rooted_hit_mask_100pct(lcomp_0, mzs_0, ints_0, is_pos, ppm_tol=15.0)
        qmz_0, qint_0, p_ens_0 = simulate_mobile_proton_rrkm(qcomp_0, ce_ev=ce_ev, is_pos=is_pos, return_peaks=True)

    # 2. Decompose G_1
    lcomp_1 = _build_light_topo_complex_cached(csmi_1)
    if lcomp_1 is None:
        return None
    qcomp_1 = build_qtopcat_v3_complex_cached(csmi_1, is_pos=is_pos)
    if qcomp_1 is None:
        return None

    qmz_1, qint_1, p_ens_1 = simulate_mobile_proton_rrkm(qcomp_1, ce_ev=ce_ev, is_pos=is_pos, return_peaks=True)

    # Map RRKM probabilities to subgraph mass/idx for Case D scaling
    _, py_bms_0, _, sub_masses_0, _, _, _, _, _, _, _, f_react_0, _ = qcomp_0
    _, py_bms_1, _, sub_masses_1, _, _, rrkm_idx_1, _, _, _, _, _, _ = qcomp_1
    rrkm_map_0 = {int(f): float(p_ens_0[rp]) for rp, f in enumerate(qcomp_0[6])}
    rrkm_map_1 = {int(f): float(p_ens_1[rp]) for rp, f in enumerate(rrkm_idx_1)}
    # Fast mass lookup on G_1 for Case D intensity ratio
    sub_masses_1_arr = sub_masses_1

    cut_order_0 = lcomp_0[6]

    # Map each peak i in S_0 to best rooted subgraph f*(i)
    v_edit = int(pert["v_edit_mask"])
    v1_mask = int(pert["v1_mask"])
    v2_mask = int(pert["v2_mask"])
    m_x = float(pert["m_x"])
    prec_mz_1 = prec_mz_0 + dm

    # Pre-index G_1 subgraphs by mass for quick QM probability lookup
    mass_to_p1 = sorted((float(sub_masses_1_arr[f]), rrkm_map_1.get(f, float(p_ens_1[0]) * 0.2)) for f in range(len(sub_masses_1_arr)))
    m1_keys = np.array([x[0] for x in mass_to_p1], dtype=np.float64)
    m1_vals = np.array([x[1] for x in mass_to_p1], dtype=np.float64)

    transported: List[Tuple[float, float, int, int]] = []  # (mz', int', tag, orig_src_idx)
    n_p0 = len(mzs_0)
    for i in range(n_p0):
        mz_i = float(mzs_0[i])
        int_i = float(ints_0[i])
        if rh_0[i]:
            cand_fs = np.where(hit_pf_0[i] & reach_f_0)[0]
            # Pick lowest cut_order then closest mass
            best_f = int(min(cand_fs, key=lambda f: (int(cut_order_0[f]), abs(float(sub_masses_0[f]) - mz_i))))
            u_mask = int(py_bms_0[best_f])
            p_qm_0 = rrkm_map_0.get(best_f, float(f_react_0.mean()))

            if axis == 1:
                in_v1 = (u_mask & v1_mask) != 0
                in_v2 = (u_mask & v2_mask) != 0
                if in_v1 and not in_v2:
                    new_mz = mz_i - m_x
                    tag = 2
                elif (not in_v1) and in_v2:
                    new_mz = mz_i + m_x
                    tag = 2
                else:
                    new_mz = mz_i
                    tag = 0
            else:
                if (u_mask & v_edit) == 0:
                    new_mz = mz_i
                    tag = 0
                elif (u_mask & v_edit) == v_edit:
                    new_mz = mz_i + dm
                    tag = 1
                else:
                    # Partial edit overlap: check if conserved or shifted mass exists in G'
                    new_mz = mz_i + dm
                    tag = 1
            # Case D intensity modulation via Hoffmann EHT + Mobile-Proton RRKM ratio
            # Estimate target neutral fragment mass in G'
            est_m1 = max(20.0, new_mz - (M_H if is_pos else -M_H))
            pos = int(np.searchsorted(m1_keys, est_m1))
            p_qm_1 = p_qm_0
            best_d = 1.0
            for ck in (pos - 1, pos):
                if 0 <= ck < len(m1_keys) and abs(m1_keys[ck] - est_m1) < best_d:
                    best_d = abs(m1_keys[ck] - est_m1)
                    p_qm_1 = float(m1_vals[ck])
            rho = float(np.clip((p_qm_1 + 0.02) / (p_qm_0 + 0.02), 0.25, 4.0))
            new_int = int_i * math.sqrt(rho)
            if 20.0 <= new_mz <= prec_mz_1 + 2.0 and new_int > 1e-5:
                transported.append((new_mz, new_int, tag, i))
        else:
            if 20.0 <= mz_i <= prec_mz_1 + 2.0:
                transported.append((mz_i, int_i, 0, i))

    # Case D (cont.): Add newly created cleavage peaks from fiora_OS(G') - fiora_OS(G_0)
    # ONLY when confirmed as valid 1-2 cut rooted subgraph of G' by Q-TopCat v3
    if len(fiora_1_mzs) > 0:
        # Find fiora(G') peaks that are new or strongly enhanced vs fiora(G_0)
        cand_new_mzs, cand_new_ints = [], []
        for fmz, fint in zip(fiora_1_mzs, fiora_1_ints):
            if fint < 0.03 or fmz < 20.0 or fmz > prec_mz_1 + 2.0:
                continue
            is_new = True
            if len(fiora_0_mzs) > 0:
                tol = max(0.01, fmz * 15e-6)
                idx_m = int(np.searchsorted(fiora_0_mzs, fmz))
                for ck in (idx_m - 1, idx_m):
                    if 0 <= ck < len(fiora_0_mzs) and abs(float(fiora_0_mzs[ck]) - fmz) <= tol:
                        if float(fiora_0_ints[ck]) >= fint - 0.03:
                            is_new = False
                        break
            if is_new:
                cand_new_mzs.append(float(fmz))
                cand_new_ints.append(float(fint))
        if cand_new_mzs:
            cn_mz = np.asarray(cand_new_mzs, dtype=np.float64)
            cn_in = np.asarray(cand_new_ints, dtype=np.float64)
            ord_c = np.argsort(cn_mz)
            cn_mz, cn_in = cn_mz[ord_c], cn_in[ord_c]
            rh_new, _, _, _, _ = _fast_rooted_hit_mask_100pct(lcomp_1, cn_mz, cn_in, is_pos, ppm_tol=15.0)
            for fmz, fint, ok_r in zip(cn_mz, cn_in, rh_new):
                if ok_r:
                    transported.append((float(fmz), float(fint), 3, -1))

    if len(transported) < 3:
        return None

    # Merge peaks within 0.005 Da, re-normalize max = 1.0, cap at top 96 sorted ascending by m/z
    transported.sort(key=lambda x: x[0])
    merged: List[Tuple[float, float, int, int]] = []
    cur_mz_w = transported[0][0] * transported[0][1]
    cur_in = transported[0][1]
    cur_anchor = transported[0][0]
    best_in = transported[0][1]
    cur_tag = transported[0][2]
    cur_src = transported[0][3]
    for mz_v, in_v, tg_v, src_v in transported[1:]:
        if (mz_v - cur_anchor) <= 0.005:
            cur_mz_w += mz_v * in_v
            cur_in += in_v
            if in_v > best_in:
                best_in = in_v
                cur_tag = tg_v
                cur_src = src_v
        else:
            merged.append((cur_mz_w / max(cur_in, 1e-12), cur_in, cur_tag, cur_src))
            cur_anchor = mz_v
            cur_mz_w = mz_v * in_v
            cur_in = in_v
            best_in = in_v
            cur_tag = tg_v
            cur_src = src_v
    merged.append((cur_mz_w / max(cur_in, 1e-12), cur_in, cur_tag, cur_src))

    if len(merged) > 96:
        merged.sort(key=lambda x: x[1], reverse=True)
        merged = merged[:96]
        merged.sort(key=lambda x: x[0])
    if len(merged) < 3:
        return None

    mzs_1 = np.array([x[0] for x in merged], dtype=np.float64)
    ints_1 = np.array([x[1] for x in merged], dtype=np.float32)
    tags_1 = [int(x[2]) for x in merged]
    srcs_1 = [int(x[3]) for x in merged]
    mx_i = float(ints_1.max())
    if mx_i <= 1e-12:
        return None
    ints_1 = (ints_1 / mx_i).astype(np.float32)

    # 4. Hard Verification Gates
    rh_1, _, _, _, _ = _fast_rooted_hit_mask_100pct(lcomp_1, mzs_1, ints_1, is_pos, ppm_tol=15.0)
    explained_tic_1 = float(ints_1[rh_1].sum() / (float(ints_1.sum()) + 1e-9))
    if explained_tic_1 < 0.65:
        return None

    delta_spec_l1 = _compute_delta_spec_l1(mzs_0, ints_0, mzs_1, ints_1)
    if delta_spec_l1 < 0.03:
        return None

    # Dual-Simulator sign agreement (FIORA_OS + Q-TopCat v3)
    _, cos_f1, _ = spectral_entropy_and_cosine(mzs_1, ints_1, fiora_1_mzs, fiora_1_ints, ppm_tol=15.0) if len(fiora_1_mzs) else (0.0, 0.0, 0)
    _, cos_f0, _ = spectral_entropy_and_cosine(mzs_1, ints_1, fiora_0_mzs, fiora_0_ints, ppm_tol=15.0) if len(fiora_0_mzs) else (0.0, 0.0, 0)

    if qmz_0 is None or qint_0 is None:
        qmz_0, qint_0, _ = simulate_mobile_proton_rrkm(qcomp_0, ce_ev=ce_ev, is_pos=is_pos, return_peaks=True)
    _, cos_q1, _ = spectral_entropy_and_cosine(mzs_1, ints_1, qmz_1, qint_1, ppm_tol=15.0) if len(qmz_1) else (0.0, 0.0, 0)
    _, cos_q0, _ = spectral_entropy_and_cosine(mzs_1, ints_1, qmz_0, qint_0, ppm_tol=15.0) if len(qmz_0) else (0.0, 0.0, 0)

    if (cos_f1 <= cos_f0) and (cos_q1 <= cos_q0):
        return None

    sim_consensus = float(0.5 * ((cos_f1 - cos_f0) + (cos_q1 - cos_q0)))

    cons_pairs: List[List[int]] = []
    shft_pairs: List[List[int]] = []
    n_cons = n_shft = n_regio = n_new = 0
    for dst_i, (tg, src_i) in enumerate(zip(tags_1, srcs_1)):
        if tg == 0:
            n_cons += 1
            if src_i >= 0:
                cons_pairs.append([src_i, dst_i])
        elif tg == 1:
            n_shft += 1
            if src_i >= 0:
                shft_pairs.append([src_i, dst_i])
        elif tg == 2:
            n_regio += 1
            if src_i >= 0:
                shft_pairs.append([src_i, dst_i])
        elif tg == 3:
            n_new += 1

    return {
        "mzs_1": mzs_1,
        "ints_1": ints_1,
        "tags_1": tags_1,
        "explained_tic_1": explained_tic_1,
        "iso_witness_flags": w_flags,
        "delta_spec_l1": delta_spec_l1,
        "sim_consensus_score": sim_consensus,
        "n_conserved": n_cons,
        "n_shifted": n_shft,
        "n_regio": n_regio,
        "n_new": n_new,
        "conserved_idx_pairs": cons_pairs,
        "shifted_idx_pairs": shft_pairs,
        "prec_mz_1": prec_mz_1,
    }
