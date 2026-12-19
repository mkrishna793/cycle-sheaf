#!/usr/bin/env python3
"""High-speed in-process FIORA_OS simulator (zero subprocess overhead, single-GNN-pass multi-CE/mode reuse)."""

from __future__ import annotations

import pathlib
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch_geometric as geom
from rdkit import Chem, RDLogger

import fiora.GNN.FioraModel as fm
from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder
from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder
from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder
from fiora.MOL.Metabolite import Metabolite
from fiora.MS.SimulationFramework import SimulationFramework

RDLogger.DisableLog("rdApp.*")

_FIORA_STATE: Optional[dict] = None


def get_fiora_os():
    """Lazily initialize per-process FIORA_OS v1.0.0 simulator (CUDA if available, else 1 CPU thread)."""
    global _FIORA_STATE
    if _FIORA_STATE is not None:
        return _FIORA_STATE
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        import os
        dev = f"cuda:{os.getpid() % max(1, torch.cuda.device_count())}"
    else:
        dev = "cpu"
    model_path = pathlib.Path(fm.__file__).parent.parent / "resources" / "models" / "fiora_OS_v1.0.0.pt"
    model = fm.FioraModel.load_from_state_dict(str(model_path)).to(dev).eval()
    mp = model.model_params
    node_enc = AtomFeatureEncoder(feature_list=["symbol", "num_hydrogen", "ring_type"])
    bond_enc = BondFeatureEncoder(feature_list=["bond_type", "ring_type"])
    cov_feats = ["collision_energy", "molecular_weight", "precursor_mode", "instrument", "element_composition"]
    setup_enc = CovariateFeatureEncoder(feature_list=cov_feats, sets_overwrite=mp["setup_features_categorical_set"])
    rt_enc = CovariateFeatureEncoder(
        feature_list=["molecular_weight", "precursor_mode", "instrument"],
        sets_overwrite=mp["setup_features_categorical_set"],
    )
    setup_enc.normalize_features["collision_energy"]["max"] = 100.0
    setup_enc.normalize_features["molecular_weight"]["max"] = 1000.0
    rt_enc.normalize_features["molecular_weight"]["max"] = 1000.0
    sim_fw = SimulationFramework(None, dev="cpu")
    _FIORA_STATE = {
        "dev": dev,
        "model": model,
        "node_enc": node_enc,
        "bond_enc": bond_enc,
        "setup_enc": setup_enc,
        "rt_enc": rt_enc,
        "sim_fw": sim_fw,
        "transform_prob": "square" if mp.get("training_label") == "compiled_probsSQRT" else "None",
    }
    return _FIORA_STATE


def prepare_fiora_mol_cache(smiles: str) -> Optional[dict]:
    """Build Metabolite + FragmentationTree + GNN embedding ONCE per SMILES."""
    st = get_fiora_os()
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() < 2 or mol.GetNumAtoms() > 75:
            return None
        from rdkit.Chem import Descriptors
        if float(Descriptors.ExactMolWt(mol)) > 1000.0:
            return None
        Chem.Kekulize(Chem.Mol(mol))
        m = Metabolite(smiles)
        m.create_molecular_structure_graph()
        m.compute_graph_attributes(st["node_enc"], st["bond_enc"])
        m.fragment_MOL(depth=1)
        # Initialize dummy metadata once to build base Geometric Data
        m.add_metadata(
            {"name": "q", "collision_energy": 30.0, "instrument": "HCD", "precursor_mode": "[M+H]+"},
            st["setup_enc"],
            st["rt_enc"],
        )
        data = m.as_geometric_data(with_labels=False)
        b = geom.data.Batch.from_data_list([data]).to(st["dev"])
        model = st["model"]
        with torch.no_grad():
            b["node_embedding"] = model.node_embedding(b["x"])
            b["edge_embedding"] = model.edge_embedding(b["edge_attr"])
            X = model.GNN_module(b)
        return {"metabolite": m, "batch": b, "X": X}
    except Exception:
        return None


def prepare_fiora_mol_cache_batch(smiles_list: List[str]) -> Dict[str, Optional[dict]]:
    """Batch GNN node/edge embedding & GNN_module forward pass across multiple SMILES in 1 PyG call."""
    out: Dict[str, Optional[dict]] = {s: None for s in smiles_list}
    if not smiles_list:
        return out
    st = get_fiora_os()
    model = st["model"]
    from rdkit.Chem import Descriptors

    items = []
    for smi in smiles_list:
        if smi in out and out[smi] is not None:
            continue
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is None or mol.GetNumAtoms() < 2 or mol.GetNumAtoms() > 75:
                continue
            if float(Descriptors.ExactMolWt(mol)) > 1000.0:
                continue
            Chem.Kekulize(Chem.Mol(mol))
            m = Metabolite(smi)
            m.create_molecular_structure_graph()
            m.compute_graph_attributes(st["node_enc"], st["bond_enc"])
            m.fragment_MOL(depth=1)
            m.add_metadata(
                {"name": "q", "collision_energy": 30.0, "instrument": "HCD", "precursor_mode": "[M+H]+"},
                st["setup_enc"],
                st["rt_enc"],
            )
            data = m.as_geometric_data(with_labels=False)
            items.append((smi, m, data))
        except Exception:
            continue

    if not items:
        return out
    try:
        b_all = geom.data.Batch.from_data_list([d for _, _, d in items]).to(st["dev"])
        with torch.no_grad():
            node_emb_all = model.node_embedding(b_all["x"])
            edge_emb_all = model.edge_embedding(b_all["edge_attr"])
            b_all["node_embedding"] = node_emb_all
            b_all["edge_embedding"] = edge_emb_all
            X_all = model.GNN_module(b_all)
        ptr = b_all.ptr
        e_off = 0
        for k, (smi, m, data) in enumerate(items):
            X_k = X_all[int(ptr[k]) : int(ptr[k + 1])]
            n_ek = int(data["edge_attr"].shape[0])
            b_single = geom.data.Batch.from_data_list([data]).to(st["dev"])
            b_single["edge_embedding"] = edge_emb_all[e_off : e_off + n_ek]
            e_off += n_ek
            out[smi] = {"metabolite": m, "batch": b_single, "X": X_k}
        return out
    except Exception:
        for smi in smiles_list:
            out[smi] = prepare_fiora_mol_cache(smi)
        return out


def simulate_fiora_conditions(
    mol_cache: dict,
    conditions: List[Tuple[str, float]],
    min_intensity: float = 0.002,
    bin_da: float = 0.005,
) -> Dict[Tuple[str, float], Tuple[np.ndarray, np.ndarray]]:
    """Simulate (adduct, ce_ev) list using precomputed GNN node representation X."""
    st = get_fiora_os()
    model = st["model"]
    setup_enc = st["setup_enc"]
    sim_fw = st["sim_fw"]
    m: Metabolite = mol_cache["metabolite"]
    b = mol_cache["batch"]
    X = mol_cache["X"]
    n_edges = len(m.edges_as_tuples)
    out: Dict[Tuple[str, float], Tuple[np.ndarray, np.ndarray]] = {}

    with torch.no_grad():
        for adduct, ce_ev in conditions:
            mode_f = adduct if adduct in ("[M+H]+", "[M-H]-", "[M]+", "[M]-") else ("[M-H]-" if adduct.endswith("-") else "[M+H]+")
            ce_c = float(np.clip(ce_ev if ce_ev > 0 else 30.0, 5.0, 100.0))
            meta = {
                "name": "q",
                "collision_energy": ce_c,
                "instrument": "HCD",
                "precursor_mode": mode_f,
                "molecular_weight": m.ExactMolWeight,
            }
            sf1 = setup_enc.encode(1, meta, G=m.Graph).to(st["dev"])
            b["static_graph_features"] = sf1
            b["static_edge_features"] = sf1.expand(n_edges, -1)
            edge_values = model.edge_module(X, b)
            graph_values = model.precursor_module(X, b)
            probs = model.transform(torch.cat([edge_values.flatten(), graph_values[0], graph_values[0]], dim=-1)).detach().cpu()
            setattr(m, "_tmp_pred", probs)
            sp = sim_fw.simulate_spectrum(
                m,
                "_tmp_pred",
                precursor_mode=mode_f if mode_f in ("[M+H]+", "[M-H]-") else "[M+H]+",
                min_intensity=min_intensity,
                transform_prob=st["transform_prob"],
            )
            mzs = np.asarray(sp["mz"], dtype=np.float64)
            ints = np.asarray(sp["intensity"], dtype=np.float64)
            if len(mzs) == 0:
                out[(adduct, ce_ev)] = (np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float32))
                continue
            ord_i = np.argsort(mzs)
            mzs, ints = mzs[ord_i], ints[ord_i]
            # Merge peaks within bin_da & normalize max=1.0
            omz, oin = [mzs[0] * ints[0]], [ints[0]]
            anc = mzs[0]
            for mv, iv in zip(mzs[1:], ints[1:]):
                if mv - anc <= bin_da:
                    omz[-1] += mv * iv
                    oin[-1] += iv
                else:
                    omz[-1] /= max(oin[-1], 1e-12)
                    anc = mv
                    omz.append(mv * iv)
                    oin.append(iv)
            omz[-1] /= max(oin[-1], 1e-12)
            mz_a = np.asarray(omz, dtype=np.float64)
            in_a = np.asarray(oin, dtype=np.float32)
            mx = float(in_a.max())
            if mx > 1e-12:
                in_a = (in_a / mx).astype(np.float32)
            out[(adduct, ce_ev)] = (mz_a, in_a)
    return out
