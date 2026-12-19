# CycleSheaf-MS v3 & ApexGen-25M (v1.0)

**Physics-grounded foundation models, causal perturbation corpora, and zero-leak evaluation for tandem mass spectrometry (MS/MS) structure elucidation.**

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-itz--mohana-yellow)](https://huggingface.co/itz-mohana)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![MassSpecGym v1.5](https://img.shields.io/badge/MassSpecGym%20v1.5-Zero--Leak%200%2F2998-0F766E)](https://huggingface.co/datasets/itz-mohana/perturbms-25m)
[![Enveda CASMI 2026](https://img.shields.io/badge/Enveda%20CASMI%202026-Solo%20Silver%20(%23219%2F7275)-C0C0C0)](#blind-competition-validation-enveda-casmi-2026)

> **Release v1.0 Notice:** All large datasets (Parquet) and neural checkpoints (`.pt`) are hosted on **Hugging Face Hub** (`itz-mohana`). This repository contains the complete model architectures, training scripts, `PerturbMS-25M` dataset-construction pipeline, zero-weight analytical physics engines, and MassSpecGym v1.5 / `SwapGuard` evaluation scripts. No private local files, manuscripts, or raw data shards are stored here.

---

## Strict Zero-Leak vs. Reference Separation

To keep all scientific comparisons transparent against *MassSpecGym in the Wild* (v1.5) auditing standards:

- **Zero-Leak Lane:** `CycleSheaf-MS v3`, `ApexGen-25M` (`raw_spec_only` and `cs_only_teacher`), and zero-weight analytical engines (`TopSheaf-DPO v2`, `ACV`, `Q-TopCat v3`, `JMA-ME`). Trained **strictly** on `PerturbMS-25M` (`cv_fold != 4`), audited at **`0 / 2,998` 2D InChIKey-14 overlap** and **`0 / 2,990` Murcko scaffold overlap** against `MassSpecGym1.5.tsv`.
- **Reference / Competition Lane:** `PhysSpec-ED v2.5` and `DeltaLocalizer-1M`. Pretrained on `ChemBioMS-24M+` (which contains experimental GNPS/MassBank libraries that may overlap MassSpecGym). **Never included in Zero-Leak claims.**

---

## Architecture & Benchmark Highlights

### 1. `CycleSheaf-MS v3` (92.18M Params — Zero-Leak Retrieval Flagship)
Combines double-precision Kendrick/mass-defect encoding (`ExactFp64MassEncoder`), 4:1 GQA Differential Attention with 5D physical bias (`HyperSpecEncoderV3`), spectrum-conditioned adaptive cellular sheaf message passing (`AdaSheafMolEncoderV3`, rank `r=24`), weight-tied equilibrium peak–bond-cut cross-attention (`EquilibriumBCCACoreV3`), and leave-one-out cross-isomer differential attention (`IsoDiffArenaV3`).

![CycleSheaf-MS v3 Architecture and MassSpecGym Results](assets/fig1_cyclesheaf_master.png)

### 2. `ApexGen-25M` (26.00M Params — Zero-Leak Stoichiometric De Novo Decoder)
Compact TPU v5e-1 encoder–decoder featuring `DoubleSingleMassEmbed`, `MassDiffSheafAttention`, a zero-initialized `DualFoundationBridge` with 4-way teacher dropout, `AdaRMSNorm` conditioned on live remaining stoichiometry ($s_t \in \mathbb{R}^{16}$), and `DualStreamChemicalCrossAttention`.

![ApexGen-25M Architecture and Full N=2,990 De Novo Results](assets/fig2_apexgen_master.png)

### 3. `PhysSpec-ED v2.5` (78.67M) + `DeltaLocalizer-1M` (0.82M) — Reference / CASMI 2026
Reference backbone pretrained on `ChemBioMS-24M+` (GeMS-24M + 11 experimental libraries + 1.06M enzymatic $\Delta$-pairs), achieving a **Solo Silver Medal (Rank 219 / 7,275, Top 3.0%, Private LB 0.387, +753 jump)** in Enveda CASMI 2026.

![PhysSpec-ED v2.5 Reference Circuit and CASMI 2026 Validation](assets/fig3_physspec_casmi_master.png)

### 4. Dual ~25M Corpora (`PerturbMS-25M` & `ChemBioMS-24M+`)
Mechanistic 4-case `CausalDiffTransport` with dual-simulator consensus (`FIORA_OS` $\cap$ `Q-TopCat v3`, 87.96% pass rate, mean explained TIC 0.9221), Extended Hückel quantum descriptors, and hard Fold-4 quarantine against MassSpecGym v1.5.

![PerturbMS-25M and ChemBioMS-24M+ Pipelines and Distributions](assets/fig4_perturbms_datasets_master.png)

---

## Hosted Datasets & Model Checkpoints (Hugging Face Hub)

| Kind | Hugging Face Repo | Size / Params | Lane |
| :--- | :--- | :--- | :--- |
| Dataset | [`itz-mohana/perturbms-25m`](https://huggingface.co/datasets/itz-mohana/perturbms-25m) | 6.99 GB (25.37M transitions, 4.89M mols) | **Zero-Leak** |
| Model | [`itz-mohana/apexms-74m-cyclesheaf-v3`](https://huggingface.co/itz-mohana/apexms-74m-cyclesheaf-v3) | 92,179,637 params (`d=512`, GQA 8:2) | **Zero-Leak** |
| Model | [`itz-mohana/apexgen-25m-stage5`](https://huggingface.co/itz-mohana/apexgen-25m-stage5) | 25,998,518 params (`d=384`, GQA 6:2) | **Zero-Leak\*** |
| Dataset | [`itz-mohana/chembioms-24m`](https://huggingface.co/datasets/itz-mohana/chembioms-24m) | 23.08 GB (21.95M GeMS + 2.34M exp.) | Reference |
| Model | [`itz-mohana/physspec-v25-ckpts`](https://huggingface.co/itz-mohana/physspec-v25-ckpts) | 78,665,265 + 821,760 params | Reference |

*\*`ApexGen-25M` is Zero-Leak in `raw_spec_only` (0 teachers) and `cs_only_teacher` modes. Note: private repos require HF access if not yet toggled public.*

Download any asset via `huggingface_hub`:

```python
from huggingface_hub import snapshot_download

# Zero-Leak corpus (Parquet shards)
snapshot_download("itz-mohana/perturbms-25m", repo_type="dataset", local_dir="./data/perturbms_25m")

# Zero-Leak CycleSheaf-MS v3 checkpoint
snapshot_download("itz-mohana/apexms-74m-cyclesheaf-v3", repo_type="model", local_dir="./checkpoints/cyclesheaf_v3")
```

---

## Verified Benchmark Results

### Official MassSpecGym v1.5 Molecule Retrieval (`N = 2,990`, RDKit IK14)

| Subset (`N`) | Model | Hit@1 (%) | Hit@5 (%) | Hit@20 (%) | MRR@25 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Full (`2,990`) | DreaMS + ChemBERTa (corr.) | 6.70 | 19.82 | 40.62 | — |
| Full (`2,990`) | MIST (no aug.) | 9.57 | 22.11 | 41.12 | — |
| Full (`2,990`) | ICEBERG | 36.18 | 60.70 | 78.83 | — |
| Full (`2,990`) | GLACIER | 39.47 | 63.50 | 80.46 | — |
| Full (`2,990`) | ApexGen-25M (`raw`, 0 teachers, ZL) | 9.46 | 26.86 | 52.14 | 0.1828 |
| Full (`2,990`) | CycleSheaf-MS v3 Solo (ZL) | 36.66 | 69.80 | 86.92 | 0.5112 |
| Full (`2,990`) | **CycleSheaf-MS v3 + TopSheaf/ACV (ZL)** | **39.26** | **72.07** | **86.92** | **0.5344** |
| `tani070` (`2,240`) | **CycleSheaf-MS v3 + TopSheaf/ACV (ZL)** | **44.38** | **76.12** | **88.62** | **0.5798** |
| `min_MCES >= 10` (`2,730`) | **CycleSheaf-MS v3 + TopSheaf/ACV (ZL)** | **41.28** | **73.96** | **87.77** | **0.5536** |
| Novel Scaffolds (`1,572`) | **CycleSheaf-MS v3 + TopSheaf/ACV (ZL)** | **45.29** | **76.27** | **88.36** | **0.5865** |

- **`SwapGuard` Anti-Shortcut Check (threshold `MRR@25 <= 0.100`):** Live `CycleSheaf-MS v3` cross-query swap (`N=48`) dropped `0.6014 → 0.0697` (**PASS**); full `N=2,990` permutation (100 seeds) gave `0.0775–0.0782` across all 5 Zero-Leak models (**PASS**).

### Full MassSpecGym v1.5 Candidate-Free De Novo (`N = 2,990`, `beam = 10`)

| Model / Split | `N` | Valid (%) | Formula (%) | Top-1 / 10 IK14 | Top-1 Tani. | Top-10 Tani. | Top-1 / 10 MCES |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SMILES Transformer | 2,990 | — | — | 0.00 / 0.00% | 0.03 | 0.10 | 79.39 / 52.13 |
| MSNovelist | 2,990 | — | — | 0.00 / 0.00% | 0.06 | 0.15 | 45.55 / — |
| DiffMS | 2,990 | — | — | **2.30 / 4.25%** | **0.28** | **0.39** | **18.45 / 14.73** |
| ApexGen-25M (`raw`, full) | 2,990 | 97.39 | 72.01 | 0.03 / 0.03% | 0.1742 | 0.2110 | 40.95 / 36.04 |
| ApexGen-25M (`cs_only`, full) | 2,990 | **98.03** | 71.67 | 0.00 / 0.03% | 0.1739 | 0.2111 | 40.64 / 35.67 |
| ApexGen-25M (`raw`, `tani070`) | 2,240 | 98.48 | **75.58** | 0.04 / 0.04% | 0.1745 | 0.2135 | 37.84 / 32.83 |
| ApexGen-25M (`cs_only`, `tani070`) | 2,240 | **98.71** | 75.31 | 0.00 / 0.04% | 0.1729 | 0.2123 | 37.73 / 32.73 |

- **75 / 98** unique valid exact-formula `ApexGen-25M` de novo SMILES returned **0 matches** across 7.45M molecules (`PerturbMS-25M` + `ChemBioMS-24M+` + MassSpecGym GT).

### Blind Competition Validation: Enveda CASMI 2026

- **Official Placement:** **Solo Silver Medal — Rank 219 / 7,275 teams (Top 3.0%, Private LB 0.387, +753 jump)**.
- **`PhysSpec-ED v2.5` solo stability:** Public `0.309` → Private `0.296` (only `-0.013` shift).
- **Post-competition `Bench-U2` (`N=276` strictly unseen) `V26B` ablation:** Removing popularity-biased Stage-1 anchors and adding bilateral absent-peak disproof lifted MRR@25 from `0.0986` (`V25`) to **`0.1770` (+79.5%, NP `0.2070`, Non-NP `0.1397`, `SwapGuard = 0.0226`)**.

---

## Repository Structure

```text
cycle-sheaf/
├── models/                       # Core PyTorch neural architectures
│   ├── cyclesheaf_ms_v3.py       # 92.18M retrieval + equilibrium BCCA + BondFlow
│   ├── apexgen_25m_torch.py      # 26.00M stoichiometric SMILES encoder-decoder
│   ├── apexgen_25m_vocab.py      # Formula-constrained SMILES vocabulary & state
│   ├── physspec_ed_v25.py        # 78.67M Reference backbone (PosetDiff + ColBERT)
│   └── phys_spec_ed.py           # Shared base physics layers
├── training/                     # Multi-stage training scripts (Modal/A100/TPU v5e-1)
│   ├── train_cyclesheaf_v3_modal.py
│   ├── apexgen_25m_jax.py
│   ├── train_apexgen_25m_tpu.py
│   ├── train_apexgen_phase2_rank1_tpu.py
│   ├── align_apexgen_foundation_adapter.py
│   ├── build_phase2_foundation_cache.py
│   ├── perturbms_stage5_loader.py
│   ├── train_physspec_v25.py
│   ├── train_delta_localizer_1m.py
│   └── scripts/                  # Colab A100 Stage-3 (GRPO) & Stage-4 (SWA)
├── datasets/perturbms_25m/       # End-to-end PerturbMS-25M builder & audit suite
├── physics/                      # Zero-weight analytical chemistry engines
│   ├── topsheaf_dpo_engine.py    # 1/2-cut subgraph sheaf cohomology & DPO edits
│   ├── qtopcat_v3_solver.py      # Hoffmann EHT MO + protomer ensemble RRKM
│   └── jma_me_deisotope.py       # 13C M+1 / M+2 isotope witness deisotoper
├── inference/                    # Inference & V26B pure-physics ranker
│   ├── cyclesheaf_v3_infer.py
│   └── apex_v26_firstplace_ranker.py
├── evaluation/                   # MassSpecGym v1.5, SwapGuard & de novo scorers
│   ├── verify_massspecgym_v15_retrieval.py
│   ├── run_massspecgym_swapguard.py
│   └── score_v15_denovo_2990.py
└── assets/                       # 4 publication-grade 4-panel master diagrams
```

---

## Quickstart

```bash
git clone https://github.com/mkrishna793/cycle-sheaf.git
cd cycle-sheaf
pip install -r requirements.txt
```

```python
import torch
from models.cyclesheaf_ms_v3 import CycleSheafMSv3, CycleSheafV3Config
from models.apexgen_25m_torch import ApexGen25M, ApexGen25MConfig

cs_model = CycleSheafMSv3(CycleSheafV3Config())
ag_model = ApexGen25M(ApexGen25MConfig())
print(f"CycleSheaf-MS v3 params: {sum(p.numel() for p in cs_model.parameters()):,}")
print(f"ApexGen-25M params     : {sum(p.numel() for p in ag_model.parameters()):,}")
```

**Training & Evaluation Entry Points:**
- `CycleSheaf-MS v3` Stages 1–2: `training/train_cyclesheaf_v3_modal.py`
- `CycleSheaf-MS v3` Stage 3 (Cycle-GRPO) & Stage 4 (SWA): `training/scripts/colab_stage3_a100.py`, `training/scripts/colab_stage4_denovo.py`
- `ApexGen-25M` TPU v5e-1 Phase 1 (JAX `bf16`) & Phase 2 (SimPO/InfoNCE/VICReg/V-REx): `training/train_apexgen_25m_tpu.py`, `training/train_apexgen_phase2_rank1_tpu.py`
- `PerturbMS-25M` builder pipeline: `datasets/perturbms_25m/00_download_open_sources.py` → `05_assemble_tables_and_arenas.py` → `audit_perturbms_25m.py`
- Zero-Leak v1.5 audit & `SwapGuard`: `evaluation/verify_massspecgym_v15_retrieval.py`, `evaluation/run_massspecgym_swapguard.py`

---

## Honest Limitations & Version 2.0 Roadmap

- **Canonical atom order in `BondFlowDecoder`:** In v1.0, `CycleSheaf-MS v3`'s `BondFlowDecoder` achieved 96.0% valence validity (54.5% RDKit SMILES) in canonical-order Stage-4 validation, but dropped to 0% raw RDKit validity in a blind 20-molecule probe on unsorted heavy-atom multisets. `ApexGen-25M` is used for all blind de novo benchmarks.
- **Exact-match frontier in de novo SMILES:** `ApexGen-25M` (26M) reaches 97.4–98.0% validity and beats SMILES Transformer and MSNovelist, but trails diffusion-based DiffMS on exact IK14 recovery.
- **`[M+Na]+` adduct fragility:** Sodium adducts remain substantially harder than protonated `[M+H]+` spectra across all Zero-Leak models.

**Upcoming Version 2.0:**
1. **`ApexGen v2`:** Stochastic 512-sample PMI reranking ($\log p(m\mid s) - \log p(m)$) + bilateral absent-peak disproof (`p_absent`) + scaled multi-CE graph-to-SMILES pretraining.
2. **`CycleSheaf-MS v4`:** Random atom-permutation training for a truly blind, permutation-invariant `BondFlowDecoder`.
3. **Alkali-cation physics:** Expanded `[M+Na]+` transport pairs and chelation priors in `PerturbMS`.

---

## Citation

```bibtex
@misc{nannuru2026cyclesheaf,
  title  = {CycleSheaf-MS v3 \& ApexGen-25M (v1.0): Physics-Grounded Foundation Models, Causal Perturbation Corpora, and Zero-Leak Evaluation for Tandem Mass Spectrometry Structure Elucidation},
  author = {Nannuru, Mohana Krishna},
  year   = {2026},
  url    = {https://github.com/mkrishna793/cycle-sheaf}
}
```

## License

Released under the [MIT License](LICENSE).
