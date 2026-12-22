# CycleSheaf-MS v3 & ApexGen-25M (v1.0)

**Physics-grounded foundation models, causal perturbation corpora, and Zero-Direct-Overlap evaluation for tandem mass spectrometry (MS/MS) structure elucidation.**

![Figure 1: End-to-End MS/MS Structure Elucidation Ecosystem](assets/fig1_ecosystem.png)

[![Release v1.0](https://img.shields.io/badge/Release-v1.0-111827.svg)](https://github.com/mkrishna793/cycle-sheaf/releases/tag/v1.0)
[![ChemRxiv](https://img.shields.io/badge/ChemRxiv-10.26434%2Fchemrxiv.15014760%2Fv1-B91C1C.svg)](https://doi.org/10.26434/chemrxiv.15014760/v1)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25419865.svg)](https://doi.org/10.5281/zenodo.25419865)
[![Code License: MIT](https://img.shields.io/badge/Code-MIT-green.svg)](LICENSE)
[![Paper & Data: CC-BY-4.0](https://img.shields.io/badge/Paper%20%26%20Data-CC--BY--4.0-blue.svg)](LICENSE-CC-BY-4.0)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-itz--mohana-yellow)](https://huggingface.co/itz-mohana)
[![MassSpecGym v1.5](https://img.shields.io/badge/MassSpecGym%20v1.5-ZDO%200%2F2998%20Direct-0F766E)](https://huggingface.co/datasets/itz-mohana/perturbms-25m)
[![Enveda CASMI 2026](https://img.shields.io/badge/Enveda%20CASMI%202026-Solo%20Silver%20(%23219%2F7275)-C0C0C0)](#reference-track--blind-enveda-casmi-2026-appendix-b)

> **v1.0 Release Summary:**
> - **ChemRxiv Preprint (`v1`, 22 Dec 2026):** [`10.26434/chemrxiv.15014760/v1`](https://doi.org/10.26434/chemrxiv.15014760/v1) — **Zenodo Archive (`v1.0`):** [`10.5281/zenodo.25419865`](https://doi.org/10.5281/zenodo.25419865) — [PDF (23 pp.)](https://github.com/mkrishna793/cycle-sheaf/blob/v1.0/CycleSheaf_MS_v3_ApexGen_25M_v1.0.pdf) (MD5 `277f5d2272231bf7ce1e7e2febd01259`).
> - **Public Weights & Corpus:** [`PerturbMS-25M`](https://huggingface.co/datasets/itz-mohana/perturbms-25m) (6.993 GB), [`CycleSheaf-MS v3`](https://huggingface.co/itz-mohana/apexms-74m-cyclesheaf-v3) (`92,179,637` params, legacy `74m` slug), and [`ApexGen-25M`](https://huggingface.co/itz-mohana/apexgen-25m-stage5) (`25,998,518` params).
> - **Licensing:** Source code is **MIT** ([`LICENSE`](LICENSE)). Paper, figures, and `PerturbMS-25M` corpus/metadata are **CC-BY-4.0** ([`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0)).

---

## One-Block Reproduction Guide

Reproduce the full `N = 2,990` MassSpecGym v1.5 RDKit IK14 benchmark, pull public v1.0 assets, and run the official verification & audit scripts from the Kaggle reproduction kernel [`nagabhanuja/massspecgym-official-2990-benchmark`](https://www.kaggle.com/code/nagabhanuja/massspecgym-official-2990-benchmark):

```bash
# 1. Clone v1.0 release & install dependencies
git clone --branch v1.0 https://github.com/mkrishna793/cycle-sheaf.git && cd cycle-sheaf
pip install -r requirements.txt

# 2. Download public Zero-Direct-Overlap (ZDO) weights & corpus from Hugging Face Hub
hf download itz-mohana/apexms-74m-cyclesheaf-v3 --repo-type model --local-dir ./checkpoints/cyclesheaf_v3
hf download itz-mohana/apexgen-25m-stage5       --repo-type model --local-dir ./checkpoints/apexgen_25m
hf download itz-mohana/perturbms-25m            --repo-type dataset --local-dir ./data/perturbms_25m

# 3. Pull & run the official Kaggle reproduction kernels (free 2xT4 GPU)
kaggle kernels output nagabhanuja/massspecgym-official-2990-benchmark -p ./repro_outputs/retrieval_2990
kaggle kernels output nagabhanuja/massspecgym-v1-5-de-novo-2990-top10 -p ./repro_outputs/denovo_2990

# 4. Re-score official v1.5 RDKit IK14 retrieval (1,000x bootstrap CIs), SwapGuard & de novo
python evaluation/verify_massspecgym_v15_retrieval.py
python evaluation/run_massspecgym_swapguard.py
python evaluation/score_v15_denovo_2990.py
```

---

## Zero-Direct-Overlap (ZDO) vs. Reference Quarantine

To comply with *MassSpecGym in the Wild* (v1.5) auditing standards, every asset is partitioned into two strictly separated tracks:

- **Zero-Direct-Overlap (ZDO) Suite (Main Paper):**
  - [`PerturbMS-25M`](https://huggingface.co/datasets/itz-mohana/perturbms-25m) (`cv_fold != 4` for training): **`0 / 2,998` direct 2D InChIKey-14 overlap** and **`0 / 2,990` Bemis–Murcko scaffold overlap** against `MassSpecGym1.5.tsv`.
  - [`CycleSheaf-MS v3`](https://huggingface.co/itz-mohana/apexms-74m-cyclesheaf-v3) (`92,179,637` params; legacy `74m` repo slug) + zero-weight analytical rerankers (`TopSheaf-DPO v2`, `ACV`, `w = 0.18`).
  - [`ApexGen-25M`](https://huggingface.co/itz-mohana/apexgen-25m-stage5) (`25,998,518` params) evaluated in `0-teacher raw` and `CS-only teacher` modes (Reference branch disabled in ZDO).
  - **Honest indirect-leakage disclosure:** `PerturbMS-25M` Tiers 2–3 (`21.37M / 25.37M` pairs) use pretrained `FIORA_OS` for dual-simulator consensus filtering and Step-4 novel-cleavage insertion. Because public `FIORA_OS` weights were pretrained on open MS/MS repositories that partially overlap MassBank, GNPS, and MassSpecGym, we deliberately label these models **Zero-Direct-Overlap (ZDO)** rather than strictly leak-free. Stage-3 `Cycle-GRPO` makes **zero external `FIORA_OS` calls** (`fiora_sim` in legacy code is deterministic fragment-cleavage agreement `s_frag`).
- **Reference / CASMI 2026 Track (Appendix B Only — Kept Private):**
  - `ChemBioMS-24M+` (`itz-mohana/chembioms-24m`, *private*, `23.08 GB`) overlaps MassSpecGym v1.5 at **`2,968 / 2,990` (`99.26%`) raw IK14** and **`2,981 / 2,990` (`99.70%`) tautomer IK14**.
  - `PhysSpec-ED v2.5` + `DeltaLocalizer-1M` (`itz-mohana/physspec-v25-ckpts`, *private*) are strictly excluded from all ZDO claims and reported solely in Appendix B for the blind Enveda CASMI 2026 benchmark.

---

## Hosted Datasets & Model Checkpoints (Hugging Face Hub)

| Kind | Repository | Size / Params | Visibility | Lane |
| :--- | :--- | :--- | :---: | :--- |
| Dataset | [`itz-mohana/perturbms-25m`](https://huggingface.co/datasets/itz-mohana/perturbms-25m) | `6.993 GB` (`25.37M` transitions, `4.89M` mols) | Public | **ZDO** (`0/2,998` direct) |
| Model | [`itz-mohana/apexms-74m-cyclesheaf-v3`](https://huggingface.co/itz-mohana/apexms-74m-cyclesheaf-v3) | `92,179,637` params (`d=512`, GQA 8:2)\* | Public | **ZDO** Retrieval |
| Model | [`itz-mohana/apexgen-25m-stage5`](https://huggingface.co/itz-mohana/apexgen-25m-stage5) | `25,998,518` params (`d=384`, GQA 6:2) | Public | **ZDO** De Novo |
| Dataset | `itz-mohana/chembioms-24m` | `23.08 GB` (`21.95M` GeMS + `2.34M` exp.) | Private | Ref. (`99.26%` ovl.) |
| Model | `itz-mohana/physspec-v25-ckpts` | `78,665,265` + `821,760` params | Private | Ref. / CASMI 2026 |

*\*The Hugging Face repository `itz-mohana/apexms-74m-cyclesheaf-v3` retains a legacy `74m` slug while hosting the exact `92,179,637`-parameter (`92,179,230` learnable) checkpoint.*

---

## Key Verified Results (`MassSpecGym v1.5 RDKit IK14`, `N = 2,990`)

### 1. Molecule Retrieval (`1,000×` Bootstrap 95% CIs)

| Regime / Model | Lane | Hit@1 (%) | Hit@5 (%) | Hit@20 (%) | MRR@25 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| DreaMS | Published (all spec.) | 6.70 | 19.82 | 40.62 | — |
| MIST (no-aug) | Published (all spec.) | 9.57 | 22.11 | 41.12 | — |
| ICEBERG | Published (all spec.) | 36.18 | 60.70 | 78.83 | — |
| GLACIER | Published (all spec.) | 39.47 | 63.50 | 80.46 | — |
| MIST (4M-aug) | Published (all spec.) | **40.31** | 58.87 | 73.02 | — |
| ApexGen-25M (0-teacher) | ZDO (`N = 2,990`) | 9.43 `[8.39, 10.54]` | 26.29 | 51.54 | 0.1814 |
| ApexGen-25M (CS-only) | ZDO (`N = 2,990`) | 9.33 `[8.33, 10.40]` | 26.35 | 51.77 | 0.1796 |
| TopSheaf+ACV (CS Top-20 rerank only) | ZDO (`N = 2,990`) | 26.25 `[24.62, 27.83]` | 63.24 | 86.92 | 0.4274 |
| CycleSheaf-MS v3 (Solo) | ZDO (`N = 2,990`) | 36.92 `[35.05, 38.63]` | 69.83 | 86.92 | 0.5128 |
| **CycleSheaf-MS v3 + TopSheaf/ACV** | **ZDO (`N = 2,990`)** | **39.26** `[37.36, 40.94]` | **72.07** | **86.92** | **0.5344** |
| CS-v3 + TopSheaf/ACV (`tani070`) | ZDO (`N = 2,240`) | 44.38 `[42.37, 46.56]` | 76.12 | 88.62 | 0.5798 |
| CS-v3 + TopSheaf/ACV (`min_MCES >= 10`) | ZDO (`N = 2,730`) | 41.28 `[39.27, 43.04]` | 73.96 | 87.77 | 0.5536 |
| CS-v3 + TopSheaf/ACV (Novel Scaffold) | ZDO (`N = 1,572`) | 45.29 `[42.94, 47.65]` | 76.27 | 88.36 | 0.5865 |
| PhysSpec-ED v2.5 (Ref.\*) | `99.26%` raw ovl. | 37.06 `[35.25, 38.70]` | 72.44 | 91.77 | 0.5261 |
| All-3 Fused (Ref.\*) | `99.26%` raw ovl. | 45.92 `[44.05, 47.66]` | 81.51 | 94.38 | 0.6117 |

- **vs. `MIST (4M-aug)`:** Trails Hit@1 by `-1.05 pp` while leading Hit@5 by **`+13.20 pp`** and Hit@20 by **`+13.90 pp`**.
- **vs. `GLACIER`:** Matches Hit@1 within `0.21 pp` (overlapping 95% CI) while leading Hit@5 by **`+8.57 pp`** and Hit@20 by **`+6.46 pp`**.
- **Reconciliation (`v1.0 raw` / `v1.5 IK14` / `tautomer` Hit@1):** `CycleSheaf-MS v3 + TopSheaf/ACV`: `39.60%` / `39.26%` / `40.80%`; `PhysSpec-ED v2.5 (Ref.*)`: `37.22%` / `37.06%` / `38.43%`.

### 2. Diagnostic Generalization Audits (`Figures 6 & 7`)

- **Top-20 physics weight sweep (`w = 0.00..0.50`):** Broad plateau across `w in [0.05, 0.25]` (`36.92% -> 39.26%` at `w = 0.18`; exact McNemar `+199 / -129`, `p = 1.32e-4`). Component ablation: `TopSheaf-DPO v2` alone `+2.04 pp`, `ACV` alone `+0.04 pp`, combined `+2.34 pp`.
- **Equilibrium recurrence depth sweep (`T_max`, `N = 100`, zero retraining):** Hit@1 rises from **`17.0%` (`T_max = 1`)** → `13.0%` (`T_max = 2`) → `29.0%` (`T_max = 4`) → `36.0%` (`T_max = 6`) → **`38.0%` (`T_max = 10`)** (`+21.0 pp` with zero added parameters).
- **Live cross-query `SwapGuard` (`N = 150`, `>=25` candidates):** Swapping the input spectrum collapses MRR@25 **`7.1×`** from **`0.4698` (`[0.4090, 0.5362]`)** to **`0.0666` (`[0.0378, 0.0975]`)**, passing `<= 0.100`.
- **Intra-pool decoy-hardness confounder audit:** Hit@1 still rises monotonically with `min_MCES` inside every **max decoy-Tanimoto quartile** (`Q1: 48.5->61.7%`, `Q2: 26.8->57.0%`, `Q3: 17.1->30.9%`, `Q4: 5.1->20.5%`).
- **2×2 elemental × adduct failure diagnosis:** `Non-CHO [M+H]+`: `43.85%` (`n=2,559`) | `Non-CHO [M+Na]+`: `23.94%` (`n=71`) | `CHO-only [M+H]+`: `13.70%` (`n=219`) | `CHO-only [M+Na]+`: **`3.55%`** (`n=141`; physics reranking hurts this slice by `-4.25 pp`).

### 3. Candidate-Free De Novo Generation (`N = 2,990`, `beam = 10`)

| Model | Valid Top-1 (%) | Exact Formula (%) | Top-1 / Top-10 IK14 (%) | Top-1 / Top-10 Tani | Top-1 / Top-10 MCES |
| :--- | :---: | :---: | :---: | :---: | :---: |
| SMILES Transformer | — | — | `0.00 / —` | `0.03 / 0.10` | `79.4 / 52.1` |
| MSNovelist | — | — | `0.00 / —` | `0.06 / 0.15` | `45.6 / —` |
| **DiffMS (ICML 2025)** | — | — | **`2.30 / 4.25`** | **`0.28 / 0.39`** | **`18.5 / 14.7`** |
| ApexGen-25M (0-teacher raw) | 97.39 | **72.01** (`2,153`) | `0.03 / 0.03` | `0.174 / 0.211` | `40.9 / 36.0` |
| ApexGen-25M (CS-only teacher) | **98.03** | 71.67 (`2,143`) | `0.00 / 0.03` | `0.174 / 0.211` | `40.6 / 35.7` |

- **Full `N = 2,990` top-1 beam non-memorization audit:** `2,152 / 2,153` (`0-teacher raw`, med. Tani `0.171`) and `2,143 / 2,143` (`CS-only`, med. Tani `0.169`) exact-formula top-1 beams are absent from both `PerturbMS-25M` (20 shards) and MassSpecGym v1.5 GT. These are *non-memorized approximate structural proposals*, not discovered natural products.

---

## Visual Overview of v1.0 Figures

<details>
<summary><b>PerturbMS-25M &amp; ChemBioMS-24M+ Pipelines (Paper Figure 2)</b></summary>

![PerturbMS-25M and ChemBioMS-24M+ Pipelines](assets/fig4_perturbms_datasets_master.png)
</details>

<details>
<summary><b>CycleSheaf-MS v3 Code-Exact Circuit &amp; MassSpecGym v1.5 Overview (Paper Figure 3)</b></summary>

![CycleSheaf-MS v3 Neural Circuit](assets/fig1_cyclesheaf_master.png)
</details>

<details>
<summary><b>ApexGen-25M Circuit &amp; De Novo Evaluation (Paper Figure 4)</b></summary>

![ApexGen-25M Circuit and De Novo](assets/fig2_apexgen_master.png)
</details>

<details>
<summary><b>Equilibrium Depth Sweep &amp; Live SwapGuard (Paper Figure 6)</b></summary>

![SOTA Comparison, T_max Sweep and Live SwapGuard](assets/fig6_sota_and_swapguard.png)
</details>

<details>
<summary><b>Diagnostic Generalization Audits (Paper Figure 7)</b></summary>

![Diagnostic Generalization Audits](assets/fig7_diagnostic_audits.png)
</details>

<details>
<summary><b>Quarantined Reference Track: PhysSpec-ED v2.5 &amp; CASMI 2026 Silver (Paper Figure 13)</b></summary>

![PhysSpec-ED v2.5 and CASMI 2026](assets/fig3_physspec_casmi_master.png)
</details>

---

## Reference Track & Blind Enveda CASMI 2026 (Appendix B)

- **Official Placement:** **Solo Silver Medal — Rank 219 / 7,275 teams (Top 3.0%, Private LB `0.387`, Public LB `0.532`, +753 jump)**.
- **`PhysSpec-ED v2.5` solo stability:** Public `0.309` → Private `0.296` (only `-0.013` shift vs. `-0.145` for heavy blends).
- **Post-competition `Bench-U2` (`N = 276` strictly unseen) `V26B` ablation:** Removing Stage-1 popularity anchors (`rr25`, `rr41`) lifted MRR@25 from `0.0986` → **`0.1770` (`+79.5%`)**, with swapped-spectrum MRR@25 `0.0226`.

---

## Repository Structure

```text
cycle-sheaf/
├── LICENSE                         # MIT License (code)
├── LICENSE-CC-BY-4.0               # CC-BY-4.0 License (paper, figures & PerturbMS-25M data)
├── requirements.txt
├── models/                         # PyTorch neural architectures
│   ├── cyclesheaf_ms_v3.py         # 92.18M retrieval + equilibrium BCCA + BondFlow
│   ├── apexgen_25m_torch.py        # 26.00M stoichiometric SMILES encoder-decoder
│   ├── apexgen_25m_vocab.py        # Formula-constrained vocabulary & stoichiometric state
│   ├── physspec_ed_v25.py          # 78.67M Reference backbone (PosetDiff + ColBERT)
│   └── phys_spec_ed.py
├── training/                       # Multi-stage training scripts (Modal L4 / A100 / TPU v5e-1)
├── datasets/perturbms_25m/         # End-to-end PerturbMS-25M builder & 8-gate audit suite
├── physics/                        # Zero-weight analytical chemistry engines
│   ├── topsheaf_dpo_engine.py      # 1/2-cut subgraph topology & DPO heuristics
│   ├── qtopcat_v3_solver.py        # EHT MO + protomer ensemble RRKM solver
│   └── jma_me_deisotope.py         # 13C M+1 / M+2 witness deisotoper
├── inference/                      # CycleSheaf inference & V26B pure-physics ranker
├── evaluation/                     # MassSpecGym v1.5, SwapGuard & de novo scorers
└── assets/                         # Final v1.0 publication figures (CC-BY-4.0)
```

---

## Honest Limitations & Version 2.0 Roadmap

1. **Indirect `FIORA_OS` distillation risk:** Tiers 2–3 of `PerturbMS-25M` use pretrained `FIORA_OS`; v2.0 will re-synthesize them with a MassSpecGym-excluded forward simulator and strictly discard partially cut edits in Step 2 of `CausalDiffTransport`.
2. **Data-scale confound & training ablations:** v2.0 will add data-matched `Graphormer` / MassSpecGym-only `CycleSheaf` controls and reduced-scale ablations for AdaSheaf, IsoDiffArena, `Cycle-GRPO`, EHT features, and `AdaRMSNorm`.
3. **De novo gap vs. `DiffMS`:** `ApexGen-25M` trails `DiffMS` on exact match (`0.03%` vs. `2.30%` Top-1) and Tanimoto (`0.174` vs. `0.28`); `BondFlowDecoder` collapses to `0%` raw RDKit validity on blind unsorted heavy-atom multisets (vs. `96.0%` valence / `54.5%` RDKit under canonical ordering).
4. **`CHO-only × [M+Na]+` fragility:** Oxygenated hydrocarbons fail even under protonation (`13.70%` vs. `43.85%`), and `CHO-only [M+Na]+` drops to `3.55%`.

---

## Citation

```bibtex
@article{nannuru2026cyclesheaf,
  title        = {CycleSheaf-MS v3 \& ApexGen-25M (v1.0): Physics-Grounded Foundation Models, Causal Perturbation Corpora, and Zero-Direct-Overlap Evaluation for Tandem Mass Spectrometry},
  author       = {Nannuru, Mohana Krishna},
  year         = {2026},
  month        = dec,
  journal      = {ChemRxiv},
  doi          = {10.26434/chemrxiv.15014760/v1},
  url          = {https://doi.org/10.26434/chemrxiv.15014760/v1},
  note         = {Zenodo v1.0 Archive: https://doi.org/10.5281/zenodo.25419865; Code: https://github.com/mkrishna793/cycle-sheaf/releases/tag/v1.0; Weights \& Data: https://huggingface.co/itz-mohana; Repro Kernel: nagabhanuja/massspecgym-official-2990-benchmark}
}
```

## License

- **Code:** [MIT License](LICENSE)
- **Paper, Figures & `PerturbMS-25M` Corpus/Metadata:** [Creative Commons Attribution 4.0 International (CC-BY-4.0)](LICENSE-CC-BY-4.0)
