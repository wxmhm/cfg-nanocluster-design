# Inverse Design of Metal Nanoclusters with Target Formation Energies via Conditional Diffusion Models

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Journal:** *Journal of Chemical Information and Modeling* (ACS)

This repository contains the code and data for our paper on classifier-free guidance (CFG) diffusion models for formation-energy-controlled inverse design of 13-atom metal nanoclusters.

---

## Overview

We train an E(3)-equivariant diffusion model on QCD nanoclusters and introduce classifier-free guidance (CFG) to steer generation toward user-specified formation energies. The model is evaluated across three thermodynamic tiers (p10 / p50 / p90), producing 13 DFT-verified structures covering 17 elements, including two emergent multi-element clusters (Cs7ZnSbRuLiCuCa and Li7Cd2ZnWPBi) not seen in the training data.

**Key results:**

- Formation energy control confirmed by DFT (Spearman ρ = 0.897, Pearson r = 0.939, N = 13)
- MACE-MP surrogate correlates well with DFT (Pearson r = 0.949, MAE = 0.89 eV/atom, N = 10)
- At the p10 tier, CFG reaches a 32% DFT-verified hit rate versus 2% for random structure search (RSS) — a >16× improvement; the template-and-substitution baseline reaches 0% at p10
- Conditioning signal encodes elemental electronegativity (Pearson r = −0.816)

---

## Repository Structure

```
├── scripts/
│   ├── generate_paper_figures.py   # Main-text figure plotting
│   ├── generate_si_figures.py      # SI figure plotting
│   └── phase3_physics_analysis.py  # Electronegativity and physics analysis
│
├── data/
│   ├── dft_validation/
│   │   ├── dft_results.json        # DFT formation & total energies (13 structures)
│   │   └── dft_references.json     # Elemental reference energies (GPAW PBE)
│   ├── cluster_coordinates/
│   │   ├── model/                  # 10 CFG-generated structures (MD_*.xyz)
│   │   ├── qcd/                    # QCD reference structures (RSS baseline)
│   │   └── qcd_dft_results.json    # DFT results for QCD reference structures
│   ├── si_tables/
│   │   ├── table_s1_architectures.csv
│   │   ├── table_s2_dft_results.csv
│   │   ├── table_s3_structure_coordinates.csv
│   │   └── table_s4_rss_vs_cfg.csv
│   ├── baseline_comparison/        # Template + random substitution baseline
│   └── training/                   # Model architecture and training configuration
│
└── figures/
    ├── main/fig1_*/  …  fig9_*/     # Per-figure source data
    └── si/figS1_*/  …  figS4_*/     # SI figure source data
```

See **FIGURE_MAP.md** for the exact correspondence between each folder/file and the figure/table numbers in the paper and SI.

---

## Requirements

```bash
pip install numpy scipy matplotlib ase
```

| Package     | Version tested | Notes                |
|-------------|----------------|----------------------|
| Python      | ≥ 3.9          |                      |
| numpy       | ≥ 1.24         |                      |
| scipy       | ≥ 1.10         | For Pearson/Spearman |
| matplotlib  | ≥ 3.7          |                      |
| ase         | ≥ 3.22         | For reading .xyz files |

---

## Reproducibility

This is a lightweight data + code deposit. The per-figure JSON files under `figures/` contain the plotted source values for every panel, and `data/` holds the DFT ground truth, coordinates, and baseline metrics.

- Figures driven by the deposited `data/` files regenerate directly — in particular the DFT/MACE comparison (`data/dft_validation/`) and CFG-vs-RSS panels (`data/baseline_comparison/rss_vs_cfg.json`).
- The training-curve and unconditional-generation figures also need raw working-tree artifacts (full per-epoch training logs and raw per-tier generation dumps), which are **not** included here for size reasons. Those scripts are provided for transparency; the plotted values remain available in the corresponding `figures/.../*_data.json`.

```bash
python scripts/generate_paper_figures.py   # Main-text figures
python scripts/generate_si_figures.py      # SI figures (S1–S4)
python scripts/phase3_physics_analysis.py  # Electronegativity correlation
```

---

## DFT-Verified Structures

The 10 CFG-generated structures are in `data/cluster_coordinates/model/` as `.xyz` files; each header contains the MACE-MP single-point formation energy. The complete DFT results — formation **and** total energies for all 13 structures (including Re13 and Cs13 replicates) — are in `data/dft_validation/dft_results.json`.

```python
from ase.io import read
atoms = read("data/cluster_coordinates/model/MD_In10Bi3.xyz")
print(atoms.get_chemical_symbols())  # ['In', 'In', ..., 'Bi', 'Bi', 'Bi']
```

---

## Citation

If you use this work, please cite:

```bibtex
@article{he2026inverse,
  title   = {Inverse Design of Metal Nanoclusters with Target Formation Energies
             via Conditional Diffusion Models},
  author  = {He, Miao and Lin, Yousi and Shi, Hua and Wu, Xiaomin},
  journal = {J. Chem. Inf. Model.},
  year    = {2026},
  doi     = {10.1021/acs.jcim.XXXXXXX}
}
```

*(DOI will be updated upon acceptance.)*

---

## Data Availability

The analysis code and all data required to reproduce the figures are openly available in this repository at **https://github.com/wxmhm/cfg-nanocluster-design**.

DFT calculations were performed with GPAW (PW(400), PBE functional). Training data (QCD dataset) is available at the Quantum Cluster Database: https://nano.ku.dk/english/research/theoretical-nanotechnology/quantumclusterdb/
