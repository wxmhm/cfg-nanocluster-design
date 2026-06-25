# Figure & Table Map

Correspondence between the deposited artifacts and the figure/table numbers in
the paper and Supporting Information (SI). All mappings below are verified against
the submitted manuscript and SI.

## Main-text figures

Folders under `figures/main/` are named by their paper figure number.

| Repo folder (`figures/main/`)        | Paper figure | Content                                            | Plotting code |
|--------------------------------------|--------------|----------------------------------------------------|---------------|
| `fig1_workflow/`                     | Figure 1     | Conditioned-generation workflow overview           | `generate_paper_figures.py: fig1_workflow` |
| `fig2_training_statistics/`          | Figure 2     | Training-set statistics (element freq., E_form)    | `generate_si_figures.py: fig_s3_data_stats` |
| `fig3_generation_quality/`           | Figure 3     | Unconditional generation quality (geom., CN, NN)   | `generate_paper_figures.py: fig2_quality` |
| `fig4_formation_control/`            | Figure 4     | Three-tier formation-energy control (MACE & DFT)   | `generate_paper_figures.py: fig3_formation_control` |
| `fig5_composition_response/`         | Figure 5     | Element composition at each target                 | `generate_paper_figures.py: fig4_composition` |
| `fig6_representative_structures/`    | Figure 6     | Representative DFT-verified clusters               | `generate_paper_figures.py: fig8_structures` |
| `fig7_cfg_vs_rss/`                   | Figure 7     | CFG vs RSS (hit rate, speed-up, diversity)         | `generate_paper_figures.py: fig5_cfg_vs_rss` |
| `fig8_guidance_scale/`               | Figure 8     | Guidance-scale effect on control & validity        | `generate_paper_figures.py: fig7_guidance` |
| `fig9_dft_vs_mace/`                  | Figure 9     | DFT vs MACE formation energies (parity)            | `generate_paper_figures.py: fig6_dft_vs_mace` |

Note: the Python function names in `generate_paper_figures.py` retain their original
(`fig1`–`fig8`) labels, which do **not** match the paper numbers; each call site is
commented with its paper figure number, and the output folders use paper numbers.
Paper Figure 2 is produced by the data-statistics function that lives in
`generate_si_figures.py` for historical reasons.

## SI figures

Folders under `figures/si/` are named by their SI figure number.

| Repo folder (`figures/si/`)   | SI figure   | Content                              |
|-------------------------------|-------------|--------------------------------------|
| `figS1_ablation/`             | Figure S1   | Architecture / training-budget ablation |
| `figS2_training/`             | Figure S2   | Training dynamics (loss, val NLL)    |
| `figS3_relaxation/`           | Figure S3   | Effect of relaxation on guided signal |
| `figS4_bfgs/`                 | Figure S4   | BFGS relaxation trajectories         |

A development-only draft (a combined DFT+RSS panel) was produced during the work
but is **not** part of the paper or SI; it is omitted from this deposit. The
`fig_s6_dft_rss` function is retained in `generate_si_figures.py` for provenance
but is intentionally excluded from the figure run list.

## SI tables

| Repo file (`data/si_tables/`)        | SI table    | Content                                   |
|--------------------------------------|-------------|-------------------------------------------|
| `table_s1_architectures.csv`         | Table S1    | Architecture / training-budget ablation    |
| `table_s2_dft_results.csv`           | Table S2    | DFT formation + total energies (13 str.)  |
| `table_s3_structure_coordinates.csv` | Table S3    | Deposited coordinate files (MACE energies)|
| `table_s4_rss_vs_cfg.csv`            | Table S4    | CFG vs RSS per-tier metrics               |

`data/dft_validation/dft_results.json` is the ground truth behind Table S2 and
main-text Table 1 (the SI describes Table S2 as the full per-structure version of
main-text Table 1).
