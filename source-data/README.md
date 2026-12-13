# CrystalGenBench Source Data

[Excel workbook](https://github.com/KeXin-Pang/CrystalGenBench/releases/download/v0.1.0/CrystalGenBench_Source_Data.xlsx) · [Complete Source Data](https://github.com/KeXin-Pang/CrystalGenBench/releases/download/v0.1.0/CrystalGenBench_Source_Data.zip) · [Evaluation code](https://github.com/KeXin-Pang/CrystalGenBench/releases/download/v0.1.0/CrystalGenBench_Code.zip) · [Leaderboard](https://crstalbench.cn/)

The Excel index links to each data sheet. The ZIP includes the numerical series, tables and illustrated cells in CSV and POSCAR formats, the Crystoria membership ledger in Parquet and the sampling settings in JSON. Use `index.csv` to locate each file and `dictionary.csv` to check definitions and units.

## Figure index

| Figure | Files under `figures/` |
| --- | --- |
| 1 | `fig1a-splits.csv`, `method-results.csv` and the illustrated cells under `structures/` |
| 2a,b | `method-results.csv`, `fig2b-hull.csv`, `fig2b-frequency.csv` and `distribution-statistics.csv` |
| 2c,d | `fig2c-hull.csv`, `fig2c-candidates.csv`, `fig2d-Y2Hg.csv` and `fig2d-LiSmAg.csv` |
| 3 | `method-results.csv`, `fig3b-innovation.csv` and `fig3c-structures.csv` |
| 4 | `fig4a-CLscore.csv`, `fig4ab-synthesis.csv`, `method-results.csv` and `fig4d-examples.csv` |
| Supplementary 1 | `supp-fig1-validation.csv` |
| Supplementary 2 | Twelve learned-model columns of Fig. 2b, excluding TCS |
| Supplementary 3 | `supp-fig3-exploration.csv` and `supp-fig3-marginals.csv` |
| Supplementary 4 | `supp-fig4-thresholds.csv` |
| Supplementary 5 | `supp-fig5-budgets.csv` |

The violin plots include independently sorted observations for each method and the corresponding `-density.csv` curves. Blank cells mark the end of a series. The tables follow the paper numbering in `tables/table01.csv`, `tables/table02.csv` and `tables/supp-table01.csv` through `tables/supp-table19.csv`. Letter suffixes identify table parts.

## Supplementary records

Open the `supplementary/` folder in the complete ZIP for these files.

| File | Contents |
| --- | --- |
| `dataset_membership.parquet` | All 1,350,426 input records, with their original Crystoria split. Filter on `included` to obtain the 1,288,374 selected structures. |
| `excluded_compositions.csv` | 21,845 compositions covering the 62,052 excluded structures. The `len` field counts structures. |
| `crystoria-splits.csv` | Training, validation and test counts after selection. |
| `crystoria-distributions.csv` | The website's element, symmetry, complexity and stability distributions for each split and the full selected set. |
| `native_training_and_sampling_configs.json` | Training settings, native sampling parameters, seeds, training priors, checkpoint identities, the TCS recipe and common screen. |
| `frozen_training_checkpoints.csv` | Selected epochs, validation losses, weight views and SHA-256 identifiers. The validation histories in `figures/supp-fig1-validation.csv` and test losses in `tables/supp-table02.csv` use the same checkpoints. |
| `request_diagnostics.csv` | One row per original request, including failed requests. The pair `model` and `request_index` identifies a request within the benchmark. |
| `physical_threshold_sensitivity.csv` | Results for 12 learned models at four inclusive energy cutoffs and three strict lower frequency bounds. Energy is in eV/atom and frequency in THz. |
| `complexity_joint_distributions.csv` | The 48 × 48 joint counts of primitive atoms and distinct elements for each learned model. Zero-count cells are included. |
| `prototype_class_sizes.csv` | Number of new prototype classes and supported classes for each observed class size per learned model. |

### Reading the records

The selection ledger uses Crystoria record and evaluation group identifiers. A `composition_key` lists atomic numbers and reduced stoichiometric coefficients as pairs. The `elements_z` field lists the constituent atomic numbers. In the element distributions, `structures / cohort_size` is the fraction containing an element. For `share`, each structure distributes one unit of weight equally among its distinct elements.

Request indices start at zero for each method. The learned models produced 122,838 decoded structures. Of these, 309 had coincident periodic sites, leaving 122,529 for relaxation. The 42 decoding failures include 39 site-count rejections and three CIF failures. The `validity` field records the separate geometry check. The `relaxation_converged` field records the optimizer outcome and `force_qualified` records acceptance after the final force check. All 10,240 TCS requests are included separately. For each method, summing `T` and `TD` gives its thermodynamic and joint qualification counts.

The CLscore density in Fig. 4a is supported on [0, 1]. The displayed axis spans [−0.025, 1.025]. A material passes when its mean CLscore exceeds 0.5.

## Field definitions

[Method results](../website/dist/data/crystalgenbench-results.csv) use fractions on the 0–1 scale. The dataset contains 10,240 requests per method, with 122,880 requests across the learned models and 133,120 including TCS. Each method counts discoveries independently.

| Field | Meaning |
| --- | --- |
| M, T, TD | Raw requests, thermodynamically qualified requests and jointly qualified requests |
| N, n1, n2 | Qualified new materials and their weakly and strongly novel subsets |
| P, P_syn | New prototypes and the subset with at least one material whose mean CLscore exceeds 0.5 |
| Y, E, S, I, D | Yield, efficiency, synthesizability, innovation and diversity |
| YESID | D × P_syn divided by total active time in hours |
| t_gen_h, t_eval_h, t_h | Active generation, evaluation and total hours |

## Rebuild the website data

Download the [Complete Source Data](https://github.com/KeXin-Pang/CrystalGenBench/releases/download/v0.1.0/CrystalGenBench_Source_Data.zip) ZIP and the matching [Evaluation code](https://github.com/KeXin-Pang/CrystalGenBench/releases/download/v0.1.0/CrystalGenBench_Code.zip) ZIP. Extract the code, leave the data compressed and run the following from the code directory with Python 3.11 or later.

```bash
python -m pip install .
python website/tools/export_results.py $HOME/Downloads/CrystalGenBench_Source_Data.zip
crystalgenbench-audit
```

The exporter verifies the ZIP against [the release checksums](SHA256SUMS), then rebuilds the leaderboard, model metadata, Crystoria split counts and dataset charts. The audit recomputes YESID from the underlying counts and active times and checks each split against the aggregate distributions. The data ZIP includes a separate SHA-256 manifest for its contents.
