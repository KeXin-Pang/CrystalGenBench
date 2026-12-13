# CrystalGenBench Source Data

[Excel workbook](https://github.com/KeXin-Pang/CrystalGenBench/releases/download/v0.1.0/CrystalGenBench_Source_Data.xlsx) · [CSV and crystal structures](https://github.com/KeXin-Pang/CrystalGenBench/releases/download/v0.1.0/CrystalGenBench_Source_Data.zip) · [Leaderboard](https://crstalbench.cn/) · [Release v0.1.0](https://github.com/KeXin-Pang/CrystalGenBench/releases/tag/v0.1.0)

The Excel index links to each data sheet. The ZIP includes the same numerical series, table values and illustrated cells in CSV and POSCAR formats. Use `index.csv` to locate each file and `dictionary.csv` to check definitions and units.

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

## Rebuild the leaderboard

After [installing the package](../#reproduce-the-leaderboard), run the following from the repository root with the downloaded ZIP.

```bash
python website/tools/export_results.py ~/Downloads/CrystalGenBench_Source_Data.zip
crystalgenbench-audit
```

The exporter verifies the archive against [the release checksums](SHA256SUMS) before reading the three source tables. The ZIP includes per-file SHA-256 checksums.
