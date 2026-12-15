<p align="center">
  <a href="https://crstalbench.cn/">
    <img src="website/dist/assets/crystalgenbench-logo-wide.png" alt="CrystalGenBench" width="520">
  </a>
</p>

<p align="center">
  <a href="https://crstalbench.cn/"><strong>Leaderboard</strong></a> ·
  <a href="https://arxiv.org/abs/2612.22296">Paper</a> ·
  <a href="source-data/">Source Data</a> ·
  <a href="https://github.com/KeXin-Pang/CrystalGenBench/releases/tag/v0.1.0">Release v0.1.0</a> ·
  <a href="#citation">Cite</a>
</p>

**CrystalGenBench: benchmarking crystal generative models for physically viable prototype discovery**

Ke-Xin Pang, Ze-Feng Gao, Zhong-Yi Lu and Yan Gao

CrystalGenBench compares twelve crystal generative models and a conventional training-composition substitution (TCS) method under a shared budget of 10,240 requests per method. Compare [methods and metrics](https://crstalbench.cn/#benchmarks) or explore the [Crystoria splits](https://crstalbench.cn/#datasets) and [model references](https://crstalbench.cn/#models).

## Data

| Resource | Access |
| --- | --- |
| Figures, tables and supplementary records | [Excel workbook](https://github.com/KeXin-Pang/CrystalGenBench/releases/download/v0.1.0/CrystalGenBench_Source_Data.xlsx) · [Complete Source Data](https://github.com/KeXin-Pang/CrystalGenBench/releases/download/v0.1.0/CrystalGenBench_Source_Data.zip) · [File guide](source-data/#supplementary-records) |
| Reproduce the published results | [Evaluation code](https://github.com/KeXin-Pang/CrystalGenBench/releases/download/v0.1.0/CrystalGenBench_Code.zip) · [Rebuild the website data](source-data/#rebuild-the-website-data) |
| Results for all thirteen methods | [Unrounded scores, counts and timings](website/dist/data/crystalgenbench-results.csv) · [Field definitions](source-data/#field-definitions) |
| Crystoria dataset | [Hugging Face](https://huggingface.co/datasets/kexinpang/Crystoria) · [Crystoria repository](https://github.com/KeXin-Pang/Crystoria) · [Split counts](website/dist/data/crystoria-splits.csv) · [Distributions](website/dist/data/crystoria-distributions.csv) |

## Reproduce the leaderboard

Use the [Evaluation code](https://github.com/KeXin-Pang/CrystalGenBench/releases/download/v0.1.0/CrystalGenBench_Code.zip) archive or the main branch. From its root, run the following with Python 3.11 or later.

```bash
python -m pip install .
crystalgenbench-audit
```

The audit recomputes the scores from counts, effective category counts and active times. It also checks that the training, validation and test distributions reproduce the aggregate Crystoria dataset.

**YESID = Y × E × S × I × D = D × P<sub>syn</sub> / t**, measured in diversity-weighted, synthesis-supported prototype classes per active hour.

| Factor | Definition |
| --- | --- |
| Y · Yield | Qualified new materials per request |
| E · Efficiency | Requests per hour of active generation and evaluation |
| S · Synthesizability | Fraction of new prototypes with at least one material scoring above 0.5 on the predicted synthesis screen |
| I · Innovation | Distinct new prototypes per qualified new material |
| D · Diversity | Geometric mean of four normalized Hill effective counts across chemical and crystallographic descriptors |

The [evaluation modules](src/crystalgenbench/) cover physical screening, structure matching, prototype counting, diversity and synthesis support. [Source provenance](source-provenance.json) records the checksums of the archived implementations. Detailed candidate-level evaluation records are available from the corresponding authors on request.

## Run the website locally

```bash
python -m http.server 8000 --directory website/dist
```

Open [localhost:8000](http://localhost:8000). The [Source Data guide](source-data/#rebuild-the-website-data) describes how to rebuild the leaderboard and dataset charts from the published ZIP.

## Citation

If you use CrystalGenBench, please cite [arXiv:2612.22296](https://arxiv.org/abs/2612.22296).

```bibtex
@misc{pang2026crystalgenbenchbenchmarkingcrystalgenerative,
  title={{CrystalGenBench}: benchmarking crystal generative models for physically viable prototype discovery},
  author={Ke-Xin Pang and Ze-Feng Gao and Zhong-Yi Lu and Yan Gao},
  year={2026},
  eprint={2612.22296},
  archivePrefix={arXiv},
  primaryClass={cond-mat.mtrl-sci},
  url={https://arxiv.org/abs/2612.22296},
}
```

## License

The original software is available under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for third-party attributions.
