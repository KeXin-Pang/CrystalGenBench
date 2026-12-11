# CrystalGenBench

Research software for **A benchmark for crystal generative models** by Ke-Xin Pang, Ze-Feng Gao, Yan Gao and Zhong-Yi Lu. CrystalGenBench compares twelve crystal generators and a conventional template-based chemical substitution method using a shared generation budget and evaluation protocol.

## Quick start

From the repository root, use Python 3.11 or later to recompute the released leaderboard and check the dataset distributions.

```bash
python -m pip install .
crystalgenbench-audit
```

Serve the evaluation website locally with the same archived results.

```bash
python -m http.server 8000 --directory website/dist
```

Open [the local website](http://localhost:8000). Its Overview contains the YIDSE leaderboard and performance frontier. Datasets shows the Crystoria splits and distributions. Models links the original implementations. Benchmarks supports individual metrics, pairwise comparisons and timing.

## Results and protocol

- [Leaderboard data](website/dist/data/crystalgenbench-results.csv) provides the counts, rates and active timings for every method. Each method started with **10,240 original requests**. The learned models cover 122,880 requests and 31,145 qualified model-specific discoveries.
- [Crystoria split counts](website/dist/data/crystoria-splits.csv) and [dataset distributions](website/dist/data/crystoria-distributions.csv) describe the **1,288,374** structures used for the benchmark. The splits used 1,159,713 training, 64,162 validation and 64,499 test structures.
- [Source provenance](source-provenance.json) records the digests of the archived evaluation modules used in the release.

Thermodynamic qualification uses energy above the reference hull at or below 0.100 eV per atom. Dynamical qualification uses a minimum phonon frequency strictly greater than −0.10 THz and includes the exact Γ point. Novelty is measured against the training set. The reported counts refer to discoveries within each method.

| Symbol | Interpretation |
| --- | --- |
| Y | Qualified new materials per original request |
| I | Distinct new prototypes per qualified new material |
| D | Geometric mean of the four normalized Hill effective category counts |
| S | Fraction of new prototypes with at least one candidate whose predicted CLscore exceeds 0.5 |
| E | Original requests per hour of active generation and evaluation |
| YIDSE | Diversity multiplied by the number of synthesis-supported new prototypes per active hour |

## Evaluation source

The `crystalgenbench` package includes the archived implementations of structure matching, prototype counting, diversity, phonon postprocessing and synthesis-score association. Install `.[evaluation]` for the numerical components and `.[synthesis]` for the inference adapter. The independent tests in `tests/` cover prototype-level synthesis support.

The released results can be checked with the quick-start command. An independent physical rerun additionally requires the same candidate structures, Crystoria training reference, competing-phase energy reference, EquFlashV2 calculator and synthesis predictor. A comparison of measured efficiency also requires comparable hardware and the same timing policy.

## Citation

Use [the citation metadata](CITATION.cff) to cite the CrystalGenBench software.

## License

CrystalGenBench is released under [Apache-2.0](LICENSE). Font attributions and external software notices are collected in [NOTICE](NOTICE).
