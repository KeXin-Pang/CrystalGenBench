"""Recompute the leaderboard from archived aggregate counts and timings."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

METHODS = {
    "cdvae", "diffcsp", "mattergen", "flowmm", "crystalflow", "omatg",
    "crystaldit", "crystalite", "crystalformer", "symmbfn", "crystallm", "symmcd", "tcs",
}
DOMAINS = {"B_elem": 76, "B_SG": 230, "B_atom": 48, "B_comp": 48}
STAGES = (
    "relaxation_seconds", "hull_seconds", "phonon_seconds", "n1_seconds",
    "n2_seconds", "diversity_seconds", "synthesis_seconds", "other_evaluation_seconds",
)
SIZES = {"all": 1288374, "train": 1159713, "validation": 64162, "test": 64499}


def check_close(value, expected, label):
    if not math.isclose(float(value), expected, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"{label}: expected {expected}, got {value}")


def audit_results(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(METHODS) or {row["id"] for row in rows} != METHODS:
        raise ValueError("Expected all twelve learned models and TCS once each")

    ranking = []
    for row in rows:
        method = row["id"]
        # Accept both the published column and the original v0.1.0 header.
        if "YIDSE" in row:
            if "YESID" in row:
                check_close(row["YESID"], float(row["YIDSE"]), f"{method}/legacy score")
            row["YESID"] = row["YIDSE"]
        if "YESID" not in row:
            raise ValueError(f"{method}: missing YESID")
        m, n, n1, n2, p, supported, thermo, joint = (
            int(row[key]) for key in ("M", "N", "n1", "n2", "P", "P_syn", "T", "TD")
        )
        if n != n1 + n2 or m != 10240 or min(n1, n2, p) <= 0:
            raise ValueError(f"{method}: unexpected request or novelty counts")
        if not 0 <= supported <= p <= n2 <= n <= joint <= thermo <= m:
            raise ValueError(f"{method}: inconsistent qualification or prototype counts")
        if row["kind"] != ("conventional" if method == "tcs" else "learned"):
            raise ValueError(f"{method}: incorrect method type")
        breadth = {key: float(row[key]) for key in DOMAINS}
        if any(not 1 <= value <= DOMAINS[key] for key, value in breadth.items()):
            raise ValueError(f"{method}: effective category count outside its domain")
        diversity = math.prod(breadth[key] / domain for key, domain in DOMAINS.items()) ** 0.25
        stages = [float(row[key]) for key in STAGES]
        generation = float(row["t_gen_h"])
        if not all(math.isfinite(value) and value >= 0 for value in [generation, *stages]):
            raise ValueError(f"{method}: invalid stage timing")
        evaluation = math.fsum(stages) / 3600
        hours = generation + evaluation
        if hours <= 0:
            raise ValueError(f"{method}: invalid total timing")
        expected = {
            "Y": n / m, "I": p / n, "D": diversity, "S": supported / p, "E": m / hours,
            "YE": n / hours, "YIE": p / hours, "P_syn_per_hour": supported / hours,
            "YESID": diversity * supported / hours, "t_eval_h": evaluation,
            "t_h": hours, "TD_over_T": joint / thermo,
        }
        for group, size in (("n1", n1), ("n2", n2)):
            passed = int(row[f"{group}_synthesis_passed"])
            if not 0 <= passed <= size:
                raise ValueError(f"{method}: invalid synthesis pass count for {group}")
            expected[f"{group}_synthesis_fraction"] = passed / size
        for metric, value in expected.items():
            check_close(row[metric], value, f"{method}/{metric}")
        ranking.append({"method": row["name"], "YESID": expected["YESID"]})

    by_score = sorted(ranking, key=lambda value: (-value["YESID"], value["method"]))
    if ranking != by_score:
        raise ValueError("The leaderboard is not sorted by descending YESID")
    return {"methods": len(rows), "requests": sum(int(row["M"]) for row in rows),
            "leaderboard": by_score}


def audit_distribution(path):
    histograms = defaultdict(dict)
    expected_bins = {"elements": 76, "space_groups": 230, "atoms": 48,
                     "components": 8, "hull": 20, "frequency": 32}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            split, metric = row["split"], row["metric"]
            population = SIZES.get(split)
            if population is None or metric not in expected_bins or int(row["cohort_size"]) != population:
                raise ValueError("Inconsistent dataset split or metric")
            category = tuple(row[key] for key in ("category", "lower", "upper"))
            number, share = int(row["structures"]), float(row["share"])
            bins = histograms[split, metric]
            if category in bins or not 0 <= number <= population or not 0 <= share <= 1:
                raise ValueError(f"{split}/{metric}: invalid bin")
            if metric != "elements":
                check_close(share, number / population, f"{split}/{metric}/{category}")
            bins[category] = (number, share)

    for metric, size in expected_bins.items():
        all_bins = histograms["all", metric]
        if len(all_bins) != size:
            raise ValueError(f"{metric}: incomplete aggregate bins")
        for split, population in SIZES.items():
            bins = histograms[split, metric]
            if bins.keys() != all_bins.keys():
                raise ValueError(f"{split}/{metric}: inconsistent categories")
            check_close(math.fsum(value[1] for value in bins.values()), 1, f"{split}/{metric}")
            if metric != "elements" and sum(value[0] for value in bins.values()) != population:
                raise ValueError(f"{split}/{metric}: counts fail to close")
        for category, (number, _) in all_bins.items():
            split_total = sum(histograms[split, metric][category][0] for split in SIZES if split != "all")
            if number != split_total:
                raise ValueError(f"{metric}/{category}: counts differ across partitions")
    return dict(SIZES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = Path("website/dist/data")
    parser.add_argument("--results", type=Path, default=data / "crystalgenbench-results.csv")
    parser.add_argument("--distributions", type=Path, default=data / "crystoria-distributions.csv")
    args = parser.parse_args()
    print(json.dumps({
        **audit_results(args.results),
        "dataset_structures": audit_distribution(args.distributions),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
