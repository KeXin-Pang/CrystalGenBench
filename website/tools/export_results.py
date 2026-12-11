"""Export verified CrystalGenBench evaluation results for the static site."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re


METHOD_FAMILY = {
    "cdvae": "VAE + diffusion",
    "diffcsp": "Diffusion",
    "mattergen": "Diffusion",
    "flowmm": "Flow / interpolants",
    "crystalflow": "Flow / interpolants",
    "omatg": "Flow / interpolants",
    "crystaldit": "Diffusion",
    "crystalite": "Diffusion",
    "crystalformer": "Autoregressive",
    "symmbfn": "Bayesian flow",
    "crystallm": "Autoregressive",
    "symmcd": "Diffusion",
    "tcs": "Conventional",
}
MODEL_REFERENCES = {
    "cdvae": {
        "paper": "https://arxiv.org/abs/2110.06197",
        "github": "https://github.com/txie-93/cdvae",
        "first_submission": "2021-10-12",
        "date_source": "https://arxiv.org/abs/2110.06197v1",
    },
    "diffcsp": {
        "paper": "https://arxiv.org/abs/2309.04475",
        "github": "https://github.com/jiaor17/DiffCSP",
        "first_submission": "2023-07-30",
        "date_source": "https://arxiv.org/abs/2309.04475v1",
    },
    "mattergen": {
        "paper": "https://www.nature.com/articles/s41586-025-08628-5",
        "github": "https://github.com/microsoft/mattergen",
        "first_submission": "2023-12-06",
        "date_source": "https://arxiv.org/abs/2312.03687v1",
    },
    "flowmm": {
        "paper": "https://proceedings.mlr.press/v235/miller24a.html",
        "github": "https://github.com/facebookresearch/flowmm",
        "first_submission": "2024-06-07",
        "date_source": "https://arxiv.org/abs/2406.04713v1",
    },
    "crystalflow": {
        "paper": "https://www.nature.com/articles/s41467-025-64364-4",
        "github": "https://github.com/ixsluo/CrystalFlow",
        "first_submission": "2024-12-16",
        "date_source": "https://arxiv.org/abs/2412.11693v1",
    },
    "omatg": {
        "paper": "https://proceedings.mlr.press/v267/hollmer25a.html",
        "github": "https://github.com/FERMat-ML/OMatG",
        "first_submission": "2025-02-04",
        "date_source": "https://arxiv.org/abs/2502.02582v1",
    },
    "crystaldit": {
        "paper": "https://arxiv.org/abs/2508.16614",
        "github": "https://github.com/hanyi2021/CrystalDiT",
        "first_submission": "2025-08-13",
        "date_source": "https://arxiv.org/abs/2508.16614v1",
    },
    "crystalite": {
        "paper": "https://arxiv.org/abs/2604.02270",
        "github": "https://github.com/joshrosie/crystalite",
        "first_submission": "2026-04-02",
        "date_source": "https://arxiv.org/abs/2604.02270v1",
    },
    "crystalformer": {
        "paper": "https://arxiv.org/abs/2403.15734",
        "github": "https://github.com/deepmodeling/CrystalFormer/tree/main-deprecated",
        "first_submission": "2024-03-23",
        "date_source": "https://arxiv.org/abs/2403.15734v1",
    },
    "symmbfn": {
        "paper": "https://www.nature.com/articles/s41524-026-02140-8",
        "github": "https://github.com/aimat-lab/symmbfn",
        "first_submission": "2025-02-05",
        "date_source": "https://arxiv.org/abs/2502.03146v1",
    },
    "crystallm": {
        "paper": "https://www.nature.com/articles/s41467-024-54639-7",
        "github": "https://github.com/lantunes/CrystaLLM",
        "implementation": "https://github.com/C-Bone-UCL/CrystaLLM-pi",
        "first_submission": "2023-07-10",
        "date_source": "https://arxiv.org/abs/2307.04340v1",
    },
    "symmcd": {
        "paper": "https://arxiv.org/abs/2502.03638",
        "github": "https://github.com/sibasmarak/SymmCD",
        "first_submission": "2025-02-05",
        "date_source": "https://arxiv.org/abs/2502.03638v1",
    },
}
COUNTS = ("M", "N", "n1", "P", "P_syn")
VALUES = ("Y", "I", "D", "S", "E", "YE", "YIE", "P_syn_per_hour", "YIDSE", "t_gen_h", "t_eval_h")
HILL_DOMAINS = {"B_elem": 76, "B_SG": 230, "B_atom": 48, "B_comp": 48}
TIMING_GROUPS = {
    "relaxation_seconds": ("relaxation",),
    "hull_seconds": ("hull",),
    "phonon_seconds": ("phonon", "gamma_postprocessing"),
    "n1_seconds": ("n1",),
    "n2_seconds": ("n2", "prototype_graph", "n2_sensitivity"),
    "diversity_seconds": ("diversity",),
    "synthesis_seconds": ("synthesis_graphs", "synthesis", "prototype_synthesis_association"),
    "other_evaluation_seconds": ("validity", "physical_primitive", "identity_prepare", "u",
                                 "prefix_orchestration", "cohort_assembly"),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_model_metadata(path: Path) -> dict[str, dict]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if r"\cite{" not in line:
            continue
        name, paradigm, backbone, representation, symmetry, parameters = [
            value.strip() for value in line.removesuffix(r"\\").split(" & ")
        ]
        label = re.sub(r"\\cite\{[^}]+\}", "", name).replace(r"\-", "")
        if symmetry not in ("Yes", "No") or not float(parameters) > 0:
            raise ValueError(f"Invalid model characteristics for {label}")
        rows[label.lower()] = {
            "paradigm": paradigm,
            "backbone": backbone,
            "representation": representation,
            "explicit_symmetry": symmetry == "Yes",
            "parameters_million": float(parameters),
            **MODEL_REFERENCES[label.lower()],
        }
    if set(rows) != METHOD_FAMILY.keys() - {"tcs"}:
        raise ValueError("Model metadata do not cover the twelve learned models")
    return rows


def export_results(source: Path, baseline_root: Path, dataset_manifest: Path, destination: Path) -> None:
    source_data = source.parent.parent
    inputs = {
        "results": source,
        "physics": source_data / "physical_retention.json",
        "diversity": source_data / "diversity_profiles.csv",
        "synthesis_by_novelty": source.parent / "novelty_synthesis_groups.csv",
        "stage_timings": source_data / "stage_seconds.csv",
        "baseline_results": baseline_root / "COMPLETE.json",
        "baseline_stages": baseline_root / "models/substitution/COMPLETE.json",
        "baseline_physics": source.parent / "AUDIT.json",
        "model_metadata": source_data.parent / "tables/si/table01.tex",
        "dataset_manifest": dataset_manifest,
    }
    rows = read_csv(source)
    identifiers = [row["model"] for row in rows]
    if len(rows) != len(METHOD_FAMILY) or set(identifiers) != METHOD_FAMILY.keys():
        raise ValueError("Expected the twelve benchmark models and TCS once each")

    baseline = read_json(inputs["baseline_results"])
    baseline_stages = read_json(inputs["baseline_stages"])
    baseline_audit = read_json(inputs["baseline_physics"])
    if baseline["status"] != "complete" or baseline_audit["status"] != "PASS":
        raise ValueError("Baseline receipts are incomplete")
    physics = {row["model"]: row for row in read_json(inputs["physics"])}
    baseline_population = baseline_audit["tcs_physical_population"]
    physics["tcs"] = {
        "M": baseline["M"],
        "thermodynamic_requests": baseline_population["phonon"],
        "joint_requests": baseline_population["TD"],
    }
    diversity = {row["model"]: row for row in read_csv(inputs["diversity"])}
    diversity["tcs"] = {"N": baseline["N"], "D": baseline["D"], **{f"B_{name}": value for name, value in baseline["B"].items()}}
    synthesis_groups = {
        (row["model"], row["novelty_class"]): row for row in read_csv(inputs["synthesis_by_novelty"])
    }
    times = defaultdict(dict)
    for row in read_csv(inputs["stage_timings"]):
        if row["stage"] in times[row["model"]]:
            raise ValueError(f"Duplicate timing row for {row['model']}: {row['stage']}")
        times[row["model"]][row["stage"]] = float(row["active_seconds"])
    tcs_times = defaultdict(float)
    for stage in baseline_stages["stage_receipts"]:
        tcs_times[stage["stage"]] += float(stage["elapsed_seconds"])
    prefix_time = baseline_stages["active_seconds_completed_scope"]
    if not math.isclose(prefix_time, baseline["prefix_seconds"], abs_tol=1e-6):
        raise ValueError("Baseline prefix time does not match the completion receipt")
    tcs_times["prefix_orchestration"] = prefix_time - math.fsum(tcs_times.values())
    for stage in baseline["completion_stages"]:
        tcs_times[stage["stage"]] += float(stage["elapsed_seconds"])
    tcs_times["prototype_synthesis_association"] = float(baseline["association_seconds"])
    times["tcs"] = tcs_times

    methods = []
    for row in rows:
        identifier = row["model"]
        record = {
            "id": identifier,
            "name": row["name"],
            "family": METHOD_FAMILY[identifier],
            "kind": row["kind"],
        }
        for field in COUNTS:
            if not float(row[field]).is_integer():
                raise ValueError(f"Noninteger count for {identifier}: {field}")
            record[field] = int(float(row[field]))
        if not float(row["n2_materials"]).is_integer():
            raise ValueError(f"Noninteger N2 count for {identifier}")
        record["n2"] = int(float(row["n2_materials"]))
        record.update({field: float(row[field]) for field in VALUES})
        record["t_h"] = float(row["total_active_seconds"]) / 3600
        if record["M"] != 10240 or record["N"] != record["n1"] + record["n2"]:
            raise ValueError(f"Invalid discovery counts for {identifier}")
        if not 0 <= record["P_syn"] <= record["P"] <= record["n2"] <= record["N"] <= record["M"]:
            raise ValueError(f"Inconsistent prototype counts for {identifier}")
        if not 0 <= record["D"] <= 1 or record["t_h"] <= 0:
            raise ValueError(f"Invalid diversity or timing for {identifier}")
        expected = {
            "Y": record["N"] / record["M"],
            "I": record["P"] / record["N"],
            "S": record["P_syn"] / record["P"],
            "E": record["M"] / record["t_h"],
            "YE": record["N"] / record["t_h"],
            "YIE": record["P"] / record["t_h"],
            "P_syn_per_hour": record["P_syn"] / record["t_h"],
            "YIDSE": record["D"] * record["P_syn"] / record["t_h"],
            "t_h": record["t_gen_h"] + record["t_eval_h"],
        }
        for key, value in expected.items():
            if not math.isclose(record[key], value, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(f"Inconsistent {key} for {identifier}")

        physical = physics[identifier]
        record["T"] = int(physical["thermodynamic_requests"])
        record["TD"] = int(physical["joint_requests"])
        if physical["M"] != record["M"] or not record["N"] <= record["TD"] <= record["T"] <= record["M"]:
            raise ValueError(f"Inconsistent physical qualification for {identifier}")
        record["TD_over_T"] = record["TD"] / record["T"]

        profile = diversity[identifier]
        if int(profile["N"]) != record["N"] or not math.isclose(float(profile["D"]), record["D"], abs_tol=1e-12):
            raise ValueError(f"Inconsistent diversity population for {identifier}")
        for key, domain in HILL_DOMAINS.items():
            record[key] = float(profile[key])
            if not 1 <= record[key] <= domain:
                raise ValueError(f"Invalid effective category count {key} for {identifier}")
        reconstructed_d = math.prod(record[key] / domain for key, domain in HILL_DOMAINS.items()) ** 0.25
        if not math.isclose(record["D"], reconstructed_d, abs_tol=1e-12):
            raise ValueError(f"Diversity components do not reproduce D for {identifier}")

        for group in ("n1", "n2"):
            synth = synthesis_groups[(identifier, group.upper())]
            passed = int(synth["passed"])
            if int(synth["n"]) != record[group] or not 0 <= passed <= record[group]:
                raise ValueError(f"Inconsistent synthesis cohort {group} for {identifier}")
            record[f"{group}_synthesis_passed"] = passed
            record[f"{group}_synthesis_fraction"] = passed / record[group]
            if not math.isclose(100 * record[f"{group}_synthesis_fraction"], float(synth["pass_percent"]), abs_tol=1e-9):
                raise ValueError(f"Inconsistent synthesis pass fraction {group} for {identifier}")

        stage_times = times[identifier]
        covered = {"generation", *(stage for group in TIMING_GROUPS.values() for stage in group)}
        if set(stage_times) - covered or not all(math.isfinite(value) and value >= 0 for value in stage_times.values()):
            raise ValueError(f"Unexpected stage timing for {identifier}")
        for group, stages in TIMING_GROUPS.items():
            record[group] = sum(stage_times.get(stage, 0) for stage in stages)
        if not math.isclose(sum(stage_times.values()), record["t_h"] * 3600, abs_tol=1e-6):
            raise ValueError(f"Stage times do not reproduce total active time for {identifier}")
        if not math.isclose(stage_times["generation"], record["t_gen_h"] * 3600, abs_tol=1e-6):
            raise ValueError(f"Generation time does not match the supplied stage time for {identifier}")
        methods.append(record)

    ordered = sorted(methods, key=lambda method: (-method["YIDSE"], method["name"]))
    totals = {
        "learned_requests": sum(row["M"] for row in ordered if row["kind"] == "learned"),
        "learned_materials": sum(row["N"] for row in ordered if row["kind"] == "learned"),
        "all_requests": sum(row["M"] for row in ordered),
    }
    if totals != {"learned_requests": 122880, "learned_materials": 31145, "all_requests": 133120}:
        raise ValueError("Unexpected totals for the benchmark cohort")

    dataset = read_json(dataset_manifest)
    splits = dataset["records_by_split"]
    if dataset["status"] != "complete" or set(splits) != {"train", "validation", "test"}:
        raise ValueError("Missing entries in the Crystoria split manifest")
    if dataset["records"] != sum(splits.values()):
        raise ValueError("Crystoria split sizes do not reproduce the total")
    domain = dataset["domain"]
    data = {
        "source_sha256": {name: sha256(path.read_bytes()).hexdigest() for name, path in inputs.items()},
        "totals": totals,
        "dataset": {
            "records": dataset["records"],
            "splits": splits,
            "elements": domain["allowed_element_count"],
            "min_atoms": domain["minimum_atoms"],
            "max_atoms": domain["maximum_atoms"],
        },
        "model_metadata": read_model_metadata(inputs["model_metadata"]),
        "methods": ordered,
    }
    destination.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    (destination / "benchmark-data.js").write_text(f"window.CRYSTALGENBENCH = {encoded};\n", encoding="utf-8")
    with (destination / "crystalgenbench-results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ordered[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(ordered)
    with (destination / "crystoria-splits.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["split", "structures"])
        writer.writerows((split, splits[split]) for split in ("train", "validation", "test"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--baseline-root", required=True, type=Path)
    parser.add_argument("--dataset-manifest", required=True, type=Path)
    args = parser.parse_args()
    export_results(args.source, args.baseline_root, args.dataset_manifest, Path(__file__).resolve().parents[1] / "dist/data")
