"""Build the static leaderboard from the paper's public Source Data files."""

from __future__ import annotations

import argparse
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

from crystalgenbench.audit import SIZES, audit_distribution, audit_results

ROOT = Path(__file__).resolve().parents[2]
ELEMENT_SYMBOLS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar "
    "K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
    "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe "
    "Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf "
    "Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th "
    "Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs "
    "Mt Ds Rg Cn Nh Fl Mc Lv Ts Og "
).split()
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


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_model_metadata(path):
    rows = {}
    for row in read_csv(path):
        key = row["Model"].lower()
        if key in rows or row["Explicit symmetry"] not in {"Yes", "No"}:
            raise ValueError(f"Invalid model metadata for {key}")
        rows[key] = {
            "paradigm": row["Paradigm"],
            "backbone": row["Backbone"],
            "representation": row["Crystal representation"],
            "explicit_symmetry": row["Explicit symmetry"] == "Yes",
            "parameters_million": float(row["Params. (M)"]),
            **MODEL_REFERENCES[key],
        }
    if rows.keys() != MODEL_REFERENCES.keys():
        raise ValueError("Expected metadata for all twelve learned models")
    return rows


def build(source: Path, destination: Path):
    inputs = {
        "results": source / "figures/method-results.csv",
        "splits": source / "figures/fig1a-splits.csv",
        "model_metadata": source / "tables/supp-table01.csv",
    }
    audit = audit_results(inputs["results"])
    methods = []
    for row in read_csv(inputs["results"]):
        method = {}
        for key, value in row.items():
            if key in {"id", "name", "family", "kind"}:
                method[key] = value
            elif key in {"M", "N", "n1", "n2", "P", "P_syn", "T", "TD",
                          "n1_synthesis_passed", "n2_synthesis_passed"}:
                method[key] = int(value)
            else:
                method[key] = float(value)
        methods.append(method)

    sizes = {r["Split"]: int(r["Structures"]) for r in read_csv(inputs["splits"])}
    splits = {"train": sizes["training"], "validation": sizes["validation"], "test": sizes["test"]}
    if {**splits, "all": sizes["total"]} != SIZES or sum(splits.values()) != sizes["total"]:
        raise ValueError("Crystoria split counts disagree with the benchmark")
    learned = [r for r in methods if r["kind"] == "learned"]
    data = {
        "source_sha256": {key: sha256(p.read_bytes()).hexdigest() for key, p in inputs.items()},
        "totals": {
            "learned_requests": sum(r["M"] for r in learned),
            "learned_materials": sum(r["N"] for r in learned),
            "all_requests": audit["requests"],
        },
        "dataset": {"records": sizes["total"], "splits": splits,
                    "elements": 76, "min_atoms": 1, "max_atoms": 48},
        "model_metadata": read_model_metadata(inputs["model_metadata"]),
        "methods": methods,
    }
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "benchmark-data.js").write_text(f"window.CRYSTALGENBENCH = {encoded};\n", encoding="utf-8")
    shutil.copyfile(inputs["results"], destination / "crystalgenbench-results.csv")
    with (destination / "crystoria-splits.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["split", "structures"])
        writer.writerows(splits.items())


def build_distributions(path: Path, destination: Path):
    """Rebuild the Crystoria plots using the published distribution bins."""
    audit_distribution(path)
    distributions = {}
    for row in read_csv(path):
        metric = row["metric"]
        bins = distributions.setdefault(row["split"], {}).setdefault(metric, [])
        if row["category"]:
            label = row["label"] if metric == "elements" else int(row["label"])
            entry = {"category": int(row["category"]), "label": label}
        else:
            entry = {"lower": float(row["lower"]), "upper": float(row["upper"])}
        entry.update(structures=int(row["structures"]), share=float(row["share"]))
        bins.append(entry)

    provenance = json.loads((ROOT / "source-provenance.json").read_text(encoding="utf-8"))
    payload = {
        "source_sha256": provenance["crystoria_inputs"],
        "sizes": dict(sorted(SIZES.items())),
        "element_symbols": ELEMENT_SYMBOLS,
        "distributions": distributions,
    }
    destination.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (destination / "crystoria-distributions.js").write_text(
        f"window.CRYSTORIA_DISTRIBUTIONS = {encoded};\n", encoding="utf-8"
    )
    shutil.copyfile(path, destination / "crystoria-distributions.csv")


def export(archive: Path, destination: Path):
    filename = "CrystalGenBench_Source_Data.zip"
    checksums = (ROOT / "source-data" / "SHA256SUMS").read_text().splitlines()
    expected = {name: digest for digest, name in (line.split() for line in checksums)}
    with archive.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != expected[filename]:
        raise ValueError("Source Data ZIP does not match this release")
    with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(archive) as z:
        source = Path(folder)
        for key in (
            "figures/method-results.csv", "figures/fig1a-splits.csv",
            "tables/supp-table01.csv", "supplementary/crystoria-distributions.csv",
        ):
            path = source / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(z.read("CrystalGenBench_Source_Data/" + key))
        build(source, destination)
        build_distributions(source / "supplementary/crystoria-distributions.csv", destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Published CrystalGenBench_Source_Data.zip")
    parser.add_argument("--destination", type=Path, default=ROOT / "website/dist/data")
    args = parser.parse_args()
    export(args.archive, args.destination)
