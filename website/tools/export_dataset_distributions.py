"""Aggregate the frozen Crystoria splits for the website's dataset charts."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

from ase.data import chemical_symbols
import numpy as np
import polars as pl


SPLITS = ("train", "validation", "test")
FIELDS = (
    "record_id", "split", "elements_z", "spacegroup_number", "primitive_num_sites",
    "protocol_ehull_ev_atom", "minimum_frequency_thz",
)
HISTOGRAMS = {
    "hull": ("protocol_ehull_ev_atom", 1000, np.linspace(0, 100, 21)),
    "frequency": ("minimum_frequency_thz", 1, np.round(np.linspace(-0.1, 1.5, 33), 2)),
}


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_cohort(manifest_path, manifest, selection_path, selection_sha256):
    digest = sha256(selection_path)
    if digest != selection_sha256:
        raise ValueError("Crystoria stable-selection checksum mismatch")
    hashes = {"manifest": sha256(manifest_path), "selection": digest}
    membership = []
    for split in SPLITS:
        path = manifest_path.with_name(f"record_ids_{split}.txt")
        hashes[split] = sha256(path)
        if hashes[split] != manifest["membership_ids_sha256_by_split"][split]:
            raise ValueError(f"Invalid {split} membership checksum")
        membership.append(
            pl.scan_csv(path, has_header=False, new_columns=["record_id"])
            .with_columns(pl.lit(split).alias("expected_split"))
        )
    cohort = (
        pl.concat(membership)
        .join(pl.scan_parquet(selection_path).select(FIELDS), on="record_id", how="left", validate="1:1")
        .with_columns(pl.col("elements_z").list.len().alias("components"))
        .collect()
    )
    sizes = dict(cohort.group_by("expected_split").len().iter_rows())
    if sizes != manifest["records_by_split"] or cohort.height != manifest["records"]:
        raise ValueError(f"Split counts differ from the frozen manifest: {sizes}")
    if any(cohort.null_count().row(0)) or cohort.filter(pl.col("split") != pl.col("expected_split")).height:
        raise ValueError("Missing properties or inconsistent split assignments in the frozen cohort")
    return cohort, hashes


def categorical(frame, column, categories, labels, weighted=False):
    summaries = frame.group_by(column).agg(pl.len().alias("structures"))
    counts = dict(summaries.iter_rows())
    weights = counts
    if weighted:
        summaries = frame.group_by(column).agg(pl.col("weight").sum())
        weights = dict(summaries.iter_rows())
    if set(counts) - set(categories):
        raise ValueError(f"Values outside the declared {column} domain")
    return [
        {"category": item, "label": label, "structures": counts.get(item, 0), "share": weights.get(item, 0)}
        for item, label in zip(categories, labels, strict=True)
    ]


def summarize(cohort, domain, component_categories):
    size = cohort.height
    element_numbers = domain["allowed_atomic_numbers"]
    elements = (
        cohort.select("elements_z", weight=1 / pl.col("components"))
        .explode("elements_z", empty_as_null=False)
    )
    metrics = {
        "elements": categorical(elements, "elements_z", element_numbers,
                                [chemical_symbols[z] for z in element_numbers], weighted=True),
        "space_groups": categorical(cohort, "spacegroup_number", range(1, 231), range(1, 231)),
        "atoms": categorical(cohort, "primitive_num_sites",
                             range(domain["minimum_atoms"], domain["maximum_atoms"] + 1),
                             range(domain["minimum_atoms"], domain["maximum_atoms"] + 1)),
        "components": categorical(cohort, "components", component_categories, component_categories),
    }
    for metric, (column, scale, edges) in HISTOGRAMS.items():
        values = cohort[column].to_numpy().astype(np.float64) * scale
        counts, _ = np.histogram(values, edges)
        if not np.isfinite(values).all() or counts.sum() != size:
            raise ValueError(f"Missing or out-of-range values for {column}")
        metrics[metric] = [
            {"lower": float(left), "upper": float(right), "structures": int(n), "share": int(n)}
            for left, right, n in zip(edges[:-1], edges[1:], counts, strict=True)
        ]
    for metric, rows in metrics.items():
        if not np.isclose(sum(row["share"] for row in rows), size, rtol=0, atol=1e-6):
            raise ValueError(f"{metric} distribution does not account for the whole cohort")
        for row in rows:
            row["share"] /= size
    return metrics


def export(manifest_path, selection_path, selection_sha256, destination):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("Crystoria split manifest is incomplete")
    cohort, hashes = read_cohort(manifest_path, manifest, selection_path, selection_sha256)
    invalid_elements = (
        (pl.col("components") == 0)
        | (pl.col("components") != pl.col("elements_z").list.n_unique())
        | (pl.col("components") > pl.col("primitive_num_sites"))
    )
    if cohort.filter(invalid_elements).height:
        raise ValueError("Crystoria element sets must be nonempty and contain no duplicates")

    component_categories = range(1, cohort["components"].max() + 1)
    distributions = {"all": summarize(cohort, manifest["domain"], component_categories)}
    for split in SPLITS:
        distributions[split] = summarize(cohort.filter(pl.col("split") == split), manifest["domain"], component_categories)
    destination.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_sha256": hashes,
        "sizes": {"all": manifest["records"], **manifest["records_by_split"]},
        "element_symbols": chemical_symbols[1:119],
        "distributions": distributions,
    }
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (destination / "crystoria-distributions.js").write_text(f"window.CRYSTORIA_DISTRIBUTIONS = {encoded};\n", encoding="utf-8")
    with (destination / "crystoria-distributions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, lineterminator="\n", fieldnames=[
            "split", "metric", "category", "label", "lower", "upper", "structures", "share", "cohort_size",
        ])
        writer.writeheader()
        for split, metrics in distributions.items():
            for metric, rows in metrics.items():
                writer.writerows(
                    dict(row, split=split, metric=metric, cohort_size=payload["sizes"][split]) for row in rows
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("--selection-sha256", required=True)
    args = parser.parse_args()
    export(args.manifest, args.selection, args.selection_sha256, Path(__file__).resolve().parents[1] / "dist/data")
