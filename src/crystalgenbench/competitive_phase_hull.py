"""Reusable competitive-phase convex-hull engine and strict screening interface.

The engine is independent of any fixed element set.  It accepts normalized
phase entries containing an identifier, atomic-number composition, and
formation energy per atom.  An optional reference stratum provides an exact
protocol-isolated control.  Zero-formation-energy elemental terminals are
created for every element encountered in each chemical system.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import multiprocessing as mp
import os
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import orjson
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, QhullError


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def reduce_atomic_numbers(
    atomic_numbers: Sequence[int],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    require(bool(atomic_numbers), "empty atomic-number sequence")
    counts = Counter(int(value) for value in atomic_numbers)
    require(all(1 <= value <= 118 for value in counts), "invalid atomic number")
    divisor = 0
    for value in counts.values():
        divisor = math.gcd(divisor, int(value))
    require(divisor > 0, "invalid stoichiometric divisor")
    elements = tuple(sorted(counts))
    reduced = tuple(int(counts[element] // divisor) for element in elements)
    require(
        math.gcd(*reduced) == 1 if len(reduced) > 1 else reduced[0] == 1,
        "unreduced composition",
    )
    return elements, reduced


def normalize_reduced_composition(
    elements: Sequence[int], counts: Sequence[int]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    require(len(elements) == len(counts) > 0, "misaligned composition")
    combined: Counter[int] = Counter()
    for element, count in zip(elements, counts, strict=True):
        element = int(element)
        count = int(count)
        require(1 <= element <= 118 and count > 0, "invalid composition entry")
        combined[element] += count
    divisor = 0
    for count in combined.values():
        divisor = math.gcd(divisor, count)
    ordered = tuple(sorted(combined))
    reduced = tuple(combined[element] // divisor for element in ordered)
    return ordered, reduced


def composition_key(elements: Sequence[int], reduced_counts: Sequence[int]) -> str:
    require(len(elements) == len(reduced_counts) > 0, "misaligned composition")
    return ";".join(
        f"{int(element)}:{int(count)}"
        for element, count in zip(elements, reduced_counts, strict=True)
    )


def chemical_system_key(elements: Sequence[int]) -> str:
    return "-".join(str(int(element)) for element in elements)


@dataclass(frozen=True)
class PhaseRegistry:
    """Compact, read-only phase registry shared by forked solver workers."""

    scope: str
    composition_keys: tuple[str, ...]
    supports: tuple[tuple[int, ...], ...]
    reduced_counts: tuple[tuple[int, ...], ...]
    energies: np.ndarray
    minimum_record_ids: tuple[str, ...]
    strata: tuple[str | None, ...]
    group_indices: dict[tuple[str | None, tuple[int, ...]], tuple[int, ...]]

    @cached_property
    def support_masks(
        self,
    ) -> dict[str | None, tuple[tuple[tuple[int, ...], int, tuple[int, ...]], ...]]:
        """Index observed systems without enumerating unobserved element subsets."""
        groups: dict[str | None, list] = {}
        for (stratum, support), indices in self.group_indices.items():
            groups.setdefault(stratum, []).append(
                (support, sum(1 << element for element in support), indices)
            )
        return {
            stratum: tuple(sorted(rows, key=lambda row: (len(row[0]), row[0])))
            for stratum, rows in groups.items()
        }


def load_phase_registry(path: Path, scope: str) -> PhaseRegistry:
    require(scope in {"pooled", "protocol"}, f"unknown hull scope: {scope}")
    columns = [
        "composition_key",
        "elements_z",
        "reduced_counts",
        "minimum_formation_ev_atom",
        "minimum_record_id",
    ]
    if scope == "protocol":
        columns.append("reference_stratum")
    frame = pl.read_parquet(path, columns=columns)
    require(frame.height > 0, f"empty phase registry: {path}")
    composition_keys = tuple(str(value) for value in frame["composition_key"].to_list())
    supports = tuple(
        tuple(int(element) for element in value) for value in frame["elements_z"].to_list()
    )
    counts = tuple(
        tuple(int(count) for count in value) for value in frame["reduced_counts"].to_list()
    )
    energies = np.asarray(frame["minimum_formation_ev_atom"].to_numpy(), dtype=np.float64)
    record_ids = tuple(str(value) for value in frame["minimum_record_id"].to_list())
    strata: tuple[str | None, ...]
    if scope == "protocol":
        strata = tuple(str(value) for value in frame["reference_stratum"].to_list())
    else:
        strata = tuple(None for _ in range(frame.height))
    require(np.isfinite(energies).all(), f"nonfinite registry energy: {path}")
    require(
        len(composition_keys)
        == len(supports)
        == len(counts)
        == len(energies)
        == len(record_ids)
        == len(strata),
        "phase-registry column misalignment",
    )
    groups: dict[tuple[str | None, tuple[int, ...]], list[int]] = {}
    for index, (stratum, support, reduced) in enumerate(zip(strata, supports, counts, strict=True)):
        require(len(support) == len(reduced) > 0, "invalid phase-registry composition")
        groups.setdefault((stratum, support), []).append(index)
    return PhaseRegistry(
        scope=scope,
        composition_keys=composition_keys,
        supports=supports,
        reduced_counts=counts,
        energies=energies,
        minimum_record_ids=record_ids,
        strata=strata,
        group_indices={key: tuple(value) for key, value in groups.items()},
    )


def phase_hull_schema() -> pa.Schema:
    return pa.schema(
        [
            ("scope", pa.string()),
            ("reference_stratum", pa.string()),
            ("chemical_system_key", pa.string()),
            ("arity", pa.int8()),
            ("composition_key", pa.string()),
            ("minimum_record_id", pa.string()),
            ("minimum_formation_ev_atom", pa.float64()),
            ("hull_floor_ev_atom", pa.float64()),
            ("signed_ehull_ev_atom", pa.float64()),
            ("ehull_ev_atom", pa.float64()),
            ("is_hull_stable", pa.bool_()),
            ("solver", pa.string()),
            ("observed_competitor_phase_count", pa.int32()),
            ("total_competitor_phase_count", pa.int32()),
            ("lower_facet_count", pa.int32()),
            ("lp_balance_residual", pa.float64()),
            ("numerical_adjustment_ev_atom", pa.float64()),
        ]
    )


def _group_sort_key(
    value: tuple[str | None, tuple[int, ...]],
) -> tuple[str, int, tuple[int, ...]]:
    stratum, support = value
    return ("" if stratum is None else stratum, len(support), support)


def competitor_indices(
    registry: PhaseRegistry, stratum: str | None, support: tuple[int, ...]
) -> tuple[int, ...]:
    # Small systems are cheapest to query directly. For large supports the
    # powerset is exponential, although only the observed registry groups can
    # contribute. The bitmask test selects exactly the same groups and sorting
    # preserves the original combinations order (including noncanonical inputs).
    if len(set(support)) == len(support) and (1 << len(support)) - 1 > len(registry.group_indices):
        mask = sum(1 << element for element in set(support))
        selected = [
            (group, indices)
            for group, group_mask, indices in registry.support_masks.get(stratum, ())
            if group_mask & mask == group_mask
        ]
        if support != tuple(sorted(set(support))):
            positions = {element: index for index, element in enumerate(support)}
            selected = [
                (group, indices)
                for group, indices in selected
                if tuple(positions[z] for z in group) == tuple(sorted(positions[z] for z in group))
            ]
            selected.sort(key=lambda row: (len(row[0]), tuple(positions[z] for z in row[0])))
        return tuple(index for _, indices in selected for index in indices)
    indices: list[int] = []
    for size in range(1, len(support) + 1):
        for subset in itertools.combinations(support, size):
            indices.extend(registry.group_indices.get((stratum, subset), ()))
    return tuple(indices)


def embedded_fraction(
    phase_support: tuple[int, ...],
    reduced_counts: tuple[int, ...],
    target_support: tuple[int, ...],
) -> np.ndarray:
    require(len(phase_support) == len(reduced_counts), "phase composition is misaligned")
    denominator = float(sum(reduced_counts))
    require(denominator > 0.0, "invalid phase composition denominator")
    positions = {element: index for index, element in enumerate(target_support)}
    output = np.zeros(len(target_support), dtype=np.float64)
    for element, count in zip(phase_support, reduced_counts, strict=True):
        require(element in positions, "competitor lies outside target chemical system")
        output[positions[element]] = float(count) / denominator
    require(abs(float(output.sum()) - 1.0) <= 1.0e-12, "composition fractions do not sum to one")
    return output


def system_competitors(
    registry: PhaseRegistry,
    stratum: str | None,
    support: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return deduplicated competitor compositions, energies, and observed count."""

    indices = competitor_indices(registry, stratum, support)
    phases: dict[str, tuple[np.ndarray, float]] = {}
    for index in indices:
        key = registry.composition_keys[index]
        coordinates = embedded_fraction(
            registry.supports[index], registry.reduced_counts[index], support
        )
        energy = float(registry.energies[index])
        incumbent = phases.get(key)
        if incumbent is None or energy < incumbent[1]:
            phases[key] = (coordinates, energy)
    positions = {element: index for index, element in enumerate(support)}
    for element in support:
        key = f"{element}:1"
        coordinates = np.zeros(len(support), dtype=np.float64)
        coordinates[positions[element]] = 1.0
        incumbent = phases.get(key)
        if incumbent is None or incumbent[1] > 0.0:
            phases[key] = (coordinates, 0.0)
    ordered = [phases[key] for key in sorted(phases)]
    require(bool(ordered), "empty competitor set")
    compositions = np.vstack([item[0] for item in ordered]).astype(np.float64, copy=False)
    energies = np.asarray([item[1] for item in ordered], dtype=np.float64)
    require(np.isfinite(compositions).all() and np.isfinite(energies).all(), "nonfinite competitor")
    return compositions, energies, len(indices)


def lp_hull_floor(
    compositions: np.ndarray,
    energies: np.ndarray,
    target: np.ndarray,
    numerical_tolerance: float,
) -> tuple[float, float]:
    feasibility = max(1.0e-9, min(1.0e-7, numerical_tolerance / 2.0))
    result = linprog(
        energies,
        A_eq=compositions.T,
        b_eq=target,
        bounds=(0.0, None),
        method="highs",
        options={
            "primal_feasibility_tolerance": feasibility,
            "dual_feasibility_tolerance": feasibility,
        },
    )
    require(result.success, f"HiGHS hull LP failed: {result.message}")
    weights = np.asarray(result.x, dtype=np.float64)
    balance = float(np.max(np.abs(compositions.T @ weights - target)))
    normalization = abs(float(weights.sum()) - 1.0)
    residual = max(balance, normalization)
    require(residual <= max(2.0e-8, 4.0 * numerical_tolerance), "LP balance audit failed")
    floor = float(energies @ weights)
    require(math.isfinite(floor), "nonfinite LP hull floor")
    return floor, residual


def _qhull_floors(
    compositions: np.ndarray,
    energies: np.ndarray,
    targets: np.ndarray,
    normal_tolerance: float,
) -> tuple[np.ndarray, int]:
    dimension = compositions.shape[1]
    points = np.column_stack([compositions[:, :-1], energies])
    require(points.shape[1] == dimension, "unexpected lifted-hull dimension")
    require(points.shape[0] >= dimension + 1, "insufficient points for lifted hull")
    rank = int(np.linalg.matrix_rank(points[1:] - points[0], tol=normal_tolerance))
    require(rank == dimension, "rank-deficient lifted hull")
    hull = ConvexHull(points)
    equations = np.asarray(hull.equations, dtype=np.float64)
    energy_normals = equations[:, dimension - 1]
    lower = energy_normals < -normal_tolerance
    require(bool(lower.any()), "lifted hull has no lower facets")
    composition_normals = equations[lower, : dimension - 1]
    offsets = equations[lower, -1]
    denominators = energy_normals[lower]
    planes = (
        -(composition_normals @ targets[:, :-1].T + offsets[:, np.newaxis])
        / denominators[:, np.newaxis]
    )
    floors = np.max(planes, axis=0)
    require(np.isfinite(floors).all(), "nonfinite Qhull floor")
    return floors, int(lower.sum())


def solve_phase_system(
    registry: PhaseRegistry,
    group_key: tuple[str | None, tuple[int, ...]],
    hull_contract: Mapping[str, Any],
    *,
    force_lp: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Solve one exact chemical system and return each registered target phase."""

    stratum, support = group_key
    target_indices = registry.group_indices[group_key]
    compositions, energies, observed_competitor_count = system_competitors(
        registry, stratum, support
    )
    target_coordinates = np.vstack(
        [
            embedded_fraction(registry.supports[index], registry.reduced_counts[index], support)
            for index in target_indices
        ]
    )
    numerical_tolerance = float(hull_contract["numerical_tolerance_ev_atom"])
    normal_tolerance = float(hull_contract["qhull_normal_tolerance"])
    stable_tolerance = float(hull_contract["stable_tolerance_ev_atom"])
    solver = "scipy_highs_lp"
    lower_facet_count = 0
    lp_residuals = np.full(len(target_indices), np.nan, dtype=np.float64)
    if len(support) > 1 and not force_lp:
        try:
            floors, lower_facet_count = _qhull_floors(
                compositions, energies, target_coordinates, normal_tolerance
            )
            target_energies = registry.energies[np.asarray(target_indices, dtype=np.int64)]
            if bool(np.any(floors - target_energies > numerical_tolerance)):
                raise ValueError("Qhull floor exceeds a registered target phase")
            solver = "scipy_qhull_lower_facets"
        except (QhullError, ValueError, np.linalg.LinAlgError):
            floors = np.empty(len(target_indices), dtype=np.float64)
            for output_index, target in enumerate(target_coordinates):
                floors[output_index], lp_residuals[output_index] = lp_hull_floor(
                    compositions, energies, target, numerical_tolerance
                )
    else:
        floors = np.empty(len(target_indices), dtype=np.float64)
        for output_index, target in enumerate(target_coordinates):
            floors[output_index], lp_residuals[output_index] = lp_hull_floor(
                compositions, energies, target, numerical_tolerance
            )
    rows: list[dict[str, Any]] = []
    maximum_adjustment = 0.0
    for output_index, phase_index in enumerate(target_indices):
        energy = float(registry.energies[phase_index])
        floor = float(floors[output_index])
        signed = energy - floor
        adjustment = 0.0
        if signed < 0.0:
            require(signed >= -numerical_tolerance, "hull floor exceeds target beyond tolerance")
            adjustment = -signed
            floor = energy
            signed = 0.0
        maximum_adjustment = max(maximum_adjustment, adjustment)
        rows.append(
            {
                "scope": registry.scope,
                "reference_stratum": stratum,
                "chemical_system_key": chemical_system_key(support),
                "arity": len(support),
                "composition_key": registry.composition_keys[phase_index],
                "minimum_record_id": registry.minimum_record_ids[phase_index],
                "minimum_formation_ev_atom": energy,
                "hull_floor_ev_atom": floor,
                "signed_ehull_ev_atom": signed,
                "ehull_ev_atom": max(0.0, signed),
                "is_hull_stable": signed <= stable_tolerance,
                "solver": solver,
                "observed_competitor_phase_count": observed_competitor_count,
                "total_competitor_phase_count": len(energies),
                "lower_facet_count": lower_facet_count,
                "lp_balance_residual": (
                    None
                    if not math.isfinite(float(lp_residuals[output_index]))
                    else float(lp_residuals[output_index])
                ),
                "numerical_adjustment_ev_atom": adjustment,
            }
        )
    return rows, {
        "systems": 1,
        "phases": len(rows),
        "solver": solver,
        "maximum_numerical_adjustment_ev_atom": maximum_adjustment,
    }


_WORKER_REGISTRY: PhaseRegistry | None = None
_WORKER_CONTRACT: Mapping[str, Any] | None = None


def _initialize_solver_worker(registry: PhaseRegistry, hull_contract: Mapping[str, Any]) -> None:
    global _WORKER_REGISTRY, _WORKER_CONTRACT
    _WORKER_REGISTRY = registry
    _WORKER_CONTRACT = hull_contract


def _solve_system_chunk(
    group_keys: Sequence[tuple[str | None, tuple[int, ...]]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    require(_WORKER_REGISTRY is not None, "solver worker registry is uninitialized")
    require(_WORKER_CONTRACT is not None, "solver worker contract is uninitialized")
    rows: list[dict[str, Any]] = []
    solver_system_counts: Counter[str] = Counter()
    maximum_adjustment = 0.0
    for group_key in group_keys:
        system_rows, receipt = solve_phase_system(_WORKER_REGISTRY, group_key, _WORKER_CONTRACT)
        rows.extend(system_rows)
        solver_system_counts[str(receipt["solver"])] += 1
        maximum_adjustment = max(
            maximum_adjustment,
            float(receipt["maximum_numerical_adjustment_ev_atom"]),
        )
    return rows, {
        "systems": len(group_keys),
        "phases": len(rows),
        "solver_system_counts": dict(solver_system_counts),
        "maximum_numerical_adjustment_ev_atom": maximum_adjustment,
    }


def _runtime_worker_count(settings: Mapping[str, Any], chunk_count: int) -> int:
    requested = int(settings["runtime"]["workers"])
    allocated = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    return max(1, min(requested, allocated, chunk_count))


def solve_registry(
    settings: Mapping[str, Any],
    registry_path: Path,
    scope: str,
    target: Path,
) -> dict[str, Any]:
    """Solve a normalized phase registry with deterministic receipts."""

    receipt_path = target.with_suffix(".receipt.json")
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        require(receipt["config_sha256"] == settings["config_sha256"], "stale hull receipt")
        require(target.is_file(), f"missing solved phase table: {target}")
        require(sha256_file(target) == receipt["sha256"], f"solved phase checksum drift: {target}")
        return receipt
    registry = load_phase_registry(registry_path, scope)
    group_keys = sorted(registry.group_indices, key=_group_sort_key)
    chunk_size = int(settings["runtime"]["systems_per_task"])
    chunks = [
        group_keys[index : index + chunk_size] for index in range(0, len(group_keys), chunk_size)
    ]
    workers = _runtime_worker_count(settings, len(chunks))
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    writer = pq.ParquetWriter(
        temporary,
        phase_hull_schema(),
        compression="zstd",
        use_dictionary=True,
        write_statistics=True,
    )
    total_systems = 0
    total_phases = 0
    solver_system_counts: Counter[str] = Counter()
    maximum_adjustment = 0.0
    started = time.monotonic()
    context = mp.get_context("fork")
    try:
        with context.Pool(
            processes=workers,
            initializer=_initialize_solver_worker,
            initargs=(registry, dict(settings["hull_contract"])),
        ) as pool:
            for chunk_index, (rows, chunk_receipt) in enumerate(
                pool.imap(_solve_system_chunk, chunks, chunksize=1), start=1
            ):
                table = pa.Table.from_pylist(rows, schema=phase_hull_schema())
                writer.write_table(table, row_group_size=max(1, len(table)))
                total_systems += int(chunk_receipt["systems"])
                total_phases += int(chunk_receipt["phases"])
                solver_system_counts.update(chunk_receipt["solver_system_counts"])
                maximum_adjustment = max(
                    maximum_adjustment,
                    float(chunk_receipt["maximum_numerical_adjustment_ev_atom"]),
                )
                if chunk_index == 1 or chunk_index % 100 == 0 or chunk_index == len(chunks):
                    print(
                        json.dumps(
                            {
                                "scope": scope,
                                "chunks_complete": chunk_index,
                                "chunks_total": len(chunks),
                                "systems_complete": total_systems,
                                "phases_complete": total_phases,
                                "elapsed_seconds": round(time.monotonic() - started, 1),
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
    finally:
        writer.close()
    require(total_systems == len(group_keys), f"{scope} system denominator drift")
    require(total_phases == len(registry.composition_keys), f"{scope} phase denominator drift")
    os.replace(temporary, target)
    receipt = {
        "schema_version": 1,
        "scope": scope,
        "status": "complete",
        "generated_at": datetime.now(UTC).isoformat(),
        "config_sha256": settings["config_sha256"],
        "registry_path": str(registry_path),
        "registry_sha256": sha256_file(registry_path),
        "path": str(target),
        "sha256": sha256_file(target),
        "systems": total_systems,
        "phases": total_phases,
        "workers": workers,
        "solver_system_counts": dict(sorted(solver_system_counts.items())),
        "maximum_numerical_adjustment_ev_atom": maximum_adjustment,
        "elapsed_seconds": time.monotonic() - started,
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    write_json(receipt_path, receipt)
    return receipt


def _read_framework_settings(config_path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    settings = dict(payload["competitive_phase_hull"])
    settings["config_path"] = str(config_path)
    settings["config_file_sha256"] = sha256_file(config_path)
    settings["config_sha256"] = canonical_sha256(
        {
            "config_file_sha256": settings["config_file_sha256"],
            "engine_sha256": sha256_file(Path(__file__)),
        }
    )
    require(settings["input"]["energy_unit"] in {"ev_atom", "mev_atom"}, "unknown energy unit")
    require(
        settings["input"]["composition_encoding"]
        in {"atomic_numbers", "elements_and_counts", "structure_json", "formula"},
        "unknown composition encoding",
    )
    require(float(settings["hull_contract"]["elemental_terminal_ev_atom"]) == 0.0, "terminal drift")
    return settings


def _verified_input(settings: Mapping[str, Any]) -> Path:
    path = Path(str(settings["input"]["path"]))
    require(path.is_file(), f"missing framework input: {path}")
    expected = str(settings["input"]["sha256"])
    require(
        len(expected) == 64 and sha256_file(path) == expected,
        f"input checksum mismatch: {path}",
    )
    return path


def _normalized_schema(retained: Sequence[tuple[str, pa.DataType]]) -> pa.Schema:
    return pa.schema(
        [
            ("record_id", pa.string()),
            ("formation_energy_ev_atom", pa.float64()),
            ("reference_stratum", pa.string()),
            ("elements_z", pa.list_(pa.int16())),
            ("reduced_counts", pa.list_(pa.int32())),
            ("composition_key", pa.string()),
            ("chemical_system_key", pa.string()),
            ("arity", pa.int8()),
            *retained,
        ]
    )


def _parse_formula(value: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    from pymatgen.core import Composition

    composition = Composition(str(value))
    elements: list[int] = []
    counts: list[int] = []
    reduced = composition.get_reduced_composition_and_factor()[0]
    for element, amount in reduced.items():
        rounded = int(round(float(amount)))
        require(abs(float(amount) - rounded) <= 1.0e-8, f"nonintegral formula: {value}")
        elements.append(int(element.Z))
        counts.append(rounded)
    return normalize_reduced_composition(elements, counts)


def normalize_entries(config_path: Path) -> dict[str, Any]:
    """Normalize a user phase table into the stable framework interchange schema."""

    settings = _read_framework_settings(config_path)
    source = _verified_input(settings)
    output_dir = Path(str(settings["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "normalized-entries.parquet"
    receipt_path = output_dir / "NORMALIZE_COMPLETE.json"
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        require(receipt["config_sha256"] == settings["config_sha256"], "stale normalize receipt")
        require(
            target.is_file() and sha256_file(target) == receipt["sha256"],
            "normalized data drift",
        )
        return receipt

    columns = settings["input"]["columns"]
    record_column = str(columns["record_id"])
    energy_column = str(columns["formation_energy"])
    stratum_column = columns.get("reference_stratum")
    encoding = str(settings["input"]["composition_encoding"])
    required = [record_column, energy_column]
    if stratum_column:
        required.append(str(stratum_column))
    if encoding == "atomic_numbers":
        required.append(str(columns["atomic_numbers"]))
    elif encoding == "elements_and_counts":
        required.extend([str(columns["elements_z"]), str(columns["counts"])])
    elif encoding == "structure_json":
        required.append(str(columns["structure_json"]))
    else:
        required.append(str(columns["formula"]))
    retain_columns = [str(value) for value in settings["input"].get("retain_columns", [])]
    require(record_column not in retain_columns, "record_id cannot also be retained")
    source_file = pq.ParquetFile(source)
    source_schema = source_file.schema_arrow
    for column in [*required, *retain_columns]:
        require(column in source_schema.names, f"missing input column: {column}")
    retained_fields = [(column, source_schema.field(column).type) for column in retain_columns]
    schema = _normalized_schema(retained_fields)
    temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    writer = pq.ParquetWriter(
        temporary, schema, compression="zstd", use_dictionary=True, write_statistics=True
    )
    total = 0
    element_set: set[int] = set()
    system_set: set[str] = set()
    arity_counts: Counter[int] = Counter()
    energy_scale = 1.0 if settings["input"]["energy_unit"] == "ev_atom" else 0.001
    try:
        for batch in source_file.iter_batches(
            batch_size=int(settings["runtime"]["arrow_batch_rows"]),
            columns=list(dict.fromkeys([*required, *retain_columns])),
            use_threads=True,
        ):
            raw = batch.to_pydict()
            output: dict[str, list[Any]] = {field.name: [] for field in schema}
            for index, raw_id in enumerate(raw[record_column]):
                record_id = str(raw_id)
                require(bool(record_id), "empty record ID")
                energy = float(raw[energy_column][index]) * energy_scale
                require(math.isfinite(energy), f"nonfinite formation energy: {record_id}")
                if encoding == "atomic_numbers":
                    elements, reduced = reduce_atomic_numbers(
                        raw[str(columns["atomic_numbers"])][index]
                    )
                elif encoding == "elements_and_counts":
                    elements, reduced = normalize_reduced_composition(
                        raw[str(columns["elements_z"])][index],
                        raw[str(columns["counts"])][index],
                    )
                elif encoding == "structure_json":
                    structure = orjson.loads(raw[str(columns["structure_json"])][index])
                    elements, reduced = reduce_atomic_numbers(structure["atomic_numbers"])
                else:
                    elements, reduced = _parse_formula(raw[str(columns["formula"])][index])
                stratum = str(raw[str(stratum_column)][index]) if stratum_column else "unstratified"
                require(bool(stratum), f"empty reference stratum: {record_id}")
                system = chemical_system_key(elements)
                output["record_id"].append(record_id)
                output["formation_energy_ev_atom"].append(energy)
                output["reference_stratum"].append(stratum)
                output["elements_z"].append(elements)
                output["reduced_counts"].append(reduced)
                output["composition_key"].append(composition_key(elements, reduced))
                output["chemical_system_key"].append(system)
                output["arity"].append(len(elements))
                for column in retain_columns:
                    output[column].append(raw[column][index])
                total += 1
                element_set.update(elements)
                system_set.add(system)
                arity_counts[len(elements)] += 1
            writer.write_table(pa.Table.from_pydict(output, schema=schema))
    finally:
        writer.close()
    require(total > 0, "framework input is empty")
    os.replace(temporary, target)
    normalized = pl.scan_parquet(target)
    unique_ids = int(normalized.select(pl.col("record_id").n_unique()).collect().item())
    require(unique_ids == total, "framework record IDs are not unique")
    receipt = {
        "schema_version": 1,
        "status": "complete",
        "generated_at": datetime.now(UTC).isoformat(),
        "config_sha256": settings["config_sha256"],
        "input_path": str(source),
        "input_sha256": sha256_file(source),
        "path": str(target),
        "sha256": sha256_file(target),
        "rows": total,
        "elements_discovered": len(element_set),
        "elements_z": sorted(element_set),
        "chemical_systems_discovered": len(system_set),
        "arity_counts": {str(key): value for key, value in sorted(arity_counts.items())},
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    write_json(receipt_path, receipt)
    return receipt


def build_registries(config_path: Path) -> dict[str, Any]:
    settings = _read_framework_settings(config_path)
    normalized = normalize_entries(config_path)
    output_dir = Path(str(settings["output_dir"]))
    receipt_path = output_dir / "REGISTRIES_COMPLETE.json"
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        require(receipt["config_sha256"] == settings["config_sha256"], "stale registry receipt")
        return receipt
    base = pl.scan_parquet(normalized["path"])
    shared = [
        "composition_key",
        "chemical_system_key",
        "elements_z",
        "reduced_counts",
        "arity",
    ]
    pooled = (
        base.sort(["composition_key", "formation_energy_ev_atom", "record_id"])
        .unique("composition_key", keep="first", maintain_order=True)
        .select(
            *shared,
            pl.col("record_id").alias("minimum_record_id"),
            pl.col("formation_energy_ev_atom").alias("minimum_formation_ev_atom"),
        )
        .sort(["chemical_system_key", "composition_key"])
        .collect(engine="streaming")
    )
    protocol = (
        base.sort(["reference_stratum", "composition_key", "formation_energy_ev_atom", "record_id"])
        .unique(["reference_stratum", "composition_key"], keep="first", maintain_order=True)
        .select(
            "reference_stratum",
            *shared,
            pl.col("record_id").alias("minimum_record_id"),
            pl.col("formation_energy_ev_atom").alias("minimum_formation_ev_atom"),
        )
        .sort(["reference_stratum", "chemical_system_key", "composition_key"])
        .collect(engine="streaming")
    )
    artifacts: dict[str, Any] = {}
    for scope, frame in (("pooled", pooled), ("protocol", protocol)):
        path = output_dir / f"{scope}-phase-registry.parquet"
        temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
        frame.write_parquet(temporary, compression="zstd", statistics=True)
        os.replace(temporary, path)
        artifacts[scope] = {"path": str(path), "rows": frame.height, "sha256": sha256_file(path)}
    receipt = {
        "schema_version": 1,
        "status": "complete",
        "generated_at": datetime.now(UTC).isoformat(),
        "config_sha256": settings["config_sha256"],
        "artifacts": artifacts,
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    write_json(receipt_path, receipt)
    return receipt


def solve_framework(config_path: Path) -> dict[str, Any]:
    settings = _read_framework_settings(config_path)
    registries = build_registries(config_path)
    output_dir = Path(str(settings["output_dir"]))
    pooled = solve_registry(
        settings,
        Path(registries["artifacts"]["pooled"]["path"]),
        "pooled",
        output_dir / "pooled-phase-hulls.parquet",
    )
    protocol = solve_registry(
        settings,
        Path(registries["artifacts"]["protocol"]["path"]),
        "protocol",
        output_dir / "protocol-phase-hulls.parquet",
    )
    receipt = {
        "schema_version": 1,
        "status": "complete",
        "generated_at": datetime.now(UTC).isoformat(),
        "config_sha256": settings["config_sha256"],
        "pooled": pooled,
        "protocol": protocol,
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    write_json(output_dir / "SOLVE_COMPLETE.json", receipt)
    return receipt


def materialize_framework_results(config_path: Path) -> dict[str, Any]:
    settings = _read_framework_settings(config_path)
    normalized = normalize_entries(config_path)
    solved = solve_framework(config_path)
    output_dir = Path(str(settings["output_dir"]))
    target = output_dir / "structure-hulls.parquet"
    receipt_path = output_dir / "RESULTS_COMPLETE.json"
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        require(receipt["config_sha256"] == settings["config_sha256"], "stale result receipt")
        return receipt
    pooled = pl.scan_parquet(solved["pooled"]["path"]).select(
        "composition_key",
        pl.col("hull_floor_ev_atom").alias("pooled_hull_floor_ev_atom"),
        pl.col("observed_competitor_phase_count").alias("pooled_competitor_count"),
    )
    protocol = pl.scan_parquet(solved["protocol"]["path"]).select(
        "reference_stratum",
        "composition_key",
        pl.col("hull_floor_ev_atom").alias("protocol_hull_floor_ev_atom"),
        pl.col("observed_competitor_phase_count").alias("protocol_competitor_count"),
    )
    stable = float(settings["hull_contract"]["stable_tolerance_ev_atom"])
    results = (
        pl.scan_parquet(normalized["path"])
        .join(pooled, on="composition_key", how="left")
        .join(protocol, on=["reference_stratum", "composition_key"], how="left")
        .with_columns(
            (pl.col("formation_energy_ev_atom") - pl.col("pooled_hull_floor_ev_atom")).alias(
                "pooled_signed_ehull_ev_atom"
            ),
            (pl.col("formation_energy_ev_atom") - pl.col("protocol_hull_floor_ev_atom")).alias(
                "protocol_signed_ehull_ev_atom"
            ),
        )
        .with_columns(
            pl.col("pooled_signed_ehull_ev_atom")
            .clip(lower_bound=0.0)
            .alias("pooled_ehull_ev_atom"),
            pl.col("protocol_signed_ehull_ev_atom")
            .clip(lower_bound=0.0)
            .alias("protocol_ehull_ev_atom"),
        )
        .with_columns(
            (pl.col("pooled_ehull_ev_atom") <= stable).alias("pooled_is_stable"),
            (pl.col("protocol_ehull_ev_atom") <= stable).alias("protocol_is_stable"),
            (pl.col("pooled_ehull_ev_atom") - pl.col("protocol_ehull_ev_atom")).alias(
                "pooled_minus_protocol_ehull_ev_atom"
            ),
        )
        .sort("record_id")
    )
    temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    results.sink_parquet(temporary, compression="zstd", statistics=True, engine="streaming")
    os.replace(temporary, target)
    result_rows = pq.ParquetFile(target).metadata.num_rows
    require(result_rows == int(normalized["rows"]), "result row denominator drift")
    audit = (
        pl.scan_parquet(target)
        .select(
            pl.col("record_id").n_unique().alias("unique_ids"),
            pl.col("pooled_ehull_ev_atom").is_finite().all().alias("finite_pooled"),
            pl.col("protocol_ehull_ev_atom").is_finite().all().alias("finite_protocol"),
            (pl.col("pooled_ehull_ev_atom") >= pl.col("protocol_ehull_ev_atom") - 1.0e-8)
            .all()
            .alias("scope_monotonicity"),
        )
        .collect(engine="streaming")
        .to_dicts()[0]
    )
    require(int(audit["unique_ids"]) == result_rows, "result ID uniqueness failed")
    require(all(bool(audit[key]) for key in audit if key != "unique_ids"), "result audit failed")
    receipt = {
        "schema_version": 1,
        "status": "complete",
        "generated_at": datetime.now(UTC).isoformat(),
        "config_sha256": settings["config_sha256"],
        "path": str(target),
        "sha256": sha256_file(target),
        "rows": result_rows,
        "audit": audit,
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    write_json(receipt_path, receipt)
    return receipt


def screen_results(
    config_path: Path,
    *,
    threshold_ev_atom: float | None = None,
    view: str | None = None,
    strict: bool | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Apply an explicit strict or inclusive hull threshold to framework results."""

    settings = _read_framework_settings(config_path)
    results = materialize_framework_results(config_path)
    screen = settings["screening"]
    threshold = float(
        screen["threshold_ev_atom"] if threshold_ev_atom is None else threshold_ev_atom
    )
    selected_view = str(screen["view"] if view is None else view)
    is_strict = bool(screen["strict_less_than"] if strict is None else strict)
    require(threshold >= 0.0 and math.isfinite(threshold), "invalid hull threshold")
    require(selected_view in {"pooled", "protocol", "consensus"}, "unknown screening view")
    if selected_view == "pooled":
        value = pl.col("pooled_ehull_ev_atom")
    elif selected_view == "protocol":
        value = pl.col("protocol_ehull_ev_atom")
    else:
        value = pl.max_horizontal("pooled_ehull_ev_atom", "protocol_ehull_ev_atom")
    passed = value < threshold if is_strict else value <= threshold
    target = output_path or Path(str(settings["output_dir"])) / "screened-structures.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}")
    (
        pl.scan_parquet(results["path"])
        .with_columns(value.alias("screening_ehull_ev_atom"), passed.alias("passes_hull_screen"))
        .filter(pl.col("passes_hull_screen"))
        .sink_parquet(temporary, compression="zstd", statistics=True, engine="streaming")
    )
    os.replace(temporary, target)
    selected = pq.ParquetFile(target).metadata.num_rows
    receipt = {
        "schema_version": 1,
        "status": "complete",
        "generated_at": datetime.now(UTC).isoformat(),
        "config_sha256": settings["config_sha256"],
        "input_path": results["path"],
        "input_sha256": results["sha256"],
        "view": selected_view,
        "threshold_ev_atom": threshold,
        "comparator": "<" if is_strict else "<=",
        "selected_rows": selected,
        "input_rows": int(results["rows"]),
        "path": str(target),
        "sha256": sha256_file(target),
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    write_json(target.with_suffix(".receipt.json"), receipt)
    return receipt


def run_framework(config_path: Path) -> dict[str, Any]:
    normalized = normalize_entries(config_path)
    registries = build_registries(config_path)
    solved = solve_framework(config_path)
    results = materialize_framework_results(config_path)
    screen = screen_results(config_path)
    settings = _read_framework_settings(config_path)
    manifest = {
        "schema_version": 1,
        "name": str(settings["name"]),
        "status": "complete",
        "generated_at": datetime.now(UTC).isoformat(),
        "config_path": str(config_path),
        "config_sha256": settings["config_sha256"],
        "element_set_is_discovered_from_input": True,
        "synthetic_elemental_terminals": True,
        "normalized": normalized,
        "registries": registries,
        "solved": solved,
        "results": results,
        "screen": screen,
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    write_json(Path(str(settings["output_dir"])) / "manifest.json", manifest)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    subparsers = parser.add_subparsers(dest="command")
    for name in ("normalize", "registries", "solve", "results", "run"):
        subparsers.add_parser(name)
    screen = subparsers.add_parser("screen")
    screen.add_argument("--threshold-ev-atom", type=float)
    screen.add_argument("--view", choices=("pooled", "protocol", "consensus"))
    comparison = screen.add_mutually_exclusive_group()
    comparison.add_argument("--strict", action="store_true", default=None)
    comparison.add_argument("--inclusive", action="store_false", dest="strict")
    screen.add_argument("--output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    command = arguments.command or "run"
    config_path = arguments.config.resolve()
    if command == "normalize":
        result = normalize_entries(config_path)
    elif command == "registries":
        result = build_registries(config_path)
    elif command == "solve":
        result = solve_framework(config_path)
    elif command == "results":
        result = materialize_framework_results(config_path)
    elif command == "screen":
        result = screen_results(
            config_path,
            threshold_ev_atom=arguments.threshold_ev_atom,
            view=arguments.view,
            strict=arguments.strict,
            output_path=arguments.output,
        )
    else:
        result = run_framework(config_path)
    print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
