"""Finite-displacement dynamical-stability screening with a configured ML potential."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atoms_geometry_sha256(atoms: Any) -> str:
    """Hash physical geometry while ignoring mutable pipeline metadata."""

    payload = {
        "numbers": np.asarray(atoms.numbers, dtype=np.int64).tolist(),
        "cell_angstrom": np.round(np.asarray(atoms.cell.array, dtype=float), 12).tolist(),
        "scaled_positions": np.round(
            np.asarray(atoms.get_scaled_positions(wrap=True), dtype=float), 12
        ).tolist(),
        "pbc": np.asarray(atoms.pbc, dtype=bool).tolist(),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _require_sha256(path: Path, expected_sha256: str | None) -> str:
    actual_sha256 = _sha256(path)
    if expected_sha256 and actual_sha256 != expected_sha256:
        raise ValueError(
            f"Checkpoint SHA256 mismatch for {path}: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )
    return actual_sha256


def _load_calculator(*, potential_backend: str, model_path: Path, device: str, seed: int) -> Any:
    """Load the requested ASE calculator without coupling phonons to one MLIP."""
    if potential_backend == "mattersim":
        from mattersim.forcefield import MatterSimCalculator

        return MatterSimCalculator(load_path=str(model_path), device=device)
    if potential_backend in {"equflashv2", "equiformerv3dens"}:
        from topological_materials_inverse_design.potential_benchmark import (
            _calculator_factory,
        )

        return _calculator_factory(
            potential_backend,
            {"checkpoint": str(model_path), "seed": seed},
            device,
        )()
    raise ValueError(f"Unsupported phonon potential backend: {potential_backend}")


@dataclass(frozen=True)
class PhononThresholds:
    stable_min_frequency_thz: float = -0.10
    unstable_min_frequency_thz: float = -0.30


def classify_phonon_stability(min_frequency_thz: float, thresholds: PhononThresholds) -> str:
    """Classify finite-displacement frequencies with a numerical-noise band."""
    if not np.isfinite(min_frequency_thz):
        return "failed"
    if min_frequency_thz >= thresholds.stable_min_frequency_thz:
        return "stable"
    if min_frequency_thz < thresholds.unstable_min_frequency_thz:
        return "unstable"
    return "borderline"


def _raise_if_all_failed(rows: list[dict[str, Any]]) -> None:
    if rows and all(row.get("phonon_class") == "failed" for row in rows):
        errors = sorted({str(row.get("error", "unknown error")) for row in rows})
        raise RuntimeError(f"All phonon candidates failed: {'; '.join(errors[:3])}")


def _phonopy_atoms(atoms: Any) -> Any:
    from phonopy.structure.atoms import PhonopyAtoms

    return PhonopyAtoms(
        symbols=atoms.get_chemical_symbols(),
        cell=atoms.get_cell(),
        scaled_positions=atoms.get_scaled_positions(),
        masses=atoms.get_masses(),
    )


def _relax(atoms: Any, calculator: Any, fmax: float, steps: int) -> tuple[Any, float]:
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE

    relaxed = atoms.copy()
    relaxed.calc = calculator
    filtered = FrechetCellFilter(relaxed)
    optimizer = FIRE(filtered, logfile=None)
    optimizer.run(fmax=fmax, steps=steps)
    forces = relaxed.get_forces()
    max_force = float(np.linalg.norm(forces, axis=1).max())
    return relaxed, max_force


def _stored_max_force(atoms: Any) -> float:
    value = atoms.info.get("max_force_ev_angstrom")
    if value is not None and np.isfinite(float(value)):
        return float(value)
    forces = np.asarray(atoms.arrays.get("forces", []), dtype=float)
    if forces.size:
        return float(np.linalg.norm(forces.reshape(-1, 3), axis=1).max())
    raise ValueError("reuse_relaxed_input requires max_force_ev_angstrom metadata or stored forces")


def _spacegroup_number(atoms: Any, *, symprec: float) -> int:
    """Return a fail-closed space-group number for a phonopy input geometry."""

    import spglib

    dataset = spglib.get_symmetry_dataset(
        (
            np.asarray(atoms.cell.array, dtype=float),
            np.asarray(atoms.get_scaled_positions(wrap=True), dtype=float),
            np.asarray(atoms.numbers, dtype=int),
        ),
        symprec=symprec,
    )
    if dataset is None:
        raise ValueError("space-group detection failed during Niggli retry")
    return int(dataset.number)


def _build_phonopy(
    *,
    relaxed: Any,
    supercell_matrix: list[list[int]],
    primitive_matrix: Any,
    phonopy_symprec: float,
    niggli_retry_lattice_round_decimals: int | None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Build Phonopy, optionally repairing only sub-microangstrom Niggli noise.

    The retry is deliberately opt-in. It preserves fractional coordinates and
    composition, requires the detected space group to remain unchanged, and
    exposes the exact perturbation in the candidate result.
    """

    from phonopy import Phonopy

    kwargs = {
        "supercell_matrix": np.asarray(supercell_matrix, dtype=int),
        "primitive_matrix": primitive_matrix,
        "symprec": phonopy_symprec,
    }
    base_metadata: dict[str, Any] = {
        "niggli_retry_used": False,
        "niggli_retry_lattice_round_decimals": niggli_retry_lattice_round_decimals,
    }
    try:
        return Phonopy(_phonopy_atoms(relaxed), **kwargs), relaxed, base_metadata
    except Exception as exc:
        if (
            "Niggli reduction failed" not in str(exc)
            or niggli_retry_lattice_round_decimals is None
        ):
            raise

    decimals = int(niggli_retry_lattice_round_decimals)
    if not 6 <= decimals <= 12:
        raise ValueError("Niggli retry lattice rounding must be between 6 and 12 decimals")
    original_cell = np.asarray(relaxed.cell.array, dtype=float)
    rounded_cell = np.round(original_cell, decimals=decimals)
    maximum_cell_change = float(np.max(np.abs(rounded_cell - original_cell)))
    # The tiny relative margin covers binary representation of decimal ties.
    allowed_change = 0.500001 * 10.0 ** (-decimals)
    if maximum_cell_change > allowed_change:
        raise ValueError("Niggli retry lattice perturbation exceeds the declared rounding bound")
    if not np.isfinite(np.linalg.det(rounded_cell)) or np.linalg.det(rounded_cell) <= 0.0:
        raise ValueError("Niggli retry produced a non-positive lattice volume")

    conditioned = relaxed.copy()
    original_positions = np.asarray(conditioned.positions, dtype=float).copy()
    conditioned.set_cell(rounded_cell, scale_atoms=True)
    maximum_position_change = float(
        np.max(np.linalg.norm(np.asarray(conditioned.positions) - original_positions, axis=1))
    )
    spacegroup_before = _spacegroup_number(relaxed, symprec=phonopy_symprec)
    spacegroup_after = _spacegroup_number(conditioned, symprec=phonopy_symprec)
    if spacegroup_after != spacegroup_before:
        raise ValueError(
            "Niggli retry changed the detected space group: "
            f"{spacegroup_before} -> {spacegroup_after}"
        )
    phonon = Phonopy(_phonopy_atoms(conditioned), **kwargs)
    return (
        phonon,
        conditioned,
        {
            "niggli_retry_used": True,
            "niggli_retry_lattice_round_decimals": decimals,
            "niggli_retry_max_cell_component_change_angstrom": maximum_cell_change,
            "niggli_retry_max_cartesian_position_change_angstrom": maximum_position_change,
            "niggli_retry_spacegroup_before": spacegroup_before,
            "niggli_retry_spacegroup_after": spacegroup_after,
        },
    )


def _run_one_phonon(
    *,
    atoms: Any,
    calculator: Any,
    candidate_dir: Path,
    supercell_matrix: list[list[int]],
    displacement_angstrom: float,
    mesh: list[int],
    relax_fmax_ev_angstrom: float,
    relax_steps: int,
    primitive_matrix: Any = "auto",
    phonopy_symprec: float = 1e-5,
    mesh_method: str = "phonopy_mesh",
    reuse_relaxed_input: bool = False,
    niggli_retry_lattice_round_decimals: int | None = None,
    preserve_raw_force_constants: bool = False,
    primary_sampling: str | None = None,
) -> dict[str, Any]:
    from ase import Atoms
    from ase.io import write
    candidate_dir.mkdir(parents=True, exist_ok=True)
    if reuse_relaxed_input:
        relaxed = atoms.copy()
        max_force = _stored_max_force(relaxed)
    else:
        relaxed, max_force = _relax(
            atoms,
            calculator,
            fmax=relax_fmax_ev_angstrom,
            steps=relax_steps,
        )
    write(candidate_dir / "relaxed.extxyz", relaxed, format="extxyz")
    phonon, phonopy_input, niggli_metadata = _build_phonopy(
        relaxed=relaxed,
        supercell_matrix=supercell_matrix,
        primitive_matrix=primitive_matrix,
        phonopy_symprec=phonopy_symprec,
        niggli_retry_lattice_round_decimals=niggli_retry_lattice_round_decimals,
    )
    if niggli_metadata["niggli_retry_used"]:
        write(candidate_dir / "phonopy_input.extxyz", phonopy_input, format="extxyz")
    phonon.generate_displacements(distance=displacement_angstrom, is_diagonal=False)
    forcesets = []
    raw_forcesets = []
    for supercell in phonon.supercells_with_displacements:
        displaced = Atoms(
            symbols=supercell.symbols,
            cell=supercell.cell,
            scaled_positions=supercell.scaled_positions,
            pbc=True,
        )
        displaced.calc = calculator
        forces = displaced.get_forces()
        if preserve_raw_force_constants:
            raw_forcesets.append(forces.copy())
        forces -= forces.mean(axis=0, keepdims=True)
        forcesets.append(forces)
    phonon.forces = forcesets
    phonon.produce_force_constants()
    raw_summary = {}
    if preserve_raw_force_constants:
        raw_constants = phonon.force_constants.copy()
        np.save(candidate_dir / 'force_constants_raw.npy', raw_constants)
        np.save(candidate_dir / 'displacement_forces_native.npy', np.asarray(raw_forcesets))
        np.save(candidate_dir / 'displacement_forces_mean_subtracted.npy', np.asarray(forcesets))
        phonon.save(filename=str(candidate_dir / 'phonopy_raw.yaml'), settings={'force_constants': True})
        axes = [np.arange(size, dtype=float) / size for size in mesh]
        raw_points = np.asarray(np.meshgrid(*axes, indexing='ij')).reshape(3, -1).T
        phonon.run_qpoints(raw_points)
        raw_summary['raw_min_frequency_thz'] = float(np.min(phonon.qpoints.frequencies))
    phonon.symmetrize_force_constants()
    if preserve_raw_force_constants:
        raw_summary['ASR_relative_force_constant_change'] = float(
            np.linalg.norm(phonon.force_constants-raw_constants)/max(np.linalg.norm(raw_constants),1e-15))
    if mesh_method == "phonopy_mesh":
        phonon.run_mesh(mesh, with_eigenvectors=False, is_mesh_symmetry=True)
        frequencies = np.asarray(phonon.get_mesh_dict()["frequencies"], dtype=float)
    elif mesh_method == "direct_qpoints":
        axes = [np.arange(size, dtype=float) / size for size in mesh]
        qpoints = np.asarray(np.meshgrid(*axes, indexing="ij")).reshape(3, -1).T
        phonon.run_qpoints(qpoints)
        frequencies = np.asarray(phonon.qpoints.frequencies, dtype=float)
    else:
        raise ValueError(f"Unsupported mesh_method: {mesh_method}")
    min_frequency = float(np.min(frequencies))
    if primary_sampling is not None:
        from .phonon_gamma_policy import POLICY, add_gamma, dump
        if primary_sampling != POLICY or mesh_method != 'phonopy_mesh' or list(mesh) != [12,12,12]:
            raise ValueError('Unknown primary Gamma sampling or mesh')
        gamma = add_gamma(phonon, phonon.get_mesh_dict()['qpoints'], frequencies)
        raw_summary.update(legacy_mesh_min_frequency_thz=min_frequency,
            gamma_min_frequency_thz=gamma['gamma_minimum_frequency_thz'], primary_sampling=POLICY,
            mode_fractions_scope='legacy_mesh_quadrature_unchanged')
        min_frequency = gamma['minimum_frequency_thz']
        dump(candidate_dir/'GAMMA_PRIMARY_NATIVE.json', dict(status='PASS', result=gamma))
    imaginary_fraction = float(np.mean(frequencies < 0.0))
    materially_imaginary_fraction = float(np.mean(frequencies < -0.30))
    phonon.save(
        filename=str(candidate_dir / "phonopy.yaml"),
        settings={"force_constants": True},
    )
    return {
        "min_frequency_thz": min_frequency,
        "imaginary_mode_fraction": imaginary_fraction,
        "materially_imaginary_mode_fraction": materially_imaginary_fraction,
        "num_displacements": len(forcesets),
        "supercell_atoms": len(phonon.supercell),
        "relaxed_max_force_ev_angstrom": max_force,
        "mesh_method": mesh_method,
        "phonopy_symprec": phonopy_symprec,
        "input_geometry_reused": reuse_relaxed_input,
        **raw_summary,
        **niggli_metadata,
    }


def run_phonon_screen(
    *,
    input_structures: Path,
    output_dir: Path,
    model_path: Path,
    potential_backend: str,
    device: str,
    seed: int,
    max_candidates: int | None,
    supercell_matrix: list[list[int]],
    displacement_angstrom: float,
    mesh: list[int],
    relax_fmax_ev_angstrom: float,
    relax_steps: int,
    thresholds: PhononThresholds,
    shard_index: int = 0,
    num_shards: int = 1,
    candidate_ids: set[str] | None = None,
    primitive_matrix: Any = "auto",
    phonopy_symprec: float = 1e-5,
    mesh_method: str = "phonopy_mesh",
    resume_candidate_root: Path | None = None,
    reuse_relaxed_input: bool = False,
    expected_model_sha256: str | None = None,
    niggli_retry_lattice_round_decimals: int | None = None,
) -> dict[str, float | int | str]:
    """Run the finite-displacement screen sequentially with per-candidate outputs."""
    from ase.io import iread, write

    output_dir.mkdir(parents=True, exist_ok=True)
    model_sha256 = _require_sha256(model_path, expected_model_sha256)
    calculator = None
    rows: list[dict[str, Any]] = []
    accepted_atoms: list[Any] = []
    resumed_candidates = 0
    for index, atoms in enumerate(iread(input_structures, index=":")):
        if max_candidates is not None and index >= max_candidates:
            break
        candidate_id = str(atoms.info.get("candidate_id", f"candidate_{index:08d}"))
        if candidate_ids is not None and candidate_id not in candidate_ids:
            continue
        if index % num_shards != shard_index:
            continue
        candidate_dir = output_dir / "candidates" / candidate_id
        local_result = candidate_dir / "result.json"
        inherited_result = (
            resume_candidate_root / candidate_id / "result.json"
            if resume_candidate_root is not None
            else None
        )
        resume_result = (
            local_result
            if local_result.is_file()
            else inherited_result
            if inherited_result is not None and inherited_result.is_file()
            else None
        )
        if resume_result is not None and resume_result.is_file():
            candidate_dir.parent.mkdir(parents=True, exist_ok=True)
            if resume_result != local_result and not candidate_dir.exists():
                candidate_dir.symlink_to(resume_result.parent.resolve(), target_is_directory=True)
            row = json.loads(resume_result.read_text(encoding="utf-8"))
            if str(row.get("candidate_id")) != candidate_id:
                raise ValueError(f"Resume phonon candidate ID mismatch for {candidate_id}")
            geometry_sha256 = atoms_geometry_sha256(atoms)
            if str(row.get("input_geometry_sha256", "")) != geometry_sha256:
                raise ValueError(
                    f"Resume phonon geometry mismatch for {candidate_id}; "
                    "legacy identity-only caches are not accepted"
                )
            row["artifact_dir"] = str(candidate_dir)
            row["resumed"] = True
            resumed_candidates += 1
            rows.append(row)
            atoms.info.update(
                {
                    "source_index": index,
                    "phonon_class": row["phonon_class"],
                    "min_frequency_thz": row["min_frequency_thz"],
                }
            )
            if row["accepted"]:
                accepted_atoms.append(atoms)
            continue
        if calculator is None:
            calculator = _load_calculator(
                potential_backend=potential_backend,
                model_path=model_path,
                device=device,
                seed=seed,
            )
        try:
            result = _run_one_phonon(
                atoms=atoms,
                calculator=calculator,
                candidate_dir=candidate_dir,
                supercell_matrix=supercell_matrix,
                displacement_angstrom=displacement_angstrom,
                mesh=mesh,
                relax_fmax_ev_angstrom=relax_fmax_ev_angstrom,
                relax_steps=relax_steps,
                primitive_matrix=primitive_matrix,
                phonopy_symprec=phonopy_symprec,
                mesh_method=mesh_method,
                reuse_relaxed_input=reuse_relaxed_input,
                niggli_retry_lattice_round_decimals=niggli_retry_lattice_round_decimals,
            )
            classification = classify_phonon_stability(result["min_frequency_thz"], thresholds)
            row = {
                "source_index": index,
                "candidate_id": candidate_id,
                "input_geometry_sha256": atoms_geometry_sha256(atoms),
                "formula": atoms.get_chemical_formula(mode="metal"),
                "potential_backend": potential_backend,
                **result,
                "phonon_class": classification,
                "accepted": classification == "stable",
                "artifact_dir": str(candidate_dir),
                "resumed": False,
            }
        except Exception as exc:
            row = {
                "source_index": index,
                "candidate_id": candidate_id,
                "input_geometry_sha256": atoms_geometry_sha256(atoms),
                "formula": atoms.get_chemical_formula(mode="metal"),
                "potential_backend": potential_backend,
                "min_frequency_thz": float("nan"),
                "imaginary_mode_fraction": float("nan"),
                "materially_imaginary_mode_fraction": float("nan"),
                "num_displacements": 0,
                "supercell_atoms": 0,
                "relaxed_max_force_ev_angstrom": float("nan"),
                "phonon_class": "failed",
                "accepted": False,
                "mesh_method": mesh_method,
                "phonopy_symprec": phonopy_symprec,
                "input_geometry_reused": reuse_relaxed_input,
                "error": str(exc),
                "artifact_dir": str(candidate_dir),
                "resumed": False,
            }
        if candidate_dir.is_dir():
            temporary_result = candidate_dir / ".result.json.tmp"
            temporary_result.write_text(json.dumps(row, indent=2, sort_keys=True), encoding="utf-8")
            temporary_result.replace(candidate_dir / "result.json")
        rows.append(row)
        atoms.info.update(
            {
                "source_index": index,
                "phonon_class": row["phonon_class"],
                "min_frequency_thz": row["min_frequency_thz"],
            }
        )
        if row["accepted"]:
            accepted_atoms.append(atoms)

    fieldnames = sorted({key for row in rows for key in row})
    with (output_dir / "phonon_screen.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    if accepted_atoms:
        write(output_dir / "dynamically_stable.extxyz", accepted_atoms, format="extxyz")
    counts = {
        label: sum(row["phonon_class"] == label for row in rows)
        for label in ("stable", "borderline", "unstable", "failed")
    }
    metrics: dict[str, float | int | str] = {
        "input_structures": len(rows),
        **{f"{label}_structures": count for label, count in counts.items()},
        "stable_rate": counts["stable"] / max(len(rows), 1),
        "shard_index": shard_index,
        "num_shards": num_shards,
        "input_sha256": _sha256(input_structures),
        "potential_backend": potential_backend,
        "potential_path": str(model_path),
        "potential_sha256": model_sha256,
        "expected_potential_sha256": expected_model_sha256,
        "reuse_relaxed_input": reuse_relaxed_input,
        "resumed_candidates": resumed_candidates,
        "resume_candidate_root": str(resume_candidate_root) if resume_candidate_root else None,
        "runtime_assets_loaded": calculator is not None,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    _raise_if_all_failed(rows)
    return metrics


def read_failed_candidate_ids(path: Path) -> set[str]:
    with path.open(encoding="utf-8") as handle:
        return {
            str(row["candidate_id"])
            for row in csv.DictReader(handle)
            if row.get("phonon_class") == "failed"
        }


def main() -> int:
    argparse.ArgumentParser().parse_args()
    if os.environ.get("STABILITY_CPU_AFFINITY"):
        from topological_materials_inverse_design.stability import _configure_worker_runtime

        _configure_worker_runtime()
    config_path = Path(os.environ.get("MATERIALS_CONFIG", "configs/screening/phonon.yaml"))
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    settings = config.get("phonon_screen", {})
    threshold_cfg = settings.get("thresholds", {})
    retry_table = settings.get("retry_failed_table")
    candidate_ids = read_failed_candidate_ids(Path(retry_table)) if retry_table else None
    primitive_matrix = settings.get("primitive_matrix", "auto")
    if isinstance(primitive_matrix, list):
        primitive_matrix = np.asarray(primitive_matrix, dtype=float)
    result_dir = Path(os.environ.get("MATERIALS_RESULT_DIR", "outputs"))
    metrics = run_phonon_screen(
        input_structures=Path(settings["input_structures"]),
        output_dir=result_dir / "phonon_screen",
        model_path=Path(settings["model_path"]),
        potential_backend=str(settings.get("potential_backend", "mattersim")),
        device=str(settings.get("device", "cuda")),
        seed=int(config.get("seed", 42)),
        max_candidates=settings.get("max_candidates"),
        supercell_matrix=settings.get("supercell_matrix", [[2, 0, 0], [0, 2, 0], [0, 0, 2]]),
        displacement_angstrom=float(settings.get("displacement_angstrom", 0.01)),
        mesh=[int(value) for value in settings.get("mesh", [12, 12, 12])],
        relax_fmax_ev_angstrom=float(settings.get("relax_fmax_ev_angstrom", 0.03)),
        relax_steps=int(settings.get("relax_steps", 200)),
        thresholds=PhononThresholds(
            stable_min_frequency_thz=float(threshold_cfg.get("stable_min_frequency_thz", -0.10)),
            unstable_min_frequency_thz=float(
                threshold_cfg.get("unstable_min_frequency_thz", -0.30)
            ),
        ),
        shard_index=int(os.environ.get("SCREEN_SHARD_INDEX", "0")),
        num_shards=int(os.environ.get("SCREEN_NUM_SHARDS", "1")),
        candidate_ids=candidate_ids,
        primitive_matrix=primitive_matrix,
        phonopy_symprec=float(settings.get("phonopy_symprec", 1e-5)),
        mesh_method=str(settings.get("mesh_method", "phonopy_mesh")),
        resume_candidate_root=(
            Path(os.environ["SCREEN_RESUME_CANDIDATES_DIR"])
            if os.environ.get("SCREEN_RESUME_CANDIDATES_DIR")
            else None
        ),
        reuse_relaxed_input=bool(settings.get("reuse_relaxed_input", False)),
        expected_model_sha256=(
            str(settings["model_sha256"]) if settings.get("model_sha256") else None
        ),
        niggli_retry_lattice_round_decimals=(
            int(settings["niggli_retry_lattice_round_decimals"])
            if settings.get("niggli_retry_lattice_round_decimals") is not None
            else None
        ),
    )
    (result_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(metrics, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
