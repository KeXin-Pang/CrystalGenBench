"""Explicit Gamma union on unchanged ASR force constants, shared by both benchmarks.

Never delete modes, clip negative frequencies, refit IFCs, or call a calculator.
Legacy raw calculations remain immutable; cache replay writes separate receipts.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np

POLICY = 'shifted_12x12x12_union_exact_Gamma_v1'
THRESHOLD = -0.1


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def union_spectrum(mesh_qpoints, mesh_frequencies, gamma_frequencies):
    """Keep all mesh points and all Gamma branches; Gamma has no DOS weight."""
    q = np.asarray(mesh_qpoints, dtype=float)
    f = np.asarray(mesh_frequencies, dtype=float)
    g = np.asarray(gamma_frequencies, dtype=float).reshape(-1)
    if (q.ndim != 2 or q.shape[1] != 3 or f.ndim != 2 or
            len(q) != len(f) or not len(f) or f.shape[1] != len(g) or not len(g)):
        raise ValueError('Invalid mesh/Gamma shape or branch count')
    if not all(np.isfinite(a).all() for a in (q, f, g)):
        raise ValueError('Missing or nonfinite Gamma/mesh spectrum')
    gamma_rows = np.flatnonzero(np.max(np.abs(q-np.rint(q)), axis=1) < 1e-12)
    if len(gamma_rows) and np.max(np.abs(f[gamma_rows]-g)) > 1e-6:
        raise ValueError('Explicit Gamma disagrees with Gamma already in the mesh')
    mesh_min = float(f.min()); gamma_min = float(g.min())
    minimum = min(mesh_min, gamma_min)
    return dict(policy=POLICY, mesh_minimum_frequency_thz=mesh_min,
        gamma_minimum_frequency_thz=gamma_min, minimum_frequency_thz=minimum,
        min_imaginary_frequency_thz=min(0., minimum),
        model_predicted_stable=bool(minimum > THRESHOLD),
        legacy_mesh_predicted_stable=bool(mesh_min > THRESHOLD),
        gamma_changes_stability=bool((mesh_min > THRESHOLD) != (minimum > THRESHOLD)),
        gamma_already_sampled=bool(len(gamma_rows)), gamma_qpoint=[0., 0., 0.],
        gamma_frequencies_thz=g.tolist(), modes_removed=0, negative_frequencies_clipped=False,
        quadrature_weights_changed=False, finite_sampling_not_continuous_BZ_proof=True)


def add_gamma(phonon, mesh_qpoints, mesh_frequencies):
    """The caller supplies ASR IFCs. Diagnose translations without filtering them."""
    started = time.monotonic()
    if phonon.nac_params is not None:
        raise ValueError('This frozen policy requires the existing no-NAC convention')
    phonon.run_qpoints([[0., 0., 0.]], with_eigenvectors=True)
    f = np.asarray(phonon.qpoints.frequencies)[0]
    ev = np.asarray(phonon.qpoints.eigenvectors)[0]
    answer = union_spectrum(mesh_qpoints, mesh_frequencies, f)
    masses = np.asarray(phonon.primitive.masses)
    t = (np.sqrt(masses)[:, None, None] * np.eye(3)[None, :, :]).reshape(-1, 3)
    t /= np.sqrt(masses.sum())
    weight = np.sum(np.abs(t.conj().T @ ev)**2, axis=0)
    answer.update(gamma_translation_weights=weight.tolist(),
        gamma_translation_weight_sum=float(weight.sum()),
        translation_diagnostic_only=True, new_force_calls=0,
        gamma_diagonalization_seconds=time.monotonic()-started)
    return answer


def dybench_case(case, output, *, prefer_native_gamma=True):
    """Replay the saved mesh before trusting Gamma on the same pinned IFCs."""
    from ase import Atoms
    from .phonon_screen import _build_phonopy
    from .crystoria_genbench_phonon_basis_v14 import internal_delaunay

    case = Path(case); output = Path(output)
    result = json.loads((case/'result.json').read_text())
    if result['status'] != 'completed':
        raise ValueError('Gamma requires completed native phonons')
    paths = [case/'result.json', case/'phonons.npz', case/'PHYSICAL_PRIMITIVE.json']
    pins = {str(p): sha(p) for p in paths}
    pins[str(Path(__file__).resolve())] = sha(__file__)
    if pins[str(case/'phonons.npz')] != result['phonons']['arrays_sha256']:
        raise ValueError('Native IFC checksum mismatch')
    if output.exists():
        cached = json.loads(output.read_text())
        if cached['pins'] != pins or cached['result']['policy'] != POLICY:
            raise ValueError('Gamma cache provenance changed')
        return cached['result']
    started = time.monotonic()
    if prefer_native_gamma:
        # Current DyBench already evaluates source-q points on these very ASR
        # IFCs. Reuse exact Gamma if present; raw/pre-ASR arrays never qualify.
        with np.load(case/'phonons.npz') as saved:
            if 'source_qpoints' in saved and 'source_frequencies_thz' in saved:
                source_q = saved['source_qpoints']; source_f = saved['source_frequencies_thz']
                hit = np.flatnonzero(np.max(np.abs(source_q-np.rint(source_q)), axis=1) < 1e-12)
                if len(hit):
                    if not np.isfinite(source_f).all():raise ValueError('Nonfinite saved ASR source-q spectrum')
                    if abs(float(source_f.min())-result['phonons']['source_minimum_frequency_thz']) > 1e-10:
                        raise ValueError('Native source-q result does not match arrays')
                    if np.max(np.abs(source_f[hit]-source_f[hit[0]])) > 1e-6:
                        raise ValueError('Repeated Gamma entries disagree')
                    f = saved['primary_frequencies_thz']
                    legacy = result['phonons'].get('mesh_minimum_frequency_thz', result['phonons']['minimum_frequency_thz'])
                    if abs(float(f.min())-legacy) > 1e-10:raise ValueError('Native mesh minimum mismatch')
                    value = union_spectrum(saved['primary_qpoints'], f, source_f[hit[0]])
                    value.update(origin='hashed_native_ASR_source_q_exact_Gamma',
                        mesh_replay_max_error_thz=0., replay_seconds=time.monotonic()-started,
                        sample_id=result['sample_id'], model_id=result.get('model_id'),
                        new_force_calls=0, new_relaxations=0, force_constants_modified=False,
                        gamma_diagonalization_seconds=0., gamma_translation_weights=None,
                        translation_diagnostic_only=True)
                    if any(sha(p) != h for p, h in pins.items()):raise ValueError('Native source changed')
                    dump(output, dict(status='PASS', pins=pins, result=value))
                    return value
    geometry = json.loads((case/'PHYSICAL_PRIMITIVE.json').read_text())['geometry']
    atoms = Atoms(numbers=geometry['z'], cell=geometry['cell'], scaled_positions=geometry['x'], pbc=True)
    with np.load(case/'phonons.npz') as saved, internal_delaunay():
        ph, _, _ = _build_phonopy(relaxed=atoms, supercell_matrix=saved['supercell_matrix'].tolist(),
            primitive_matrix='auto', phonopy_symprec=1e-5, niggli_retry_lattice_round_decimals=None)
        if not np.allclose(ph.primitive.cell, saved['primitive_cell'], rtol=0, atol=1e-10):
            raise ValueError('Primitive basis changed')
        if not np.array_equal(ph.primitive.masses, saved['primitive_masses']):
            raise ValueError('Primitive masses changed')
        ph.force_constants = saved['asr_force_constants']
        q = saved['primary_qpoints']; f = saved['primary_frequencies_thz']
        ph.run_qpoints(q)
        error = float(np.max(np.abs(ph.qpoints.frequencies-f)))
        if not np.isfinite(error) or error > 1e-6:
            raise ValueError('Native mesh spectrum replay failed')
        legacy = result['phonons'].get('mesh_minimum_frequency_thz', result['phonons']['minimum_frequency_thz'])
        if abs(float(f.min())-legacy) > 1e-10:
            raise ValueError('Native mesh minimum does not match its arrays')
        value = add_gamma(ph, q, f)
        value.update(mesh_replay_max_error_thz=error, replay_seconds=time.monotonic()-started,
            sample_id=result['sample_id'], model_id=result.get('model_id'),
            new_relaxations=0, force_constants_modified=False, origin='CPU_replay_of_pinned_ASR_IFCs')
    if any(sha(p) != h for p, h in pins.items()):
        raise ValueError('Source changed during Gamma replay')
    dump(output, dict(status='PASS', pins=pins, result=value))
    return value


def generator_yaml(path, expected_minimum, output=None):
    """Versioned derivative of a native generated-structure phonopy.yaml."""
    import phonopy
    from .crystoria_genbench_phonon_basis_v14 import internal_delaunay

    path = Path(path)
    pins = {str(path): sha(path), str(Path(__file__).resolve()): sha(__file__)}
    if output is not None and Path(output).exists():
        cache = json.loads(Path(output).read_text())
        if cache['pins'] != pins or cache['expected_minimum'] != expected_minimum:
            raise ValueError('Generator Gamma cache provenance changed')
        return cache['result']
    started = time.monotonic()
    with internal_delaunay():
        # Loading must not perform a second ASR projection or introduce NAC.
        ph = phonopy.load(path, is_nac=False, symmetrize_fc=False)
        ph.run_mesh([12, 12, 12], is_gamma_center=False, with_eigenvectors=False, is_mesh_symmetry=True)
        mesh = ph.get_mesh_dict()
        error = abs(float(mesh['frequencies'].min())-float(expected_minimum))
        if not np.isfinite(error) or error > 1e-6:
            raise ValueError('Generated-structure native mesh minimum replay failed: '+str(error))
        value = add_gamma(ph, mesh['qpoints'], mesh['frequencies'])
        value.update(mesh_replay_minimum_error_thz=error, replay_seconds=time.monotonic()-started,
                     new_relaxations=0, force_constants_modified=False)
    if any(sha(p) != h for p, h in pins.items()):
        raise ValueError('Generated-structure source changed during replay')
    if output is not None:
        dump(output, dict(status='PASS', pins=pins, expected_minimum=expected_minimum, result=value))
    return value
