"""Geometry-preserving Delaunay basis for Phonopy's internal image search.

This is the uniform primary algorithm, not a failed-candidate retry. The
unit/primitive/supercell geometry, displacement, force constants and q mesh
are untouched. Only the auxiliary basis used to enumerate periodic images
is replaced by the existing spglib Delaunay implementation.
"""
from contextlib import contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
import time

import numpy as np

POLICY = 'crystalgenbench-phonopy-internal-delaunay-v13'


def basis_receipt(lattice, reduced):
    original = np.asarray(lattice, dtype=np.float64)
    result = np.asarray(reduced, dtype=np.float64)
    if original.shape != (3, 3) or result.shape != (3, 3):
        raise ValueError('Reduction must preserve a three-dimensional lattice')
    if not np.isfinite(original).all() or not np.isfinite(result).all():
        raise ValueError('Nonfinite lattice in internal basis reduction')
    transform_float = result @ np.linalg.inv(original)
    transform = np.rint(transform_float).astype(np.int64)
    error = float(np.max(np.abs(transform_float - transform)))
    determinant = float(np.linalg.det(transform))
    residual = float(np.max(np.abs(result - transform @ original)))
    bound = 256 * np.finfo(np.float64).eps * max(1., float(np.abs(original).max())) * max(1., float(np.abs(transform).sum()))
    if error >= 1e-8 or abs(abs(determinant) - 1.) > 1e-12 or residual > bound:
        raise ValueError('Internal reduction is not a verified unimodular basis change')
    return dict(integer_transform=transform.tolist(), determinant=round(determinant),
                integer_residual=error, reconstruction_residual_A=residual,
                reconstruction_bound_A=bound,
                input_lattice_sha256=hashlib.sha256(original.tobytes()).hexdigest())


@contextmanager
def internal_delaunay():
    import phonopy
    import phonopy.structure.cells as cells
    import spglib
    original = cells.get_reduced_bases
    if getattr(original, '_cgb_internal_delaunay', False):
        raise RuntimeError('Nested phonon basis policy installation')
    evidence = dict(policy=POLICY, phonopy_version=phonopy.__version__,
                    spglib_version=spglib.__version__, calls=[],
                    input_geometry_modified=False, physical_retry=False)
    def checked(lattice, method='niggli', tolerance=1e-5):
        if method not in ('niggli', 'delaunay'):
            raise ValueError('Unexpected internal reduction method')
        if float(tolerance) != 1e-5:
            raise ValueError('Phonon internal reduction tolerance changed')
        reduced = original(lattice, method='delaunay', tolerance=tolerance)
        evidence['calls'].append(dict(basis_receipt(lattice, reduced), tolerance=tolerance))
        return reduced
    checked._cgb_internal_delaunay = True
    cells.get_reduced_bases = checked
    try:
        yield evidence
    finally:
        cells.get_reduced_bases = original


def geometry_pin(atoms):
    digest = hashlib.sha256()
    for arr in [atoms.numbers, atoms.cell.array, atoms.positions, atoms.pbc]:
        digest.update(np.ascontiguousarray(arr).tobytes())
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp-' + str(os.getpid()))
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2) + '\n')
    tmp.replace(path)


def install_phonon_policy():
    from . import phonon_screen
    native = phonon_screen._run_one_phonon
    if getattr(native, '_cgb_internal_delaunay', False):
        return
    def run(**kwargs):
        if kwargs.get('niggli_retry_lattice_round_decimals') is not None:
            raise ValueError('No geometry rounding/recovery is allowed')
        if kwargs.get('reuse_relaxed_input') is not True:
            raise ValueError('Phonons must use the accepted relaxed endpoint')
        atoms = kwargs['atoms']; before = geometry_pin(atoms)
        directory = Path(kwargs['candidate_dir']); started = time.monotonic()
        try:
            with internal_delaunay() as evidence:
                result = native(**kwargs)
            if geometry_pin(atoms) != before:
                raise RuntimeError('Phonon computation mutated the admitted input')
            if not evidence['calls']:
                raise RuntimeError('Internal basis policy was not exercised')
            evidence.update(status='PASS', geometry_sha256=before,
                            elapsed_seconds=time.monotonic()-started)
            write_json(directory/'NUMERICAL_POLICY.json', evidence)
            return result
        except BaseException as exc:
            write_json(directory/'NUMERICAL_ERROR.json', dict(status='unresolved',
                policy=POLICY, error_type=type(exc).__name__, error=str(exc),
                geometry_sha256=before, input_unchanged=geometry_pin(atoms)==before,
                elapsed_seconds=time.monotonic()-started, physical_failure=False,
                automatic_retry=False))
            raise
    run._cgb_internal_delaunay = True
    phonon_screen._run_one_phonon = run

