"""Uniform direct and reciprocal auxiliary reduction, with all native aliases.

No input geometry, physical force constant, mesh or scientific gate is changed.
This module is independent of the frozen v13 execution currently running.
"""
from contextlib import contextmanager
from pathlib import Path
import time

from .crystoria_genbench_phonon_basis_v13 import basis_receipt, geometry_pin, write_json

POLICY = 'crystalgenbench-phonopy-direct-reciprocal-delaunay-v14'


@contextmanager
def internal_delaunay():
    import phonopy
    import phonopy.structure.cells as cells
    import phonopy.phonon.grid as grid
    import phonopy.structure.brillouin_zone as bz
    import spglib

    modules = [('direct', cells), ('reciprocal_grid', grid), ('reciprocal_bz', bz)]
    originals = [(kind, mod, mod.get_reduced_bases) for kind, mod in modules]
    native = cells.get_reduced_bases
    if any(getattr(fn, '_cgb_internal_delaunay', False) for _, _, fn in originals):
        raise RuntimeError('Nested phonon basis policy installation')
    if any(fn is not native for _, _, fn in originals):
        raise RuntimeError('Native reduction aliases differ before installation')
    evidence = dict(policy=POLICY, phonopy_version=phonopy.__version__,
                    spglib_version=spglib.__version__, calls=[],
                    patched_namespaces=[mod.__name__ for _, mod in modules],
                    input_geometry_modified=False, physical_retry=False)

    def replacement(kind):
        def checked(lattice, method='niggli', tolerance=1e-5):
            if method not in ('niggli', 'delaunay'):
                raise ValueError('Unexpected internal reduction method')
            if float(tolerance) != 1e-5:
                raise ValueError('Phonon internal reduction tolerance changed')
            reduced = native(lattice, method='delaunay', tolerance=tolerance)
            receipt = basis_receipt(lattice, reduced)
            receipt['reconstruction_residual'] = receipt.pop('reconstruction_residual_A')
            receipt['reconstruction_bound'] = receipt.pop('reconstruction_bound_A')
            receipt.update(basis_kind=kind, tolerance=tolerance,
                           coordinate_unit='angstrom' if kind == 'direct' else 'inverse_angstrom')
            evidence['calls'].append(receipt)
            return reduced
        checked._cgb_internal_delaunay = True
        return checked

    try:
        for kind, mod, _ in originals:
            mod.get_reduced_bases = replacement(kind)
        yield evidence
    finally:
        for _, mod, original in originals:
            mod.get_reduced_bases = original


def install_phonon_policy():
    from . import phonon_screen
    native = phonon_screen._run_one_phonon
    if getattr(native, '_cgb_internal_delaunay', False):
        if getattr(native, '_cgb_policy', None) != POLICY:
            raise RuntimeError('Different numerical policy is already installed')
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
            kinds = {c['basis_kind'] for c in evidence['calls']}
            if not {'direct', 'reciprocal_grid'} <= kinds:
                raise RuntimeError('Both direct and reciprocal policy paths must be exercised')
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
    run._cgb_policy = POLICY
    phonon_screen._run_one_phonon = run
