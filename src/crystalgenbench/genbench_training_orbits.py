"""Wyckoff orbit annotations on every actual training geometry, without relaxation."""
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import warnings

import numpy as np
import spglib

from .crystoria_genbench_protocol_v11 import digest


TOLERANCES = (.01, .1)
ANGLE_DEGREES = 5.


def describe(geometry, tolerance):
    """Original-cell site membership plus conventional multiplicities.

    No idealized coordinates replace the original geometry. A fingerprint is
    only a retrieval hint, never a relaxation path or a novelty verdict.
    """
    cell = np.asarray(geometry['cell'], dtype=float)
    x = np.asarray(geometry['x'], dtype=float)
    z = np.asarray(geometry['z'], dtype=int)
    try:
        if cell.shape != (3, 3) or x.shape != (len(z), 3):
            raise ValueError('Invalid geometry shape')
        if not np.isfinite(cell).all() or not np.isfinite(x).all():
            raise ValueError('Nonfinite geometry')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            d = spglib.get_symmetry_dataset((cell, x, z), symprec=tolerance,
                                            angle_tolerance=ANGLE_DEGREES)
        if d is None:
            return dict(status='unknown', error='spglib_no_dataset', fingerprint=None)
        orbits, species = [], defaultdict(list)
        # Primitive crystallographic orbits avoid spurious orbit splitting from
        # a nonprimitive input cell that lacks some primitive symmetry operations.
        for orbit_id in sorted(set(map(int, d.crystallographic_orbits))):
            sites = np.flatnonzero(d.crystallographic_orbits == orbit_id)
            atomic_numbers = set(map(int, z[sites]))
            letters = {d.wyckoffs[j] for j in sites}
            site_symmetries = {d.site_symmetry_symbols[j] for j in sites}
            if len(atomic_numbers) != 1 or len(letters) != 1 or len(site_symmetries) != 1:
                raise ValueError('Inconsistent species or orbit annotation')
            element = next(iter(atomic_numbers))
            letter = next(iter(letters))
            symmetry = next(iter(site_symmetries))
            prim_sites = set(map(int, d.mapping_to_primitive[sites]))
            std_mask = np.isin(d.std_mapping_to_primitive, list(prim_sites))
            if set(map(int, d.std_types[std_mask])) != {element}:
                raise ValueError('Conventional orbit species mapping differs')
            multiplicity = int(np.count_nonzero(std_mask))
            orbits.append(dict(orbit_id=orbit_id, site_indices=sites.tolist(),
                atomic_number=element, wyckoff_letter=letter, site_symmetry=symmetry,
                input_cell_multiplicity=len(sites), primitive_multiplicity=len(prim_sites),
                conventional_multiplicity=multiplicity))
            species[element].append((multiplicity, letter, symmetry))
        if sum(o['input_cell_multiplicity'] for o in orbits) != len(z):
            raise ValueError('Orbit coverage failed')
        signature = dict(space_group=int(d.number), hall_number=int(d.hall_number),
                         anonymous_species_orbits=sorted(sorted(v) for v in species.values()))
        return dict(status='complete', geometry_sha256=digest(geometry), **signature, international=str(d.international),
            choice=str(d.choice), input_atoms=len(z), conventional_atoms=len(d.std_types),
            transformation_matrix=d.transformation_matrix.tolist(),
            origin_shift=d.origin_shift.tolist(), mapping_to_primitive=d.mapping_to_primitive.tolist(),
            crystallographic_orbits=d.crystallographic_orbits.tolist(),
            equivalent_atoms_input_cell=d.equivalent_atoms.tolist(),
            orbits=orbits, fingerprint=digest(signature),
            symprec_A=tolerance, angle_tolerance_degrees=ANGLE_DEGREES)
    except Exception as exc:
        return dict(status='unknown', error=repr(exc), fingerprint=None)


def annotate(geometry):
    return dict(geometry_sha256=digest(geometry),
                by_tolerance={str(t): describe(geometry, t) for t in TOLERANCES})


def initialize(base):
    global ARRAYS
    base = Path(base)
    ARRAYS = dict(
        offsets=np.memmap(base/'atom_offsets.i64', mode='r', dtype='<i8'),
        numbers=np.memmap(base/'atom_types.i16', mode='r', dtype='<i2'),
        coords=np.memmap(base/'frac_coords.f32', mode='r', dtype='<f4').reshape(-1, 3),
        lattice=np.memmap(base/'lattice_params.f32', mode='r', dtype='<f4').reshape(-1, 6))


def batch(indices):
    from pymatgen.core import Lattice
    result = []
    for idx in indices:
        idx = int(idx)
        lo, hi = map(int, ARRAYS['offsets'][idx:idx+2])
        geometry = dict(cell=Lattice.from_parameters(*ARRAYS['lattice'][idx]).matrix.tolist(),
                        z=ARRAYS['numbers'][lo:hi].astype(int).tolist(),
                        x=ARRAYS['coords'][lo:hi].astype(float).tolist())
        result.append((idx, annotate(geometry)))
    return result


def all_training_orbits(base, indices, workers, chunk_size=512):
    """Bounded ordered CPU work, no descriptors discarded and no GPU imports."""
    batches = iter([indices[i:i+chunk_size] for i in range(0, len(indices), chunk_size)])
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(base,)) as pool:
        pending = deque()
        for _ in range(2*workers):
            item = next(batches, None)
            if item is None:
                break
            pending.append(pool.submit(batch, item))
        while pending:
            yield from pending.popleft().result()
            item = next(batches, None)
            if item is not None:
                pending.append(pool.submit(batch, item))


def orbit_substitution(geometry, annotation, mapping):
    """Global elemental bijection applied consistently to every occupied orbit.

    Distinct orbits of one species cannot receive different target species in
    this protocol. The original indices, cell, coordinates and orbit occupancy
    are retained. This operation never asserts a relaxed endpoint.
    """
    if annotation['status'] != 'complete':
        raise ValueError('Unresolved orbit annotation')
    if annotation['geometry_sha256'] != digest(geometry):
        raise ValueError('Orbit annotation belongs to another geometry')
    numbers = list(map(int, geometry['z']))
    if set(mapping) != set(numbers) or len(set(mapping.values())) != len(mapping):
        raise ValueError('A complete global species bijection is required')
    if any(type(v) is not int or not 1 <= v <= 118 for v in mapping.values()):
        raise ValueError('Invalid target atomic number')
    covered = []
    for orbit in annotation['orbits']:
        for index in orbit['site_indices']:
            if numbers[index] != orbit['atomic_number']:
                raise ValueError('Orbit-to-atom correspondence changed')
            covered.append(index)
    if sorted(covered) != list(range(len(numbers))):
        raise ValueError('Orbit coverage changed')
    result = json.loads(json.dumps(geometry))
    result['z'] = [int(mapping[z]) for z in numbers]
    return result
