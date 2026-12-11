"""One symmetry dataset per relaxed discovery, with explicit primitive audits.

No geometry is idealized or used to replace a physical endpoint.  The second
space-group search on a different basis used by v14 is deliberately not a gate:
spglib's finite-tolerance search need not return the same result in both bases.
Instead, the input dataset supplies the SG and translation mapping together.
"""
from collections import Counter
import numpy as np
import spglib

VERSION = 'crystalgenbench-single-dataset-descriptors-v15-20261203'
SYMPREC = 0.1
ANGLE_TOLERANCE = 5.0
INTEGER_ATOL = 1e-8
NUMERICAL_DISTANCE_ATOL = 1e-8


def audit_dataset(cell, ds):
    """Verify cell index, species, translation orbits and standardized counts."""
    from pymatgen.core import Lattice
    lattice, positions, numbers = cell
    n = len(numbers)
    mapping = np.asarray(ds.mapping_to_primitive, dtype=int)
    if mapping.shape != (n,) or np.any(mapping < 0):
        raise ValueError('Invalid primitive mapping')
    labels, counts = np.unique(mapping, return_counts=True)
    a = len(labels)
    if not a or n % a or not np.all(counts == n // a):
        raise ValueError('Primitive multiplicity inconsistency')
    multiplicity = n // a
    primitive = np.asarray(ds.primitive_lattice, dtype=float)
    transform = np.asarray(lattice) @ np.linalg.inv(primitive)
    integer = np.rint(transform).astype(np.int64)
    residual = float(np.max(np.abs(transform - integer)))
    if residual > INTEGER_ATOL or abs(round(np.linalg.det(integer))) != multiplicity:
        raise ValueError('Noninteger or incorrect primitive cell index')
    ratio = abs(float(np.linalg.det(lattice) / np.linalg.det(primitive)))
    if not np.isclose(ratio, multiplicity, rtol=0, atol=INTEGER_ATOL):
        raise ValueError('Primitive volume inconsistency')
    fractional = np.asarray(positions) @ transform
    metric = Lattice(primitive)
    primitive_species = []
    max_mapping_distance = 0.0
    for label in labels:
        ids = np.flatnonzero(mapping == label)
        species = {int(numbers[i]) for i in ids}
        if len(species) != 1:
            raise ValueError('Primitive mapping merges different elements')
        primitive_species.append(next(iter(species)))
        if len(ids) > 1:
            distance = metric.get_all_distances(fractional[ids[:1]], fractional[ids])
            max_mapping_distance = max(max_mapping_distance, float(np.max(distance)))
    if max_mapping_distance > SYMPREC + NUMERICAL_DISTANCE_ATOL:
        raise ValueError('Primitive translation residual exceeds the fixed symprec')
    if Counter(map(int, numbers)) != Counter({z: k * multiplicity for z, k in Counter(primitive_species).items()}):
        raise ValueError('Primitive composition inconsistency')
    std_types = np.asarray(ds.std_types, dtype=int)
    std_mapping = np.asarray(ds.std_mapping_to_primitive, dtype=int)
    if len(std_mapping) != len(std_types) or len(np.unique(std_mapping)) != a or len(std_types) % a:
        raise ValueError('Standardized primitive count inconsistency')
    std_multiplicity = len(std_types) // a
    if not np.all(np.unique(std_mapping, return_counts=True)[1] == std_multiplicity):
        raise ValueError('Standardized translation multiplicity inconsistency')
    if Counter(map(int, std_types)) != Counter({z: k * std_multiplicity for z, k in Counter(primitive_species).items()}):
        raise ValueError('Standardized primitive composition inconsistency')
    if not 1 <= len(set(numbers)) <= a <= 48:
        raise ValueError('Primitive or component count outside the fixed domain')
    return dict(primitive_atoms=a, primitive_multiplicity=multiplicity,
                integer_input_to_primitive_matrix=integer.tolist(),
                integer_matrix_residual=residual, volume_ratio=ratio,
                maximum_translation_residual_angstrom=max_mapping_distance,
                standardized_primitive_atoms=len(np.unique(std_mapping)),
                physical_geometry_modified=False)


def descriptor(row):
    g = row['geometry']
    result = dict(request_id=row['raw_request_id'], request_index=row['request_index'],
                  material_component_id=row['material_component_id'], TD=True, N1=True,
                  geometry_sha256=row['source_sha256'], element_set=sorted(set(g['z'])),
                  descriptor_status='unknown', protocol=VERSION,
                  symmetry_settings=dict(symprec_angstrom=SYMPREC, angle_tolerance_deg=ANGLE_TOLERANCE),
                  space_group_source='single_dataset_on_original_relaxed_geometry')
    try:
        cell = (np.asarray(g['cell'], dtype=float), np.mod(g['x'], 1), np.asarray(g['z'], dtype=int))
        if cell[0].shape != (3, 3) or cell[1].shape != (len(cell[2]), 3):
            raise ValueError('Invalid geometry dimensions')
        if not all(np.isfinite(x).all() for x in cell) or abs(np.linalg.det(cell[0])) < 1e-10:
            raise ValueError('Invalid nonfinite or singular geometry')
        ds = spglib.get_symmetry_dataset(cell, symprec=SYMPREC, angle_tolerance=ANGLE_TOLERANCE)
        if ds is None:
            raise ValueError('Original relaxed symmetry dataset unavailable')
        proof = audit_dataset(cell, ds)
        result.update(descriptor_status='complete', space_group=int(ds.number),
                      space_group_symbol=str(ds.international), primitive_atoms=proof['primitive_atoms'],
                      primitive_multiplicity=proof['primitive_multiplicity'], element_count=len(set(g['z'])),
                      primitive_audit=proof, descriptor_error=None)
    except Exception as error:
        result.update(descriptor_error=repr(error))
    return result
