"""Prospective protocol corrections; never mutates frozen v9/v10 campaigns."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from .crystoria_genbench_prototype_audit import compatible_counts, decode, encode

VERSION = 'crystalgenbench-unified-cell-protocol-v11-20261202'
MATCHER = dict(primitive_cell=True, scale=True, attempt_supercell=True,
               supercell_size='num_sites', ltol=.2, stol=.3, angle_tol=5.)
PROFILES = {'strict': dict(MATCHER, ltol=.15, stol=.2, angle_tol=3.),
            'primary': MATCHER, 'loose': dict(MATCHER, ltol=.3, stol=.5, angle_tol=10.)}
COLLISION_A = 1e-10
PRIMITIVE_A = 1e-7


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def material_key(numbers):
    c = Counter(map(int, numbers)); g = math.gcd(*c.values())
    return '|'.join(f'{z}:{c[z]//g}' for z in sorted(c))


def reference_query(row, anonymous=False, after_index=-1):
    """Index pruning is identical for both levels except elemental identity."""
    counts = compatible_counts(row['n'], True)
    field = 'anon' if anonymous else 'formula'
    return ('SELECT idx,record_id,payload FROM ref WHERE '+field+'=? AND n IN ('+
            ','.join('?' for _ in counts)+') AND idx>? ORDER BY idx',
            [row[field], *counts, after_index])


def search_slice(job):
    """Production-compatible, resumable U/N1/N2 training-reference query.

    A scheduling slice has no scientific timeout. A whole-index coverage receipt
    is required even when the query's composition bucket happens to be empty.
    """
    from .crystoria_genbench_prototype_audit import database, cached_structure, dump, read, sha
    row, phase, dbpath, output, reference_sha, coverage, seconds = job[:7]
    profile=job[7] if len(job)>7 else 'primary'
    if phase not in ('n1','n2'): raise ValueError('Unknown novelty level')
    target=Path(output)/row['family']/phase/f"{row['request_index']:05d}.json"
    binding=dict(version=VERSION,geometry_sha256=row['source_sha256'],reference_sha256=reference_sha,
                 source_sha256=sha(__file__),matcher=PROFILES[profile],phase=phase,coverage=coverage)
    old=read(target) if target.exists() else {}
    if old and old['binding']!=binding: raise ValueError('Novelty receipt binding changed')
    if old.get('terminal'): return old
    data=old or dict(raw_request_id=row['raw_request_id'],request_index=row['request_index'],family=row['family'],
        phase=phase,binding=binding,last_index=-1,comparisons=0,errors=[],match=None,terminal=False,search_complete=False)
    if row.get('error'):
        data.update(terminal=True,status='unknown_candidate',errors=[row['error']]);dump(target,data);return data
    query=decode(row['reduced'])
    if len(query)!=row['n'] or material_key(query.atomic_numbers)!=row['formula']:
        raise ValueError('Candidate index metadata changed')
    db=database(dbpath);anonymous=phase=='n2'
    if not old:
        sql,params=reference_query(row,anonymous)
        data['compatible_records']=db.execute('SELECT count(*) FROM ('+sql+')',params).fetchone()[0]
    sql,params=reference_query(row,anonymous,data['last_index']);started=time.monotonic();exhausted=True
    for index,record_id,payload in db.execute(sql,params):
        e=match_evidence(query,cached_structure(payload),anonymous=anonymous,profile=profile)
        data['comparisons']+=1;data['last_index']=index
        if e['match'] is True:
            data.update(match=True,terminal=True,status='positive_training_witness',
                        witness=dict(training_array_index=index,record_id=record_id,**e));exhausted=False;break
        if e['match'] is None:data['errors'].append(dict(index=index,**e))
        if time.monotonic()-started>=seconds:exhausted=False;break
    if exhausted:
        clear=coverage.get('complete') is True and not data['errors'] and data['comparisons']==data['compatible_records']
        data.update(terminal=True,match=False if clear else None,search_complete=clear,
                    status='exhaustive_training_unmatched' if clear else 'unknown_incomplete_reference_or_edge')
    data['updated_unix']=time.time();dump(target,data);return data


def match_evidence(a, b, *, anonymous=False, profile='primary', reduced=True):
    from pymatgen.analysis.structure_matcher import StructureMatcher
    matcher = StructureMatcher(**PROFILES[profile])
    method = matcher.fit_anonymous if anonymous else matcher.fit
    directions, errors = {}, {}
    for name, x, y in [('forward', a, b), ('reverse', b, a)]:
        try:
            directions[name] = bool(method(x, y, skip_structure_reduction=reduced))
        except Exception as exc:
            directions[name] = None; errors[name] = repr(exc)
        if directions[name] is True:
            return dict(match=True, directions=directions, errors=errors, witness_direction=name)
    return dict(match=None if errors else False, directions=directions, errors=errors)


def complete_graph(rows, *, anonymous=False, profile='primary'):
    """Full eligible pair graph for sensitivity and independent acceptance tests.

    Production may skip edges already proven connected, but cannot treat an
    unresolved cross-component edge as a nonmatch. Here every eligible pair is
    archived, allowing arbitrary induced subsets and chain diagnostics.
    """
    rows = sorted(rows, key=lambda r: (r['request_index'], r['raw_request_id']))
    structures = [decode(r['reduced']) for r in rows]
    parent = list(range(len(rows))); edges = []; negatives = []; errors = []
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    field = 'anon' if anonymous else 'formula'
    for i, row in enumerate(rows):
        for j in range(i):
            if row[field] != rows[j][field] or rows[j]['n'] not in compatible_counts(row['n'], True):
                continue
            e = match_evidence(structures[i], structures[j], anonymous=anonymous, profile=profile)
            pair = [rows[j]['raw_request_id'], row['raw_request_id']]
            if e['match'] is True:
                parent[find(i)] = find(j); edges.append(dict(pair=pair, **e))
            elif e['match'] is False:
                negatives.append(pair)
            else:
                errors.append(dict(pair=pair, **e))
    groups = defaultdict(list)
    for i, row in enumerate(rows): groups[find(i)].append(row['raw_request_id'])
    labels = {rid: min(g) for g in groups.values() for rid in g}
    chains = [pair for pair in negatives if labels[pair[0]] == labels[pair[1]]]
    return dict(status='incomplete' if errors else 'complete',
                count=None if errors else len(groups), labels=labels, edges=edges,
                negatives=negatives, errors=errors, chain_nonmatches=chains,
                component_sizes=sorted(map(len, groups.values()), reverse=True),
                profile=profile, anonymous=anonymous, protocol=VERSION)


def validity(structure, allowed, original=None):
    """Numerical validity only; no unvalidated chemistry/packing heuristic."""
    issues = []; n = len(structure)
    if not structure.is_ordered: issues.append('disorder_or_partial_occupancy')
    try: numbers = list(map(int, structure.atomic_numbers))
    except Exception: numbers = []; issues.append('undefined_atomic_species')
    if not 1 <= n <= 48: issues.append('encoded_atom_count_outside_1_48')
    if not set(numbers).issubset(allowed): issues.append('element_outside_pinned76')
    cell = np.asarray(structure.lattice.matrix); x = np.asarray(structure.frac_coords)
    if not np.isfinite(cell).all() or not np.isfinite(x).all(): issues.append('nonfinite_geometry')
    if issues: return dict(status='invalid', reasons=issues)
    if abs(float(np.linalg.det(cell))) <= 1e-12:
        return dict(status='invalid', reasons=['numerically_singular_cell'])
    sv = np.linalg.svd(cell, compute_uv=False)
    cond = float(sv[0]/sv[-1]) if sv[-1] else float('inf')
    # Bound floating-point amplification, not a physical lattice-shape preference.
    if not math.isfinite(cond) or cond*np.finfo(float).eps > 1e-8:
        return dict(status='invalid', reasons=['numerically_singular_cell'])
    from ase.geometry import minkowski_reduce
    reduced, _ = minkowski_reduce(cell)
    self_distance = float(np.linalg.norm(reduced, axis=1).min())
    distances = structure.distance_matrix.copy(); np.fill_diagonal(distances, np.inf)
    minimum = min(self_distance, float(distances.min()))
    if minimum <= COLLISION_A: issues.append('coincident_periodic_sites')
    if original is not None and list(map(int, original.atomic_numbers)) != numbers:
        issues.append('atomic_identity_or_order_changed')
    return dict(status='invalid' if issues else 'valid', reasons=issues,
                minimum_periodic_distance_A=minimum, cell_condition_number=cond,
                volume_per_atom_A3=abs(float(np.linalg.det(cell)))/n,
                right_handed_basis_required=bool(np.linalg.det(cell)<0),
                charge_neutrality_gate=False, geometry_heuristic_gate=False)


def physical_primitive(structure):
    """Reduce only translation-equivalent relaxed cells; verify reconstruction.

    spglib's no_idealize=True preserves the metric. Every site must map back to
    the original cell at 1e-7 Angstrom with its species and multiplicity intact.
    The 0.1-A descriptor tolerance is never used for physical calculations.
    """
    import spglib
    from pymatgen.core import Structure
    from scipy.optimize import linear_sum_assignment
    original = structure.copy()
    cell = np.asarray(original.lattice.matrix)
    numbers = list(map(int, original.atomic_numbers))
    p = spglib.standardize_cell((cell, np.mod(original.frac_coords, 1), numbers),
                               to_primitive=True, no_idealize=True,
                               symprec=PRIMITIVE_A, angle_tolerance=-1.)
    if p is None: raise ValueError('Strict physical primitive reduction failed')
    prim = Structure(p[0], p[2], p[1]).get_reduced_structure('niggli')
    if np.linalg.det(prim.lattice.matrix)<0:
        old = prim
        lattice = old.lattice.matrix[[1, 0, 2]]
        prim = Structure(lattice, old.species, old.cart_coords, coords_are_cartesian=True)
    transform = cell @ np.linalg.inv(prim.lattice.matrix)
    integer = np.rint(transform).astype(int)
    lattice_error = float(np.abs(integer @ prim.lattice.matrix-cell).max())
    multiplicity = int(round(abs(np.linalg.det(integer))))
    if lattice_error>PRIMITIVE_A or multiplicity*len(prim)!=len(original):
        raise ValueError('Primitive integer-cell reconstruction failed')
    rebuilt = prim.copy(); rebuilt.make_supercell(integer)
    if Counter(rebuilt.atomic_numbers)!=Counter(numbers): raise ValueError('Primitive chemistry changed')
    # no_idealize may change origin: align a same-species anchor, then solve
    # a species-preserving one-to-one periodic assignment in the original cell.
    xyz = rebuilt.cart_coords @ np.linalg.inv(cell)
    best = float('inf'); z = np.asarray(rebuilt.atomic_numbers)
    for anchor in np.flatnonzero(z == numbers[0]):
        shift = original.frac_coords[0]-xyz[anchor]
        dist = original.lattice.get_all_distances(original.frac_coords, xyz+shift)
        dist[np.asarray(numbers)[:,None] != z[None,:]] = 1e9
        a,b = linear_sum_assignment(dist); best = min(best, float(dist[a,b].max()))
    if best>PRIMITIVE_A: raise ValueError('Primitive reduction changed periodic atomic geometry')
    return prim, dict(version=VERSION, original_atoms=len(original), primitive_atoms=len(prim),
        multiplicity=multiplicity, integer_supercell_matrix=integer.tolist(),
        lattice_reconstruction_error_A=lattice_error, maximum_site_residual_A=best,
        symprec_A=PRIMITIVE_A, no_idealize=True, geometry=encode(prim))


def publication_gate(identity_rows, prototype_graph, descriptor_status):
    """Missing U/N1/N2 or graph edges invalidate final metrics, not just one row."""
    issues = []
    for row in identity_rows:
        if row.get('unique_component') is None: issues.append('U_incomplete')
        if row.get('n1') is None: issues.append('N1_incomplete')
        if row.get('TD') is True and row.get('n1') is True and row.get('n2') is None:
            issues.append('qualified_N2_incomplete')
    if prototype_graph.get('status')!='complete' or prototype_graph.get('errors'):
        issues.append('prototype_graph_incomplete')
    if descriptor_status!='complete': issues.append('D_incomplete')
    return dict(publishable=not issues, reasons=sorted(set(issues)),
                partial_counts_are_diagnostic_only=bool(issues))


def controlled_rate_gate(manifest):
    required = ['same_cohort_complete','all_stage_receipts','frozen_execution_profile',
                'one_gpu_exclusive','cpu_memory_verified','no_external_interference',
                'protocol_hash_verified','publication_gate_passed']
    missing = [key for key in required if manifest.get(key) is not True]
    if manifest.get('concurrent_model_pipelines', 1)!=1:
        missing.append('serial_formal_pipeline_required')
    return dict(accepted=not missing, reasons=missing,
                efficiency=None if missing else 'eligible_for_measured_active_clock')


def hull_witness(registry, stratum, support, counts, formation_energy):
    """Same frozen LP, retaining each decomposition phase and anchor provenance."""
    from scipy.optimize import linprog
    from .competitive_phase_hull import competitor_indices, embedded_fraction
    support=tuple(map(int,support));phases={}
    indices=competitor_indices(registry,stratum,support)
    if not indices: raise ValueError('No observed compatible reference phase')
    for index in indices:
        key=registry.composition_keys[index];e=float(registry.energies[index])
        if key not in phases or e<phases[key]['energy']:
            phases[key]=dict(composition_key=key,energy=e,kind='observed_EquFlash_MP2020_phase',
                record_id=registry.minimum_record_ids[index],
                composition=embedded_fraction(registry.supports[index],registry.reduced_counts[index],support).tolist())
    for i,z in enumerate(support):
        key=f'{z}:1'
        if key not in phases or phases[key]['energy']>0:
            phases[key]=dict(composition_key=key,energy=0.,kind='frozen_element_energy_anchor',
                record_id=None,composition=np.eye(len(support))[i].tolist())
    rows=[phases[k] for k in sorted(phases)]
    a=np.array([r['composition'] for r in rows]);e=np.array([r['energy'] for r in rows]);target=np.array(counts,float);target/=target.sum()
    result=linprog(e,A_eq=a.T,b_eq=target,bounds=(0,None),method='highs',
        options=dict(primal_feasibility_tolerance=5e-9,dual_feasibility_tolerance=5e-9))
    if not result.success: raise ValueError(result.message)
    residual=max(float(np.abs(a.T@result.x-target).max()),abs(float(result.x.sum())-1))
    if residual>4e-8: raise ValueError('LP mass balance failed')
    floor=float(e@result.x)
    return dict(hull_floor_ev_atom=floor,signed_ehull_ev_atom=float(formation_energy)-floor,
        ehull_ev_atom=max(0.,float(formation_energy)-floor),mass_balance_residual=residual,
        decomposition=[dict(row,weight=float(w)) for row,w in zip(rows,result.x) if w>0],
        observed_reference_count=len(indices),solver_reference_count=len(rows),
        candidate_in_reference=False,protocol=VERSION)
