"""Prototype sensitivity audit; frozen historical cohorts, never a new N2 verdict.

Searches use complete anonymous-stoichiometry buckets and integer site-count
ratios when supercells are enabled. Interrupted searches are not negatives.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import sqlite3
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

BASE = dict(ltol=.2, stol=.3, angle_tol=5, primitive_cell=True,
            scale=True, attempt_supercell=False)
PROFILES = {
    'strict': dict(BASE, ltol=.15, stol=.2, angle_tol=3),
    'baseline': dict(BASE),
    'loose': dict(BASE, ltol=.3, stol=.5, angle_tol=10),
    'supercell': dict(BASE, attempt_supercell=True, supercell_size='num_sites'),
    'loose_supercell': dict(BASE, ltol=.3, stol=.5, angle_tol=10,
                            attempt_supercell=True, supercell_size='num_sites'),
}


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp-' + str(os.getpid()))
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def decode(g):
    from pymatgen.core import Structure
    return Structure(g['cell'], g['z'], g['x'])


def encode(s):
    return dict(cell=s.lattice.matrix.tolist(), z=list(map(int, s.atomic_numbers)),
                x=s.frac_coords.tolist())


def reduce_geometry(g):
    from pymatgen.analysis.structure_matcher import StructureMatcher
    return StructureMatcher._get_reduced_structure(decode(g), primitive_cell=True, niggli=True)


def anonymous_key(numbers):
    counts = Counter(map(int, numbers))
    gcd = math.gcd(*counts.values())
    return '|'.join(map(str, sorted(n // gcd for n in counts.values())))


def compatible_counts(n, supercell):
    if not 1 <= n <= 48:
        raise ValueError('Query outside frozen 1..48 atom domain')
    return [j for j in range(1, 49) if (n % j == 0 or j % n == 0)] if supercell else [n]


def select_classes(labels, prepared, count, seed, family):
    """Uniform class sample by seed-keyed SHA256; independent of match outcomes."""
    groups = defaultdict(list)
    for rid, label in labels.items():
        groups[label].append(rid)
    ordered = sorted(groups, key=lambda label: hashlib.sha256(
        f'{seed}|{family}|innovation|{label}'.encode()).hexdigest())[:count]
    return [(label, min(groups[label], key=lambda r: (prepared[r]['request_index'], r)))
            for label in ordered]


def pair_job(job):
    """Every actual qualified N1 representative is compared to its own input."""
    from pymatgen.analysis.structure_matcher import StructureMatcher
    root, row = job
    target = Path(root)/'pairs'/row['family']/f"{row['request_index']:05d}.json"
    binding = dict(input_sha256=row['input_sha256'], final_sha256=row['source_sha256'],
                   protocol_sha256=sha(Path(root)/'PROTOCOL.json'))
    if target.exists():
        old = read(target)
        if old['binding'] != binding:
            raise ValueError('Pair receipt drift')
        return old
    result = dict(family=row['family'], request_index=row['request_index'],
                  request_id=row['raw_request_id'], binding=binding, matches={}, errors={})
    try:
        first, last = reduce_geometry(row['initial']), reduce_geometry(row['geometry'])
        if Counter(row['initial']['z']) != Counter(row['geometry']['z']):
            raise ValueError('Generation and relaxation changed composition or atom count')
        result.update(initial_reduced_atoms=len(first), final_reduced_atoms=len(last))
        for name, profile in PROFILES.items():
            try:
                matcher = StructureMatcher(**profile)
                result['matches'][name] = bool(matcher.fit_anonymous(
                    first, last, skip_structure_reduction=True))
            except Exception as error:
                result['matches'][name] = None
                result['errors'][name] = repr(error)
        result['species_aware_baseline'] = bool(StructureMatcher(**BASE).fit(
            first, last, skip_structure_reduction=True))
    except Exception as error:
        result['errors']['preparation'] = repr(error)
    result['status'] = 'complete' if not result['errors'] else 'unresolved'
    dump(target, result)
    return result


_DB = {}


def database(path):
    key = (os.getpid(), path)
    if key not in _DB:
        _DB[key] = sqlite3.connect('file:' + path + '?mode=ro&immutable=1', uri=True)
    return _DB[key]


@lru_cache(maxsize=1024)
def cached_structure(payload):
    return decode(json.loads(payload))


def search_slice(job):
    """A durable exhaustive query slice; errors retain an unknown verdict."""
    from pymatgen.analysis.structure_matcher import StructureMatcher
    root, row, phase, profile_name, seconds = job
    root = Path(root)
    config = read(root/'PROTOCOL.json')
    target = root/'searches'/row['family']/f"{row['request_index']:05d}"/(phase+'-'+profile_name+'.json')
    binding = dict(protocol_sha256=sha(root/'PROTOCOL.json'),
                   input_sha256=row['input_sha256'] if phase == 'initial' else row['source_sha256'])
    data = read(target) if target.exists() else dict(
        family=row['family'], request_id=row['raw_request_id'], request_index=row['request_index'],
        phase=phase, profile=profile_name, binding=binding, last_index=-1,
        comparisons=0, match=None, terminal=False, errors=[], witness=None, elapsed_seconds=0.)
    if data['binding'] != binding:
        raise ValueError('Search receipt drift')
    if data['terminal']:
        return data
    try:
        query = reduce_geometry(row['initial']) if phase == 'initial' else decode(row['reduced'])
        key = anonymous_key(query.atomic_numbers)
        sizes = compatible_counts(len(query), PROFILES[profile_name]['attempt_supercell'])
    except Exception as error:
        data.update(terminal=True, status='unknown_query', errors=[repr(error)])
        dump(target, data)
        return data
    db = database(config['reference_database']['path'])
    placeholders = ','.join('?' for _ in sizes)
    condition = f'anon=? AND n IN ({placeholders})'
    if 'compatible_records' not in data:
        data['compatible_records'] = db.execute('SELECT count(*) FROM ref WHERE '+condition,
                                                [key, *sizes]).fetchone()[0]
        data['reference_errors'] = db.execute('SELECT count(*) FROM ref WHERE anon=? AND error IS NOT NULL',
                                              [key]).fetchone()[0]
        data['compatible_site_counts'] = sizes
    matcher = StructureMatcher(**PROFILES[profile_name])
    start = time.monotonic()
    # A stored positive witness is only a proposed comparison. Re-run the
    # actual new-profile match; never inherit its verdict or infer transitivity.
    if 'witness_probe_done' not in data and row.get('final_search_receipt'):
        receipt = row['final_search_receipt']
        if sha(receipt['path']) != receipt['sha256']:
            raise ValueError('Historical witness receipt drift')
        old = read(receipt['path'])
        witness = old.get('witness')
        if witness:
            idx = witness['training_array_index']
            record = db.execute('SELECT record_id,payload,n FROM ref WHERE idx=?', (idx,)).fetchone()
            if record and record[2] in sizes:
                try:
                    if matcher.fit_anonymous(query,cached_structure(record[1]),skip_structure_reduction=True):
                        data.update(match=True,terminal=True,status='revalidated_positive_training_witness',
                            witness=dict(training_array_index=idx,record_id=record[0],
                                payload_sha256=hashlib.sha256(record[1].encode()).hexdigest()),
                            positive_witness_probes=1)
                        data['elapsed_seconds'] += time.monotonic()-start
                        dump(target,data)
                        return data
                except Exception as error:
                    data['witness_probe_error'] = repr(error)
        data['witness_probe_done'] = True
    exhausted = True
    for idx, rid, payload in db.execute('SELECT idx,record_id,payload FROM ref WHERE '+condition+
                                       ' AND idx>? ORDER BY idx', [key, *sizes, data['last_index']]):
        try:
            matched = matcher.fit_anonymous(query, cached_structure(payload), skip_structure_reduction=True)
        except Exception as error:
            matched = False
            data['errors'].append(dict(index=idx, error=repr(error)))
        data['comparisons'] += 1
        data['last_index'] = idx
        if matched:
            data.update(match=True, terminal=True, status='positive_training_witness',
                        witness=dict(training_array_index=idx, record_id=rid,
                                     payload_sha256=hashlib.sha256(payload.encode()).hexdigest()))
            exhausted = False
            break
        if time.monotonic()-start >= seconds:
            exhausted = False
            break
    if exhausted:
        if data['comparisons'] != data['compatible_records']:
            raise ValueError('Incomplete anonymous bucket coverage')
        clear = not data['errors'] and data['reference_errors'] == 0
        data.update(terminal=True, match=False if clear else None,
                    status='exhaustive_negative' if clear else 'unknown_reference_or_comparison_error')
    data['elapsed_seconds'] += time.monotonic()-start
    data['updated_unix'] = time.time()
    dump(target, data)
    return data


def partition_job(job):
    """Recluster the sampled distinct new classes without inheriting old edges."""
    from pymatgen.analysis.structure_matcher import StructureMatcher
    root, family, rows, profile_name = job
    target = Path(root)/'sample-partitions'/family/(profile_name+'.json')
    matcher = StructureMatcher(**PROFILES[profile_name])
    parent = list(range(len(rows)))
    structures = [decode(r['reduced']) for r in rows]
    edges, errors = [], []
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, row in enumerate(rows):
        for j in range(i):
            other = rows[j]
            if row['anon'] != other['anon'] or other['n'] not in compatible_counts(row['n'], matcher._supercell):
                continue
            if find(i) == find(j):
                continue
            try:
                if matcher.fit_anonymous(structures[i], structures[j], skip_structure_reduction=True):
                    parent[find(i)] = find(j)
                    edges.append([row['raw_request_id'], other['raw_request_id']])
            except Exception as error:
                errors.append(dict(a=i, b=j, error=repr(error)))
    result = dict(family=family, profile=profile_name, sampled_classes=len(rows),
                  remaining_components=len({find(i) for i in range(len(rows))}) if not errors else None,
                  edges=edges, errors=errors, full_model_P_recomputed=False)
    dump(target, result)
    return result
