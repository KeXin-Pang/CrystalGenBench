"""Train-only observed geometries for N2; this is not a relaxation closure.

Every training structure and its Wyckoff orbit annotations are retained. No
representative structures replace members. No calculator, optimizer, generated reference, or inferred
relaxation endpoint is admitted by this module.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sqlite3
import time

import numpy as np

from .crystoria_genbench_prototype_audit import (
    anonymous_key, compatible_counts, decode, dump, read, reduce_geometry, sha,
)
from .crystoria_genbench_protocol_v11 import MATCHER, digest
from .genbench_training_orbits import annotate, all_training_orbits, describe


VERSION = 'genbench-all-training-orbit-bank-v1-20261207'


def readonly(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro&immutable=1', uri=True)


def populate_index(source, output, expected_indices, *, progress=None, orbit_records=None):
    """Linear construction without an O(n^2) all-training fuzzy match graph."""
    expected_indices = sorted(map(int, expected_indices))
    if len(expected_indices) != len(set(expected_indices)):
        raise ValueError('Training membership contains repeated indices')
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    db = sqlite3.connect(output)
    db.executescript('''
        CREATE TABLE members (
            idx INTEGER PRIMARY KEY, anon TEXT NOT NULL, n INTEGER NOT NULL,
            orbit_key_001 TEXT, orbit_key_01 TEXT, orbits TEXT NOT NULL);
    ''')
    rows = source.execute('SELECT idx, record_id, anon, n, payload, error FROM ref ORDER BY idx')
    count = 0
    buckets = Counter()
    orbit_status = Counter()
    orbit_records = iter(orbit_records) if orbit_records is not None else None
    for idx, record_id, anon, n, payload, error in rows:
        if count >= len(expected_indices) or idx != expected_indices[count]:
            raise ValueError(f'Train-only membership mismatch at {idx}')
        if error or not record_id or not payload:
            raise ValueError(f'Unprepared training record {idx}: {error}')
        geom = json.loads(payload)
        if n != len(geom['z']) or anon != anonymous_key(geom['z']):
            raise ValueError(f'Inconsistent descriptor at {idx}')
        if orbit_records is not None:
            orbit_idx, orbits = next(orbit_records)
            if orbit_idx != idx:
                raise ValueError('Orbit annotation refers to another training structure')
        else:
            orbits = annotate(geom)
        for tol, info in orbits['by_tolerance'].items():
            orbit_status[tol+'_'+info['status']] += 1
        db.execute('INSERT INTO members VALUES (?,?,?,?,?,?)',
                   (idx, anon, n, orbits['by_tolerance']['0.01']['fingerprint'],
                    orbits['by_tolerance']['0.1']['fingerprint'], json.dumps(orbits, separators=(',', ':'))))
        buckets[anon] += 1
        count += 1
        if count % 20000 == 0:
            db.commit()
            if progress:
                progress(dict(processed=count, total=len(expected_indices), orbit_status=dict(orbit_status)))
    if count != len(expected_indices):
        raise ValueError('Training reference ended before complete membership')
    db.executescript('''
        CREATE INDEX members_query ON members (anon,n,idx);
        CREATE INDEX orbit_query_001 ON members (orbit_key_001,idx);
        CREATE INDEX orbit_query_01 ON members (orbit_key_01,idx);
    ''')
    db.commit()
    if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
        raise ValueError('Index integrity failure')
    db.close()
    return dict(training_members=count, retained_individual_structures=count,
                representatives_selected=0, anonymous_stoichiometry_buckets=len(buckets),
                bucket_counts=dict(sorted(buckets.items())),
                orbit_status=dict(orbit_status),
                fuzzy_prototype_class_count=None,
                negative_rule='every compatible individual training geometry; orbit hints never exclude')


def build(config_path):
    started = time.monotonic()
    config = read(config_path)
    if config['new_relaxations_allowed'] or config['reference_scope'] != 'exact_training_members_only':
        raise ValueError('Offline train-only contract changed')
    prepared = Path(config['prepared'])
    prepared.mkdir(parents=True, exist_ok=True)
    if (prepared / 'COMPLETE.json').exists():
        raise FileExistsError('Already frozen; use its receipt or a new version')
    verified = []
    for pin in config['source_pins']:
        actual = sha(pin['path'])
        if actual != pin['sha256']:
            raise ValueError(f"Changed source {pin['path']}")
        verified.append(pin)
    receipt = read(config['reference']['receipt'])
    if receipt['status'] != 'complete' or receipt['training_records'] != config['reference']['records']:
        raise ValueError('Incomplete source reference')
    if receipt['binding']['membership_sha256'] != config['reference']['membership_sha256']:
        raise ValueError('Training membership receipt mismatch')
    base = Path(config['training_arrays'])
    train = np.fromfile(base / 'indices_train.i64', dtype='<i8')
    if len(train) != config['reference']['records']:
        raise ValueError('Training count mismatch')
    split_audit = {}
    for split in ('validation', 'test'):
        other = np.fromfile(base / f'indices_{split}.i64', dtype='<i8')
        overlap = len(np.intersect1d(train, other))
        split_audit[split] = dict(records=len(other), overlap_with_train=overlap)
        if overlap:
            raise ValueError('Training/held-out overlap')
    partial = prepared / 'BUILDING.sqlite'
    with readonly(config['reference']['path']) as source:
        stats = populate_index(source, partial, train,
                               progress=lambda v: dump(prepared / 'PROGRESS.json', v),
                               orbit_records=all_training_orbits(base, train, config['cpu_workers']))
    if sha(config['reference']['path']) != config['reference']['sha256']:
        raise ValueError('Source changed during index construction')
    final = prepared / 'catalogue.sqlite'
    partial.rename(final)
    summary = dict(version=VERSION, status='complete', **stats,
                   reference=config['reference'], config_path=str(config_path),
                   config_sha256=sha(config_path), index_sha256=sha(final),
                   split_audit=split_audit, source_pins=verified,
                   matcher=MATCHER, construction_active_seconds=time.monotonic()-started,
                   new_relaxations=0, new_gpu_seconds=0, inferred_reachable_endpoints=0,
                   additional_nontraining_endpoints=0,
                   membership_extension=False, same_negative_relation_as_full_training=True,
                   physical_reachability_closure=False, formal_campaign_modified=False,
                   environment=config['environment'], git_commit=config['git_commit'])
    dump(prepared / 'COMPLETE.json', summary)
    return summary


class OfflineBank:
    """Load a pinned reference once; per-model loading/matching costs remain timed."""

    def __init__(self, prepared, *, comparator=None):
        self.prepared = Path(prepared)
        self.receipt = read(self.prepared / 'COMPLETE.json')
        r = self.receipt
        if r['status'] != 'complete' or r['version'] != VERSION:
            raise ValueError('Incomplete or incompatible offline reference')
        for path, wanted in ((r['reference']['path'], r['reference']['sha256']),
                             (self.prepared / 'catalogue.sqlite', r['index_sha256'])):
            if sha(path) != wanted:
                raise ValueError(f'Changed pinned reference: {path}')
        self.source = readonly(r['reference']['path'])
        self.index = readonly(self.prepared / 'catalogue.sqlite')
        actual = self.index.execute('SELECT count(*) FROM members').fetchone()[0]
        if actual != r['training_members'] or actual != r['reference']['records']:
            raise ValueError('Incomplete index membership')
        if comparator is None:
            from .crystoria_genbench_n2_fast import match_evidence
            comparator = lambda a, b: match_evidence(a, b, profile=MATCHER,
                                                     anonymous=True, reduced=True)
        self.compare = comparator

    def close(self):
        self.index.close()
        self.source.close()

    def query(self, geometry, *, n1, output, slice_seconds=30.0):
        """Resumable member-complete CPU query; a scheduling slice is not a cutoff."""
        if n1 is not None and type(n1) is not bool:
            raise ValueError('N1 must be a tri-state verdict')
        if slice_seconds <= 0:
            raise ValueError('Nonpositive slice')
        binding = dict(version=VERSION, geometry_sha256=digest(geometry), n1=n1,
                       index_sha256=self.receipt['index_sha256'], matcher=MATCHER,
                       reference_sha256=self.receipt['reference']['sha256'])
        target = Path(output)
        old = read(target) if target.exists() else None
        if old and old['binding'] != binding:
            raise ValueError('Query binding changed')
        if old and old['terminal']:
            return old
        data = old or dict(binding=binding, comparisons=0, errors=[], active_seconds=0.,
                           match=None, n2_observed=None, terminal=False, search_complete=False,
                           physical_reachability_not_claimed=True)
        started = time.monotonic()
        if n1 is not True:
            data.update(terminal=True, status='not_N1' if n1 is False else 'unknown_N1',
                        n2_observed=False if n1 is False else None)
        else:
            query = reduce_geometry(geometry)
            n = len(query)
            counts = compatible_counts(n, True)
            params = [anonymous_key(query.atomic_numbers), *counts]
            where = 'anon=? AND n IN (' + ','.join('?' for _ in counts) + ')'
            expected = self.index.execute('SELECT count(*) FROM members WHERE '+where, params).fetchone()[0]
            if old and old.get('compatible_members') != expected:
                raise ValueError('Reference query membership changed')
            data['compatible_members'] = expected
            orbit = describe(geometry, .01)
            orbit_key = orbit['fingerprint'] or '__unknown__'
            data['query_orbit_status'] = orbit['status']
            data['same_orbit_signature_members'] = self.index.execute(
                'SELECT count(*) FROM members WHERE '+where+' AND orbit_key_001=?',
                [*params, orbit_key]).fetchone()[0]
            sql = ('SELECT idx FROM members WHERE '+where+
                   ' ORDER BY coalesce(orbit_key_001=?,0) DESC,idx LIMIT -1 OFFSET ?')
            exhausted = True
            for (idx,) in self.index.execute(sql, [*params, orbit_key, data['comparisons']]):
                row = self.source.execute('SELECT record_id,payload FROM ref WHERE idx=?', (idx,)).fetchone()
                if row is None:
                    raise ValueError('Missing source member')
                try:
                    evidence = self.compare(query, decode(json.loads(row[1])))
                    if evidence.get('match') is not True and evidence.get('match') is not False:
                        evidence['match'] = None
                except Exception as exc:
                    evidence = dict(match=None, error=repr(exc))
                data['comparisons'] += 1
                if evidence['match'] is True:
                    data.update(terminal=True, match=True, n2_observed=False,
                                status='observed_training_geometry_witness',
                                witness=dict(idx=idx, record_id=row[0], evidence=evidence))
                    exhausted = False
                    break
                if evidence['match'] is None:
                    data['errors'].append(dict(idx=idx, evidence=evidence))
                if time.monotonic()-started >= slice_seconds:
                    exhausted = False
                    break
            if exhausted:
                clear = not data['errors'] and data['comparisons'] == expected
                data.update(terminal=True, search_complete=clear, match=False if clear else None,
                            n2_observed=True if clear else None,
                            status='observed_reference_unmatched' if clear else 'unknown_comparison')
            elif not data['terminal']:
                data['status'] = 'pending_next_CPU_slice'
        data['active_seconds'] += time.monotonic()-started
        dump(target, data)
        return data
