"""Complete the Gamma-amended cohort without new generation or relaxation.

One model per timed stage. All inputs are pinned; CPU scheduling slices are
never novelty cutoffs. This module does not assert relaxation reachability.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .crystoria_genbench_prototype_audit import (
    anonymous_key, cached_structure, compatible_counts, decode, dump, read, sha,
)
from .crystoria_genbench_protocol_v11 import MATCHER, PROFILES, digest

VERSION = 'genbench-local-completion-v2-20261208'
NAMES = dict(cdvae='CDVAE', diffcsp='DiffCSP', mattergen='MatterGen', flowmm='FlowMM',
             crystalflow='CrystalFlow', omatg='OMatG', crystaldit='CrystalDiT',
             crystalite='Crystalite', crystalformer='CrystalFormer', symmbfn='SymmBFN',
             crystallm='CrystaLLM', symmcd='SymmCD')
_DB = None
_RECEIPT = None
_PROFILE = None
_OUTPUT = None


def pin(path):
    return dict(path=str(path), sha256=sha(path))


def qualified_requests(rows):
    """Every eligible member is queried; N2 is not copied across a U component."""
    selected = [r for r in rows if r.get('TD') is True and r.get('n1') is True]
    for r in selected:
        if not r.get('relaxation_converged') or r['hull'] > .1 or r['frequency'] <= -.1:
            raise ValueError('Qualification evidence disagrees with flags')
        if not r.get('unique_component') or r.get('error'):
            raise ValueError('Eligible member has unresolved identity or geometry')
    return sorted(selected, key=lambda r: (r['request_index'], r['raw_request_id']))


def select_n2(rows, verdicts):
    by_component = {}
    unknown = []
    for r in qualified_requests(rows):
        v = verdicts.get(r['raw_request_id'])
        if v is None or v.get('n2_observed') is None:
            unknown.append(r['raw_request_id'])
        elif v['n2_observed'] is True:
            by_component.setdefault(r['unique_component'], dict(r,
                material_component_id=r['unique_component'], N1=True, N2=True))
    return list(by_component.values()), unknown


def verify_sources(c):
    for p in c['pins']:
        if sha(p['path']) != p['sha256']:
            raise ValueError('Source changed: '+p['path'])


def _initializer(bank, profile, output):
    global _DB, _RECEIPT, _PROFILE, _OUTPUT
    from .genbench_offline_prototype_bank import readonly
    _RECEIPT = read(Path(bank)/'COMPLETE.json')
    _DB = readonly(Path(bank)/'catalogue.sqlite')
    # Explicit read-only URI for the attached training database as well.
    uri = Path(_RECEIPT['reference']['path']).resolve().as_uri()+'?mode=ro&immutable=1'
    _DB.execute('ATTACH DATABASE ? AS training', (uri,))
    _PROFILE, _OUTPUT = profile, Path(output)


@lru_cache(maxsize=4096)
def orbit_population(column, key):
    if column not in ('orbit_key_001', 'orbit_key_01'):
        raise ValueError('Invalid orbit index')
    if key is None:
        return None
    count, witness = _DB.execute(
        f'SELECT count(*),min(idx) FROM members WHERE {column}=?', (key,)).fetchone()
    return dict(count=count, first_training_index=witness)


def query_slice(row, seconds=25.):
    """Exact full-training negative, with orbit ordering and a durable cursor."""
    from .genbench_training_orbits import describe
    from .crystoria_genbench_n2_fast import match_evidence
    path = _OUTPUT/f"{row['request_index']:05d}.json"
    binding = dict(version=VERSION, geometry_sha256=digest(row['geometry']),
        request_id=row['raw_request_id'], reference_sha256=_RECEIPT['reference']['sha256'],
        orbit_index_sha256=_RECEIPT['index_sha256'], matcher=PROFILES[_PROFILE],
        profile=_PROFILE, all_training_members=True)
    d = read(path) if path.exists() else dict(binding=binding, comparisons=0,
        errors=[], active_seconds=0., terminal=False, n2_observed=None, match=None,
        search_complete=False, physical_reachability_claimed=False)
    if d['binding'] != binding:
        raise ValueError('N2 resume binding changed')
    if d['terminal']:
        return d
    started = time.monotonic()
    query = decode(row['reduced'])
    if len(query) != row['n'] or anonymous_key(query.atomic_numbers) != row['anon']:
        raise ValueError('Prepared geometry does not match its lookup key')
    if 'orbit_support' not in d:
        d['orbit_support'] = {}
        for tol, col in ((.01, 'orbit_key_001'), (.1, 'orbit_key_01')):
            info = describe(row['geometry'], tol)
            d['orbit_support'][str(tol)] = dict(status=info['status'],
                fingerprint=info['fingerprint'],
                training=orbit_population(col, info['fingerprint']))
    key = d['orbit_support']['0.01']['fingerprint'] or '__unknown__'
    counts = compatible_counts(len(query), True)
    where = 'm.anon=? AND m.n IN ('+','.join('?' for _ in counts)+')'
    params = [row['anon'], *counts]
    expected = _DB.execute('SELECT count(*) FROM members m WHERE '+where, params).fetchone()[0]
    if 'compatible_members' in d and expected != d['compatible_members']:
        raise ValueError('Reference cardinality changed')
    d['compatible_members'] = expected
    sql = ('SELECT m.idx,r.record_id,r.payload FROM members m JOIN training.ref r ON r.idx=m.idx '
           'WHERE '+where+' ORDER BY coalesce(m.orbit_key_001=?,0) DESC,m.idx LIMIT -1 OFFSET ?')
    exhausted = True
    for idx, record_id, payload in _DB.execute(sql, [*params, key, d['comparisons']]):
        try:
            e = match_evidence(query, cached_structure(payload), profile=PROFILES[_PROFILE],
                               anonymous=True, reduced=True)
        except Exception as exc:
            e = dict(match=None, error=repr(exc))
        d['comparisons'] += 1
        if e['match'] is True:
            d.update(terminal=True, match=True, n2_observed=False,
                status='training_geometry_witness', witness=dict(idx=idx, record_id=record_id, evidence=e))
            exhausted = False
            break
        if e['match'] is not False:
            d['errors'].append(dict(idx=idx, evidence=e))
        if time.monotonic()-started >= seconds:
            exhausted = False
            break
    if exhausted:
        complete = d['comparisons'] == expected and not d['errors']
        d.update(terminal=True, search_complete=complete, match=False if complete else None,
                 n2_observed=True if complete else None,
                 status='training_geometry_unmatched' if complete else 'unresolved')
    elif not d['terminal']:
        d['status'] = 'pending_CPU_slice'
    d['active_seconds'] += time.monotonic()-started
    dump(path, d)
    return d


def reference_ranges(start, stop, size=512):
    if not 0 <= start <= stop or size < 1:
        raise ValueError('Invalid compatible-reference interval')
    return [(i,min(i+size,stop)) for i in range(start,stop,size)]


def reference_range(task):
    """Independent exact part of a long negative search, with a bound receipt."""
    from .crystoria_genbench_n2_fast import match_evidence
    row, binding, key, lo, hi = task
    path=_OUTPUT/f"{row['request_index']:05d}.json"
    current=read(path)
    if current['binding'] != binding:
        raise ValueError('Range binding changed')
    if current['terminal'] and current['n2_observed'] is False:
        return dict(lo=lo,hi=hi,skipped_positive=True,comparisons=0,errors=[],seconds=0.)
    started=time.monotonic();query=decode(row['reduced'])
    counts=compatible_counts(len(query),True)
    where='m.anon=? AND m.n IN ('+','.join('?' for _ in counts)+')'
    sql=('SELECT m.idx,r.record_id,r.payload FROM members m JOIN training.ref r ON r.idx=m.idx '
         'WHERE '+where+' ORDER BY coalesce(m.orbit_key_001=?,0) DESC,m.idx LIMIT ? OFFSET ?')
    compared=0;errors=[];witness=None
    for idx,record_id,payload in _DB.execute(sql,[row['anon'],*counts,key,hi-lo,lo]):
        try:
            evidence=match_evidence(query,cached_structure(payload),profile=PROFILES[_PROFILE],anonymous=True,reduced=True)
        except Exception as exc:
            evidence=dict(match=None,error=repr(exc))
        compared+=1
        if evidence['match'] is True:
            witness=dict(idx=idx,record_id=record_id,evidence=evidence);break
        if evidence['match'] is not False:errors.append(dict(idx=idx,evidence=evidence))
    result=dict(binding=binding,lo=lo,hi=hi,comparisons=compared,errors=errors,
                witness=witness,seconds=time.monotonic()-started,skipped_positive=False)
    dump(_OUTPUT/'ranges'/f"{row['request_index']:05d}"/f'{lo:08d}-{hi:08d}.json',result)
    return result


def merge_reference_ranges(base, parts):
    """Only contiguous, complete interval coverage can establish a negative."""
    result=dict(base);result['errors']=list(base['errors'])
    result['active_seconds']+=sum(p['seconds'] for p in parts)
    result['parallel_reference_ranges']=len(parts)
    result['comparisons']+=sum(p['comparisons'] for p in parts)
    for p in parts:
        if p.get('witness'):
            result.update(terminal=True,n2_observed=False,match=True,status='training_geometry_witness',witness=p['witness'])
            return result
    cursor=base['comparisons']
    for p in sorted(parts,key=lambda x:x['lo']):
        if (p['lo']!=cursor or p['hi']<=p['lo'] or p['comparisons']!=p['hi']-p['lo']
                or p.get('skipped_positive')):
            raise ValueError('Reference ranges have a gap, overlap, or incomplete interval')
        cursor=p['hi'];result['errors'].extend(p['errors'])
    if cursor!=base['compatible_members'] or result['comparisons']!=cursor:
        raise ValueError('Reference ranges do not cover the entire compatible set')
    complete=not result['errors']
    result.update(terminal=True,search_complete=complete,n2_observed=True if complete else None,
                  match=False if complete else None,status='training_geometry_unmatched' if complete else 'unresolved')
    return result


def parallel_tail(pool, rows, target):
    """Use all CPU workers even when few expensive query structures remain."""
    states={r['raw_request_id']:read(target/f"{r['request_index']:05d}.json") for r in rows}
    jobs={};parts=defaultdict(list)
    for row in rows:
        d=states[row['raw_request_id']];key=d['orbit_support']['0.01']['fingerprint'] or '__unknown__'
        for lo,hi in reference_ranges(d['comparisons'],d['compatible_members']):
            jobs[pool.submit(reference_range,(row,d['binding'],key,lo,hi))]=row
    for future in as_completed(jobs):
        row=jobs[future];part=future.result();rid=row['raw_request_id'];parts[rid].append(part)
        if part.get('witness'):
            # Positive existence is complete evidence; queued siblings may skip work.
            early=merge_reference_ranges(states[rid],[part]);dump(target/f"{row['request_index']:05d}.json",early)
    for row in rows:
        rid=row['raw_request_id'];d=merge_reference_ranges(states[rid],parts[rid])
        dump(target/f"{row['request_index']:05d}.json",d)


def graph_chunk(task):
    """All compatible within-model pairs; retain exact positive edges and errors."""
    from .crystoria_genbench_n2_fast import match_evidence
    i, rows = task
    first = rows[i]
    a = decode(first['reduced'])
    positives, errors, compared = [], [], 0
    for j in range(i):
        b = rows[j]
        if b['anon'] != first['anon'] or b['n'] not in compatible_counts(first['n'], True):
            continue
        e = match_evidence(a, decode(b['reduced']), profile=MATCHER, anonymous=True, reduced=True)
        compared += 1
        pair = [b['raw_request_id'], first['raw_request_id']]
        if e['match'] is True:
            positives.append(dict(pair=pair, **e))
        elif e['match'] is None:
            errors.append(dict(pair=pair, **e))
    return dict(index=i, edges=positives, errors=errors, comparisons=compared)


def components(ids, edges, errors):
    parent = {i:i for i in ids}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for e in edges:
        a, b = map(find, e['pair'])
        parent[max(a,b)] = min(a,b)
    labels = {i:find(i) for i in ids}
    return dict(status='complete' if not errors else 'unresolved',
        count=len(set(labels.values())) if not errors else None, labels=labels,
        edges=edges, errors=errors, transitivity_assumed=False,
        definition='connected components of all compatible anonymous-matching pairs')


def _graphs_worker(row):
    import genbench_synthesizability as syn
    from pymatgen.core import Structure
    g = row['geometry']
    return syn.graph(Structure(g['cell'], g['z'], g['x']),
                     _SYN_ROOT/'trained_models/atom_init.json', _SYN_DATA)


def gamma_roundoff_evidence(replay, reference, expected):
    """Audit a zero-frequency replay exception; never change a physical verdict.

    Signed squared frequencies are proportional to Hermitian dynamical-matrix
    eigenvalues. Frequencies are ill-conditioned at an eigenvalue of zero.
    The operational FP64 budget is the sum of two n*eps/(1-n*eps) spectral-scale
    budgets. Only modes independently identified as rigid translations may use
    this exception. This is numerical reproducibility evidence, not a stability
    tolerance or a universal error theorem for the phonon model.
    """
    f = np.asarray(replay['gamma_frequencies_thz'], dtype=float)
    g = np.asarray(reference['gamma_frequencies_thz'], dtype=float)
    if f.ndim != 1 or f.shape != g.shape or not len(f) or not np.isfinite([*f, *g, expected]).all():
        raise ValueError('Invalid reference Gamma spectrum')
    if abs(reference['minimum_frequency_thz']-expected) > 1e-12:
        raise ValueError('Reference Gamma receipt disagrees with the frozen cohort')
    if replay['policy'] != reference['policy']:
        raise ValueError('Gamma sampling policy changed')
    if (replay['minimum_frequency_thz'] > -.1) != (expected > -.1):
        raise ValueError('Gamma replay changes the physical verdict')
    if abs(replay['mesh_minimum_frequency_thz']-reference['mesh_minimum_frequency_thz']) > 1e-6:
        raise ValueError('Mesh replay changed beyond its original tolerance')
    eps = np.finfo(np.float64).eps
    scale = float(max(np.max(f*f), np.max(g*g)))
    budget = 2*len(f)*eps/(1-len(f)*eps)*scale
    squared_error = float(np.max(np.abs(f*np.abs(f)-g*np.abs(g))))
    changed = np.flatnonzero(np.abs(f-g) > 1e-6)
    wf = np.asarray(replay['gamma_translation_weights'], dtype=float)
    wg = np.asarray(reference['gamma_translation_weights'], dtype=float)
    if wf.shape != f.shape or wg.shape != f.shape or not np.isfinite([*wf, *wg]).all():
        raise ValueError('Missing translation-mode evidence')
    if squared_error > budget:
        raise ValueError('Gamma signed-squared spectrum exceeds FP64 replay budget')
    if any(max(f[i]**2, g[i]**2) > budget or min(wf[i], wg[i]) < 1-np.sqrt(eps)
           for i in changed):
        raise ValueError('A changed Gamma mode is not a roundoff-scale rigid translation')
    if max(abs(expected), abs(replay['minimum_frequency_thz']))**2 > budget:
        raise ValueError('The changed minimum is not at the zero-frequency numerical scale')
    return dict(status='PASS',kind='signed_squared_spectrum_and_rigid_translation',
                branches=len(f),FP64_epsilon=float(eps),squared_frequency_scale=scale,
                squared_frequency_budget=budget,squared_frequency_max_error=squared_error,
                changed_mode_indices=changed.tolist(),reference_minimum_thz=expected,
                replay_minimum_thz=replay['minimum_frequency_thz'],
                stability_verdict_changed=False,frequencies_modified=False)


def _gamma_worker(task):
    from .phonon_gamma_policy import generator_yaml
    path, old, expected, output, reference = task
    ans = generator_yaml(path, old, output)
    if (ans['minimum_frequency_thz'] > -.1) != (expected > -.1):
        raise ValueError('Gamma replay changes the frozen stability verdict: '+path)
    if abs(ans['minimum_frequency_thz']-expected) > 1e-6:
        archived = read(reference)
        current = read(output)
        if archived['status'] != 'PASS' or archived['pins'].get(path) != current['pins'].get(path):
            raise ValueError('Gamma replay/reference force-constant source changed: '+path)
        evidence = gamma_roundoff_evidence(ans, archived['result'], expected)
        evidence.update(reference=pin(reference),replay=pin(output),source=pin(path))
        dump(Path(output).with_name('REPLAY_CONSISTENCY.json'),evidence)
    return ans['replay_seconds']


def run_stage(config, model, stage):
    c = read(config)
    out = Path(c['output'])/'models'/model
    out.mkdir(parents=True, exist_ok=True)
    src = Path(c['cohort'])/model
    rows = read(src/'request_identity_N1.json')
    first = read(src/'QUALIFIED_N1.json')
    workers = c['cpu_workers']
    ctx = mp.get_context('fork')
    if stage == 'diversity':
        from .crystoria_genbench_descriptors_v15 import descriptor
        from . import crystoria_genbench_diversity_v8 as div
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            descriptors = list(pool.map(descriptor, first, chunksize=8))
        dump(out/'DESCRIPTORS.json', descriptors)
        result = div.evaluate_rows(descriptors, c['allowed_atomic_numbers'])
        if result['status'] != 'complete':
            dump(out/'DIVERSITY.json', result)
            raise ValueError('Complete-set diversity has unresolved descriptors')
        e, k = div.encode(descriptors, c['allowed_atomic_numbers'])
        ps = div.probabilities(e,k)
        result.update(probabilities={a:p.tolist() for a,p in zip(div.ATTRIBUTES,ps)},
            order2=div.evaluate(e,k,order=2),
            weights={name:div.aggregate(list(result['B'].values()),w) for name,w in div.weight_grid().items()},
            fixed_denominators=div.DENOMINATORS.tolist())
        seed = int(hashlib.sha256(f"{c['seed']}:{model}".encode()).hexdigest()[:8],16)
        rng = np.random.default_rng(seed)
        trials = [div.evaluate(e,k,rng.choice(len(first),c['matched_success_K'],replace=False))
                  for _ in range(200)]
        result['subsampling'] = dict(K=c['matched_success_K'], repeats=200, seed=seed,
            without_replacement=True, values=trials,
            D_quantiles=np.quantile([v['D'] for v in trials],[.025,.5,.975]).tolist(),
            uncertainty='success-count sensitivity, not training-seed uncertainty')
        result['joint_atom_comp'] = np.histogram2d(k[:,1], k[:,2],
            bins=(np.arange(49)-.5,np.arange(49)-.5))[0].astype(int).tolist()
        dump(out/'DIVERSITY.json', result)
    elif stage == 'synthesis_graphs':
        global _SYN_ROOT, _SYN_DATA
        import genbench_synthesizability as syn
        _SYN_ROOT = Path(c['predictor_root'])
        _SYN_DATA = syn.native(_SYN_ROOT)[0]
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            graphs = list(pool.map(_graphs_worker, first, chunksize=8))
        graphdir = out/'synthesis'
        graphdir.mkdir(exist_ok=True)
        shards = []
        for i in range(4):
            indices = list(range(i,len(first),4))
            file = graphdir/f'graphs-{i}.npz'
            syn.save_graphs(file,[graphs[k] for k in indices])
            dump(graphdir/f'indices-{i}.json',indices)
            shards.append(dict(shard=i,N=len(indices),graph=pin(file)))
        dump(graphdir/'MANIFEST.json',dict(shards=shards,N=len(first),
            population=pin(src/'QUALIFIED_N1.json'), geometry_changed=False))
    elif stage == 'synthesis':
        directory = out/'synthesis'
        procs, handles = [], []
        for i,gpu in enumerate(c['gpu_uuids']):
            handle = (directory/f'gpu-{i}.log').open('w');handles.append(handle)
            env = dict(os.environ,CUDA_VISIBLE_DEVICES=gpu)
            cmd = [sys.executable,c['synth_script'],'--native',c['predictor_root'],
                '--weights',c['weights'],'--graphs',str(directory/f'graphs-{i}.npz'),
                '--manifest',str(directory/'MANIFEST.json'),'--admission',c['synth_admission'],
                '--output',str(directory/f'gpu-{i}'),'--device','cuda:0','--shard',str(i),
                '--batch-size','128']
            procs.append(subprocess.Popen(cmd,env=env,stdout=handle,stderr=subprocess.STDOUT))
        codes = [p.wait() for p in procs]
        for h in handles:h.close()
        if any(codes):raise RuntimeError('Synthesis inference child failed: '+str(codes))
        scores = np.empty((len(first),100),dtype=np.float32)
        for i in range(4):
            indices = read(directory/f'indices-{i}.json')
            scores[indices] = np.load(directory/f'gpu-{i}/bag_scores.npy',allow_pickle=False)
        import genbench_synthesizability as syn
        means, thresholds = syn.aggregate_scores(scores)
        np.save(directory/'bag_scores.npy',scores,allow_pickle=False)
        dump(directory/'SCORES.json',[dict(request_id=r['raw_request_id'],
            geometry_sha256=digest(r['geometry']),CLscore=float(v),passed=bool(v>.5))
            for r,v in zip(first,means)])
        dump(out/'SYNTHESIZABILITY.json',dict(status='PASS',thresholds=thresholds,
            main=thresholds[1],threshold=.5,operator='>',prediction_not_experiment=True,
            N=len(first),bags=100,score_pin=pin(directory/'bag_scores.npy')))
    elif stage == 'gamma_postprocessing':
        cfg = read(c['gamma_config'])['models'][model]
        base = Path(cfg['phonon_candidates'])
        tasks = []
        for r in rows:
            if r.get('frequency') is None:continue
            token = hashlib.sha256(r['raw_request_id'].encode()).hexdigest()[:24]
            tasks.append((str(base/token/'phonopy.yaml'),r['legacy_mesh_frequency'],r['frequency'],
                          str(out/'gamma'/token/'REPLAY.json'),
                          str(src/'cases'/token/'GAMMA_PRIMARY.json')))
        with ProcessPoolExecutor(max_workers=workers,mp_context=ctx) as pool:
            times = list(pool.map(_gamma_worker,tasks,chunksize=1))
        dump(out/'GAMMA_REPLAY.json',dict(status='PASS',cases=len(tasks),
            worker_seconds_sum=sum(times),new_force_calls=0,new_relaxations=0,
            note='Wall time is in STAGES; worker-time sum is not wall time'))
    elif stage in ('n2','n2_sensitivity'):
        # Validate the full source once per model, then fork independent RO handles.
        from .genbench_offline_prototype_bank import OfflineBank
        bank = OfflineBank(c['bank']);bank.close()
        allrows = qualified_requests(rows)
        profiles = ['primary'] if stage == 'n2' else ['strict','loose']
        if stage == 'n2_sensitivity':
            allrows = sorted(allrows,key=lambda r:hashlib.sha256(
                f"{c['seed']}:sensitivity:{r['raw_request_id']}".encode()).hexdigest())[:c['sensitivity_n']]
        for profile in profiles:
            target = out/'n2'/profile;target.mkdir(parents=True,exist_ok=True)
            pending = allrows
            with ProcessPoolExecutor(max_workers=workers,mp_context=ctx,
                    initializer=_initializer,initargs=(c['bank'],profile,str(target))) as pool:
                while pending:
                    if (len(pending)<workers and all((target/f"{r['request_index']:05d}.json").exists() for r in pending)):
                        parallel_tail(pool,pending,target)
                        pending=[]
                        dump(out/'N2_PROGRESS.json',dict(stage=stage,profile=profile,total=len(allrows),
                            terminal_estimate=len(allrows),pending_next_slice=0,parallel_reference_tail=True,updated_unix=time.time()))
                        break
                    later = []
                    futures = {pool.submit(query_slice,row):row for row in pending}
                    for fut in as_completed(futures):
                        r = futures[fut];v = fut.result()
                        if not v['terminal']:later.append(r)
                        done = len(allrows)-len(futures)+sum(f.done() for f in futures)-len(later)
                        dump(out/'N2_PROGRESS.json',dict(stage=stage,profile=profile,
                            total=len(allrows),terminal_estimate=done,pending_next_slice=len(later),
                            updated_unix=time.time()))
                    pending = later
            verdicts = {r['raw_request_id']:read(target/f"{r['request_index']:05d}.json") for r in allrows}
            if any(v['n2_observed'] is None for v in verdicts.values()):
                raise ValueError('Unresolved matching; do not certify N2')
            dump(out/f'N2_{profile.upper()}.json',dict(status='PASS',queries=len(allrows),
                n2_requests=sum(v['n2_observed'] for v in verdicts.values()),
                comparisons=sum(v['comparisons'] for v in verdicts.values()),
                orbit_family_known_at_001=sum(bool(v['orbit_support']['0.01']['training'] and
                    v['orbit_support']['0.01']['training']['count']) for v in verdicts.values()),
                reference_records=1159713,negative_requires_complete_search=True,
                physical_reachability_claimed=False,
                rows=[dict(request_id=k,**v) for k,v in verdicts.items()]))
    elif stage == 'prototype_graph':
        source = read(out/'N2_PRIMARY.json')
        verdicts = {r['request_id']:r for r in source['rows']}
        second, unknown = select_n2(rows,verdicts)
        if unknown:raise ValueError('Incomplete N2 inputs for prototype graph')
        groups = defaultdict(list)
        for r in second:groups[r['anon']].append(r)
        jobs = [(i,part) for part in groups.values() for i in range(len(part))]
        edges, errors, comparisons = [], [], 0
        with ProcessPoolExecutor(max_workers=workers,mp_context=ctx) as pool:
            for part in pool.map(graph_chunk,jobs,chunksize=1):
                edges.extend(part['edges']);errors.extend(part['errors']);comparisons+=part['comparisons']
        graph = components([r['raw_request_id'] for r in second],edges,errors)
        graph.update(comparisons=comparisons,n2_materials=len(second),N=len(first))
        if graph['status'] != 'complete':raise ValueError('Incomplete prototype graph')
        dump(out/'PROTOTYPE_GRAPH.json',graph)
        dump(out/'QUALIFIED_N2.json',second)
    else:
        raise ValueError('Unknown stage '+stage)


def primary_prefix(receipt):
    """Reuse audited same-cohort physical timings, never the obsolete N2 tail."""
    names = ['generation','validity','relaxation','physical_primitive','hull',
             'phonon','identity_prepare','u','n1']
    if receipt.get('resource_audit',{}).get('status') != 'PASS':
        raise ValueError('Historical prefix resource audit failed')
    old = receipt.get('historical_all_stage_seconds')
    interrupted = {}
    if old is None:
        stages = receipt['stage_receipts']
        if any(not r['complete'] for r in stages if r['stage'] in names):
            raise ValueError('Unfinished prefix stage')
        old = {r['stage']:r['elapsed_seconds'] for r in stages}
        for r in receipt.get('interrupted_stage_receipts',[]):
            name=r['stage'];interrupted[name]=interrupted.get(name,0.)+r['elapsed_seconds']
        total=receipt['active_seconds_completed_scope']
        overhead=total-sum(old.values())-sum(interrupted.values())
    else:
        overhead=receipt['historical_full_scope_seconds']-sum(old.values())
    if overhead < -1e-6:
        raise ValueError('Historical active clock is shorter than its stage ledger')
    if any(n not in old or not np.isfinite(old[n]) or old[n]<0 for n in names):
        raise ValueError('Missing prefix time')
    prefix={n:old[n]+interrupted.get(n,0.) for n in names}
    prefix['prefix_orchestration']=max(0.,overhead)
    return prefix


def summary(config, model):
    c=read(config);out=Path(c['output'])/'models'/model
    first=read(Path(c['cohort'])/model/'QUALIFIED_N1.json')
    result=dict(model=model,name=NAMES[model],M=10240,N=len(first),Y=len(first)/10240,
                P=None,I=None,D=None,B=None,E=None,YE=None,YIE=None,YIDE=None,
                status='in_progress',physical_reachability_claimed=False)
    if (out/'DIVERSITY.json').exists():
        d=read(out/'DIVERSITY.json');result.update(D=d['D'],B=d['B'])
    if (out/'SYNTHESIZABILITY.json').exists():result['synthesizability']=read(out/'SYNTHESIZABILITY.json')['main']
    if (out/'PROTOTYPE_GRAPH.json').exists():
        g=read(out/'PROTOTYPE_GRAPH.json');result.update(P=g['count'],I=g['count']/len(first),n2_materials=g['n2_materials'])
    prefix=primary_prefix(read(Path(c['prefix'])/'models'/model/'COMPLETE.json'))
    receipts=read(out/'STAGES.json') if (out/'STAGES.json').exists() else []
    result.update(stage_seconds={**prefix,**{s['stage']:s['elapsed_seconds'] for s in receipts if s['complete']}},
        timing_kind='sum of sequential active stage wall times; resumed gaps excluded',
        original_prefix_allocation='4 local RTX5090, 24 physical CPU cores, 112 GiB',
        completion_allocation='4 local RTX5090, 76 physical CPU cores, 220 GiB',
        uniform_stage_allocation_across_models=True,single_GPU_efficiency_claimed=False,
        historical_200_step_or_remote_timing_mixed=False,
        shared_reference_construction_seconds=read(Path(c['bank'])/'COMPLETE.json')['construction_active_seconds'])
    ready = all(any(s['stage']==name and s['complete'] for s in receipts) for name in c['stages'])
    resource=read(out/'RESOURCE_AUDIT.json') if (out/'RESOURCE_AUDIT.json').exists() else {}
    result['resource_audit']=resource
    if (ready and result['P'] is not None and result['D'] is not None
            and resource.get('status')=='PASS' and len(resource.get('segments',[]))==2):
        total=sum(result['stage_seconds'].values());hours=total/3600
        result.update(status='complete',total_active_seconds=total,E=10240/hours,YE=len(first)/hours,
                      YIE=result['P']/hours,YIDE=result['D']*result['P']/hours)
    dump(out/'SUMMARY.json',result)
    return result
