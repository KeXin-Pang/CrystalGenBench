"""Post-evaluation, source-bound YIDSE v1; never rebuild a prototype graph.

S is existential support on each frozen connected component, not a material
pass rate. Missing scores remain missing, except that one observed positive
witness suffices to certify a class as supported.
"""
from collections import defaultdict
import hashlib
import json
import math

VERSION = 'YIDSE-v1-20261209'
THRESHOLDS = (0.4, 0.5, 0.6)


def geometry_digest(geometry):
    return hashlib.sha256(json.dumps(geometry, sort_keys=True, allow_nan=False).encode()).hexdigest()


def supported_classes(labels, scores, threshold):
    groups = defaultdict(list)
    for request, component in labels.items():
        groups[component].append(request)
    witnesses, unknown = {}, []
    for component, requests in sorted(groups.items()):
        positive = sorted(r for r in requests if scores.get(r) is not None and scores[r] > threshold)
        if positive:
            witnesses[component] = positive[0]
        elif any(scores.get(r) is None for r in requests):
            unknown.append(component)
    count = len(witnesses) if not unknown else None
    return dict(P=len(groups), P_syn=count,
                S=count / len(groups) if count is not None and groups else None,
                supported_witnesses=witnesses, unresolved_classes=unknown,
                P_syn_lower_bound=len(witnesses),
                P_syn_upper_bound=len(witnesses) + len(unknown))


def analyze(first, second, graph, scores, verdicts, descriptors):
    """Join on request identity AND exact unmodified relaxed geometry."""
    if graph['status'] != 'complete' or graph.get('errors'):
        raise ValueError('Frozen prototype graph is unresolved')
    one = {r['raw_request_id']: r for r in first}
    two = {r['raw_request_id']: r for r in second}
    sc = {r['request_id']: r for r in scores}
    vd = {r['request_id']: r for r in verdicts}
    de = {r['request_id']: r for r in descriptors}
    if len(one) != len(first) or len(two) != len(second) or len(sc) != len(scores):
        raise ValueError('Duplicate request identities')
    if set(graph['labels']) != set(two) or len(set(graph['labels'].values())) != graph['count']:
        raise ValueError('P graph membership/count changed')
    if not set(two) <= set(one):
        raise ValueError('N2 representative needs separate actual-geometry scoring; not in existing N1 scores')
    if len({r['material_component_id'] for r in first}) != len(first):
        raise ValueError('N1 material representatives are not unique')
    rows = []
    for request, r in one.items():
        if not (r['TD'] and r['n1'] and r['relaxation_converged'] and r['hull'] <= .1 and r['frequency'] > -.1):
            raise ValueError('Actual member does not pass all physical/N1 gates')
        if request not in sc or request not in vd or request not in de:
            raise ValueError('Missing actual-member score, verdict or descriptors')
        s = sc[request]
        if geometry_digest(r['geometry']) != s['geometry_sha256']:
            raise ValueError('Score and physical geometry differ')
        score = s['CLscore']
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Invalid predictor score')
        n2 = vd[request]['n2_observed']
        if not isinstance(n2, bool) or n2 != (request in two):
            raise ValueError('N1/N2 representative classification is not an exact partition')
        if n2 and geometry_digest(two[request]['geometry']) != s['geometry_sha256']:
            raise ValueError('N2 geometry and synthesis geometry differ')
        d = de[request]
        if d['descriptor_status'] != 'complete' or d['geometry_sha256'] != r['source_sha256']:
            raise ValueError('Descriptor provenance mismatch')
        rows.append(dict(request_id=request, material_component_id=r['material_component_id'],
                         request_index=r['request_index'], geometry_sha256=s['geometry_sha256'],
                         N2=n2, prototype_class=graph['labels'].get(request), CLscore=score,
                         hull_ev_atom=r['hull'], frequency_thz=r['frequency'],
                         space_group=d['space_group'], space_group_symbol=d['space_group_symbol'],
                         primitive_atoms=d['primitive_atoms'], component_count=d['element_count'],
                         element_set=d['element_set']))
    values = {r['request_id']: r['CLscore'] for r in rows}
    thresholds = []
    for threshold in THRESHOLDS:
        support = supported_classes(graph['labels'], values, threshold)
        groups = {}
        for name, predicate in [('all', lambda r: True), ('N1_only', lambda r: not r['N2']), ('N2', lambda r: r['N2'])]:
            rr = [r for r in rows if predicate(r)]
            n = len(rr); passed = sum(r['CLscore'] > threshold for r in rr)
            groups[name] = dict(n=n, passed=passed, fraction=passed/n if n else None)
        thresholds.append(dict(threshold=threshold, operator='>', **support, material_groups=groups))
    return dict(status='PASS', version=VERSION, N=len(first), n2_materials=len(second),
                P=graph['count'], thresholds=thresholds, main=thresholds[1], rows=rows,
                missing_predictions=0, new_predictions=0, geometry_checks=len(rows),
                frozen_graph_preserved=True, graph_rebuilt_after_screening=False,
                experimental_success_claimed=False)
