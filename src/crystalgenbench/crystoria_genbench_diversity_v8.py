"""Fixed-domain Hill diversity of actual qualified, relaxed material representatives.

This module intentionally has no prototype/class inputs or energy calculator.
Missing descriptors invalidate the complete-set statistic; no deletion or clipping.
"""
import numpy as np

VERSION = 'yide-v8-hill1-chemical-crystallographic-20261128'
ATTRIBUTES = ('elem', 'SG', 'atom', 'comp')
DENOMINATORS = np.array([76., 230., 48., 48.])

def encode(rows, allowed):
    if len(allowed) != 76 or len(set(allowed)) != 76:
        raise ValueError('Exactly 76 distinct allowed elements required')
    lookup = {z: i for i, z in enumerate(allowed)}
    elements = np.zeros((len(rows), 76), dtype=np.float64)
    categories = np.zeros((len(rows), 3), dtype=np.int64)
    seen = set()
    for i, r in enumerate(rows):
        if not r.get('TD') or not r.get('N1'):
            raise ValueError('Representative must itself pass TD and N1')
        mid = r['material_component_id']
        if mid in seen:
            raise ValueError('More than one representative per identity component')
        seen.add(mid)
        if r.get('descriptor_status') != 'complete':
            raise ValueError('Unresolved required descriptor; no row deletion')
        es = r['element_set']
        sg, a, k = r['space_group'], r['primitive_atoms'], r['element_count']
        if not es or len(es) != len(set(es)) or not set(es).issubset(lookup):
            raise ValueError('Invalid or outside-domain element set')
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in (sg, a, k)):
            raise ValueError('Categories must be exact integers')
        if not (1 <= sg <= 230 and 1 <= k <= a <= 48 and k == len(es)):
            raise ValueError('Outside-domain symmetry/count or inconsistent composition')
        elements[i, [lookup[z] for z in es]] = 1. / k
        categories[i] = sg - 1, a - 1, k - 1
    return elements, categories

def probabilities(elements, categories, indices=None):
    if indices is not None:
        elements, categories = elements[indices], categories[indices]
    n = len(elements)
    if n == 0:
        return None
    return [elements.mean(axis=0)] + [np.bincount(categories[:, j], minlength=lim) / n
                                     for j, lim in enumerate((230, 48, 48))]

def effective(p, order=1):
    p = np.asarray(p, dtype=float)
    if not np.isfinite(p).all() or np.any(p < 0) or not np.isclose(p.sum(), 1, atol=1e-12):
        raise ValueError('Probability vector must be finite, nonnegative and sum to one')
    q = p[p > 0]
    if order == 1:
        return float(np.exp(-np.sum(q * np.log(q))))
    if order == 2:
        return float(1 / np.sum(q * q))
    raise ValueError('Only prespecified Hill orders one and two are supported')

def aggregate(breadth, weights=None):
    b = np.asarray(breadth, dtype=float)
    w = np.array([.25]*4 if weights is None else weights, dtype=float)
    if b.shape != (4,) or not np.isfinite(b).all() or np.any(b < 1-1e-10) or np.any(b > DENOMINATORS+1e-10):
        raise ValueError('Effective counts violate fixed domain')
    if w.shape != (4,) or not np.isfinite(w).all() or np.any(w < 0) or not np.isclose(w.sum(), 1):
        raise ValueError('Weights must be four nonnegative values summing to one')
    return float(np.exp(np.dot(w, np.log(b / DENOMINATORS))))

def evaluate(elements, categories, indices=None, order=1):
    n = len(elements) if indices is None else len(indices)
    if n < 2:
        return {'N': n, 'B': None, 'D': None, 'status': 'N_below_two'}
    ps = probabilities(elements, categories, indices)
    b = [effective(p, order) for p in ps]
    return {'N': n, 'B': dict(zip(ATTRIBUTES, b)), 'D': aggregate(b), 'status': 'complete'}

def weight_grid():
    grid = {'equal': [.25]*4, 'chemical_60': [.3, .2, .2, .3], 'chemical_40': [.2, .3, .3, .2]}
    for i, name in enumerate(ATTRIBUTES):
        for v in [.1, .4]:
            w = [(1-v)/3]*4
            w[i] = v
            grid[f'{name}_{v:.1f}'] = w
    return grid

def evaluate_rows(rows, allowed, order=1):
    """Fail closed at model level while preserving the declared population size."""
    if rows is None:
        return {'N': None, 'B': None, 'D': None, 'status': 'missing_cohort'}
    if len(rows) < 2:
        return {'N': len(rows), 'B': None, 'D': None, 'status': 'N_below_two'}
    try:
        elements, categories = encode(rows, allowed)
    except (ValueError, KeyError, TypeError) as error:
        return {'N': len(rows), 'B': None, 'D': None, 'status': 'descriptor_audit_failed', 'reason': str(error)}
    return evaluate(elements, categories, order=order)
