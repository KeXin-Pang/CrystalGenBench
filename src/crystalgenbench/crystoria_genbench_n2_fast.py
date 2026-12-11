"""Opt-in anonymous matching acceleration; no installed or frozen source edits.

The lattice iterator is species-independent. The native anonymous matcher
repeats it for every compatible species permutation. Cache that exact iterator
within one comparison and use an empty iterator as a necessary-condition
rejection before constructing those permutations. Native atomic matching,
mapping order, tolerances, and both directed searches remain unchanged.

This module is not admitted into formal campaigns merely by importing it.
"""
from __future__ import annotations

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher, SpeciesComparator


class LatticeCachedMatcher(StructureMatcher):
    """Reuse exact native lattice results within a pair, without fuzzy keys."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._lattice_iterators = {}
        self._supercell_iterators = {}
        self._bypass_cache = False
        self.lattice_rejections = 0
        self.native_lattice_searches = 0

    def _get_lattices(self, target_lattice, s, supercell_size=1):
        if self._bypass_cache:
            yield from super()._get_lattices(target_lattice, s, supercell_size)
            return
        key = (target_lattice.matrix.tobytes(), s.lattice.matrix.tobytes(),
               int(supercell_size), self.ltol, self.angle_tol)
        if key not in self._lattice_iterators:
            self.native_lattice_searches += 1
            self._lattice_iterators[key] = {
                'values': [], 'done': False,
                'iterator': super()._get_lattices(target_lattice, s, supercell_size),
            }
        entry = self._lattice_iterators[key]
        i = 0
        while True:
            if i < len(entry['values']):
                lattice, matrix = entry['values'][i]
            elif entry['done']:
                return
            else:
                try:
                    lattice, matrix = next(entry['iterator'])
                except StopIteration:
                    entry['done'] = True
                    return
                except Exception:
                    # A failed iterator must never become an empty negative.
                    self._lattice_iterators.pop(key, None)
                    raise
                entry['values'].append((lattice, matrix.copy()))
            i += 1
            yield lattice, matrix.copy()

    def _get_supercells(self, struct1, struct2, fu, s1_supercell):
        if self._bypass_cache:
            yield from super()._get_supercells(struct1, struct2, fu, s1_supercell)
            return
        # Anonymous species substitutions do not alter fractional coordinates,
        # site order or metric. Reuse the native geometric expansion verbatim.
        key = (struct1.lattice.matrix.tobytes(), struct1.frac_coords.tobytes(),
               struct2.lattice.matrix.tobytes(), struct2.frac_coords.tobytes(),
               int(fu), bool(s1_supercell), self.ltol, self.angle_tol)
        if key not in self._supercell_iterators:
            self._supercell_iterators[key] = {
                'values': [], 'done': False,
                'iterator': super()._get_supercells(struct1, struct2, fu, s1_supercell),
            }
        entry = self._supercell_iterators[key]
        i = 0
        while True:
            if i < len(entry['values']):
                fc1, fc2, lattice, matrix = entry['values'][i]
            elif entry['done']:
                return
            else:
                try:
                    fc1, fc2, lattice, matrix = next(entry['iterator'])
                except StopIteration:
                    entry['done'] = True
                    return
                except Exception:
                    self._supercell_iterators.pop(key, None)
                    raise
                entry['values'].append((fc1.copy(), fc2.copy(), lattice, matrix.copy()))
            i += 1
            yield fc1.copy(), fc2.copy(), lattice, matrix.copy()

    def _anonymous_match(self, struct1, struct2, fu, s1_supercell=True,
                         use_rms=False, break_on_match=False, single_match=False):
        args = (struct1, struct2, fu, s1_supercell, use_rms,
                break_on_match, single_match)
        self._lattice_iterators.clear()
        self._supercell_iterators.clear()
        supported = (isinstance(self._comparator, SpeciesComparator)
                     and not self._subset and fu >= 1
                     and struct1.is_ordered and struct2.is_ordered
                     and len(struct1.elements) == len(struct2.elements)
                     and len(struct1) * (fu if s1_supercell else 1 / fu) == len(struct2)
                     and np.isfinite(struct1.lattice.matrix).all()
                     and np.isfinite(struct2.lattice.matrix).all())
        if supported:
            source, target = ((struct1, struct2) if s1_supercell
                              else (struct2, struct1))
            try:
                first = next(self._get_lattices(target.lattice, source, fu), None)
            except Exception:
                # Re-execute the original path so its exceptions/unknown
                # handling survive; an optimisation error is not a verdict.
                self._lattice_iterators.clear()
                self._supercell_iterators.clear()
                self._bypass_cache = True
                try:
                    return super()._anonymous_match(*args)
                finally:
                    self._bypass_cache = False
            if first is None:
                self.lattice_rejections += 1
                return []
        return super()._anonymous_match(*args)


def match_evidence(a, b, *, profile, anonymous=True, reduced=True):
    """Preserve the existing forward-or-reverse evidence and unknown semantics."""
    matcher = LatticeCachedMatcher(**profile)
    method = matcher.fit_anonymous if anonymous else matcher.fit
    directions, errors = {}, {}
    for name, x, y in [('forward', a, b), ('reverse', b, a)]:
        try:
            directions[name] = bool(method(x, y, skip_structure_reduction=reduced))
        except Exception as exc:
            directions[name] = None
            errors[name] = repr(exc)
        if directions[name] is True:
            return dict(match=True, directions=directions, errors=errors,
                        witness_direction=name)
    return dict(match=None if errors else False, directions=directions, errors=errors)
