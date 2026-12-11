import pytest
from crystalgenbench.genbench_yidse_v1 import supported_classes


def test_existential_support_not_fraction_and_no_graph_resplitting():
    # Three connected vertices remain ONE class even when a bridge fails.
    got = supported_classes({'a':'a','b':'a','c':'a','d':'d'},
                            {'a':.8,'b':.1,'c':.9,'d':.2}, .5)
    assert got['P'] == 2 and got['P_syn'] == 1 and got['S'] == .5


def test_strict_boundary():
    assert supported_classes({'a':'a'}, {'a':.5}, .5)['P_syn'] == 0


def test_positive_witness_resolves_class_with_other_missing_members():
    r = supported_classes({'a':'a','b':'a'}, {'a':.7}, .5)
    assert r['P_syn'] == 1 and r['S'] == 1


def test_no_positive_and_missing_is_na_not_zero():
    r = supported_classes({'a':'a','b':'a'}, {'a':.2}, .5)
    assert r['P_syn'] is None and r['S'] is None
    assert r['P_syn_lower_bound'] == 0 and r['P_syn_upper_bound'] == 1


def test_empty_P_has_undefined_S_but_zero_supported_count():
    r = supported_classes({}, {}, .5)
    assert r['P'] == 0 and r['P_syn'] == 0 and r['S'] is None


def test_threshold_monotonicity():
    labels={'a':'a','b':'a','c':'c'};scores={'a':.45,'b':.55,'c':.65}
    assert [supported_classes(labels,scores,x)['P_syn'] for x in [.4,.5,.6]] == [2,2,1]
