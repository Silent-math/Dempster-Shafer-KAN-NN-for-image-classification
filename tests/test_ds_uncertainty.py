"""Unit tests for ds_uncertainty.py.

Run from the repository root with either
    python tests/test_ds_uncertainty.py
    python -m pytest tests/
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from ds_uncertainty import (
    probs_to_masses,
    ignorance,
    singleton_beliefs,
    singleton_plausibilities,
    pignistic,
    pignistic_entropy,
    nonspecificity,
    imprecision_discount,
    decide_sets,
    cumulative_mass_sets,
    evaluate_sets,
)

torch.manual_seed(0)


def random_masses(batch=6, classes=5):
    m = torch.rand(batch, classes + 1)
    return m / m.sum(dim=-1, keepdim=True)


def test_probs_to_masses_is_bayesian():
    p = torch.softmax(torch.randn(4, 5), dim=-1)
    m = probs_to_masses(p)
    assert torch.allclose(ignorance(m), torch.zeros(4))
    assert torch.allclose(pignistic(m), p)
    assert torch.allclose(singleton_beliefs(m), singleton_plausibilities(m))


def test_pignistic_sums_to_one():
    m = random_masses()
    assert torch.allclose(pignistic(m).sum(dim=-1), torch.ones(m.shape[0]), atol=1e-6)


def test_belief_plausibility_bracket_pignistic():
    m = random_masses()
    betp = pignistic(m)
    assert torch.all(singleton_beliefs(m) <= betp + 1e-7)
    assert torch.all(betp <= singleton_plausibilities(m) + 1e-7)


def test_nonspecificity_and_entropy_extremes():
    # Total ignorance: m(Omega) = 1 -> nonspecificity log2 K, uniform BetP
    K = 4
    vacuous = torch.zeros(1, K + 1)
    vacuous[0, -1] = 1.0
    assert torch.allclose(nonspecificity(vacuous), torch.tensor([math.log2(K)]))
    assert torch.allclose(pignistic_entropy(vacuous), torch.tensor([math.log2(K)]), atol=1e-5)
    # Certainty: all mass on one class
    certain = torch.zeros(1, K + 1)
    certain[0, 0] = 1.0
    assert torch.allclose(nonspecificity(certain), torch.zeros(1))
    assert pignistic_entropy(certain).item() < 1e-6


def test_discount_values():
    f65 = imprecision_discount('u65', 10)
    f80 = imprecision_discount('u80', 10)
    assert torch.allclose(f65[0], torch.tensor(1.0, dtype=torch.float64))
    assert torch.allclose(f80[0], torch.tensor(1.0, dtype=torch.float64))
    # u65 of a correct pair prediction is 0.65, u80 is 0.80
    assert abs(f65[1].item() - 0.65) < 1e-9
    assert abs(f80[1].item() - 0.80) < 1e-9
    g = imprecision_discount(('geometric', 0.8), 4)
    assert torch.allclose(g, torch.tensor([1.0, 0.8, 0.64, 0.512], dtype=torch.float64))


def test_decide_sets_confident_sample_gets_singleton():
    m = torch.tensor([[0.9, 0.02, 0.02, 0.02, 0.04]])  # 4 classes + Omega
    sets, sizes = decide_sets(m, ('geometric', 0.8))
    assert sizes.tolist() == [1]
    assert sets[0].tolist() == [True, False, False, False]


def test_decide_sets_ambiguous_sample_gets_pair():
    # Mass split between two classes: with a tolerant discount the pair wins
    # (0.45 + 0.45) * 0.8 = 0.72 > 0.45 * 1.0
    m = torch.tensor([[0.45, 0.45, 0.02, 0.03, 0.05]])
    sets, sizes = decide_sets(m, ('geometric', 0.8))
    assert sizes.tolist() == [2]
    assert sets[0].tolist() == [True, True, False, False]
    # An intolerant discount forces the singleton
    sets, sizes = decide_sets(m, ('geometric', 0.1))
    assert sizes.tolist() == [1]


def test_decide_sets_attitudes_under_total_ignorance():
    # Vacuous mass function: the optimist counts m(Omega) as attainable in
    # any set and pays the smallest discount on a singleton; the pessimist
    # only credits committed mass, so the whole frame is the only set with
    # positive lower expected utility
    K = 6
    vacuous = torch.zeros(1, K + 1)
    vacuous[0, -1] = 1.0
    _, s_opt = decide_sets(vacuous, ('geometric', 0.7), attitude='optimistic')
    _, s_pes = decide_sets(vacuous, ('geometric', 0.7), attitude='pessimistic')
    assert s_opt.tolist() == [1]
    assert s_pes.tolist() == [K]


def test_decide_sets_geometric_one_returns_full_set():
    # With no imprecision penalty the full frame always scores 1
    m = random_masses()
    sets, sizes = decide_sets(m, ('geometric', 1.0), attitude='pessimistic')
    assert torch.all(sizes == m.shape[-1] - 1)
    assert torch.all(sets)


def test_cumulative_mass_sets_reach_target():
    m = random_masses(batch=16, classes=8)
    sets, sizes = cumulative_mass_sets(m, p=0.9)
    betp = pignistic(m)
    covered = (betp * sets).sum(dim=-1)
    full = sizes == 8
    assert torch.all(covered[~full] >= 0.9 - 1e-6)
    assert torch.all(sets.sum(dim=-1) == sizes)


def test_evaluate_sets_hand_example():
    sets = torch.tensor([
        [True, False, False],   # singleton, correct
        [True, True, False],    # pair, correct
        [False, False, True],   # singleton, wrong
        [True, True, True],     # full set, trivially correct
    ])
    labels = torch.tensor([0, 1, 0, 2])
    r = evaluate_sets(sets, labels)
    assert abs(r['coverage'] - 0.75) < 1e-9
    assert abs(r['mean_size'] - 1.75) < 1e-9
    assert abs(r['singleton_frac'] - 0.5) < 1e-9
    assert abs(r['accuracy_singletons'] - 0.5) < 1e-9
    f65 = imprecision_discount('u65', 3)
    expected_u65 = (f65[0] + f65[1] + 0 + f65[2]).item() / 4
    assert abs(r['u65'] - expected_u65) < 1e-9


def test_softmax_and_evidential_agree_on_bayesian_masses():
    # For a Bayesian mass function all attitudes coincide
    p = torch.softmax(torch.randn(16, 5), dim=-1)
    m = probs_to_masses(p)
    s1, _ = decide_sets(m, 'u65', attitude='pessimistic')
    s2, _ = decide_sets(m, 'u65', attitude='optimistic')
    s3, _ = decide_sets(m, 'u65', attitude='pignistic')
    assert torch.equal(s1, s2)
    assert torch.equal(s2, s3)


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for fn in tests:
        fn()
        print(f'{fn.__name__} ok')
    print(f'\n{len(tests)} tests passed')
