"""Edge case and numerical tests for the Dempster combination.

These are the regimes where the audit found the old closed form returning
all-zero or NaN masses: many prototypes, supports close to one, exact
vacuity, exact conflict. Run from the repository root with either
    python tests/test_ds_extreme.py
    python -m pytest tests/
"""

import itertools
import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from ds_layers import (
    Belief_layer,
    Omega_layer,
    Dempster_layer,
    Dempster_Shafer_module,
    DM,
    combine_masses_closed_form,
    log1mexp,
    validate_masses,
)
from ds_uncertainty import (
    imprecision_discount,
    pignistic,
    set_belief,
    set_plausibility,
    weight_to_kappa,
)

torch.manual_seed(0)

CLASSES = 5

SUPPORTS = [0.0, 0.3, 0.9, 0.99, 0.999]
PROTO_COUNTS = [1, 2, 20, 200, 500, 1000]


def uniform_support_masses(n_prototypes, support, n_classes=CLASSES, batch=2):
    si = torch.full((batch, n_prototypes), support)
    belief = Belief_layer(n_prototypes, n_classes)
    omega = Omega_layer(n_prototypes, n_classes)
    return omega(belief(si))


def random_masses(batch, n_prototypes, n_classes=CLASSES, seed=0):
    g = torch.Generator().manual_seed(seed)
    raw = torch.rand(batch, n_prototypes, n_classes + 1, generator=g).double() + 1e-3
    return raw / raw.sum(dim=-1, keepdim=True)


def fraction_reference(masses):
    """Exact conjunctive combination with rational arithmetic.

    Small cases only. masses is a nested list of Fractions with shape
    (n_prototypes, n_classes + 1), last entry m_i(Omega). Returns the
    normalized combined mass as a list of Fractions.
    """
    n_classes = len(masses[0]) - 1
    prod_omega = Fraction(1)
    for m in masses:
        prod_omega *= m[-1]
    mu = []
    for j in range(n_classes):
        prod = Fraction(1)
        for m in masses:
            prod *= m[j] + m[-1]
        mu.append(prod - prod_omega)
    mu.append(prod_omega)
    total = sum(mu)
    return [x / total for x in mu]


def test_log1mexp_branches():
    # Both branches against float64 direct evaluation away from the seam,
    # plus the exact endpoints
    x = torch.tensor([-50.0, -5.0, -0.7, -0.69, -0.1, -1e-8], dtype=torch.float64)
    direct = torch.log(1 - torch.exp(x))
    assert torch.allclose(log1mexp(x), direct, atol=1e-12)
    assert torch.isneginf(log1mexp(torch.tensor([0.0], dtype=torch.float64)))
    assert log1mexp(torch.tensor([float('-inf')], dtype=torch.float64)).item() == 0.0


def test_support_and_prototype_grid():
    # The audit failures were (500, 0.9), (1000, 0.9) and (200, 0.999).
    # The whole grid must return finite, nonnegative, normalized masses.
    for n_proto, support in itertools.product(PROTO_COUNTS, SUPPORTS):
        masses = uniform_support_masses(n_proto, support)
        combined, conflict = combine_masses_closed_form(masses, return_conflict=True)
        assert torch.all(torch.isfinite(combined)), (n_proto, support)
        assert torch.all(combined >= 0), (n_proto, support)
        assert torch.allclose(combined.sum(dim=-1), torch.ones(combined.shape[0]),
                              atol=1e-5), (n_proto, support)
        assert torch.all(torch.isfinite(conflict)), (n_proto, support)
        assert torch.all(conflict >= 0), (n_proto, support)


def test_exact_vacuous_evidence():
    # Zero support everywhere: every prototype says nothing, so the combined
    # mass must be exactly total ignorance with zero conflict
    for n_proto in [1, 20, 500]:
        masses = uniform_support_masses(n_proto, 0.0)
        combined, conflict = combine_masses_closed_form(masses, return_conflict=True)
        expected = torch.zeros(2, CLASSES + 1)
        expected[:, -1] = 1.0
        assert torch.allclose(combined, expected, atol=1e-12)
        assert torch.allclose(conflict, torch.zeros(2), atol=1e-12)
        assert torch.allclose(weight_to_kappa(conflict), torch.zeros(2), atol=1e-12)


def test_exact_total_conflict_fails_loudly():
    # Two fully committed sources on different classes leave zero mass on
    # every focal set. Dempster normalization is undefined there and the
    # code must not invent an answer
    masses = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    try:
        combine_masses_closed_form(masses)
        assert False, 'total conflict should raise'
    except ValueError:
        pass
    out = combine_masses_closed_form(masses, on_total_conflict='nan')
    assert torch.isnan(out).all()


def test_near_total_conflict_stays_finite():
    eps = 1e-12
    masses = torch.tensor([[[1 - eps, 0.0, eps], [0.0, 1 - eps, eps]]], dtype=torch.float64)
    combined, conflict = combine_masses_closed_form(masses, return_conflict=True)
    assert torch.all(torch.isfinite(combined))
    assert torch.allclose(combined.sum(dim=-1), torch.ones(1, dtype=torch.float64), atol=1e-9)
    # kappa = (1-eps)^2 is nearly one, so the weight of conflict is huge
    assert conflict.item() > 20


def test_duplicated_and_permuted_prototypes():
    masses = random_masses(batch=3, n_prototypes=8, seed=1)
    base = combine_masses_closed_form(masses)
    perm = torch.randperm(8)
    assert torch.allclose(base, combine_masses_closed_form(masses[:, perm]), atol=1e-10)
    # Duplicating every source is a different (stronger) body of evidence,
    # but it must still be a valid mass function
    doubled = combine_masses_closed_form(torch.cat([masses, masses], dim=1))
    validate_masses(doubled)


def test_zero_beta_prototype_gives_uniform_membership():
    belief = Belief_layer(n_prototypes=4, num_class=CLASSES)
    with torch.no_grad():
        belief.beta[:, 2] = 0.0
    si = torch.rand(3, 4)
    mass = belief(si)
    assert torch.all(torch.isfinite(mass))
    expected = si[:, 2:3].expand(3, CLASSES) / CLASSES
    assert torch.allclose(mass[:, 2, :], expected, atol=1e-6)
    # And the gradient through the zero column stays finite
    si = torch.rand(3, 4, requires_grad=True)
    belief(si).pow(2).sum().backward()
    assert torch.all(torch.isfinite(si.grad))
    assert belief.beta.grad is None or torch.all(torch.isfinite(belief.beta.grad))


def test_matches_exact_fraction_reference():
    # Rational masses, exact reference, three sizes
    for n_proto in [1, 2, 5]:
        rows = []
        for i in range(n_proto):
            raw = [Fraction(k + 2 + i, 40 + i) for k in range(CLASSES)]
            omega = 1 - sum(raw)
            rows.append(raw + [omega])
        masses = torch.tensor([[[float(x) for x in row] for row in rows]], dtype=torch.float64)
        combined = combine_masses_closed_form(masses)
        expected = torch.tensor([[float(x) for x in fraction_reference(rows)]], dtype=torch.float64)
        assert torch.allclose(combined, expected, atol=1e-12), n_proto


def test_agrees_with_iterative_in_shared_domain():
    # The two implementations must coincide wherever the iterative one is
    # well behaved (moderate supports)
    for n_proto in [2, 20, 200]:
        layer = Dempster_layer(n_prototypes=n_proto, num_class=CLASSES)
        masses = random_masses(batch=4, n_prototypes=n_proto, seed=n_proto).float()
        assert torch.allclose(combine_masses_closed_form(masses),
                              layer(masses), atol=1e-4), n_proto


def test_dtypes():
    masses64 = random_masses(batch=2, n_prototypes=50, seed=3)
    masses32 = masses64.float()
    out64 = combine_masses_closed_form(masses64)
    out32 = combine_masses_closed_form(masses32)
    assert out64.dtype == torch.float64 and out32.dtype == torch.float32
    assert torch.allclose(out64.float(), out32, atol=1e-5)


def test_cuda_and_autocast():
    if not torch.cuda.is_available():
        print('  (no CUDA, skipped)')
        return
    module = Dempster_Shafer_module(n_feature_maps=16, n_classes=CLASSES, n_prototypes=20).cuda()
    x = torch.randn(8, 16, device='cuda')
    cpu_module = Dempster_Shafer_module(n_feature_maps=16, n_classes=CLASSES, n_prototypes=20)
    cpu_module.load_state_dict({k: v.cpu() for k, v in module.state_dict().items()})
    assert torch.allclose(module(x).cpu(), cpu_module(x.cpu()), atol=1e-5)
    with torch.autocast('cuda', dtype=torch.float16):
        out = module(x)
    assert torch.all(torch.isfinite(out))
    assert torch.allclose(out.float().sum(dim=-1).cpu(), torch.ones(8), atol=1e-3)


def test_gradcheck_small_double_case():
    masses = random_masses(batch=2, n_prototypes=3, seed=7).requires_grad_()
    assert torch.autograd.gradcheck(
        lambda m: combine_masses_closed_form(m), (masses,), eps=1e-6, atol=1e-6)


def test_gradients_of_nll_and_mse_losses():
    module = Dempster_Shafer_module(n_feature_maps=16, n_classes=CLASSES, n_prototypes=200)
    dm = DM(num_class=CLASSES, nu=0.9)
    labels = torch.randint(0, CLASSES, (8,))
    for loss_name in ['nll', 'mse']:
        module.zero_grad()
        x = torch.randn(8, 16, requires_grad=True)
        out = dm(module(x))
        if loss_name == 'nll':
            p = out / out.sum(dim=-1, keepdim=True)
            loss = torch.nn.functional.nll_loss(torch.log(p.clamp_min(1e-12)), labels)
        else:
            onehot = torch.nn.functional.one_hot(labels, CLASSES).float()
            loss = torch.nn.functional.mse_loss(out, onehot)
        loss.backward()
        assert torch.all(torch.isfinite(x.grad)), loss_name
        assert x.grad.abs().sum() > 0, loss_name
        for name, p in module.named_parameters():
            assert torch.all(torch.isfinite(p.grad)), (loss_name, name)


def test_dm_equals_pignistic_at_claimed_nu():
    # For K classes and nu = 1 - 1/K the DM utilities are exactly BetP
    for K in [2, 10]:
        dm = DM(num_class=K, nu=1 - 1 / K)
        mass = torch.rand(6, K + 1)
        mass = mass / mass.sum(dim=-1, keepdim=True)
        assert torch.allclose(dm(mass), pignistic(mass), atol=1e-6)


def test_invalid_inputs_are_rejected():
    for bad_nu in [-0.1, 1.5]:
        try:
            DM(num_class=3, nu=bad_nu)
            assert False, bad_nu
        except ValueError:
            pass
    for bad_g in [0.0, -0.5, 1.5]:
        try:
            imprecision_discount(('geometric', bad_g), 5)
            assert False, bad_g
        except ValueError:
            pass
    good = torch.tensor([[0.2, 0.3, 0.5]])
    validate_masses(good)
    for bad in [torch.tensor([[0.5, 0.6, 0.2]]),           # sums to 1.3
                torch.tensor([[-0.1, 0.6, 0.5]]),          # negative
                torch.tensor([[float('nan'), 0.5, 0.5]]),  # NaN
                torch.tensor([0.5])]:                      # wrong shape
        try:
            validate_masses(bad)
            assert False
        except ValueError:
            pass
    try:
        combine_masses_closed_form(good.unsqueeze(0), on_total_conflict='clamp')
        assert False
    except ValueError:
        pass


def test_belief_plausibility_complement_identity():
    # Bel(A) = 1 - Pl(A^c) must hold for every subset, not only singletons
    masses = torch.rand(5, CLASSES + 1).double()
    masses = masses / masses.sum(dim=-1, keepdim=True)
    for bits in itertools.product([False, True], repeat=CLASSES):
        subset = torch.tensor(bits).expand(5, CLASSES)
        bel = set_belief(masses, subset)
        pl_comp = set_plausibility(masses, ~subset)
        assert torch.allclose(bel, 1 - pl_comp, atol=1e-10), bits


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for fn in tests:
        fn()
        print(f'{fn.__name__} ok')
    print(f'\n{len(tests)} tests passed')
