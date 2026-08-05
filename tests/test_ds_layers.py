"""Unit tests for ds_layers.py.

Run from the repository root with either
    python tests/test_ds_layers.py
    python -m pytest tests/
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from ds_layers import (
    Distance_layer,
    DistanceActivation_layer,
    Belief_layer,
    Omega_layer,
    Dempster_layer,
    DempsterNormalize_layer,
    Dempster_Shafer_module,
    DM,
    combine_masses_closed_form,
)

torch.manual_seed(0)

BATCH = 4
FEATURES = 16
PROTOTYPES = 8
CLASSES = 5


def test_distance_layer_shape_and_values():
    layer = Distance_layer(n_prototypes=PROTOTYPES, n_feature_maps=FEATURES)
    x = torch.randn(BATCH, FEATURES)
    d2 = layer(x)
    assert d2.shape == (BATCH, PROTOTYPES)
    assert torch.all(d2 >= 0)
    # Check one entry against the definition
    expected = torch.sum((x[0] - layer.w[3]) ** 2)
    assert torch.allclose(d2[0, 3], expected, atol=1e-5)


def test_distance_layer_matches_loop_version():
    # The vectorized expansion must give the same result as the original
    # per prototype loop
    layer = Distance_layer(n_prototypes=PROTOTYPES, n_feature_maps=FEATURES)
    x = torch.randn(BATCH, FEATURES)
    d2 = layer(x)
    expected = torch.stack(
        [torch.sum((x - layer.w[i]) ** 2, dim=-1) for i in range(PROTOTYPES)],
        dim=-1,
    )
    assert torch.allclose(d2, expected, atol=1e-4)


def test_activation_layer_range():
    layer = DistanceActivation_layer(n_prototypes=PROTOTYPES)
    d2 = torch.rand(BATCH, PROTOTYPES) * 10
    si = layer(d2)
    assert si.shape == (BATCH, PROTOTYPES)
    assert torch.all(si >= 0)
    assert torch.all(si < 1.0)


def test_activation_layer_matches_equation():
    # si = sigmoid(xi) * exp(-eta^2 * d^2), thesis equation 2 in section 3.1
    layer = DistanceActivation_layer(n_prototypes=PROTOTYPES, init_alpha=0.3, init_gamma=0.2)
    d2 = torch.rand(BATCH, PROTOTYPES) * 10
    si = layer(d2)
    expected = torch.sigmoid(torch.tensor(0.3)) * torch.exp(-0.2 ** 2 * d2)
    assert torch.allclose(si, expected, atol=1e-6)


def test_belief_layer_masses_sum_to_support():
    belief = Belief_layer(n_prototypes=PROTOTYPES, num_class=CLASSES)
    si = torch.rand(BATCH, PROTOTYPES)
    mass = belief(si)
    assert mass.shape == (BATCH, PROTOTYPES, CLASSES)
    # h_ij sums to one over classes, so the class masses of prototype i sum to s_i
    assert torch.allclose(mass.sum(dim=-1), si, atol=1e-5)


def test_omega_layer_completes_the_mass():
    belief = Belief_layer(n_prototypes=PROTOTYPES, num_class=CLASSES)
    omega = Omega_layer(n_prototypes=PROTOTYPES, num_class=CLASSES)
    si = torch.rand(BATCH, PROTOTYPES)
    mass = omega(belief(si))
    assert mass.shape == (BATCH, PROTOTYPES, CLASSES + 1)
    # Each per prototype mass function must sum to one
    assert torch.allclose(mass.sum(dim=-1), torch.ones(BATCH, PROTOTYPES), atol=1e-5)


def test_dempster_combination_two_masses_by_hand():
    # Two prototypes, two classes. With m1 = (0.3, 0.2 | 0.5) and
    # m2 = (0.1, 0.6 | 0.3) the unnormalized conjunctive rule gives
    # mu({w1}) = 0.3*0.1 + 0.3*0.3 + 0.5*0.1 = 0.17
    # mu({w2}) = 0.2*0.6 + 0.2*0.3 + 0.5*0.6 = 0.48
    # mu(Omega) = 0.5*0.3 = 0.15
    # and after normalizing by 0.80: (0.2125, 0.6, 0.1875)
    layer = Dempster_layer(n_prototypes=2, num_class=2)
    masses = torch.tensor([[[0.3, 0.2, 0.5], [0.1, 0.6, 0.3]]])
    combined = layer(masses)
    expected = torch.tensor([[0.2125, 0.6, 0.1875]])
    assert torch.allclose(combined, expected, atol=1e-6)


def closed_form_combination(masses):
    """Reference implementation of the conjunctive rule for singleton + Omega
    mass functions: mu(Omega) = prod_i m_i(Omega) and
    mu({w_j}) = prod_i (m_i({w_j}) + m_i(Omega)) - prod_i m_i(Omega),
    normalized at the end. masses has shape (batch, n_prototypes, classes + 1).
    """
    singletons = masses[..., :-1].double()
    omega = masses[..., -1:].double()
    prod_all = torch.prod(singletons + omega, dim=-2)
    prod_omega = torch.prod(omega, dim=-2)
    mu = torch.cat([prod_all - prod_omega, prod_omega], dim=-1)
    return (mu / mu.sum(dim=-1, keepdim=True)).float()


def test_dempster_layer_matches_closed_form():
    layer = Dempster_layer(n_prototypes=PROTOTYPES, num_class=CLASSES)
    si = torch.rand(BATCH, PROTOTYPES) * 0.9
    masses = Omega_layer(PROTOTYPES, CLASSES)(Belief_layer(PROTOTYPES, CLASSES)(si))
    combined = layer(masses)
    expected = closed_form_combination(masses)
    assert torch.allclose(combined, expected, atol=1e-5)


def test_dempster_layer_is_order_invariant():
    layer = Dempster_layer(n_prototypes=PROTOTYPES, num_class=CLASSES)
    si = torch.rand(BATCH, PROTOTYPES) * 0.9
    masses = Omega_layer(PROTOTYPES, CLASSES)(Belief_layer(PROTOTYPES, CLASSES)(si))
    permuted = masses[:, torch.randperm(PROTOTYPES), :]
    assert torch.allclose(layer(masses), layer(permuted), atol=1e-5)


def test_dempster_layer_output_is_normalized():
    layer = Dempster_layer(n_prototypes=PROTOTYPES, num_class=CLASSES)
    si = torch.rand(BATCH, PROTOTYPES) * 0.9
    mass = Omega_layer(PROTOTYPES, CLASSES)(Belief_layer(PROTOTYPES, CLASSES)(si))
    combined = layer(mass)
    assert combined.shape == (BATCH, CLASSES + 1)
    assert torch.all(combined >= 0)
    assert torch.allclose(combined.sum(dim=-1), torch.ones(BATCH), atol=1e-4)


def test_closed_form_matches_iterative_layer():
    layer = Dempster_layer(n_prototypes=PROTOTYPES, num_class=CLASSES)
    si = torch.rand(BATCH, PROTOTYPES) * 0.9
    masses = Omega_layer(PROTOTYPES, CLASSES)(Belief_layer(PROTOTYPES, CLASSES)(si))
    assert torch.allclose(combine_masses_closed_form(masses), layer(masses), atol=1e-5)


def test_closed_form_conflict_matches_direct_computation():
    # Two mass functions over two classes; kappa is the mass on the empty set:
    # kappa = m1(w1)m2(w2) + m1(w2)m2(w1) = 0.3*0.6 + 0.2*0.1 = 0.20
    masses = torch.tensor([[[0.3, 0.2, 0.5], [0.1, 0.6, 0.3]]])
    combined, conflict = combine_masses_closed_form(masses, return_conflict=True)
    assert torch.allclose(combined, torch.tensor([[0.2125, 0.6, 0.1875]]), atol=1e-6)
    expected_weight = -torch.log(torch.tensor(1 - 0.20))
    assert torch.allclose(conflict, expected_weight.expand(1), atol=1e-6)


def test_closed_form_survives_many_prototypes():
    # 500 prototypes with moderate supports underflow float32 products; the
    # log domain combination must still return a valid mass function
    si = torch.full((2, 500), 0.3)
    masses = Omega_layer(500, CLASSES)(Belief_layer(500, CLASSES)(si))
    combined = combine_masses_closed_form(masses)
    assert torch.all(torch.isfinite(combined))
    assert torch.allclose(combined.sum(dim=-1), torch.ones(2), atol=1e-4)
    assert torch.all(combined >= 0)


def test_closed_form_is_differentiable():
    si = (torch.rand(BATCH, PROTOTYPES) * 0.9).requires_grad_()
    masses = Omega_layer(PROTOTYPES, CLASSES)(Belief_layer(PROTOTYPES, CLASSES)(si))
    combined = combine_masses_closed_form(masses)
    combined[:, 0].sum().backward()
    assert si.grad is not None
    assert torch.all(torch.isfinite(si.grad))


def test_module_closed_form_matches_iterative_module():
    module = Dempster_Shafer_module(n_feature_maps=FEATURES, n_classes=CLASSES,
                                    n_prototypes=PROTOTYPES, combination='iterative')
    fast = Dempster_Shafer_module(n_feature_maps=FEATURES, n_classes=CLASSES,
                                  n_prototypes=PROTOTYPES, combination='closed_form')
    fast.load_state_dict(module.state_dict())
    x = torch.randn(BATCH, FEATURES)
    assert torch.allclose(module(x), fast(x), atol=1e-5)
    mass, conflict = fast.masses_and_conflict(x)
    assert torch.allclose(mass, module(x), atol=1e-5)
    assert conflict.shape == (BATCH,)
    assert torch.all(conflict >= 0)


def test_full_module_outputs_valid_masses():
    module = Dempster_Shafer_module(n_feature_maps=FEATURES, n_classes=CLASSES, n_prototypes=PROTOTYPES)
    x = torch.randn(BATCH, FEATURES)
    mass = module(x)
    assert mass.shape == (BATCH, CLASSES + 1)
    assert torch.all(mass >= 0)
    assert torch.allclose(mass.sum(dim=-1), torch.ones(BATCH), atol=1e-4)


def test_full_module_backward():
    # The old version differentiated mass.sum(), which is 1 by construction.
    # A useful gradient test needs a loss that actually depends on which class
    # gets the mass, so this uses the NLL of the DM utilities.
    module = Dempster_Shafer_module(n_feature_maps=FEATURES, n_classes=CLASSES, n_prototypes=PROTOTYPES)
    dm = DM(num_class=CLASSES, nu=0.9)
    x = torch.randn(BATCH, FEATURES, requires_grad=True)
    labels = torch.randint(0, CLASSES, (BATCH,))
    utility = dm(module(x))
    utility = utility / utility.sum(dim=-1, keepdim=True)
    loss = torch.nn.functional.nll_loss(torch.log(utility.clamp_min(1e-12)), labels)
    loss.backward()
    assert x.grad is not None
    assert torch.all(torch.isfinite(x.grad))
    assert x.grad.abs().sum() > 0
    for p in module.parameters():
        assert p.grad is None or torch.all(torch.isfinite(p.grad))


def test_dm_layer_adds_discounted_ignorance():
    dm = DM(num_class=CLASSES, nu=0.9)
    mass = torch.rand(BATCH, CLASSES + 1)
    mass = mass / mass.sum(dim=-1, keepdim=True)
    out = dm(mass)
    assert out.shape == (BATCH, CLASSES)
    expected = mass[..., :-1] + (1 - 0.9) * mass[..., -1:]
    assert torch.allclose(out, expected, atol=1e-6)
    # Adding the same constant to every class cannot change the argmax
    assert torch.equal(out.argmax(dim=-1), mass[..., :-1].argmax(dim=-1))


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for fn in tests:
        fn()
        print(f'{fn.__name__} ok')
    print(f'\n{len(tests)} tests passed')
