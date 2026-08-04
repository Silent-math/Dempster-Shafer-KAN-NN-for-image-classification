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


def test_activation_layer_range():
    layer = DistanceActivation_layer(n_prototypes=PROTOTYPES)
    d2 = torch.rand(BATCH, PROTOTYPES) * 10
    si = layer(d2)
    assert si.shape == (BATCH, PROTOTYPES)
    assert torch.all(si >= 0)
    assert torch.all(si <= 1.0 + 1e-5)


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


def test_dempster_layer_output_is_normalized():
    layer = Dempster_layer(n_prototypes=PROTOTYPES, num_class=CLASSES)
    si = torch.rand(BATCH, PROTOTYPES) * 0.9
    mass = Omega_layer(PROTOTYPES, CLASSES)(Belief_layer(PROTOTYPES, CLASSES)(si))
    combined = layer(mass)
    assert combined.shape == (BATCH, CLASSES + 1)
    assert torch.all(combined >= 0)
    assert torch.allclose(combined.sum(dim=-1), torch.ones(BATCH), atol=1e-4)


def test_full_module_outputs_valid_masses():
    module = Dempster_Shafer_module(n_feature_maps=FEATURES, n_classes=CLASSES, n_prototypes=PROTOTYPES)
    x = torch.randn(BATCH, FEATURES)
    mass = module(x)
    assert mass.shape == (BATCH, CLASSES + 1)
    assert torch.all(mass >= 0)
    assert torch.allclose(mass.sum(dim=-1), torch.ones(BATCH), atol=1e-4)


def test_full_module_backward():
    module = Dempster_Shafer_module(n_feature_maps=FEATURES, n_classes=CLASSES, n_prototypes=PROTOTYPES)
    x = torch.randn(BATCH, FEATURES, requires_grad=True)
    mass = module(x)
    mass.sum().backward()
    assert x.grad is not None
    assert torch.all(torch.isfinite(x.grad))


def test_dm_layer_adds_discounted_ignorance():
    dm = DM(num_class=CLASSES, nu=0.9, device=torch.device('cpu'))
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
