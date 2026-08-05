"""CPU tests for the shared experiment machinery.

Uses MNIST (already under data/) for the split checks and random tensors for
everything else, so the suite stays fast and CI friendly.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from ekan_ds import data, metrics, models, pipeline

CELLS = ['MS', 'KS', 'MD', 'KD', 'MR', 'KR', 'BS', 'BD', 'LIN']


def test_split_is_stratified_and_stable():
    split = data.make_split('mnist')
    again = data.load_split('mnist')
    assert split['train'] == again['train']
    assert split['sha256'] == again['sha256']
    assert len(split['val']) == 3000 and len(split['calib']) == 3000
    assert len(split['train']) == 60000 - 6000
    assert not (set(split['train']) & set(split['val']))
    assert not (set(split['train']) & set(split['calib']))
    assert not (set(split['val']) & set(split['calib']))
    from torchvision import datasets as tvd
    targets = tvd.MNIST(data.DATA_DIR, train=True).targets.numpy()
    counts = np.bincount(targets[split['val']])
    assert counts.min() == counts.max() == 300


def test_all_cells_build_and_run():
    cfg = data.DATASETS['cifar10']
    x = torch.randn(3, 3, 32, 32)
    for cell in CELLS:
        model = models.build_model(cell, cfg, mlp_width=512)
        out = model(x)
        loss = model.loss(out, torch.tensor([0, 1, 2]))
        loss.backward()
        probs = model.full_outputs(x)['probs']
        assert probs.shape == (3, 10)
        assert torch.allclose(probs.sum(1), torch.ones(3), atol=1e-4), cell
        assert torch.isfinite(loss), cell


def test_parameter_matching_within_declared_bounds():
    kan_p = models.kan_transform_parameters(layernorm=True)
    width, _ = models.mlp_width_search(kan_p)
    cfg = data.DATASETS['cifar10']
    mlp_p = models.count_parameters(models.MLPTransform(width))
    assert abs(mlp_p - kan_p) / kan_p < 0.01          # transform target 1%
    for a, b in [('MS', 'KS'), ('MD', 'KD')]:
        pa = models.count_parameters(models.build_model(a, cfg, mlp_width=width))
        pb = models.count_parameters(models.build_model(b, cfg, mlp_width=width))
        assert abs(pa - pb) / pb < 0.05               # total budget 5%


def test_seeding_reproduces_model_and_batches():
    pipeline.seed_everything(7)
    m1 = models.build_model('KD', data.DATASETS['mnist'], mlp_width=512)
    pipeline.seed_everything(7)
    m2 = models.build_model('KD', data.DATASETS['mnist'], mlp_width=512)
    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert n1 == n2
        assert torch.equal(p1, p2), n1


def test_kan_diagnostics_shape():
    t = models.KANTransform()
    stats = t.spline_stats(torch.randn(16, 256))
    for key in ['frac_in_grid', 'frac_in_knots', 'base_norm', 'spline_norm',
                'spline_base_ratio', 'frac_negligible_spline']:
        assert np.isfinite(stats[key]), key
    assert 0 <= stats['frac_in_grid'] <= stats['frac_in_knots'] <= 1


def test_calibration_and_selective_metrics():
    rng = np.random.default_rng(0)
    n, k = 4000, 10
    logits = rng.normal(size=(n, k)) * 3
    labels = np.array([rng.choice(k, p=np.exp(z) / np.exp(z).sum()) for z in logits])
    probs = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    assert metrics.nll(probs, labels) > 0
    assert 0 <= metrics.ece_equal_mass(probs, labels) <= 1
    assert 0 <= metrics.brier(probs, labels) <= 2
    t = metrics.fit_temperature(logits, labels)
    assert 0.5 < t < 2.0                              # data already calibrated
    correct = (probs.argmax(1) == labels).astype(float)
    score = 1 - probs.max(1)
    assert metrics.aurc(score, correct) <= metrics.aurc(rng.random(n), correct) + 0.02
    assert metrics.eaurc(score, correct) >= 0


def test_conformal_coverage_on_calibrated_data():
    rng = np.random.default_rng(1)
    n, k = 6000, 10
    logits = rng.normal(size=(n, k)) * 2
    probs = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    labels = np.array([rng.choice(k, p=p) for p in probs])
    half = n // 2
    for calibrate, predict in [(metrics.aps_calibrate, metrics.aps_predict),
                               (metrics.raps_calibrate, metrics.raps_predict)]:
        q = calibrate(probs[:half], labels[:half], alpha=0.1)
        sets = predict(probs[half:], q)
        cov = metrics.set_metrics(sets, labels[half:])['coverage']
        assert 0.87 <= cov <= 0.93, (calibrate.__name__, cov)


def test_ood_metric_sanity():
    rng = np.random.default_rng(2)
    id_score = rng.normal(0, 1, 2000)
    ood_score = rng.normal(2, 1, 2000)
    m = metrics.ood_metrics(id_score, ood_score)
    assert m['auroc'] > 0.85
    assert m['fpr95'] < 0.7
    perfect = metrics.ood_metrics(np.zeros(100), np.ones(100))
    assert perfect['auroc'] == 1.0 and perfect['fpr95'] == 0.0


def test_stats_helpers():
    a = [0.91, 0.92, 0.90, 0.93, 0.91]
    b = [0.90, 0.91, 0.89, 0.92, 0.90]
    s = metrics.seed_summary(a)
    assert s['ci_low'] < s['mean'] < s['ci_high']
    d = metrics.paired_difference(a, b)
    assert abs(d['mean'] - 0.01) < 1e-9
    eq = metrics.tost_equivalence(a, b, margin=0.05)
    assert eq['p_tost'] < 0.05                        # trivially inside 5 points
    not_eq = metrics.tost_equivalence(a, b, margin=0.005)
    assert not_eq['p_tost'] > 0.05
    adj = metrics.holm_correction([0.01, 0.04, 0.03])
    assert adj[0] == 0.03 and adj[1] == 0.06 and adj[2] == 0.06


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for fn in tests:
        fn()
        print(f'{fn.__name__} ok')
    print(f'\n{len(tests)} tests passed')
