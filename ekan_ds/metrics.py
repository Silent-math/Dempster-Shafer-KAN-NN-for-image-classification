"""Deterministic metrics over stored predictions.

Everything here consumes plain numpy arrays (usually read back from the per
example parquet files), so tables can be rebuilt without a GPU or a model.
Conventions: probabilities are (N, K) rows summing to one, labels are (N,)
integers, uncertainty scores are higher = more uncertain.
"""

import numpy as np
from scipy import stats as sps
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


# ---------------------------------------------------------------------------
# Classification and calibration
# ---------------------------------------------------------------------------

def accuracy(probs, labels):
    return float((probs.argmax(1) == labels).mean())


def macro_f1(probs, labels):
    return float(f1_score(labels, probs.argmax(1), average='macro'))


def nll(probs, labels):
    p = probs[np.arange(len(labels)), labels].clip(1e-12)
    return float(-np.log(p).mean())


def brier(probs, labels):
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(labels)), labels] = 1.0
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def ece_equal_mass(probs, labels, n_bins=15):
    """Expected calibration error with equal mass bins over the max
    probability (equal mass avoids empty-bin artifacts of fixed edges)."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(1) == labels).astype(float)
    order = np.argsort(conf)
    conf, correct = conf[order], correct[order]
    bins = np.array_split(np.arange(len(conf)), n_bins)
    ece = 0.0
    for b in bins:
        if len(b) == 0:
            continue
        ece += len(b) / len(conf) * abs(conf[b].mean() - correct[b].mean())
    return float(ece)


def reliability_curve(probs, labels, n_bins=15):
    conf = probs.max(axis=1)
    correct = (probs.argmax(1) == labels).astype(float)
    order = np.argsort(conf)
    conf, correct = conf[order], correct[order]
    rows = []
    for b in np.array_split(np.arange(len(conf)), n_bins):
        if len(b):
            rows.append((conf[b].mean(), correct[b].mean(), len(b)))
    return np.array(rows)


def fit_temperature(logits_or_logprobs, labels, max_iter=200):
    """Single scalar temperature minimizing NLL, fit on calibration data.

    Accepts logits or log probabilities; both only differ by a per row
    constant, which temperature scaling is invariant to. For DS heads pass
    log BetP: the scaled and renormalized result is the declared calibrated
    version of the pignistic output.
    """
    z = np.asarray(logits_or_logprobs, dtype=np.float64)

    def nll_at(log_t):
        t = np.exp(log_t)
        s = z / t
        s = s - s.max(axis=1, keepdims=True)
        logp = s - np.log(np.exp(s).sum(axis=1, keepdims=True))
        return -logp[np.arange(len(labels)), labels].mean()

    from scipy.optimize import minimize_scalar
    res = minimize_scalar(nll_at, bounds=(-3, 3), method='bounded',
                          options=dict(maxiter=max_iter))
    return float(np.exp(res.x))


def apply_temperature(logits_or_logprobs, t):
    s = np.asarray(logits_or_logprobs, dtype=np.float64) / t
    s = s - s.max(axis=1, keepdims=True)
    p = np.exp(s)
    return p / p.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Error detection and selective classification
# ---------------------------------------------------------------------------

def error_auroc(score, correct):
    """AUROC of an uncertainty score for detecting errors."""
    return float(roc_auc_score(1 - correct.astype(int), score))


def risk_coverage(score, correct):
    """Risk at every coverage level when rejecting by descending score.

    Returns (coverage, risk) arrays. Ties are broken by original order,
    which is deterministic for stored predictions.
    """
    order = np.argsort(score, kind='stable')          # most certain first
    errors = 1.0 - correct[order].astype(float)
    n = len(errors)
    coverage = np.arange(1, n + 1) / n
    risk = np.cumsum(errors) / np.arange(1, n + 1)
    return coverage, risk


def aurc(score, correct):
    coverage, risk = risk_coverage(score, correct)
    return float(risk.mean())


def eaurc(score, correct):
    """Excess AURC over the optimal score that ranks all errors last."""
    optimal = aurc(1.0 - correct.astype(float), correct)
    return aurc(score, correct) - optimal


def accuracy_at_coverage(score, correct, coverage_level):
    coverage, risk = risk_coverage(score, correct)
    idx = np.searchsorted(coverage, coverage_level)
    idx = min(idx, len(risk) - 1)
    return float(1.0 - risk[idx])


# ---------------------------------------------------------------------------
# OOD detection
# ---------------------------------------------------------------------------

def ood_metrics(score_id, score_ood):
    """AUROC, both AUPRs and FPR at 95% TPR for one ID/OOD score pair.
    Scores are higher = more OOD."""
    y = np.concatenate([np.zeros(len(score_id)), np.ones(len(score_ood))])
    s = np.concatenate([score_id, score_ood])
    auroc = roc_auc_score(y, s)
    aupr_out = average_precision_score(y, s)
    aupr_in = average_precision_score(1 - y, -s)
    thresh = np.quantile(score_ood, 0.05)
    fpr95 = float((score_id >= thresh).mean())
    return dict(auroc=float(auroc), aupr_in=float(aupr_in),
                aupr_out=float(aupr_out), fpr95=fpr95)


def energy_score(logits):
    """OOD energy: -logsumexp of the logits, higher = more OOD."""
    z = np.asarray(logits, dtype=np.float64)
    m = z.max(axis=1, keepdims=True)
    return -(m.squeeze(1) + np.log(np.exp(z - m).sum(axis=1)))


def knn_score(features_train, features_eval, k=50, batch=2048):
    """Deep kNN distance on L2 normalized features (Sun et al. 2022)."""
    import torch
    a = torch.as_tensor(features_train, dtype=torch.float32)
    a = a / a.norm(dim=1, keepdim=True).clamp_min(1e-12)
    out = []
    b = torch.as_tensor(features_eval, dtype=torch.float32)
    b = b / b.norm(dim=1, keepdim=True).clamp_min(1e-12)
    if torch.cuda.is_available():
        a = a.cuda()
    for i in range(0, len(b), batch):
        chunk = b[i:i + batch].to(a.device)
        d = torch.cdist(chunk, a)
        out.append(d.topk(k, largest=False).values[:, -1].cpu().numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------------------
# Conformal prediction sets (APS and RAPS), calibrated on the calib split
# ---------------------------------------------------------------------------

def aps_calibrate(probs_calib, labels_calib, alpha, rng=None):
    """Randomized APS quantile (Romano, Sesia and Candes 2020)."""
    rng = rng or np.random.default_rng(0)
    n = len(labels_calib)
    order = np.argsort(-probs_calib, axis=1)
    sorted_p = np.take_along_axis(probs_calib, order, axis=1)
    cum = np.cumsum(sorted_p, axis=1)
    rank = np.argmax(order == labels_calib[:, None], axis=1)
    idx = np.arange(n)
    u = rng.uniform(size=n)
    scores = cum[idx, rank] - u * sorted_p[idx, rank]
    q = np.quantile(scores, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n),
                    method='higher')
    return float(q)


def aps_predict(probs, q, rng=None):
    rng = rng or np.random.default_rng(0)
    order = np.argsort(-probs, axis=1)
    sorted_p = np.take_along_axis(probs, order, axis=1)
    cum = np.cumsum(sorted_p, axis=1)
    u = rng.uniform(size=(len(probs), 1))
    include = (cum - u * sorted_p) <= q
    include[:, 0] = True
    sets = np.zeros_like(probs, dtype=bool)
    np.put_along_axis(sets, order, include, axis=1)
    return sets


def raps_calibrate(probs_calib, labels_calib, alpha, k_reg=2, lam=0.01, rng=None):
    """RAPS (Angelopoulos et al. 2020) with fixed regularization; k_reg and
    lam are declared ahead, not tuned on test."""
    rng = rng or np.random.default_rng(0)
    n = len(labels_calib)
    order = np.argsort(-probs_calib, axis=1)
    sorted_p = np.take_along_axis(probs_calib, order, axis=1)
    cum = np.cumsum(sorted_p, axis=1)
    rank = np.argmax(order == labels_calib[:, None], axis=1)
    idx = np.arange(n)
    u = rng.uniform(size=n)
    reg = np.maximum(0, (rank + 1) - k_reg) * lam
    scores = cum[idx, rank] - u * sorted_p[idx, rank] + reg
    q = np.quantile(scores, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n),
                    method='higher')
    return float(q)


def raps_predict(probs, q, k_reg=2, lam=0.01, rng=None):
    rng = rng or np.random.default_rng(0)
    order = np.argsort(-probs, axis=1)
    sorted_p = np.take_along_axis(probs, order, axis=1)
    cum = np.cumsum(sorted_p, axis=1)
    ranks = np.arange(1, probs.shape[1] + 1)[None, :]
    reg = np.maximum(0, ranks - k_reg) * lam
    u = rng.uniform(size=(len(probs), 1))
    include = (cum - u * sorted_p + reg) <= q
    include[:, 0] = True
    sets = np.zeros_like(probs, dtype=bool)
    np.put_along_axis(sets, order, include, axis=1)
    return sets


def set_metrics(sets, labels):
    hit = sets[np.arange(len(labels)), labels]
    sizes = sets.sum(axis=1)
    per_class_cov = []
    for c in np.unique(labels):
        per_class_cov.append(hit[labels == c].mean())
    return dict(coverage=float(hit.mean()), mean_size=float(sizes.mean()),
                median_size=float(np.median(sizes)),
                singleton_frac=float((sizes == 1).mean()),
                worst_class_coverage=float(min(per_class_cov)))


# ---------------------------------------------------------------------------
# Statistics across seeds
# ---------------------------------------------------------------------------

def seed_summary(values):
    """Mean, sd and t based 95% CI over seed level values."""
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    mean = v.mean()
    sd = v.std(ddof=1) if n > 1 else 0.0
    if n > 1:
        half = sps.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    else:
        half = np.nan
    return dict(mean=float(mean), sd=float(sd), ci_low=float(mean - half),
                ci_high=float(mean + half), n=n)


def paired_difference(values_a, values_b):
    """Paired seedwise difference a - b with t interval and Cohen's dz."""
    d = np.asarray(values_a, dtype=np.float64) - np.asarray(values_b, dtype=np.float64)
    out = seed_summary(d)
    if len(d) > 1 and d.std(ddof=1) > 0:
        t, p = sps.ttest_rel(values_a, values_b)
        out.update(t=float(t), p=float(p), dz=float(d.mean() / d.std(ddof=1)))
    else:
        out.update(t=np.nan, p=np.nan, dz=np.nan)
    return out


def tost_equivalence(values_a, values_b, margin):
    """Two one sided tests for equivalence of paired seed values within
    +-margin. Returns the larger of the two p values; equivalence holds at
    level 0.05 when p_tost < 0.05, equivalently when the 90% CI of the
    difference lies inside the margin."""
    d = np.asarray(values_a, dtype=np.float64) - np.asarray(values_b, dtype=np.float64)
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return dict(p_tost=0.0 if abs(d.mean()) < margin else 1.0,
                    ci90=(float(d.mean()), float(d.mean())))
    t_low = (d.mean() + margin) / se
    t_high = (d.mean() - margin) / se
    p_low = 1 - sps.t.cdf(t_low, n - 1)
    p_high = sps.t.cdf(t_high, n - 1)
    half = sps.t.ppf(0.95, n - 1) * se
    return dict(p_tost=float(max(p_low, p_high)),
                ci90=(float(d.mean() - half), float(d.mean() + half)))


def holm_correction(pvalues):
    """Holm step down adjusted p values, order preserved."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def paired_bootstrap(metric, arrays_a, arrays_b, n_boot=2000, seed=0):
    """Bootstrap over examples of metric(a) - metric(b), paired by index.
    arrays_* are tuples of per example arrays passed through to metric."""
    rng = np.random.default_rng(seed)
    n = len(arrays_a[0])
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        a = metric(*[x[idx] for x in arrays_a])
        b = metric(*[x[idx] for x in arrays_b])
        diffs.append(a - b)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(mean=float(np.mean(diffs)), ci_low=float(lo), ci_high=float(hi))
