"""Uncertainty measures and set valued decisions on Dempster-Shafer outputs.

Every function takes the normalized output of the evidential module: a tensor
of masses with shape (..., K + 1) whose last column is the ignorance mass
m(Omega). Softmax classifiers enter the same machinery through
probs_to_masses, which treats the class probabilities as a Bayesian mass
function (m(Omega) = 0). That way evidential and softmax models can be
evaluated under identical decision rules, which is the point of the set
valued experiments.

The decision framework follows Denoeux (2019): an act is "predict the set
A of classes", its utility under true class w is u(A, w) = f(|A|) * 1{w in A}
where f is a decreasing imprecision discount with f(1) = 1, and the act is
scored by its lower (pessimistic), upper (optimistic) or pignistic expected
utility. For masses whose focal elements are singletons and Omega these
expectations only depend on the total singleton mass inside A, so for every
set size k the best candidate is the k classes with the largest masses and
the search over all 2^K subsets reduces to a search over K sizes.

The u65 / u80 utilities of Zaffalon, Corani and Maua (2012) are provided both
as decision discounts and as evaluation metrics for set valued predictions.
"""

import math

import torch


# ---------------------------------------------------------------------------
# Adapters and basic measures
# ---------------------------------------------------------------------------

def probs_to_masses(probs):
    """Bayesian mass function from class probabilities: m(Omega) = 0."""
    omega = probs.new_zeros(probs.shape[:-1] + (1,))
    return torch.cat([probs, omega], dim=-1)


def num_classes(masses):
    return masses.shape[-1] - 1


def ignorance(masses):
    """m(Omega), the explicit ignorance mass."""
    return masses[..., -1]


def singleton_beliefs(masses):
    """Bel({w_j}) = m({w_j}) for singleton + Omega mass functions."""
    return masses[..., :-1]


def singleton_plausibilities(masses):
    """Pl({w_j}) = m({w_j}) + m(Omega)."""
    return masses[..., :-1] + masses[..., -1:]


def pignistic(masses):
    """BetP(w_j) = m({w_j}) + m(Omega) / K."""
    return masses[..., :-1] + masses[..., -1:] / num_classes(masses)


def pignistic_entropy(masses):
    """Shannon entropy of the pignistic probabilities, in bits."""
    p = pignistic(masses).clamp_min(1e-12)
    return -(p * torch.log2(p)).sum(dim=-1)


def nonspecificity(masses):
    """N(m) = sum_A m(A) log2 |A| = m(Omega) log2 K for this structure."""
    return masses[..., -1] * math.log2(num_classes(masses))


def weight_to_kappa(conflict_weight):
    """Raw conflict kappa from Shafer's weight of conflict -log(1 - kappa)."""
    return -torch.expm1(-conflict_weight)


def set_belief(masses, subset):
    """Bel(A) for an arbitrary subset given as a boolean mask over classes.

    With singleton + Omega focal sets, Bel(A) is the singleton mass inside A,
    plus m(Omega) only when A is the whole frame. Bel(empty) = 0.
    """
    mask = subset.bool()
    inside = (masses[..., :-1] * mask.to(masses.dtype)).sum(dim=-1)
    return inside + masses[..., -1] * mask.all(dim=-1).to(masses.dtype)


def set_plausibility(masses, subset):
    """Pl(A) for an arbitrary subset given as a boolean mask over classes.

    Every nonempty A intersects Omega, so Pl(A) adds m(Omega) whenever A has
    at least one class. Pl(empty) = 0.
    """
    mask = subset.bool()
    inside = (masses[..., :-1] * mask.to(masses.dtype)).sum(dim=-1)
    return inside + masses[..., -1] * mask.any(dim=-1).to(masses.dtype)


# ---------------------------------------------------------------------------
# Imprecision discounts
# ---------------------------------------------------------------------------

def imprecision_discount(kind, n_classes):
    """Returns the vector f(k) for k = 1..K as a tensor.

    'u65' and 'u80' are the utility discounted accuracies of Zaffalon et al.
    (2012): f(k) = 1.6/k - 0.6/k^2 and f(k) = 2.2/k - 1.2/k^2. 'geometric'
    with parameter g in (0, 1] uses f(k) = g^(k-1): each extra class in the
    prediction multiplies the utility of a hit by g, so g close to one
    tolerates imprecision and g close to zero forces single class outputs.
    """
    k = torch.arange(1, n_classes + 1, dtype=torch.float64)
    if kind == 'u65':
        return (1.6 / k - 0.6 / k ** 2)
    if kind == 'u80':
        return (2.2 / k - 1.2 / k ** 2)
    if isinstance(kind, tuple) and kind[0] == 'geometric':
        g = float(kind[1])
        if not 0.0 < g <= 1.0:
            raise ValueError(f'geometric discount needs g in (0, 1], got {g}')
        return torch.pow(torch.tensor(g, dtype=torch.float64), k - 1)
    raise ValueError(f'unknown discount {kind!r}')


# ---------------------------------------------------------------------------
# Set valued decisions
# ---------------------------------------------------------------------------

def decide_sets(masses, discount, attitude='pignistic', hurwicz_rho=0.5):
    """Expected utility maximizing set prediction for every sample.

    masses: (..., K + 1) normalized evidential output (or probs_to_masses of
    a softmax). discount: argument for imprecision_discount. attitude:
    'pessimistic' scores a set A by f(|A|) Bel(A), 'optimistic' by
    f(|A|) Pl(A), 'pignistic' by f(|A|) BetP(A), 'hurwicz' by the convex
    combination rho * lower + (1 - rho) * upper.

    Returns (sets, sizes): sets is a boolean tensor (..., K) marking the
    predicted classes, sizes the chosen |A|. Because the utility only counts
    membership, the best size k set is always the top k singleton masses, so
    the argmax over subsets reduces to an argmax over k.
    """
    K = num_classes(masses)
    f = imprecision_discount(discount, K).to(masses.device)
    sing = masses[..., :-1].double()
    omega = masses[..., -1:].double()

    sorted_mass, order = torch.sort(sing, dim=-1, descending=True)
    cum = torch.cumsum(sorted_mass, dim=-1)              # singleton mass in A_k
    pl = cum + omega                                     # Pl(A_k) = sum + m(Omega)
    betp = cum + omega * torch.arange(1, K + 1, device=masses.device) / K
    # Bel(A_k) = singleton mass inside A_k, except Bel(Omega) = 1
    bel = torch.cat([cum[..., :-1], cum[..., -1:] + omega], dim=-1)

    if attitude == 'pessimistic':
        score = f * bel
    elif attitude == 'optimistic':
        score = f * pl
    elif attitude == 'pignistic':
        score = f * betp
    elif attitude == 'hurwicz':
        score = f * (hurwicz_rho * bel + (1 - hurwicz_rho) * pl)
    else:
        raise ValueError(f'unknown attitude {attitude!r}')

    best_k = score.argmax(dim=-1)                        # 0-indexed: size k+1
    sizes = best_k + 1
    ranks = torch.arange(K, device=masses.device).expand_as(sing)
    member_sorted = ranks <= best_k.unsqueeze(-1)
    sets = torch.zeros_like(sing, dtype=torch.bool)
    sets.scatter_(-1, order, member_sorted)
    return sets, sizes


def cumulative_mass_sets(masses, p, use='pignistic'):
    """Smallest top k set whose cumulative score reaches p (top-p style).

    use='pignistic' accumulates BetP, use='plausibility' accumulates
    singleton masses until Bel + m(Omega) >= p, so the ignorance mass counts
    towards the target once instead of per class.
    """
    K = num_classes(masses)
    sing = masses[..., :-1].double()
    omega = masses[..., -1:].double()
    if use == 'pignistic':
        scores = sing + omega / K
        cum = torch.cumsum(torch.sort(scores, dim=-1, descending=True).values, dim=-1)
    elif use == 'plausibility':
        cum = torch.cumsum(torch.sort(sing, dim=-1, descending=True).values, dim=-1) + omega
    else:
        raise ValueError(f'unknown use {use!r}')
    order = torch.sort(sing + omega / K, dim=-1, descending=True).indices
    reached = cum >= p
    # first index reaching p; if never reached, take the full set
    first = torch.where(reached.any(dim=-1),
                        reached.double().argmax(dim=-1),
                        torch.full(reached.shape[:-1], K - 1, device=masses.device))
    ranks = torch.arange(K, device=masses.device).expand_as(sing)
    member_sorted = ranks <= first.unsqueeze(-1)
    sets = torch.zeros_like(sing, dtype=torch.bool)
    sets.scatter_(-1, order, member_sorted)
    return sets, first + 1


# ---------------------------------------------------------------------------
# Evaluation of set valued predictions
# ---------------------------------------------------------------------------

def evaluate_sets(sets, labels):
    """Coverage, size and utility discounted accuracy of set predictions.

    sets: boolean (N, K), labels: (N,). Returns a dict with: coverage (the
    truth is in the set), mean_size, singleton_frac, accuracy_singletons
    (precise accuracy on the samples answered with one class), u65 and u80.
    """
    N, K = sets.shape
    hit = sets.gather(-1, labels.view(-1, 1)).squeeze(-1)
    sizes = sets.sum(dim=-1)
    singleton = sizes == 1
    f65 = imprecision_discount('u65', K).to(sets.device)
    f80 = imprecision_discount('u80', K).to(sets.device)
    u65 = torch.where(hit, f65[sizes - 1], torch.zeros_like(f65[sizes - 1]))
    u80 = torch.where(hit, f80[sizes - 1], torch.zeros_like(f80[sizes - 1]))
    return dict(
        coverage=hit.double().mean().item(),
        mean_size=sizes.double().mean().item(),
        singleton_frac=singleton.double().mean().item(),
        accuracy_singletons=(hit & singleton).sum().item() / max(singleton.sum().item(), 1),
        u65=u65.mean().item(),
        u80=u80.mean().item(),
    )
