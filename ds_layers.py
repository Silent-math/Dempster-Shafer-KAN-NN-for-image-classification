"""Evidential (Dempster-Shafer) layers used by the E-KAN model.

PyTorch port of the prototype based evidential classifier of Denoeux (2000),
following the layer decomposition used by Tong, Xu and Denoeux (2021).
The module maps a feature vector to a mass function over the classes plus an
explicit ignorance mass m(Omega), combining one mass function per prototype
with the unnormalized Dempster rule.
"""

import torch
import torch.nn as nn


class Distance_layer(nn.Module):
    """Squared Euclidean distance between the input and each prototype.

    The prototypes are stored as the weight of a bias-free linear layer so
    they get the standard kaiming uniform initialization.
    """
    def __init__(self, n_prototypes, n_feature_maps):
        super(Distance_layer, self).__init__()
        self.w = nn.Linear(in_features=n_feature_maps, out_features=n_prototypes, bias=False).weight
        self.n_prototypes = n_prototypes

    def forward(self, inputs):
        # ||x - w||^2 = ||x||^2 + ||w||^2 - 2 x.w, computed for all prototypes
        # at once. The clamp removes small negatives from cancellation.
        d2 = (
            inputs.pow(2).sum(dim=-1, keepdim=True)
            + self.w.pow(2).sum(dim=-1)
            - 2.0 * inputs @ self.w.t()
        )
        return d2.clamp_min(0)


class DistanceActivation_layer(nn.Module):
    """Support of each prototype: si = alpha_i * exp(-gamma_i * di^2).

    gamma_i = eta_i^2 keeps the bandwidth positive and alpha_i = sigmoid(xi_i)
    keeps the maximum support in (0, 1). Both eta and xi are trainable.
    In the thesis notation alpha is tau.
    """
    def __init__(self, n_prototypes, init_alpha=0, init_gamma=0.1):
        super(DistanceActivation_layer, self).__init__()
        self.eta = nn.Linear(in_features=n_prototypes, out_features=1, bias=False)
        self.xi = nn.Linear(in_features=n_prototypes, out_features=1, bias=False)
        nn.init.constant_(self.eta.weight, init_gamma)
        nn.init.constant_(self.xi.weight, init_alpha)
        self.n_prototypes = n_prototypes

    def forward(self, inputs):
        gamma = torch.square(self.eta.weight)
        alpha = torch.sigmoid(self.xi.weight)
        si = torch.exp(-gamma * inputs) * alpha
        return si


class Belief_layer(nn.Module):
    """Distributes the support of each prototype over the classes.

    h_ij = beta_ij^2 / sum_k beta_ik^2 so that the class memberships of each
    prototype sum to one, then m_i({w_j}) = h_ij * s_i.
    """
    def __init__(self, n_prototypes, num_class):
        super(Belief_layer, self).__init__()
        self.beta = nn.Linear(in_features=n_prototypes, out_features=num_class, bias=False).weight
        self.num_class = num_class

    def forward(self, inputs):
        beta = torch.square(self.beta)
        beta_sum = torch.sum(beta, dim=0, keepdim=True)
        # If every beta of a prototype is exactly zero the ratio is 0/0. The
        # limit of h along beta -> 0 uniformly is the uniform membership, so
        # that is the defined value there. The denominator is masked before
        # the division so the unused branch cannot poison gradients with NaN.
        zero_row = beta_sum == 0
        safe_sum = torch.where(zero_row, torch.ones_like(beta_sum), beta_sum)
        u = torch.where(zero_row, torch.full_like(beta, 1.0 / self.num_class), beta / safe_sum)
        # (num_class, n_prototypes) x (batch, n_prototypes) -> (batch, n_prototypes, num_class)
        mass_prototype = torch.einsum('cp,b...p->b...pc', u, inputs)
        return mass_prototype


class Omega_layer(nn.Module):
    """Appends the ignorance mass of each prototype: m_i(Omega) = 1 - s_i."""
    def __init__(self, n_prototypes, num_class):
        super(Omega_layer, self).__init__()
        self.n_prototypes = n_prototypes
        self.num_class = num_class

    def forward(self, inputs):
        mass_omega_sum = 1 - torch.sum(inputs, -1, keepdim=True)
        mass_with_omega = torch.cat([inputs, mass_omega_sum], -1)
        return mass_with_omega


class Dempster_layer(nn.Module):
    """Combines the per prototype mass functions with the conjunctive rule.

    Since all focal elements are singletons or Omega, one combination step is
    mu({w_j}) = mu1({w_j}) * mu2({w_j}) + mu1({w_j}) * mu2(Omega)
              + mu1(Omega) * mu2({w_j})
    mu(Omega) = mu1(Omega) * mu2(Omega)
    """
    def __init__(self, n_prototypes, num_class):
        super(Dempster_layer, self).__init__()
        self.n_prototypes = n_prototypes
        self.num_class = num_class

    def forward(self, inputs):
        m1 = inputs[..., 0, :]
        omega1 = torch.unsqueeze(inputs[..., 0, -1], -1)
        for i in range(self.n_prototypes - 1):
            m2 = inputs[..., (i + 1), :]
            omega2 = torch.unsqueeze(inputs[..., (i + 1), -1], -1)
            combine1 = torch.mul(m1, m2)
            combine2 = torch.mul(m1, omega2)
            combine3 = torch.mul(omega1, m2)
            combine1_2 = combine1 + combine2
            combine2_3 = combine1_2 + combine3
            # The three products above put omega1*omega2 into the Omega column
            # three times (m1*m2, m1*omega2 and omega1*m2 all contain it), so
            # the column is rebuilt with the correct single product
            omega_next = omega1 * omega2
            combine2_3 = torch.cat([combine2_3[..., :-1], omega_next], -1)
            # Renormalizing at every step only rescales the mass function; the
            # combination is linear in each argument, so the final normalized
            # result is unchanged and the products cannot underflow
            combine2_3 = combine2_3 / torch.sum(combine2_3, dim=-1, keepdim=True)
            m1 = combine2_3
            omega1 = torch.unsqueeze(combine2_3[..., -1], -1)
        return m1


class DempsterNormalize_layer(nn.Module):
    """Normalizes the combined masses so they sum to one."""
    def __init__(self):
        super(DempsterNormalize_layer, self).__init__()

    def forward(self, inputs):
        mass_combine_normalize = inputs / torch.sum(inputs, dim=-1, keepdim=True)
        return mass_combine_normalize


def log1mexp(x):
    """log(1 - exp(x)) for x <= 0, with the standard two branch split.

    Below log(1/2) the direct log1p(-exp(x)) is accurate; near zero the
    expm1 form is. At x = 0 the result is -inf, which is the correct limit.
    """
    log_half = -0.6931471805599453
    lower = torch.log1p(-torch.exp(torch.clamp(x, max=log_half)))
    upper = torch.log(-torch.expm1(torch.clamp(x, min=log_half)))
    return torch.where(x < log_half, lower, upper)


def combine_masses_closed_form(mass_with_omega, return_conflict=False,
                               on_total_conflict='raise'):
    """Combines the per prototype mass functions in one vectorized pass.

    mass_with_omega has shape (..., n_prototypes, num_class + 1), last column
    m_i(Omega). Because every focal element is a singleton or Omega, the
    conjunctive rule has the closed form

        mu(Omega)   = prod_i m_i(Omega)
        mu({w_j})   = prod_i (m_i({w_j}) + m_i(Omega)) - mu(Omega)

    Everything runs in the log domain and in double precision: with hundreds
    of prototypes the products underflow float32 (trained values reach 1e-22
    and far below). Writing a_j = sum_i log(m_ij + o_i) and b = sum_i log o_i,
    the singleton term is a_j + log1mexp(b - a_j), which never leaves the log
    domain, and the result is normalized with logsumexp before the single
    final exponential. a_j >= b always holds, and a_j == b (a class no
    prototype supports at all) gives an exact zero mass. Zero Omega masses
    are representable too, but their gradient is undefined; inside
    Dempster_Shafer_module o_i > 0 always holds because the support is
    sigmoid bounded below one.

    Under Dempster's rule total conflict (every product zero) has no defined
    normalization. on_total_conflict='raise' fails loudly, 'nan' returns NaN
    for the affected rows. Nothing is clamped into a plausible looking value.

    With return_conflict=True also returns Shafer's weight of conflict
    -log(1 - kappa) per sample, where kappa is the mass the unnormalized rule
    puts on the empty set. It separates "the prototypes disagree" from "no
    prototype speaks", which the ignorance mass alone cannot.
    """
    if on_total_conflict not in ('raise', 'nan'):
        raise ValueError(f'unknown on_total_conflict {on_total_conflict!r}')
    dtype = mass_with_omega.dtype
    masses = mass_with_omega.double()
    singletons = masses[..., :-1]
    omega = masses[..., -1:]
    a = torch.log(singletons + omega).sum(dim=-2)     # log prod (m_ij + o_i)
    b = torch.log(omega).sum(dim=-2)                  # log prod o_i
    diff = b - a
    # a == b means zero singleton mass; a == -inf makes diff NaN. Both cases
    # get an exact -inf through the mask, and the masked diff keeps the
    # untaken log1mexp branch finite so it cannot leak NaN into gradients.
    degenerate = (diff == 0) | torch.isnan(diff)
    diff_safe = torch.where(degenerate, torch.full_like(diff, -1.0), diff)
    neg_inf = torch.full_like(a, float('-inf'))
    log_mu_singletons = torch.where(degenerate, neg_inf, a + log1mexp(diff_safe))
    log_mu = torch.cat([log_mu_singletons, b], dim=-1)
    log_total = torch.logsumexp(log_mu, dim=-1, keepdim=True)
    total_conflict = torch.isneginf(log_total)
    if total_conflict.any():
        if on_total_conflict == 'raise':
            raise ValueError(
                'total conflict: the combined mass is zero on every focal set '
                'and Dempster normalization is undefined')
        log_total = torch.where(total_conflict, torch.full_like(log_total, float('nan')),
                                log_total)
    normalized = torch.exp(log_mu - log_total).to(dtype)
    if return_conflict:
        # The inputs are normalized mass functions, so the unnormalized
        # combined mass on nonempty sets is exactly 1 - kappa and the weight
        # is nonnegative; the clamp only removes rounding noise around zero
        conflict_weight = (-log_total.squeeze(-1)).clamp_min(0).to(dtype)
        return normalized, conflict_weight
    return normalized


def validate_masses(masses, n_classes=None):
    """Checks that a tensor is a batch of valid singleton + Omega masses.

    Raises ValueError on wrong shape, non finite values, negative masses or
    rows that do not sum to one. Meant for public boundaries and tests, not
    for the inner training loop.
    """
    if masses.dim() < 1 or masses.shape[-1] < 2:
        raise ValueError(f'expected shape (..., K + 1) with K >= 1, got {tuple(masses.shape)}')
    if n_classes is not None and masses.shape[-1] != n_classes + 1:
        raise ValueError(f'expected {n_classes + 1} columns, got {masses.shape[-1]}')
    if not torch.isfinite(masses).all():
        raise ValueError('masses contain NaN or infinite values')
    if (masses < 0).any():
        raise ValueError('masses contain negative values')
    sums = masses.sum(dim=-1)
    if not torch.allclose(sums, torch.ones_like(sums), atol=1e-4):
        raise ValueError('mass rows do not sum to one')


class Dempster_Shafer_module(nn.Module):
    """Full evidential module: features -> masses over classes + Omega.

    combination='closed_form' (the default, used by every core model)
    computes the normalized masses in one stable log domain pass;
    'iterative' reproduces the original layer stack step by step and is kept
    as a cross check. Both share the same parameters, so checkpoints load
    into either, and the unit tests verify they agree on their shared domain.
    """
    def __init__(self, n_feature_maps, n_classes, n_prototypes, combination='closed_form'):
        super(Dempster_Shafer_module, self).__init__()
        self.n_prototypes = n_prototypes
        self.n_classes = n_classes
        self.n_feature_maps = n_feature_maps
        self.combination = combination
        self.ds1 = Distance_layer(n_prototypes=self.n_prototypes, n_feature_maps=self.n_feature_maps)
        self.ds1_activate = DistanceActivation_layer(n_prototypes=self.n_prototypes)
        self.ds2 = Belief_layer(n_prototypes=self.n_prototypes, num_class=self.n_classes)
        self.ds2_omega = Omega_layer(n_prototypes=self.n_prototypes, num_class=self.n_classes)
        self.ds3_dempster = Dempster_layer(n_prototypes=self.n_prototypes, num_class=self.n_classes)
        self.ds3_normalize = DempsterNormalize_layer()

    def prototype_masses(self, inputs):
        """Per prototype mass functions, shape (batch, n_prototypes, K + 1)."""
        distances = self.ds1(inputs)
        support = self.ds1_activate(distances)
        mass_prototypes = self.ds2(support)
        return self.ds2_omega(mass_prototypes)

    def forward(self, inputs):
        mass_prototypes_omega = self.prototype_masses(inputs)
        if self.combination == 'closed_form':
            return combine_masses_closed_form(mass_prototypes_omega)
        mass_dempster = self.ds3_dempster(mass_prototypes_omega)
        mass_normalized = self.ds3_normalize(mass_dempster)
        return mass_normalized

    def masses_and_conflict(self, inputs):
        """Normalized masses plus the per sample weight of conflict."""
        mass_prototypes_omega = self.prototype_masses(inputs)
        return combine_masses_closed_form(mass_prototypes_omega, return_conflict=True)


class DM(nn.Module):
    """Expected utility layer for precise decisions (Tong's DM layer).

    out_j = m({w_j}) + (1 - nu) * m(Omega). The utility of choosing class j is
    1 if the true class is j and (1 - nu) under total ignorance, so nu acts as
    a pessimism index. The Omega column is dropped from the output. Since the
    same amount is added to every class, the layer never changes the argmax,
    it only rescales the loss.
    """
    def __init__(self, num_class, nu=0.9):
        super(DM, self).__init__()
        if not 0.0 <= nu <= 1.0:
            raise ValueError(f'nu must lie in [0, 1], got {nu}')
        self.nu = nu
        self.num_class = num_class

    def forward(self, inputs):
        return inputs[..., :-1] + (1 - self.nu) * inputs[..., -1:]
