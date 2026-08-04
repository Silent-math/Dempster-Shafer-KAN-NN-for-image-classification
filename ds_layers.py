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
        u = torch.div(beta, beta_sum)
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


def combine_masses_closed_form(mass_with_omega, return_conflict=False):
    """Combines the per prototype mass functions in one vectorized pass.

    mass_with_omega has shape (..., n_prototypes, num_class + 1), last column
    m_i(Omega). Because every focal element is a singleton or Omega, the
    conjunctive rule has the closed form

        mu(Omega)   = prod_i m_i(Omega)
        mu({w_j})   = prod_i (m_i({w_j}) + m_i(Omega)) - mu(Omega)

    computed here in the log domain and in double precision, since with
    hundreds of prototypes the products underflow float32 (typical trained
    values reach 1e-22). The normalized result equals Dempster_layer followed
    by DempsterNormalize_layer (checked by the unit tests) at a fraction of
    the cost: the iterative layer launches one combination step per prototype
    while this is a single reduction.

    With return_conflict=True it also returns Shafer's weight of conflict
    log(1 / (1 - kappa)) per sample, where kappa is the mass the unnormalized
    rule assigns to the empty set. The iterative implementation discards this
    quantity at every renormalization step, yet it is an uncertainty signal
    in its own right: it separates "the prototypes disagree" from "no
    prototype speaks", which the ignorance mass alone cannot.
    """
    dtype = mass_with_omega.dtype
    masses = mass_with_omega.double()
    tiny = torch.finfo(torch.float64).tiny
    singletons = masses[..., :-1]
    omega = masses[..., -1:]
    log_s_plus_o = torch.log((singletons + omega).clamp_min(tiny)).sum(dim=-2)
    log_o = torch.log(omega.clamp_min(tiny)).sum(dim=-2)
    # mu_j = exp(log_s_plus_o) - exp(log_o), factored to avoid cancellation
    mu_singletons = torch.exp(log_o) * torch.expm1(log_s_plus_o - log_o)
    mu = torch.cat([mu_singletons, torch.exp(log_o)], dim=-1)
    total = mu.sum(dim=-1, keepdim=True).clamp_min(tiny)
    normalized = (mu / total).to(dtype)
    if return_conflict:
        conflict_weight = (-torch.log(total.squeeze(-1))).to(dtype)
        return normalized, conflict_weight
    return normalized


class Dempster_Shafer_module(nn.Module):
    """Full evidential module: features -> masses over classes + Omega.

    combination='iterative' reproduces the original layer stack step by step;
    'closed_form' computes the same normalized masses in one log domain pass
    (much faster for hundreds of prototypes). Both share the same parameters,
    so checkpoints load into either.
    """
    def __init__(self, n_feature_maps, n_classes, n_prototypes, combination='iterative'):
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
        self.nu = nu
        self.num_class = num_class

    def forward(self, inputs):
        return inputs[..., :-1] + (1 - self.nu) * inputs[..., -1:]
