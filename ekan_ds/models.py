"""The matched model family for the 2x2 factorial study.

Every model is encoder -> transform -> head. The encoder is the SimpleCNN
body from the corrected baselines, always trained end to end, identical in
every cell. The transform is the experimental factor (MLP vs one layer KAN,
parameter matched), the head is the other factor (softmax vs prototype DS,
plus the RBF probability control that shares the DS geometry without the
Dempster combination). Nothing about a cell may be defined anywhere else.
"""

import sys
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ds_layers import (Distance_layer, DistanceActivation_layer, Belief_layer,
                       Omega_layer, Dempster_Shafer_module, DM)
from efficient_kan.kan import KANLinear

FEATURE_DIM = 256
TRANSFORM_DIM = 64


class ConvEncoder(nn.Module):
    """SimpleCNN body ending in a shared 256-d representation."""

    def __init__(self, in_channels, spatial):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        flat = 64 * (spatial // 4) ** 2
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(flat, FEATURE_DIM), nn.ReLU())

    def forward(self, x):
        return self.fc(self.conv(x))


class MLPTransform(nn.Module):
    """256 -> width -> 64 with ReLU, the parameter matched MLP control."""

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEATURE_DIM, width), nn.ReLU(),
            nn.Linear(width, TRANSFORM_DIM))

    def forward(self, x):
        return self.net(x)


class KANTransform(nn.Module):
    """One efficient-KAN layer 256 -> 64, optionally behind a LayerNorm.

    One layer on purpose: the audit showed that in the two layer E-KAN most
    second layer inputs fall outside the spline knots, so with a single
    layer the spline activity question stays inspectable.
    """

    def __init__(self, layernorm=True):
        super().__init__()
        self.norm = nn.LayerNorm(FEATURE_DIM) if layernorm else nn.Identity()
        self.kan = KANLinear(FEATURE_DIM, TRANSFORM_DIM)

    def forward(self, x):
        return self.kan(self.norm(x))

    @torch.no_grad()
    def spline_stats(self, x):
        """Occupancy and path magnitude diagnostics for one feature batch."""
        z = self.norm(x)
        grid = self.kan.grid
        in_grid = ((z >= -1) & (z <= 1)).float().mean().item()
        in_knots = ((z >= grid.min()) & (z <= grid.max())).float().mean().item()
        base = F.linear(self.kan.base_activation(z), self.kan.base_weight)
        spline = F.linear(self.kan.b_splines(z).view(z.size(0), -1),
                          self.kan.scaled_spline_weight.view(TRANSFORM_DIM, -1))
        bn = base.norm(dim=-1)
        sn = spline.norm(dim=-1)
        return dict(
            frac_in_grid=in_grid,
            frac_in_knots=in_knots,
            base_norm=bn.mean().item(),
            spline_norm=sn.mean().item(),
            spline_base_ratio=(sn / bn.clamp_min(1e-12)).mean().item(),
            frac_negligible_spline=(sn < 0.01 * bn).float().mean().item(),
            grid_min=grid.min().item(),
            grid_max=grid.max().item(),
        )

    def path_grad_norms(self):
        """Gradient norms of the base and spline parameters, after backward."""
        def norm_of(*tensors):
            total = 0.0
            for t in tensors:
                if t.grad is not None:
                    total += t.grad.pow(2).sum().item()
            return total ** 0.5
        return dict(base_grad_norm=norm_of(self.kan.base_weight),
                    spline_grad_norm=norm_of(self.kan.spline_weight, self.kan.spline_scaler))


class KANBaseTransform(nn.Module):
    """Only the SiLU base path of the KAN layer, the mechanism control.

    If the full KAN does not beat this, whatever it does is not the splines.
    Not parameter matched to the other transforms and not meant to be.
    """

    def __init__(self, layernorm=True):
        super().__init__()
        self.norm = nn.LayerNorm(FEATURE_DIM) if layernorm else nn.Identity()
        self.act = nn.SiLU()
        self.lin = nn.Linear(FEATURE_DIM, TRANSFORM_DIM, bias=False)

    def forward(self, x):
        return self.lin(self.act(self.norm(x)))


class SoftmaxHead(nn.Module):
    kind = 'softmax'

    def __init__(self, in_dim, n_classes):
        super().__init__()
        self.linear = nn.Linear(in_dim, n_classes)

    def forward(self, z):
        return self.linear(z)

    def loss(self, out, labels):
        return F.cross_entropy(out, labels)

    def probs(self, out):
        return F.softmax(out, dim=-1)


class DSHead(nn.Module):
    """Prototype DS head with the corrected closed form combination."""
    kind = 'ds'

    def __init__(self, in_dim, n_classes, n_prototypes=20, nu=0.9, objective='mse'):
        super().__init__()
        if objective not in ('mse', 'nll'):
            raise ValueError(f'unknown DS objective {objective!r}')
        self.ds = Dempster_Shafer_module(in_dim, n_classes, n_prototypes,
                                         combination='closed_form')
        self.dm = DM(num_class=n_classes, nu=nu)
        self.objective = objective
        self.n_classes = n_classes

    def forward(self, z):
        return self.ds(z)

    def loss(self, masses, labels):
        utility = self.dm(masses)
        if self.objective == 'mse':
            onehot = F.one_hot(labels, self.n_classes).to(utility.dtype)
            return F.mse_loss(utility, onehot)
        p = utility / utility.sum(dim=-1, keepdim=True)
        return F.nll_loss(torch.log(p.clamp_min(1e-12)), labels)

    def probs(self, masses):
        # BetP, the pignistic probabilities
        return masses[..., :-1] + masses[..., -1:] / self.n_classes

    def masses_and_conflict(self, z):
        return self.ds.masses_and_conflict(z)


class RBFHead(nn.Module):
    """Prototype RBF control: same distances and memberships as the DS head,
    ordinary mixture normalization instead of Dempster combination. Isolates
    the value of prototype geometry from the value of belief aggregation."""
    kind = 'rbf'

    def __init__(self, in_dim, n_classes, n_prototypes=20):
        super().__init__()
        self.distance = Distance_layer(n_prototypes, in_dim)
        self.activation = DistanceActivation_layer(n_prototypes)
        self.belief = Belief_layer(n_prototypes, n_classes)
        self.n_prototypes = n_prototypes

    def forward(self, z):
        support = self.activation(self.distance(z))
        class_mass = self.belief(support).sum(dim=-2)     # sum over prototypes
        return class_mass                                 # unnormalized scores

    def loss(self, scores, labels):
        return F.nll_loss(torch.log(self.probs(scores).clamp_min(1e-12)), labels)

    def probs(self, scores):
        # The uniform floor keeps the zero support case defined (no prototype
        # active gives uniform probabilities, the honest answer there)
        floor = 1e-8
        p = scores + floor
        return p / p.sum(dim=-1, keepdim=True)


class FactorialModel(nn.Module):
    """encoder -> transform -> head, with a uniform evaluation interface."""

    def __init__(self, encoder, transform, head, cell):
        super().__init__()
        self.encoder = encoder
        self.transform = transform
        self.head = head
        self.cell = cell

    def features(self, x):
        return self.transform(self.encoder(x))

    def forward(self, x):
        return self.head(self.features(x))

    def loss(self, out, labels):
        return self.head.loss(out, labels)

    @torch.no_grad()
    def full_outputs(self, x):
        """Everything evaluation needs in one forward: class probabilities,
        and for DS heads the masses and the weight of conflict."""
        z = self.features(x)
        if self.head.kind == 'ds':
            masses, conflict = self.head.masses_and_conflict(z)
            return dict(probs=self.head.probs(masses), masses=masses,
                        m_omega=masses[..., -1], conflict_weight=conflict,
                        features=z)
        out = self.head(z)
        return dict(probs=self.head.probs(out), masses=None,
                    m_omega=None, conflict_weight=None, features=z,
                    logits=out if self.head.kind == 'softmax' else None)


def build_model(cell, dataset_cfg, mlp_width, n_prototypes=20, nu=0.9,
                ds_objective='mse', kan_layernorm=True):
    """Builds one factorial cell by its id.

    MS, KS, MD, KD are the core cells. MR and KR are the RBF controls, BS
    and BD the KAN base path controls, LIN the plain encoder plus linear
    softmax reference.
    """
    n_classes = dataset_cfg['n_classes']
    encoder = ConvEncoder(dataset_cfg['in_channels'], dataset_cfg['spatial'])
    transforms_by_letter = dict(
        M=lambda: MLPTransform(mlp_width),
        K=lambda: KANTransform(layernorm=kan_layernorm),
        B=lambda: KANBaseTransform(layernorm=kan_layernorm),
    )
    heads_by_letter = dict(
        S=lambda d: SoftmaxHead(d, n_classes),
        D=lambda d: DSHead(d, n_classes, n_prototypes, nu, ds_objective),
        R=lambda d: RBFHead(d, n_classes, n_prototypes),
    )
    if cell == 'LIN':
        return FactorialModel(encoder, nn.Identity(),
                              SoftmaxHead(FEATURE_DIM, n_classes), cell)
    if len(cell) != 2 or cell[0] not in transforms_by_letter or cell[1] not in heads_by_letter:
        raise ValueError(f'unknown cell {cell!r}')
    transform = transforms_by_letter[cell[0]]()
    head = heads_by_letter[cell[1]](TRANSFORM_DIM)
    return FactorialModel(encoder, transform, head, cell)


def count_parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def kan_transform_parameters(layernorm=True):
    return count_parameters(KANTransform(layernorm=layernorm))


def mlp_width_search(target, in_dim=FEATURE_DIM, out_dim=TRANSFORM_DIM, span=3):
    """Finds the MLP width whose transform parameter count is closest to the
    target and returns the neighborhood so the choice is auditable."""
    def params(w):
        return in_dim * w + w + w * out_dim + out_dim
    best = min(range(1, target), key=lambda w: abs(params(w) - target))
    rows = []
    for w in range(best - span, best + span + 1):
        rows.append(dict(width=w, params=params(w),
                         mismatch_pct=100.0 * (params(w) - target) / target))
    return best, rows


@torch.no_grad()
def init_prototype_head(model, loader, device, n_batches=32):
    """Class aware prototype initialization from the untrained transform.

    Collects features from the first n_batches of the seeded train loader,
    assigns per_class prototypes to feature vectors of that class, sets the
    membership beta to favor the source class, and scales the bandwidth to
    the median squared distance. Works for both DS and RBF heads. Returns a
    description dict for the manifest, or None for heads without prototypes.
    """
    head = model.head
    if head.kind == 'ds':
        distance, belief = head.ds.ds1, head.ds.ds2
        activation = head.ds.ds1_activate
        n_prototypes = head.ds.n_prototypes
        n_classes = head.ds.n_classes
    elif head.kind == 'rbf':
        distance, belief = head.distance, head.belief
        activation = head.activation
        n_prototypes = head.n_prototypes
        n_classes = belief.num_class
    else:
        return None
    model.eval()
    feats, labels = [], []
    for i, (xb, yb) in enumerate(loader):
        if i >= n_batches:
            break
        feats.append(model.features(xb.to(device)))
        labels.append(yb.to(device))
    z = torch.cat(feats)
    y = torch.cat(labels)
    per_class = n_prototypes // n_classes
    if per_class == 0:
        raise ValueError(f'{n_prototypes} prototypes cannot cover {n_classes} classes')
    protos, betas = [], []
    for c in range(n_classes):
        zc = z[y == c]
        if len(zc) < per_class:
            raise RuntimeError(f'class {c} has only {len(zc)} examples in the init batches')
        protos.append(zc[:per_class])
        b = torch.full((per_class, n_classes), 0.1)
        b[:, c] = 1.0
        betas.append(b)
    distance.w.data.copy_(torch.cat(protos))
    belief.beta.data.copy_(torch.cat(betas).t().to(device))
    d2 = distance(z[:2048])
    nn.init.constant_(activation.eta.weight, float(1.0 / d2.median().clamp_min(1e-6).sqrt()))
    model.train()
    return dict(source='first %d train batches in seed order' % n_batches,
                per_class=per_class, n_examples=int(len(z)))
