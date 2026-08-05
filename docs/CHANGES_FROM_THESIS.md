# Changes with respect to the thesis code

This repository is a rewrite of the code that accompanied the thesis
"Transfer Learning in Image Classification Using Dempster-Shafer Layers"
(UTFSM, October 2024). The experimental design is the same: same models, same
datasets, same optimizer family, same epoch budgets. What changed is that the
bugs found while rewriting the original code are fixed, the protocol is
sound, and the uncertainty experiments that motivate the evidential layer
actually exist. This document records every deviation so the paper can cite
the code without surprises.

## Bug fixes in the training code

| Original problem | What this repo does |
|---|---|
| `OneCycleLR` was built with `steps_per_epoch=len(train_loader)` but stepped once per epoch in all six transfer notebooks. The learning rate stayed at about `max_lr / 25` (4e-5) for the whole run. Baselines stepped correctly, so the comparison was uneven. | `scheduler.step()` runs inside the batch loop for every model. The notebooks plot the recorded learning rate so the one cycle shape can be verified after each run. |
| The MNIST version of SimpleCNN in the original code ended in `Linear(256, 128)`: 128 logits for 10 classes. The recorded run and the thesis param count (824,458) correspond to `Linear(256, 10)`, so the delivered file no longer matched the recorded run. | `Linear(256, 10)`, matching the thesis numbers. |
| MNIST transfer pipelines used `RandomHorizontalFlip`, which turns 2, 3, 5, 7 and 9 into invalid digits. | Small random rotations (10 degrees), same as the baselines. |
| MNIST transfer pipelines normalized with MNIST statistics on three replicated channels, while the frozen backbone expects ImageNet statistics (the CIFAR-10 notebooks used them correctly). | ImageNet statistics after `Grayscale(3)`. |
| CIFAR-10 baselines normalized with CIFAR-100 statistics. | CIFAR-10 statistics (0.4914, 0.4822, 0.4465) / (0.2470, 0.2435, 0.2616). |
| EfficientNetKAN configured its scheduler for 10 epochs but trained 5. | Scheduler epochs always equal training epochs. |
| Weight decay was 1e-2 for E-KAN but 1e-4 for its two ablations and the baselines. | 1e-4 for every model. |
| The DM layer hardcoded `device=torch.device('cuda')`, crashing CPU only runs. | The layer is a pure tensor expression, device free. |
| The whole model was put in train mode during training, so the "frozen" backbone kept dropout active and its batch norm running statistics drifted towards the target dataset every epoch. | Backbone parameters are frozen, the backbone forward runs under `torch.no_grad()`, and the backbone stays in eval mode always (the model classes override `train()`). |

## Fixes in the Dempster-Shafer layers (`ds_layers.py`)

| Original problem | What this repo does |
|---|---|
| The iterative Dempster combination accumulated `mu(Omega) * m_i(Omega)` three times into the Omega column (it appears in each of the three products that build the update). Checked numerically: for masses (0.3, 0.2, 0.5) and (0.1, 0.6, 0.3) the old code returned (0.155, 0.436, 0.409) instead of (0.2125, 0.6, 0.1875). Class accuracies still trained, but m(Omega) had no evidential meaning. | The Omega column keeps the single product. `tests/test_ds_layers.py` checks the layer against a hand computed example and against the closed form of the conjunctive rule, and checks order invariance. The per step renormalization is kept because it only rescales the mass function and prevents underflow. |
| The activation divided every support s_i by the per sample maximum, which is not in the thesis equations (inherited from Tong's code). The strongest prototype always had full support. | Removed. The activation is exactly `s_i = sigmoid(xi_i) * exp(-eta_i^2 * d_i^2)` as written in the thesis. |
| The distance layer looped over 200 prototypes in Python. | One vectorized quadratic expansion, verified equivalent by a test. |
| Prototypes started from kaiming uniform noise, so every distance was large, the supports started near zero and the evidential heads learned slowly (the removed max normalization used to mask this). | Denoeux style initialization: before training, the prototypes are set to feature vectors from the first training batches. On a 4000 sample MNIST check this doubled the accuracy reached after two epochs. |

## Protocol changes

| Original problem | What this repo does |
|---|---|
| The "validation" loader of every notebook was the official test set, and the best checkpoint was selected on it. | A 10% validation split is carved from train with a fixed seed and shared by all experiments. Selection happens on it, test is evaluated once per run. |
| No seeds anywhere, single run per model, and the original usage notes warned that results moved between runs. | Each experiment fixes its seed and the seed list is a config constant, so runs are repeatable and the tables can aggregate over several seeds. Every per seed row is saved to CSV. |
| MLPKAN and CNNKAN appear in the thesis tables but their code was not in the delivered folders. | CNNKAN was recovered exactly: keeping the SimpleCNN convolutions and first linear layer and replacing the classifier with a KAN [256, 128, 10] reproduces both thesis param counts (1,162,368 and 1,408,704). MLPKAN could not be reverse engineered (no KAN architecture matches 298,176 / 591,040 with the shared remainder 197,696), so it is recreated by analogy: Linear + ReLU + KAN [128, 64, 10]. Its param counts differ from the thesis table and the paper must say so. |
| Uncertainty and interpretability were claimed but never measured. | Both notebooks end with accuracy-rejection curves, expected calibration error with reliability diagrams, and OOD detection (FashionMNIST for the MNIST model, MNIST for the CIFAR-10 model) using m(Omega) as the score. |

## Mathematical errors in the thesis text

These do not affect the code (which never used the wrong formulas), but any
paper reusing thesis derivations must not inherit them.

* Thesis p. 5 (PDF p. 12) states the complement theorem as
  `Bel(A) = 1 - Pl(A)`. The correct identity is `Bel(A) = 1 - Pl(A^c)`,
  and the proof given also relies on a false set equivalence.
  `ds_uncertainty.set_belief` / `set_plausibility` implement the correct
  relation and a test checks it on every subset of a five class frame.
* Thesis p. 43 (PDF p. 50) derives the normalization derivative with the
  wrong numerator in the off diagonal terms. The implementation uses
  autograd, so nothing inherited the error, but the derivation cannot be
  copied into a paper.
* The Kolmogorov-Arnold theorem statement and the B-spline discussion have
  several slips (bases are nonnegative, univariate and locally supported,
  and generally do not interpolate their control points). A paper should
  cite a standard statement instead of the thesis version.

## Scope of the implemented mass functions

The learned focal elements are the singletons and Omega, nothing else. In
particular `Bel({j}) = m_j`, `Pl({j}) = m_j + m(Omega)`, and every class
ranking (belief, plausibility, pignistic) coincides. The model cannot put
mass on a pair like {cat, dog}. A set valued prediction is a decision act
computed from the mass function afterwards, not a learned focal set, so the
paper must say "set valued prediction", never "the model learns subset
masses". The quantity `-log(1 - kappa)` returned next to the masses is
Shafer's weight of conflict; calling it just "conflict" confuses it with
kappa itself.

## Wording the paper must align with the code

* The thesis says decisions use the pignistic transform, the code uses Tong's
  DM utility layer with nu = 0.9. For 10 classes and nu = 1 - 1/10 the DM
  utilities are exactly the pignistic probabilities, so the two formulations
  coincide here; the paper should present one and mention the other.
* The thesis states L1 regularization on the KAN weights and, later, that no
  regularization is used. The code uses only AdamW weight decay
  (`regularization_loss()` exists in the vendored kan.py but is never added
  to the loss). The paper should state weight decay only.
* The thesis describes dynamic spline grid updates. `update_grid()` is never
  called; the grid is fixed. Note the geometry precisely: with grid size 5,
  order 3 and range [-1, 1] the knots extend past the nominal interval to
  [-2.2, 2.2], so "inside the grid" and "inside the padded knot support" are
  different regions and both must be measured. The repo adds a `LayerNorm`
  before the KAN, but the 2026 audit measured that it does not put most
  features inside [-1, 1] (it increased the outside fraction on the cached
  backbone features), and on the two layer E-KAN most second layer inputs
  fall outside even the padded support, where only the SiLU base path is
  active. So no claim that normalization makes the splines active is
  allowed until the occupancy logging and the base path ablation in the
  factorial study say so.
* The thesis beta denominator on p. 41 has an index typo: it must be
  sum over k of (beta_k^i)^2.
* Thesis Table 3.2 has the MNIST rows of EfficientNetKAN and Evidential
  EfficientNet swapped (accuracy and params). The correct pairing follows
  from the parameter counts: KAN head 92.13% / 3,302,400 and DS head
  93.89% / 258,400.
* The backward pass equations of thesis section 3.1.1 are expository. The
  implementation uses autograd. Present them as analysis or drop them.

## Other differences

* The backbone comes from torchvision (`efficientnet_b0`, IMAGENET1K_V1
  weights) instead of the unmaintained `efficientnet_pytorch`. Same
  architecture and equivalent weights, and setting `classifier = Identity`
  also removes the head dropout cleanly.
* The two dataset folders of the original code duplicated `ds_layer.py` and
  `efficient_kan/`. There is now a single copy at the repository root.
* Gradient clipping (norm 1.0) applies to every model, not only the
  baselines.
* The LayerNorm before the KAN adds 2,560 trainable parameters to
  EfficientNetKAN and E-KAN, so parameter counts differ slightly from the
  thesis table.
* requirements.txt is now cross platform and minimal (the original one
  pinned Windows only packages).

## Expected consequences for the results

All transfer numbers in the thesis were produced with the scheduler bug, and
on MNIST also with label destroying augmentation and the wrong input
statistics. After the fixes the transfer models should improve, most visibly
on MNIST, so the thesis narrative that the frozen backbone cannot cope with
the MNIST domain gap needs to be retested rather than assumed. The from
scratch baselines were trained correctly and should reproduce within seed
noise.
