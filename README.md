# E-KAN: Dempster-Shafer + KAN heads for image classification

Code for the experiments of my Ingeniería Civil Matemática degree thesis
"Transfer Learning in Image Classification Using Dempster-Shafer Layers"
(UTFSM, 2024), cleaned up and corrected for publication.

The model under study (E-KAN) chains three components:

1. A frozen, ImageNet-pretrained EfficientNet-B0 backbone as feature extractor.
2. A Kolmogorov-Arnold Network (KAN) as trainable feature transformer.
3. An evidential Dempster-Shafer layer that turns features into mass functions
   over the classes plus an explicit ignorance mass, combines them with
   Dempster's rule and decides through an expected utility layer.

It is benchmarked on MNIST and CIFAR-10 against MLP/CNN baselines, KAN variants
of those baselines, and two ablations of the full model (backbone + KAN only,
backbone + DS only).

## Repository layout

```
ds_layers.py                 Evidential (Dempster-Shafer) layers
efficient_kan/               Vendored efficient-kan implementation (see file header)
mnist_experiments.ipynb      Full MNIST pipeline, end to end
cifar10_experiments.ipynb    Full CIFAR-10 pipeline, end to end
tests/                       Unit tests for the DS layers
docs/                        How to run + differences with the thesis
paper/                       LaTeX draft for the paper
```

Work in progress. See `docs/RUNNING_EXPERIMENTS.md` for setup and usage.
