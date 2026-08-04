# E-KAN: Dempster-Shafer + KAN heads for image classification

Code for the experiments of my Ingeniería Civil Matemática degree thesis
"Transfer Learning in Image Classification Using Dempster-Shafer Layers"
(UTFSM, 2024), cleaned up and corrected for publication.

The model under study (E-KAN) chains three components:

1. A frozen, ImageNet-pretrained EfficientNet-B0 backbone as feature extractor.
2. A Kolmogorov-Arnold Network (KAN) as trainable feature transformer.
3. An evidential Dempster-Shafer layer that turns features into mass functions
   over the classes plus an explicit ignorance mass m(Omega), combines them
   with Dempster's rule and decides through an expected utility layer.

It is benchmarked on MNIST and CIFAR-10 against MLP/CNN baselines, KAN variants
of those baselines, and two ablations of the full model (backbone + KAN only,
backbone + DS only). On top of accuracy, the notebooks evaluate what the
ignorance mass provides: accuracy-rejection curves, calibration and out of
distribution detection.

## Repository layout

```
ds_layers.py                 Evidential (Dempster-Shafer) layers, fixed and tested
efficient_kan/               Vendored efficient-kan implementation (MIT, see file header)
mnist_experiments.ipynb      Full MNIST pipeline, end to end
cifar10_experiments.ipynb    Full CIFAR-10 pipeline, end to end
tests/test_ds_layers.py      Unit tests for the DS layers
docs/RUNNING_EXPERIMENTS.md  Setup, usage, runtimes and the post run checklist
docs/CHANGES_FROM_THESIS.md  Every deviation from the thesis code, with reasons
paper/main.tex               Paper draft with the corrected math and TODO result tables
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
python tests/test_ds_layers.py
```

Then run either notebook top to bottom with Jupyter. Set `EKAN_SMOKE=1` first
to verify the environment on a tiny subset (a few minutes), unset it for the
real runs. Datasets download automatically into `./data`. Full instructions
and the checklist to validate a run are in `docs/RUNNING_EXPERIMENTS.md`.

The original thesis notebooks selected models on the test set, trained the
transfer heads with a broken learning rate schedule and carried a few
preprocessing bugs, so the numbers produced here supersede the thesis tables.
The complete list of fixes is in `docs/CHANGES_FROM_THESIS.md`.

## Credits

* `efficient_kan/` is vendored from
  [Blealtan/efficient-kan](https://github.com/Blealtan/efficient-kan) (MIT).
* The evidential layers implement the prototype based classifier of
  Denoeux (2000) in the layered formulation of Tong, Xu and Denoeux (2021).
* Thesis advisor: Dr. Alejandro Veloz (UTFSM).

No license has been chosen for this repository yet; pick one before making it
public (the vendored efficient-kan code keeps its MIT license either way).
