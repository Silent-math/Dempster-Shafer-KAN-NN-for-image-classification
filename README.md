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
evidential output provides: accuracy-rejection curves, calibration, out of
distribution detection with the ignorance mass and with the weight of
conflict, and set valued predictions (the model answers with a set of
classes when unsure) under an expected utility rule that is also applied to
the softmax baselines for a fair comparison. The mass functions have
singleton and Omega focal sets only; a set answer is a decision computed
from them, not a learned subset mass.

## Repository layout

```
ds_layers.py                    Evidential (Dempster-Shafer) layers, fixed and tested,
                                with a closed form log domain combination that also
                                returns the weight of conflict
ds_uncertainty.py               Uncertainty measures and set valued decisions on
                                mass functions (and on softmax outputs, for comparison)
ekan_ds/                        Shared experiment machinery: splits, model family,
                                training loop, manifests, metrics, benchmarks
efficient_kan/                  Vendored efficient-kan implementation (MIT, LICENSE inside)
factorial_experiments.ipynb     The main study: matched MLP/KAN x softmax/DS factorial,
                                pilot search, protocol gate, final paired seed campaign
uncertainty_evaluation.ipynb    Calibration, selective risk, prediction sets vs APS/RAPS,
                                near/far OOD, CIFAR-10-C, CIFAR-10H, prototype semantics
                                and the efficiency benchmark, over the final runs
mnist_experiments.ipynb         Historical: corrected EfficientNet suite on MNIST
cifar10_experiments.ipynb       Historical: corrected EfficientNet suite on CIFAR-10
set_valued_predictions.ipynb    Historical analysis of the EfficientNet checkpoints
evidential_head_ablation.ipynb  Pilot: prototype count / loss / initialization sweeps
artifacts/                      Split indices, run manifests and ledger, artifact index
tests/                          Unit tests: DS layers, decision rules, pipeline, metrics
docs/RUNNING_EXPERIMENTS.md     Setup, usage, runtimes and the post run checklist
docs/CHANGES_FROM_THESIS.md     Every deviation from the thesis code, with reasons
docs/RESEARCH_DECISIONS.md      Dated decision log of the study
docs/DATA.md                    Dataset sources and licenses
paper/main.tex                  Paper draft (to be rewritten from the factorial results)
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
python tests/test_ds_layers.py
python tests/test_ds_uncertainty.py
```

Then run either training notebook top to bottom with Jupyter. Set
`EKAN_SMOKE=1` first to verify the environment on a tiny subset (a few
minutes), unset it for the real runs. Datasets download automatically into
`./data`. The two analysis notebooks need the checkpoints a training run
leaves in `checkpoints/`; they cache the frozen backbone features under
`data/features/` and run in minutes. Full instructions and the checklist to
validate a run are in `docs/RUNNING_EXPERIMENTS.md`.

The original thesis notebooks selected models on the test set, trained the
transfer heads with a broken learning rate schedule and carried a few
preprocessing bugs, so the numbers produced here supersede the thesis tables.
The complete list of fixes is in `docs/CHANGES_FROM_THESIS.md`.

Two observations from the analysis notebooks are worth knowing before
reading the code, with the caveat that both come from single run or test
contaminated pilots (see `artifacts/INDEX.md`) and still need matched
confirmation. With 200 prototypes the combined ignorance mass is a product
of 200 factors below one, so it collapses to around 1e-4 regardless of the
data; the levers that keep it visible (fewer prototypes, a quadratic loss,
class aware initialization) are explored in `evidential_head_ablation.ipynb`.
And the ignorance mass and the weight of conflict responded differently to
the unfamiliar inputs tried so far (far-from-all-prototypes versus
between-classes), which is why both signals are logged
(`set_valued_predictions.ipynb`). Whether any of this survives a fair
comparison is exactly what the factorial study is for.

## Credits

* `efficient_kan/` is vendored from
  [Blealtan/efficient-kan](https://github.com/Blealtan/efficient-kan) (MIT).
* The evidential layers implement the prototype based classifier of
  Denoeux (2000) in the layered formulation of Tong, Xu and Denoeux (2021).
* Thesis advisor: Dr. Alejandro Veloz (UTFSM).

No license has been chosen for this repository yet; pick one before making it
public (the vendored efficient-kan code keeps its MIT license either way).
