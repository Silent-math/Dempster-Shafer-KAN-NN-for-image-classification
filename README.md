# E-KAN: Dempster-Shafer + KAN heads for image classification

Code and experiments from my Ingeniería Civil Matemática degree thesis
"Transfer Learning in Image Classification Using Dempster-Shafer Layers"
(UTFSM, 2024), repaired, re-run and then stress tested until the honest
answer emerged. Spoiler: the honest answer is mostly negative, and this
repository publishes it anyway. Everything here is real, executed and
traceable; nothing is cherry picked.

## The model

E-KAN chains three components:

1. A frozen, ImageNet-pretrained EfficientNet-B0 backbone as feature
   extractor.
2. A Kolmogorov-Arnold Network (KAN) as trainable feature transformer.
3. An evidential Dempster-Shafer layer that turns features into mass
   functions over the classes plus an explicit ignorance mass m(Omega),
   combines them with Dempster's rule and decides through an expected
   utility layer.

The mass functions have singleton and Omega focal sets only; a set valued
answer is a decision computed from them afterwards, not a learned subset
mass. The evidential layers implement the prototype based classifier of
Denoeux (2000) in the layered formulation of Tong, Xu and Denoeux (2021).

## What actually happened

The project went through three phases, and each one is preserved here.

**1. The thesis code was repaired.** Rewriting the original notebooks
surfaced real bugs: the learning rate scheduler stepped once per epoch
instead of per batch (so the transfer heads trained at 1/25 of the intended
rate), model selection happened on the official test set, MNIST pipelines
used label-destroying horizontal flips and the wrong normalization
statistics, and the iterative Dempster combination triple counted the
ignorance product, so m(Omega) had no evidential meaning. Every fix is
documented with the numeric evidence in
[docs/CHANGES_FROM_THESIS.md](docs/CHANGES_FROM_THESIS.md). The corrected
suites supersede the thesis tables.

**2. The corrected runs told a sobering story.** On CIFAR-10 the full
E-KAN reaches 91.35% against 91.60% for the plain KAN head, at 4.4 times
the parameters. On MNIST both lose to a simple CNN trained from scratch
(99.48%). The interesting findings were about uncertainty instead:

* With 200 prototypes the combined ignorance mass is a product of 200
  factors below one, so it collapses to about 1e-4 regardless of the
  input. Structural, not a bug.
* The ignorance mass and Shafer's weight of conflict respond to different
  kinds of unfamiliar input. On CIFAR-10 the E-KAN ignorance mass fails at
  OOD detection (AUROC 0.55) while the conflict, a quantity the standard
  pipeline discards during normalization, recovers the signal (0.88).
* A head ablation found the levers that keep ignorance alive: fewer
  prototypes, a quadratic loss and class aware initialization, at no
  accuracy cost. But that sweep inspected the official test set, so it can
  pick hypotheses, never final numbers.

**3. A fair rematch was built, and its rehearsal came back negative.**
Since "KAN + DS beats standard nets" was not defensible (the closest
ancestor, Tong, Xu and Denoeux 2021, already did deep CNN + prototype DS +
set valued decisions), the study was retargeted at a matched factorial:
one shared compact CNN encoder, parameter matched MLP vs KAN transforms
(within 0.04%), softmax vs prototype-DS vs RBF heads, identical splits,
training loop and metrics for every cell (`ekan_ds/`). The full protocol
(pilot search, protocol freeze, five paired final seeds) was implemented
end to end but only executed as a single seed, 8 epoch rehearsal (the
`demo` stage). Those throwaway numbers point one way consistently:

* The KAN transform did not beat the matched MLP (point difference
  -0.0002 on CIFAR-10), and a spline-free control using only the KAN's
  SiLU base path matched the full KAN.
* The DS heads cost 1.5 to 3.5 accuracy points, were worse calibrated,
  produced larger prediction sets at matched coverage, and their
  uncertainty signals tied or lost against plain softmax confidence on
  selective prediction and OOD detection.
* The DS + KAN cell was also the slowest per image.

The five seed final campaign that could turn those points into claims was
never run, so this repository makes no claims. It documents a carefully
repaired negative result and ships the machinery to finish the job.
[artifacts/INDEX.md](artifacts/INDEX.md) assigns every stored number to an
evidence class (thesis, historical, pilot, demo, final); the `final` class
is empty and everything else is labeled with its limitations.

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
factorial_experiments.ipynb     The factorial study driver: pilot search, protocol
                                gate, paired seed campaign (executed at demo scale)
uncertainty_evaluation.ipynb    Calibration, selective risk, prediction sets vs APS/RAPS,
                                near/far OOD, CIFAR-10-C, CIFAR-10H, prototype semantics
                                and the efficiency benchmark, over the factorial runs
mnist_experiments.ipynb         Corrected EfficientNet suite on MNIST (historical)
cifar10_experiments.ipynb       Corrected EfficientNet suite on CIFAR-10 (historical)
set_valued_predictions.ipynb    Mass collapse anatomy, conflict vs ignorance OOD, and
                                set valued predictions on the historical checkpoints
evidential_head_ablation.ipynb  Pilot: prototype count / loss / initialization sweeps
artifacts/                      Split indices, run manifests and ledger, artifact index
results/                        Committed result tables and figures from the runs above
tests/                          Unit tests: DS layers, decision rules, pipeline, metrics
docs/RUNNING_EXPERIMENTS.md     Setup, usage, runtimes and the post run checklist
docs/CHANGES_FROM_THESIS.md     Every deviation from the thesis code, with reasons
docs/RESEARCH_DECISIONS.md      Dated decision log of the study
docs/MODEL_CARD.md              What the models are and are not good for
docs/DATA.md                    Dataset sources and licenses
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
python -m pytest tests/ -q
```

Then run any notebook top to bottom with Jupyter. Set `EKAN_SMOKE=1` first
to verify the environment on a tiny subset (a few minutes), unset it for
the real runs. The factorial notebooks honor `EKAN_PROFILE` instead:
`short` (default) rehearses the whole machinery at demo scale, `full` is
the unexecuted paper protocol and refuses to start its final campaign
until a protocol freeze is written. Datasets download automatically into
`./data` (two shift suites need a manual step, see
[docs/DATA.md](docs/DATA.md)). The analysis notebooks need the
checkpoints of a training pass; every run under `artifacts/runs/` leaves a
manifest with its config, environment, split hash and file hashes, so
each stored number is traceable to the run that produced it. Full
instructions are in
[docs/RUNNING_EXPERIMENTS.md](docs/RUNNING_EXPERIMENTS.md).

`requirements.lock.txt` records the exact environment the committed
results were produced with. The unit tests cover the DS layers against
hand computed Dempster combinations, the numerical extremes that broke
earlier versions, the decision rules and the training pipeline.

## If you want to take it further

The machinery for a publishable answer is here and tested; what is
missing is compute and discipline: freeze the protocol after the pilot,
run the five paired final seeds per dataset, and let the claim gates in
`factorial_experiments.ipynb` decide what survives. A credible negative
about KAN + DS under matched capacity would be a useful result. The
decision log ([docs/RESEARCH_DECISIONS.md](docs/RESEARCH_DECISIONS.md))
records why every protocol choice was made.

## Credits

* `efficient_kan/` is vendored from
  [Blealtan/efficient-kan](https://github.com/Blealtan/efficient-kan) (MIT).
* The evidential layers implement Denoeux (2000) as layered by Tong, Xu
  and Denoeux (2021); KANs follow Liu et al. (2024).
* Thesis advisor: Dr. Alejandro Veloz (UTFSM).

MIT license (see [LICENSE](LICENSE)); the vendored `efficient_kan/` keeps
its own MIT license.
