# Model card and limitations

## What these models are

Small image classifiers (about 1.2M parameters) built as encoder ->
transform -> head: a two conv block CNN, an MLP or single layer KAN
transform, and a softmax, prototype Dempster-Shafer or prototype RBF head.
Trained from scratch on CIFAR-10/CIFAR-100 (MNIST for smoke tests) under
the matched protocol of `factorial_experiments.ipynb`. They exist to answer
a controlled research question, not to be deployed.

## Intended use

Research on evidential uncertainty and KAN feature transforms under
matched capacity. Reuse the checkpoints to reproduce or extend the study.
Nothing here is trained, audited or safe for any decision making about
people, medicine, driving or anything else with consequences.

## Known limitations

* The DS heads place mass on singletons and the full frame only. They
  cannot express "it is a cat or a dog but nothing else"; a set answer is
  a decision computed after combination.
* The scale of the ignorance mass m(Omega) depends strongly on prototype
  count and support strength, not only on the input. Do not read it as a
  calibrated probability of being wrong; see the prototype semantics
  section of `uncertainty_evaluation.ipynb`.
* The weight of conflict is Shafer's -log(1 - kappa) of jointly trained
  prototypes, which are not independent evidence sources. Treat it as an
  empirical signal, not as aleatoric uncertainty by definition.
* Accuracy is small-model accuracy (a compact CNN on 32x32 images).
  Whether any conclusion transfers to larger backbones is untested here;
  the historical EfficientNet notebooks are the only, weaker, evidence.
* All uncertainty conclusions hold for the datasets and shift suites named
  in the protocol and nothing wider.

## Provenance

Every final number maps to a run under `artifacts/runs/` with its config,
git commit, environment, split hash, checkpoint and per example
predictions. `artifacts/INDEX.md` says which result class any table
belongs to. If a number cannot be traced that way, it is not a result of
this project.
