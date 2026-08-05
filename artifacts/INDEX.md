# Artifact index

Every stored result belongs to exactly one of these classes. Aggregation
scripts must never mix rows across classes.

* `thesis`: numbers copied from the 2024 thesis PDF. Produced with the broken
  scheduler and preprocessing, kept only as history. Not in this repo as CSV.
* `historical`: the corrected one seed (42) EfficientNet suites.
  Files: `results/mnist_results.csv`, `results/cifar10_results.csv`,
  `results/mnist_summary.json`, `results/*_ood.csv`, `results/*_setvalued.csv`
  and the checkpoints under `checkpoints/`. Useful as motivation, not evidence.
* `pilot`: the head ablation and the scratch evidential CNNKAN.
  Files: `results/*_head_ablation.csv`, `results/evidential_cnnkan_scratch.csv`,
  `results/*_ood_extended.csv`. Three seeds but trained on the full official
  train set and inspected on the official test set, so every configuration
  choice made from them is test contaminated. They pick hypotheses, never
  final numbers.
* `demo`: the short profile rehearsal of the factorial (one seed, 8
  epochs, stage `demo`, result files suffixed `_demo`). Exists to prove
  the machinery end to end. Its numbers, including its logged test
  passes, carry zero evidential weight.
* `final`: results of the matched factorial protocol, produced through
  `ekan_ds` with a run manifest, strict splits and untouched test sets.
  Live under `artifacts/runs/`. Nothing is in this class before the protocol
  freeze recorded in `docs/RESEARCH_DECISIONS.md`.

Hashes of everything present at audit time (2026-08-04) are in
`legacy/sha256.txt`, and `legacy/manifest.json` pins the exact code state
those files came from.
