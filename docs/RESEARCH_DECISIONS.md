# Decision log

One entry per decision that shapes the experiments. Newest last.

## 2026-08-04. Freeze the audited state before touching anything

The external audit (38/100) found the closed form combination numerically
broken at high support, the head ablation test contaminated, and the main
tables single seed. Before changing code, the dirty worktree it looked at was
committed as is (`c04d8b9`) and hashed into `artifacts/legacy/`. All existing
tables are labeled historical or pilot in `artifacts/INDEX.md`.

Alternatives considered: archiving the dirty files outside git. Rejected,
a normal commit is simpler and keeps the notebook history diffable.

## 2026-08-04. Retarget the paper to a matched factorial study

The audit shows "KAN + DS beats standard nets" is not defensible: the closest
ancestor (Tong, Xu and Denoeux 2021) already did deep CNN + prototype DS +
set valued decisions, and our own EfficientNet numbers show ties at higher
cost. New central question: with one shared compact CNN and parameter matched
transforms, what do the DS head and the KAN transform each contribute, if
anything. Negative answers are publishable outcomes of this design, not
failures. EfficientNet stays as historical motivation only.

## 2026-08-04. One shared pipeline, notebooks as drivers

Training and evaluation move into a small `ekan_ds` package so that every
model in the comparison runs through literally the same loop, split and
metric code. The notebooks stay the entry points and reports. Splits are
fixed stratified indices saved with hashes: CIFAR 45000/2500/2500 plus the
official test set, MNIST style datasets 54000/3000/3000. Test labels only
load through an explicit final evaluation call that logs each invocation.
