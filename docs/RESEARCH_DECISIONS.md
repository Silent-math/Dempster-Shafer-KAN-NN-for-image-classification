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

## 2026-08-04. Novelty wording after a fresh search

Rechecked the literature before the final campaign. Nothing new beyond
what the audit found: the prototype DS ancestors (Denoeux 2000; Tong, Xu
and Denoeux 2021), conflict management for distance-to-prototype networks
(Giurgi et al., IJAR 2025), and several KAN plus uncertainty systems
(KANTrust 2025, KAN-CLUE 2026, TES-Net 2026). No matched, capacity
controlled KAN versus MLP factorial with DS heads and probability controls
turned up. Consequence: "first KAN + DS" stays banned from the paper; the
claim is the controlled study itself, and the wording is "we evaluate",
never "we are the first".

## 2026-08-05. A short rehearsal profile before the paper campaign

Compute reality: the full pilot plus finals is upward of ten GPU hours and
was not going to finish in the available window. Both notebooks now honor
EKAN_PROFILE. `short` (default) runs the entire machinery with one seed,
8 epochs and two configurations per cell under stage `demo`, writing every
table with a `_demo` suffix. Its numbers exist to prove the pipeline and
to rehearse the analysis, and for nothing else: no hyperparameter, margin
or claim may be derived from them. `full` is the unchanged paper protocol
(six configurations, three dev seeds, protocol freeze gate, five paired
final seeds, stage `final`). The 35 completed 30 epoch pilot runs stay on
disk and will be reused by run_or_load when the full campaign resumes.

Note for the future final study: demo runs do evaluate the official test
sets (logged in artifacts/test_access.log). Treat those passes like the
historical EfficientNet results: they exist, they are labeled, and no
protocol choice may trace back to them.

## 2026-08-04. One shared pipeline, notebooks as drivers

Training and evaluation move into a small `ekan_ds` package so that every
model in the comparison runs through literally the same loop, split and
metric code. The notebooks stay the entry points and reports. Splits are
fixed stratified indices saved with hashes: CIFAR 45000/2500/2500 plus the
official test set, MNIST style datasets 54000/3000/3000. Test labels only
load through an explicit final evaluation call that logs each invocation.
