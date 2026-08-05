# Running the experiments

Two generations of experiments live in this repo. The current study is the
matched factorial in `factorial_experiments.ipynb` plus
`uncertainty_evaluation.ipynb`; everything below the "historical suite"
heading describes the older EfficientNet notebooks, kept runnable as
history.

## Environment

Python 3.10 or newer. On the RTX 5070 machine (Blackwell needs the CUDA 13
wheels):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

Check the GPU is visible before anything else:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Run the unit tests once after installing:

```bash
python -m pytest tests/ -q
```

`requirements.lock.txt` records the exact versions the results were
produced with; use it when reproducing numbers rather than just running
the code.

## The factorial study

`factorial_experiments.ipynb` drives everything through the `ekan_ds`
package and is meant to be run top to bottom. What it enforces:

* Fixed stratified splits (45000/2500/2500 on CIFAR, committed under
  `artifacts/splits/` with hashes). Validation selects, calibration fits,
  test is reachable only through one logged call per final run.
* Deterministic runs. A repeated (config, seed) reproduces its prediction
  file bit for bit; the smoke stage checks this.
* Every run leaves `artifacts/runs/<run_id>/` with a manifest, a
  checkpoint and per example predictions, plus a row in
  `artifacts/runs/ledger.csv`. Reruns of the notebook load finished runs
  instead of retraining (`run_or_load`).
* The final campaign refuses to start until `docs/PROTOCOL.md` exists.
  Freeze it after the pilot section, before any final run.

Budget on the RTX 5070: about 7 s per CIFAR-10 epoch, about 3.5 min per
30 epoch run. The pilot search is 56 runs, the dev seeds 18 more, the
final campaign 45 per dataset. Plan several hours end to end.

`uncertainty_evaluation.ipynb` runs after the finals exist. It reads the
stored predictions where possible; the OOD and CIFAR-10-C sections load
checkpoints and forward the shift data (see `docs/DATA.md` for the two
manual downloads). It writes every evidence table under `results/`.

## The historical EfficientNet suite

## What each notebook does

The two training notebooks are self contained and follow the same structure.
They do not import experiment code from elsewhere; only the DS layers
(`ds_layers.py`), the decision utilities (`ds_uncertainty.py`) and the
vendored KAN (`efficient_kan/`) are shared modules.

* `mnist_experiments.ipynb`: the seven MNIST models (MLP, CNN, MLPKAN,
  CNNKAN at 28x28, and EfficientNetKAN, Evidential EfficientNet, E-KAN on the
  frozen backbone at 224x224), trained per seed with a validation split,
  then the uncertainty analysis: accuracy-rejection curves, calibration and
  OOD detection against FashionMNIST.
* `cifar10_experiments.ipynb`: same suite on CIFAR-10, with MNIST as the OOD
  set.

The two analysis notebooks run after a training pass and read its
checkpoints. Both cache the frozen backbone features under `data/features/`
on first use (a few seconds per dataset on the 5070), so reruns are fast.

* `set_valued_predictions.ipynb`: no training. Rebuilds the transfer heads
  from the checkpoints, verifies their accuracies against the recorded CSVs,
  then analyzes the mass functions: why m(Omega) collapses with 200
  prototypes, the conflict the renormalization discards, an extended OOD
  score comparison, and set valued predictions (coverage, set size, u65/u80)
  for the evidential and softmax models under the same expected utility
  rule. Writes `results/*_ood_extended.csv` and `results/*_setvalued.csv`.
  Runs in a couple of minutes.
* `evidential_head_ablation.ipynb`: retrains DS and KAN+DS heads on the
  cached features over a grid of prototype counts, losses and
  initializations, three seeds each, plus an evidential CNN-KAN trained
  from scratch on the raw images. Writes `results/*_head_ablation.csv` and
  `results/evidential_cnnkan_scratch.csv`. About half an hour on the 5070,
  dominated by the CIFAR-10 KAN heads.

Each notebook writes:

* `results/<dataset>_results.csv`: one row per model per seed.
* `results/<dataset>_ood.csv`: OOD AUROC table.
* `results/<dataset>_summary.json`: mean accuracies.
* `results/figures/*.png`: every plot shown inline.
* `checkpoints/<dataset>_<model>_seed<k>.pth`: state dicts (include the
  frozen backbone, like the thesis checkpoints did).

To reload a checkpoint, build the model with the same constructor call used
in the notebook and `load_state_dict` the file.

## Smoke test first

Before a full run, execute each notebook once in smoke mode to confirm the
environment works. From a terminal:

```bash
EKAN_SMOKE=1 jupyter nbconvert --to notebook --execute mnist_experiments.ipynb --output /tmp/smoke_mnist.ipynb
```

or set the variable before launching `jupyter lab` and run all cells. Smoke
mode trains on a few hundred samples for 2 epochs with one seed. It should
finish in a few minutes on the 5070 and the only thing to check is that no
cell raises.

## Full runs

Just run all cells with the environment variable unset. Datasets download to
`./data` automatically if missing. Rough expectations on the RTX 5070:

* Baselines: around one to two minutes per model per seed.
* Transfer models: a few minutes per model per seed at 224x224. The five
  seeds of the three transfer models dominate the total; expect a couple of
  hours per notebook, in the same range as the original single seed runs on
  the RTX 4060 once multiplied by five.

If VRAM runs out, lower `BATCH_SIZE` to 64 (the schedule adapts through
`steps_per_epoch`). On Windows, if dataloader workers give trouble, set
`NUM_WORKERS = 0`.

To reduce total time, trim `SEEDS` to `[0, 1, 2]`; keep at least three seeds
so the standard deviation in the tables means something.

## Checklist after a full run

Go through this list before copying any number into the paper:

1. **Parameter counts printed by the runner.** MLP 101,770 / CNN 824,458 /
   CNNKAN 1,162,368 on MNIST (394,634 / 1,070,794 / 1,408,704 on CIFAR-10),
   EfficientNetDS 258,400, EfficientNetKAN 3,304,960, E-KAN 4,694,880 (MNIST)
   and 14,586,720 (CIFAR-10). The last three are thesis values plus 2,560
   from the LayerNorm. MLPKAN is a recreated architecture and does not match
   the thesis table (see `docs/CHANGES_FROM_THESIS.md`).
2. **Learning rate figure** shows the one cycle shape (warmup, peak at 1e-3,
   annealing). If it is a flat line something reintroduced the scheduler bug.
3. **Baselines land near the thesis numbers** (MNIST: MLP about 98, CNN about
   99.5; CIFAR-10: MLP about 45, CNN about 73). They were trained correctly
   in the thesis, so large deviations point at an environment problem.
4. **Transfer models should improve over the thesis numbers** (MNIST: 92.13 /
   93.89 / 94.35, CIFAR-10: 82.27 / 83.32 / 84.43), since those were obtained
   with a 25x smaller effective learning rate, and on MNIST with harmful
   augmentation and normalization. If E-KAN on MNIST now sits near the CNN
   baseline, the "domain gap" discussion of the thesis has to be rewritten.
5. **Seed spread.** Standard deviations above one point suggest instability
   worth mentioning (the original usage notes already warned about seed
   sensitivity).
6. **Ignorance mass sanity.** The printed mean m(Omega) on the test set
   should be small but not zero. Exactly zero or values near one for every
   sample mean the DS head collapsed.
7. **OOD AUROC** of m(Omega) for E-KAN and EfficientnetDS clearly above 0.5
   (the interesting question is whether it beats the softmax score of
   EfficientNetKAN). The OOD histograms should show visibly separated
   distributions.
8. **Rejection curves** should rise as samples are rejected. A flat or
   falling curve means the uncertainty signal carries no information.
9. **Calibration.** Compare the ECE of E-KAN (pignistic) against
   EfficientNetKAN (softmax) and keep the reliability diagrams for the paper.
10. **Wall clock sanity.** Transfer epochs dominated by the backbone forward;
    if an epoch takes far longer than a few minutes, check that the GPU is
    actually being used (the device print in the first cell).

After the checks, commit the `results/` CSVs and figures you want to keep
(they are gitignored by default, use `git add -f`), and update the tables in
`paper/main.tex`.
