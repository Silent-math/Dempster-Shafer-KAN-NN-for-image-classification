"""One training loop, one evaluation path, one manifest format.

Every run gets a unique id and leaves three artifacts under artifacts/runs/:
the manifest (config, environment, hashes, outcome), the checkpoint (weights
plus provenance plus optimizer state for resuming), and one parquet of per
example predictions per evaluated split. A run ledger CSV accumulates one
row per run. Aggregation only ever reads these files, never notebook state.
"""

import copy
import datetime
import hashlib
import json
import os
import platform
import random
import socket
import subprocess
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import data as data_mod
from .models import (build_model, count_parameters, init_prototype_head,
                     KANTransform)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_DIR = os.path.join(REPO_ROOT, 'artifacts', 'runs')
LEDGER = os.path.join(RUNS_DIR, 'ledger.csv')


def seed_everything(seed):
    """Seeds python, numpy and torch (all devices) and switches cuDNN to its
    deterministic mode. Returns a torch.Generator for samplers. Convolutions
    keep a deterministic algorithm where one exists; ops without one only
    warn, and none of the models here use such ops in training."""
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def config_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def git_state():
    def run(*args):
        return subprocess.run(['git', *args], cwd=REPO_ROOT, capture_output=True,
                              text=True).stdout.strip()
    sha = run('rev-parse', 'HEAD')
    diff = run('diff', 'HEAD')
    return dict(git_sha=sha,
                dirty=bool(diff),
                dirty_diff_sha256=hashlib.sha256(diff.encode()).hexdigest() if diff else None)


def environment_record():
    lock = ''
    lock_path = os.path.join(REPO_ROOT, 'requirements.lock.txt')
    if os.path.exists(lock_path):
        with open(lock_path, 'rb') as f:
            lock = hashlib.sha256(f.read()).hexdigest()
    return dict(
        host=socket.gethostname(),
        platform=platform.platform(),
        python=platform.python_version(),
        torch=torch.__version__,
        torchvision=__import__('torchvision').__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        requirements_lock_sha256=lock or None,
    )


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def predict_split(model, loader, device, split_name, run_id, indices=None):
    """Per example predictions of one loader, as a DataFrame.

    example_id is the index into the underlying official dataset when the
    loader wraps a Subset (our val/calib loaders do), otherwise the running
    position. Class scores are the model's probability vector; DS heads add
    the ignorance mass and the weight of conflict, other heads leave NaN so
    every parquet has the same schema.
    """
    model.eval()
    rows = []
    pos = 0
    for xb, yb in loader:
        out = model.full_outputs(xb.to(device))
        probs = out['probs'].cpu().numpy()
        n = len(yb)
        batch_ids = (indices[pos:pos + n] if indices is not None
                     else list(range(pos, pos + n)))
        entropy = -(probs.clip(1e-12) * np.log(probs.clip(1e-12))).sum(axis=1)
        frame = dict(
            run_id=run_id, split=split_name,
            example_id=batch_ids,
            label=yb.numpy(),
            prediction=probs.argmax(axis=1),
            max_prob=probs.max(axis=1),
            entropy=entropy,
            m_omega=(out['m_omega'].cpu().numpy() if out['m_omega'] is not None
                     else np.full(n, np.nan)),
            conflict_weight=(out['conflict_weight'].cpu().numpy()
                             if out['conflict_weight'] is not None
                             else np.full(n, np.nan)),
        )
        df = pd.DataFrame(frame)
        df['correct'] = df.label == df.prediction
        for k in range(probs.shape[1]):
            df[f'p{k}'] = probs[:, k]
        rows.append(df)
        pos += n
    return pd.concat(rows, ignore_index=True)


def train_model(model, loaders, cfg, device, log_every_epoch=None):
    """The shared loop: AdamW, per batch OneCycleLR, gradient clipping,
    checkpoint selection on validation accuracy. Identical for every cell."""
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg['lr'], epochs=cfg['epochs'],
        steps_per_epoch=len(loaders['train']))
    history = []
    best_acc, best_epoch, best_wts = -1.0, -1, None
    for epoch in range(cfg['epochs']):
        model.train()
        running, correct, total = 0.0, 0, 0
        for xb, yb in loaders['train']:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = model.loss(out, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(params, max_norm=cfg['grad_clip'])
            kan_grads = (model.transform.path_grad_norms()
                         if isinstance(model.transform, KANTransform) else {})
            optimizer.step()
            scheduler.step()
            running += loss.item() * len(yb)
            correct += (model.head.probs(out).argmax(1) == yb).sum().item()
            total += len(yb)
        val = evaluate_accuracy(model, loaders['val'], device)
        record = dict(epoch=epoch, train_loss=running / total,
                      train_acc=correct / total, val_acc=val, **kan_grads)
        history.append(record)
        if log_every_epoch:
            log_every_epoch(record)
        if val > best_acc:
            best_acc, best_epoch = val, epoch
            best_wts = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_wts)
    return dict(history=history, best_epoch=best_epoch, best_val_acc=best_acc,
                optimizer_state=optimizer.state_dict())


@torch.no_grad()
def evaluate_accuracy(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for xb, yb in loader:
        probs = model.full_outputs(xb.to(device))['probs']
        correct += (probs.argmax(1).cpu() == yb).sum().item()
        total += len(yb)
    return correct / total


def run_experiment(dataset, cell, seed, cfg, device, stage,
                   extra_loaders=None, quiet=False):
    """Trains one factorial cell and stores all its artifacts.

    stage is 'smoke', 'pilot' or 'final'; it goes into the run id and the
    ledger so the artifact classes from artifacts/INDEX.md cannot mix.
    Ordinary stages evaluate on val and calib only. The final test pass is a
    separate step (final_test_evaluation) so that development never touches
    the official test set. Returns the manifest dict.
    """
    started = datetime.datetime.now().isoformat(timespec='seconds')
    t0 = time.time()
    full_cfg = dict(cfg)
    full_cfg.update(dataset=dataset, cell=cell, seed=seed, stage=stage)
    chash = config_hash(full_cfg)
    run_id = f'{stage}_{dataset}_{cell}_s{seed}_{chash[:8]}'
    run_dir = os.path.join(RUNS_DIR, run_id)
    os.makedirs(run_dir, exist_ok=True)
    manifest = dict(run_id=run_id, config=full_cfg, config_sha256=chash,
                    started=started, status='running',
                    command=f'ekan_ds.pipeline.run_experiment({dataset!r}, {cell!r}, {seed})',
                    **git_state(), environment=environment_record())
    try:
        g = seed_everything(seed)
        loaders = data_mod.make_loaders(dataset, seed,
                                        batch_size=cfg['batch_size'],
                                        num_workers=cfg.get('num_workers', 4))
        manifest['split_sha256'] = loaders['split_sha256']
        dataset_cfg = data_mod.DATASETS[dataset]
        model = build_model(cell, dataset_cfg, mlp_width=cfg['mlp_width'],
                            n_prototypes=cfg['n_prototypes'], nu=cfg['nu'],
                            ds_objective=cfg['ds_objective'],
                            kan_layernorm=cfg['kan_layernorm']).to(device)
        manifest['params_total'] = sum(p.numel() for p in model.parameters())
        manifest['params_trainable'] = count_parameters(model)
        manifest['params_transform'] = count_parameters(model.transform)
        # The prototype initialization reads from its own loader (same seed,
        # fresh generator). Feeding it the training loader would advance that
        # loader's generator for prototype heads only, and the whole point of
        # paired seeds is that every cell sees identical batch order
        init_loaders = data_mod.make_loaders(dataset, seed,
                                             batch_size=cfg['batch_size'],
                                             num_workers=cfg.get('num_workers', 4))
        manifest['prototype_init'] = init_prototype_head(model, init_loaders['train'], device)
        del init_loaders
        log = None if quiet else (lambda r: print(
            f"  {run_id} epoch {r['epoch'] + 1}/{cfg['epochs']}"
            f" train {r['train_acc']:.4f} val {r['val_acc']:.4f}"))
        result = train_model(model, loaders, cfg, device, log_every_epoch=log)
        manifest.update(best_epoch=result['best_epoch'],
                        best_val_acc=result['best_val_acc'],
                        selection_metric='val_acc',
                        train_seconds=time.time() - t0)
        history_path = os.path.join(run_dir, 'history.json')
        with open(history_path, 'w') as f:
            json.dump(result['history'], f)

        split = data_mod.load_split(dataset)
        frames = [predict_split(model, loaders['val'], device, 'val', run_id, split['val']),
                  predict_split(model, loaders['calib'], device, 'calib', run_id, split['calib'])]
        for name, loader in (extra_loaders or {}).items():
            frames.append(predict_split(model, loader, device, name, run_id))
        preds_path = os.path.join(run_dir, 'predictions.parquet')
        pd.concat(frames, ignore_index=True).to_parquet(preds_path, index=False)
        manifest['predictions_sha256'] = file_sha256(preds_path)

        if isinstance(model.transform, KANTransform):
            xb, _ = next(iter(loaders['val']))
            with torch.no_grad():
                feats = model.encoder(xb.to(device))
            manifest['kan_diagnostics'] = model.transform.spline_stats(feats)

        ckpt_path = os.path.join(run_dir, 'checkpoint.pt')
        torch.save(dict(model_state=model.state_dict(),
                        optimizer_state=result['optimizer_state'],
                        config=full_cfg, run_id=run_id,
                        best_epoch=result['best_epoch'],
                        best_val_acc=result['best_val_acc'],
                        git_sha=manifest['git_sha'],
                        split_sha256=manifest['split_sha256']), ckpt_path)
        manifest['checkpoint_sha256'] = file_sha256(ckpt_path)
        manifest['status'] = 'complete'
    except Exception as e:
        import traceback
        manifest['status'] = 'failed'
        manifest['failure'] = traceback.format_exc()
        raise
    finally:
        manifest['ended'] = datetime.datetime.now().isoformat(timespec='seconds')
        with open(os.path.join(run_dir, 'manifest.json'), 'w') as f:
            json.dump(manifest, f, indent=1)
        _append_ledger(manifest)
    return manifest


def _append_ledger(manifest):
    cfg = manifest['config']
    row = dict(run_id=manifest['run_id'], stage=cfg.get('stage'),
               dataset=cfg.get('dataset'), cell=cfg.get('cell'),
               seed=cfg.get('seed'), status=manifest['status'],
               best_epoch=manifest.get('best_epoch'),
               best_val_acc=manifest.get('best_val_acc'),
               params_trainable=manifest.get('params_trainable'),
               train_seconds=manifest.get('train_seconds'),
               config_sha256=manifest['config_sha256'],
               git_sha=manifest['git_sha'],
               started=manifest['started'], ended=manifest.get('ended'))
    os.makedirs(RUNS_DIR, exist_ok=True)
    df = pd.DataFrame([row])
    df.to_csv(LEDGER, mode='a', header=not os.path.exists(LEDGER), index=False)


def existing_run(dataset, cell, seed, cfg, stage):
    """Manifest of an identical completed run, or None. Lets a notebook be
    rerun top to bottom without retraining anything already on disk."""
    full_cfg = dict(cfg)
    full_cfg.update(dataset=dataset, cell=cell, seed=seed, stage=stage)
    chash = config_hash(full_cfg)
    run_id = f'{stage}_{dataset}_{cell}_s{seed}_{chash[:8]}'
    path = os.path.join(RUNS_DIR, run_id, 'manifest.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        manifest = json.load(f)
    return manifest if manifest.get('status') == 'complete' else None


def run_or_load(dataset, cell, seed, cfg, device, stage, **kw):
    manifest = existing_run(dataset, cell, seed, cfg, stage)
    if manifest is not None:
        return manifest
    return run_experiment(dataset, cell, seed, cfg, device, stage, **kw)


def load_checkpoint(run_id, device):
    """Rebuilds the model of a stored run and loads its best weights."""
    run_dir = os.path.join(RUNS_DIR, run_id)
    ckpt = torch.load(os.path.join(run_dir, 'checkpoint.pt'),
                      map_location=device, weights_only=False)
    cfg = ckpt['config']
    model = build_model(cfg['cell'], data_mod.DATASETS[cfg['dataset']],
                        mlp_width=cfg['mlp_width'], n_prototypes=cfg['n_prototypes'],
                        nu=cfg['nu'], ds_objective=cfg['ds_objective'],
                        kan_layernorm=cfg['kan_layernorm']).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    return model, ckpt


def final_test_evaluation(run_id, device, reason):
    """The one and only test pass of a stored final run. Appends the test
    predictions to the run's parquet and records the access."""
    model, ckpt = load_checkpoint(run_id, device)
    cfg = ckpt['config']
    # 'demo' is the short profile dress rehearsal: same code path end to end,
    # explicitly throwaway numbers. Pilot and smoke runs still cannot see test
    if cfg['stage'] not in ('final', 'demo'):
        raise RuntimeError(f"{run_id} is a {cfg['stage']} run; test evaluation "
                           'is reserved for final (or demo rehearsal) runs')
    run_dir = os.path.join(RUNS_DIR, run_id)
    preds_path = os.path.join(run_dir, 'predictions.parquet')
    existing = pd.read_parquet(preds_path)
    if (existing.split == 'test').any():
        raise RuntimeError(f'{run_id} already has test predictions')
    loader = data_mod.test_loader(cfg['dataset'], reason=f'{run_id}: {reason}')
    frame = predict_split(model, loader, device, 'test', run_id)
    pd.concat([existing, frame], ignore_index=True).to_parquet(preds_path, index=False)
    manifest_path = os.path.join(run_dir, 'manifest.json')
    with open(manifest_path) as f:
        manifest = json.load(f)
    manifest['predictions_sha256'] = file_sha256(preds_path)
    manifest['test_evaluated'] = datetime.datetime.now().isoformat(timespec='seconds')
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=1)
    return frame
