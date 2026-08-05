"""Datasets, transforms and the fixed split discipline.

Each official training set is cut once into train / validation / calibration
with a stratified, seeded permutation. The indices live in artifacts/splits/
next to their sha256, every model reads the same file, and the hash goes into
each run manifest. The official test set never comes out of this module
through the ordinary loaders: test_loader() is the only door and it appends
one line per invocation to artifacts/test_access.log, so the final evaluation
stays auditable.
"""

import datetime
import hashlib
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, 'data')
SPLITS_DIR = os.path.join(REPO_ROOT, 'artifacts', 'splits')
TEST_ACCESS_LOG = os.path.join(REPO_ROOT, 'artifacts', 'test_access.log')

MNIST_MEAN, MNIST_STD = [0.1307], [0.3081]
FASHION_MEAN, FASHION_STD = [0.2860], [0.3530]
CIFAR10_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR10_STD = [0.2470, 0.2435, 0.2616]
CIFAR100_MEAN = [0.5071, 0.4865, 0.4409]
CIFAR100_STD = [0.2673, 0.2564, 0.2762]

# One augmentation policy per input type, fixed for every model in a
# comparison. The CIFAR policy is the one the corrected baseline notebooks
# already used; the grayscale policy is small rotations only, because flips
# destroy digit labels.
_CIFAR_TRAIN_TF = [
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
]
_GRAY_TRAIN_TF = [transforms.RandomRotation(10)]

DATASETS = {
    'mnist': dict(cls=datasets.MNIST, in_channels=1, spatial=28, n_classes=10,
                  mean=MNIST_MEAN, std=MNIST_STD, aug=_GRAY_TRAIN_TF,
                  val_size=3000, calib_size=3000),
    'fashionmnist': dict(cls=datasets.FashionMNIST, in_channels=1, spatial=28, n_classes=10,
                         mean=FASHION_MEAN, std=FASHION_STD, aug=_GRAY_TRAIN_TF,
                         val_size=3000, calib_size=3000),
    'cifar10': dict(cls=datasets.CIFAR10, in_channels=3, spatial=32, n_classes=10,
                    mean=CIFAR10_MEAN, std=CIFAR10_STD, aug=_CIFAR_TRAIN_TF,
                    val_size=2500, calib_size=2500),
    'cifar100': dict(cls=datasets.CIFAR100, in_channels=3, spatial=32, n_classes=100,
                     mean=CIFAR100_MEAN, std=CIFAR100_STD, aug=_CIFAR_TRAIN_TF,
                     val_size=2500, calib_size=2500),
}

SPLIT_SEED = 20260804  # date the protocol was cut, never reuse for training


def train_transform(name):
    cfg = DATASETS[name]
    return transforms.Compose(cfg['aug'] + [transforms.ToTensor(),
                                            transforms.Normalize(cfg['mean'], cfg['std'])])


def eval_transform(name):
    cfg = DATASETS[name]
    return transforms.Compose([transforms.ToTensor(),
                               transforms.Normalize(cfg['mean'], cfg['std'])])


def _targets(dataset):
    t = dataset.targets
    if torch.is_tensor(t):
        return t.numpy()
    return np.asarray(t)


def make_split(name):
    """Creates the stratified train/val/calib indices for a dataset and
    writes them to artifacts/splits/, or returns the existing file. The file
    is content addressed by its sha256 so accidental edits are detectable."""
    path = os.path.join(SPLITS_DIR, f'{name}_split_v1.json')
    if os.path.exists(path):
        return load_split(name)
    cfg = DATASETS[name]
    base = cfg['cls'](DATA_DIR, train=True, download=True)
    targets = _targets(base)
    rng = np.random.default_rng(SPLIT_SEED)
    val_idx, calib_idx, train_idx = [], [], []
    per_class_val = cfg['val_size'] // cfg['n_classes']
    per_class_calib = cfg['calib_size'] // cfg['n_classes']
    for c in range(cfg['n_classes']):
        pool = np.flatnonzero(targets == c)
        pool = rng.permutation(pool)
        val_idx.extend(pool[:per_class_val].tolist())
        calib_idx.extend(pool[per_class_val:per_class_val + per_class_calib].tolist())
        train_idx.extend(pool[per_class_val + per_class_calib:].tolist())
    split = dict(dataset=name, split_seed=SPLIT_SEED,
                 train=sorted(train_idx), val=sorted(val_idx), calib=sorted(calib_idx))
    os.makedirs(SPLITS_DIR, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(split, f)
    with open(path + '.sha256', 'w') as f:
        f.write(_file_sha256(path) + '\n')
    return load_split(name)


def load_split(name):
    path = os.path.join(SPLITS_DIR, f'{name}_split_v1.json')
    digest = _file_sha256(path)
    with open(path + '.sha256') as f:
        recorded = f.read().strip()
    if digest != recorded:
        raise RuntimeError(f'split file {path} does not match its recorded sha256')
    with open(path) as f:
        split = json.load(f)
    split['sha256'] = digest
    return split


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    import random
    random.seed(worker_seed)


def make_loaders(name, seed, batch_size=128, num_workers=4):
    """Train/val/calib loaders. No test set here on purpose."""
    split = make_split(name)
    train_aug = DATASETS[name]['cls'](DATA_DIR, train=True, download=True,
                                      transform=train_transform(name))
    train_plain = DATASETS[name]['cls'](DATA_DIR, train=True, download=True,
                                        transform=eval_transform(name))
    g = torch.Generator()
    g.manual_seed(seed)
    return dict(
        train=DataLoader(Subset(train_aug, split['train']), batch_size=batch_size,
                         shuffle=True, num_workers=num_workers, pin_memory=True,
                         generator=g, worker_init_fn=_seed_worker),
        val=DataLoader(Subset(train_plain, split['val']), batch_size=256,
                       shuffle=False, num_workers=num_workers, pin_memory=True),
        calib=DataLoader(Subset(train_plain, split['calib']), batch_size=256,
                         shuffle=False, num_workers=num_workers, pin_memory=True),
        split_sha256=split['sha256'],
        train_indices=split['train'],
    )


def test_loader(name, reason, batch_size=256, num_workers=4):
    """The only way to load an official test set. Logs every call."""
    os.makedirs(os.path.dirname(TEST_ACCESS_LOG), exist_ok=True)
    stamp = datetime.datetime.now().isoformat(timespec='seconds')
    with open(TEST_ACCESS_LOG, 'a') as f:
        f.write(f'{stamp}  {name}  {reason}\n')
    test_set = DATASETS[name]['cls'](DATA_DIR, train=False, download=True,
                                     transform=eval_transform(name))
    return DataLoader(test_set, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True)


# ---------------------------------------------------------------------------
# Shift and OOD data. Everything is preprocessed exactly like the in
# distribution eval stream of the model under test: same resize target, same
# channel count, same normalization constants. That removes trivial cues
# like a different value range.
# ---------------------------------------------------------------------------

def _as_id_transform(id_name, needs_resize=False, grayscale_to_rgb=False,
                     rgb_to_gray=False):
    cfg = DATASETS[id_name]
    steps = []
    if needs_resize:
        steps.append(transforms.Resize((cfg['spatial'], cfg['spatial'])))
    if grayscale_to_rgb:
        steps.append(transforms.Grayscale(num_output_channels=3))
    if rgb_to_gray:
        steps.append(transforms.Grayscale(num_output_channels=1))
    steps += [transforms.ToTensor(), transforms.Normalize(cfg['mean'], cfg['std'])]
    return transforms.Compose(steps)


def ood_loader(id_name, ood_name, batch_size=256, num_workers=4):
    """Test split of an OOD dataset, preprocessed like id_name eval data.

    Near and far groups follow the usual CIFAR conventions: for CIFAR-10 the
    near set is CIFAR-100 (and TinyImageNet if present on disk), far sets are
    SVHN and Textures. MNIST keeps FashionMNIST as its classic pair.
    """
    tf = None
    if ood_name == 'cifar100':
        ds = datasets.CIFAR100(DATA_DIR, train=False, download=True,
                               transform=_as_id_transform(id_name))
    elif ood_name == 'cifar10':
        ds = datasets.CIFAR10(DATA_DIR, train=False, download=True,
                              transform=_as_id_transform(id_name))
    elif ood_name == 'svhn':
        ds = datasets.SVHN(os.path.join(DATA_DIR, 'svhn'), split='test', download=True,
                           transform=_as_id_transform(id_name))
    elif ood_name == 'textures':
        ds = datasets.DTD(DATA_DIR, split='test', download=True,
                          transform=_as_id_transform(id_name, needs_resize=True))
    elif ood_name == 'tinyimagenet':
        root = os.path.join(DATA_DIR, 'tiny-imagenet-200', 'val')
        if not os.path.isdir(root):
            raise FileNotFoundError('download tiny-imagenet-200 into data/ first')
        ds = datasets.ImageFolder(root, transform=_as_id_transform(id_name, needs_resize=True))
    elif ood_name == 'fashionmnist':
        ds = datasets.FashionMNIST(DATA_DIR, train=False, download=True,
                                   transform=_as_id_transform(id_name))
    elif ood_name == 'mnist':
        gray = DATASETS[id_name]['in_channels'] == 1
        ds = datasets.MNIST(DATA_DIR, train=False, download=True,
                            transform=_as_id_transform(id_name, needs_resize=True,
                                                       grayscale_to_rgb=not gray))
    else:
        raise ValueError(f'unknown ood dataset {ood_name!r}')
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True)


OOD_SUITES = {
    'cifar10': dict(near=['cifar100', 'tinyimagenet'], far=['svhn', 'textures']),
    'cifar100': dict(near=['cifar10', 'tinyimagenet'], far=['svhn', 'textures']),
    'mnist': dict(near=['fashionmnist'], far=['cifar10']),
}


class CIFAR10C(torch.utils.data.Dataset):
    """One corruption at one severity from the CIFAR-10-C arrays."""

    def __init__(self, corruption, severity, id_name='cifar10'):
        root = os.path.join(DATA_DIR, 'CIFAR-10-C')
        images = np.load(os.path.join(root, f'{corruption}.npy'), mmap_mode='r')
        labels = np.load(os.path.join(root, 'labels.npy'))
        lo, hi = (severity - 1) * 10000, severity * 10000
        self.images = images[lo:hi]
        self.labels = labels[lo:hi]
        cfg = DATASETS[id_name]
        self.tf = transforms.Compose([transforms.ToTensor(),
                                      transforms.Normalize(cfg['mean'], cfg['std'])])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        from PIL import Image
        img = Image.fromarray(np.array(self.images[i]))
        return self.tf(img), int(self.labels[i])


CIFAR10C_CORRUPTIONS = [
    'gaussian_noise', 'shot_noise', 'impulse_noise', 'defocus_blur',
    'glass_blur', 'motion_blur', 'zoom_blur', 'snow', 'frost', 'fog',
    'brightness', 'contrast', 'elastic_transform', 'pixelate',
    'jpeg_compression',
]


def cifar10h_probs():
    """CIFAR-10H human label distributions aligned to the CIFAR-10 test set."""
    path = os.path.join(DATA_DIR, 'cifar10h', 'cifar10h-probs.npy')
    if not os.path.exists(path):
        raise FileNotFoundError('download cifar10h-probs.npy into data/cifar10h/ first')
    return np.load(path)
