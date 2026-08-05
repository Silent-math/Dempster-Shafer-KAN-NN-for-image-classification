# Datasets: sources and licenses

Everything downloads into `data/` (gitignored). torchvision handles the
first four automatically; the rest need one manual step each.

| Dataset | Source | License / terms | Used for |
|---|---|---|---|
| MNIST | torchvision (LeCun et al.) | CC BY-SA 3.0 | smoke tests, sanity checks |
| FashionMNIST | torchvision (Zalando) | MIT | optional cheap replication |
| CIFAR-10 / CIFAR-100 | torchvision (Krizhevsky) | research use, cite the tech report | main benchmarks |
| SVHN | torchvision (Netzer et al.) | non commercial research use | far OOD |
| Textures (DTD) | torchvision (Cimpoi et al.) | research use | far OOD |
| TinyImageNet | http://cs231n.stanford.edu/tiny-imagenet-200.zip | ImageNet terms, research use | near OOD, unzip into `data/tiny-imagenet-200/` |
| CIFAR-10-C | https://zenodo.org/records/2535967 | CC BY 4.0 (Hendrycks and Dietterich) | corruption suite, untar into `data/CIFAR-10-C/` |
| CIFAR-10H | https://github.com/jcpeterson/cifar-10h | CC BY-NC-SA 4.0 (Peterson et al.) | human label distributions, put `cifar10h-probs.npy` into `data/cifar10h/` |

The OOD preprocessing rule lives in `ekan_ds/data.py`: every OOD set goes
through the in distribution eval transform (same resize, channels and
normalization constants), so a detector cannot win on a trivial range cue.
CIFAR-10H rows align with the official CIFAR-10 test set order.
