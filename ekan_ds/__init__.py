"""Shared experiment machinery for the matched factorial study.

The notebooks are the entry points; this package only holds the code that
every model in a comparison must share exactly: datasets and splits, the
model family, one training loop, one evaluation path, manifests and
benchmarks. Anything exploratory stays in the notebooks.
"""

from . import data, models, pipeline, metrics, benchmark  # noqa: F401
