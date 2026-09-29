"""Controlled simulation of retaining prerequisite-graph beliefs across sequential learners."""

import os

# Single-threaded BLAS keeps matrix products, and therefore the recorded outcomes, bit-for-bit reproducible.
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

__version__ = "1.0.0"
