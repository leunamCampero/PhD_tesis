"""RLHF for cycling-network design: a recommender that learns stakeholders' preferences.

On Windows the conda builds of numpy/scipy (MKL, libiomp5md) and torch (libomp) ship two
OpenMP runtimes; using both in one process aborts with "OMP: Error #15". The networks here are
tiny, so torch runs on one thread and the duplicate runtime is allowed.
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa: E402

torch.set_num_threads(1)
