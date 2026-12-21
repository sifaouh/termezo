import contextlib
import os
import random

import numpy as np
import torch


def reset_randomness(seed: int):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Deterministic cuDNN
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark   = False
    # use_deterministic_algorithms is off: mm/mv/bmm raise unless CUBLAS_WORKSPACE_CONFIG=:4096:8
    # is exported before process start. Only FIM-MeZO needs it (atomicAdd order in Σgrad² flips
    # top-k near-ties); terMeZO's P∪Q mask is already bit-for-bit reproducible.
    torch.set_float32_matmul_precision('high')
    torch._dynamo.config.cache_size_limit = 16


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@contextlib.contextmanager
def temp_seed(seed):
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)
