# /home/a/PycharmProjects/crpc/util/utils.py
# ======================================
# util/utils.py
# ======================================
import os
import random
import numpy as np
import torch

def fix_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # for determinism, if needed:
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
