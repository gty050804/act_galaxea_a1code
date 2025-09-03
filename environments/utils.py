import random
import torch
import numpy as np

def set_seed_full(pid):
    random.seed(pid)
    torch.manual_seed(pid)
    torch.cuda.manual_seed(pid)
    np.random.seed(pid)


import time
class Rate:
    def __init__(self, rate):
        self._last_global_time = time.time()

        self._interval = 1.0 / rate

    def sleep(self):
        current_time = time.time()
        elapsed_time = current_time - self._last_global_time

        if elapsed_time < self._interval:
            time.sleep(self._interval - elapsed_time)

        self._last_global_time = time.time()

