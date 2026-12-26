"""Look only at public callable signatures after schema-first freeze."""
import sys
sys.dont_write_bytecode = True
import inspect
from np_env import np
from tables import BASE, ROOT, digest, STOCK
assert digest(ROOT/'model.safetensors') == STOCK
sys.path.append(str(BASE))
from daughter import Daughter
import torch
torch.set_num_threads(1)
if __name__ == '__main__':
    print('A freeze', digest('freeze.txt'), 'before comparing')
    for k in vars(Daughter):
        if not k.startswith('_') and callable(getattr(Daughter,k)):
            print(k, inspect.signature(getattr(Daughter,k)))
