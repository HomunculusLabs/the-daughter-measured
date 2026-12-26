"""Read the small F32 safetensors exhibit without safetensors, Torch or model code."""
from pathlib import Path
import json
from hashlib import sha256
import numpy as np

BASE = Path('~/Projects/daughter-eim1')
ROOT = BASE / 'weights' / 'daughter-eim1'
STOCK = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'

def digest(file):
    return sha256(Path(file).read_bytes()).hexdigest()


def load(folder=ROOT):
    folder = Path(folder)
    raw = (folder / 'model.safetensors').read_bytes()
    if sha256(raw).hexdigest() != STOCK:
        raise ValueError('not the registered stock file')
    start = 8 + int.from_bytes(raw[:8], 'little')
    schema = json.loads(raw[8:start])
    views = {}
    for name, spec in schema.items():
        if name == '__metadata__':
            continue
        a, b = spec['data_offsets']
        shape = spec['shape']
        assert spec['dtype'] == 'F32' and b-a == 4*np.prod(shape)
        views[name] = np.frombuffer(raw, dtype='<f4', count=(b-a)//4,
                                    offset=start+a).reshape(shape)
    config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
    return config['config'], config['vocab'], views
