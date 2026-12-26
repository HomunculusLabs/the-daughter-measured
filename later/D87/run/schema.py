"""Schema ONLY. No tensor bytes or implementation. Run before preregistration."""
import json, pathlib
p = pathlib.Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
with p.open('rb') as f:
    n = int.from_bytes(f.read(8), 'little')
    info = json.loads(f.read(n))
for k in sorted(info):
    if k != '__metadata__':
        print(k,info[k]['dtype'],info[k]['shape'])
