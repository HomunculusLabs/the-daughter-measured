"""D61 gate 3: do my readers agree with the repositories' own code? Prints to gates.txt.
Imports tributes/*/model.py (both read in full first: plain torch modules, no file, network or shell access)."""
import importlib.util
import os
import sys
import warnings

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
sys.dont_write_bytecode = True
import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

torch.set_num_threads(1)
RUN = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RUN)
import readers as R  # noqa: E402


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


ok = True
s, p = R.S(), R.P()
g = torch.Generator().manual_seed(1)

# S against its own module, and the poem its card promises
theirs = module("s_model", os.path.join(R.SDIR, "model.py")).Words(len(s.vocab))
theirs.load_state_dict(load_file(os.path.join(R.SDIR, "model.safetensors")))
theirs.eval()
ids = torch.randint(0, 1666, (8, 101), generator=g)
with torch.no_grad():
    d = (theirs(ids).double() - s.forward(ids)[0] @ s.table.T).abs().max().item()
print(f"S: largest logit difference between my reader and the repository's module, 8 x 101 random tokens: {d:.1e}")
ok &= d < 1e-4
with torch.no_grad():
    half, past = s.forward(ids[:, :40])
    rest, _ = s.forward(ids[:, 40:], past)
    d = (torch.cat([half, rest], 1) - s.forward(ids)[0]).abs().max().item()
print(f"S: reading in two pieces with the cache gives the same states: {d:.1e}")
ok &= d < 1e-9

s32 = R.S(torch.float32)
torch.manual_seed(104)
x = torch.tensor([[2, 2]] * 32)
with torch.no_grad():
    for _ in range(30):
        logits = (s32.forward(x)[0][:, -1] @ s32.table.T) / 0.8
        logits[:, :2] = -torch.inf
        x = torch.cat([x, torch.multinomial(logits.softmax(-1), 1)], 1)
poem = s.text(x[16, 2:].tolist())
print("S: seed 104, batch 32, temperature 0.8, index 16:", " / ".join(poem.split("\n")))
ok &= poem == "old toy\ni blow it clean\nsummer is a name"
print("   equals the poem on its card:", poem == "old toy\ni blow it clean\nsummer is a name")

# P against its own module
pm = module("p_model", os.path.join(R.PDIR, "model.py"))
theirs = pm.PoetiLM(pm.PoetiConfig.from_json(os.path.join(R.PDIR, "config.json")))
theirs.load_state_dict(load_file(os.path.join(R.PDIR, "poeti.safetensors")))
theirs.eval()
ids = torch.randint(0, 1024, (8, 200), generator=g)
with torch.no_grad():
    d = (theirs(ids)[0].double() - p.forward(ids)[0] @ p.table.T).abs().max().item()
print(f"P: largest logit difference between my reader and the repository's module, 8 x 200 random tokens: {d:.1e}")
ok &= d < 1e-4
with torch.no_grad():
    half, past = p.forward(ids[:, :70])
    rest, _ = p.forward(ids[:, 70:], past)
    d = (torch.cat([half, rest], 1) - p.forward(ids)[0]).abs().max().item()
print(f"P: reading in two pieces with the cache gives the same states: {d:.1e}")
ok &= d < 1e-9
t = "My father's voice, a steady flame,\nhis hands weaving through the quiet night.\n春天 — é"
print("P: my encoder and decoder give a text back unchanged, Chinese and dash included:", p.raw(p.encode(t)).decode() == t)
ok &= p.raw(p.encode(t)).decode() == t
print("GATE 3:", "PASS" if ok else "FAIL")
sys.exit(not ok)
