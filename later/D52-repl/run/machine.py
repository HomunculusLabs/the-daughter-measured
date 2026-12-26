"""D52-repl: cached CPU decode and independent fan-out of a single last token.
Run only with campaign dpy (one slot / one thread). No stock files edited.
"""
import sys
sys.dont_write_bytecode = True
import time, hashlib, gzip, math, os
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
sys.path.insert(0, str(HERE.parents[1]))
from tools.common import load, WDIR, Daughter

START = time.monotonic()
PR = '74fb9fa31bbea1a3bb2e4b9768c49fae49fcd35f543c7fd8d41838c0c4af788f'
WT = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
SRC = HERE.parent / '20261225-wave7-D52'
PANEL = {'anchor':(5200001,4000,20261225,300,200),
         'fresh':(957252001,12000,957270000,1200,600)}
TEMP, T, UNK = .85, 80, 1
F = torch.float64

def say(*args):
    print(*args, flush=True)

def stamp(msg):
    say(f'wall {time.monotonic()-START:.2f}s', msg)

def sha(blob):
    return hashlib.sha256(blob).hexdigest()

def check_files(stage):
    pr = sha(Path('PREREG.md').read_bytes())
    wt = sha((Path(WDIR)/'model.safetensors').read_bytes())
    say(stage, 'PREREG.md sha256', pr)
    say(stage, 'model.safetensors sha256', wt)
    assert pr == PR and wt == WT

def open_model():
    check_files('PRE')
    torch.set_grad_enabled(False)
    torch.set_num_interop_threads(1)
    m = load(threads=1)
    say('D52-repl | Daughter EIM-1 | original runs/20261225-wave7-D52',
        'torch', torch.__version__, 'threads', torch.get_num_threads(),
        'nice', os.nice(0), m.embed.dtype, m.embed.device)
    assert torch.get_num_threads() == 1 and m.embed.dtype == F
    assert m.vocab[UNK]=='＊' and m.id['~']==0 and m.c['width']==128
    return m

def gen(seed):
    return torch.Generator(device='cpu').manual_seed(seed)

def pretty(text):
    return text.replace('\n','⏎').replace(' ','␣')

def norm(x):
    return x * torch.rsqrt(torch.mean(torch.square(x), dim=-1, keepdim=True) + 1.e-6)

class Bank:
    """Use one delayed half-key per head. No past layer is recomputed.
    A branch call evaluates an arbitrary batch of alternatives after one
    shared prefix and neither reads nor writes a cache for other branches.
    """
    def __init__(self, m, batch):
        self.m, self.batch, self.t = m, batch, 0
        self.tokens = torch.empty((batch,T), dtype=torch.long)
        self.blocks = []
        for layer in range(2):
            pre = f'layers.{layer}.'
            both = [self.head(pre+f'heads.{j}', j, True) for j in (0,1)]
            self.blocks.append((both, m.W[pre+'first'].T, m.W[pre+'second'].T))
        self.ptr = self.head('pointer', 2, False)

    def head(self, name, idx, has_value):
        W = self.m.W
        # Fuse only the linear maps; delay operates on k, never on v or token ids.
        projection = torch.cat([W[name+'.'+s] for s in ('qkv' if has_value else 'qk')]).T.contiguous()
        keys = torch.empty((self.batch,T,128),dtype=F)
        values = torch.empty_like(keys) if has_value else None
        carry = torch.zeros((self.batch,64),dtype=F)
        output = W[name+'.o'].T if has_value else None
        return projection, W['position.'+str(idx)], keys, values, carry, output

    def attend(self, buf, x, branch):
        w, pos, keys, vals, saved, out = buf
        q, k, *vs = (x @ w).split(128,dim=1)
        t = self.t
        if branch:
            assert self.batch == 1
            # Prefix is common, the new diagonal edge is different for each branch.
            diagonal = (q[:,:64]*saved).sum(1)+(q[:,64:]*k[:,64:]).sum(1)
            s = torch.cat((q @ keys[0,:t].T, diagonal[:,None]),1)
        else:
            keys[:,t,:64] = saved
            keys[:,t,64:] = k[:,64:]
            saved.copy_(k[:,:64])
            s = torch.bmm(keys[:,:t+1], q.unsqueeze(-1)).squeeze(-1)
        s = s / math.sqrt(128) + pos[t,:t+1]
        if out is None:
            return s
        p = torch.softmax(s,dim=1)
        if branch:
            v = p[:,:t] @ vals[0,:t] + p[:,t:] * vs[0]
        else:
            vals[:,t] = vs[0]
            v = torch.bmm(p[:,None,:],vals[:,:t+1])[:,0]
        return v @ out

    def step(self, current, *, branch=False, embedding=None):
        m, t = self.m, self.t
        x = m.embed[current] if embedding is None else embedding
        for heads, up, down in self.blocks:
            h = norm(x)
            x = x + (self.attend(heads[0], h, branch) + self.attend(heads[1], h, branch))
            x = x + torch.relu(norm(x) @ up) @ down
        h = norm(x)
        v = h @ m.unembed.T + m.W['bias'][t]
        a = self.attend(self.ptr, h, branch)
        if branch:
            labels = torch.cat((self.tokens[:,:t].expand(len(current),-1),current[:,None]),dim=1)
        else:
            self.tokens[:,t] = current
            labels = self.tokens[:,:t+1]
            self.t += 1
        joined = torch.cat((v,a),dim=1).softmax(1)
        return joined[:,:384].scatter_add(1, labels, joined[:,384:])


def generate(m, first, n):
    """Draw a batch, with an independent stream per seed (stock multinomial)."""
    seeds = [gen(i) for i in range(first,first+n)]
    ids = torch.zeros((n,T+1),dtype=torch.long)
    cache = Bank(m,n)
    err = 0.
    compare = []
    for t in range(T):
        p = cache.step(ids[:,t])
        lp = p.log()
        compare.append(lp[:2].clone())
        lp[:,UNK] = -torch.inf
        dist = (lp/TEMP).softmax(1)
        ids[:,t+1] = torch.cat([torch.multinomial(row,1,generator=rand)
                                for row,rand in zip(dist.unbind(0), seeds)])
    err = (m.forward(ids[:2,:-1]) - torch.stack(compare,1)).abs().max().item()
    assert err < 1e-9,err
    return ids,err


def encode_panel(m, data):
    return ''.join(m.decode(row).replace('\n','⏎')+'\n' for row in data.tolist()).encode('utf-8')

def load_panel(m, panel):
    raw = gzip.decompress(Path(panel+'.txt.gz').read_bytes())
    poems = [m.encode(x.replace('⏎','\n')) for x in raw.decode('utf-8').split('\n')[:-1]]
    mat = torch.tensor(poems)
    assert mat.shape==(PANEL[panel][1],T+1) and encode_panel(m,mat)==raw
    assert (mat[:,0]==0).all() and not (mat==UNK).any()
    if panel=='anchor':
        assert raw == gzip.decompress((SRC/'corpus.txt.gz').read_bytes())
    say(panel, 'decoded sha256',sha(raw))
    return mat

def build(m, panel):
    first,N,*_ = PANEL[panel]
    say(panel, f'{N:,} poems seeds {first}..{first+N-1}, prompt ~, T={TEMP}, {T} draws, {N*T:,} steps')
    groups,errs = [],[]
    for lo in range(0,N,250):
        ids,d = generate(m,first+lo,min(250,N-lo))
        groups.append(ids)
        errs.append(d)
        if lo==0 or (lo+len(ids))%1000==0:
            stamp(f'{panel} generated {lo+len(ids)} / {N}')
    data = torch.cat(groups)
    for i in (0,N//2,N-1):
        assert m.decode(data[i].tolist())==m.generate('~',T,temperature=TEMP,seed=first+i), (panel,i)
    say(f'GATE {panel} stock generate exact 3/3; stock forward log p worst error {max(errs):.3e} over {2*len(groups)} poems')
    raw = encode_panel(m,data)
    if panel=='anchor':
        ref = gzip.decompress((SRC/'corpus.txt.gz').read_bytes())
        say('GATE regenerated original decompressed corpus byte-identical:',raw==ref,
            'bytes',len(raw),'measured',sha(raw),'original',sha(ref))
        assert raw==ref, 'anchor corpus mismatch'
    Path(panel+'.txt.gz').write_bytes(gzip.compress(raw,compresslevel=5,mtime=0))
    assert torch.equal(load_panel(m,panel),data)
    return data

if __name__=='__main__':
    assert sys.argv[1:] == ['anchor']
    model = open_model()
    build(model,'anchor')
    check_files('POST')
    stamp('anchor sampler complete')
