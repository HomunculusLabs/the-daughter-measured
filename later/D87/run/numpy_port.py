"""D87 B: plain NumPy EIM-1 inference from tensors, diagnostic call outputs and caches.

No dependency on the Python reference. See tables.py for the F32 reader. Usage:
    m = NumpyDaughter.load(dtype=np.float32)
    cache = {}
    logp = m.forward(m.encode('~我愛你。我愛'), cache)
    p_next = np.exp(logp[-1])  # raw, BEFORE sampling constraints
One sequence [T] -> [T,V]; batched [B,T] -> [B,T,V], no padding.
"""
import numpy as np
from tables import load as load_tables, ROOT


def _softmax(a):
    w = np.exp(a - np.max(a, axis=-1, keepdims=True))
    return w / w.sum(axis=-1, keepdims=True)


def _key_score(q, k, lag):
    # Construct two score planes. Only the first half looks at the previous
    # key. Column zero has no predecessor; its contribution there is zero.
    # Values and the pointer's token ids never move. Other modes for tests.
    if lag == 'none':
        return q @ k.swapaxes(-1, -2)
    q_lag, q_now = np.split(q, 2, axis=-1)
    k_lag, k_now = np.split(k, 2, axis=-1)
    if lag == 'second':
        q_now, q_lag = q_lag, q_now
        k_now, k_lag = k_lag, k_now
    elif lag != 'first':
        raise ValueError(lag)
    result = q_now @ k_now.swapaxes(-1, -2)
    result[...,1:] += q_lag @ k_lag[:,:-1].swapaxes(-1,-2)
    return result


class NumpyDaughter:
    @classmethod
    def load(cls, folder=ROOT, dtype=np.float32):
        return cls(*load_tables(folder),dtype=dtype)

    def __init__(self, cfg, vocab, weights, dtype=np.float32):
        self.vocab = tuple(vocab)
        self.to_id = {char:i for i,char in enumerate(self.vocab)}
        self.cfg = cfg
        self.dtype = np.dtype(dtype)
        self.w = {name:array.astype(dtype,copy=False) for name,array in weights.items()}
        self.scale = self.dtype.type(cfg['width'] ** -0.5)
        def table(side):
            return self.w[side+'.word'] + self.w[side+'.meaning'] @ self.w['descriptors']
        self.embedding = np.ascontiguousarray(table('input').T)
        self.unembed = table('output')

    def encode(self, text):
        return [self.to_id.get(ch,1) for ch in text]

    def forward(self, ids, cache=None, *, eps=1e-6, head_lag='first', pointer_lag='first',
                swap_positions=False, copy_mode='normal'):
        """Return log probabilities. Keyword-only switches are diagnostic wrong ports."""
        ids = np.asarray(ids)
        single = ids.ndim==1
        if single:
            ids = ids[None,:]
        if ids.ndim!=2 or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError('integer ids [T] or [B,T] required')
        b,t = ids.shape
        if b<1 or not 1<=t<=self.cfg['period'] or np.min(ids)<0 or np.max(ids)>=len(self.vocab):
            raise ValueError('empty or out of range input')
        w = self.w
        def keep(name, value):
            if cache is not None:
                cache[name] = value[0] if single else value
            return value
        def norm(x):
            return x/np.sqrt(np.mean(x*x, axis=-1, keepdims=True)+eps)
        def scores(x, path, idx, lag):
            q,k = (x @ w[path+'.'+s].T for s in ('q','k'))
            # Frozen position matrices include the upper-triangle causal mask.
            return self.scale*_key_score(q,k,lag) + w[f'position.{idx}'][:t,:t]

        x = self.embedding[ids]
        for layer in range(self.cfg['layers']):
            path = f'layers.{layer}'
            z = norm(x)
            for head in range(self.cfg['heads']):
                h = path+f'.heads.{head}'
                idx = (1-head) if swap_positions else head
                attn = keep(h, _softmax(scores(z,h,idx,head_lag)))
                v = z @ w[h+'.v'].T
                x = x + (attn @ v) @ w[h+'.o'].T
            a = keep(path+'.mlp', np.maximum(0, norm(x) @ w[path+'.first'].T))
            x = x + a @ w[path+'.second'].T
        z = norm(x)
        words = z @ self.unembed + w['bias'][:t]
        if copy_mode == 'off':
            keep('copy', np.zeros((b,t,t),dtype=self.dtype))
            return keep_output(np.log(_softmax(words)),single)
        ptr = scores(z,'pointer',self.cfg['heads'],pointer_lag)
        joint = _softmax(np.concatenate([words,ptr],axis=-1))
        copy = keep('copy',joint[...,len(self.vocab):])
        p = joint[...,:len(self.vocab)].copy()
        if copy_mode == 'shift':
            ids = np.roll(ids,1,axis=1)
        elif copy_mode != 'normal':
            raise ValueError(copy_mode)
        # Successive adds, not buffered fancy indexing: duplicate ids matter.
        for j in range(t):
            p[np.arange(b),:,ids[:,j]] += copy[:,:,j]
        return keep_output(np.log(p),single)


def keep_output(x,single):
    return x[0] if single else x
