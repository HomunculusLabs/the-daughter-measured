"""D87 A: schema-first hypothesis. Retain this even when wrong.
Rows = successive positions. W[out,in]; norm is RMS; scores share one market.
"""
import sys
sys.dont_write_bytecode = True
import numpy as np
from tables import load, digest, ROOT


def unit(x):
    return x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-5)


def softmax(score):
    e = np.exp(score - score.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class Blind:
    def __init__(self, cfg, vocab, weights, dtype=np.float32):
        self.cfg = cfg
        self.vocab = vocab
        self.w = {k:v.astype(dtype, copy=False) for k,v in weights.items()}
        self.scale = dtype(cfg['width'] ** -0.5)
        def book(side):
            return self.w[side+'.word'] + self.w[side+'.meaning'] @ self.w['descriptors']
        self.embed = np.ascontiguousarray(book('input').T)
        self.output = book('output')

    def forward(self, ids, trace=None):
        w = self.w
        ids = np.asarray(ids, dtype=np.intp)
        n = len(ids)
        assert ids.ndim == 1 and 1 <= n <= self.cfg['period']
        assert (ids >= 0).all() and (ids < len(self.vocab)).all()
        t = {} if trace is None else trace
        mask = np.triu(np.ones((n,n), dtype=bool), k=1)

        def score(x, path, slot):
            q = x @ w[path+'.q'].T
            k = x @ w[path+'.k'].T
            sim = (q @ k.T) * self.scale + w[f'position.{slot}'][:n,:n]
            return np.where(mask, -np.inf, sim)

        x = t['input'] = self.embed[ids]
        for i in range(self.cfg['layers']):
            root = f'layers.{i}'
            z = unit(x)
            for j in range(self.cfg['heads']):
                path = root + f'.heads.{j}'
                a = t[path] = softmax(score(z, path, j))
                v = z @ w[path+'.v'].T
                x = x + (a @ v) @ w[path+'.o'].T
            f = np.maximum(0, unit(x) @ w[root+'.first'].T)
            t[root+'.relu'] = f
            x = t[root] = x + f @ w[root+'.second'].T
        z = t['final'] = unit(x)
        by_word = t['vocab'] = z @ self.output + w['bias'][:n]
        by_position = t['pointer'] = score(z, 'pointer', self.cfg['heads'])
        joint = t['joint'] = softmax(np.concatenate([by_word, by_position], axis=-1))
        p = joint[:, :len(self.vocab)].copy()
        for j, tok in enumerate(ids):
            p[:,tok] += joint[:,len(self.vocab)+j]
        return p


DIAG = ('~', '愛', '~我是', '~我愛你。我愛', '~冬月兒\n你我~春天。', '~唱時絲詩＊誰愛誰', '妳愛妳愛妳')

if __name__ == '__main__':
    from datetime import datetime
    print('D87 A before stock import or source read', datetime.now().astimezone().isoformat())
    for path in ('PREREG.md', 'schema.py', 'tables.py', 'blind.py', ROOT/'model.safetensors', ROOT/'config.json'):
        print(str(path), digest(path))
    cfg, vocab, w = load()
    print('stock config', cfg)
    m = Blind(cfg, vocab, w)
    for s in DIAG:
        ids = [vocab.index(ch) for ch in s]
        t = {}
        p = m.forward(ids, t)
        assert np.isfinite(p).all() and np.allclose(p.sum(axis=1),1)
        print('A guess', repr(s), 'best', repr(vocab[p[-1].argmax()]), 'P', p[-1].max(),
              'copy sum', t['joint'][-1,len(vocab):].sum(), 'shape', p.shape)
    print('Completed schema-first forward. Now inspecting scales, independent of reference.')
    for name, x in sorted(w.items()):
        print(f'{name:23s} {str(x.shape):12s} {x.dtype} mean={x.mean():.6g} std={x.std():.6g} extrema=[{x.min():.6g},{x.max():.6g}]')
        if name.startswith('position'):
            print('corner', x[:4,:4], 'last edges', x[-1,[0,1,2,-3,-2,-1]])
    for name, x in [('embed', m.embed), ('output', m.output.T)]:
        print(name, 'std', x.std(), 'mean l2', np.linalg.norm(x,axis=1).mean(), 'dim mean std', x.mean(axis=1).std())
    print('A done, torch imported?', 'torch' in sys.modules, 'daughter imported?', 'daughter' in sys.modules)
