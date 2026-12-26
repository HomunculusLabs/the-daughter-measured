"""Short-page incremental decoder for D15-repl. One per-seed stock draw at a time."""
import torch


def norm(a):
    return a * (a.square().mean(dim=-1, keepdim=True) + 1.e-6).rsqrt()


class Page:
    # No context slides: the longest input in the study is 80 tokens.
    def __init__(self, m, count, length=80):
        self.m, self.w = m, m.W
        self.names = [[f'layers.{layer}.heads.{j}' for j in (0, 1)] for layer in (0, 1)]
        self.maps, self.keys, self.vals, self.lag = {}, {}, {}, {}
        for n in sum(self.names, []) + ['pointer']:
            ends = 'qk' if n == 'pointer' else 'qkv'
            self.maps[n] = torch.cat([self.w[n + '.' + k] for k in ends]).T.contiguous()
            self.keys[n] = m.embed.new_empty((count, length, 128))
            self.lag[n] = m.embed.new_zeros((count, 64))
            if n != 'pointer':
                self.vals[n] = torch.empty_like(self.keys[n])

    def attend(self, u, n, pos, t):
        chunks = (u @ self.maps[n]).split(128, dim=-1)
        key = self.keys[n]
        key[:, t, :64] = self.lag[n]
        key[:, t, 64:] = chunks[1][:, 64:]
        self.lag[n] = chunks[1][:, :64]
        z = torch.bmm(key[:, :t+1], chunks[0].unsqueeze(2)).squeeze(2)
        z = z / (128 ** .5) + self.w['position.' + str(pos)][t, :t+1]
        if n == 'pointer':
            return z
        self.vals[n][:, t] = chunks[-1]
        mixed = torch.bmm(z.softmax(1).unsqueeze(1), self.vals[n][:, :t+1]).squeeze(1)
        return mixed @ self.w[n + '.o'].T

    def step(self, history):
        t = history.size(1)-1
        x = self.m.embed[history[:, t]]
        for layer, (a, b) in enumerate(self.names):
            h = norm(x)
            x = x + (self.attend(h, a, 0, t) + self.attend(h, b, 1, t))
            name = 'layers.' + str(layer)
            nonlinear = torch.relu(norm(x) @ self.w[name + '.first'].T)
            x = x + nonlinear @ self.w[name + '.second'].T
        h = norm(x)
        vocab = h @ self.m.unembed.T + self.w['bias'][t]
        ptr = self.attend(h, 'pointer', 2, t)
        joined = torch.cat((vocab, ptr), dim=1).softmax(1)
        return joined[:, :384].scatter_add(1, history, joined[:, 384:])


def seeds_to_text(m, seeds, check=False):
    n = len(seeds)
    streams = [torch.Generator().manual_seed(x) for x in seeds]
    stepper = Page(m, n)
    page = torch.full((n, 81), m.id['~'], dtype=torch.long)
    saved = []
    for t in range(80):
        p = stepper.step(page[:, :t+1])
        if check:
            saved.append(p)
        p = p.log()
        p[:, 1] = -torch.inf
        p = (p / .85).softmax(-1)
        page[:, t+1] = torch.cat([torch.multinomial(row, 1, generator=g)
                                  for g, row in zip(streams, p.unbind())])
    texts = [m.decode(seq) for seq in page.tolist()]
    if check:
        ref = m.forward(page[:, :-1]).exp()
        delta = (ref - torch.stack(saved, dim=1)).abs()
        print(f'GATE decoder vs stock |Δp| max={delta.max():.5g} over {delta.numel()} probabilities')
        assert delta.max() < 1.e-10
    return texts


def generate(m, start, count, nstock):
    data = []
    checkpoint = 0
    for k in range(0, count, 96):
        batch = range(start+k, min(start+count, start+k+96))
        data += seeds_to_text(m, batch, check=(k == 0))
        if len(data) // 1200 > checkpoint or len(data) == count:
            checkpoint = len(data) // 1200
            print(f'Generated {len(data)}/{count} starting at seed {start}')
    assert len(data) == count and all(len(t) == 81 and t.startswith('~') and '＊' not in t and
                                      set(t) <= set(m.vocab) for t in data)
    checks = [i*(count-1)//(nstock-1) for i in range(nstock)]
    for i in checks:
        if data[i] != m.generate('~', 80, temperature=.85, seed=start+i):
            raise AssertionError(f'stock poem mismatch: {start+i}')
    print('GATE generate() verbatim', nstock, '/', nstock, 'seeds', [start+i for i in checks])
    return data


def as_bytes(poems):
    return ''.join(p.replace('\n', '⏎')+'\n' for p in poems).encode()
