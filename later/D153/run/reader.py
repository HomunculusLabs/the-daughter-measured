"""D153: float64 inference, one history shared by all unrelated candidate continuations.
All edits are ephemeral. Only the post-candidate readout can ever take a copy override.
"""
from __future__ import annotations
import copy, math
import torch
from torch.nn import functional as F

BREAKS = '。？！\n~'
TEMPERATURE = .85
SQ = math.sqrt(128.)

def norm(x):
    return x / torch.sqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def mlp(W, layer, x):
    h = F.linear(norm(x), W[layer+'.first']).relu()
    return x + F.linear(h, W[layer+'.second'])


def mixed_logp(vocab, scores, ids):
    prob = torch.cat([vocab, scores], -1).softmax(-1)
    return prob[..., :384].scatter_add(-1, ids, prob[..., 384:]).log()


def sampled(lp):
    z = lp/TEMPERATURE
    z[..., 1] = -torch.inf
    return z.softmax(-1)


class Stepper:
    """Only used to generate stock prefixes; unshifted keys retained until queried."""
    def __init__(self, m, n, width=80):
        self.m, self.W, self.t = m, m.W, 0
        self.ids = torch.empty((n, width), dtype=torch.long)
        self.store = {}
        for k in m.W:
            if k.endswith('.k') or k.endswith('.v'):
                self.store[k] = m.embed.new_empty(n, width, 128)

    def sublayer(self, state, key, index):
        t, w = self.t, self.W
        q = F.linear(state, w[key+'.q'])
        K = self.store[key+'.k']
        K[:,t] = F.linear(state, w[key+'.k'])
        dots = torch.bmm(K[:, :t+1, 64:], q[:,64:,None]).squeeze(-1)
        if t:
            dots[:,1:] += torch.bmm(K[:, :t, :64], q[:,:64,None]).squeeze(-1)
        scores = dots/SQ + w['position.'+str(index)][t,:t+1]
        if index == 2:
            return scores
        V = self.store[key+'.v']
        V[:,t] = F.linear(state, w[key+'.v'])
        return F.linear(torch.bmm(scores.softmax(-1)[:,None], V[:,:t+1]).squeeze(1), w[key+'.o'])

    def next(self, token):
        self.ids[:,self.t] = token
        x = self.m.embed[token]
        for layer in ('layers.0','layers.1'):
            z = norm(x)
            a, b = [self.sublayer(z, layer+'.heads.'+str(k), k) for k in (0,1)]
            x = mlp(self.W, layer, x + (a+b))
        z = norm(x)
        s = self.sublayer(z,'pointer',2)
        logits = F.linear(z, self.m.unembed, self.W['bias'][self.t])
        self.t += 1
        return mixed_logp(logits, s, self.ids[:,:self.t])


def generation_gate(m):
    test = torch.randint(384, (5,80), generator=torch.Generator().manual_seed(1530862010))
    decoder = Stepper(m, len(test))
    new = torch.stack([decoder.next(a) for a in test.T],1)
    err = float((new-m.forward(test)).abs().amax())
    assert err < 1e-9, err
    return err


def stock_poems(m, n, base, log):
    pages = []
    assert m.id['~'] == 0
    for start in range(0,n,96):
        size = min(96, n-start)
        gen = [torch.Generator().manual_seed(base+start+k) for k in range(size)]
        decoder = Stepper(m, size)
        matrix = torch.zeros((81,size),dtype=torch.long)
        for t in range(80):
            probs = sampled(decoder.next(matrix[t]))
            matrix[t+1] = torch.cat([torch.multinomial(pi, 1, generator=g) for pi,g in zip(probs,gen)])
        pages.extend(m.decode(row) for row in matrix.T.tolist())
    check = [0,min(n-1,96),n//2,n-1]
    for j in check:
        assert pages[j] == m.generate('~',80,temperature=TEMPERATURE,seed=base+j), base+j
    assert all(len(text)==81 and '＊' not in text and text[0]=='~' for text in pages)
    log('generate',base,'..',base+n-1,'n',n,'T=0.85 bare ~ + 80 masked id=1; stock.generate parity seeds', [base+j for j in check], 'PASS')
    return pages


class Patch:
    def __init__(self, old, index, delta):
        self.old, self.i, self.delta = old, index, delta

    def __getitem__(self, ids):
        vals = self.old[ids]
        vals[:,self.i] += self.delta
        return vals


def stock_tests(m, prefix, c, i, delta, p0, lp, raw, new_value, err):
    """Independent plain serial-history check using stock forward and a last-row mask only."""
    n = c.numel(); t = len(prefix)
    sample = [0, n-1]
    sub = torch.cat([prefix.expand(4,t), c[sample].repeat(2)[:,None]],-1)
    b = i+1
    ref = copy.copy(m)
    def compare(name, y, truth):
        v = float((y-truth).abs().max())
        err[name] = max(v,err.get(name,0.))
        assert v < 1e-9, (name,v)
    ref.embed = Patch(m.embed, i, torch.zeros_like(delta[0]))
    compare('sham', ref.forward(sub), m.forward(sub))
    ref.embed = Patch(m.embed, i, delta.repeat_interleave(2,0))
    for mode in ['full','off','cut']:
        def overwrite(x, name, head):
            z = m._scores(x, name, head)
            if name=='pointer':
                compare('raw_score',raw[:,sample],z[:,-1,b].reshape(2,2))
                if mode=='off': z[:,-1,:] = -torch.inf
                if mode=='cut': z[:,-1,b] = -torch.inf
            return z
        ref._scores = overwrite
        cache = {}
        truth = ref.forward(sub,cache)
        compare('token_'+mode, p0[:,None], truth[:,-2].reshape(2,2,384))
        compare('after_'+mode, lp[mode][:,sample], truth[:,-1].reshape(2,2,384))
        if mode=='full':
            # Reassign the already normalized copy mass without rescoring.
            before = truth[:,-1].exp()
            alt = before.clone()
            val = cache['copy'][:,-1,b]
            alt[:,int(prefix[b])] -= val
            alt[:,new_value] += val
            compare('retag_probability',lp['retag'][:,sample].exp(), alt.reshape(2,2,384))
    err['tested'] = err.get('tested',0)+1


class Reader:
    def __init__(self,m):
        self.m, self.W = m, m.W
        self.break_ids = m.encode(BREAKS)
        assert 1 not in self.break_ids
        self.codes = (m.W['input.meaning'][:,96:115] @ m.W['descriptors'][96:115]).T
        self.err = {}

    def read(self, site, sign, check=False):
        """Read two donor settings. Parallel candidate rows are mutually invisible.

        Layout: t prefix rows; one duplicate time t per candidate, each seeing
        prefix and itself. The first 64 dims of every candidate key come from t-1.
        """
        m, W = self.m, self.W
        prefix = torch.tensor(m.encode(site.pref))
        i, b, t = site.i, site.i+1, len(prefix)
        c = torch.tensor(site.candidates)
        n = len(c)
        assert b<t and len(set(c.tolist()) & set(prefix.tolist()))==0
        val = int(prefix[b]); isbreak = val in self.break_ids
        alt = int(prefix[i]) if isbreak else m.id[sign]
        assert not isbreak or m.id[sign]==val
        assert (alt in self.break_ids) != isbreak
        delta = self.codes[list(site.donors)] - self.codes[prefix[i]]
        group = torch.cat([prefix,c])
        x = m.embed[group].repeat(2,1,1)
        x[:,i] += delta
        if check:
            d = W['descriptors'][:,int(prefix[i])].repeat(2,1)
            d[:,96:115] = W['descriptors'][96:115,list(site.donors)].T
            reconstructed = W['input.word'][:,int(prefix[i])] + F.linear(d, W['input.meaning'])
            err = (reconstructed-x[:,i]).abs().max().item()
            self.err['isolated_rows']=max(self.err.get('isolated_rows',0),err)
            assert err < 1e-12
        # Score each prefix query globally, but suffix queries only against the
        # same prefix and their own key. All suffix rows have the same position.
        def attention(z,name,head):
            K = F.linear(z, W[name+'.k'])
            Q = F.linear(z, W[name+'.q'])
            if head==2: Q = Q[:,t-1:]
            left = F.pad(K[:,:t-1,:64], (0,0,1,0))
            history = torch.cat([left,K[:,:t,64:]],-1)
            past = torch.bmm(Q,history.transpose(1,2))/SQ
            self_key = torch.cat([K[:,t-1:t,:64].expand(-1,n,-1),K[:,t:,64:]],-1)
            own = (Q[:,-n:]*self_key).sum(-1,keepdim=True)/SQ
            pos = W['position.'+str(head)]
            own += pos[t,t]
            past[:,-n:] += pos[t,:t]
            post = torch.cat([past[:,-n:], own], -1)
            if head==2:
                prior = past[:,0]+pos[t-1,:t]
                predecessor = (Q[:,-n:,:64] * K[:,i:i+1,:64]).sum(-1)/SQ
                direct = (Q[:,-n:,64:] * K[:,b:b+1,64:]).sum(-1)/SQ
                e = (predecessor+direct+pos[t,b]-post[:,:,b]).abs().max().item()
                self.err['split']=max(self.err.get('split',0),e)
                assert e<1e-9
                return prior, post, predecessor
            first = (past[:,:t] + pos[:t,:t]).masked_fill(mask, -torch.inf).softmax(-1)
            other = post.softmax(-1)
            V = F.linear(z,W[name+'.v'])
            h = torch.bmm(torch.cat([first,other[:,:,:t]],1),V[:,:t])
            h[:,t:] += other[:,:,t:]*V[:,t:]
            return F.linear(h,W[name+'.o'])
        mask = torch.ones(t,t,dtype=torch.bool).triu(1)
        for layer in ('layers.0','layers.1'):
            z = norm(x)
            out = attention(z,layer+'.heads.0',0)+attention(z,layer+'.heads.1',1)
            x = mlp(W,layer,x+out)
        z = norm(x)
        prior, post, shifted = attention(z,'pointer',2)
        vocab0 = F.linear(z[:,t-1],m.unembed,W['bias'][t-1])
        vocab1 = F.linear(z[:,t:],m.unembed,W['bias'][t])
        p0 = mixed_logp(vocab0,prior,prefix.expand(2,-1))
        ids = torch.cat([prefix.expand(n,-1),c[:,None]],1).expand(2,-1,-1)
        reassigned = ids.clone(); reassigned[:,:,b] = alt
        except_b = post.clone(); except_b[:,:,b] = -torch.inf
        # Retain raw logits and renormalize the whole vocabulary + slot set;
        # masking or moving an individual slot does not touch duplicates.
        lp = {'full': mixed_logp(vocab1,post,ids),
              'off': vocab1.log_softmax(-1),
              'cut': mixed_logp(vocab1,except_b,ids),
              'retag': mixed_logp(vocab1,post,reassigned)}
        if check:
            stock_tests(m,prefix,c,i,delta,p0,lp,post[:,:,b],alt,self.err)
        prob = sampled(p0)
        data = {'p':prob[:,c], 'raw':post[:,:,b].clone(), 'shifted':shifted}
        for arm, y in lp.items():
            dist = sampled(y)
            data[arm] = dist[:,:,self.break_ids].sum(-1)
            data['exact_'+arm] = dist[:,:,m.id[sign]].clone()
        return data
