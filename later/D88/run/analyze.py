"""D88. From this run directory: dispatcher/dpy analyze.py
Then use the same wrapper on report.py for the maps/summary. CPU only. Outputs stay local.
The loop is generated incrementally, but *every* emitted block is then replayed with the
unmodified forward pass and identical uniforms (or a previously replayed CDF interval).
"""
import sys
sys.dont_write_bytecode = True
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import time
HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
from common import WDIR, load, poem
import torch
from daughter import rms_norm

WEIGHT = Path(WDIR) / 'model.safetensors'
EXPECTED = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
TS = (0.05, 0.10)
N = 384
BATCH = 32
CAP = 64
T0 = time.monotonic()
LOG = None

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def log(*a):
    msg = ' '.join(map(str, a))
    print(msg, file=LOG, flush=True)
    print(f'wall={time.monotonic()-T0:.1f}s', msg, flush=True)

def js(row):
    return json.dumps(row, ensure_ascii=False, separators=(',',':'))

def write(f, row):
    f.write(js(row) + '\n')

def batches(rows, size=BATCH):
    for i in range(0,len(rows),size):
        yield rows[i:i+size]

def cdf(lp, temp):
    prob = (lp/temp).softmax(-1)
    c = prob.cumsum(-1).clamp_max_(1.)
    c[..., -1] = 1.
    return c

def draw(lp, u, temp):
    if temp == 0.:
        return lp.argmax(-1)
    return torch.searchsorted(cdf(lp,temp), u.contiguous().unsqueeze(-1), right=True).squeeze(-1)

class Decoder:
    def __init__(self, m):
        self.m = m
        self.count = Counter()
        self.err = 0.0
        self.mingap = float('inf')
        self.intervals = {}
        self.edges = {}
        self.edgefile = open('edges.jsonl','w',encoding='utf8')

    def kv(self, texts, temp, uniforms, test=None):
        """Generate until we have 129 tokens; include the draw conditioned on all 128.
        The shifted first key half and the unshifted second half follow Daughter._scores.
        At each slide the retained page is *re-encoded*, not an inherited KV cache.
        If test is provided feed arbitrary tokens instead, to test off-manifold states.
        """
        m = self.m
        W = m.W
        B, pre = len(texts), len(texts[0])
        assert all(len(s)==pre for s in texts) and pre in (1,2,65)
        ids = torch.empty((B,129),dtype=torch.long)
        ids[:,:pre] = torch.tensor([m.encode(s) for s in texts])
        if test is not None:
            ids[:,pre:] = test
        names = [f'layers.{l}.heads.{i}' for l in range(2) for i in range(2)]
        K = {n:torch.empty((B,129,128),dtype=torch.float64) for n in names+['pointer']}
        V = {n:torch.empty((B,128,128),dtype=torch.float64) for n in names}
        for v in K.values():
            v[:,0,:64].zero_()
        all_lp = torch.empty((B,129-pre,N),dtype=torch.float64)
        def score(x,n,i,t):
            k = x @ W[n+'.k'].T
            K[n][:,t+1,:64] = k[:,:64]
            K[n][:,t,64:] = k[:,64:]
            q = x @ W[n+'.q'].T
            return torch.bmm(K[n][:,:t+1], q.unsqueeze(-1)).squeeze(-1)/math.sqrt(128) + W['position.'+str(i)][t,:t+1]
        for t in range(128):
            x = m.embed[ids[:,t]]
            for l in range(2):
                h, add = rms_norm(x), 0
                for i in range(2):
                    n = names[2*l+i]
                    a = score(h,n,i,t).softmax(-1)
                    V[n][:,t] = h @ W[n+'.v'].T
                    add = add + torch.bmm(a[:,None,:],V[n][:,:t+1]).squeeze(1) @ W[n+'.o'].T
                x = x + add
                x = x + ((rms_norm(x) @ W[f'layers.{l}.first'].T).relu() @ W[f'layers.{l}.second'].T)
            x = rms_norm(x)
            # For prefill we still need the pointer keys on every retained token.
            copy_logits = score(x,'pointer',2,t)
            if t < pre-1:
                continue
            z = x @ m.unembed.T + W['bias'][t]
            both = torch.cat((z,copy_logits),dim=1).softmax(-1)
            prob = both[:,:N].clone().scatter_add_(1,ids[:,:t+1],both[:,N:])
            lp = prob.log()
            j = t-pre+1
            all_lp[:,j] = lp
            if test is None:
                lp[:,1] = -torch.inf
                ids[:,t+1] = draw(lp,None if temp==0 else uniforms[:,j],temp)
        # Teacher force every choice independently in full pages through the stock implementation.
        ref = m.forward(ids[:,:128])[:,pre-1:].contiguous()
        delta = (ref-all_lp).abs().max().item()
        self.err = max(self.err,delta)
        assert delta < 1.e-9, (delta, pre)
        self.count['compared'] += B*(129-pre)
        ref[:,:,1] = -torch.inf
        all_lp[:,:,1] = -torch.inf
        assert torch.equal(ref.argmax(-1),all_lp.argmax(-1)), 'greedy disagreement'
        actual = ids[:,pre:]
        if test is not None:
            return
        assert not (actual==1).any()
        assert torch.equal(actual,draw(ref,uniforms,temp)), 'teacher-forcing mismatch'
        result = [m.decode(a) for a in actual.tolist()]
        if temp:
            self.count['replayed_MC'] += actual.numel()
            return result
        self.count['replayed_argmax'] += actual.numel()
        top = ref.topk(2,dim=-1).values
        gaps = top[...,0]-top[...,1]
        self.mingap = min(self.mingap, gaps.min().item())
        self.count['ties'] += int((gaps == 0.).sum())
        # Exact conditional log probabilities and CDF inverse intervals for paths that
        # can be reused. Use logsumexp over runners up + log1p to retain tiny hazards.
        v = actual.unsqueeze(-1)
        z = ref - top[...,0:1]
        z.scatter_(2,v,-torch.inf)
        scores = {}
        bounds = {}
        for temperature in TS:
            hazard = torch.log1p((z/temperature).exp().sum(-1))
            scores[temperature] = (-hazard.sum(-1)).tolist()
            c = cdf(ref,temperature)
            high = c.gather(2,v).squeeze(-1)
            low = c.gather(2,(v-1).clamp_min(0)).squeeze(-1)
            low.masked_fill_(actual==0,0.)
            bounds[temperature] = (low,high)
        for b,(s,y) in enumerate(zip(texts,result)):
            assert s not in self.edges
            self.edges[s] = y
            self.intervals[s] = {T:(bounds[T][0][b].clone(),bounds[T][1][b].clone()) for T in TS}
            write(self.edgefile,dict(state=s,out=y,lp05=scores[0.05][b],lp10=scores[0.10][b],min_gap=float(gaps[b].min())))
        return result

    def expand(self, starts):
        # For each starting 65-page, expose its next CAP edges or stop upon looping.
        # A per-depth set avoids needless repeated passes through short cycles.
        frontier = set(starts)
        expanded = set()
        for depth in range(CAP):
            if not frontier:
                break
            assert all(len(s)==65 for s in frontier)
            todo = sorted(s for s in frontier if s not in self.edges)
            for ss in batches(todo):
                self.kv(ss,0.,None)
            expanded.update(frontier)
            frontier = {s[-1]+self.edges[s] for s in frontier} - expanded
        self.edgefile.flush()

    def sampled(self, states, temp, u):
        # For a previously teacher-forced page, a whole segment can be accepted if each
        # independent uniform is in the greedy letter's inverse-CDF bin. If even one is
        # outside, recompute the entire segment from its beginning with the same tape.
        answer = [None]*len(states)
        jobs = []
        for i,s in enumerate(states):
            if temp in TS and s in self.intervals:
                lo,hi = self.intervals[s][temp]
                if bool(((u[i]>=lo)&(u[i]<hi)).all()):
                    answer[i] = self.edges[s]
                    self.count['reused_MC'] += len(answer[i])
                    continue
            jobs.append(i)
        for idx in batches(jobs):
            words = self.kv([states[i] for i in idx],temp,u[idx])
            for i,y in zip(idx,words):
                answer[i] = y
        return answer

    def direct(self, text, given, temp=0., tape=None):
        ids = self.m.encode(text)
        w = []
        for a in ids[:-1]:
            w = self.m._push(w,a)
        sizes = []
        for j in range(len(given)-len(text)):
            w = self.m._push(w,ids[-1])
            if len(w)==65:
                sizes.append(len(ids))
            lp = self.m.forward(torch.tensor([w]))[0,-1]
            lp[1] = -torch.inf
            nxt = int(draw(lp,None if temp==0 else tape[j],temp))
            assert self.m.vocab[nxt] == given[len(ids)]
            ids.append(nxt)
        assert sizes == [65,129,193],sizes
        log('DIRECT stock _push all characters match; prompt',js(text),'T',f'{temp:.2f}','draws',len(given)-len(text),'lengths at page size 65',sizes)

    def status(self):
        log('GATE cumulative',dict(self.count),'max_abs_logp_err',f'{self.err:.3g}','min_greedy_gap',f'{self.mingap:.10g}','unique_edges_including_prompts',len(self.edges))

    def path(self, s):
        seen = {}
        for j in range(CAP+1):
            if s in seen:
                return seen[s], j-seen[s]
            if j==CAP:
                return None
            seen[s]=j
            s = s[-1]+self.edges[s]

    def status_group(self, group, states):
        summary = Counter(self.path(s) for s in states)
        log(group,'N',len(states),'closed',len(states)-summary[None],'at_endpoint_on_cycle',sum(v for k,v in summary.items() if k and k[0]==0),'unique_start_pages',len(set(states)))

    def census(self):
        m = self.m
        g = torch.Generator().manual_seed(88129)
        random_rows = torch.randint(0,N,(5,129),generator=g)
        for width in [1,2,65]:
            self.kv([m.decode(a) for a in random_rows[:,:width].tolist()],0.,None,random_rows[:,width:])
        log('GATE arbitrary-prefix teacher forcing PASS max_abs_logp_err',self.err)
        for form in ['raw','marked']:
            prompts = [('' if form=='raw' else '~')+ch for ch in m.vocab]
            for ss in batches(prompts):
                self.kv(ss,0.,None)
            pages = [(s+self.edges[s])[-65:] for s in prompts]
            self.expand(pages)
            self.status_group('GREEDY '+form,pages)
            s = prompts[m.id['月']]
            given = s+self.edges[s]
            for _ in range(2):
                given += self.edges[given[-65:]]
            self.direct(s,given)
        self.status()

    def simulation(self):
        # A balanced first replicate in each condition first (raw 0.05 first of all).
        settings = [('raw',0.05,8),('marked',0.05,8),('raw',0.10,4),('raw',0.85,1)]
        sims = 0
        with open('samples.jsonl','w',encoding='utf8') as out:
            for r in range(8):
                for arm,(form,temp,n) in enumerate(settings):
                    if r>=n:
                        continue
                    seed = 20261225 + 1000*arm + r
                    g = torch.Generator().manual_seed(seed)
                    prompts = [('' if form=='raw' else '~')+ch for ch in self.m.vocab]
                    d = len(prompts[0])
                    U = torch.rand((N,257-d),generator=g,dtype=torch.float64)
                    texts = prompts.copy()
                    for pos in (d,129,193):
                        state = texts if pos==d else [s[-65:] for s in texts]
                        size = 129-len(state[0])
                        suffixes = self.sampled(state,temp,U[:,pos-d:pos-d+size])
                        texts = [s+y for s,y in zip(texts,suffixes)]
                    assert all(len(s)==257 and not '＊' in s[d:] for s in texts)
                    if r==0:
                        idx = self.m.id['貓']
                        self.direct(prompts[idx],texts[idx],temp,U[idx])
                    pages = [s[-65:] for s in texts]
                    self.expand(pages)
                    for i,text in enumerate(texts):
                        write(out,dict(form=form,temp=temp,rep=r,seed=seed,id=i,text=text))
                    out.flush()
                    self.status_group(f'MC {form} T={temp:.2f} rep={r} seed={seed}',pages)
                    sims += (257-d)*N
        assert sims == self.count['replayed_MC'] + self.count['reused_MC']
        log('SAMPLED_CHARACTERS',sims)
        self.status()

@torch.inference_mode()
def main():
    global LOG
    LOG = open('compute.log','w',encoding='utf8')
    log('D88 20261225-burn-D88 Greedy dreams | Daughter EIM-1')
    log('PREREG.md sha256',sha('PREREG.md'),'analyze.py sha256',sha('analyze.py'))
    log('weights sha256 before',sha(WEIGHT))
    assert sha(WEIGHT)==EXPECTED
    m = load(threads=1)
    log('torch',torch.__version__,'threads',torch.get_num_threads(),'device',m.embed.device,'dtype',m.embed.dtype)
    assert torch.get_num_threads()==1 and m.embed.dtype==torch.float64 and m.embed.device.type=='cpu'
    assert m.c['period']==128 and m.c['vocab']==N and len(m.vocab)==N
    assert all(len(ch)==1 and m.encode(ch)==[i] and m.decode([i])==ch for i,ch in enumerate(m.vocab))
    assert m.vocab[0]=='~' and m.vocab[1]=='＊'
    log('GATE vocab roundtrip 384/384; id 1 ＊ allowed as input, masked for output. T=0 uses argmax.')
    Path('alphabet.json').write_text(js(m.vocab)+'\n',encoding='utf8')
    decoder = Decoder(m)
    decoder.census()
    decoder.simulation()
    decoder.edgefile.close()
    text = poem(m,seed=20261225)
    Path('poem.txt').write_text(text+'\n',encoding='utf8')
    log('Ritual only: stock generate ~ seed 20261225 temperature 0.85 n=80',js(text))
    for name in ['alphabet.json','edges.jsonl','samples.jsonl','poem.txt']:
        log('ARTIFACT',name,sha(name))
    log('weights sha256 after',sha(WEIGHT))
    assert sha(WEIGHT)==EXPECTED
    log('COMPUTE PASS')
    LOG.close()

if __name__=='__main__':
    main()
