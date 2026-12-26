"""D100. Run here with the burn's dpy analyze.py. No checkpoints written.

Axis order for the main panel = background, subject, slot filler, readout, token.
The literal ~ is the last background and is always excluded from estimated means.
"""
import sys
sys.dont_write_bytecode = True
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
import csv
import hashlib
import itertools
import json
import os
import time

HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
from common import WDIR, load, poem
import torch

WFILE = Path(WDIR) / 'model.safetensors'
W_SHA = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
NEG, CTRL, VERBS = '不沒別', '也還又只真再', '愛疼忘記想見'
MARKS = ['', *NEG, *CTRL]
SUBS = ['我', '你', '']
OBJS = ['你', '我', '你']
SLOTS = ['immediate','愛','愛O']
M, B, NSTEP, CORPUS_SEED = 8192, 128, 80, 1001225
NBOOT, BOOT_SEED = 5000, 10025
THRESH = 1e-9
DT = torch.float64

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def char(c):
    return {'\n':'⏎', ' ':'␠', '':'∅'}.get(c,c)

def top(a, k=6, sign=1, signed=False):
    ix = (sign*a).argsort(descending=True, stable=True)[:k].tolist()
    fmt = '+.5f' if signed else '.5f'
    return ' '.join(f'{char(model.vocab[i])}:{float(a[i]):{fmt}}' for i in ix)

def norm(p):
    return p / p.sum(-1,keepdim=True)

def visible(p):
    x = p.clone()
    x[...,1] = 0.
    return norm(x)

def tv(a,b):
    return (a-b).abs().sum(-1)*.5

def logstep(s):
    print('progress',s,'wall_seconds=%.2f'%(time.monotonic()-start))

class Incremental:
    """Stock equations on the last query only. Rewriting slot t invalidates >t.
    First half of key t comes from t-1; second half and values are current.
    Return raw mixture AND its unnormalized vocabulary portion, not logits.
    """
    def __init__(self, n, length):
        self.w = model.W
        d = model.c['width']
        assert length <= model.c['period'] and model.c['heads']==2
        self.h, self.scale = d//2, d**0.5
        self.ids = torch.empty((n,length),dtype=torch.long)
        self.keys = torch.empty((5,n,length+1,d),dtype=DT)
        self.keys[:,:,0,:self.h] = 0
        self.vals = torch.empty((4,n,length,d),dtype=DT)
    def scores(self,h,t,j,name,pos):
        end = t+1
        kh = h @ self.w[name+'.k'].T
        key = self.keys[j]
        key[:,t,self.h:] = kh[:,self.h:]
        key[:,end,:self.h] = kh[:,:self.h]
        q = h @ self.w[name+'.q'].T
        return torch.bmm(key[:,:end],q.unsqueeze(-1)).squeeze(-1)/self.scale + self.w[f'position.{pos}'][t,:end]
    @staticmethod
    def rms(x):
        return x / (x.square().mean(-1,keepdim=True)+1e-6).sqrt()
    def step(self,t,token):
        self.ids[:,t] = token
        x = model.embed[self.ids[:,t]]
        for l in range(2):
            h, add = self.rms(x), 0
            for i in range(2):
                j, name = l*2+i, f'layers.{l}.heads.{i}'
                a = self.scores(h,t,j,name,i).softmax(-1)
                v = self.vals[j]
                v[:,t] = h @ self.w[name+'.v'].T
                add = add + torch.bmm(a.unsqueeze(1),v[:,:t+1]).squeeze(1) @ self.w[name+'.o'].T
            x = x+add
            x = x+(self.rms(x) @ self.w[f'layers.{l}.first'].T).relu() @ self.w[f'layers.{l}.second'].T
        h = self.rms(x)
        logits = h @ model.unembed.T + self.w['bias'][t]
        both = torch.cat((logits,self.scores(h,t,4,'pointer',2)),dim=-1).softmax(-1)
        fresh = both[:,:V]
        copied = torch.zeros_like(fresh).scatter_add_(1,self.ids[:,:t+1],both[:,V:])
        return fresh+copied, fresh

def compare(ids,raw,base,last=False):
    """Stock cache independently supplies the masked pointer-off comparator."""
    cache = {}
    stock = model.forward(ids,cache).exp()
    cp = torch.zeros_like(stock).scatter_add_(2,ids[:,None,:].expand(-1,ids.size(1),-1),cache['copy'])
    if last:
        stock, cp = stock[:,-1], cp[:,-1]
    diffs = [float((a-b).abs().max()) for a,b in ((raw,stock),(raw-base,cp),
             (visible(base),visible(stock-cp)),(visible(raw),visible(stock)))]
    assert max(diffs)<THRESH, diffs
    return diffs

def generate():
    g = torch.Generator().manual_seed(CORPUS_SEED)
    errors, poems = [], []
    for b in range(M//B):
        inc = Incremental(B,NSTEP)
        ids = torch.zeros((B,NSTEP+1),dtype=torch.long)
        chk1, chk2 = [], []
        for t in range(NSTEP):
            raw,base = inc.step(t,ids[:,t])
            chk1.append(raw[:2].clone()); chk2.append(base[:2].clone())
            lp = raw.log()
            lp[:,1] = -torch.inf
            ids[:,t+1] = torch.multinomial((lp/.85).softmax(-1),1,generator=g).flatten()
        errors.append(compare(ids[:2,:-1], torch.stack(chk1,1), torch.stack(chk2,1)))
        assert not (ids==1).any()
        poems.extend(model.decode(a) for a in ids.tolist())
        if (b+1)%8==0:
            logstep(f'poems={(b+1)*B}')
    assert len(poems)==M and all(len(p)==NSTEP+1 and p.startswith('~') for p in poems)
    print('GATE sampler vs stock PASS: positions',len(errors)*2*NSTEP,
          'max abs (mixture,copy,masked vocab,masked mix)',*[f'{max(d):.3g}' for d in zip(*errors)])
    with open('corpus.jsonl','w',encoding='utf8') as f:
        for p in poems:
            print(json.dumps(p,ensure_ascii=False),file=f)
    print('corpus.jsonl sha256',sha('corpus.jsonl'))
    return poems

def support(poems):
    print('\nSPONTANEOUS | bare ~ start, T=0.85; end-censor separately. Raw counts, NOT probabilities from forced prompts.')
    print('poems',len(poems),'draws',len(poems)*NSTEP,'batches',M//B,'batch_size',B,'seed',CORPUS_SEED)
    for marker in MARKS[1:]+['愛']:
        pos = [(p,j) for p in poems for j,k in enumerate(p) if k==marker]
        followers = Counter(p[j+1] for p,j in pos if j+1<len(p))
        print('marker',marker,'n',len(pos),'poems',sum(marker in p for p in poems),'with_next',sum(followers.values()),
              'followers',' '.join(f'{char(k)}:{v}' for k,v in followers.most_common(8)))
        if marker in NEG:
            print('predecessors',marker, ' '.join(f'{char(k)}:{v}' for k,v in Counter(p[j-1] for p,j in pos).most_common(8)))
    for m in MARKS:
        # Without a modifier, the first two columns mean all 愛 and 愛你 (nested).
        patterns = [m+'愛',m+'愛你','我'+m+'愛','我'+m+'愛你','你'+m+'愛','你'+m+'愛我']
        print('observed',char(m), *[f'{s}={sum(p.startswith(s,j) for p in poems for j,ch in enumerate(p) if ch==s[0])}' for s in patterns])
    print('愛 not immediately preceded by any tested modifier',sum(p[j]=='愛' and p[j-1] not in NEG+CTRL for p in poems for j in range(1,len(p))))
    print('observed other combinations', *[f'{m}{v}={sum(p.count(m+v) for p in poems)}' for m in NEG for v in VERBS[1:]+'有知是能會要走去離'])
    by = {s:[] for s in SUBS[:2]}
    for i,p in enumerate(poems):
        for t in range(12,61):
            if p[t] in by and p[t-1] in '~\n。，':
                by[p[t]].append((i,p[:t],p[t])); break
    n = min(256,*map(len,by.values()))
    print('eligible (first site per poem)',{s:len(ls) for s,ls in by.items()},'selected per stratum',n)
    assert n>=128, 'insufficient independent backgrounds'
    panel = by['我'][:n]+by['你'][:n]
    assert len(set(i for i,x,s in panel)) == 2*n
    with open('panel.jsonl','w',encoding='utf8') as f:
        for i,x,s in panel:
            print(json.dumps(dict(poem_index=i,X=x,realized=s),ensure_ascii=False),file=f)
    print('panel size',len(panel),'distinct X',len(set(x for i,x,s in panel)),
          'boundary counts',Counter(char(x[-1]) for i,x,s in panel),'mean length %.3f'%(sum(len(x) for i,x,s in panel)/len(panel)))
    print('panel.jsonl sha256',sha('panel.jsonl'))
    return [x for i,x,s in panel]+['~']

def collect(xs):
    """Group by length, branch a prefix cache at the actual intervention sites."""
    shape = (len(xs),3,len(MARKS),len(SLOTS),V)
    raw,base = (torch.empty(shape,dtype=DT) for _ in range(2))
    other = torch.empty((len(xs)-1,2,len(MARKS),len(VERBS)-1,V),dtype=DT)
    audit = defaultdict(list)
    probe = {0,(len(xs)-1)//2-1,(len(xs)-1)//2,len(xs)-2,len(xs)-1}
    def note(idx,suffix,pr):
        for q,r in enumerate(idx):
            if r in probe:
                text = xs[r]+suffix
                audit[len(text)].append((text,pr[0][q].clone(),pr[1][q].clone()))
    groups = defaultdict(list)
    for r,x in enumerate(xs):
        groups[len(x)].append(r)
    for L,idx in sorted(groups.items()):
        inc = Incremental(len(idx),L+4)
        ids = torch.tensor([model.encode(xs[i]) for i in idx])
        for t in range(L):
            xout = inc.step(t,ids[:,t])
        for si,s in enumerate(SUBS):
            sout = inc.step(L,I[s]) if s else xout
            for j,m in enumerate(MARKS):
                t = L+len(s)
                mout = inc.step(t,I[m]) if m else sout
                t += len(m)
                aout = inc.step(t,I['愛'])
                oout = inc.step(t+1,I[OBJS[si]])
                for k,(suffix,pr) in enumerate(zip(['','愛','愛'+OBJS[si]],[mout,aout,oout])):
                    raw[idx,si,j,k] = pr[0]; base[idx,si,j,k] = pr[1]
                    note(idx,s+m+suffix,pr)
                if si<2 and L>1:
                    for v,ch in enumerate(VERBS[1:]):
                        vout = inc.step(t,I[ch])
                        other[idx,si,j,v] = visible(vout[0])
                        note(idx,s+m+ch,vout)
    errors = []
    for length,ls in sorted(audit.items()):
        for i in range(0,len(ls),32):
            texts,r,b = zip(*ls[i:i+32])
            ids = torch.tensor([model.encode(x) for x in texts])
            errors.append(compare(ids,torch.stack(r),torch.stack(b),last=True))
    print('GATE forced vs stock PASS: changed/anchor readouts',sum(len(ls) for ls in audit.values()),
          'max abs (mixture,copy,masked vocab,masked mix)',*[f'{max(d):.3g}' for d in zip(*errors)])
    assert all(float((a.sum(-1)-1).abs().max())<1e-10 for a in (raw,other))
    assert (raw>=base).all() and (base>0).all()
    print('readouts main including literal',raw.numel()//V,'extra verbs',other.numel()//V)
    return raw,base,other

def boot_matrix(n):
    g = torch.Generator().manual_seed(BOOT_SEED)
    ids = torch.randint(n//2,(NBOOT,n),generator=g)
    ids[:,n//2:] += n//2
    mat = torch.zeros((NBOOT,n),dtype=DT)
    mat.scatter_add_(1,ids,torch.ones_like(mat))
    assert (mat[:,:n//2].sum(1)==n//2).all() and (mat[:,n//2:].sum(1)==n//2).all()
    return mat/n

def stat(a,draws=None):
    obs = float(a.mean())
    d = wb@a if draws is None else draws
    lo,hi = torch.quantile(d,torch.tensor([.005,.995],dtype=DT)).tolist()
    return obs,lo,hi

def report(label,z,pp=False):
    s = '  '+label+' %.5f [%.5f, %.5f]'%z
    if pp:
        s += '   %+.2f pp [%+.2f, %+.2f]'%tuple(100*x for x in z)
    print(s)
    return z

def details(p):
    """Primary readable distributions and largest mean displacements."""
    print('\nLITERAL stock T=1 | not averaged with backgrounds')
    for si,s in enumerate(SUBS):
        for j,m in enumerate(MARKS):
            u,a,o = p[-1,si,j]
            print('~'+s+m, 'P愛=%.5f'%u[A],top(u,5),'| ~'+s+m+'愛',
                  'P你=%.5f P我=%.5f'%(a[Y],a[W]),top(a,4),'| +'+OBJS[si],top(o,3))
    print('\nPANEL primary mean distributions, subjects equally weighted; largest mean shifts vs C and vs bare')
    for k,name in enumerate(SLOTS):
        a = p[:-1,:2,:,k].mean((0,1))
        ctrl = a[4:].mean(0)
        print('position',name,'C',top(ctrl,10))
        for j,m in enumerate(MARKS):
            print(name,char(m),top(a[j],10))
            if 1<=j<=3:
                for b,r in [('C',ctrl),('bare',a[0])]:
                    d = a[j]-r
                    print(name,m+'-'+b,'rises',top(d,5,1,True),'falls',top(d,5,-1,True))
        if not k:
            for j,tokens in enumerate(['知是能會要','有','忘走去離'],1):
                print('registered lead',MARKS[j]+'→'+tokens,'mass',
                      *[f'{lab}={float(ref[model.encode(tokens)].sum()):.5f}' for lab,ref in
                        [('target',a[j]),('C',ctrl),('bare',a[0]),('不',a[1]),('沒',a[2]),('別',a[3])]])
    print('\nBy subject | primary. P(愛你) is the matched product averaged over X, not product of means.')
    for si,s in enumerate(SUBS):
        z = p[:-1,si]
        for j,m in enumerate(MARKS+['C']):
            if m=='C':
                u,a,o = z[:,4:].mean(1).unbind(1)
                joint = (z[:,4:,0,A]*z[:,4:,1,Y]).mean()
            else:
                u,a,o = z[:,j].unbind(1)
                joint = (u[:,A]*a[:,Y]).mean()
            print('X'+s+char(m),'P愛=%.5f P愛你=%.5f'%(u[:,A].mean(),joint),top(u.mean(0),5),
                  '| +愛 P你=%.5f P我=%.5f'%(a[:,Y].mean(),a[:,W].mean()),top(a.mean(0),4),
                  '| +愛'+OBJS[si],top(o.mean(0),4))
        for j in (1,2,3):
            print('X'+s+MARKS[j],'within-subject mean TV immediate,愛,愛O vs C',
                  *[f'{x:.5f}' for x in tv(z[:,j],z[:,4:].mean(1)).mean(0)],'vs bare',
                  *[f'{x:.5f}' for x in tv(z[:,j],z[:,0]).mean(0)])

def evaluate(p,mode):
    # p excludes the literal and includes only the two subjects.
    print('\nCONTRAST',mode,'| paired 99% percentile intervals | mean TV over paired distributions')
    C = p[:,:,4:].mean(2)
    d = tv(p,C.unsqueeze(2)).mean(1)  # [poem,marker,stage]
    d0 = tv(p,p[:,:,0:1]).mean(1)
    for j,m in enumerate(MARKS[:4]):
        print('TV',char(m),'vs C [immediate 愛 愛O]', *[f'{x:.5f}' for x in d[:,j].mean(0)],
              'vs bare',*[f'{x:.5f}' for x in d0[:,j].mean(0)])
    local = []
    for j,m in enumerate(NEG,1):
        u = report(m+' immediate TV vs C',stat(d[:,j,0]))
        report(m+' after 愛 TV vs C',stat(d[:,j,1]))
        report(m+' after 愛O TV vs C',stat(d[:,j,2]))
        v = report(m+' TV_immediate - 2 TV_after愛',stat(d[:,j,0]-2*d[:,j,1]))
        local.append(u[1]>.10 and v[1]>0)
    print('locality by marker',dict(zip(NEG,local)))
    a = p[:,:,:,1]
    h = a[:,0,:,Y]-a[:,1,:,Y]
    gc = h[:,4:].mean(1)
    print('After fixed 愛: P(你|我...), P(你|你...), P(我|我...), P(我|你...), G')
    for j,m in enumerate(MARKS+['C']):
        z = a[:,:,j] if m!='C' else C[:,:,1]
        v = h[:,j] if m!='C' else gc
        print('G',char(m),*[f'{float(z[:,s,t].mean()):.5f}' for t in [Y,W] for s in [0,1]],
              '%.5f [%.5f, %.5f]'%stat(v), 'modal',top(z[:,0].mean(0),1),top(z[:,1].mean(0),1))
    g0 = report('positive control G(bare)',stat(h[:,0]),True)
    gfall = report('G(bare)-G(不)',stat(h[:,0]-h[:,1]),True)
    rem = report('P(你|X我不愛)',stat(a[:,0,1,Y]))
    modal = int(a[:,0,1].mean(0).argmax())==Y
    gd = report('G(不)-G(C)',stat(h[:,1]-gc),True)
    report('G(bare)-G(C)',stat(h[:,0]-gc),True)
    for s in [0,1]:
        for j,m in enumerate(NEG,1):
            for lab,b in [('C',C[:,s,1,Y]),('bare',a[:,s,0,Y])]:
                report('P你 X'+SUBS[s]+m+'愛 minus '+lab,stat(a[:,s,j,Y]-b),True)
    loo = tv(p[:,:,4:],(6*C.unsqueeze(2)-p[:,:,4:])/5).mean(1)
    for k,name in enumerate(SLOTS):
        ref = loo[:,:,k].mean(0)
        worst = (wb@loo[:,:,k]).max(1).values
        print('leave-one-out TV',name,*[f'{label}:{float(v):.5f}' for label,v in zip(CTRL,ref)],
              'max %.5f'%ref.max(),'max+.02 %.5f'%(ref.max()+.02))
        for j,m in enumerate(NEG,1):
            b = d[:,j,k]
            r = report(name+' TV('+m+',C)-maxLOO',stat(b-ref.max(),wb@b-worst))
            if k==1 and j==1:
                tvcheck = r[2]<.02
    if g0[1]<=.30:
        print('UNRESOLVED positive control')
        return 'UNRESOLVED'
    gates = [all(local),gfall[1]>.15 and rem[1]>.40 and modal,
             gd[1]>-.05 and gd[2]<.05 and tvcheck]
    score = sum(gates)
    verdict = ('REFUTED','PARTIALLY SUPPORTED','PARTIALLY SUPPORTED','SUPPORTED')[score]
    print(mode,'conditions H1,H2,H3',gates,'score',str(score)+'/3',verdict,'你_modal',modal,'TVguard',tvcheck)
    return f'{verdict} {score}/3'

def distances(y,plant=False):
    # shape n x 2 x 10 x V, drop bare. No sampling of planted control.
    a = y[:,:,1:].clone() if plant else y[:,:,1:]
    if plant:
        assert not a[...,1].any()
        a[:,:,:3] *= .95
        a[:,:,:3,1] += .05
    mat = torch.zeros((9,9),dtype=DT)
    for i,j in itertools.combinations(range(9),2):
        mat[i,j] = mat[j,i] = tv(a[:,:,i],a[:,:,j]).mean()
    return mat

def specificity(d,label):
    def score(trio):
        g = list(trio)
        c = [i for i in range(9) if i not in g]
        across = d[g][:,c].mean()
        inner = d[g][:,g].sum()/6
        outer = d[c][:,c].sum()/30
        return float(across-.5*(inner+outer))
    choices = list(itertools.combinations(range(9),3))
    scores = [score(group) for group in choices]
    r = sum(x>=scores[0] for x in scores)
    margins = d[:3,3:].mean(1)-d[:3,:3].sum(1)/2
    ok = r<=4 and scores[0]>.005 and float(margins.min())>0
    print('benchmark',label,'separation %.6f'%scores[0],f'rank {r}/{len(choices)}',
          'member cross-minus-within', *[f'{m}:{float(x):+.6f}' for m,x in zip(NEG,margins)],
          'distinctive',ok, 'top trio',''.join((NEG+CTRL)[k] for k in choices[scores.index(max(scores))]))
    return ok

def transfer(p,other):
    print('\nSECONDARY specificity | primary readout; fixed-panel ranks, not population p-values')
    specificity(distances(p[:,:,:,0]),'immediate')
    ds,plants = [],[]
    for k,v in enumerate(VERBS):
        z = p[:,:,:,1] if not k else other[:,:,:,k-1]
        ds.append(distances(z)); plants.append(distances(z,True))
        print('verb',v,'TV vs C',*[f'{m}:{float(tv(z[:,:,j],z[:,:,4:].mean(2)).mean()):.5f}' for j,m in enumerate(NEG,1)])
        specificity(ds[-1],v)
    pooled = torch.stack(ds).mean(0)
    specificity(pooled,'six verbs')
    print('distance matrix',*list(NEG+CTRL))
    for m,row in zip(NEG+CTRL,pooled):
        print(m,*[f'{v:.5f}' for v in row])
    control = specificity(torch.stack(plants).mean(0),'six verbs + planted common 5%')
    print('planted sensitivity', 'PASS' if control else 'FAILED, weak assay')

def decompose(raw,base,p):
    # Pmix(你) = (1-z)*Pvocab(你)+Pcopy(你); z is total copy mass after mask.
    print('\nPrimary decomposition at 愛 (mean products, pointer-only target mass includes all previous occurrences)')
    r,b = raw[:-1,:,:,1],base[:-1,:,:,1]
    den = 1-r[...,1]
    z = (1-b.sum(-1))/den
    pc = (r[...,Y]-b[...,Y])/den
    pv = b[...,Y]/(b.sum(-1)-b[...,1])
    vcontrib = (1-z)*pv
    mix = p[:-1,:,:,1,Y]
    err = float((mix-vcontrib-pc).abs().max())
    assert err<1e-10
    print('GATE mix reconstruction PASS max_abs',f'{err:.3g}')
    for s,sub in enumerate(SUBS):
        for j,m in enumerate(MARKS+['C']):
            ix = j if m!='C' else slice(4,None)
            print('parts X'+sub+char(m)+'愛', 'total_copy=%.5f vocab_offpointer=%.5f vocab_part=%.5f copy_part=%.5f P你=%.5f'
                  %tuple(float(t[:,s,ix].mean()) for t in (z,pv,vcontrib,pc,mix)))
    with open('contrasts.tsv','w',encoding='utf8',newline='') as f:
        w = csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(['panel_row','subject','marker','P愛','P愛你','after愛_P你','after愛_P我','vocab_only_你','copy_part_你','copy_mass',
                    'TV_vs_C_imm','TV_vs_C_愛','TV_vs_C_愛O','TV_vs_bare_imm','TV_vs_bare_愛','TV_vs_bare_愛O','TV_vs_restC_愛'])
        for si,s in enumerate(SUBS):
            q = p[:-1,si]
            C = q[:,4:].mean(1)
            for j,m in enumerate(MARKS):
                rest = (6*C[:,1]-q[:,j,1])/5 if j>=4 else C[:,1]
                cols = torch.cat([torch.stack([q[:,j,0,A],q[:,j,0,A]*mix[:,si,j],mix[:,si,j],q[:,j,1,W],
                    pv[:,si,j],pc[:,si,j],z[:,si,j]],1),tv(q[:,j],C),tv(q[:,j],q[:,0]),tv(q[:,j,1],rest)[:,None]],1)
                for i,line in enumerate(cols.tolist()):
                    w.writerow([i,char(s),char(m)]+line)
    print('contrasts.tsv sha256',sha('contrasts.tsv'))

@torch.inference_mode()
def main():
    global model,V,I,A,Y,W,wb,start
    start = time.monotonic()
    print('D100 | Daughter EIM-1 | 不 沒 別 vs 愛 |',datetime.now().astimezone().isoformat())
    print('weights sha256 START',sha(WFILE))
    assert sha(WFILE)==W_SHA
    prereg = sha('PREREG.md'); script = sha(__file__)
    print('PREREG.md sha256 START',prereg,'analyze.py',script)
    print('config sha256',sha(WFILE.with_name('config.json')),'daughter.py',sha(Path(WDIR).parents[1]/'daughter.py'))
    model = load(threads=1)
    I,V = model.id,len(model.vocab)
    A,Y,W = I['愛'],I['你'],I['我']
    print('torch',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0),'dtype',model.embed.dtype,'device',model.embed.device)
    assert torch.get_num_threads()==1 and model.embed.device.type=='cpu' and model.embed.dtype==DT
    assert V==384 and I['~']==0 and I['＊']==1 and model.c['layers']==2
    chars = NEG+CTRL+VERBS+'我你~\n。，知是能會要有走去離'
    assert 1 not in model.encode(chars) and model.decode(model.encode(chars))==chars
    print('GATE vocabulary roundtrip PASS; alphabet',V,'ids',*[f'{c}={I[c]}' for c in NEG+CTRL+VERBS+'我你'])
    print('controls',CTRL,'markers',NEG,'fixed verbs',VERBS,'stock mask id 1; primary T=1, sensitivities vocab-only T=1 and stock T=0.85')
    xs = support(generate())
    r,b,other = collect(xs)
    logstep('contrast panel ready')
    wb = boot_matrix(len(xs)-1)
    print('bootstrap',NBOOT,'seed',BOOT_SEED,'99% paired percentile, stratified by realized subject, no literal ~ row')
    print('bars H1 .10 and 2x; H2 .30 positive control, .15 gap loss and .40 modal; H3 ±.05 gap and maxLOO+.02')
    p = visible(r)
    details(p)
    decompose(r,b,p)
    main_p = p[:-1,:2]
    verdict = evaluate(main_p,'PRIMARY stock T=1')
    transfer(main_p,other)
    del other
    evaluate(visible(b[:-1,:2]),'SENSITIVITY vocabulary only T=1')
    del b
    evaluate(norm(main_p.pow(1/.85)),'SENSITIVITY stock T=0.85')
    print('\nD100 REGISTERED VERDICT',verdict)
    print('ritual poem separate from sample, seed 20261225, stock generate, n=80, T=0.85')
    text = poem(model,20261225)
    Path('poem.txt').write_text(text,encoding='utf8')
    print('poem.txt sha256',sha('poem.txt'))
    print('weights sha256 END',sha(WFILE))
    print('PREREG.md sha256 END',sha('PREREG.md'),'analyze.py',sha(__file__))
    assert (sha(WFILE),sha('PREREG.md'),sha(__file__))==(W_SHA,prereg,script)
    logstep('DONE')
    print('GATE hashes unchanged and numerical checks PASS; interpretation per gates above.')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8',buffering=1) as f, redirect_stdout(f):
        main()
