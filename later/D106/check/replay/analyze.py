"""D106. Run from this directory with the campaign dpy wrapper. No weight exports."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from contextlib import redirect_stdout
import hashlib
import copy
import math
import json
import time
from collections import defaultdict

HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
sys.path.insert(0, str(HERE.parents[1]))
from tools.common import load, WDIR, poem
from daughter import rms_norm
import torch

WANT = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
REG = '0763ec39d81ba18b2de24f60a3fa5c3c9f0c79638633fd74366e3b6c4a1b548a'
F = torch.float64
T = .85
L, SEED, BS, BSEED = 160, 106270001, 3000, 10627
LENGTHS = [8,12,16,20]
N, C, EXTRA, Q, DC = '一兩三四','春秋冬夏風雨雪夢','二七十百千萬','每幾','這那'
M, U, UN, UNREF = '個朵盞滴輪片句','沒新喊蝶訴然走','杯雙','醉終'
R = [71,47,25,91,25,63,54]
KEY = '個人 朵花 盞燈 滴淚 輪月 片葉 句話 杯酒 雙手'.split()
ALL = ''.join(x[0] for x in KEY)
Y = ''.join(x[1] for x in KEY)
AB = ('11','01','10','00')
DEPTH = ('bare','block0','full')
OLD = ['~', '~我有', '~你有', '~還有', '~只見', '~看見', '~給你', '~留下']


def digest(fn):
    with open(fn,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def hashes(stage):
    w, r = digest(Path(WDIR)/'model.safetensors'), digest('PREREG.md')
    print('GATE',stage,'weight sha256',w,'PREREG sha256',r,'analyze.py sha256',digest('analyze.py'))
    assert w == WANT and r == REG


def fmt(v):
    return ' '.join(f'{float(x):+.6f}' for x in v)


def boot_init():
    global picks
    g = torch.Generator().manual_seed(BSEED)
    b = len(LENGTHS)
    picks = torch.randint(L//b,(BS,L//b,b),generator=g)*b+torch.arange(b)
    picks = picks.reshape(BS,L)
    print(f'Paired lead bootstrap {BS} stratified by length seed={BSEED}; central 95% percentile intervals; alphabet fixed.')


def stats(x):
    assert x.shape == (L,)
    q = torch.quantile(x[picks].mean(1), torch.tensor([.025,.975],dtype=F))
    return f'{x.mean():+.6f} [{q[0]:+.6f}, {q[1]:+.6f}]'


def ratio(a,b):
    return float(a/b) if abs(float(b)) > 1e-10 else math.nan


def sampler(logp):
    v = logp.clone() / T
    v[...,1] = -math.inf
    return v.softmax(-1)


def factorial(a):
    j = a['11'] - a['01']
    k = a['10'] - a['00']
    return j,k,j-k


def diag_gap(x):
    n = x.size(-1)
    return (n*x.diagonal(dim1=-2,dim2=-1).sum(-1)-x.sum((-1,-2)))/(n*(n-1))


def swaps(x):
    a = x.diag()
    score = a[None,:] + a[:,None] - x - x.T
    d = score[torch.triu(torch.ones_like(x,dtype=torch.bool),diagonal=1)]
    assert abs(d.mean() - 2*diag_gap(x))<1e-10
    return float((d>1e-10).sum())+.5*float((d.abs()<=1e-10).sum()),score


def sanity():
    a = {k:int(k[0])+3*int(k[1])+2. for k in AB}
    null = factorial(a)[2]; a['11'] += 1; alt = factorial(a)[2]
    v = torch.arange(len(KEY),dtype=F)
    x = v[:,None] + v[None,:]/2
    y = x+torch.eye(len(KEY),dtype=F)
    assert null==0 and alt==1 and diag_gap(x)==0 and diag_gap(y)==1 and swaps(y)[0]==36
    print(f'GATE artificial scorer checks: I additive={null} planted={alt}, gap row+column={diag_gap(x)} planted={diag_gap(y)} swaps={swaps(y)[0]:g}/36')


class Study:
    def __init__(self,m):
        self.m = m
        self.w = w = m.W
        self.d = w['descriptors']
        self.on = self.d[:96] > .3
        self.off = torch.stack([v[~k].mean() for v,k in zip(self.d[:96],self.on)])
        self.b = w['bias'][0]
        assert torch.equal(w['bias'],self.b.expand_as(w['bias']))
        assert m.c['layers']==2 and m.c['heads']==2 and m.vocab[1]=='＊' and len(m.vocab)==384
        assert torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==F
        self.saved = [x.clone() for x in (m.embed,m.unembed,self.d)]
        unique = ALL+U+UNREF+Y
        assert ALL==M+UN and len(set(unique))==len(unique) and len(ALL)==len(U+UNREF)==len(Y)==9
        print('GATE disjoint outputs total',len(unique),'counters',ALL,'foils',U+UNREF,'nouns',Y)
        for row,yes,no in [(58,N+EXTRA+Q,C+DC+U+UNREF),(59,M,UN+U+UNREF)]:
            assert self.on[row,self.ids(yes)].all() and not self.on[row,self.ids(no)].any()
            print('row',row,'members',m.decode(self.on[row].nonzero().flatten().tolist()),f'off_mean={self.off[row]:.9f}')
        self.outside = ''.join(c for i,c in enumerate(m.vocab) if c not in M and self.on[59,i])
        # Tables indexed by token, applied ONLY on requested positions.
        self.cut58 = self.edit('input',58,N+EXTRA+Q)
        self.add58 = self.edit('input',58,C,self.d[58,self.ids(N)].mean())
        self.cut59 = self.edit('input',59,M)
        self.out = {'1':m.unembed,'0':self.edit('output',59,M)}
        self.diff59 = self.out['1']-self.out['0']
        self.uout = m.unembed.clone()
        self.pcheck = []
        self.unseen = []
        self.checked = set()
        self.checkcounts = defaultdict(int)
        ct = (self.b.exp()*57714/384).round().long()-1
        assert int(ct.sum())==57330
        print('Controls matched active tag count and approx census: target/count/tags foil/count/tags; on row removed on foil')
        for i,(a,u) in enumerate(zip(ALL,U+UNREF)):
            j,k = self.ids(a+u)
            assert self.on[:,j].sum()==self.on[:,k].sum()
            r = R[i] if i<len(R) else None
            if r is not None:
                assert self.on[r,k]
                self.uout[k] = self.edit('output',r,u)[k]
            print(a,int(ct[j]),self.on[:,j].nonzero().flatten().tolist(),u,int(ct[k]),self.on[:,k].nonzero().flatten().tolist(),'foil_cut',r)
        print('GATE CPU threads=1 float64; constant bias, vocab=384, ＊ masked T=0.85. All edits reconstructed on selected columns.')

    def ids(self,s):
        a = [self.m.id[c] for c in s]
        assert 1 not in a
        return a

    def edit(self,side,row,chars,val=None):
        base = self.m.embed if side=='input' else self.m.unembed
        v = base.clone()
        a = self.ids(chars)
        value = self.off[row] if val is None else val
        col = self.w[side+'.meaning'][:,row]
        v[a] += (value-self.d[row,a])[:,None]*col[None,:]
        d = self.d[:,a].clone(); d[row] = value
        check = (self.w[side+'.word'][:,a]+self.w[side+'.meaning']@d).T
        assert (v[a]-check).abs().max() < 1e-11
        return v

    def anchor(self):
        def measure(chars,off):
            m = copy.copy(self.m)
            if off: m.embed = self.cut58
            values=[]
            for s in OLD:
                assert set(s).isdisjoint(N+ALL)
                ids = torch.tensor([self.ids(s+n) for n in chars])
                values.append(sampler(m.forward(ids)[:,-1])[:,self.ids(ALL)].sum(-1))
            return float(torch.cat(values).mean())
        a,b,c = measure(N,False),measure(N,True),measure(C,False)
        q = (a-b)/(a-c)
        print(f'GATE D101-v original eight leads masked stock with copy: P9={a:.7f} 58off={b:.7f} control={c:.7f} excess_removed={q:.6f} reference=0.676364 absdiff={abs(q-.676364):.3g}')
        assert abs(q-.676364)<.000002

    def draw(self):
        self.leads=[]
        with open('leads.jsonl','w',encoding='utf8') as f:
            for i in range(L):
                n = LENGTHS[i%len(LENGTHS)]
                s = poem(self.m,SEED+i,n=n,temperature=T)
                assert len(s)==n+1 and s.startswith('~') and len(self.ids(s))==n+1
                self.leads.append(s)
                f.write(json.dumps({'seed':SEED+i,'lead':s},ensure_ascii=False)+'\n')
        self.clean = torch.tensor([set(s).isdisjoint(ALL+U+UNREF) for s in self.leads])
        print(f'Fresh stock leads={L} unique={len(set(self.leads))} seed={SEED}..{SEED+L-1} lengths after ~={LENGTHS} no counters or foils={int(self.clean.sum())} sha256={digest("leads.jsonl")}')
        assert set(self.leads).isdisjoint(OLD)

    def check_reader(self,ids,changes,parts,label):
        # First suitable row for each length and call family, not a global error bound.
        # In a reference-only shadow, remap edited positions to unused ids so even
        # earlier identical glyphs are untouched. Copy is subtracted by the remapped ids.
        key = (label,ids.size(1))
        if key in self.checked: return
        self.checked.add(key)
        idx = ids[:1].clone()
        sh = copy.copy(self.m)
        sh.embed = sh.embed.clone()
        for pos,table in changes:
            slot = next(i for i in range(2,len(self.m.vocab)) if i not in idx[0].tolist())
            sh.embed[slot] = table[idx[0,pos]]
            idx[0,pos] = slot
        for j,d in enumerate(DEPTH):
            sh.c = dict(self.m.c,layers=j)
            z = rms_norm(parts[:1,:1+2*j].sum(1))
            for b in ('1','0') if label.startswith('slot') else ('1',):
                sh.unembed = self.out[b]
                cache={}
                lp = sh.forward(idx,cache)[:,-1]
                cp = cache['copy'][:,-1]
                q = lp.exp().scatter_add(1,idx,-cp)
                assert q.min()>0 and (q.sum(-1)+cp.sum(-1)-1).abs().max()<1e-12
                score = (z@self.out[b].T+self.b)
                err = float((sampler(q.log())-sampler(score)).abs().max())
                self.pcheck.append(err); self.checkcounts[(label,d,b)]+=1
                assert err<1e-9, (key,err)
                if not changes and d=='full' and b=='1':
                    # No id change; check the stock pre-subtraction ratio on an unseen pair.
                    for i,k in zip(self.ids(M),self.ids(U)):
                        if i not in idx[0].tolist() and k not in idx[0].tolist():
                            drift = float(abs(lp[0,i]-lp[0,k]-score[0,i]+score[0,k])/T)
                            self.unseen.append(drift)
                            assert drift < 1e-9

    def states(self,suffixes,label,changes=()):
        # Return final-position embedding and separate residual writes, by lead, suffix.
        n = len(suffixes)
        out = torch.empty((L*n,5,128),dtype=F)
        bins = defaultdict(list)
        for k,s in enumerate(self.leads):
            for j,w in enumerate(suffixes):
                bins[len(s+w)].append((k*n+j,self.ids(s+w)))
        for bucket in bins.values():
            for lo in range(0,len(bucket),64):
                ix,a = zip(*bucket[lo:lo+64]); ids = torch.tensor(a)
                assert ids.shape[1]<=self.m.c['period']
                x = self.m.embed[ids]
                for pos,tab in changes: x[:,pos] = tab[ids[:,pos]]
                writes = [x[:,-1]]
                for l in range(2):
                    h = rms_norm(x)
                    add = 0
                    for i in range(2):
                        name=f'layers.{l}.heads.{i}'
                        att = self.m._scores(h,name,i).softmax(-1)
                        add = add + (att @ (h @ self.w[name+'.v'].T)) @ self.w[name+'.o'].T
                    writes.append(add[:,-1]); x = x + add
                    a = (rms_norm(x) @ self.w[f'layers.{l}.first'].T).relu()
                    add = a @ self.w[f'layers.{l}.second'].T
                    writes.append(add[:,-1]); x = x+add
                v = torch.stack(writes,dim=1)
                self.check_reader(ids,changes,v,label)
                assert (x[:,-1]-v.sum(1)).abs().max()<1e-10
                out[list(ix)] = v
        return out.view(L,n,5,128)

    @staticmethod
    def z(parts,j):
        return rms_norm(parts[...,:1+2*j,:].sum(-2))

    def odds(self,score,targets=M,ref=U):
        return score[...,self.ids(targets)].mean(-1) - score[...,self.ids(ref)].mean(-1)

    def pooled(self,score,targets):
        idx = self.ids(targets)
        other = [i for i in range(score.size(-1)) if i!=1 and i not in idx]
        return score[...,idx].logsumexp(-1) - score[...,other].logsumexp(-1)

    def show_factor(self,label,v,ci=False):
        j,k,i = factorial(v)
        print(f'{label} G11 G01 G10 G00 {fmt([v[ab].mean() for ab in AB])} J={j.mean():+.6f} K={k.mean():+.6f} I={i.mean():+.6f} I/J={ratio(i.mean(),j.mean()):.6f} I/G11={ratio(i.mean(),v["11"].mean()):.6f}')
        if ci:
            for key,x in [('G11',v['11']),('J',j),('K',k),('I',i)]:
                print(label,key,'lead95',stats(x))
        return [float(x.mean()) for x in (v['11'],j,k,i)]

    def row_controls(self,dz,I):
        # Same normalized hidden-state change; remove one real active row at a time.
        # Any untouched fixed foil cancels analytically from the mixed difference.
        H = self.w['output.meaning']
        msk = torch.tensor(['\u3400'<=ch<='\u9fff' and ch not in N+C+EXTRA+Q+DC+ALL+U+UNREF+Y for ch in self.m.vocab])
        dose = self.diff59[self.ids(M)].norm(dim=-1).mean()
        rows=[]
        n0 = int(self.on[59].sum())
        for r in range(96):
            inds = (self.on[r] & msk).nonzero().flatten()
            if r in (58,59) or len(inds)==0: continue
            shift = (self.d[r,inds]-self.off[r])[:,None]*H[:,r][None,:]
            mag = shift.norm(dim=-1).mean()
            raw = float(dz.mean((0,1))@shift.mean(0)/T)
            unit = raw*float(dose/mag)
            n = int(self.on[r].sum())
            rows.append((r,n,len(inds),raw,unit))
        print(f'Row contrast, row59 active={n0}, mean length of deletion={dose:.6f}; equal-length rescale is directional, not a second behavioral sample.')
        print('all unrelated row:active:eligible:raw:equal_length', ' '.join(f'{r}:{n}:{k}:{a:+.5f}:{b:+.5f}' for r,n,k,a,b in rows))
        def report(name,table,col):
            v = torch.tensor([row[col] for row in table],dtype=F)
            below = int((v < I-1e-10).sum())
            q = torch.quantile(v,torch.tensor([0,.5,.95,1.],dtype=F))
            print(f'{name} below_I={below}/{len(table)} fraction={below/len(table):.6f} min median p95 max={fmt(q)} strongest_row={table[int(v.argmax())][0]}')
            return below/len(table)
        sizes = [row for row in rows if abs(row[1]-n0)<=.3*n0]
        print('within 30% prevalence',' '.join(str(r[0]) for r in sizes))
        report('all raw',rows,3); frac=report('all equal_length',rows,4)
        report('size_matched raw',sizes,3); report('size_matched equal_length',sizes,4)
        return frac

    def decompose(self,on,off,jvec,ivec,J,I):
        def scale(x): return (x.square().mean(-1,keepdim=True)+1e-6).rsqrt()
        x,y = on.sum(-2),off.sum(-2)
        s,t = scale(x),scale(y)
        diff = (on-off)*((s+t)/2).unsqueeze(-2)
        terms = torch.cat([diff,((s-t)*(x+y)/2).unsqueeze(-2)],-2)
        assert (terms.sum(-2)-self.z(on,2)+self.z(off,2)).abs().max()<1e-10
        print('Symmetric accounting into final state: embedding, attention0, MLP0, attention1, MLP1, inverse-RMS change; not independent cuts')
        for name,vec,want in [('J',jvec,J),('I',ivec,I)]:
            projs = (terms@vec/T).mean((0,1))
            assert abs(float(projs.sum())-want)<1e-10
            print(name,fmt(projs),f'sum={projs.sum():+.6f} layer_writes={projs[1:5].sum():+.6f}')
        u = self.w['input.meaning'][:,58]; v=self.w['output.meaning'][:,59]
        print(f'Input 58/output 59 projection raw dot={u@v:+.6f}, cosine={u@v/(u.norm()*v.norm()):+.6f}, mean final inverse RMS 58on={s.mean():.6f} off={t.mean():.6f}')

    def slot(self):
        print('\nSLOT | matched odds | nats, larger favors M over U after N rather than C')
        print('M',M,'U',U,'untagged',UN,'controls',UNREF,'outside marked benchmarks row59',self.outside)
        # Paired design. C is never ablated in the primary matrix.
        pp = {}
        for chars in (N,C,EXTRA,Q,DC):
            pp[chars,'1'] = self.states(chars,'slot-'+chars)
            if chars in (N,EXTRA,Q):
                pp[chars,'0'] = self.states(chars,'slot-'+chars+'-58off',[(-1,self.cut58)])
        pp[C,'add'] = self.states(C,'slot-C-58add',[(-1,self.add58)])
        idsM,idsU = self.ids(M),self.ids(U)
        vecJ = self.m.unembed[idsM].mean(0)-self.m.unembed[idsU].mean(0)
        vecI = self.diff59[idsM].mean(0)
        metrics=[]
        for d,title in enumerate(DEPTH):
            print('\n---',title,'---')
            h = {k:self.z(v,d) for k,v in pp.items()}
            dz = h[N,'1']-h[N,'0']
            def logits(chars,a='1',b='1'):
                return (h[chars,a]@self.out[b].T+self.b)/T
            num = {ab:logits(N,*ab) for ab in AB}
            ctrl = {ab:logits(C,'1',ab[1]) for ab in AB}
            def gap(fn):
                return {ab:fn(num[ab]).mean(1)-fn(ctrl[ab]).mean(1) for ab in AB}
            main = gap(self.odds)
            G,J,K,I = self.show_factor(title+' M/U',main,ci=(d==2))
            j,k,i = factorial(main)
            jerr = float((j-(dz@vecJ/T).mean(1)).abs().max())
            ierr = float((i-(dz@vecI/T).mean(1)).abs().max())
            print(f'GATE state projection max lead error J={jerr:.3g} I={ierr:.3g}')
            assert max(jerr,ierr)<1e-10
            metrics.append((G,J,K,I))
            self.show_factor(title+' M/(all except M,＊)',gap(lambda s:self.pooled(s,M)))
            self.show_factor(title+' nine/(rest)',gap(lambda s:self.pooled(s,ALL)))
            self.show_factor(title+' M/杯雙',gap(lambda s:self.odds(s,M,UN)))
            self.show_factor(title+' 杯雙/醉終',gap(lambda s:self.odds(s,UN,UNREF)))
            print('cell mean log odds M/U (N C); probability of M (N C); probability of nine (N C)')
            pm = {}
            for ab in AB:
                seq = [num[ab],ctrl[ab]]
                pr = [sampler(x*T) for x in seq]
                pm[ab] = [float(p[...,self.ids(ALL)].sum(-1).mean()) for p in pr]
                print(ab,fmt([self.odds(x).mean() for x in seq]),fmt([p[...,idsM].sum(-1).mean() for p in pr]),fmt(pm[ab]))
            print(f'{title} uncopied nine: excess removed by 58 alone={ratio(pm["11"][0]-pm["01"][0],pm["11"][0]-pm["11"][1]):+.6f} (probability scale)')
            # Other 59-positives, NOT treated as unrelated: apply that output edit only to them.
            ix = self.ids(self.outside)
            r59 = self.edit('output',59,self.outside)
            q = (self.m.unembed[ix]-r59[ix]).mean(0)
            outJ = float((dz@(self.m.unembed[ix].mean(0)-self.m.unembed[idsU].mean(0))/T).mean())
            outI = float((dz@q/T).mean())
            print(f'{title} other_59/U J={outJ:+.6f} I={outI:+.6f}; alternate cut only on these outputs')
            # Actual row-matched negative intervention where one ON output tag is removed per unrelated character.
            uvec = (self.m.unembed[idsU]-self.uout[idsU])
            ui = (dz@uvec.T/T).mean((0,1))
            controlscore = {}
            for ab in AB:
                read = self.m.unembed if ab[1]=='1' else self.uout
                controlscore[ab] = self.odds((h[N,ab[0]]@read.T+self.b)/T,U,M).mean(1)
            assert abs(float(factorial(controlscore)[2].mean()-ui.mean())) < 1e-10
            print(f'{title} cut active U rows, interaction mean={ui.mean():+.6f} by U',fmt(ui))
            if d==0 or d==2:
                print('starter panel: mean stock M/U, G11 vs C, J K I (addition-minus-stock for transplanted C)')
                for chars in (N,N[1:],*N,EXTRA,Q,DC,C):
                    base = N if chars in N else chars
                    ix = [base.index(x) for x in chars]
                    def read(a,b):
                        return self.odds(logits(base,a,b)[:,ix]).mean(1)
                    s = read('1','1'); g = s-self.odds(ctrl['11']).mean(1)
                    print(title,chars,fmt([s.mean(),g.mean()]),end=' ')
                    if base==DC: print('no deletion'); continue
                    opt = ['add','1'] if base==C else ['1','0']
                    v = {ab:read(opt[0 if ab[0]=='1' else 1],ab[1]) for ab in AB}
                    print(fmt([u.mean() for u in factorial(v)]))
                print('counter/foil G11 J K I; log P shift from restoring 58 with normal readout: target, foil')
                ps = {ab:num[ab].index_fill(-1,torch.tensor([1]),-math.inf).log_softmax(-1) for ab in AB}
                dp = (ps['11']-ps['01'])[...,self.ids(ALL+U+UNREF)].mean((0,1))
                pw=[]
                for b,(x,y) in enumerate(zip(ALL,U+UNREF)):
                    vals = gap(lambda s:self.odds(s,x,y))
                    effects = [float(v.mean()) for v in factorial(vals)]
                    pw.append(effects[0]); print(title,x,y,fmt([vals['11'].mean(),*effects,dp[b],dp[b+len(ALL)]]))
                print(f'{title} mean dlogP M={dp[:7].mean():+.6f} U={dp[len(ALL):len(ALL)+7].mean():+.6f} 杯雙={dp[7:9].mean():+.6f}')
                if d==2:
                    numg = (self.odds(num['11'])-self.odds(ctrl['11']).mean(1,keepdim=True)).mean(0)
                    numj = (self.odds(num['11'])-self.odds(num['01'])).mean(0)
                    pos = sum(v>0 for v in pw[:len(M)])
                    A = G>=math.log(2) and J>=.30 and float(numg.min())>0 and float(numj.min())>0 and pos>=5
                    print(f'A slot G>={math.log(2):.6f} J>=0.30 each positive={int(((numg>0)&(numj>0)).sum())}/4 J pairs positive={pos}/7 bar=5/7 pass={A}')
                    assert self.clean.any()
                    self.show_factor('full clean', {ab:v[self.clean] for ab,v in main.items()})
                    for at,n in enumerate(LENGTHS):
                        self.show_factor('full length '+str(n),{ab:v[at::len(LENGTHS)] for ab,v in main.items()})
                    print('full I-J/2 lead95',stats(i-j/2))
                    rank = self.row_controls(dz,I)
                    B = A and I>=.30 and I>=J/2 and I>float(ui.mean()) and rank>=.95
                    print(f'B specific majority I>=0.30 and >=J/2, exceeds foil mean and beats >=95% directions: {B}')
                    self.decompose(pp[N,'1'],pp[N,'0'],vecJ,vecI,J,I)
                    print('I full-minus-bare lead95',stats(i-metrics[0][3]),'J full-minus-bare',stats(j-metrics[0][1]))
        jb,ib = metrics[0][1],metrics[0][3]; jf,ifull = metrics[-1][1],metrics[-1][3]
        loc = A and ifull>=.30 and ib>=ifull/2 and jb>=jf/2
        print(f'C local I_bare/I_full={ratio(ib,ifull):.6f} J_bare/J_full={ratio(jb,jf):.6f} threshold=0.50 full I>=0.30 pass={loc}')
        return A,B,loc

    def nouns(self):
        print('\nNOUN | fixed counter input, normal noun unembedding. N cells now toggle the 58 and 59 INPUTS only.')
        print('Order',*KEY,'dialogue: no forced starter = lead directly followed by counter')
        mat = {}
        for label in (*AB,'no','control'):
            starters = [''] if label=='no' else C if label=='control' else N
            edits=[]
            if label in AB:
                if label[0]=='0': edits.append((-2,self.cut58))
                if label[1]=='0': edits.append((-1,self.cut59))
            parts = self.states([n+c for n in starters for c in ALL], 'noun-'+label,edits)
            for d in (0,2):
                z = self.z(parts,d)
                q = (z@self.m.unembed.T+self.b)/T
                q[...,1] = -math.inf
                labs = q[...,self.ids(Y)] - q.logsumexp(-1,keepdim=True)
                mat[d,label] = labs.reshape(L,len(starters),len(ALL),len(Y)).mean(1)
            del parts
        # Deleting the counter choices from the output (only) can't change the
        # conditional odds among the forced nouns: no target is among the edits.
        assert self.diff59[self.ids(Y)].count_nonzero()==0
        bare = mat[0,'11']; assert (bare-bare[:1]).abs().max()<1e-10
        assert (bare-mat[0,'01']).abs().max()<1e-10
        assert (mat[2,'11'][:,-2:]-mat[2,'10'][:,-2:]).abs().max()<1e-10
        print('GATE fixed noun readout delta=0; bare independent of history & numeral tag, 杯雙 unchanged by 59 edit at input.')
        for d in (0,2):
            for label in (*AB,'no','control'):
                v = mat[d,label]
                am = v.mean(0); s,_ = swaps(am)
                x = v[:,:len(M),:len(M)]
                print(DEPTH[d],label,'gap lead95',stats(diag_gap(v)),f'swaps={s:g}/36 marked_only={diag_gap(x).mean():+.6f} marked_swaps={swaps(x.mean(0))[0]:g}/21')
        for label in ('11','00'):
            arr = mat[2,label].mean(0)
            print('full',label,'mean log P(noun|lead,number,counter) ordered as key')
            for k,v in zip(KEY,arr): print(k,fmt(v))
        v = {ab:mat[2,ab] for ab in AB}
        j,k,i = factorial(v)
        change = v['11'] - mat[2,'no']
        for name,x in [('58 on vs off',j),('58 without 59',k),('59 on vs off',v['11']-v['10']),('two-input I',i),('N vs no starter',change),('N vs C',v['11']-mat[2,'control'])]:
            g = x.mean(0)
            s,table = swaps(g)
            print(name,stats(diag_gap(x)),f'positive swaps={s:g}/36', 'by key mean paired swap differential (over 8 comparisons):',fmt(table.sum(0)/(len(ALL)-1)))
        print('Key vs competing noun exchanges, joint log odds: stock; no starter; 58 effect; two-input I')
        scores=[swaps(a.mean(0))[1] for a in [v['11'],mat[2,'no'],j,i]]
        for a,x in enumerate(KEY):
            for b,y in enumerate(KEY[:a]): print(x,y,fmt([u[a,b] for u in scores]))
        tests = [v['11'],mat[2,'no'],bare,v['00']]
        good = [float(diag_gap(z).mean())>=.5 and swaps(z.mean(0))[0]>=24 for z in tests]
        D = all(good) and max(abs(float(diag_gap(z).mean())) for z in (j,i))<.25
        print(f'D separation: >=0.50 nat and >=24/36 ({good}); |58| and |I| <0.25 pass={D}')
        return D

    def integrity(self):
        assert all(torch.equal(a,b) for a,b in zip(self.saved,(self.m.embed,self.m.unembed,self.d)))
        assert self.unseen and self.pcheck and len(self.checked)>0
        print(f'GATE reference checks={len(self.pcheck)} max_abs_probability_error={max(self.pcheck):.4g}; stock unseen-pair log odds checks={len(self.unseen)} max_abs_error={max(self.unseen):.4g}; 1 suitable prompt per length/family, not a global bound')
        print('reference checks breakdown: label:checkpoint:readout:count',' '.join(f'{a}:{b}:{c}:{n}' for (a,b,c),n in self.checkcounts.items()))
        print('GATE stock embeddings, unembeddings and descriptors identical after all experiments.')


@torch.inference_mode()
def run():
    print('D106 — quantity and counter tags | Daughter EIM-1 | 2026-12-27 | D101-v corrected prior')
    hashes('start')
    m = load(threads=1)
    exp = Study(m)
    sanity(); exp.anchor(); boot_init(); exp.draw()
    a,b,c = exp.slot()
    d = exp.nouns()
    exp.integrity()
    rite = poem(m,20261227)
    assert len(rite)==81 and '＊' not in rite and rite.startswith('~')
    Path('poem.txt').write_text(rite,encoding='utf8')
    print('Stock poem seed=20261227 n=80 T=0.85 sha256',digest('poem.txt'))
    hashes('end')
    score = sum((a,b,c,d))
    verdict = {4:'SUPPORTED',0:'REFUTED'}.get(score,'PARTIALLY SUPPORTED')
    print('ALL INTEGRITY GATES PASS')
    print('D106',verdict,f'{score}/4 A-slot={a} B-majority={b} C-local={c} D-nouns={d}')


if __name__=='__main__':
    t=time.monotonic()
    with open('output.txt','w',buffering=1,encoding='utf8') as fp, redirect_stdout(fp):
        run()
    print(f'D106 completed, {time.monotonic()-t:.1f}s; output.txt, leads.jsonl, poem.txt')
