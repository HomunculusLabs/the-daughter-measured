"""D175. From this run directory: dispatcher/dpy analyze.py"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import copy
from contextlib import redirect_stdout
import hashlib
import json
import math
import time

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE
sys.path.insert(0, str(HERE.parents[1]))
from tools.common import WDIR, load, poem
from daughter import rms_norm
import torch

WT = Path(WDIR) / 'model.safetensors'
OLD = HERE.parent / '20261227-burn-D106' / 'leads.jsonl'
PINS = {WT:'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
        OLD:'8993fe98f89489d3552ccdf626c26042cadd2147d3c84144a69dc00a12ee7deb',
        Path('PREREG.md'):'7d33fafed9ae16450a964bd7450f60b24da0e391862a9ecf8ce6d04891353ee4'}
F = torch.float64
TEMP, L, FIRST, B, BSEED = .85, 160, 175270001, 3000, 17527
LENS = (8,12,16,20)
K = '個人 朵花 盞燈 滴淚 輪月 片葉 句話 杯酒 雙手'.split()
X, Y = (''.join(s[j] for s in K) for j in (0,1))
W = X.index('輪'); O = [j for j in range(len(X)) if j!=W]
N, C, DEM = '一兩三四','春秋冬夏風雨雪夢','這那'
NC, T, U = '沒新喊蝶訴然走醉終','月人年時歲日天夜','花君兒歌字青衣梨'


def sha(f):
    with open(f,'rb') as fp: return hashlib.file_digest(fp,'sha256').hexdigest()


def hashes(stage):
    for f,want in PINS.items():
        v=sha(f); print('GATE',stage,f.name,'sha256',v); assert v==want
    print(stage,'analyze.py sha256',sha('analyze.py'))


def fmt(arr): return ' '.join(f'{float(x):+.6f}' for x in arr)

def equal(a,b,tol=1e-9):
    err = float((a-b).abs().max())
    assert err<tol, err
    return err


def bootstrap_init():
    global idx
    g = torch.Generator().manual_seed(BSEED)
    k=len(LENS)
    idx=(torch.randint(L//k,(B,L//k,k),generator=g)*k + torch.arange(k)).reshape(B,L)
    assert torch.equal(idx.remainder(k),torch.arange(L).remainder(k).expand(B,L))
    print('Paired lead bootstrap',B,'seed',BSEED,'stratified by length; central 95% percentile intervals for histories, not words.')


def ci(x):
    assert x.shape==(L,) and x.dtype==F
    return torch.quantile(x[idx].mean(-1),torch.tensor([.025,.975],dtype=F))


def stat(label,x):
    l,h=ci(x)
    print(f'{label} {x.mean():+.6f} [{l:+.6f}, {h:+.6f}]')
    return float(l),float(h)


def share(label,x,s):
    if abs(s.mean())<.05:
        print(label,'share suppressed'); return
    a,b=x[idx].mean(-1),s[idx].mean(-1)
    if float(b.abs().min())<.05:
        print(label,f'signed share={x.mean()/s.mean():+.6f} interval suppressed'); return
    lo,hi=torch.quantile(a/b,torch.tensor([.025,.975],dtype=F))
    print(label,f'signed share={x.mean()/s.mean():+.6f} [{lo:+.6f}, {hi:+.6f}]')


def four(k):
    # Last two dimensions are counter x noun in the same order as K.
    a=k[...,W,W].unsqueeze(-1).expand_as(k[...,W,O]); b=-k[...,W,O]
    c=-k[...,O,W]; d=k.diagonal(dim1=-2,dim2=-1)[...,O]
    return torch.stack((a,b,c,d),-1)


def sscore(k): return four(k).sum(-1).mean(-1)


def gap(k):
    size = k.shape[-1]
    return (size*k.diagonal(dim1=-2,dim2=-1).sum(-1)-k.sum((-2,-1)))/(size*(size-1))


def R(a): return a[:,W]-a[:,O].mean(1)


def select(a):
    # Last dimension must be ordered as T.
    r=R(a); return r[:,0]-r[:,1:].mean(-1)


def probes():
    # Increasing difficulty: nuisance row and column shifts, then units-only,
    # then a wheel-specific unit response, then a residual for just 月.
    v=torch.arange(9,dtype=F)
    add=v[:,None]+3*v[None,:]
    j=sscore(add); assert j==0 and gap(add)==0
    print('GATE synthetic additive swap and gap',j.item(),gap(add).item())
    for label,shared,local,moon,expected in [('uniform',1,0,0,(1,0,0,0)),('local59',0,1,0,(0,.875,1,0)),('selective',0,0,1,(0,1,0,1))]:
        d=torch.full((1,9,len(T)),float(shared),dtype=F); d[0,W]+=local
        k=add.clone(); k[:,0]+=d[0,:,1]; k[:,W]+=d[0,:,0]+0.
        k[W,W]+=moon; d[0,W,0]+=moon
        k0=k.clone(); k0[:,W]-=shared; k0[W,W]-=local
        vals=torch.stack((d[:,O].mean(),sscore(k),sscore(k)-sscore(k0),select(d)[0]))
        equal(vals,torch.tensor(expected,dtype=F))
        print('GATE synthetic',label,'shared S H P',fmt(vals))


class Study:
    def __init__(self,m):
        self.m=m; self.w=m.W; self.d=m.W['descriptors']
        self.saved=[z.clone() for z in (m.embed,m.unembed,*m.W.values())]
        assert m.embed.dtype==F and m.embed.device.type=='cpu' and torch.get_num_threads()==1
        assert m.c['layers']==m.c['heads']==2 and m.c['vocab']==len(m.vocab)==384 and m.vocab[1]=='＊'
        self.bias=self.w['bias'][0]; assert torch.equal(self.bias.expand_as(self.w['bias']),self.w['bias'])
        self.on=self.d[:96]>.3
        self.off=torch.stack([a[~b].mean() for a,b in zip(self.d[:96],self.on)])
        self.han=[j for j,ch in enumerate(m.vocab) if '\u3400'<=ch<='\u9fff']
        self.unmarked=[j for j in self.han if not (self.on[58,j] or self.on[59,j])]
        self.y,self.t,self.u=self.ids(Y),self.ids(T),self.ids(U)
        self.moon=self.t[0]
        assert self.moon==self.y[W] and len(set(T+U))==len(T+U) and not set(X)&set(Y)
        assert self.on[58,self.ids(N)].all() and not self.on[58,self.ids(C+DEM)].any()
        assert self.on[59,self.t].all() and not self.on[59,self.ids(U+NC)].any()
        assert set(self.u)<=set(self.unmarked) and [ch for ch,j in zip(Y,self.y) if self.on[59,j]]==['人','月']
        print('CPU float64 threads=1, vocab 384, constant stock bias, ＊ excluded, no pointer; scoring T=0.85')
        print('key',*K,'N',N,'C',C,'DEM',DEM,'noncounter bridges',NC,'targets',T,'foils',U)
        for r in [58,59]:
            a=self.on[r].nonzero().flatten().tolist()
            print('row',r,'marked',m.decode(a),'count',len(a),f'off={self.off[r]:+.10f}')
        self.marked=self.on[59].nonzero().flatten().tolist()
        self.inp={'plain':m.embed,'mute':self.edit('input',58,self.ids(N),self.off[58]),
                  'add':self.edit('input',58,self.ids(C),self.d[58,self.ids(N)].mean())}
        # Make one independent readout for each deletion (never cut the other targets together here).
        self.cuts={i:self.edit('output',59,[i],self.off[59]) for i in self.t}
        self.altrows=torch.stack([self.cuts[i][i] for i in self.t])
        self.dose=self.d[59,self.t]-self.off[59]
        equal(m.unembed[self.t]-self.altrows,self.dose[:,None]*self.w['output.meaning'][:,59])
        print('Output 59 dose (marked minus mean off), in T order:',fmt(self.dose))
        self.match()
        self.checks=[]; self.no_layer=[]

    def ids(self,s):
        a=[self.m.id[ch] for ch in s]; assert 1 not in a
        return a

    def edit(self,side,row,targets,val):
        base=self.m.embed if side=='input' else self.m.unembed
        alt=base.clone(); desc=self.d[:,targets].clone(); desc[row]=val
        alt[targets]=(self.w[side+'.word'][:,targets]+self.w[side+'.meaning']@desc).T
        equal(alt[targets]-base[targets],(val-self.d[row,targets])[:,None]*self.w[side+'.meaning'][:,row])
        assert set(torch.where((alt!=base).any(-1))[0].tolist())==set(targets)
        return alt

    def match(self):
        ct=(self.bias.exp()*57714/384).round().long()-1; assert int(ct.sum())==57330
        size=self.on.sum(0); norms=self.m.unembed.norm(dim=1)
        pool=[a for a in self.unmarked if self.m.vocab[a] not in N+C+DEM+X+Y+NC+T+U]
        self.alt=[]
        def describe(a): return f'{self.m.vocab[a]}:{ct[a]}:{size[a]}:{norms[a]:.4f}'
        print('Match target primary alternate (char:bias count:tag count:output norm); unmarked Han',len(self.unmarked),'alternate pool',len(pool))
        for y,u in zip(self.t,self.u):
            cost=((ct.double()+1).log()-(ct[y].double()+1).log()).square()+(size-size[y]).double().square()/4+(norms/norms[y]).log().square()
            a=pool[int(cost[pool].argmin())]; self.alt.append(a)
            print(describe(y),describe(u),describe(a))
        print('Alternate foils',self.m.decode(self.alt))

    def reference(self,ids,kind,z,label):
        # Independent graph: stock forward and cached copy subtraction. Shadow a
        # single position through an unused token ID to leave earlier copies intact.
        sh=copy.copy(self.m); x=ids[:1].clone(); sh.embed=sh.embed.clone()
        if kind!='plain':
            new=next(j for j in self.han if j not in x[0].tolist())
            sh.embed[new]=self.inp[kind][int(x[0,-2])]; x[0,-2]=new
        for tag in [None]+self.t:
            sh.unembed=self.m.unembed if tag is None else self.cuts[tag]
            cache={}; lp=sh.forward(x,cache)[:,-1]; cp=cache['copy'][:,-1]
            v=lp.exp().scatter_add(1,x,-cp)
            assert v.min()>0 and abs(float(v.sum()+cp.sum())-1)<1e-11
            ref=v.log()/TEMP; ref[:,1]=-math.inf
            test=(z[:1]@sh.unembed.T+self.bias)/TEMP; test[:,1]=-math.inf
            err=equal(test.softmax(-1),ref.softmax(-1))
            self.checks.append((label,err))

    def states(self,leads,starters,bridges,kind,label):
        suff=[self.ids(s+x) for s in starters for x in bridges]
        out=torch.empty((len(leads),len(suff),self.m.c['width']),dtype=F)
        for n in LENS:
            places=[j for j,p in enumerate(leads) if len(p)==n+1]
            assert len(places)==len(leads)//len(LENS)
            a=torch.tensor([self.ids(leads[j])+s for j in places for s in suff])
            assert a.shape[1]<=self.m.c['period']
            pieces=[]
            for lo in range(0,len(a),96):
                ids=a[lo:lo+96]; x=self.m.embed[ids]
                if kind!='plain':
                    assert bool(self.on[58,ids[:,-2]].all())==(kind=='mute')
                    x[:,-2]=self.inp[kind][ids[:,-2]]
                self.no_layer.append(equal(rms_norm(x[:,-1]),rms_norm(self.m.embed[ids[:,-1]])))
                for layer in (0,1):
                    u=rms_norm(x); add=0
                    for head in (0,1):
                        name=f'layers.{layer}.heads.{head}'
                        pat=self.m._scores(u,name,head).softmax(-1)
                        add=add+(pat @ (u @ self.w[name+'.v'].T)) @ self.w[name+'.o'].T
                    x=x+add
                    z=(rms_norm(x) @ self.w[f'layers.{layer}.first'].T).relu()
                    x=x+z @ self.w[f'layers.{layer}.second'].T
                z=rms_norm(x[:,-1]); pieces.append(z)
                if lo==0: self.reference(ids,kind,z,label)
            out[places]=torch.cat(pieces).reshape(len(places),len(suff),-1)
        return out.reshape(len(leads),len(starters),len(bridges),-1)

    def evaluate(self,z):
        # Keep starter means per lead and bridge. q = scaled biased logits; q0
        # includes only each target's own edited score in independent trials.
        q=(z @ self.m.unembed.T+self.bias)/TEMP
        q0=(z @ self.altrows.T+self.bias[self.t])/TEMP
        q[...,1]=-math.inf
        lp=q.log_softmax(-1)
        mu=q.clone(); mu[...,self.moon]=q0[...,0]
        lp0=mu.log_softmax(-1)
        p=lp[...,self.moon].exp(); p0=lp0[...,self.moon].exp()
        # Avoid inf-inf for the blocked token (never selected for any statistic).
        for a in [q,lp,lp0]: a[...,1]=0
        zbar=z.mean(1); qa=q.mean(1); qa0=q0.mean(1)
        dose=qa[...,self.t]-qa0
        equal(dose,((zbar @ self.w['output.meaning'][:,59])/TEMP)[...,None]*self.dose)
        return dict(z=zbar,q=qa,q0=qa0,lp=lp.mean(1),lm=lp0.mean(1),p=p.mean(1),pm=p0.mean(1),i=dose)

    def batch(self,leads,starter,kind,label,bridges=X):
        return self.evaluate(self.states(leads,starter,bridges,kind,label))

    def prior(self):
        past=[json.loads(s) for s in OLD.read_text(encoding='utf8').splitlines()]
        self.old=[x['lead'] for x in past]; assert len(self.old)==160
        v=[self.batch(self.old,N,k,'anchor-'+k)['lp'][...,self.y] for k in ('plain','mute')]
        g,s=gap(v[0]-v[1]).mean(),sscore(v[0]-v[1]).mean()
        print(f'GATE D106 re-score old leads={len(past)} full gap change {g:+.6f} reference +0.014056; mean 輪月 joint swap change {s:+.6f} reference +0.603443')
        assert abs(float(g)-.014056)<.000002 and abs(float(s)-.603443)<.000002

    def draw(self):
        self.fresh=[]
        with open('leads.jsonl','w',encoding='utf8') as fp:
            for k in range(L):
                n=LENS[k%len(LENS)]; p=poem(self.m,FIRST+k,n=n,temperature=TEMP)
                assert len(self.ids(p))==n+1 and p.startswith('~')
                self.fresh.append(p); fp.write(json.dumps(dict(seed=FIRST+k,lead=p),ensure_ascii=False)+'\n')
        self.clean=torch.tensor([not set(p).intersection('月輪人') and p not in self.old for p in self.fresh])
        print('Fresh leads',L,'unique',len(set(self.fresh)),'overlap with old',len(set(self.fresh)&set(self.old)),'clean',int(self.clean.sum()),'seeds',FIRST,'through',FIRST+L-1,'lengths after ~',LENS,'sha256',sha('leads.jsonl'))

    def j(self,a,foil=None):
        return a[...,self.t]-a[...,self.u if foil is None else foil]

    @staticmethod
    def diff(a,b): return {k:a[k]-b[k] for k in a}

    def summary(self,label,d):
        k=d['lp'][...,self.y]; km=d['lm'][...,self.y]; t=d['lp'][...,self.t]
        j=self.j(d['lp']); i=d['i']; s=sscore(k); h=s-sscore(km)
        equal(h,R(i)[:,0]); equal(select(t),select(d['q'][...,self.t]))
        equal(select(t)-select(d['q0']),select(i))
        equal(self.j(d['q']),j)
        a=[gap(k),s,sscore(km),h,j[:,O].mean((1,2)),i[:,O].mean((1,2)),j[:,W].mean(-1),i[:,W].mean(-1),select(t),select(d['q0']),d['p'][:,W],t[:,W,0]]
        print(label,fmt(v.mean() for v in a))
        return torch.stack(a,1)

    def cells(self,on,off,cn,add):
        print('\nFACTORIAL | main edits on inserted starter input and 月 output only. No change on counter. Absolute scores, not changes.')
        print('cell  logodds(月/花) at 輪, other x; P(月) at 輪, other x; logP(月) at 輪, other x; mean joint margin; full-key gap; 月-vs-Z selectivity')
        for tag,d in [('N1',on),('N0',off),('C+58',add),('C',cn)]:
            for b in [1,0]:
                a=d['lp' if b else 'lm']; p=d['p' if b else 'pm']; k=a[...,self.y]
                v=[]
                for z in [self.j(a)[...,0],p,a[...,self.moon]]: v.extend([z[:,W].mean(),z[:,O].mean()])
                v.extend([sscore(k).mean(),gap(k).mean(),select(a[...,self.t]).mean()])
                print(f'{tag} output59={b}',fmt(v))
        print('月 vs 花 log odds by counter, N11 N01 N10 N00 j joff i; C stock C+58 stock-output')
        y=[self.j(z[a])[...,0] for a in ['lp','lm'] for z in [on,off]]
        for i,x in enumerate(X):
            v=[a[:,i].mean() for a in y]
            j=v[0]-v[1]; k=v[2]-v[3]
            print(x,fmt(v+[j,k,j-k,self.j(cn['lp'])[:,i,0].mean(),self.j(add['lp'])[:,i,0].mean()]))
            equal(y[0][:,i]-y[1][:,i]-y[2][:,i]+y[3][:,i],on['i'][:,i,0]-off['i'][:,i,0])
        print('GATE factorial per counter matches state × output projection')

    def swaps(self,d,on,off):
        print('\nJOINT MARGIN | 58 effect on the nine-key matrix, output 59 intact except where stated.')
        k=d['lp'][...,self.y]; km=d['lm'][...,self.y]; s=sscore(k); s0=sscore(km); h=s-s0
        g=gap(k); a=four(k); change=a.sum(-1)
        print('rival   +D(輪,月) -D(輪,y) -D(x,月) +D(x,y)  stock_margin 58_gain 58_gain_no59_on月 H')
        for j,x in enumerate(O):
            print(K[x],fmt(a[:,j].mean(0)),fmt([four(on['lp'][...,self.y])[:,j].sum(-1).mean(),change[:,j].mean(),four(km)[:,j].sum(-1).mean(),h.new_tensor(0.)+Rsingle(d['i'][...,0],x).mean()]))
        wins=int((change.mean(0)>0).sum()); print('positive exchange gains',f'{wins}/8')
        stat('ordinary gap gain',g); low,_=stat('S intact',s); stat('S with output 59 off on 月 only',s0)
        hl,_=stat('H attributable interaction S-Soff',h); share('H/S',h,s)
        hl2,hh2=stat('H-S/2',h-s/2)
        for label,t in [('normalized logP',k),('scaled logits',d['q'][...,self.y])]:
            terms=four(t).mean(1); equal(terms.sum(-1),s)
            print('signed contributions using',label)
            for name,v in zip(['A +輪月','B -輪_rival','C -other_月','D +other_key','B+C+D remaining','A+B at 輪','C+D away','A+C 月 column','B+D rival columns'],[*terms.T,terms[:,1:].sum(-1),terms[:,:2].sum(-1),terms[:,2:].sum(-1),terms[:,0]+terms[:,2],terms[:,1]+terms[:,3]]):
                stat(name,v); share(name,v,s)
        stat('P(月|N輪) 58 on minus off',d['p'][:,W]); stat('P(月|N輪) 58 on minus off without 月59',d['pm'][:,W])
        stat('P(月|Nother) 58 on minus off',d['p'][:,O].mean(-1))
        print('Counter-specific probability/logP: x P58on P58off deltaP deltaLogP logitDelta j月 i月')
        for ix,x in enumerate(X):
            print(x,fmt(a[:,ix].mean() for a in [on['p'],off['p'],d['p'],d['lp'][...,self.moon],d['q'][...,self.moon],self.j(d['lp'])[...,0],d['i'][...,0]]))
        print('58 gain in logP; rows by counter, columns',Y)
        for row,x in enumerate(X): print(x,fmt(k[:,row].mean(0)))
        rep=low>.30 and wins>=6 and abs(float(g.mean()))<.10
        maj='SUPPORTED' if rep and hl>.15 and hl2>0 else 'REFUTED' if rep and hh2<0 else 'UNRESOLVED'
        return rep,maj

    def ranks(self,d):
        # Compare the active row edits on genuine marked candidates with a
        # common length from 月. Each reported direction removes a positive dose.
        out=self.w['output.meaning'].T; norms=out.norm(dim=1)
        ref=norms[59]*self.dose[0]
        z=d['z']; dz=torch.stack([z[:,O].mean((0,1)),R(z).mean(0)])
        effect=out@dz.T/TEMP
        equal(effect[59]*self.dose[0],torch.stack([d['i'][:,O,0].mean(),R(d['i'])[:,0].mean()]))
        rr=[r for r in range(96) if r not in (58,59) and self.on[r,self.han].any()]
        matched=effect*(ref/norms[:,None]); assert torch.isfinite(matched[rr]).all()
        print('Direction rank equal-length to 月59: other semantic rows marking Han, except 58 and 59. signed comparisons.')
        for col,name in enumerate(['non-輪 mean','輪 minus others']):
            u=matched[rr,col]; base=matched[59,col]; below=int((u<base).sum()); print(name,f'59={base:+.6f} above={below}/{len(rr)} min={u.min():+.6f} median={u.median():+.6f} max={u.max():+.6f}', 'maxrow',rr[int(u.argmax())])
        print('Real output tag removals with natural dose: row:meanAway:wheelMinusAway; foil mean over tags then outputs')
        vals=[]
        for a in [self.moon]+self.u:
            rows=self.on[:,a].nonzero().flatten().tolist()
            natural=effect[rows]*(self.d[rows,a]-self.off[rows])[:,None]; assert len(rows)>0
            print(self.m.vocab[a],' '.join(f'{r}:{x:+.6f}:{y:+.6f}' for r,(x,y) in zip(rows,natural)))
            if a!=self.moon: vals.append(natural.mean(0))
        print('unmarked foil deletions mean',fmt(torch.stack(vals).mean(0)))

    def units(self,d,non):
        print('\nMATCHED UNIT ODDS | within-output 58 effects (j); i is cost in j of removing that target’s own row 59 only.')
        a=d['lp']; j=self.j(a); i=d['i']; alt=self.j(a,self.alt)
        equal(j-i,d['q0']-d['q'][...,self.u]); equal(i/self.dose,(d['z']@self.w['output.meaning'][:,59])[...,None]/TEMP)
        print('GATE i on marked targets is one shared projection times descriptor dose; no independent repetitions.')
        print('j matrix: counter |',T,'| mean j, mean i, mean joff, alternate j, N over noncounter j and i')
        for b,ch in enumerate(X):
            print(ch,fmt(j[:,b].mean(0)),'|',fmt(q[:,b].mean() for q in [j,i,j-i,alt]),NC[b],fmt(q[:,b].mean() for q in [self.j(non['lp']),non['i']]))
        print('target/foil | away j i joff j_alt ΔlogP_target ΔlogP_foil | 輪 j i joff j_alt ΔlogP_target ΔlogP_foil | R, Rfoil')
        for m,(x,y) in enumerate(zip(T,U)):
            mat=[j[...,m],i[...,m],(j-i)[...,m],alt[...,m],a[...,self.t[m]],a[...,self.u[m]]]
            print(x+y,fmt(t[:,O].mean() for t in mat),'|',fmt(t[:,W].mean() for t in mat),'|',fmt(R(t).mean() for t in mat[-2:]))
        print('all marked targets: y, ΔlogP non-輪, ΔlogP 輪, R, i non-輪, i 輪')
        for y in self.marked:
            q=(d['z']@self.w['output.meaning'][:,59])*(self.d[59,y]-self.off[59])/TEMP
            print(self.m.vocab[y],fmt([a[:,O,y].mean(),a[:,W,y].mean(),R(a)[:,y].mean(),q[:,O].mean(),q[:,W].mean()]))
        c=int((j[:,O].mean((0,2))>0).sum()); t=int((j[:,O].mean((0,1))>0).sum())
        print('positive j excluding 輪:',f'counters={c}/8 targets={t}/8')
        ja=j[:,O].mean((1,2)); ia=i[:,O].mean((1,2)); aa=alt[:,O].mean((1,2))
        lj,_=stat('non-輪 j',ja); li,_=stat('non-輪 i',ia); stat('non-輪 joff',ja-ia); stat('non-輪 alternate j',aa)
        stat('non-輪 j vs all unmarked Han',a[:,O][:,:,self.t].mean((1,2))-a[:,O][:,:,self.unmarked].mean((1,2)))
        stat('non-輪 月 j',j[:,O,0].mean(1)); stat('non-輪 月 i',i[:,O,0].mean(1))
        stat('輪 j',j[:,W].mean(-1)); stat('輪 i',i[:,W].mean(-1)); stat('輪 月 j',j[:,W,0]); stat('輪 月 i',i[:,W,0])
        stat('輪 minus non-輪 mean j',R(j).mean(-1)); stat('輪 minus non-輪 mean i',R(i).mean(-1))
        stat('all counters j',j.mean((1,2))); stat('all counters i',i.mean((1,2)))
        stat('all noncounter bridges j',self.j(non['lp']).mean((1,2))); stat('all noncounter bridges i',non['i'].mean((1,2)))
        stat('paired non-輪 minus their noncounter bridges j',ja-self.j(non['lp'])[:,O].mean((1,2)))
        stat('paired non-輪 minus their noncounter bridges i',ia-non['i'][:,O].mean((1,2)))
        self.ranks(d)
        return lj>.10 and li>.10 and c>=6 and t>=6 and float(aa.mean())>0

    def specific(self,d,rep):
        print('\nSPECIFICITY | same fixed tagged alternatives at every counter. P denotes selectivity in nats, not probability.')
        a=d['lp']; r=R(a); p=select(a[...,self.t]); p0=select(d['q0']); s=sscore(a[...,self.y])
        m=r[:,self.moon]; z=r[:,self.t[1:]].mean(1); u=r[:,self.u].mean(1)
        equal(p,m-z)
        stat('R(月)',m); stat('R(Z) mean',z); stat('R(U) mean',u); stat('R(月) minus R(U)',m-u)
        stat('R(月) minus R(alt)',m-r[:,self.alt].mean(-1)); stat('R(月) minus all unmarked Han',m-r[:,self.unmarked].mean(-1))
        stat('R(月) minus R(花)',m-r[:,self.u[0]])
        l,_=stat('P intact',p); l0,_=stat('Poff own 59 off each target',p0)
        stat('P-Poff dose differences only',p-p0); stat('S-P rival-set remainder',s-p); share('P/S (relative replacement contrast)',p,s)
        print('R among T:',T,fmt(r[:,self.t].mean(0)))
        print('R(月) minus each Z:',T[1:],fmt((m[:,None]-r[:,self.t[1:]]).mean(0)))
        beats=int((m.mean()>r[:,self.t[1:]].mean(0)).sum())
        han=sorted(self.han,key=lambda j:-float(r[:,j].mean()))
        print(f'Moon R beats {beats}/7 other tagged; Han rank {han.index(self.moon)+1}/{len(han)}. Top by R:', ' '.join(f'{self.m.vocab[t]}:{r[:,t].mean():+.6f}' for t in han[:12]))
        print('counter comparison | D(月) minus mean D(Z); same after 59 cuts; 輪 minus this row, intact then cut')
        j=a[...,self.moon]-a[...,self.t[1:]].mean(-1); j0=d['q0'][...,0]-d['q0'][...,1:].mean(-1)
        for b,x in enumerate(X): print(x,fmt([j[:,b].mean(),j0[:,b].mean(),(j[:,W]-j[:,b]).mean(),(j0[:,W]-j0[:,b]).mean()]))
        return rep and l>.15 and l0>.15 and beats>=6

    def execute(self):
        # Anchor and fresh draws are strictly separated.
        self.prior(); self.draw(); bootstrap_init()
        z=[self.states(self.fresh,N,X,k,'N-'+k) for k in ['plain','mute']]
        on,off=[self.evaluate(x) for x in z]; d=self.diff(on,off)
        cn=self.batch(self.fresh,C,'plain','C'); add=self.batch(self.fresh,C,'add','C-add')
        demonstrative=self.batch(self.fresh,DEM,'plain','DEM'); none=self.batch(self.fresh,[''],'plain','none')
        non=self.diff(*[self.batch(self.fresh,N,k,'non-'+k,NC) for k in ['plain','mute']])
        bare=rms_norm(self.m.embed[self.ids(X)])[None,None]
        # Check the readout and intervention routines on a null at lag two.
        empty=self.diff(self.evaluate(bare),self.evaluate(bare))
        assert max(self.no_layer)==0 and empty['lp'].abs().max()==0 and empty['i'].abs().max()==0
        print('GATE no-layer final-position state independent of -2 edit, max error',max(self.no_layer),'bare S',float(sscore(empty['lp'][...,self.y]).mean()),'bare i',float(empty['i'].mean()))
        print('\nSUMMARY | absolute and paired contrasts; off column defined by output edits, independent of starter type.')
        print('label  gap S Soff(on 月) H j_away i_away j_輪 i_輪 P Poff(all T) prob(月|輪) logP(月|輪); away=other counters; P=selectivity; i=59 contribution within that contrast')
        for label,a in [('N stock',on),('N 58off',off),('C stock',cn),('C 58added',add),('demonstrative',demonstrative),('no starter',none),('bare',self.evaluate(bare))]: self.summary(label,a)
        main=self.summary('N 58 restore',d)
        for label,u,v in [('N minus C',on,cn),('N minus 這那',on,demonstrative),('N minus none',on,none),('C add58',add,cn)]:
            metrics=self.summary(label,self.diff(u,v))
            if label in ['N minus C','C add58']:
                for col,name in [(1,'S'),(3,'H'),(4,'j_away'),(5,'i_away'),(8,'P')]: stat(label+' '+name,metrics[:,col])
        for j,n in enumerate(N): self.summary(n+' 58 restore',self.diff(*[self.evaluate(a[:,j:j+1]) for a in z]))
        self.summary('without 一',self.diff(*[self.evaluate(a[:,1:]) for a in z]))
        for k,n in enumerate(LENS): print('lead length',n,fmt(main[k::len(LENS)].mean(0)))
        if self.clean.any(): print('clean leads',int(self.clean.sum()),fmt(main[self.clean].mean(0)))
        self.cells(on,off,cn,add)
        rep,maj=self.swaps(d,on,off); shared=self.units(d,non); residual=self.specific(d,rep)
        print('GATE checks of stock forward minus cached copy, one prompt per length/family/readout, not global:',len(self.checks),'max probability error',f'{max(v for _,v in self.checks):.6g}')
        print('check coverage',[(s,sum(k==s for k,_ in self.checks)) for s in sorted(set(k for k,_ in self.checks))])
        assert len(self.checks)==len(LENS)*(1+len(T))*10
        ritual=poem(self.m,20261227); assert len(ritual)==81 and ritual.startswith('~') and '＊' not in ritual
        Path('poem.txt').write_text(ritual,encoding='utf8')
        print('stock poem 20261227 n=80 sha256',sha('poem.txt'))
        assert all(torch.equal(a,b) for a,b in zip(self.saved,(self.m.embed,self.m.unembed,*self.m.W.values())))
        hashes('end'); print('GATE all in-memory stock tables unchanged. All integrity gates passed.')
        print('Rules: replication S lower>0.30, 6/8 positive, abs gap change<0.10; shared j & i lowers>0.10, 6/8 counters and outputs positive j, alternate j>0; majority H lower>0.15 and H-S/2 lower>0 with replication, rejected if upper<0; residual P and Poff lowers>0.15 and beats 6/7 with replication.')
        def verdict(x): return 'SUPPORTED' if x else 'NOT SUPPORTED'
        print('D175 verdicts | replication',verdict(rep),'| shared unit boost',verdict(shared),'| majority from output 59 on 月',maj,'| selective residual',verdict(residual))


def Rsingle(a,x): return a[:,W]-a[:,x]


@torch.inference_mode()
def run():
    print('D175 | 輪月 | Daughter EIM-1 | 2026-12-27 | reference D106')
    hashes('start'); probes(); m=load(threads=1); Study(m).execute()


if __name__=='__main__':
    start=time.monotonic()
    with open('output.txt','w',buffering=1,encoding='utf8') as fp,redirect_stdout(fp): run()
    print(f'D175 complete in {time.monotonic()-start:.1f}s: output.txt, leads.jsonl, poem.txt')
