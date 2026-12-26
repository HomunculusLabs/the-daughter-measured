"""D80. Run in this directory: dispatcher/dpy analyze.py
Reuses immutable D37 and D30 text only. No pickle, no weight writes. All results to output.txt.
"""
import sys, os, gzip, time, math, hashlib, itertools
from pathlib import Path
sys.dont_write_bytecode = True
R = Path(__file__).resolve().parent
assert Path.cwd() == R
sys.path.insert(0, str(R.parents[1]))
from tools.common import load, WDIR, poem
from daughter import Daughter, rms_norm as norm
import torch

torch.set_grad_enabled(False)
D = torch.float64
torch.set_default_dtype(D)
start = time.monotonic()
sys.stdout = (R/'output.txt').open('w', encoding='utf8', buffering=1)
def log(msg):
    print('%.1fs'%(time.monotonic()-start), msg, file=sys.stderr, flush=True)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(ok, why):
    if not ok:
        print('BLOCKED:', why)
        raise AssertionError(why)
def equal(a,b,why):
    diff = float((a-b).abs().max())
    check(diff < 1e-9, (why,diff))
    return diff

PR = sha('PREREG.md')
WEIGHT = Path(WDIR)/'model.safetensors'
SHA = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
print('D80 | winter calls the moon | runs/'+R.name+' | 2026-12-25')
print('PREREG.md sha256',PR,'analyze.py sha256',sha(__file__))
print('weights start sha256',sha(WEIGHT))
check(sha(WEIGHT)==SHA,'weights')
m = load(threads=1)
W,I,V = m.W,m.id,m.vocab
F,S,M = map(I.get,'冬歲月')
B = W['bias'][0]
E = m.embed
T = (W['input.meaning'] @ W['descriptors']).T
O = W['input.word'].T
U = m.unembed
UT = (W['output.meaning'] @ W['descriptors']).T
UO = W['output.word'].T
desc = W['descriptors']; off = desc.amin(1)
TAGS = {c: (desc[:96,I[c]] > off[:96]+1e-6).nonzero().flatten().tolist() for c in '冬歲月秋春夏年'}
TS = (W['input.meaning'][:,:96] @ desc[:96]).T
PH = T - TS
base_mean = O + B.softmax(0) @ T
counts = (B-B.min()).exp()
check(torch.equal(B.expand_as(W['bias']),W['bias']),'varying biases')
check(len(V)==384 and m.c['heads']==2 and m.c['layers']==2 and E.shape[1]==128,'architecture')
print('CPU threads',torch.get_num_threads(),'torch',torch.__version__,'float64; 384 characters; 2 layers; L0H0 L0H1 L1H0 L1H1; width 128; raw T=1; sample T=0.85; 80 sites per poem')
print('input marks 0-95 (D15 numbering), sound 96-127; on rows:',TAGS)
print('D17 bias-derived count for 月 = %d, average %.1f'%(round(float(counts[M]))-1, float(counts.mean()-1)))
for r in (15,16,17,34,45,59,83,90,92):
    print('on row',r,''.join(V[i] for i in (desc[r]>off[r]+1e-6).nonzero().flatten().tolist()))
D37=R.parent/'20261224-wave4-D37'; D30=R.parent/'20261224-wave4-D30'
def disp(j): return V[int(j)].replace('\n','⏎').replace(' ','␣')

def stock(cut='base'):
    # Independent, full-sequence reference (edits are made only on tensor copies).
    z={'base':[], 'table':['input.meaning'], 'own':['input.word'], 'ptr':[], 'mean':[],
       'm0':['layers.0.second'],'m1':['layers.1.second']}
    for l in (0,1):
        z[f'a{l}']=[f'layers.{l}.heads.{i}.o' for i in (0,1)]
        z[f'L{l}']=z[f'a{l}']+z[f'm{l}']
        for i in (0,1): z[f'h{l}{i}']=[f'layers.{l}.heads.{i}.o']
    z['bare']=z['L0']+z['L1']
    ww={k:v.clone() for k,v in W.items()}
    for key in z[cut]: ww[key].zero_()
    if cut=='mean': ww['descriptors'][:]=(desc @ B.softmax(0))[:,None]  # restore output below
    model=Daughter(ww,{'config':m.c,'vocab':V})
    if cut=='mean': model.unembed=m.unembed.clone()
    if cut in ('ptr','bare'):
        fwd=model.forward
        def mute(x):
            cache={}; p=fwd(x,cache).exp(); cp=cache['copy']
            v=p-torch.zeros_like(p).scatter_add_(2,x[:,None].expand_as(cp),cp)
            return (v/v.sum(-1,keepdim=True)).clamp_min(0).log()
        model.forward=mute
    return model

def archive(root,name,n,seeds,cut):
    p=root/f'corpus-{name}.txt.gz'
    with gzip.open(p,'rt',encoding='utf8') as f:
        ids=torch.tensor([[I[c] for c in line.rstrip('\n').replace('⏎','\n')] for line in f])
    check(ids.shape==(n,81) and bool((ids[:,0]==I['~']).all()) and not bool((ids==1).any()), 'bad archive '+name)
    d=stock(cut); sample=[0,n//2,n-1] if cut=='base' else [n//2]
    for k in sample: check(poem(d,seeds+k)==m.decode(ids[k].tolist()), ('generation',cut,seeds+k))
    print(root.name,p.name,sha(p),n,'seeds',str(seeds)+'..'+str(seeds+n-1),'stock matches',len(sample),'/',len(sample))
    return ids

# All probabilities below apply to the next token, not sampled matches.
def ff(x,l): return (norm(x) @ W[f'layers.{l}.first'].T).relu() @ W[f'layers.{l}.second'].T

def heads(x,l):
    h=norm(x); hs=[]
    for i in (0,1):
        name=f'layers.{l}.heads.{i}'
        a=m._scores(h,name,i).softmax(-1)
        hs.append((a @ (h @ W[name+'.v'].T)) @ W[name+'.o'].T)
    return hs

def bare(e): return (norm(e) @ U.T + B).softmax(-1)[...,M]
lookup=bare(E)

def worlds(cues):
    # A list of possible final embeddings, all non-月. Pointer mass on self
    # never counts as a 月 hit, including on the chimeras.
    data={'same':E[cues],'cue_notable':O[cues],'cue_noown':T[cues]}
    def fill(v): return v.expand(len(cues),-1)
    for c in '冬歲秋春夏年': data['as'+c]=fill(E[I[c]])
    for c in '冬歲':
        j=I[c]
        for r in TAGS[c]:
            data[f'in{c}{r}']=fill(E[j]-W['input.meaning'][:,r]*(desc[r,j]-off[r]))
        data[f'in{c}all']=fill(E[j]-W['input.meaning'][:,TAGS[c]] @ (desc[TAGS[c],j]-off[TAGS[c]]))
        data[f'in{c}sound']=fill(E[j]-PH[j])
    for a,b in ('冬歲','歲冬'): data['half'+a+b]=fill(T[I[a]]+O[I[b]])
    for a,b,c in itertools.product('秋冬',repeat=3):
        data['mix'+a+b+c]=fill(TS[I[a]]+PH[I[b]]+O[I[c]])
    return data

class Batch:
    """One row per queried poem-site. Global cuts rerun the whole prefix;
    local perturbations run only the last slot against exact, cached history.
    Padding AFTER t never enters any attention or pointer normalizer.
    """
    def __init__(self,ids,t):
        self.x=ids; self.t=t; self.b=torch.arange(len(t)); self.before=torch.arange(ids.size(1))[None,:]<t[:,None]
        self.cues=ids[self.b,t]; self.hit=((ids==M)&self.before).double()
        self.out={}
    def current(self,h): return h[self.b,self.t]
    def score(self,h,y,name,i):
        # [batch, world, history time], plus a separate diagonal score.
        # The key at the read slot contains half of the PREVIOUS token's key.
        k=h @ W[name+'.k'].T; q=y @ W[name+'.q'].T
        join=torch.cat((torch.nn.functional.pad(k[:,:-1,:64],(0,0,1,0)),k[:,:,64:]),-1)
        last0=join[self.b,self.t,:64][:,None,:]
        last1=y @ W[name+'.k'][64:].T
        pos=W[f'position.{i}'][self.t,:h.size(1)]
        past=q @ join.transpose(1,2) / math.sqrt(128) + pos[:,None,:]
        own=((q[:,:,:64]*last0).sum(-1)+(q[:,:,64:]*last1).sum(-1))/math.sqrt(128)+pos[self.b,self.t,None]
        return torch.cat((past.masked_fill(~self.before[:,None,:],-torch.inf),own[:,:,None]),-1)
    def local_heads(self,x,ys,l):
        h,y=norm(x),norm(ys); sums=[]
        for i in (0,1):
            name=f'layers.{l}.heads.{i}'; a=self.score(h,y,name,i).softmax(-1)
            if l==0:
                self.out['selfweight'+str(i)]=a[:,0,-1]
                self.out['prevweight'+str(i)]=a[self.b,0,self.t-1]
            past=(a[:,:,:-1] @ (h @ W[name+'.v'].T)) @ W[name+'.o'].T
            cur=(a[:,:,-1:] * (y @ W[name+'.v'].T)) @ W[name+'.o'].T
            sums.append((past,cur))
        return sums
    def probs(self,x,ys,keys,special=False):
        h,y=norm(x),norm(ys)
        v=y @ U.T+B; s=self.score(h,y,'pointer',2)
        p=torch.cat((v,s),-1).softmax(-1)
        voc=p[:,:,M]; copied=(p[:,:,len(V):-1]*self.hit[:,None]).sum(-1)
        full=voc+copied; mute=v.softmax(-1)[:,:,M]
        for i,k in enumerate(keys):
            self.out[k]=full[:,i]; self.out[k+'~']=mute[:,i]
        if not special: return
        # At the natural site decompose the pointer and the output side.
        self.out['copy']=copied[:,0]; self.out['vpart']=voc[:,0]
        self.out['pbudget']=p[:,0,len(V):].sum(1)
        self.out['logitM']=v[:,0,M]; self.out['logothers']=torch.cat((v[:,0,:M],v[:,0,M+1:]),-1).logsumexp(-1)
        self.out['vmix']=v[:,0].softmax(-1)
        def adj(d):
            new=voc[:,0]*d.exp()
            return (new+copied[:,0])/(1-voc[:,0]+new)
        self.out['outTable']=adj(y[:,0] @ (UT.mean(0)-UT[M]))
        self.out['outOwn']=adj(y[:,0] @ (UO.mean(0)-UO[M]))
        self.out['outCount']=adj((counts.mean()/counts[M]).log())
        for r in TAGS['月']:
            up=(y[:,0] @ W['output.meaning'][:,r])*(desc[r,M]-off[r])
            self.out['add'+str(r)]=up; self.out['out'+str(r)]=adj(-up)
    def take(self,x,key,full=False):
        self.probs(x,self.current(x)[:,None,:],[key],full)
    def local(self,x,x1,z,withA):
        # x1 is the residual after layer 0 (for all keys); z after layer 1.
        if withA:
            data=worlds(self.cues)
        else: data={'a0as'+c:E[I[c]].expand(len(self.b),-1) for c in '冬歲'}
        keys=list(data); y=torch.stack(list(data.values()),1)
        if withA:
            (p0,s0),(p1,s1)=self.local_heads(x,y,0)
            y=y+(p0+s0+p1+s1)
            # Subtraction at the receiver only. No change to the softmax or earlier tokens.
            cuts={'localA0':p0+s0+p1+s1,'priorA0':p0+p1,'selfA0':s0+s1,
                  'localH0':p0+s0,'localH1':p1+s1,'priorH0':p0,'priorH1':p1,'selfH0':s0,'selfH1':s1}
            keys+=list(cuts); y=torch.cat([y]+[y[:,:1]-v[:,:1] for v in cuts.values()],1)
        y=y+ff(y,0)
        (p0,s0),(p1,s1)=self.local_heads(x1,y,1)
        y=y+(p0+s0+p1+s1)
        act=(norm(y) @ W['layers.1.first'].T).relu(); y=y+act @ W['layers.1.second'].T
        if withA:
            keys+=['n41','n125']; y=torch.cat([y]+[y[:,:1]-act[:,:1,i:i+1]*W['layers.1.second'][:,i] for i in (41,125)],1)
        self.probs(z,y,keys)
    def run(self,main):
        out=self.out; x=E[self.x]
        a,b=heads(x,0); a0=x+(a+b); l0=a0+ff(a0,0)
        c,d=heads(l0,1); a1=l0+(c+d); z=a1+ff(a1,1)
        self.take(z,'base',main); self.take(a1,'m1'); self.take(l0,'L1')
        self.take(l0+ff(l0,1),'a1')
        def lastlayer(r,key):
            p,q=heads(r,1); j=r+(p+q); t=j+ff(j,1); self.take(t,key)
            return j,t
        def both(inp,key):
            p,q=heads(inp,0); j=inp+(p+q); r=j+ff(j,0)
            k,t=lastlayer(r,key); return j,k,t
        j0,k0,z0=both(O[self.x],'table')
        both(T[self.x],'own')
        m0pre,m0z=lastlayer(a0,'m0')
        r=x+ff(x,0); apre,az=lastlayer(r,'a0')
        if not main: return out
        self.local(x,l0,z,True); self.local(x,r,az,False)
        self.take(z-T[self.x],'skipcut'); self.take(z0+T[self.x],'readcut')
        both(base_mean[self.x],'mean')
        prev=O[self.x]; prev[self.b,self.t]=self.current(x); both(prev,'history_notable')
        for key,v in [('h00',x+b),('h01',x+a)]: lastlayer(v+ff(v,0),key)
        for key,v in [('h10',l0+d),('h11',l0+c)]: self.take(v+ff(v,1),key)
        # Four switches T,M0,M1,P. Five switches A0,M0,A1,M1,P.
        # Keys below omit final P bit. A trailing ~ denotes muted pointer.
        def alias(dst,src):
            for suf in ('','~'): out[dst+suf]=out[src+suf]
        alias('N1111','base'); alias('N1110','m1'); alias('N1101','a1'); alias('N1100','L1')
        self.take(k0,'D010'); alias('D011','table')
        jt,_=lastlayer(j0,'D001'); self.take(jt,'D000')
        for pre,stage in [('10',a0),('01',r),('00',x)]:
            key='N'+pre
            self.take(stage,key+'00'); self.take(stage+ff(stage,1),key+'01')
            if pre=='10': pre1=m0pre; alias(key+'11','m0')
            elif pre=='01': pre1=apre; alias(key+'11','a0')
            else: pre1,_=lastlayer(stage,key+'11')
            self.take(pre1,key+'10')
        for mask in ('00','01','10','11'): alias('D1'+mask,'N1'+mask[0]+'1'+mask[1])
        alias('L0','N0011'); alias('bare','N0000')
        for k in ('base','a0','m0','a1','m1','bare'):
            # Vocab-only alternatives at original sites. Used only for score diagnostics.
            if k=='base': continue
            state={'a0':az,'m0':m0z,'a1':l0+ff(l0,1),'m1':a1,'bare':x}[k]
            v=norm(self.current(state)) @ U.T+B
            out[k+'logitM']=v[:,M]; out[k+'logothers']=torch.cat((v[:,:M],v[:,M+1:]),-1).logsumexp(-1)
            if k in ('a0','bare','m1'): out[k+'vmix']=v.softmax(-1)
        return out

def sites(data):
    x=data[:,:-1]; p,t=((x==F)|(x==S)).nonzero().T
    order=t.argsort(stable=True); return p[order],t[order]

def trace(data,main):
    p,t=sites(data); acc={}; chunk=64
    for k in range(0,len(t),chunk):
        u=t[k:k+chunk]; ids=data[p[k:k+chunk],:int(u.max())+1]
        out=Batch(ids,u).run(main)
        for key,val in out.items():
            if key not in acc: acc[key]=torch.empty((len(t),*val.shape[1:]))
            acc[key][k:k+chunk]=val
        if k%(chunk*32)==0: log('main' if main else 'anchor'); log(f'sites {k}/{len(t)}')
    acc['sampled']=(data[p,t+1]==M).double()
    check(all(bool(torch.isfinite(v).all()) for v in acc.values()),'nonfinite')
    return p,t,acc

def verify(data,p,t,a):
    sel=torch.linspace(0,len(t)-1,40).round().long(); u=t[sel]; x=data[p[sel],:80]; rows=torch.arange(len(sel))
    def ref(mod,x=x): return mod.forward(x).exp()[rows,u,M]
    checks={}
    for cut in ('base','table','own','mean','ptr','m0','m1','a0','a1','h00','h01','h10','h11','L0','L1','bare'):
        key={'ptr':'base~','bare':'bare~'}.get(cut,cut)
        checks[cut]=equal(ref(stock(cut)),a[key][sel],cut)
    for c in '冬歲秋春夏年':
        alt=x.clone(); alt[rows,u]=I[c]
        checks[c]=equal(ref(m,alt),a['as'+c][sel],c)
        if c in '冬歲': checks['a0'+c]=equal(ref(stock('a0'),alt),a['a0as'+c][sel],'a0'+c)
    # Unknown token never occurs. Use its *input only* as a carrier for a changed final embedding.
    alt=x.clone(); alt[rows,u]=1
    model=stock()
    for key,vals in worlds(x[rows,u]).items():
        if not torch.equal(vals,vals[0].expand_as(vals)): continue
        model.embed[1]=vals[0]
        checks[key]=equal(ref(model,alt),a[key][sel],key)
    cues=data[p,t]; ix=(cues==F)
    for key,want in [('same',a['base']),('bare~',lookup[cues]),('mix冬冬冬',a['as冬']),('mix秋秋秋',a['as秋']),('base',a['copy']+a['vpart']),('base~',a['vmix'][:,M])]:
        checks['identity'+key]=equal(a[key],want,key)
    for pre,key in [('as','base'),('a0as','a0')]:
        checks[pre]=equal(torch.where(ix,a[pre+'冬'],a[pre+'歲']),a[key],key)
    print('GATE stock edits/cue swaps/no-op endpoints PASS;',len(checks),'comparisons; 40 sites for stock edits, max abs error %.3g'%max(checks.values()))
    print('  '+' '.join(f'{k}:{v:.1e}' for k,v in checks.items()))

print('\nA. D37 exact anchor. Archived free writing (successes/cues; not raw probabilities)')
for cut in ('intact','table','m0','m1','ptr','own'):
    ids=archive(D37,cut,4000,3700001,cut if cut!='intact' else 'base')
    if cut=='intact': old=ids
    for c in '冬歲':
        mask=ids[:,:-1]==I[c]; n=int(mask.sum()); h=int((ids[:,1:][mask]==M).sum())
        print('D37 free',cut,c,f'{h}/{n} = {100*h/n:.2f}%' if n else '0/0', 'LOW N' if n<20 else '')
p,t,a=trace(old,False)
for c,want in {'冬':(303,'36.04','29.50','88.4','-3.7','23.0','-6.3','36.8','18.5'),
               '歲':(2042,'22.76','42.16','68.9','13.6','6.7','-12.0','42.7','-66.0')}.items():
    mask=old[p,t]==I[c]; orig=a['base'][mask].mean()
    vals=(int(mask.sum()),f'{100*orig:.2f}',f'{100*lookup[I[c]]:.2f}')+tuple(f'{100*(1-a[k][mask].mean()/orig):.1f}' for k in ('table','m0','m1','base~','own','a0'))
    print('D37',c,'n / raw / bare / relative losses table M0 M1 pointer own A0:',vals[0],*(v+'%' for v in vals[1:]),'rounded raw %.1f%%'%(100*orig))
    check(vals==want,(vals,want))
print('GATE D37 anchor PASS')
del a,old,ids
print('\nB. Main archive independent of D37')
text=archive(D30,'on',20000,30000001,'base')
p,t,a=trace(text,True); cues=text[p,t]; winter=cues==F; prev=text[p,t-1]
verify(text,p,t,a)
PY_SHOW = {c:int((cues==I[c]).sum()) for c in '冬歲'}
print('D30 main sites:',PY_SHOW)
log('anchor, main traces and local verification complete')

# Equal draws across interventions and cues. Condition on the union of
# poems containing at least one cue in a prediction site, not on counts.
BOOT=2000; SEED=20261225
def resample():
    union,inv=p.unique(return_inverse=True); n=len(union)
    print('poem cluster bootstrap: 95% percentile intervals, seed',SEED,'draws',BOOT,'union poems',n)
    keys=[k for k,v in a.items() if v.ndim==1 and not (k.endswith('~') and not k.startswith(('as','D','N','base','bare','a0as','local','prior','self')))]
    scores=torch.stack([torch.ones(len(p))]+[a[k] for k in keys],1)
    mats=[]
    for c in '冬歲':
        mask=cues==I[c]
        mats.append(torch.zeros(n,len(keys)+1).index_add_(0,inv[mask],scores[mask]))
        print(c,'sites',int(mask.sum()),'poems',len(p[mask].unique()),'sampled 月',int(a['sampled'][mask].sum()))
    g=torch.Generator().manual_seed(SEED)
    sums=torch.cat(mats,1); z=[sums.sum(0,keepdim=True)]
    for i in range(0,BOOT,100):
        draw=torch.randint(0,n,(100,n),generator=g)
        w=torch.zeros(100,n).scatter_add_(1,draw,torch.ones(100,n))
        z.append(w @ sums)
    both=torch.cat(z,0).chunk(2,1)
    return [{k:u[:,i+1]/u[:,0] for i,k in enumerate(keys)} for u in both]

def ci(x): return x[1:].quantile(torch.tensor([0.025,0.975])).tolist()
def lo(x): return ci(x)[0]
def hi(x): return ci(x)[1]
def fmt(x,unit='%',d=2):
    y=x*100 if unit in ('%','pp') else x
    g,h=ci(y); sign='+' if unit!='%' else ''
    return f'{y[0]:{sign}.{d}f}{unit} [{g:{sign}.{d}f}, {h:{sign}.{d}f}]'
def pts(x): return fmt(x,'pp')
def nat(x): return fmt(x,'',3)
def L(r,key): return 1-r[key]/r['base']
def logit(x): return torch.logit(x)
w,s=resample(); gap=w['base']-s['base']; baregap=w['bare~']-s['bare~']; swing=gap-baregap
print('\nC. Raw mean P(月) by fixed site; % loss = 100(1 - cut / stock). pp = absolute probability points. ~ suffix means pointer muted.')
for c,r in zip('冬歲',(w,s)):
    j=I[c]
    print(c,'base',fmt(r['base']),'sampled',fmt(r['sampled']),'bare',fmt(r['bare~']),'bare table-only %.2f%% own-only %.2f%%'%(100*bare(T[j]),100*bare(O[j])))
    print(c,'copied part',fmt(r['copy']),'vocabulary part',fmt(r['vpart']),'copy share',fmt(r['copy']/r['base']),'mean pointer budget',fmt(r['pbudget']))
print('natural 冬 minus 歲',pts(gap),'lookup',pts(baregap),'swing',pts(swing))
cuts='table m0 m1 base~ own a0 a1 L0 L1 h00 h01 h10 h11 mean skipcut readcut cue_notable history_notable cue_noown outTable outOwn outCount'.split()
for key in cuts:
    print(f'cut {key:16}',*(c+' '+fmt(r[key])+' loss '+fmt(L(r,key)) for c,r in zip('冬歲',(w,s))), 'gap',pts(w[key]-s[key]))
print('table loss contrast 冬−歲',pts(L(w,'table')-L(s,'table')))
for key in ('m0','m1','base~'): print('P1 winter table loss minus',key,pts(L(w,'table')-L(w,key)))
p1=lo(gap)>.05 and lo(L(w,'table'))>.75 and all(lo(L(w,'table')-L(w,k))>0 for k in ('m0','m1','base~'))
print('P1 thresholds 5 pp / 75% / 0 pp:',p1)

# Shapley contribution = sum over coalitions / [n * C(n-1, |coalition|)].
def phi(values,names):
    n=len(names); res={}
    for i,name in enumerate(names):
        val=0
        for bits,v in values.items():
            if bits[i]: continue
            turn=bits[:i]+(1,)+bits[i+1:]
            val=val+(values[turn]-v)/(n*math.comb(n-1,sum(bits)))
        res[name]=val
    equal(sum(res.values()),values[(1,)*n]-values[(0,)*n],'Shapley sum')
    return res

print('\nD. Factorials. D37: both attentions intact throughout. Network: full input throughout, from bare lookup.')
for block,names in [('D',('table','M0','M1','P')),('N',('A0','M0','A1','M1','P'))]:
    print('coalitions',block,'switches',*names,'(1 enabled); 冬 歲 gap')
    values={}
    for b in itertools.product((0,1),repeat=len(names)):
        lab=''.join(map(str,b)); key=block+lab[:-1]+('' if b[-1] else '~')
        values[b]=torch.stack((w[key],s[key]))
        print(lab,'%.3f%% %.3f%% %+.3fpp'%(100*w[key][0],100*s[key][0],100*(w[key][0]-s[key][0])))
    startpair=values[(0,)*len(names)]; endpair=values[(1,)*len(names)]
    equal(endpair,torch.stack((w['base'],s['base'])),'full coalition')
    if block=='N': equal(startpair,torch.stack((w['bare~'],s['bare~'])),'bare coalition')
    effects=phi(values,names)
    for name,(f,g) in effects.items():
        print(block,'Shapley',name,'冬',pts(f),'歲',pts(g),'contrast',pts(f-g))
    print(block,'GATE Shapley sum and endpoints PASS')
a0effect=effects['A0'][0]-effects['A0'][1]; noA=w['a0']-s['a0']
print('A0 swing share',fmt(a0effect/swing),'A0 minus half swing',pts(a0effect-swing/2),'no A0 gap',pts(noA))
p2=lo(a0effect-swing/2)>0 and hi(noA)<0
print('P2 thresholds 50% / 0 pp:',p2)

print('\nE. Counterfactual: hold each prior history fixed, replace final cue only.')
for name,pre,end in [('stock','as',''),('no A0','a0as',''),('no pointer','as','~'),('neither','a0as','~')]:
    aa,ab,ba,bb=[r[pre+c+end] for r in (w,s) for c in '冬歲']
    cue=((aa-ab)+(ba-bb))/2; hist=((aa-ba)+(ab-bb))/2
    equal(cue+hist,aa-bb,'history decomposition')
    print(name,'H冬: 冬',fmt(aa),'歲',fmt(ab),'diff',pts(aa-ab),'H歲: 冬',fmt(ba),'歲',fmt(bb),'diff',pts(ba-bb))
    print(name,'gap',pts(aa-bb),'cue',pts(cue),'history',pts(hist),'cue minus history',pts(cue-hist),'interaction',pts(aa-ab-ba+bb))
    if name=='stock':
        p3=lo(aa-ab)>0 and lo(ba-bb)>0 and lo(cue-hist)>0
        print('P3 thresholds 0 pp:',p3,'cue share',fmt(cue/gap))

def mix(key): return (w[key]+s[key])/2
for c in '冬歲春夏秋年': print('same pages',c,'H冬',fmt(w['as'+c]),'H歲',fmt(s['as'+c]),'equal mix',fmt(mix('as'+c)))
for other in '歲秋':
    val={}
    for bits in itertools.product((0,1),repeat=2):
        j,k=[(other,'冬')[i] for i in bits]
        key='as'+j if j==k else 'half'+j+k if other=='歲' else 'mix'+j+j+k
        val[bits]=logit(mix(key))
        print('same histories table/own',j+'/'+k,fmt(mix(key)))
    v=phi(val,('table','own')); g=val[1,1]-val[0,0]
    print('冬−'+other,'equal-weight gap',pts(mix('as冬')-mix('as'+other)),'logit gap',nat(g),'table',nat(v['table']),'own',nat(v['own']),'own − table',nat(v['own']-v['table']))
    if other=='秋':
        p4=lo(mix('as冬')-mix('as秋'))>0 and lo(v['own']-v['table'])>0
        print('P4 thresholds 0 pp / 0 log odds:',p4,'own share',fmt(v['own']/g))
tri={}
for b in itertools.product((0,1),repeat=3):
    name='mix'+''.join('秋冬'[i] for i in b); tri[b]=logit(mix(name))
    print('tags/sound/own',name,fmt(mix(name)))
for key,v in phi(tri,('tags','sound','own')).items(): print('冬−秋 split logit',key,nat(v))

print('\nF. Planned diagnostics. Local input rows unmarked only at the final cue. all = all on-tags; sound = zero sound rows only.')
for c,r in zip('冬歲',(w,s)):
    for mark in TAGS[c]+['all','sound']:
        key='in'+c+str(mark)
        print(c,'in',str(mark),fmt(r[key]),'loss',fmt(L(r,key)),'change on equal histories',pts(mix(key)-mix('as'+c)))
    for mark in TAGS['月']:
        key='out'+str(mark)
        print(c,'out 月',mark,'adds nats',nat(r['add'+str(mark)]),'loss',fmt(L(r,key)))
    for k in ['selfweight0','selfweight1','prevweight0','prevweight1']:
        print(c,k,fmt(r[k]))
for key in ('localA0','priorA0','selfA0','localH0','localH1','priorH0','priorH1','selfH0','selfH1','n41','n125'):
    print('local cut',key,'冬',fmt(w[key]),'歲',fmt(s[key]),'gap',pts(w[key]-s[key]),'gap erased',pts(gap-w[key]+s[key]))
print('For each vocabulary-only cut: mean change INTACT MINUS CUT in 月 score, competing logsumexp, log odds. Raw logits; common shifts cancel in odds.')
for c,r in zip('冬歲',(w,s)):
    for key in ('a0','m0','a1','m1','bare'):
        dm=r['logitM']-r[key+'logitM']; do=r['logothers']-r[key+'logothers']
        print(c,key,'月',nat(dm),'others',nat(do),'net',nat(dm-do))
    for key in ('','a0','m1','bare'):
        avg=a[key+'vmix'][cues==I[c]].mean(0)
        print(c,key or 'stock','top vocab-only',' '.join(f'{disp(i)} {avg[i]*100:.2f}%' for i in avg.argsort(descending=True)[:7]))
print('Subgroups (descriptive): n raw, no A0, no pointer, local H0 cut, local H1 cut, same-history paired 冬−歲, and actual rate')
past=text[p,:80]; seen=torch.arange(80)[None,:]<t[:,None]
noM=~((past==M)&seen).any(1); first=~((past==cues[:,None])&seen).any(1)
noYS=(prev!=S)&(prev!=I['年']); startline=torch.isin(prev,torch.tensor([I[c] for c in '~。\n，？！']))
for c in '冬歲':
    mask=cues==I[c]
    def describe(name,sub):
        z=mask&sub; n=int(z.sum())
        if n==0: return
        def avg(k): return 100*float(a[k][z].mean())
        print(c,name,n,*(f'{avg(k):.2f}%' for k in ('base','a0','base~','localH0','localH1')),f"{avg('as冬')-avg('as歲'):+.2f}pp",f"{avg('sampled'):.2f}%")
    for lab,sub in [('first cue',first),('no earlier 月',noM),('first cue & no 月',first&noM),('not after 歲 or 年',noYS),('after mark',startline),('after nonmark',~startline)]: describe(lab,sub)
    for j in torch.bincount(prev[mask],minlength=len(V)).argsort(descending=True)[:12]: describe('prev='+disp(j),prev==j)

print('\nG. Check rank / prevalence on ALL D30 sites via unmodified stock forward, no selection on successor.')
log('all-site stock check')
raw=torch.empty(len(text),80)
for j in range(0,len(text),64):
    raw[j:j+64]=m.forward(text[j:j+64,:80])[:,:,M].exp()
    if j%4096==0: log('rank scan '+str(j))
err=equal(raw[p,t],a['base'],'stock all main sites')
print('GATE all natural queried sites vs full-page stock PASS; max error %.2e'%err)
read=text[:,:80].reshape(-1); n=torch.bincount(read,minlength=len(V)); written=(text[:,1:]==M)
mass=torch.zeros(len(V)).index_add_(0,read,raw.flatten()); avg=mass/n.clamp_min(1)
print(f'{len(text)} poems / {read.numel()} positions; raw mean {raw.mean()*100:.3f}%; sampled 月 {int(written.sum())}')
for floor in (100,500):
    ix=avg.masked_fill(n<floor,-1).argsort(descending=True)
    print('min',floor,'eligible',int((n>=floor).sum()),'by raw chance:',', '.join(f'{disp(k)} {avg[k]*100:.2f}% ({n[k]})' for k in ix[:10]))
for c in '冬歲秋春夏年':
    k=I[c]; count=int(written[text[:,:80]==k].sum())
    print(c,'read',int(n[k]),f'P {100*avg[k]:.2f}% expected share {mass[k]/mass.sum()*100:.2f}% written {count} share {100*count/written.sum():.2f}%')
print('GATE main fixed-prefix, ranks, crossed identities PASS')
ritual=poem(m,20261225); (R/'poem.txt').write_text(ritual+'\n',encoding='utf8')
print('Ritual stock ~ 0.85 seed 20261225 (⏎ = line break):',ritual.replace('\n','⏎'))
print('weights end sha256',sha(WEIGHT),'unchanged:',sha(WEIGHT)==SHA)
check(sha(WEIGHT)==SHA,'weights end'); check(sha('PREREG.md')==PR,'registration')
print('PREREG.md unchanged',PR)
total=sum([p1,p2,p3,p4]); verdict={0:'REFUTED',4:'SUPPORTED'}.get(total,'PARTIALLY SUPPORTED')
print('ALL GATES PASS. D80 P1',p1,'P2',p2,'P3',p3,'P4',p4,'VERDICT:',verdict,f'{total}/4')
print('runtime %.1fs'%(time.monotonic()-start)); log('done')
