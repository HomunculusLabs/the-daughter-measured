"""D83. From this directory: dispatcher/dpy analyze.py
No args runs both phases (creates pages if missing). The recorded run uses --main, then --focus.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json, time, math, itertools
from pages import (N,FIRST,LEN,TEMP,PAGE,load,t,sample,rms,stamp,digest,write)
from circuit import Net,HEADS,NAMES,shapley
T0=time.monotonic()

def clock(): return f'{time.monotonic()-T0:.1f}s'

def gate(name,d):
    d=float(t.as_tensor(d).abs().max())
    print(f'GATE {name} maxerr={d:.3g}')
    assert d<1e-9, name

def bootstrap(n,salt=0):
    g=t.Generator().manual_seed(20261225+salt)
    ix=t.randint(0,n,(2000,n),generator=g)
    return t.zeros(ix.shape).scatter_add_(1,ix,t.ones(ix.shape))

def ci(w,x,den=None):
    if den is None: den=t.ones_like(x)
    vals=(w@x.double())/(w@den.double())
    lo,hi=t.quantile(vals,t.tensor([.025,.975]))
    return f'{x.sum()/den.sum():.6f} [{lo:.6f}, {hi:.6f}]'

def show(ch): return ch.replace('\n','⏎').replace(' ','␣')

def load_pages(m,confirm):
    if not PAGE.exists(): write(m)
    txt=[json.loads(s) for s in PAGE.read_text().split('\n') if s]
    print('D83 source stock ~',N,'seeds',FIRST,FIRST+N-1,'length',LEN,'temp',TEMP,'sha256 jsonl',digest(PAGE))
    if confirm:
        for n in (0,N//2,N-1):
            assert m.generate('~',LEN,temperature=TEMP,seed=FIRST+n)==txt[n]
            print('GATE stock.generate PASS',FIRST+n)
    data=t.tensor([m.encode(s) for s in txt])
    assert data.shape==(N,LEN+1) and (data[:,0]==0).all() and not (data==1).any()
    return data

def reference(net,ids):
    c={}; p=net.m.forward(ids,c).exp()
    cp=t.zeros_like(p).scatter_add_(2,ids[:,None,:].expand(-1,ids.shape[1],-1),c['copy'])
    v=p-cp
    return p,cp,v,v/v.sum(-1,keepdim=True)

def checks(net,data):
    m=net.m; V=net.v; A=net.A; U=net.N
    assert V==384 and m.id['＊']==1 and m.id['~']==0 and net.d==128
    count=(net.bias-net.bias.min()).exp().round()-1
    assert int(count.sum())==57330 and int(count[0])==1689
    print('Technical stop before scoring: float64 quotient then log then fp32 maxerr=%.3g; following D17 X1 instead'%float((((count+1)/(count+1).mean()).log().float().double()-net.bias).abs().max()))
    ratio=(count+1).float()/(count+1).mean().float()
    gate('D17 X1 census fp32 quotient reconstruction',ratio.double().log().float().double()-net.bias)
    print('D17 count+1 census total',int(count.sum()),'vocabulary',V,'positions',len(net.w['bias']))
    for c in '愛你我疼~也。':
        j=m.id[c]; print(f'{c} training count {int(count[j])} bias {net.bias[j]:.6f} prior {net.bias.softmax(0)[j]:.6f}')
    poster='~花兒明年我唱千年，愛你。愛你。愛'
    x=t.tensor([m.encode(poster)])
    assert not (x==1).any()
    p,cp,v,f=reference(net,x)
    parts=[z[0,-1,U].item() for z in (v,cp,p,f)]
    print('D30 poster vocab,copy,total,floor',poster,*(f'{z:.6f}' for z in parts))
    assert all(abs(a-b)<.0002 for a,b in zip(parts,[.2620,.5443,.8063,.6089]))
    ids=data[:5,:-2]
    x,y,pos,*_=net.streams(ids)
    p0,p1=net.read(ids,x,y,pos,A)
    err=[]
    def test(b,r,z):
        for nm,k in zip(('on','cp','v','f'),reference(net,r)):
            a=b[nm] if z is None else b[nm][:,z]
            q=k if z is None else k[:,-1]
            err.append((a-q).abs().max())
    test(p0,ids,None)
    for j in (0,1,2,7,19,39,58,78):
        test(p1,t.nn.functional.pad(ids[:,:j+1],(0,1),value=A),j)
    gate('two-stream full vectors vs stock.forward & copy cache incl literal p+愛 (5 pages, 8 lengths)',t.stack(err))
    print('checks complete',clock())

def legs(net,data):
    A,U=net.A,net.N; m=net.m
    ids=data[:,:-2]; natural=(data[:,1:-1]==A); obs=natural&(data[:,2:]==U)
    w=bootstrap(N); counts=natural.sum(1).double()
    print('poems',N,'available starts',ids.numel(),'natural 愛',int(counts.sum()),'actual 愛你',int(obs.sum()),'per poem',ci(w,obs.sum(1)))
    print('boot 95% by poem, 2000 draws; seed halves',N//2)
    # Keep target probabilities, exact natural-start ledger and raw displacement totals only.
    res={}; raw={}; ledger=[]; lerr=0.; mass=t.zeros(2,2,net.v); lost=t.zeros_like(mass); srcs=t.zeros(2,net.v)
    full0=[]; full1=[]
    step=32
    for k in range(0,N,step):
        sl=slice(k,k+step); xx=ids[sl]; mask=natural[sl]
        x,y,pos,d0,d1=net.streams(xx,keep=True)
        b0,b1=net.read(xx,x,y,pos,A)
        for h,(state,d,c1,c2,b) in enumerate(((x,d0,A,net.P,b0),(y,d1,U,net.W,b1))):
            old=state[mask]; comp={name:val[mask] for name,val in d.items()}
            mat,bi=net.decompose(old,comp,c1,c2)
            if len(mat):
                lerr=max(lerr,float((mat.sum((-1,-2))+bi-(b['f'][mask][:,c1]/b['f'][mask][:,c2]).log()).abs().max()))
            if len(ledger)<=h: ledger.append(t.zeros(mat.shape[1:]))
            ledger[h]+=mat.sum(0)
            for nm in ('f','v','cp','on','gate'):
                a=b[nm] if nm=='gate' else b[nm][:,:,c1]
                raw.setdefault((h,nm),[]).append(a.clone())
            for nm in ('on','f'):
                raw.setdefault((h,'s'+nm),[]).append(sample(b[nm])[:,:,c1].clone())
            # classify by whether the first leg could copy 愛. Leg 2 weighted by p_on(愛).
            has=xx.eq(A).cumsum(1)>0
            for flag,where in enumerate((~has,has)):
                mult=where.double() if h==0 else where.double()*b0['on'][:,:,A]
                mass[h,flag]+=mult.flatten()@b['cp'].view(-1,net.v)
                lost[h,flag]+=(mult*b['gate']).flatten()@b['f'].view(-1,net.v)
            if h==0:
                # destination of copies when love was already written: which prior cues supply its mass?
                cp=b['src']*xx.eq(A)[:,None,:]
                prev=t.nn.functional.pad(xx[:,:-1],(1,0),value=0)
                srcs[0].scatter_add_(0,prev.flatten(),cp.sum(1).flatten())
                srcs[1].scatter_add_(0,xx.flatten(),cp.sum(2).flatten())
        full0.append(x); full1.append(y)
    gate('exact logit ledgers',lerr)
    raw={key:t.cat(v) for key,v in raw.items()}
    def rank(z):
        q=z.argsort(descending=True)[:8]
        return ' '.join(f'{show(m.vocab[i])}:{z[i]:.5f}' for i in q)
    for j,(c1,c2) in enumerate(((A,net.P),(U,net.W))):
        M=ledger[j]/counts.sum(); b=net.bias[c1]-net.bias[c2]
        print(f'Raw logit ledger (nats) natural 愛, leg {j+1}: {m.vocab[c1]} minus {m.vocab[c2]}, columns O.tags O.sounds O.word sum; fixed RMS')
        for name,row in zip(NAMES,M): print(name,*(f'{v:+.6f}' for v in row),f'{row.sum():+.6f}')
        print('sum',*(f'{v:+.6f}' for v in M.sum(0)),f'{M.sum():+.6f}',f'bias={b:+.6f}',f'total={M.sum()+b:+.6f}')
    xt=t.cat(full0); yt=t.cat(full1)
    print('raw copy paths: source sums per stock page, not sampler')
    for first,second in itertools.product(('v','cp'),repeat=2):
        print(first,second,ci(w,(raw[0,first]*raw[1,second]).sum(1)))
    gate('path sum',sum(raw[0,f]*raw[1,s] for f,s in itertools.product(('v','cp'),repeat=2))-raw[0,'on']*raw[1,'on'])
    print('raw displacement per poem: copy mass, distribution removed, net gain sorted by token; leg 2 weighted by raw pointer-on p(愛)')
    for h,q in enumerate((A,U)):
        for bflag,which in enumerate(('no_prior_愛','prior_愛')):
            v=mass[h,bflag]/N; l=lost[h,bflag]/N
            print('leg',h+1,which,f'total={v.sum():.6f} targetCopied={v[q]:.6f} targetLost={l[q]:.6f} net={v[q]-l[q]:+.6f}')
            print(' copied',rank(v)); print(' displaced',rank(l)); print(' net+',rank(v-l))
    print('first-leg 愛 copies: previous cue at copy site',rank(srcs[0]/srcs[0].sum()),'current cue',rank(srcs[1]/srcs[1].sum()))
    print('D30 natural b at all 愛 with room: vocabulary,copy,on,floor,sampler_on,sampler_off')
    print(' '.join(f'{raw[1,k][natural].mean():.6f}' for k in ['v','cp','on','f','son','sf']))
    print('raw 你 copy fraction',f"{raw[1,'cp'][natural].sum()/raw[1,'on'][natural].sum():.6f}")
    seen=ids.eq(A).cumsum(1)>0
    for pfx,label in (('','raw'),('s','sampler')):
        a,b=(raw[i,pfx+'on'] for i in (0,1)); a0,b0=(raw[i,pfx+'f'] for i in (0,1))
        print(label,'toggle: pointer status LEG1,LEG2; starts; P(你|start) ratio; pair rate [95%]')
        for ha,hb in itertools.product((1,0),repeat=2):
            aa=a if ha else a0; bb=b if hb else b0; pair=aa*bb
            print(ha,hb,f'{aa.sum()/N:.6f} {pair.sum()/aa.sum():.6f}',ci(w,pair.sum(1)))
        d1=(a0-a)*(b0+b)/2; d2=(b0-b)*(a+a0)/2; total=a0*b0-a*b
        gate(label+' toggle sum',d1+d2-total)
        print('off-minus-on',ci(w,total.sum(1)),'first',ci(w,d1.sum(1)),'second',ci(w,d2.sum(1)), 'share1',ci(w,d1.sum(1),total.sum(1)))
        print('no-prior contribution / first',ci(w,(d1*~seen).sum(1),d1.sum(1)))
        print('strata | starts considered | on_a off_a on_pair off_pair first_gain second_gain, per page')
        rest=t.ones_like(seen)
        for cue in '我也。~你愛': rest &= ids!=m.id[cue]
        for nm,which in [('no_prior_愛',~seen),('prior_愛',seen)]+[(c,ids==m.id[c]) for c in '我也。~你愛']+[('other_cues',rest)]:
            print(nm,int(which.sum()),*(f'{z[which].sum()/N:.6f}' for z in [a,a0,a*b,a0*b0,d1,d2]))
        if pfx: e_values=t.stack([total.sum(1),d1.sum(1),d2.sum(1),(d1*~seen).sum(1)])
    print('cue means: Nnatural, raw p(愛) all prefixes on,off; b raw floor natural,forced')
    for c in '我也。~你愛的還':
        mask=ids==m.id[c]
        print(c,int((natural&mask).sum()),*(f'{x[mask].mean():.6f}' for x in (raw[0,'on'],raw[0,'f'])),f"{raw[1,'f'][natural&mask].mean():.6f} {raw[1,'f'][mask].mean():.6f}")
    # Direct lookup + zero-shot baseline
    lookup=net.logits(m.embed).softmax(-1)
    bare=lookup[A,U]; order=int((lookup[:,U]>=bare).sum())
    print('A. bare 愛→你 floor',f'{bare:.6f}','rank by cue',order,'of',net.v,'top cues',rank(lookup[:,U]),'top followers',rank(lookup[A]))
    print('A. control number with raw P(你)>=0.50',int((lookup[:,U]>=.50).sum()),'number >=0.80 of natural floor',int((lookup[:,U]>=.80*raw[1,'f'][natural].mean()).sum()))
    print('A. mean natural floor',ci(w,(raw[1,'f']*natural).sum(1),counts),'bare/full',ci(w,counts*bare,(raw[1,'f']*natural).sum(1)))
    print('A. count-only prior 愛 你 expected pairs per page raw and sampler')
    for p in [net.bias.softmax(-1),sample(net.bias.softmax(-1))]: print(*(f'{z:.6f}' for z in [p[A],p[U],p[A]*p[U]*ids.shape[1]]))
    # Vocabulary branch interventions; pointer always off to avoid mistaking reallocation for preference.
    def register(key,aa,bb):
        vals=t.stack([aa.sum(1),(aa*bb).sum(1),(bb*natural).sum(1),(aa*natural).sum(1)])
        res[key]=vals
        a,pair,hit,init=vals.sum(1)
        print(f'{key:20s} {a/N:.6f} {pair/N:.6f} {pair/a:.6f} {hit/counts.sum():.6f} {init/counts.sum():.6f}',clock())
    print('Raw floor knockout | sum a/page | sum ab/page | weighted b | b at natural 愛 | a at natural starts (selection!) | elapsed')
    register('intact',raw[0,'f'],raw[1,'f'])
    register('lookup',lookup[ids,A],bare.expand_as(ids))
    def intervention(key,ei=None,out=None,bias=None,off=(),target=False):
        aa=[]; bb=[]
        for k in range(0,N,step):
            sl=slice(k,k+step)
            if ei is not None or off: x,y,*_=net.streams(ids[sl],ei,off)
            else: x,y=xt[sl],yt[sl]
            for state,c,dest in ((x,A,aa),(y,U,bb)):
                if target:
                    u=net.m.unembed.clone(); b=net.bias.clone()
                    if out is not None: u[c]=out[c]
                    if bias is not None: b[c]=bias[c]
                else: u,b=out,bias
                dest.append(net.logits(state,u,b).softmax(-1)[:,:,c].clone())
        register(key,t.cat(aa),t.cat(bb))
    zero=t.zeros_like(net.bias)
    intervention('no-count',bias=zero)
    intervention('no-card',ei=net.oi,out=net.oo)
    intervention('no-own',ei=net.ei,out=net.eo)
    print('C. bootstrap margin over runners, positive favors prediction')
    for i,key in [(0,'no-count'),(2,'no-card')]:
        for other in ('no-count','no-card','no-own'):
            if key!=other: print(key,'vs',other,ci(w,res[other][i]-res[key][i],None if i==0 else counts))
    for cut,nm in [(slice(None),'whole'),(slice(None,N//2),'early'),(slice(N//2,None),'late')]:
        f_nat=res['intact'][2,cut].sum()/counts[cut].sum()
        v=[res[key][:,cut].sum(1) for key in ('no-count','no-card','no-own')]
        o1,o2=[int(t.stack(v)[:,h].argmin()) for h in (0,2)]
        gap,g1,g2,before=e_values[:,cut].sum(1)
        okA=bool(bare>=.5 and bare>=.80*f_nat and order/net.v<=.05)
        okC=bool(o1==0 and o2==1 and v[0][0]<min(v[1][0],v[2][0]) and v[1][2]<min(v[0][2],v[2][2]))
        okE=bool(gap>0 and g1>gap/2 and before>g1/2)
        print(f'VOTES {nm} A={int(okA)} C={int(okC)} E={int(okE)} | bare/full={bare/f_nat:.6f} Cwinners={o1},{o2} off_gain={gap/len(counts[cut]):.6f} share1={g1/gap:.6f} before/1={before/g1:.6f}')
    # Input and output separation
    for nm,table in [('card',net.oo),('own',net.eo)]:
        intervention('no-'+nm+'-outputs',out=table)
        intervention('no-'+nm+'-target',out=table,target=True)
    intervention('no-count-target',bias=zero,target=True)
    for nm,table in [('card',net.oi),('own',net.ei)]: intervention('no-'+nm+'-inputs',ei=table)
    for l in range(2):
        intervention(f'no-L{l}',off=[s for s in NAMES if s.startswith(f'L{l}')])
    intervention('no-heads',off=HEADS)
    intervention('no-MLPs',off=['L0MLP','L1MLP'])
    for h in NAMES[2:]: intervention('no-'+h,off=[h])
    print('END MAIN',clock())

class Mirror:
    def __init__(self,path): self.out=Path(path).open('w',encoding='utf8',buffering=1)
    def write(self,msg): self.out.write(msg); return sys.__stdout__.write(msg)
    def flush(self): self.out.flush(); sys.__stdout__.flush()

def run():
    sys.__stdout__.reconfigure(line_buffering=True)
    main='--focus' not in sys.argv; focus='--main' not in sys.argv
    sys.stdout=Mirror('main.log' if main and not focus else ('focus.log' if not main else 'output.txt'))
    stamp('D83 start')
    m=load(threads=1); net=Net(m)
    print('D83 references D06 D17 D26 D30 D37 D39; CPU',t.get_num_threads(),'thread nice 15 campaign; dtype',m.embed.dtype)
    assert t.get_num_threads()==1 and m.embed.device.type=='cpu'
    data=load_pages(m,main)
    if main:
        checks(net,data); legs(net,data)
    if focus:
        import focus83
        focus83.run(net,data,bootstrap,ci,gate,clock)
        ritual=m.generate('~',80,temperature=TEMP,seed=20261225)
        Path('poem.txt').write_text(ritual+'\n')
        print('Ritual 20261225 stock ~ 80 temp 0.85:',json.dumps(ritual,ensure_ascii=False))
    stamp('D83 end'); print('GATES PASS',clock()); sys.stdout.flush()
    if focus and not main:
        src=Path('main.log').read_text(); out=Path('focus.log').read_text()
        assert 'END MAIN' in src and 'GATES PASS' in src and digest(PAGE) in src
        Path('output.txt').write_text(src+'\n'+out)
    # Keep optional post hoc diagnostics in the same slot; the two registered logs
    # are already on disk before entering this block. extras.py can also run alone.
    if focus and '--registered-only' not in sys.argv:
        import extras
        text=Path('output.txt').read_text()
        sys.stdout=Mirror('extras.log')
        stamp('D83 synthesis start'); print('Run',Path.cwd().name,'D83 | daughter-eim1 | D06 D17 D26 D30 D37 D39 | layers L0 L1')
        extras.verdict(text); extras.direct(net)
        if '--light' not in sys.argv: extras.rescue(net,data,text)
        stamp('D83 synthesis end'); print('END D83 checks PASS'); sys.stdout.flush()
        Path('output.txt').write_text(text+'\n=== D83 synthesis ===\n'+Path('extras.log').read_text())

if __name__=='__main__': run()
