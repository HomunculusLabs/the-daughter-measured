"""D106-v. Independent same-engine verifier. dpy analyze.py, inside this run only.
No D106 code imports. The separate replay.py only established provenance.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import copy, re, hashlib, json, math, types, itertools, contextlib
HERE=Path(__file__).resolve().parent
assert HERE==Path.cwd() and HERE.name=='20261227-burn-D106-v'
sys.path.insert(0,str(HERE.parents[1]))
from tools.common import load, WDIR
from daughter import Daughter
import torch as t
S=HERE.with_name('20261227-burn-D106')
R=HERE/'replay'
P=HERE.with_name('20261225-burn-D101')
WT=Path(WDIR)/'model.safetensors'
source=(S/'output.txt').read_text().splitlines()
N='一兩三四'; C='春秋冬夏風雨雪夢'; M='個朵盞滴輪片句'; U='沒新喊蝶訴然走'
A=M+'杯雙'; B=U+'醉終'; Y='人花燈淚月葉話酒手'; keys=[x+y for x,y in zip(A,Y)]
EX='二七十百千萬'; Q='每幾'; F='這那'
T=.85; DF=t.float64
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
fmt=lambda x:f'{float(x):+.6f}'
vals=lambda v:' '.join(map(fmt,v))

def manifest():
    return {str(p.relative_to(HERE) if p.is_relative_to(HERE) else p): sha(p) for p in (WT,HERE/'PREREG.md',HERE/'analyze.py',HERE/'replay.py',HERE.parents[1]/'tools/common.py',Path(WDIR).parents[1]/'daughter.py',Path(WDIR)/'config.json',P/'analyze.py',P/'output.txt',P.with_name(P.name+'-v')/'output.txt',P.with_name(P.name+'-v')/'brief.md',*sorted(S.glob('*'))) if p.is_file()}

# Pair each numeric token with a line about that specific variable, not just any
# line with a matching substring. Token order follows the text within each line.
token=re.compile(r'[+-]?\d+(?:\.\d+)?(?:e-?\d+)?(?:/\d+)?%?')
receipts={
 'brief.md': {2:[1],4:[1],8:[227],10:[20,16,91,91,92],12:[4,5],16:[80,80,80],17:[80,80,80],
 19:[84,19,84,84,80,20,121],21:[26,64,80,137,137,137],23:[120,97,5,131,133,131,131,86],
 25:[5,4,117,118,108,107],31:[151,151],32:[155,155],33:[156,156],34:[154,154],35:[145,145],
 37:[4,5,177,180,177],39:[1,18,95,221,221],47:[5]},
 'index_line.txt':{1:[1,227,20,5,4,80,80,80,26,151,155]},
 'followups.json':{1:[1,4,177,177,4,5,5]}}

def inventory():
    print('D106-v | 2026-12-27 | original manuscript and artifacts')
    start=manifest()
    for p,d in start.items(): print('SHA256',d,p)
    assert sha(WT)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert sha(HERE/'PREREG.md')=='9faa1696c12de5b6a0a0739e75cff9f44fe847988038003986d4cce15aa1e1a7'
    for filename in ('analyze.py','PREREG.md','output.txt','leads.jsonl','poem.txt'):
        assert (R/filename).read_bytes()==(S/filename).read_bytes()
        print('Exact separate source replay: matches',filename)
    assert sha(S/'output.txt')=='7fa423ff88ead3e45b14511b73596b4c8f9bede4791fe09da84de2dafb0853cd'
    assert (S/'PREREG.md').stat().st_mtime_ns < (S/'analyze.py').stat().st_mtime_ns < (S/'leads.jsonl').stat().st_mtime_ns < (S/'output.txt').stat().st_mtime_ns < (S/'brief.md').stat().st_mtime_ns
    for i in [2,225]:
        for p in [WT,S/'PREREG.md',S/'analyze.py']: assert sha(p) in source[i-1]
    for p,i in [('leads.jsonl',20),('poem.txt',224)]: assert sha(S/p) in source[i-1]
    assert source[-2]=='ALL INTEGRITY GATES PASS'
    print('Registration predates analysis script, leads, output and brief by mtime; digests match. Replay confirms reported spot-check maximum:')
    print(source[220]); print(source[-1]); tally=0
    for doc,link in receipts.items():
        lines=(S/doc).read_text().splitlines()
        if doc=='brief.md':
            assert lines[:3]==['---','tags: [daughter-eim1, brief, runner-astra]','---']
            assert [s for s in lines if s.startswith('## ')]==['## Verified','## What it means','## Open questions']
        elif doc=='index_line.txt': assert len(lines)==1
        else:
            jobs=json.loads((S/doc).read_text()); assert len(jobs)==1 and set(jobs[0])=={'title','goal'} and all(isinstance(x,str) and x.strip() for x in jobs[0].values())
        k=0
        for line,text in enumerate(lines,1):
            words=token.findall(text)
            where=link.get(line,[])
            assert len(words)==len(where),(doc,line,words,where)
            for w,n in zip(words,where): assert w in source[n-1],(doc,line,w,n,source[n-1])
            if words: print(doc,'L'+str(line), ' '.join(f'{w}@{n}' for w,n in zip(words,where)))
            k+=len(words)
        print('Mapped numeric occurrences',doc,k); tally+=k
    print('Numeric occurrences linked to D106/output.txt lines:',tally,'missing=0')
    return start

# Independent evaluator: use stock forward. Override input lookup at the
# specified position(s), set every pointer logit to -inf before softmax,
# and record pre-normalization states via a private function namespace.
class Lookup:
    def __init__(self,changes): self.changes=changes
    def __getitem__(self,ids):
        x=m.embed[ids]
        for offset,table in self.changes.items(): x[:,offset,:]=table[ids[:,offset]]
        return x

def ids(text):
    ix=[m.id[ch] for ch in text]; assert 1 not in ix
    return ix

def build(side,changes):
    d=desc.clone()
    for chars,r,value in changes: d[r,ids(chars)]=value
    return (m.W[side+'.word'] + m.W[side+'.meaning'] @ d).T.contiguous()

def measure(lp):
    q=lp/T
    q[:,1]=-t.inf
    return q.log_softmax(-1)

def forward(x,edits,readout,depth=2,trace=False):
    s=copy.copy(m); s.embed=Lookup(edits); s.unembed=readout; s.c=dict(m.c,layers=depth)
    s._scores=lambda h,name,i: h.new_full((*h.shape[:2],h.shape[1]),-t.inf) if name=='pointer' else m._scores(h,name,i)
    if not trace: return measure(s.forward(x)[:,-1])
    record=[]
    norm=Daughter.forward.__globals__['rms_norm']
    def tap(v):
        record.append(v[:,-1].clone()); return norm(v)
    raw=Daughter.forward
    f=types.FunctionType(raw.__code__,dict(raw.__globals__,rms_norm=tap),argdefs=raw.__defaults__)
    lp=f(s,x)[:,-1]; assert len(record)==2*depth+1
    return measure(lp),t.stack(record,1)

def model_setup():
    global m,desc,off,on,inp58,plus58,inp59,out59
    m=load(threads=1); desc=m.W['descriptors']; on=desc[:96]>.3
    off=t.tensor([r[r<=.3].mean() for r in desc[:96]],dtype=DF)
    assert t.get_num_threads()==1 and desc.device.type=='cpu' and desc.dtype==DF
    assert m.vocab[1]=='＊' and len(m.vocab)==384 and m.W['bias'].unique(dim=0).shape[0]==1
    assert len(set(A+B+Y))==27 and not set(A+B+Y)&set(N+C+EX+F+Q)
    print('Stock CPU threads=1 float64 T=0.85; constant bias; ＊ masked. Active tag check:')
    for r,yes,no in [(58,N+EX+Q+'雙',C+F+B),(59,M+'月人','杯雙'+B)]:
        assert on[r,ids(yes)].all() and not on[r,ids(no)].any()
        members=''.join(ch for i,ch in enumerate(m.vocab) if on[r,i]); print('row',r,members,'off',off[r].item())
        assert members in source[r-55]
    inp58=build('input',[(N+EX+Q,58,off[58])]); plus58=build('input',[(C,58,desc[58,ids(N)].mean())])
    inp59=build('input',[(M,59,off[59])]); out59=build('output',[(M,59,off[59])])
    assert t.equal(out59[ids(Y+'杯雙'+B)],m.unembed[ids(Y+'杯雙'+B)]) and t.equal(inp59[ids('杯雙')],m.embed[ids('杯雙')])
    census=(m.W['bias'][0].softmax(-1)*57714).round().long()-1
    assert int(census.sum())==57330
    for i,(a,b) in enumerate(zip(A,B)):
        j,k=ids(a+b); left=on[:,j].nonzero().view(-1).tolist(); right=on[:,k].nonzero().view(-1).tolist()
        assert len(left)==len(right)
        line=f'{a} {int(census[j])} {left} {b} {int(census[k])} {right}'
        assert source[6+i].startswith(line+' foil_cut'); print('match:',line)

def anchor():
    old='~ ~我有 ~你有 ~還有 ~只見 ~看見 ~給你 ~留下'.split()
    def mass(starters,cut):
        s=copy.copy(m); s.embed=Lookup({-1:inp58} if cut else {})
        probs=[]
        for l,u in itertools.product(old,starters):
            lp=s.forward(t.tensor([ids(l+u)]))[:,-1]
            probs.append(measure(lp).exp()[0,ids(A)].sum().item())
        return math.fsum(probs)/len(probs)
    base,abl,ctrl=mass(N,False),mass(N,True),mass(C,False); x=(base-abl)/(base-ctrl)
    print(f'D101-v, 8 leads, copy on, all 9: before={base:.7f} after={abl:.7f} control={ctrl:.7f} removed={x:.6f}')
    assert abs(x-.676364)<.000002 and f'{x:.6f}' in source[17]
    for folder in [P,P.with_name(P.name+'-v')]: assert f'{x:.6f}' in (folder/'output.txt').read_text()

def corpus():
    global leads,clean,boot
    rows=[json.loads(s) for s in (S/'leads.jsonl').read_text().splitlines()]
    leads=[]
    for i,seed in enumerate(range(106270001,106270161)):
        n=(8,12,16,20)[i%4]
        s=m.generate('~',n,temperature=T,seed=seed)
        assert rows[i]=={'seed':seed,'lead':s} and len(s)==n+1 and 1 not in m.encode(s)
        leads.append(s)
    assert len(set(leads))==len(rows)==160
    clean=t.tensor([not set(s).intersection(A+B) for s in leads]); assert int(clean.sum())==141
    poem=m.generate('~',80,temperature=T,seed=20261227)
    assert poem==(S/'poem.txt').read_text()
    print('160/160 unique stock leads replayed, seeds 106270001..106270160, 8/12/16/20 draws, no tested counters or foils:',int(clean.sum()),'; poem 20261227 exact match')
    # Reproduce the registered torch stream, but aggregate using count weights.
    g=t.Generator().manual_seed(10627)
    ix=t.randint(0,40,(3000,160),generator=g)*4+t.arange(160)%4
    assert all((ix[:,i::4]%4==i).all() for i in range(4))
    boot=t.zeros(ix.shape,dtype=DF).scatter_add_(1,ix,t.full(ix.shape,1/160,dtype=DF))
    print('Bootstraps: 3000 paired within lengths, seed 10627, central 95%')

def ci(v):
    q=t.quantile(boot@v,t.tensor([.025,.975],dtype=DF)); return f'{fmt(v.mean())} [{fmt(q[0])}, {fmt(q[1])}]'

def chk(line,*parts):
    text=source[line-1]
    for item in parts: assert item in text,(line,text,item)

def effects(g):
    # Last contrast is calculated as a difference of output ablations, not
    # a difference of quantity effects. Order is 11, 01, 10, 00.
    a,b,c,d=g
    return a-b,c-d,(a-c)-(b-d)

def pair(q,targets=M,others=U):
    return (q[...,ids(targets)]-q[...,ids(others)]).mean(-1)

def pooled(q):
    x=q[...,ids(M)].exp().sum(-1)
    return x.log()-t.log1p(-x)

def group(q,fn):
    # q = list of pairs (numeric batch, matched comparison batch)
    return t.stack([fn(a).mean(1)-fn(b).mean(1) for a,b in q])

def collect(suffixes,edits,readout,depth,trace=False,stock_check=False,nouns=False):
    # One suffix at a time within each stratum: no reuse of D106's flattening.
    count=len(suffixes)
    dest=t.empty((160,count,9 if nouns else len(m.vocab)),dtype=DF)
    rec=t.empty((160,count,2*depth+1,128),dtype=DF) if trace else None
    error=unseen=0.; pairs=0
    for start in range(4):
        for j,suf in enumerate(suffixes):
            x=t.tensor([ids(p+suf) for p in leads[start::4]])
            v=forward(x,edits,readout,depth,trace)
            if trace: v,rec[start::4,j]=v
            dest[start::4,j]=v[:,ids(Y)] if nouns else v
            if stock_check:
                cache={}; lp=m.forward(x,cache)[:,-1]
                cp=t.zeros_like(lp).scatter_add_(1,x,cache['copy'][:,-1])
                pure=measure((lp.exp()-cp).log())
                error=max(error,float((pure.exp()-v.exp()).abs().max()))
                for c,d in zip(ids(M),ids(U)):
                    ok=((x!=c)&(x!=d)).all(1); pairs+=int(ok.sum())
                    delta=(lp[ok,c]-lp[ok,d])/T-(v[ok,c]-v[ok,d])
                    unseen=max(unseen,float(delta.abs().max()))
    if stock_check:
        print('Full uncopied vs stock-minus-copy, prompts',160*count,'max probability error',error,'unseen odds checks',pairs,'max log error',unseen)
        assert max(error,unseen)<1e-9
    return (dest,rec) if trace else dest

def slot():
    bydepth=[]
    for depth,ref in [(0,26),(1,64),(2,80)]:
        batches=[]; records=[]
        for readout in (m.unembed,out59):
            comp=collect(C,{},readout,depth)
            for edit in ({},{-1:inp58}):
                if readout is m.unembed and depth==2:
                    num,rec=collect(N,edit,readout,depth,trace=True,stock_check=not edit); records.append(rec)
                else: num=collect(N,edit,readout,depth)
                batches.append((num,comp))
        g=group(batches,pair); j,k,i=effects(g); bydepth.append((j,i))
        summary=vals(g.mean(-1)); out=vals([j.mean(),k.mean(),i.mean(),i.mean()/j.mean()])
        print('Layer count',depth,'G11 G01 G10 G00',summary,'J K I I/J',out)
        chk(ref,summary,'J='+fmt(j.mean()),'K='+fmt(k.mean()),'I='+fmt(i.mean()),f'I/J={float(i.mean()/j.mean()):.6f}')
        group_i=effects(group(batches,pooled))[2]
        print('M/(rest) I',fmt(group_i.mean())); chk(ref+ (6 if depth==2 else 2),'I='+fmt(group_i.mean()))
    for name,v,line in [('G11',g[0],81),('J',j,82),('K',k,83),('I',i,84),('I-J/2',i-j/2,126),('I_full-I_bare',i-bydepth[0][1],139),('J_full-J_bare',j-bydepth[0][0],139)]:
        print('95%',name,ci(v)); chk(line,ci(v))
    print('Clean leads I',fmt(i[clean].mean())); chk(121,'I='+fmt(i[clean].mean()))
    for idx in range(4): chk(122+idx,'I='+fmt(i[idx::4].mean()))
    for (num,control),line in zip(batches,range(91,95)):
        row=vals([pair(q).mean() for q in (num,control)]+[q[...,ids(s)].exp().sum(-1).mean() for s in (M,A) for q in (num,control)])
        print('Full',source[line-1][:2],'log odds M/U, mass M, mass nine (N C)',row); chk(line,row)
    def nine_mass(q): return q[...,ids(A)].exp().sum(-1).mean()
    a,b=map(nine_mass,batches[0]); c=nine_mass(batches[1][0]); fraction=(a-c)/(a-b)
    chk(95,fmt(fraction));print('Fresh nine excess removed:',fmt(fraction))
    p0,pC=batches[0]; p1=batches[1][0]
    # Sign tests: each numeral, and paired effects including 杯 and 雙.
    gs=pair(p0).mean(0)-pair(pC).mean(); js=(pair(p0)-pair(p1)).mean(0)
    for u,ch in enumerate(N):
        print(ch,'G J',vals([gs[u],js[u]])); chk(101+u,fmt(gs[u]),fmt(js[u]))
    pos=0
    for at,(a,b) in enumerate(zip(A,B)):
        grid=group(batches,lambda v:pair(v,a,b)); jc,kc,ic=effects(grid)
        if a in M: pos+=int(jc.mean()>0)
        else:
            assert ic.abs().max()<1e-10
            print('Untagged',a,'max |I|',float(ic.abs().max()),'display signed roundoff as positive zero')
        row=vals([grid[0].mean(),jc.mean(),kc.mean(),ic.mean() if a in M else 0.,*(p0-p1)[...,ids(a+b)].mean((0,1))]); print(a,b,'G J K I dlogP(target foil)',row); chk(110+at,row)
    print('J positive',f'{pos}/7'); gateA=bool(g[0].mean()>=math.log(2) and j.mean()>=.30 and (gs>0).all() and (js>0).all() and pos>=5)
    for chars,line in [(F,107),(Q,106),(EX,105)]:
        other=collect(chars,{},m.unembed,2); v=pair(other).mean()-pair(pC).mean()
        print('Unedited',chars,'advantage',fmt(v)); chk(line,fmt(v))
    added=collect(C,{-1:plus58},m.unembed,2); v=pair(added).mean()-pair(pC).mean()
    print('C transplant benefit',fmt(v)); chk(108,fmt(v))
    chosen=[71,47,25,91,25,63,54]; assert all(on[r,m.id[ch]] for r,ch in zip(chosen,U))
    uf=build('output',[(ch,r,off[r]) for r,ch in zip(chosen,U)])
    # Recompute full four-cell control with independent output edit, no
    # hidden-state difference shortcut (common control starter cancels).
    fo=collect(N,{},uf,2); ff=collect(N,{-1:inp58},uf,2)
    contrast=lambda v:v[...,ids(U)]-v[...,ids(M)]
    foil_by_word=effects(list(map(contrast,[p0,p1,fo,ff])))[2].mean((0,1)); foil=foil_by_word.mean()
    print('Active unrelated output interaction',fmt(foil),vals(foil_by_word)); chk(97,fmt(foil),vals(foil_by_word))
    # Re-derive output interactions from stock forward state traces.
    raw_on,raw_off=records
    def inv(v): return (v.norm(dim=-1,keepdim=True).square()/v.shape[-1]+1e-6).rsqrt()
    x=raw_on[:,:,-1,:]; y=raw_off[:,:,-1,:]; sx=inv(x); sy=inv(y); dz=sx*x-sy*y
    target=(m.unembed-out59)[ids(M)]
    for direction,obs,line,name in [(m.unembed[ids(M)].mean(0)-m.unembed[ids(U)].mean(0),j,136,'J'),(target.mean(0),i,137,'I')]:
        dl=(dz@direction).mean(-1)/T
        assert (dl-obs).abs().max()<1e-10
        # Use successive pre-RMS residual *differences*, rather than saving
        # attention/MLP writes from a hand-rolled forward.
        v=raw_on-raw_off; pieces=t.cat([v[:,:,:1],t.diff(v,dim=2)],dim=2)
        terms=(pieces@direction)*(sx+sy)/2
        norm=((x+y)/2@direction)*(sx-sy).squeeze(-1)
        acc=t.cat([terms,norm.unsqueeze(-1)],-1)/T
        assert (acc.sum(-1).mean(1)-obs).abs().max()<1e-10
        components=acc.mean((0,1)); writes=components[1:-1].sum()
        print('Accounting',name,vals(components),'layer writes',fmt(writes),'max identity error',float((dl-obs).abs().max()))
        chk(line,vals(components),fmt(writes))
    # Rebuild each altered readout independently from the full descriptor
    # table. Rank raw and length-matched edits. Verify every row of the ledger.
    eligible=set(m.vocab)-set(N+C+F+EX+Q+A+B+Y)
    eligible={c for c in eligible if '\u3400'<=c<='\u9fff'}
    scale=target.norm(dim=1).mean(); ledger=[]; projected=[]
    for r in range(96):
        if r in (58,59): continue
        s=''.join(c for c in m.vocab if c in eligible and on[r,m.id[c]])
        if not s: continue
        edited=build('output',[(s,r,off[r])]); diff=(m.unembed-edited)[ids(s)]
        perlead=((dz@diff.T)/T).mean((1,2)); eq=perlead*scale/diff.norm(dim=1).mean()
        count=int(on[r].sum()); ledger.append((r,count,len(s),float(perlead.mean()),float(eq.mean())))
        projected.append(eq)
    line=' '.join(f'{r}:{count}:{n}:{u:+.5f}:{e:+.5f}' for r,count,n,u,e in ledger); chk(128,line)
    size=[z for z in ledger if .70<=z[1]/int(on[59].sum())<=1.30]
    print('All row values matched. Similar-size rows:',[v[0] for v in size])
    for sub,first in [(ledger,130),(size,132)]:
        for at in [3,4]:
            winner=max(sub,key=lambda row:row[at]); rank=sum(row[at]<i.mean().item() for row in sub)
            print('Comparison',('raw' if at==3 else 'equal length'),f'{rank}/{len(sub)}','strongest row',winner[0],fmt(winner[at]))
            chk(first+at-3,f'{rank}/{len(sub)}',f'strongest_row={winner[0]}',fmt(winner[at]))
    # Additional check: stability of rank under the same history samples.
    null=t.stack(projected,dim=1); control_max=(boot@null).amax(1)
    print('Verifier-only history sensitivity: I beats strongest eligible length-matched direction in',int(((boot@i)>control_max).sum()),'of',len(boot),'resamples')
    gateB=bool(gateA and i.mean()>=.30 and i.mean()>=j.mean()/2 and i.mean()>foil and (null.mean(0)<i.mean()).double().mean()>=.95)
    jb,ib=bydepth[0]
    gateC=bool(gateA and i.mean()>=.30 and ib.mean()>=i.mean()/2 and jb.mean()>=j.mean()/2)
    return gateA,gateB,gateC

def gap(z):
    n=z.shape[-1]
    return z.diagonal(dim1=-2,dim2=-1).mean(-1)-z[...,~t.eye(n,dtype=t.bool)].mean(-1)

def margins(z):
    n=z.shape[-1]
    return t.stack([z[...,a,a]-z[...,a,b]+z[...,b,b]-z[...,b,a] for a in range(n) for b in range(a)],-1)

def wins(v): return (v>1e-10).sum(-1)+.5*(v.abs()<=1e-10).sum(-1)

def nouns():
    grid=[]; criteria=[]
    for index,starter in enumerate([N,N,N,N,[''],C]):
        edits={}
        if index in (1,3): edits[-2]=inp58
        if index in (2,3): edits[-1]=inp59
        q=collect([s+a for s in starter for a in A],edits,m.unembed,2,nouns=True)
        q=q.view(160,len(starter),9,9).mean(1); grid.append(q)
    # Bare read with one counter and no lead: no attention, no MLP, no pointer.
    bare=forward(t.tensor([[m.id[c]] for c in A]),{},m.unembed,depth=0)[:,ids(Y)]
    grid.append(bare.expand(160,-1,-1))
    for ix,(label,arr,line) in enumerate(zip(['11','01','10','00','no starter','control','bare'],grid,[151,152,153,154,155,156,145])):
        g=gap(arr); margins_all=margins(arr); n_win=wins(margins_all.mean(0)); restricted=arr[:,:7,:7]
        print('Noun',label,'gap',ci(g),f'{n_win:g}/36','marked',fmt(gap(restricted).mean()))
        chk(line,ci(g),f'swaps={n_win:g}/36','marked_only='+fmt(gap(restricted).mean()),f'marked_swaps={wins(margins(restricted).mean(0)):g}/21')
        assert (margins_all.mean(-1)/2-g).abs().max()<1e-11
        if ix in (0,3):
            for u,row in enumerate(arr.mean(0)): chk((158 if ix==0 else 168)+u,keys[u]+' '+vals(row))
        if ix in (0,3,4,6):
            criteria.append(bool(g.mean()>=.50 and n_win>=24))
            print('Verifier-only history sensitivity',label,'bootstrap min swaps won',float(wins(boot@margins_all).min()))
    assert (grid[0][:,-2:]-grid[2][:,-2:]).abs().max()<1e-10
    j,k,i=effects(grid[:4])
    edges=list((a,b) for a in range(9) for b in range(a))
    for line,(name,arr) in enumerate([('58',j),('58 given 59 off',k),('59',grid[0]-grid[2]),('two-input I',i),('N - none',grid[0]-grid[4]),('N - C',grid[0]-grid[5])],177):
        v=margins(arr.mean(0))
        perkey=[v[[idx for idx,p in enumerate(edges) if r in p]].mean() for r in range(9)]
        print(name,ci(gap(arr)),'joint margin by key',vals(perkey)); chk(line,ci(gap(arr)),vals(perkey))
        if name=='58': assert perkey.index(max(perkey))==keys.index('輪月') and fmt(max(perkey))=='+0.603443'
    tables=t.stack([margins(arr.mean(0)) for arr in [grid[0],grid[4],j,i]],1)
    for line,((a,b),row) in enumerate(zip(edges,tables),184): chk(line,keys[a]+' '+keys[b]+' '+vals(row))
    print('Matched 11/00 noun matrices and all',len(tables),'joint swap rows. 月 and 人 carry row 59.')
    return all(criteria) and max(abs(gap(j).mean().item()),abs(gap(i).mean().item()))<.25

def controls():
    assert effects([8.,5.,4.,1.])[2]==0 and effects([9.,5.,4.,1.])[2]==1
    row=t.arange(9,dtype=DF)
    z=row.square()[:,None] - row[None,:]; plant=z+t.eye(9,dtype=DF)
    assert gap(z)==0 and gap(plant)==1 and wins(margins(plant))==36
    print('Synthetic checks (not observations): additive interaction=0, planted=1; row + column gap=0, planted=1, planted swaps 36/36')

@t.inference_mode()
def run():
    start=inventory(); model_setup(); controls(); anchor(); corpus()
    a,b,c=slot(); d=nouns(); n=sum((a,b,c,d))
    print('Independent verdict D106',f'{n}/4','A',a,'B',b,'C',c,'D',d)
    assert n==4 and 'SUPPORTED 4/4' in source[-1]
    assert t.equal(build('input',[]),m.embed) and t.equal(build('output',[]),m.unembed)
    assert start==manifest(); print('All pinned inputs unchanged. End weights sha256',sha(WT),'source registration',sha(S/'PREREG.md'))
    print('All verification assertions passed.')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf-8',buffering=1) as f,contextlib.redirect_stdout(f): run()
    print('Verified. Receipts: output.txt')
