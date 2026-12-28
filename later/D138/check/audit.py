"""D138-v. Run with campaign dpy. No import/execution of D138 or D88 analysis."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import math, hashlib, csv, json, re, itertools, os
from collections import defaultdict, Counter
from contextlib import redirect_stdout
from types import SimpleNamespace
here = Path(__file__).resolve().parent
assert Path.cwd()==here and here.name=='20261227-burn-D138-v'
subject = here.with_name('20261227-burn-D138')
d88 = here.with_name('20261225-burn-D88')/'openings.tsv'
sys.path.insert(0,str(here.parents[1]/'tools'))
from common import load,WDIR
import torch
weight = Path(WDIR)/'model.safetensors'
strong='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def sig(): return {p.name:sha(p) for p in sorted(subject.iterdir()) if p.is_file()}
source=(subject/'output.txt').read_text()
lines=['']+source.splitlines()
LENGTHS=range(65,129)
EPS=1e-10
A='~喚'; B='~知'; focus=(A,B)

# Verification ledger. Each lookup is restricted to relevant evidence lines,
# never a pass for a decimal or a common integer found arbitrarily elsewhere.
def receipts():
    brief={2:[1],4:[1],8:[352,132],10:[8,19,41,59,60,61,65,66,131,132,133],
           12:[40,41,43,55,132],14:[43,45,47,49,51,53,55],16:[57],18:[10,11,12,13,41,132],
           20:[141,65,66],22:[40,132,168,176],28:[143],29:[146],31:[146,62,63,64,159],
           33:[8,9,23,25,27,33,34,36,37],35:[15,215,298,301,220],37:[1,349],41:[145,147,177],
           43:[179],47:[13]}
    bound={'brief.md':brief,'index_line.txt':{1:[1,352,11,61,143,146,215,25]},'followups.json':{4:[1,11,12]}}
    totals=[]
    for name,look in bound.items():
        text=(subject/name).read_text(); ct=0
        if name=='brief.md':
            assert text.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D138')
            assert re.findall('^## (.+)',text,re.M)==['Verified','What it means','Open questions']
        elif name=='index_line.txt': assert len(text.splitlines())==1
        else:
            l=json.loads(text); assert 0<len(l)<=2 and all(set(q)=={'title','goal'} for q in l)
        for i,t in enumerate(text.splitlines(),1):
            vals=re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[-+]?\d+)?',t)
            if not vals: continue
            n=look[i]; src='\n'.join(lines[j] for j in n)
            absent=[v for v in vals if not re.search(r'(?<![\d.])'+re.escape(v)+r'(?!\d|\.\d)',src)]
            assert not absent,(name,i,absent)
            print(f'{name}:{i} -> D138/output.txt:{n} numeric tokens:',*vals); ct+=len(vals)
        print(f'{name}: {ct}/{ct} numeric occurrences linked'); totals.append(ct)
    print('All linked occurrences',sum(totals))

def show(s): return s.replace(' ','␠').replace('\n','⏎')
def raw(s): return s.replace('⏎','\n').replace('␠',' ')
def rows(file):
    with file.open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f,delimiter='\t'))
def unit(word):
    # Shortest generating prefix, including a possible trailing incomplete tile.
    return next(word[:i] for i in range(1,len(word)+1) if word.startswith(word[:i]) and (word[:i]*len(word))[:len(word)]==word)
def tile(s,i,L): return ''.join(s[(i+j)%len(s)] for j in range(L))
def canon(s): return min((s*2)[i:i+len(s)] for i in range(len(s)))
def rank(p):
    prob=p.clone(); prob[...,1]=-math.inf
    return prob.argmax(dim=-1)
# Audit ALL table fields by matching independently predicted rows, including
# first/last metadata, and remove each consumed key to detect extras/duplicates.
keynames={'free':'prompt next_total','grid':'unit r L','controls':'prompt','pairs':'prompt r L',
          'slots':'prompt condition offset','seams':'prompt condition delta'}
first={};tables={}; totals=Counter(); worst=defaultdict(float)
def key(name,row): return tuple(str(row[k]) for k in keynames[name].split())
def open_tables():
    for t in keynames:
        name=t+'.tsv'; tab=rows(subject/name); first[t]=len(tab)
        tables[t]={key(t,row):row for row in tab}; assert len(tables[t])==len(tab)
        assert f'TABLE {name} rows {len(tab)} sha256 {initial[name]}' in source

def checkrow(t,**expected):
    k=key(t,expected); stored=tables[t].pop(k)
    assert stored.keys()==expected.keys(),(t,stored,expected)
    for f,val in expected.items():
        if isinstance(val,(float,torch.Tensor)):
            err=abs(float(val)-float(stored[f])); assert err<EPS,(t,k,f,val,stored[f]); worst[t]=max(worst[t],err)
        else: assert str(val)==stored[f],(t,k,f,val,stored[f])
        totals[t]+=1

# Independent float64 PyTorch reader. Use separate normalizers for V and C,
# then recover the gate from the ratio of normalizers. No stock hidden states.
def norm(x): return x * torch.rsqrt(torch.mean(x*x,dim=1,keepdim=True)+1e-6)
def lin(x,name): return x @ W[name].T
def routes(h,prefix,position):
    query=lin(h,prefix+'.q')/math.sqrt(h.shape[-1]); keys=lin(h,prefix+'.k')
    n=len(h); m=h.shape[-1]//2
    pred=h.new_zeros((n,n)); pred[:,1:]=query[:,:m] @ keys[:-1,:m].T
    score=pred + query[:,m:] @ keys[:,m:].T + W[f'position.{position}'][:n,:n]
    score[tuple(torch.triu_indices(n,n,1))]=-math.inf
    return score,pred,query,keys

def normalize(x):
    pivot=x.amax(-1,keepdim=True); e=torch.exp(x-pivot); z=e.sum(-1,keepdim=True)
    return e/z,(torch.log(z)+pivot).ravel()

def read(page):
    ids=torch.tensor([ID[c] for c in page]); x=E[ids]; n=len(x)
    for layer in (0,1):
        b=f'layers.{layer}.'; h=norm(x)
        for head in (0,1):
            pr=b+'heads.'+str(head)
            a=normalize(routes(h,pr,head)[0])[0]
            # Move output projection before attention; same linear map.
            x=x+a @ lin(lin(h,pr+'.v'),pr+'.o')
        x=x+lin(lin(norm(x),b+'first').clamp_min(0),b+'second')
    h=norm(x); logits=h @ U+W['bias'][:n]; copyscore,pred,q,k=routes(h,'pointer',2)
    v,lv=normalize(logits); c,lc=normalize(copyscore); gate=1/(1+torch.exp(lv-lc))
    voc=v*(1-gate[:,None]); slots=c*gate[:,None]; copied=torch.zeros_like(v)
    for j,token in enumerate(ids): copied[:,token]+=slots[:,j]
    prob=voc+copied
    assert abs(prob.sum(-1)-1).max()<EPS
    return SimpleNamespace(page=page,ids=ids,p=prob,v=voc,c=copied,g=gate,slots=slots,pr=pred,sc=copyscore,q=q,k=k,l=logits)

def point(obj,L,want,op=None):
    i=L-1; P=obj.p[i]; y=ID[want]; allowed=P.clone(); allowed[1]=-1
    w=int(allowed.argmax()); allowed[y]=-1; rival=int(allowed.argmax())
    d=dict(want=show(want),win=show(V[w]),alt=show(V[rival]),gap=P[y]-P[rival],g=obj.g[i])
    if op:
        t,o=ID['~'],ID[op]; vj=obj.v[i]; cj=obj.c[i]
        d.update(vt=vj[t],vo=vj[o],ct=cj[t],co=cj[o],v=(vj[t]-vj[o])/vj.sum(),c=(cj[t]-cj[o])/cj.sum(),D=P[t]-P[o])
        assert abs(d['D']-((1-d['g'])*d['v']+d['g']*d['c']))<EPS
    return {k:float(x) if isinstance(x,torch.Tensor) else x for k,x in d.items()}

# No D138 classes drive the selection. Recover every marked start from
# the D88 inputs and use stock causal logits to check the historical edges.
def census():
    reference={}; app={}; starts={}; n=0; smallest=math.inf
    for row in rows(d88):
        if row['form']!='marked': continue
        a=raw(row['input']); seq=raw(row['first_257_incl_prompt']); assert a=='~'+V[int(row['id'])] and seq.startswith(a)
        assert a not in reference; reference[a]=row
        ids=torch.tensor([[ID[ch] for ch in seq[:129]]]); lp=model.forward(ids[:,:-1])[0,1:]
        assert torch.equal(rank(lp),ids[0,2:]); n+=len(lp)
        lp[:,1]=-math.inf; s=lp.sort(-1).values; smallest=min(smallest,float((s[:,-1]-s[:,-2]).min()))
        page=seq[:129][-65:]; base=unit(page)
        if len(base)>16: continue
        name=canon(base)
        # For the two marked special cases put the mark first even if a different lexicographic order is used.
        if a in focus: assert name[0]=='~' and name[1]==a[-1] and name.count('~')==1
        app[a]=name; starts[a]=page
    assert set(reference)=={'~'+c for c in V} and len(reference)==384 and len(app)==382
    print('D88 stock teacher-forced choices through 129:',n,'min masked log-gap',smallest)
    print('First 65-token page with period <=16:',len(app),'of',len(reference),'others:',sorted(set(reference)-set(app)))
    assert smallest>EPS
    return reference,app,starts

def greedy(a):
    seq=a; hits={}; history={}; min_diff=1.; j0=0
    while len(seq)<4300:
        n=len(seq)
        # Use the full transcript and the number of discard events, not stock _push.
        left=max(0,(n-65)//64)*64; page=seq[left:]
        assert 0<len(page)<=128
        if n>=129 and len(page)==65:
            if page in hits: j0=hits[page]; break
            hits[page]=n
        lp=model.forward(torch.tensor([[ID[c] for c in page]]))[0,-1]
        y=V[rank(lp)]; rawp=lp.exp(); lp[1]=-math.inf; hi=lp.sort().values[-2:]; min_diff=min(min_diff,float(hi[1]-hi[0]))
        seq+=y; history[n]=page
        if n>=129:
            pred=seq[n-len(app[a])] if n==129 else base[(n-129)%len(base)]
            if n==129: base=seq[n-len(app[a]):n]
            checkrow('free',prompt=a,next_total=n+1,next_generated=n+1-len(a),L=len(page),expected=pred,chosen=y,
                     D=rawp[0]-rawp[ID[a[1]]],p_chosen=rawp[ID[y]],suffix=page[-10:])
    assert j0 and min_diff>EPS
    row=reference[a]; assert seq.startswith(raw(row['first_257_incl_prompt'])) and seq[j0-65:j0]==seq[-65:]
    cyc=seq[j0:]; motif=cyc[:(cyc+cyc).index(cyc,1)]
    assert len(cyc)%len(motif)==0
    start=max([i+1 for i in range(len(a),j0) if seq[i]!=motif[(i-j0)%len(motif)]]+[len(a)])
    true=seq[start:start+len(motif)]
    assert (j0,n,start-len(a),len(true),true)==(int(row['entry_total']),int(row['proof_total']),int(row['skip_generated']),int(row['period_letters']),raw(row['rotation_at_onset']))
    err=next(i for i in range(129,n) if seq[i]!=seq[i-len(app[a])])
    last=seq.rindex('~',0,err)
    marks=[k-len(a)+1 for k in range(err,n) if seq[k]=='~']; gaps=[b-a for a,b in itertools.pairwise(marks)]
    print('FREE',a,'initial',seq[:18],'first slide page',seq[64:129],'wait',err-129,'expected',seq[err-len(app[a])],'actual',seq[err],
          'generated',err+1-len(a),'total',err+1,'length',len(history[err]),'previous mark generated',last+1-len(a),'length',len(history[last]),'min masked log-gap',min_diff)
    print('FREE',a,'post-miss marks',len(marks),marks,'intervals',gaps,'true unit',true,'period',len(true),'skip',start-len(a),
          'generated start',start+1-len(a),'state return totals',j0,n)
    assert seq[err-len(app[a])]=='~' and seq[err]==a[-1]
    if a==A:
        assert (err+1-len(a),last+1-len(a),j0,n,start+1-len(a),true)==(325,318,513,705,437,'喚我。喚你。')
        assert seq[4:err]==tile(app[a],0,err-4)
        assert [k for k,v in history.items() if v==app[a]*10]==[err]
        assert marks==[328,338,348,358,368,378,391,404,417,436] and sorted(set(gaps))==[10,13,19]
        goal=json.loads((subject/'followups.json').read_text())[0]['goal']
        assert list(map(int,re.findall(r'\d+',goal)))==[138,err+1-len(a),*marks]
        for edge in ('喚你。喚','喚我。~'):
            assert edge not in seq[:err] and edge in seq[err-3:]
            print('Follow-up edge',edge,'first end generated',seq.index(edge)+len(edge)-len(a))
    return SimpleNamespace(seq=seq,true=true,last=last,err=err,h=history)

# Independent score of each periodic length/rotation via the separate model.
# Stock is a separate anchor: remeasure D138's floating point maximum using
# batched causal forwards vs all single-page calls at the two focal motifs.
def makegrid():
    units=set(app.values())|{canon(path.true) for path in replay.values()}
    plan=[(s,r) for s in sorted(units) for r in range(len(s))]; details={}; lookup={}
    direct=0.; direct_cp=0.; ne=0.; ns=0; floor=1.; pair_floor=1.; nf=0
    for cut in range(0,len(plan),8):
        block=plan[cut:cut+8]; pages=[tile(s,r,129) for s,r in block]
        ids=torch.tensor([[ID[c] for c in page] for page in pages]); cache={}
        full=model.forward(ids[:,:-1],cache=cache)[:,64:].exp(); scopy=cache['copy'][:,64:]
        for b,(s,r) in enumerate(block):
            page=pages[b]; obj=read(page[:-1]); op=s[1] if s in (app[A],app[B]) else None
            ne=max(ne,float(abs(obj.p[64:]-full[b]).max()),float(abs(obj.slots[64:]-scopy[b]).max())); assert ne<EPS
            assert torch.equal(rank(obj.p[64:]),rank(full[b]))
            top=obj.p[64:].clone(); top[:,1]=-1; hi=top.sort().values[:,-2:]; floor=min(floor,float((hi[:,1]-hi[:,0]).min()))
            for L in LENGTHS:
                d=point(obj,L,page[L],op); k=(s,r,L); details[k]=d; assert page[:L] not in lookup
                lookup[page[:L]]=k; ns+=1
                checkrow('grid',unit=show(s),r=r,L=L,want=d['want'],win=d['win'],best_other=d['alt'],gap=d['gap'],g=d['g'])
                if op:
                    checkrow('pairs',prompt='~'+op,unit=s,r=r,L=L,**d)
                    if d['want']=='~': pair_floor=min(pair_floor,abs(d['D']),abs(d['v']),abs(d['c']))
                    sub={}; p=model.forward(ids[b:b+1,:L],cache=sub)[0,-1].exp(); nf+=1
                    direct=max(direct,float(torch.max(torch.abs(full[b,L-65]-p))))
                    direct_cp=max(direct_cp,float(torch.max(torch.abs(scopy[b,L-65,:L]-sub['copy'][0,-1]))))
                    assert V[rank(p)]==d['win']
    print('GRID independent PyTorch vs stock all',len(units),'units',len(plan),'starts',ns,'cells; max probability or slot error',ne,'min eligible top gap',floor,'min focal mark |D,v,c|',pair_floor)
    print(f'GRID stock batches vs stock single pages: {nf}/{nf} choices; max probability {direct:.3e} max slot {direct_cp:.3e}')
    assert nf==1088 and f'{direct:.3e}'=='8.882e-16' and max(direct,direct_cp)<EPS and min(floor,pair_floor)>EPS
    return details,lookup

def walk(page,rolling=False):
    visited=[]; seen=set()
    while page not in seen:
        seen.add(page); k=lookup[page]; d=G[k]
        if d['want']!=d['win']: return visited,k
        visited.append(k)
        if rolling: page=page[1:]
        elif len(page)==128: page=page[64:]
        page+=raw(d['win'])
    return visited,None

def controls():
    on=off=0; missed=[]; unique=set(); unseen=0
    for a,page in starts.items():
        s=app[a]; path,fail=walk(page); row=reference[a]
        if fail:
            missed.append(a); assert a in focus and len(path)==replay[a].err-129
            assert lookup[replay[a].h[replay[a].err]]==fail
            continue
        assert int(row['proof_total'])==129+len(path) and int(row['entry_total'])==129
        assert int(row['period_letters'])==len(s) and canon(raw(row['rotation_at_onset']))==s
        unique.add(s); live=set(path); other={(s,r,L) for r in range(len(s)) for L in LENGTHS}-live
        assert min(G[k]['gap'] for k in live|other)>EPS
        seen=sorted({r for u,r,l in live}); on+=len(live); off+=len(other); unseen+=bool(other)
        checkrow('controls',prompt=show(a),unit=show(s),r0=lookup[page][1],reachable=','.join(map(str,seen)),period=len(s),
                 on=len(live),off=len(other),min_on=min(G[k]['gap'] for k in live),min_all=min(G[k]['gap'] for k in live|other),
                 off_miss=0,off_mark_miss=0,all_starts_that_break='-')
    assert set(missed)==set(focus)
    stable=[d for (s,r,L),d in G.items() if s in unique]; marks=[d for d in stable if d['want']=='~']
    n=len(app)-len(missed); print('CONTROLS break set',sorted(missed),'stable',n,'distinct',len(unique),
         f'all phases 0/{len(stable)}, expected mark 0/{len(marks)}','min gap',min(d['gap'] for d in stable))
    print('Prompt-weighted positions on',on,'off',off,'prompts with off-schedule phases',unseen)
    assert (n,len(unique),len(stable),len(marks))==(380,123,27712,3840)
    matches={s for s in unique if len(s)==7}; assert matches=={'~待你。待你。','~換了。換了。'}
    for s in sorted(matches):
        d=G[s,0,70]; assert d['want']==d['win']=='~';print('Period 7 stable L=70',s,'winner',d['win'],'gap',d['gap'])
    for a in focus:
        true=canon(replay[a].true); gaps=[d['gap'] for (s,r,L),d in G.items() if s==true]
        print('True cycle',a,'confirmed all rotations',len(gaps),'min gap',min(gaps)); assert min(gaps)>EPS

def summarize(a):
    s=app[a]; path=replay[a]; p=len(s); page=starts[a]; r0=lookup[page][1]
    wrong=[(r,L,d['want'],d['win']) for (u,r,L),d in G.items() if s==u and d['gap']<0]
    marks={L:d for (u,r,L),d in G.items() if s==u and d['want']=='~'}
    for L,d in marks.items():
        assert d['v']>EPS and d['c']<-EPS
        assert (d['D']<0)==(d['win']==a[1])
        src=next(line for line in lines if line.startswith(f'  {a} L={L} '))
        assert f"D={d['D']:+.9f}" in src and f"win={d['win']}" in src
    waits=[]; good=[]
    for r in range(p):
        tr,fail=walk(tile(s,r,65)); assert fail; waits.append(len(tr))
    for L in LENGTHS:
        tr,fail=walk(tile(s,0,L),rolling=True)
        if fail is None: assert len(tr)==p; good.append(L)
    actual,fail=walk(page); ar=[r for u,r,L in actual if L==65]; assert len(actual)==waits[r0]
    print('TEST',a,s,'period',p,'advance = 64 mod p',64%p,'start',r0,'blocks before first miss',ar,'waits by phase',waits)
    print('wait arithmetic',len(actual)//64,'× 64 +',len(actual)%64,'=',len(actual),'miss at',fail,'page ends',path.h[path.err][-3:])
    print(f'{a} all errors {len(wrong)}/{p*len(LENGTHS)}, matched errors {sum(d["win"]!="~" for d in marks.values())}/{len(marks)}, rolling loops {len(good)}/64')
    print('Mark signs/ranges',[(z,min(d[z] for d in marks.values()),max(d[z] for d in marks.values())) for z in ('v','c','D')])
    L=fail[-1]
    print('At miss length',L,'r,expected,won,D:',[(r,G[s,r,L]['want'],G[s,r,L]['win'],round(G[s,r,L]['D'],9)) for r in range(p)])
    for L in (69,70,71,77,120,127): print(f"{a} matched L={L} D={marks[L]['D']:+.6f}")
    assert len(marks)==64
    testA=(set(r for r,L,t,w in wrong)=={fail[1]} and all(t=='~' and w==a[-1] and marks[L]['D']<-EPS for r,L,t,w in wrong))
    if a==A:
        assert waits==[5,389,325,261,197,133,69] and ar==[4,5,6,0] and wrong==[(0,70,'~','喚')] and set(LENGTHS)-set(good)=={70}
        h=path.seq[:path.last]; j=path.seq[:path.err]
        same=sum(h[-L:]==j[-L:]==tile(s,-L,L) for L in LENGTHS)
        print('Counterfactual equal suffix from transcripts 318,325:',f'{same}/64','through',max(LENGTHS)); assert same==64
        assert [f"{marks[L]['D']:+.6f}" for L in (69,70,71,77)]==['+0.009288','-0.001116','+0.020499','+0.000901']
    else:
        assert len(wrong)==64 and all(t=='~' and w=='知' for r,L,t,w in wrong) and not good and waits[r0]==1
        assert all(d['win']!='~' for d in marks.values())
        print('No registered success for ~知; no success seam or confirmatory C on ~知.')
    return testA

# Exact distribution checks and local interventions. Use Shapley over all
# orders of component replacement as an independent check of midpoint split.
def metric(t,op):
    x=read(t); d=point(x,len(t),'~',op)
    c={}; anchor=model.forward(torch.tensor([x.ids.tolist()]),cache=c)[0,-1].exp()
    assert max(abs(anchor-x.p[-1]).max(),abs(c['copy'][0,-1]-x.slots[-1]).max())<EPS
    return x,d

def mix(table,k):
    g,v,c=[table[i][field] for i,field in zip(k,'gvc')]
    return v+g*(c-v)

def contrasts(a):
    data={}; testB=False; path=replay[a]; op=a[1]; p=len(app[a]); small=1.
    for tag,idx in [('S',path.last),('F',path.err)]:
        t=path.h[idx]; L=len(t); obj,d=metric(t,op); data[tag]=d
        print(f"{a} {tag} L={L} P(~)={obj.p[-1,0]:.6f} P({op})={obj.p[-1,ID[op]]:.6f} joint vocab={d['vt']-d['vo']:+.6f} joint copy={d['ct']-d['co']:+.6f} total={d['D']:+.6f} g={d['g']:.6f} v={d['v']:+.6f} c={d['c']:+.6f}")
        if a==A:
            refs={'S':('+0.040080','-0.017622','+0.022457','0.803170'),'F':('+0.054920','-0.056036','-0.001116','0.729686')}
            assert (f"{d['vt']-d['vo']:+.6f}",f"{d['ct']-d['co']:+.6f}",f"{d['D']:+.6f}",f"{d['g']:.6f}")==refs[tag]
            if tag=='F': assert f'{obj.p[-1,0]:.6f} {obj.p[-1,ID[op]]:.6f}'=='0.375456 0.376572'
        for i,ch in enumerate(t):
            if ch in a:
                checkrow('slots',prompt=a,condition=tag,L=L,offset=i,lag=L-i-1,pair=(t[i-1] if i else '∅')+'→'+ch,copy=obj.slots[-1,i],prev_score=obj.pr[-1,i])
        if a==B and tag=='S':
            pure=tile(app[B],-L,L); length=len(os.path.commonprefix([t[::-1],pure[::-1]])); pd=G[lookup[pure]]
            print(f"EXP ~知 pre-slide L={L} common suffix={length} actual={d['D']:+.6f} pure={pd['D']:+.6f}")
            assert (L,length,f"{d['D']:+.6f}",f"{pd['D']:+.6f}")== (120,66,'+0.023620','-0.069565'); continue
        recovered=[]; assert t==tile(app[a],-L,L)
        for delta in range(p):
            recent=t[p:]; left=t[delta:p]+t[:delta]; text=left+recent
            assert Counter(text)==Counter(t) and len(text)==L
            _,z=metric(text,op); small=min(small,abs(z['gap']))
            checkrow('seams',prompt=a,condition=tag,L=L,delta=delta,left=left,recent=recent,**z)
            if delta and z['gap']>EPS: recovered.append(delta)
        print('Seam',a,tag,'L',L,'unit',p,'recent',len(recent),'strict ~ wins',len(recovered),'of',p-1,'left shifts',recovered)
        assert recovered=={(A,'S'):[1,2,3,4,5,6],(A,'F'):[1,2,4],(B,'F'):[]}[a,tag]
        if tag=='F': testB=bool(recovered)
    print('minimum seam gap',small); assert small>EPS
    hybrids={''.join(k):mix(data,k) for k in itertools.product('SF',repeat=3)}
    print('Hybrid g,v,c',a,[(k,f'{v:+.9f}') for k,v in hybrids.items()]);
    for k,v in hybrids.items(): assert f'  {k} {v:+.9f}' in lines
    parts=[0.]*3
    for perm in itertools.permutations(range(3)):
        k=list('SSS')
        for j in perm:
            old=mix(data,k); k[j]='F'; parts[j]+=(mix(data,k)-old)/6
    assert abs(sum(parts)-(data['F']['D']-data['S']['D']))<EPS
    disp=[f'{x:+.6f}' for x in [*parts,hybrids['SSF'],hybrids['FFS']]]
    print('Shapley g,v,c and c-only swaps',a,*disp)
    if a==A:
        assert disp==['+0.018574','-0.000106','-0.042042','-0.021600','+0.038910']
        assert data['F']['g']<data['S']['g'] and data['F']['c']<data['S']['c']<0
    testC=min(data[k]['v'] for k in data)>EPS and hybrids['SSF']<-EPS and hybrids['FFS']>EPS
    return testB,testC if a==A else None

def probes():
    # Reweight the joint slot probabilities by exp(delta score), renormalize
    # analytically. This does not erase the token from downstream hidden states.
    views={}
    for n in (70,71):
        text=tile(app[A],-n,n); obj,d=metric(text,'喚'); views[n]=obj
        def tweak(rem,cut):
            old=d['D']; Z=1
            for i in rem+cut:
                inc=obj.slots[-1,i]*(-1 if i in rem else math.expm1(-obj.pr[-1,i])); Z+=inc
                old+=inc*((text[i]=='~')-(text[i]=='喚'))
            return old/Z
        vals=[tweak([], [i]) for i in range(1,n) if text[i-1:i+1]==text[:2]]
        flips=sum(v*d['D']<0 for v in vals)
        print(f"EXP L={n} start={text[:2]} oldest slot={obj.slots[-1,0]:.9f} predecessor term={obj.pr[-1,1]:+.9f} drop slot={tweak([0],[]):+.9f} both={tweak([0],[1]):+.9f} recompute={G[lookup[text[1:]]]['D']:+.9f}")
        print(f'EXP predecessor-only earliest {vals[0]:+.9f} flips {flips}/{len(vals)}; full set:',*[f'{x:+.9f}' for x in vals])
        assert f'drop_slot={tweak([0],[]):+.9f} also_zero_prev={tweak([0],[1]):+.9f}' in source
        if n==70:
            assert (f'{obj.slots[-1,0]:.9f}',f'{vals[0]:+.9f}',flips,len(vals))==('0.000738486','+0.005834550',10,10)
    # Compare shared slots by patching halves of the pointer product before summation.
    for u,v,w in itertools.product((70,71),repeat=3):
        q=views[u].q[-1]; key=views[v].k[-70:].clone(); lag=torch.roll(key[:,:64],1,dims=0)
        lag[0]=0 if w==70 else views[71].k[0,:64]
        key[:,:64]=lag; short=views[70]; scores=key@q+W['position.2'][69,:70]
        joint=normalize(torch.cat((short.l[-1],scores)))[0]; p=joint[:len(V)]+torch.bincount(short.ids,weights=joint[len(V):],minlength=len(V))
        tok=''.join('L' if t==71 else 'S' for t in (u,v,w))+f':{p[0]-p[ID["喚"]]:+.9f}'
        assert tok in lines[183]; print('EXP patched 70',tok)

def main():
    global model,ID,V,W,E,U,initial,reference,app,starts,replay,G,lookup
    print('D138-v Same-engine independent verification, 2026-12-27')
    initial=sig(); print('Verifier prereg SHA256',sha(here/'PREREG.md'),'script SHA256',sha(here/'audit.py'))
    print('Weights before',sha(weight)); assert sha(weight)==strong and f'weights sha256 before {strong}' in lines and f'weights sha256 after {strong}' in lines
    assert sha(d88)=='4ce4c9a9011430b67a3ffa43ff91220023157631d836e19a84df9b60722c2df0' and sha(d88) in lines[5]
    print('D88 openings',sha(d88)); print('D138 SHA256 snapshot')
    for k,v in initial.items(): print(k,v)
    pr=(subject/'PREREG.md').read_text(); section,extra=pr.split('\n### 2026-12-27 EST',1)
    pre=hashlib.sha256(section.encode()).hexdigest(); assert pre in extra and pre in lines[3]
    print('Registered prefix hash',pre,'matches amendment and output; not an external timestamp.')
    assert initial['PREREG.md'] in lines[2] and initial['PREREG.md'] in lines[355] and initial['analyze.py'] in lines[2] and lines[-1]=='GATES PASS'
    receipts(); open_tables()
    model=load(threads=1); V=model.vocab; ID=model.id
    assert V[:2]==['~','＊'] and model.embed.device.type=='cpu' and model.embed.dtype==torch.float64 and torch.get_num_threads()==1
    print('Stock CPU torch float64 threads',torch.get_num_threads())
    W=model.W; E=(W['input.meaning']@W['descriptors']+W['input.word']).T; U=W['output.meaning']@W['descriptors']+W['output.word']
    reference,app,starts=census(); assert app[A]=='~喚我。喚你。' and app[B]=='~知音。知音。知音。'
    replay={a:greedy(a) for a in focus}
    G,lookup=makegrid(); controls()
    for a in focus:
        tests=(summarize(a),*contrasts(a)); print(a,'original A,B,C',tests)
        assert tests==((True,True,True) if a==A else (False,False,None))
    probes()
    for t in keynames:
        assert not tables[t],(t,len(tables[t])); print('Table',t+'.tsv','rows',first[t],'fields',totals[t],'max abs numerical error',worst[t])
    print('Companion data all',len(keynames),'TSVs',sum(first.values()),'rows',sum(totals.values()),'fields matched')
    assert model.generate('~',80,temperature=0.85,seed=20261227)+'\n'==(subject/'poem.txt').read_text();print('Ritual 20261227 stock exact; followups.json factual inputs and edge novelty checked.')
    print('Weights after',sha(weight));assert sha(weight)==strong
    assert sig()==initial;print('All',len(initial),'D138 files unchanged by digest')
    print('SUPPORTED 3/3 reproduced. All computational checks passed.')

if __name__=='__main__':
    with torch.inference_mode(), open('output.txt','w',encoding='utf8',buffering=1) as fp,redirect_stdout(fp): main()
    print('D138-v checks passed. See output.txt.')
