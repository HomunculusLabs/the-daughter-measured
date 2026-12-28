"""D122-v: independent full crossed replay from stock weights. Run with dpy analyze.py.
No import or execution of any D122 or D75 worker code. Archive only scalar readouts here.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import os, csv, re, hashlib, json, itertools as it, math, time, random
from collections import Counter, defaultdict
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path('../../tools').resolve()))
from common import load, WDIR

start=time.monotonic()
rd=Path('../20261227-burn-D122')
bare=Path('../20261225-burn-D75-v/bare.json')
wt=Path(WDIR)/'model.safetensors'
ref=(rd/'output.txt').read_text()
log=open('output.txt','w',buffering=1)
def report(*items):
    print(*items,file=log,flush=True)
    print(*items,flush=True)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def lock(status):
    paths=[wt,wt.with_name('config.json'),bare,Path('PREREG.md'),Path('analyze.py')]+sorted(rd.iterdir())
    hashes={str(p):sha(p) for p in paths}
    for p in paths:report(status,p,hashes[str(p)])
    assert sha(wt)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert sha('PREREG.md')=='1eae73d8ca5b9b5747e0122b9c5dfea3bf11a6526280c6738e1a6c1baac852da'
    assert sha(bare) in (bare.parent/'output.txt').read_text()
    for p in paths[:3]+[rd/'PREREG.md',rd/'analyze.py']:assert ref.count(sha(p))==4
    return hashes

report('D122-v | 2026-12-27 | L1H1, D75, independent raw forward and shifted pointer paths')
before=lock('START')
torch.set_grad_enabled(False)
torch.set_default_dtype(torch.float64)
m=load(threads=1)
zero=load(threads=1)
W=m.W
head='layers.1.heads.1'
zero.W[head+'.o'].zero_()
assert W[head+'.o'].abs().max()>0 and torch.get_num_threads()==1 and m.embed.dtype==torch.float64 and m.embed.device.type=='cpu'
report('torch',torch.__version__,'CPU threads',torch.get_num_threads(),'nice',os.nice(0))
newline,tilde,stop=m.encode('\n~。')
marks=dict(N='\n',T='~')
letters=lambda text: ''.join(re.findall('[一-鿿]',text))
pages=json.loads(bare.read_text())
assert len(pages)==len(set(pages))==2048 and all(s.startswith('~') and len(s)==81 and 1 not in m.encode(s) for s in pages)
for i in [0,277,1024,1601,2047]:assert pages[i]==m.generate('~',80,temperature=0.85,seed=7500001+i)
report('D75-v archive 2048 distinct pages, 7500001..7502048, sampled stock replays PASS')
ritual=m.generate('~',80,temperature=.85,seed=20261227)
assert ritual==(rd/'poem.txt').read_text()
Path('poem.txt').write_text(ritual)
report('stock poem 20261227 exact',sha('poem.txt'))

def tokens(texts):
    z=torch.tensor([m.encode(s) for s in texts]); assert (z[:, -1]==stop).all() and not (z==1).any()
    return z
for label,mark in marks.items():
    cleaned=list(map(letters,pages[:1024]))
    z=tokens(['~'+s[:8]+'。'+mark+s[8:13]+'。' for s in cleaned])
    res=[]
    for batch in z.split(32):
        c={};lp=m.forward(batch,c)
        res.append(torch.stack((c[head][:,-1,10],lp[:,-1,newline].exp()),dim=-1))
    means=torch.cat(res).mean(0).tolist()
    anchor=f'X={label} attention={means[0]:.5f} P(⏎)={means[1]:.5f}'
    report('D75 anchor',anchor);assert anchor in ref
report('D75 anchor 4/4 from stock')

# Reconstruct the lexical draw including the published seed and selection order.
def parse_frames():
    rows=list(csv.DictReader((rd/'lexicon.tsv').open(),delimiter='\t'))
    assert len(rows)==256
    rng=random.Random(1222026);fallback=0
    for i,r in enumerate(rows):
        base=1024+4*i
        assert int(r['id'])==i and int(r['first_seed'])==base+7500001
        group=pages[base:base+4]; joined=''.join(map(letters,group))
        assert not (sum([Counter(x) for k,x in r.items() if k not in ('id','first_seed')],Counter())-Counter(joined))
        used=set(); selected=[]; pool=joined
        for num,spans in enumerate([re.findall('[一-鿿]+',' '.join(group)),list(map(letters,group)),[joined]]):
            if len(selected)==5:break
            fallback+=int(num==1)
            choices=[span[j-5:j] for span in spans for j in range(5,len(span)+1)]
            rng.shuffle(choices)
            for candidate in choices:
                if candidate[-1] not in used and candidate in pool:
                    used.add(candidate[-1]); selected.append(candidate);pool=pool.replace(candidate,'#',1)
                if len(used)==5:break
        rng.shuffle(selected)
        assert selected==[r[k] for k in 'ABCDE'] and len(used)==5
        for draw in range(1000):
            f=''.join(rng.sample(pool.replace('#',''),21))
            if all((seg+w).count(u)==(w==u) and (w!=u or (seg+w).index(u)==len(seg))
                   for seg in [f,f[:7],f[7:14],f[14:],f[7:]] for u in selected for w in selected):break
        assert f==r['pad']+r['inactive1']+r['inactive2']
    report('lexicon.tsv 256/256 seeded frames recovered with disjoint groups of 4, fallback',fallback)
    return rows
frames=parse_frames()

def construct(row,gap,o,j,extra=None):
    k=len(o); names=list('ABCD'[-k:]); tail='E'
    if j:
        tail='D'; names[-1],names[j-1]=names[j-1],names[-1]
    if extra is not None: names,tail=extra
    inactive=(row['inactive1']+row['inactive2'])[:7*(4-k)]
    b=inactive+''.join(row[n]+'。'+marks[c] for n,c in zip(names,o))
    text='~'+(b+row['pad'] if gap=='long' else row['pad']+b)+row[tail]+'。'
    assert len(text)==42 and text.count('。')==k+1 and text.count(row[tail])==1+(tail in names)
    positions=[x.end()-1 for x in re.finditer('。[~\n]',text)]
    assert len(positions)==k and all(len(text)-1-p==(6 if gap=='short' else 13)+7*d for d,p in enumerate(reversed(positions)))
    assert all((text[p-6:p-1]==text[-6:-1])==(tail==name) for p,name in zip(positions,names))
    return text

# Independent scorer: official causal attention matrices, a combined OV map,
# and pointer bilinears on unshifted states. First term from the previous row;
# second term local. No K-shift or attention implementation taken from the worker.
def norm(x):return F.rms_norm(x,(128,),eps=1e-6)
def ff(x,layer):
    return x+F.linear(F.relu(F.linear(norm(x),W[f'layers.{layer}.first'])),W[f'layers.{layer}.second'])
def end(x):return norm(ff(x,1))
OV={f'layers.{l}.heads.{h}':W[f'layers.{l}.heads.{h}.o']@W[f'layers.{l}.heads.{h}.v'] for l,h in it.product(range(2),repeat=2)}
pairmaps=[(q.T@k)/math.sqrt(128) for q,k in zip(W['pointer.q'].chunk(2),W['pointer.k'].chunk(2))]
def bilinear(q,row):
    def score(M):return torch.bmm(row,(q@M)[:,:,None]).squeeze(2)
    return F.pad(score(pairmaps[0])[:,:-1],(1,0)),score(pairmaps[1])
errors=defaultdict(float);nchecks=0

def check(tag,a,b):
    err=(a-b).abs().max().item();assert err<1e-10,(tag,err);errors[tag]=max(err,errors[tag])

rnd=F.normalize(torch.randn((128,128),generator=torch.Generator().manual_seed(12207)),dim=1)

def replay(texts,donors=None,verify=False,controls=None):
    global nchecks
    z=tokens(texts);B,L=z.shape; ar=torch.arange(B)
    nc=z==newline;tc=z==tilde
    follows=F.pad(z[:,:-1]==stop,(1,0),value=False)
    n=nc&follows; t=tc&follows; use=n|t
    assert n.any(1).all() and t.any(1).all()
    idx=torch.arange(L).expand(B,L)
    first=torch.where(use,idx,L).min(1).values; last=torch.where(use,idx,-1).max(1).values
    D={}
    def mass(A,mask):return (A*mask).sum(-1)
    def cond(score):return mass(score.masked_fill(~use,-torch.inf).softmax(1),n)
    def metrics(name,score):
        dist=score.softmax(1); restricted=score.masked_fill(~use,-torch.inf).softmax(1)
        v=mass(restricted,n); D[name]=v
        for suf,mask in [('N',n),('T',t),('Cov',use),('AllN',nc),('AllT',tc)]:D[name+suf]=mass(dist,mask)
        D[name+'All']=mass(dist,nc)/mass(dist,nc|tc)
        D[name+'Win']=.5+.5*torch.sign(v-.5)
        D[name+'TopN']=n[ar,restricted.argmax(-1)].double()
        D[name+'First']=restricted[ar,first];D[name+'Last']=restricted[ar,last]
    x=m.embed[z]
    for layer in [0,1]:
        u=norm(x)
        for h in [0,1]:
            hid=f'layers.{layer}.heads.{h}'
            att=m._scores(u,hid,h)
            value=F.linear(u,OV[hid]); w=torch.bmm(att.softmax(2),value)
            if layer==1 and h==1:break
            x=x+w
        if layer==0:x=ff(x,0)
    # x has every residual preceding L1H1; w is the complete projected write.
    posH=W['position.1'][L-1,:L];posP=W['position.2'][L-1,:L]
    a=att[:,-1]; metrics('H',a)
    stock=end(x+w); off=end(x)
    def scores(q,history):return sum(bilinear(q,history))+posP
    stockQ=stock[:,-1]; cutQ=off[:,-1]; s=scores(stockQ,stock)
    metrics('P',s)
    dQ=scores(cutQ,stock); dK=scores(stockQ,off); neither=scores(cutQ,off)
    D['minusQ']=cond(dQ);D['minusK']=cond(dK);D['off']=cond(neither)
    vocab=F.linear(stockQ,m.unembed,W['bias'][L-1]);
    # Two partitions of a Gibbs distribution. The vocabulary stays frozen.
    def total(score,v):
        g=torch.sigmoid(score.logsumexp(1)-v.logsumexp(1)); copy=score.softmax(1)*g[:,None]
        return g,copy,((1-g[:,None])*v.softmax(1)).scatter_add(1,z,copy)
    for key,mat in [('mix',s),('qOff',dQ),('kOff',dK)]:
        g,cp,p=total(mat,vocab)
        D['budget' if key=='mix' else key+'Budget']=g
        D[key+'N']=p[:,newline];D[key+'T']=p[:,tilde]
    if verify:
        nchecks+=B
        for tag,model,scr,state in [('stock',m,s,stockQ),('zero',zero,neither,cutQ)]:
            c={};lp=model.forward(z,c)[:,-1]
            _,cp,p=total(scr,F.linear(state,m.unembed,W['bias'][L-1]))
            check(tag+' logp',lp,p.log());check(tag+' copy',c['copy'][:,-1],cp)
            check(tag+' H',a.softmax(1),c[head][:,-1]); check(tag+' share',mass(cp,n)/mass(cp,use),cond(scr))
            assert not c['copy'].triu(1).any() and not c[head].triu(1).any()
        hybrid=stock.clone();hybrid[:,-1]=cutQ
        check('final K sham',scores(stockQ,hybrid)[:,:-1],s[:,:-1])
    # Local position ablations, with one propagated query change.
    D['count']=n.sum(1).double()/use.sum(1);D['Hpos']=cond(posH.expand_as(s));D['Ppos']=cond(posP.expand_as(s))
    D['Hflat']=cond(a-posH);D['Pflat']=cond(s-posP)
    flat=torch.bmm((a-posH).softmax(1)[:,None],value).squeeze(1)
    D['PviaHflat']=cond(scores(end(x[:,-1]+flat),stock))
    for pth,opp in [('Q','K'),('K','Q')]:
        D['gain'+pth]=D['P']-D['minus'+pth];D['restore'+pth]=D['minus'+opp]-D['off']
        D['sym'+pth]=(D['gain'+pth]+D['restore'+pth])*.5
        D[pth.lower()+'Net']=.5*(torch.sign(D['P']-.5)-torch.sign(D['minus'+pth]-.5))
    D['int']=D['P']+D['off']-D['minusQ']-D['minusK']
    check('split',D['symQ']+D['symK'],D['P']-D['off'])
    unit=(idx==first[:,None]).double()
    assert (unit.sum(1)==1).all()
    D['stockBoost']=cond(s+unit);D['qminusBoost']=cond(dQ+unit)
    for name,ids in (donors or {}).items():
        assert torch.equal(ids[ids],ar)
        if name=='rev':
            check('same pre-cue',w[ar,first-1],w[ids,first-1])
            assert torch.equal(z[~use],z[ids][~use]) and torch.equal(z[use].reshape(B,-1).flip(1),z[ids][use].reshape(B,-1))
        else:
            assert torch.equal(z[use],z[ids][use]) and torch.equal(z[:,-6:],z[ids,-6:]) and torch.equal(z.sort(1).values,z[ids].sort(1).values)
        patched=end(x+w[ids]);pq=patched[:,-1]
        for label,newq,newk in [('Q',pq,stock),('K',stockQ,patched),('Both',pq,patched)]:
            a2=cond(scores(newq,newk));D[name+label]=a2
            if (ids==ar).any():check(name+label+' identities',a2[ids==ar],D['P'][ids==ar])
    # Extra individual score diagnostics; split the two halves before pooling by class.
    for name,mask in [('N',n),('T',t)]:
        D['score'+name]=mass(s-dK,mask)
        D['scoreStop'+name]=mass(bilinear(stockQ,stock-off)[0],mask)
    D['NboostK']=cond(dK+n.double()); D['NboostQ']=cond(dQ+n.double())
    if controls is not None:
        # Direct older-minus-newer logit with a single vector per direction across the whole panel.
        donor=donors['rev']; delta=w[donor,-1]-w[:,-1]
        assert (last>first).all()
        def random_patch(base,displacement,sign):
            qalt=end(base[:,None]+(displacement.norm(dim=1)*sign)[:,None,None]*rnd)
            contrast=(stock[ar,first-1]-stock[ar,last-1])@pairmaps[0].T+(stock[ar,first]-stock[ar,last])@pairmaps[1].T
            return torch.sigmoid(torch.bmm(qalt,contrast[:,:,None]).squeeze(2)+ (posP[first]-posP[last])[:,None])
        polarity=torch.where(n[ar,first],1.,-1.)
        controls.append(torch.stack((random_patch(x[:,-1],w[:,-1],torch.ones(B)),random_patch(x[:,-1]+w[:,-1],delta,polarity)),dim=1))
    return D

panel={}; control_chunks=[]
rows=list(csv.DictReader((rd/'cells.tsv').open(),delimiter='\t'))
bykey={(r['gap'],r['order'],int(r['repeat'])):r for r in rows}
colnames=list(rows[0])[5:]; worst=0; comparisons=0
assert len(bykey)==len(rows)==200 and len(colnames)==57
for gap in ['short','long']:
    for k in range(2,5):
        for pattern in map(''.join,it.product('NT',repeat=k)):
            if len(set(pattern))!=2 or pattern>pattern[::-1]:continue
            orientations=sorted({pattern,pattern[::-1]})
            for j in range(k+1):
                partner=k-j+1 if j else 0
                if j>partner:continue
                comb=list(it.product(orientations,sorted({j,partner})))
                acc=defaultdict(list)
                def ix(flip,mirror):
                    return torch.tensor([a*len(comb)+comb.index((o[::-1] if flip else o,k-i+1 if mirror and i else i)) for a in range(32) for o,i in comb])
                perm={'rev':ix(True,False),'match':ix(False,True)}
                for seq in range(0,256,32):
                    texts=[construct(row,gap,o,index) for row in frames[seq:seq+32] for o,index in comb]
                    d=replay(texts,perm,seq==0, control_chunks if (gap,k,j)==('short',2,0) else None)
                    for c,x in d.items(): acc[c].append(x.reshape(-1,len(comb)))
                mat={c:torch.cat(ls) for c,ls in acc.items()}
                for col,(o,index) in enumerate(comb):
                    key=(gap,o,index); assert key not in panel
                    dd=panel[key]={c:v[:,col] for c,v in mat.items()};row=bykey[key]
                    assert row['matched_sign']==(o[index-1] if index else '-') and int(row['frames'])==256
                    for c in colnames:
                        diff=abs(float(dd[c].mean())-float(row[c]));worst=max(worst,diff);comparisons+=1
                        assert diff<=5.001e-10,(key,c,diff)
        report('reproduced',gap,'k',k,'cumulative cells',len(panel),'elapsed %.2fs'%(time.monotonic()-start))
assert panel.keys()==bykey.keys()
report('cells.tsv full RERUN',len(panel),'cells',len(colnames),'columns',comparisons,'means worst rounding error',worst,'prefixes',sum(len(v['H']) for v in panel.values()),'length 42 lags nearest 6 / 13')
# Calculate unobserved reciprocal endings and the E control, keeping the originals above.
extra={}
for o in ['NT','TN']:
    for hist,final in [('CD','C'),('DC','C'),('DC','E')]:
        parts=[replay([construct(row,'short',o,0,(hist,final)) for row in frames[i:i+32]],verify=(i==0)) for i in range(0,256,32)]
        extra[o,hist,final]={c:torch.cat([v[c] for v in parts]) for c in ['H','P','off','minusQ','minusK']}
# First mixed and older-minority events from strictly left contexts. Scores measured at current stop, no future follower.
select=defaultdict(list)
for pid,page in enumerate(pages):
    flags=set()
    for dot in re.finditer('。',page):
        prefix=page[:dot.end()]
        order=''.join('T' if ch=='~' else 'N' for ch in re.findall('。([~\n])',prefix))
        if len(set(order))!=2:continue
        if 'first' not in flags:
            assert min(Counter(order).values())==order.count(order[-1])==1
            select['first'].append((prefix,pid,order));flags.add('first')
        for marker in 'NT':
            if marker!=order[-1] and 2*order.count(marker)<len(order) and marker not in flags:
                select[marker].append((prefix,pid,order));flags.add(marker)
natural={}
for tag,records in select.items():
    ordered=sorted(records,key=lambda r:len(r[0]));assert len(set(r[1] for r in ordered))==len(ordered)
    batches=[]
    for _,group in it.groupby(ordered,key=lambda r:len(r[0])):batches.append(replay([r[0] for r in group],verify=True))
    natural[tag]={c:torch.cat([v[c] for v in batches]) for c in ('H','P','minusQ','minusK')}
    natural[tag]['NT']=torch.tensor([r[2]=='NT' for r in ordered]);report('source 2048',tag,len(ordered),'NT',natural[tag]['NT'].sum().item())
# Save only scalar statistics per prefix, no network weights/states or text copies.
flat={'null':torch.cat(control_chunks).reshape(256,2,2,128)}
for source,group in [('primary',panel),('cross',extra),('natural',natural)]:
    for key,d in group.items():
        label='_'.join(map(str,key)) if isinstance(key,tuple) else key
        for c,v in d.items():flat[source+'_'+label+'_'+c]=v.clone()
torch.save(flat,'stats.pt')
report('stats.pt sha256',sha('stats.pt'))
report('stock + zero-O API checks on',nchecks,'prefixes; tolerance 1e-10')
for name,diff in sorted(errors.items()):report('max abs',name,'%.3e'%diff)
assert lock('END')==before
report('Independent model, control setup, frame and whole-table checks PASS elapsed %.2fs'%(time.monotonic()-start))
log.close()
