"""D63 independent verifier. Input is the canonical sampler output from generate.py.
Treat every old cue as an edge (query, earlier position). Avoid the archived
masked-window code. Score directly with folded bilinear forms, checked against
canonical probabilities. No archived analysis imported for the measurements.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from hashlib import sha256
import json, math, re, os
sys.path.insert(0,str(Path.cwd().parents[1]))
from tools.common import load, WDIR, Daughter
import torch as t
from torch.nn.functional import normalize
sys.stdout.reconfigure(line_buffering=True)
t.set_num_threads(1)
t.set_grad_enabled(False)
t.set_default_dtype(t.float64)
source=Path('../20261225-xmas-D63')
prior=Path('../20261225-neon1-D50')
report=(source/'output.txt').read_text()
lines=report.splitlines()
D50=(prior/'output.txt').read_text().splitlines()
weights=Path(WDIR)/'model.safetensors'
sha=lambda f:sha256(Path(f).read_bytes()).hexdigest()
start=sha(weights)
print('D63-brief-v independent rerun. Prereg:',sha('PREREG.md'))
print('weights PRE',start,'threads',t.get_num_threads(),'nice',os.nice(0))
assert start=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90' and os.nice(0)>=15 and t.get_num_threads()==1
m=load(threads=1)
W=m.W
V=len(m.vocab)
D=W['descriptors']
d,V2=D.shape
assert D.device.type=='cpu' and D.dtype==t.float64 and d==128 and V2==V==384
poems=json.loads(Path('ids.json').read_text())
corpus_key=sha256(','.join(map(str,sum(poems,[]))).encode()).hexdigest()
assert corpus_key==re.search('corpus_ids_sha256 +: (\u005b0-9a-f\u005d+)',report)[1]
ids=t.tensor(poems)[:,:80]; B,T=ids.shape
assert (B,T)==(400,80)
print('400 poems, stock, ~, n=80, temp 0.85, seeds 50001..50400, positions 20..79. corpus',corpus_key)

# Independently read memberships from the disclosed TSV. Re-encode the entire
# sound block to confirm every member/feature against stock, not just counts.
file=Path('Sources/descriptor-sheet/sheet.tsv')
ty=t.zeros((V,96)); snd=t.zeros((V,32)); seen=set()
for x in file.read_text().splitlines():
    if x.startswith('#') or not x:continue
    ch,_,tags,phones=x.split('\t')
    i=m.id[{'⏎':'\n','␣':' '}.get(ch,ch)]
    assert i not in seen
    seen.add(i)
    for j in tags.split(',') if tags else []: ty[i,int(j)]=1.
    for y in phones.split():
        r,v=y.split(':');snd[i,int(r)-96]=float(v)
assert len(seen)==384
isCH=snd[:,31]==0
chrow=t.where(isCH)[0]
sign=t.where(~isCH)[0]
primary=snd[:,:19]==1
assert set(m.vocab[i] for i in sign)==set('~＊。，？！\n ')
assert int(isCH.sum())==376 and int(primary.sum())==372 and primary.sum(1).max()==1
special=isCH & ~primary.any(dim=1)
assert set(m.vocab[i] for i in t.where(special)[0])==set('兒而耳二') and (snd[special,1]==0.6).all() and (snd[special,4]==0.48).all()
cls=t.where(isCH,96+primary.long().argmax(1),-1);cls[special]=115
assert [cls[m.id[x]].item() for x in '時詩月']==[100,100,98]
print('Illustration on stock-checked sheet: 時 100, 詩 100, 月 98; Chinese 376, signs 8, er class 兒而耳二.')
ref=(snd[isCH].sum(0)+snd[sign].mean(0))/(len(chrow)+1)
rec=normalize(snd-ref,dim=1)/2
err=(rec-rec.mean(0)-D[96:].T).abs().max().item()
print('TSV sound -> descriptors reconstruction max error',err)
assert err<1e-6
source_tag=(D[:96]-D[:96].amin(dim=1,keepdim=True)>.05).T
mismatch=(source_tag!=ty.bool()).sum().item()
print('binary tag source threshold vs TSV: different entries',mismatch)
if mismatch: print('TAG WARNING:',t.nonzero(source_tag!=ty.bool()).tolist()[:30])
shared=ty@ty.T

# A flattened list of query -> predecessor positions for 20..79. Group by
# query id. j=0 is allowed to win in top position but lacks a predecessor.
Q=B*T
q=t.arange(Q).view(B,T)[:,20:].flatten()
b,tpos=q//T,q%T
grid_coord=t.tril_indices(T,T,offset=-1)
qi,j=grid_coord[:,grid_coord[0]>=20]
eid=(t.arange(B)[:,None]*T+qi).flatten()
j=j.repeat(B)
a=ids.flatten()[eid];c=ids[eid//T,j]
def reduce(idx, values=None, num=Q):
    if values is None:return t.bincount(idx,minlength=num)
    return t.zeros(num).index_add_(0,idx,values)
repeated=reduce(eid[a==c])>0
sub=repeated[eid] & isCH[a] & isCH[c] & a.ne(c)
eid=eid[sub]; j=j[sub]; a=a[sub]; c=c[sub]
same=cls[a]==cls[c]
# Edge = copy candidate j+1 whose cue is at j.
edge_idx=eid*T+(j+1)
class_partition=cls[ids.flatten()]
particle=t.tensor([z in '了呢啊呀嗎吧啦嘛也兮的著過麼' for z in m.vocab])[ids.flatten()]

def weights_for(mask):
    yes=mask & same; no=mask & ~same
    left=reduce(eid[yes]); right=reduce(eid[no])
    use=(left>0)&(right>0)
    u=yes.double()/left[eid].clamp_min(1);v=no.double()/right[eid].clamp_min(1)
    return use,u,v
use,pos,neg=weights_for(t.ones_like(same))
ex97=use & (class_partition!=97)
assert use.sum()==7822 and ex97.sum()==4724 and (ex97 & ~particle).sum()==4418
ind_ch=repeated & (class_partition>=0); ind_sp=repeated & ~ind_ch
assert (int(repeated.sum()),int(ind_ch.sum()),int(ind_sp.sum()))==(17370,10828,6542)
print('Selected queries:',int(repeated.sum()),'CH',int(ind_ch.sum()),'sign',int(ind_sp.sum()),'D3',int(use.sum()),'CH miss candidates in D3',int(use[eid].sum()))

# Contract each Q/K matrix pair first; apply a column shift on the score
# matrix, not on any key tensor. OV is similarly folded independently.
def forms(name):
    q=W[name+'.q'];k=W[name+'.k']
    return tuple(u.T@v/math.sqrt(d) for u,v in zip(q.chunk(2),k.chunk(2)))
bilinear={n[:-2]:forms(n[:-2]) for n in W if n.endswith('.q')}
ov={n[:-2]:W[n].T@W[n[:-2]+'.o'].T for n in W if n.endswith('.v')}
mask=t.ones((T,T),dtype=t.bool).triu(diagonal=1)
position=[W[f'position.{i}'][:T,:T].masked_fill(mask,float('-inf')) for i in range(3)]
def norm(h):return h*t.rsqrt((h*h).sum(-1,keepdim=True)/d+1e-6)
def raw(h,name):
    prev,now=bilinear[name]
    s=(h@now)@h.transpose(-1,-2)
    s[:,:,1:]+=(h@prev)@h[:,:-1].transpose(-1,-2)
    return s

def model(embed,xx):
    h=embed[xx]
    for L in range(2):
        y=norm(h)
        for head in range(2):
            n=f'layers.{L}.heads.{head}'
            att=(raw(y,n)+position[head]).softmax(-1)
            h=h+(att@y)@ov[n]
        h=h+(norm(h)@W[f'layers.{L}.first'].T).clamp_min(0)@W[f'layers.{L}.second'].T
    return raw(norm(h),'pointer')

def evaluate(removed,check=False):
    desc=D.clone(); desc[list(removed)]=0
    embed=(desc.T@W['input.meaning'].T)+W['input.word'].T
    if check:
        reference=Daughter({k:(desc if k=='descriptors' else v).clone() for k,v in W.items()},dict(config=m.c,vocab=m.vocab))
        if len(removed)==32:
            assert (desc!=D).sum()==12288 and t.equal(desc[:96],D[:96]) and not desc[96:].any()
        assert t.allclose(embed,reference.embed,rtol=0,atol=1e-14)
    maxerr=0.; all_best=[]; all_raw=[]
    for xx in ids.split(25):
        s=model(embed,xx)
        best=(s+position[2]).argmax(2)
        if check:
            cache={};reference.forward(xx,cache)
            cp=cache['copy']
            assert t.equal(best,cp.argmax(2))
            # Within a single query, subtract candidate 0 to remove the shared log normalizer.
            gap=cp.log()-(s+position[2]); maxerr=max(maxerr,float((gap-gap[:,:,:1])[:,~mask].abs().max()))
        all_best.append(best);all_raw.append(s)
    if check:
        print('vs canonical all causal logits up to additive query constant, rows removed',len(removed),'max error',maxerr,'all pointer argmax identical')
        assert maxerr<1e-11
    best=t.cat(all_best)
    is_hit=((best>0)&(ids.gather(1,(best-1).clamp_min(0))==ids)).flatten()
    vals=t.cat(all_raw).flatten()[edge_idx]
    return is_hit,reduce(eid,vals*(pos-neg)),vals,best

def trio(mask,s,z):
    val=t.stack([s.double(),z.double()])[:,mask].mean(1).tolist()
    return (*val,val[1]-val[0])

def compare_to(line,terms):
    expected=lines[line-1]
    print('D63 L'+str(line),*terms)
    assert all(s in expected for s in terms), (terms,expected)
print('Phase 1. Direct content logits (both key halves); exact winner uses position bias too.')
h0,v0,edges0,best0=evaluate([],True)
h1,v1,edges1,best1=evaluate(range(96,128),True)
for name,test,n,ln,counts in [('CH',ind_ch,3,30,(8791,8588)),('all',repeated,2,33,(14106,13932)),('sign',ind_sp,3,34,(5315,5344))]:
    x,y,z=(value*100 for value in trio(test,h0,h1))
    total=int(test.sum()); before,after=(int(h[test].sum()) for h in (h0,h1))
    assert (before,after)==counts
    compare_to(ln,[f'{total:,}',f'{before:,}/{total:,}',f'{after:,}/{total:,}',f'{x:.{n}f}%',f'{y:.{n}f}%',f'{z:+.{n}f} pp'])
    if name=='CH':ch_shift=z
for lab,ok,ln in [('all',use,48),('not 97',ex97,49),('not 97 and not particles',ex97 & ~particle,50),('97',use & (class_partition==97),51),('not particles',use & ~particle,52)]:
    vals=trio(ok,v0,v1)
    compare_to(ln,[f'n={int(ok.sum())}']+[f'{v:+.4f}' for v in vals])
    if lab=='all':cue_shift=vals[-1]
    if ln in (49,50):assert f'{vals[-1]:+.2f}'=='-0.25'
for rows in [range(96,115),range(115,128)]:
    h,v,_,_=evaluate(rows)
    compare_to(31,[f'{rows[0]}-{rows[-1]}',f'{100*trio(ind_ch,h0,h)[2]:+.3f} pp'])
    compare_to(53,[f'{rows[0]}-{rows[-1]}',f'{trio(use,v0,v)[2]:+.4f} nats'])
# Match squared Frobenius norm by closest prefix. Recompute from actual rows.
ctrl=[]
for k in range(20):
    g=t.Generator().manual_seed(50900+k)
    order=t.randperm(96,generator=g).tolist()
    goal=float(D[96:].square().sum())
    nbest=min(range(1,97),key=lambda n:abs(float(D[order[:n]].square().sum())-goal))
    chosen=order[:nbest]
    h,v,_,_=evaluate(chosen)
    ratio=math.sqrt(float(D[chosen].square().sum())/goal)
    exact_change=100*trio(ind_ch,h0,h)[-1]; score_change=trio(use,v0,v)[-1]
    print('control',k,'rows',nbest,f'ratio {ratio:.4f} CH {exact_change:+.5f} cue {score_change:+.6f}')
    ctrl.append((exact_change,score_change))
for i,target in enumerate([ch_shift,cue_shift]):
    ge=sum(abs(row[i])+1e-12>=abs(target) for row in ctrl)
    print('CH' if i==0 else 'cue',f'{ge}/20 absolute controls >= sheet; p_ctrl={(ge+1)/(len(ctrl)+1):.4f}')
    assert ge==(1 if i==0 else 0)
print('Phase 1 anchor reproduced, including control ranks.')

# Phase 2: evaluate on each edge, aggregate before weighting queries. No
# positional scores or live hidden states in these tests. Include companions.
def cos(X):
    u=normalize(X,dim=1);return u@u.T
def score(X):
    u=norm(X);return (u@bilinear['pointer'][0])@u.T
own=W['input.word'].T
tag_proj=D[:96].T@W['input.meaning'][:,:96].T
snd_proj=D[96:].T@W['input.meaning'][:,96:].T
parts=[cos(D[:96].T),cos(D[96:].T),cos(own),cos(m.embed),cos(own+tag_proj),score(m.embed),score(own+tag_proj),score(own),score(tag_proj),score(snd_proj)]
labels=['tag cosine','sound cosine','input.word cosine','stock cosine','stripped cosine','stock direct','stripped direct','input.word direct','tag direct','sound direct']
ix,iy=t.where(isCH[:,None]&isCH[None,:]&~t.eye(V,dtype=t.bool))
match=(cls[ix]==cls[iy]);print('ordered pairs',f'{len(ix):,}',f'same {int(match.sum()):,} different {int((~match).sum()):,}')
assert (len(ix),int(match.sum()),int((~match).sum()))==(141000,7500,133500)
contrasts=[];observed=[]
for idx,S in enumerate(parts):
    by_edge=S[a,c]
    gr=reduce(eid,by_edge*pos);go=reduce(eid,by_edge*neg)
    contrasts.append(gr-go)
    u=S[ix,iy]
    for is_pure,(r,o) in enumerate([(float(gr[use].mean()),float(go[use].mean())),(float(u[match].mean()),float(u[~match].mean()))]):
        vals=[f'{x:+.4f}' for x in (r,o,r-o)]
        ln63=(90 if is_pure else 78)+idx;ln50=(204 if is_pure else 193)+idx
        print(labels[idx],'all pairs' if is_pure else 'poem events',f'D63 L{ln63} D50 L{ln50}',*vals)
        for line in [lines[ln63-1],D50[ln50-1]]:
            assert re.findall(r'[+-]\d+\.\d{4}',line)[:3]==vals,(line,vals)
        if is_pure:observed.append(r-o)
        else:assert f'{r-o:+.6f}' in lines[ln63-1]

# Check what the archived tag control actually conditions on.
for tag_name,tagmat in [('D63 threshold',source_tag.double()),('sheet.tsv',ty)]:
    common=(tagmat@tagmat.T)[a,c]
    avg=[float(reduce(eid,common*x)[use].mean()) for x in (pos,neg)]
    print(tag_name,'shared tags',*(f'{val:.3f}' for val in avg))
    if tag_name=='D63 threshold':compare_to(102,[f'{val:.3f}' for val in avg])
    sets=[]
    for k,condition in enumerate([common==0,common>=1]):
        submask,w1,w2=weights_for(condition);sets.append(submask)
        x,y,z=trio(submask,*(reduce(eid,s*(w1-w2)) for s in (edges0,edges1)))
        print(tag_name,'at least one' if k else 'none',int(submask.sum()),*(f'{val:+.4f}' for val in (x,y,z)))
        if tag_name=='D63 threshold':compare_to(103+k,[str(int(submask.sum()))]+[f'{val:+.4f}' for val in (x,y,z)])
    print('overlap (same query qualifies with both partitions)',int((sets[0]&sets[1]).sum()))
print('Phase 2 reproduced, including all rounded cells of D50 E2(a),(b) and both overlap strata.')

# D50 target-side claim referenced by candidate, distinct from the D63 tests.
for label,best,expect in [('stock',best0,(91,1181)),('stripped',best1,(92,1230))]:
    n=nr=0
    for seq,win in zip(ids.tolist(),best.tolist()):
        last={}
        for ti,token in enumerate(seq):
            previous=last.get(token);last[token]=ti
            if previous is None or ti<20: continue
            j0=win[ti]
            if j0>0 and seq[j0-1]==token:continue
            target,picked=seq[previous+1],seq[j0]
            if target==picked or not(isCH[target] and isCH[picked]): continue
            n+=1;nr+=int(cls[target]==cls[picked])
    print('D50 target side, verifier check only',label,nr,n,f'{100*nr/n:.2f}%')
    assert (nr,n)==expect

print('Verifier-only dependence and negative controls. Not original D63 gates.')
# Resample whole poems together; not evidence on other checkpoints or settings.
boot=t.Generator().manual_seed(630111)
rep=t.randint(B,(1999,B),generator=boot)
for label,vals,mask0 in [('CH hit pp',100*(h1.double()-h0.double()),ind_ch),('D3 strip',v1-v0,use),('D3 strip class 97',v1-v0,use&(class_partition==97)),('D3 strip ex97',v1-v0,ex97)]+[(labels[k],contrasts[k],use) for k in [2,7,9]]:
    totals=(vals*mask0).reshape(B,T).sum(1);counts=mask0.reshape(B,T).sum(1)
    sample=totals[rep].sum(1)/counts[rep].sum(1)
    lo,hi=t.quantile(sample,t.tensor([.025,.975])).tolist()
    print(label,'paired poem bootstrap 95% interval 1999 draws',f'[{lo:+.6f}, {hi:+.6f}]')
# Permute class labels among the Chinese types, not positions or individual
# pair observations. Each rerandomization keeps class sizes and the matrices.
g=t.Generator().manual_seed(630112)
chs=cls[chrow]
mat=t.stack([parts[k][chrow][:,chrow] for k in (2,7,9)])
upper=t.triu_indices(len(chrow),len(chrow),1)
flat=mat[:,upper[0],upper[1]]+mat[:,upper[1],upper[0]]
all_sum=flat.sum(1)
ctrl=[]
for _ in range(999):
    rc=chs[t.randperm(len(chrow),generator=g)]
    keep=rc[upper[0]]==rc[upper[1]]
    tot=flat[:,keep].sum(1)
    ctrl.append(tot/7500-(all_sum-tot)/133500)
for k,null in zip([2,7,9],t.stack(ctrl).T):
    lo,hi=t.quantile(null,t.tensor([.025,.975])).tolist(); large=int((null.abs()>=abs(observed[k])).sum())
    print(labels[k],f'pure-pair observed {observed[k]:+.6f} vs permuted classes central 95% [{lo:+.6f}, {hi:+.6f}] absolute exceedances {large}/999')
print('No exchangeability of tag drops or model histories assumed. Permutations check measurement sensitivity, not training intent.')
clean=load(threads=1)
assert sha(weights)==start=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90', (sha(weights),start)
assert all(t.equal(clean.W[k],v) for k,v in W.items()), [k for k,v in W.items() if not t.equal(clean.W[k],v)]
print('weights POST',sha(weights),'stock memory identical')
print('INDEPENDENT RECOMPUTATION COMPLETE')
