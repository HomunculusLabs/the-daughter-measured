"""D120-v independent fixed-page evaluation. No D120/D73 imports, no model files written."""
import sys
sys.dont_write_bytecode=True
import time, math, csv, os, hashlib, itertools, unicodedata, copy, re
from pathlib import Path
from collections import defaultdict
import torch as t
from torch.nn.functional import linear as lin
sys.path.insert(0,str(Path('../../tools').resolve()))
from common import load, WDIR

t.set_default_dtype(t.float64)
t.set_grad_enabled(False)
start=time.monotonic()
R=Path('../20261227-burn-D120'); P=Path('../20261225-burn-D73'); D=Path('../20261224-wave2-D15')
logf=open('model.txt','w',buffering=1)
def say(*args):
    print(*args,file=logf);print(*args,flush=True)
def digest(f): return hashlib.sha256(f.read_bytes()).hexdigest()
checks=defaultdict(float)
def check(key,a,b,tol=1e-9):
    err=float((a-b).abs().amax()); assert err<tol,(key,err);checks[key]=max(err,checks[key]);return err
wfile=Path(WDIR)/'model.safetensors'; digest0=digest(wfile); p0=digest(Path('PREREG.md'))
assert digest0=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
say('D120-v begin: weights',digest0,'verifier PREREG',p0)
m=load(threads=1); W=m.W; words=m.vocab; vocab=len(words); desc=W['descriptors']; width=desc.size(0); T=80
say('torch',t.__version__,'device',desc.device,'dtype',desc.dtype,'nice',os.nice(0),'threads',t.get_num_threads())
assert desc.device.type=='cpu' and t.get_num_threads()==1 and vocab==384 and width==128

def rows(f):
    with f.open() as fi: return list(csv.DictReader(fi,delimiter='\t'))

def pages(f):
    texts=[s.replace('␠',' ').replace('⏎','\n') for s in f.read_text().splitlines()]
    ids=t.tensor([[m.id[c] for c in p] for p in texts]);assert ids.shape==(1536,T+1)
    assert (ids[:,0]==m.id['~']).all() and not (ids==m.id['＊']).any()
    return texts,ids
# Rebuild matches using model-inferred frequencies (integer ratios) and independently identified Han.
han=t.tensor([unicodedata.name(c,'').startswith('CJK UNIFIED IDEOGRAPH') for c in words]); nonhan={words[i] for i in t.where(~han)[0]}
assert nonhan==set('~＊。\n，？！ '),nonhan
bits=[{j for j,v in enumerate(x[:96]) if v>0} for x in desc.T.tolist()]
labels=[max(range(96,115),key=lambda j:x[j]) for x in desc.T.tolist()]
assert all(sum(z==max(x[96:115]) for z in x[96:115])==1 for i,x in enumerate(desc.T.tolist()) if han[i])
# The smaller of the two zero-count characters sets log(count+1) = 0.
cc=(W['bias'][0]-W['bias'][0].min()).exp().round().long().tolist()
assert sum(cc)-vocab==57330 and sum(x==1 for x in cc)==2
for i,s in enumerate((D/'sheet.tsv').read_text().splitlines()[1:]):
    c,n,b,sound=s.split('\t');assert words[i]=={'⏎':'\n','␣':' '}.get(c,c) and int(n)==cc[i] and bits[i]=={int(k) for k in b.split(',') if k}
    if han[i]:
        soundmap={int(j):float(z) for j,z in (f.split(':') for f in sound.split())}
        assert labels[i]==max(range(96,115),key=lambda j:soundmap.get(j,0.))
edges=[]
for i,j in itertools.combinations(t.where(han)[0].tolist(),2):
    if len(bits[i]^bits[j])<=1 and 2*max(cc[i],cc[j])<=3*min(cc[i],cc[j]):
        edges.append((len(bits[i]^bits[j]),abs(math.log(cc[i]/cc[j])),i,j))
used=set();dy=[]
for size,gap,i,j in sorted(edges):
    if {i,j}.isdisjoint(used):dy.append((i,j));used.update([i,j])
record=rows(R/'matches.tsv');assert len(dy)==len(record)==56
for k,((i,j),r) in enumerate(zip(dy,record)):
    diff=bits[i]^bits[j]; sem=len(diff.intersection(range(6,58)))
    assert list(r.values())==list(map(str,[k,words[i],words[j],cc[i]-1,cc[j]-1,labels[i],labels[j],len(diff)-sem,sem,next(iter(diff),'-'),abs(math.log(cc[i]/cc[j]))]))
    if words[i]=='夕': say('Example',words[i],words[j],'counts',cc[i]-1,cc[j]-1,'rows',labels[i],labels[j],'tags',sorted(bits[i]),sorted(bits[j]))
a,b=t.tensor(dy).T; twins=t.tensor([bits[i]==bits[j] for i,j in dy]); diffrows=t.tensor([[float(s in bits[i]^bits[j]) for s in range(96)] for i,j in dy])
say('Vocabulary',vocab,'Han',int(han.sum()),'matches',len(dy),'disjoint characters',len(used),'count+1 max ratio',max(max(cc[i],cc[j])/min(cc[i],cc[j]) for i,j in dy),'exact',int(twins.sum()),'distinct finals',sum(labels[i]!=labels[j] for i,j in dy))
random=t.Generator().manual_seed(1202702)
controls={f'tag{k:02d}':sorted(t.randperm(96,generator=random).tolist()[:32]) for k in range(24)}
assert (R/'controls.tsv').read_text()==''.join(k+'\t'+','.join(map(str,v))+'\n' for k,v in controls.items())
say('Equal-length controls: all',len(controls),'subsets of 32 rows reproduced from seed 1202702')
ref=P/'confirm-stock.txt'; past,olddata=pages(ref);fresh,data=pages(R/'fresh.txt'); assert not set(past)&set(fresh)
S=1202701000
for i in (0,351,768,1299,1535):assert m.generate('~',80,temperature=.85,seed=S+i)==fresh[i],i
assert m.generate('~',80,temperature=.85,seed=20261227)+'\n'==(R/'poem.txt').read_text()
say('Stock generate() spread and separate poem.txt 20261227 confirmed. No D73 holdout text overlap.')
# Each step's sampling can be checked in parallel by forwarding its recorded prefix.
def seed_replay(lp,target,seed):
    masked=lp.clone();masked[...,1]=-t.inf; prob=(masked/.85).softmax(-1)
    for k,poem in enumerate(prob):
        rg=t.Generator().manual_seed(seed+k)
        sampled=t.cat([t.multinomial(row,1,generator=rg) for row in poem.unbind()]); assert t.equal(sampled,target[k]),('draw',seed+k)

# Use the native cache for frozen attention, pool inputs before V and O. Drop sound/finals
# by reconstructing retained values, not subtracting a saved write. Redo the second
# layer from QK halves separately. Always use the mixed prediction including copying.
def norm(x):return t.nn.functional.rms_norm(x,(width,),eps=1e-6)
H='layers.0.heads.1'; Z='layers.0.heads.0'
zero=copy.copy(m);zero.W={**W,H+'.o':t.zeros_like(W[H+'.o'])}
lag=t.arange(T)[:,None]-t.arange(T); old=lag>=4

def route(h,key,pid):
    q1,q2=lin(h,W[key+'.q']).chunk(2,-1);k1,k2=lin(h,W[key+'.k']).chunk(2,-1)
    e=q2@k2.mT
    e[:,:,1:]+=q1@k1[:,:-1].mT
    e=e/math.sqrt(width)+W['position.'+str(pid)][:T,:T]
    return e.masked_fill(lag<0,-t.inf)
def through(x,key=H):return lin(lin(x,W[key+'.v']),W[key+'.o'])
def downstream(ids,r):
    for level in (0,1):
        if level:
            h=norm(r)
            for n in (0,1):
                key='layers.1.heads.'+str(n); r=r+through(route(h,key,n).softmax(-1)@h,key)
        stem='layers.'+str(level);r=r+lin(lin(norm(r),W[stem+'.first']).clamp_min(0),W[stem+'.second'])
    h=norm(r); logits=lin(h,m.unembed)+W['bias'][:T]
    scores=t.cat((logits,route(h,'pointer',2)),dim=-1);weights=scores.softmax(-1)
    return weights[...,:vocab].scatter_add(-1,ids[:,None].expand(-1,T,-1),weights[...,vocab:])
full=m.embed; den=(full.square().sum(1,keepdim=True)/width+1e-6).sqrt(); h0=full/den
subsets={'sound':range(96,128),'final':range(96,115),'rest':range(115,128)}
retained={}
for k,rows0 in subsets.items():
    sub=desc.clone();sub[list(rows0)]=0
    retained[k]=(W['input.word']+W['input.meaning']@sub).T/den
retained['han']=t.where(han[:,None],retained['sound'],h0)
projected={}
for k,v in {'tags':list(range(96)),**controls}.items():
    projected[k]=lin(desc[v].T,W['input.meaning'][:,v])/den
check('old recomposition',retained['sound'],W['input.word'].T/den+projected['tags'])
check('rest+final vs sound',retained['rest']+retained['final'],retained['sound']+h0)

def predictions(ids,cache,base_lp,use_all,first):
    att=cache[H];f=h0[ids];far=att*old; near=att*(~old)
    check('frozen L0H1 scores',att,route(f,H,1).softmax(-1))
    nohead=full[ids]+through(cache[Z]@f,Z); complete=nohead+through(att@f)
    check('stock logP',downstream(ids,complete).log(),base_lp)
    p=downstream(ids,nohead)
    if first:check('stock explicit O zero logP',p.log(),zero.forward(ids))
    yield 'off',p
    short=nohead+through(near@f)
    yield 'old',downstream(ids,short)
    if not use_all:return
    for k,rem in retained.items():
        alt=short+through(far@rem[ids]);delta=complete-alt
        check(k+' no early change',delta[:,:4],0)
        if k=='sound':
            # A separate route, no cancellation for control scale or zero-norm test.
            fullsound=through(far@(f-rem[ids])); check('sound patch equivalent',delta,fullsound)
            mag=t.linalg.vector_norm(fullsound,dim=-1,keepdim=True)
        yield k,downstream(ids,alt)
    for k,component in projected.items():
        patch=through(far@component[ids]);s=t.linalg.vector_norm(patch,dim=-1,keepdim=True)
        assert not ((s==0)&(mag>0)).any(),k
        unit=patch/s.masked_fill(s==0,1.0); cut=unit*mag
        check('equal norms',t.linalg.vector_norm(cut,dim=-1,keepdim=True),mag)
        yield k,downstream(ids,complete-cut)

# Slots are read from complete stock lines only. Locate first/last Han between boundaries.
def classes(texts):
    result={name:t.zeros((len(texts),T),dtype=t.bool) for name in ['all','interior','end','strict']};result['all'][:,12:]=True
    for k,p in enumerate(texts):
        breaks=[j for j,c in enumerate(p) if c in '~。？！\n']
        for left,right in zip(breaks,breaks[1:]):
            places=[j for j in range(left,right-1) if p[j+1] not in '， ']
            for j in places:
                if j<12:continue
                name='end' if j==places[-1] else 'interior';result[name][k,j]=True
                if name=='interior' and j!=places[0]:result['strict'][k,j]=True
    return result
masks=classes(fresh)
# First occurrence and prefix-to-label incidence by causal matrix products.
lookup=t.tensor(labels)-96; categorical=t.nn.functional.one_hot(lookup,19).double()*han[:,None]; on=(desc[:96].T>0).double()*han[:,None]

def spans(ids):
    partner=t.arange(len(ids))^1
    first=t.full((len(ids),vocab),T,dtype=t.long)
    first.scatter_reduce_(1,ids,t.arange(T).expand_as(ids),'amin')
    unseen=(t.minimum(first,first[partner])[:,None]>t.arange(T)[None,:,None])&han
    has=(old.double()@categorical[ids]>0).double(); sign=(has-has[partner])@categorical.T
    return unseen,sign

def restricted(p,ok):
    x=p*ok;mass=x.sum(-1,keepdim=True);return x/mass,mass.squeeze(-1)

def anchor():
    by=[]
    for offset,ids in enumerate(olddata[:,:T].split(16)):
        ok,sgn=spans(ids);cache={};lp=m.forward(ids,cache)
        def metric(p):return (restricted(p,ok)[0]*sgn).sum(-1)[:,12:].reshape(len(ids)//2,-1).mean(-1)
        x=metric(lp.exp()); by.append(t.stack([x]+[x-metric(p) for _,p in predictions(ids,cache,lp,False,offset==0)],1))
    meas=t.cat(by); keys=['sound.stock','sound.off','sound.oldoff']
    arr=t.tensor([[float(r[k]) for k in keys] for r in rows(P/'pairs.tsv')]);check('D73 pair-by-pair',meas,arr)
    for key,col in zip(keys,meas.T):say('D73 anchor',key,len(col),'pairs',f'{100*col.mean():+.5f}','pp')
    assert f'{100*meas[:,1].mean():+.5f}'=='+0.48322'
anchor()
# Independently aggregate every output column, inverse-weighting the mixed probabilities
# themselves for each candidate rather than using model logit deltas.
by_page=defaultdict(list);by_vocabulary=defaultdict(lambda:t.zeros(len(dy)))

def replay(offset,batch):
    ids=batch[:,:T]; n=len(ids); ok,sgn=spans(ids); cache={};lp=m.forward(ids,cache)
    seed_replay(lp,batch[:,1:],S+offset)
    flags={name:z[offset:offset+n] for name,z in masks.items()}
    tag_conflict=old.double()@(on[ids]@diffrows.T)
    valid=ok[:,:,a]&ok[:,:,b]&((tag_conflict+tag_conflict[t.arange(n)^1])==0)
    x=sgn[:,:,a]-sgn[:,:,b]
    ps=lp.exp();ref0,mass=restricted(ps,ok)
    sa,sb=ps[:,:,a],ps[:,:,b]
    stock_A=sa/(sa+sb);sig=t.exp(.02*x)
    def put(key,y):
        z=y.double();by_page[key].append(z.reshape(n//2,-1).sum(1))
        if y.ndim==3: by_vocabulary[key]+=z.flatten(0,1).sum(dim=0)
    put('mass',mass*flags['all'])
    use={k:v[:,:,None]&valid for k,v in flags.items()}
    for name,mask in flags.items():
        prefix=name+'.'; valid_here=use[name]
        put(prefix+'n',mask);put(prefix+'stock',(sgn*ref0).sum(-1)*mask);put(prefix+'exclusive',(sgn.abs()*ref0).sum(-1)*mask)
        put(prefix+'valid',valid_here);put(prefix+'active',valid_here&(x!=0));put(prefix+'exact',valid_here&twins);put(prefix+'exactactive',valid_here&twins&(x!=0))
        put(prefix+'support',((ref0[:,:,a]+ref0[:,:,b])*valid_here).sum(-1));put(prefix+'slots_any',valid_here.any(-1))
        put(prefix+'injected',valid_here*x*(.5-1/(1+sig)))
    for label,p in predictions(ids,cache,lp,True,offset==0):
        new,m2=restricted(p,ok)
        diff=((ref0-new)*sgn).sum(-1)
        ca,cb=p[:,:,a],p[:,:,b];u=ca/sa;v=cb/sb
        D=x*(.5-u/(u+v)); nat=x*(stock_A-ca/(ca+cb))
        for name,mask in flags.items():
            q=use[name]
            put(name+'.D73.'+label,diff*mask)
            put(name+'.bal.'+label,q*D);put(name+'.nat.'+label,q*nat);put(name+'.twins.'+label,(q&twins)*D)
        if label=='sound':
            put('interior.plus',use['interior']*x*(.5-u/(u+v*sig)))
            put('interior.minus',use['interior']*x*(.5-v/(v+u*sig)))
for offset in range(0,len(data),16):
    replay(offset,data[offset:offset+16]);
    if (offset+16)%384==0:say('All cuts through page',offset+16,'elapsed',round(time.monotonic()-start,1))
say('Seed replay: stock ~ 80 draws T=0.85 masked; all',data.numel()-len(data),'draws match, seeds',S,'through',S+len(data)-1)
by_page={k:t.cat(v) for k,v in by_page.items()}
for file,store in [('page_pairs',by_page),('vocab_pairs',by_vocabulary)]:
    tab=rows(R/(file+'.tsv'));keys=list(store)
    assert set(tab[0])==set(keys)|{'id'} and all(int(r['id'])==j for j,r in enumerate(tab))
    original=t.tensor([[float(r[k]) for k in keys] for r in tab]); mine=t.stack(list(store.values()),1)
    err=check(file,mine,original)
    say(file,'all rows x numeric columns',*mine.size(),'compared cells',mine.numel(),'max error',err)
    # Retain independent totals only; no activations, model tensors, or texts.
    with open('check_'+file+'.tsv','w') as out:
        writer=csv.writer(out,delimiter='\t',lineterminator='\n');writer.writerow(keys);writer.writerows(mine.tolist())
for key in sorted(checks):say('max error',key,checks[key])
assert digest(wfile)==digest0 and digest(Path('PREREG.md'))==p0
say('D120-v end: weights',digest(wfile),'verifier PREREG',p0,'MODEL CHECK PASS')
