"""D189-v. Run from this directory via dpy. Independent interventions and resampling margins.
No execution/imports of the source study's tools. No sampling approximations: use all
stock mixed log probabilities against teacher-forced prefixes and replay each RNG.
"""
import sys
sys.dont_write_bytecode=True
import csv, hashlib, math, os, time, json
from collections import defaultdict
from pathlib import Path
import torch as t
sys.path.insert(0,'../../tools')
from common import WDIR,load,ROOT
from copy import copy

src=Path('../20261227-burn-D189'); old=src.with_name('20261227-burn-D120')
wfile=Path(WDIR)/'model.safetensors'
sha=lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
assert Path.cwd()==Path(__file__).resolve().parent and Path.cwd().name=='20261227-burn-D189-v'
log=open('output.txt','w',buffering=1)
def show(*a):
    print(*a,file=log); print(*a,flush=True)
t0=time.monotonic()
record=(src/'output.txt').read_text()
inputs=[wfile,Path(ROOT)/'daughter.py',Path('../../tools/common.py'),old/'fresh.txt',old/'page_pairs.tsv',old/'matches.tsv',src.with_name('20261225-burn-D73')/'core.py']
def snapshot():
    return {str(p):sha(p) for p in inputs+sorted(src.iterdir())+[Path('PREREG.md'),Path('replay.py')] if p.is_file()}
initial=snapshot()
show('D189-v | D189 output-final erasure | same-model check, independent arithmetic')
for p,h in initial.items():show('sha256 start',p,h)
assert sha(wfile)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
assert sha('PREREG.md')=='c60f98ba02730048905c53ec88f5d5b87f1aababa666b32158ad301f3ee07653'
assert sha(src/'PREREG.md')=='c4205ed1a16c3f784b2bef5879d24dcfb6d8c2b9a39bee7764f7ef901ceb63ae'
for path in inputs+[src/f for f in ('PREREG.md','analyze.py','stats189.py')]:
    for stage in ['start','end']:assert f'{stage} SHA256 {path.name} {sha(path)}' in record
for f in ('fresh.txt','page_pairs.tsv','vocab_pairs.tsv','matches.tsv','poem.txt','precision.py'):assert sha(src/f) in record
assert sha(src/'matches.tsv')==sha(old/'matches.tsv')=='d6340d0f3c2cf72f2042d8645808c196ef233ff6604e2259178898c436b22f04'
for f in ['size.py','PREREG.md','analyze.py','stats189.py','fresh.txt','page_pairs.tsv','summary.tsv','precision.py','output.txt','brief.md']:
    ts=(src/f).stat().st_mtime
    show('source mtime',f,time.strftime('%Y-%m-%d %H:%M:%S %z',time.localtime(ts)))
    if f=='PREREG.md': preregtime=ts
    elif f!='size.py': assert ts>preregtime
show('source pre/post pins match live files; PREREG precedes code and data by mtime')
t.set_default_dtype(t.float64); t.set_grad_enabled(False)
m=load(threads=1); W=m.W; D=W['descriptors']; T=80
show('torch',t.__version__,'threads',t.get_num_threads(),'device',D.device,'dtype',D.dtype,'nice',os.nice(0))
assert t.get_num_threads()==1 and D.device.type=='cpu' and D.dtype==t.float64
err=defaultdict(float)
def check(tag,x,y=0,eps=1e-9):
    e=float((x-y).abs().amax()) if x.numel() else 0.
    err[tag]=max(err[tag],e)
    assert e<=eps,(tag,e,eps)
def read(fp):
    with fp.open() as f:return list(csv.DictReader(f,delimiter='\t'))
# Belt and braces: identify characters by Unicode range; no stipulated list used for scoring.
han=t.tensor(['\u4e00'<=c<='\u9fff' for c in m.vocab]); signs={c for c,ok in zip(m.vocab,han) if not ok}
assert signs==set('~＊。\n，？！ ')
final=D[96:115].argmax(0); assert (D[96:115].max(0).values[han]>0).all()
# Recover add-one counts relative to the minimum positive pseudocount.
cp=(W['bias'][0]-W['bias'].min()).exp().round().long(); assert int((cp-1).sum())==57330
matches=read(src/'matches.tsv'); names=[r['a']+r['b'] for r in matches]
a,b=t.tensor([m.encode(pair) for pair in names]).unbind(1)
assert len(names)==56 and len(set(''.join(names)))==112 and (han[a]&han[b]).all()
DD=D[:,a]-D[:,b]; twin=(DD[:96]==0).all(0); assert twin.sum()==22
for j,r in enumerate(matches):
    i,k=int(a[j]),int(b[j]); bits=t.where((D[:96,i]>0)!=(D[:96,k]>0))[0].tolist()
    assert j==int(r['pair']) and len(bits)<=1 and ('-' if not bits else str(bits[0]))==r['extra_bit']
    assert (not bits)==bool(twin[j])
    assert sum(6<=v<=57 for v in bits)==int(r['semantic_mismatch']) and sum(not 6<=v<=57 for v in bits)==int(r['grammar_mismatch'])
    for s,idx in [('a',i),('b',k)]:
        assert int(cp[idx]-1)==int(r['c'+s]) and int(r['f_'+s])==96+int(final[idx])
    gap=abs(math.log(int(cp[i])/int(cp[k])))
    assert gap<=math.log(1.5)+1e-14 and abs(gap-float(r['loggap']))<=1e-14
    if names[j]=='夕宵':show('Example 夕 宵 counts',int(cp[i]-1),int(cp[k]-1),'dominant final rows',int(final[i]+96),int(final[k]+96),'exact tags',bool(twin[j]))
show('D120 match fields all validated; ratios <=1.5; tags <=1; pairs',len(names),'identical tags',int(twin.sum()),'distinct finals',int((final[a]!=final[b]).sum()),int(((final[a]!=final[b])&twin).sum()))
# Each character indexes indicators for whether each candidate would get a hit,
# and whether any differing tag is active. Cummax these maps along each prefix.
fa=(final[:,None]==final[a]) & han[:,None]; fb=(final[:,None]==final[b]) & han[:,None]
changes=((D[:96,a]>0)!=(D[:96,b]>0)).double()
forbid=(((D[:96].T>0).double()@changes)>0)&han[:,None]
source=t.cat([fa,fb,forbid],1).to(t.uint8)
steps=t.arange(T); delay=steps[:,None]-steps
prior1=W['position.1'][:T,:T].masked_fill(delay<0,-t.inf)
pos=prior1.softmax(-1)
# Independently normalize only the far prior at queries that have a far block.
redistribution=t.zeros_like(pos); redistribution[4:]=prior1[4:].masked_fill(delay[4:]<4,-t.inf).softmax(1)
assert (redistribution[delay<4]==0).all()
H='layers.0.heads.1'; G='layers.0.heads.0'
def norm(x):return x*t.rsqrt((x*x).sum(dim=-1,keepdim=True)/x.size(-1)+1e-6)
# Precompose a table of projected source values (isolate the removed component by subtraction).
OV={name:W[name+'.o']@W[name+'.v'] for name in [G,H,'layers.1.heads.0','layers.1.heads.1']}
value={key:norm(m.embed)@OV[key].T for key in [G,H]}
sound=(D[96:].T@W['input.meaning'][:,96:].T)*t.rsqrt(m.embed.square().mean(1,keepdim=True)+1e-6)
soundwrite=sound@OV[H].T
edited=m.unembed.T-W['output.meaning'][:,96:115]@D[96:115]
noD=D.clone(); noD[96:115].zero_()
check('directly zero final block',edited,W['output.word']+W['output.meaning']@noD)
word=W['output.word'][:,a]-W['output.word'][:,b]
def mlp(x,k):
    return x+(norm(x)@W[f'layers.{k}.first'].T).clamp_min(0)@W[f'layers.{k}.second'].T

def downstream(z):
    z=mlp(z,0); y=norm(z)
    for i in [0,1]:
        label=f'layers.1.heads.{i}'
        query=y@W[label+'.q'].T; key=y@W[label+'.k'].T
        logits=query[:,:,64:]@key[:,:,64:].transpose(-1,-2)
        logits[:,:,1:]+=query[:,:,:64]@key[:,:-1,:64].transpose(-1,-2)
        scores=logits/math.sqrt(128)+W['position.'+str(i)][:T,:T]
        attn=scores.masked_fill(delay<0,-t.inf).softmax(2)
        z=z+(attn@y)@OV[label].T
    return norm(mlp(z,1))

def groups(texts):
    # Build observations in text order. Hold positions pending until the line closes.
    rows=[]; cols=[]; strict=[]
    for i,text in enumerate(texts):
        line=[]
        for u,c in enumerate(text):
            if '\u4e00'<=c<='\u9fff':line.append(u)
            elif c in '。？！\n~':
                for j,loc in enumerate(line[:-1]):
                    if 13<=loc<=80:
                        rows.append(i); cols.append(loc-1); strict.append(j>0)
                line=[]
    return t.tensor(rows),t.tensor(cols),t.tensor(strict)

def go(folder,seed,total):
    fresh=folder==src; archive=read(folder/'page_pairs.tsv')
    if fresh:
        vref=read(folder/'vocab_pairs.tsv'); assert [r['id'] for r in vref]==names
    lines=[s.replace('⏎','\n').replace('␠',' ') for s in (folder/'fresh.txt').read_text().splitlines()]
    assert len(lines)==total==2*len(archive)
    assert all(len(s)==T+1 and s.startswith('~') and all(c in m.id and c!='＊' for c in s) for s in lines)
    show(folder.name,'~ 80 draws temperature 0.85 seeds',seed,'through',seed+total-1,'poems',total,'disjoint pairs',len(archive))
    for idx in [0,total-1]: assert lines[idx]==m.generate('~',80,temperature=.85,seed=seed+idx)
    page=defaultdict(list); vocab=defaultdict(lambda:t.zeros(len(names)))
    batch=32; draws=0
    for start in range(0,total,batch):
        texts=lines[start:start+batch]; n=len(texts)
        assert n%2==0
        allids=t.tensor([m.encode(s) for s in texts]); ids=allids[:,:-1]
        r,c,strict=groups(texts); partner=r.bitwise_xor(1); pair=r//2
        def keep(k,x):
            if x.ndim==2:
                vocab[k]+=x.double().sum(0); x=x.double().sum(1)
            page[k].append(t.zeros(n//2).index_add_(0,pair,x.double()))
        # Only inspect actual predicted-interior slots. Membership via independent union maps.
        listed=t.nn.functional.one_hot(ids,num_classes=384).to(t.uint8).cummax(1).values
        absent=han & ~(listed[r,c]|listed[partner,c]).bool()
        past=source[ids].cummax(1).values.to(t.int16)
        A,B,C=past[r,c-4].chunk(3,1); A2,B2,C2=past[partner,c-4].chunk(3,1)
        valid=absent[:,a]&absent[:,b]&((C+C2)==0)
        x=(A-B-A2+B2).double(); mult=valid*x
        masks={'all':valid,'twins':valid & twin}
        if fresh:masks['strict']=valid & strict[:,None]
        for panel,q in masks.items():
            keep(panel+'.n',q); keep(panel+'.active',q&(x!=0))
            if fresh:keep(panel+'.xx',q*x*x)
        # Layer 0 probabilities are taken from native caches on these exact inputs.
        cache={}; lp=m.forward(ids,cache)
        qk=cache[H]; base=m.embed[ids]+cache[G]@value[G][ids]
        # Teacher-forced validation of every archived RNG draw; no stochastic extrapolation.
        scores=lp.clone(); scores[:,:,1]=-t.inf
        p=(scores/.85).softmax(-1)
        for ii in range(n):
            g=t.Generator().manual_seed(seed+start+ii)
            realized=t.cat([t.multinomial(z,1,generator=g) for z in p[ii]])
            assert t.equal(realized,allids[ii,1:]),(start,ii,t.where(realized!=allids[ii,1:]))
            draws+=realized.numel()
        native={'qk':lp}
        if fresh and not start:
            other=copy(m); other.W=dict(W); other.W[H+'.q']=t.zeros_like(W[H+'.q'])
            ca={}; native['pos']=other.forward(ids,ca); check('position attention via zero-query forward',pos,ca[H])
        v=value[H][ids]; far=(delay>=4); states={}
        for route,weights in [('qk',qk),('pos',pos.expand_as(qk))]:
            raw=base+weights@v; oldweights=weights*far
            z=downstream(raw); states[route]=z[r,c]
            if route in native:
                # Compare stock mixed log odds (normalizers cancel; unseen candidates cannot be copied).
                logdist=native[route][r,c]
                odds=z[r,c]@m.unembed.T+W['bias'][c]
                check('native mixed log-odds '+route,((odds[:,a]-odds[:,b])-(logdist[:,a]-logdist[:,b]))[valid])
            states['cut_'+route]=downstream(raw-oldweights@v)[r,c]
            if not fresh:break
            mass=oldweights.sum(-1); keep('mass.'+route,mass[r,c])
            states['nos_'+route]=downstream(raw-oldweights@soundwrite[ids])[r,c]
            if route=='qk':
                red=mass.unsqueeze(-1)*redistribution
                check('fixed old mass',red.sum(2),mass)
                states['red']=downstream(raw+(red-oldweights)@v)[r,c]
        if fresh:
            keep('slots',t.ones_like(c)); keep('strict_slots',strict); keep('covered',valid.any(1))
            pu=lp[r,c].exp()*absent; pu/=pu.sum(1,keepdim=True)
            keep('support',valid*(pu[:,a]+pu[:,b]))
        logits={}; deleted={}
        for key,z in states.items():
            l=z@m.unembed.T+W['bias'][c]; lm=z@edited+W['bias'][c]
            logits[key]=l[:,a]-l[:,b]; deleted[key]=lm[:,a]-lm[:,b]
        for route,hi,lo in [('qk','qk','cut_qk'),('pos','pos','cut_pos'),('red','red','cut_qk'),
                            ('qk_keep','nos_qk','cut_qk'),('qk_loss','qk','nos_qk'),
                            ('pos_keep','nos_pos','cut_pos'),('pos_loss','pos','nos_pos')]:
            delta=logits[hi]-logits[lo]
            # Balanced score via tanh; residual explicitly rescored with the block removed.
            bal=.5*t.tanh(delta*.5)
            if not fresh:
                for panel,q in masks.items():keep(panel+'.bal',q*x*bal)
                break
            rest=deleted[hi]-deleted[lo]; dz=states[hi]-states[lo]; projected=dz@W['output.meaning']
            terms={'word':dz@word}
            for term,s in [('tags',slice(96)),('final',slice(96,115)),('rest',slice(115,128))]:terms[term]=projected[:,s]@DD[s]
            assert not terms['tags'][:,twin].count_nonzero()
            check('four-block sum vs direct log odds',sum(terms.values()),delta)
            check('direct deletion vs subtraction',delta-terms['final'],rest)
            score={key:val*1000 for key,val in dict(terms,total=delta,resid=rest).items()}
            score['pp']=100*bal;score['residPP']=50*t.tanh(rest*.5)
            if '_' not in route:
                score['nat']=100*(logits[hi].sigmoid()-logits[lo].sigmoid())
                score['natEdit']=100*(deleted[hi].sigmoid()-deleted[lo].sigmoid())
                score['natFixed']=100*(logits[hi].sigmoid()-(logits[lo]+terms['final']).sigmoid())
            for panel,q in masks.items():
                if panel=='strict' and '_' in route:continue
                for metric,values in score.items():keep('.'.join([panel,route,metric]),values*(q*x))
        if (start+n)%768==0:show('processed',start+n,'elapsed %.2fs'%(time.monotonic()-t0))
    show('stock RNG exact',draws,'of',T*total,'; generate exact first and last')
    P={k:t.cat(x) for k,x in page.items()}; V=dict(vocab)
    if fresh:
        assert set(P)==set(archive[0])-{'id'} and set(V)==set(vref[0])-{'id'}
        for role,test,gold in [('page',P,archive),('vocab',V,vref)]:
            for k,z in test.items():
                ref=t.tensor([float(row[k]) for row in gold])
                if k.endswith(('.n','.active','.xx','slots','covered')):assert t.equal(z,ref)
                check('fresh '+role+' margin sums',z,ref,1e-7)
                if k.endswith('.tags') and k.startswith('twins.'): assert not ref.count_nonzero()
            show(role,'margin verified',len(gold),'rows x',len(test),'numeric columns')
        assert [int(z['id']) for z in archive]==list(range(total//2))
        show('max |tag| for identical tags across routes 0; interior slots',int(P['slots'].sum()),'covered',int(P['covered'].sum()),'strict',int(P['strict_slots'].sum()))
        show('matched mass among common unseen Han %.5f%%'%(P['support'].sum()/P['slots'].sum()*100))
        for nm in ('qk','pos'):show('older attention',nm,'%.6f'%(P['mass.'+nm].sum()/P['slots'].sum()))
        for kind in ['all','twins','strict']:
            N=P[kind+'.n'].sum(); show(kind,'valid',int(N),'nonzero x',int(P[kind+'.active'].sum()))
            for key,z in P.items():
                if key.startswith(kind+'.') and key.count('.')>1:show('replay',key,'%+.5f'%(z.sum()/N))
        # Save only computed summaries, never model tensors. Statistics uses these independent margins.
        Path('replay.json').write_text(json.dumps({label:{k:v.tolist() for k,v in group.items()} for label,group in [('page',P),('vocab',V)]},allow_nan=False))
        show('independent resampling margins replay.json sha256',sha('replay.json'))
    else:
        for nm,field in [('all.n','valid'),('twins.n','exact'),('all.active','active'),('twins.active','exactactive'),('all.bal','bal.old'),('twins.bal','twins.old')]:
            check('D120 '+nm,P[nm],t.tensor([float(row['interior.'+field]) for row in archive]))
        for k in ['all','twins']:
            estimate='%+.5f'%(100*P[k+'.bal'].sum()/P[k+'.n'].sum()); show('D120',k,'balanced pp',estimate)
            assert f'D120 archive {k} older cut interior balanced {estimate} pp' in record
    return set(lines)

before=go(old,1202701000,1536)
fresh=go(src,1892701000,3072)
show('D120 text overlap',len(fresh&before));assert not fresh&before
assert m.generate('~',80,.85,seed=20261227)+'\n'==(src/'poem.txt').read_text()
show('poem.txt stock seed 20261227 exact')
for name,e in err.items():show('max absolute error',name,'%.10g'%e)
assert snapshot()==initial
show('all source and model digests unchanged',sha(wfile))
show('REPLAY PASS elapsed %.2fs'%(time.monotonic()-t0))
