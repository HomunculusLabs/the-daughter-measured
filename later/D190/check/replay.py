"""D190-v: exact sampling reconstruction, unpadded raw-weight replay. No author imports."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import os, re, json, hashlib, random, gzip, unicodedata, itertools, time, warnings
from collections import defaultdict, Counter
warnings.filterwarnings('ignore',message='Failed to initialize NumPy')
here=Path.cwd()
assert here.name=='20261227-burn-D190-v'
author=here.parent/'20261227-burn-D190'
archive=here.parent/'20261225-wave7-D53/poems.jsonl.gz'
sys.path.insert(0,str(here.parents[1]))
from tools.common import load, WDIR, ROOT, torch as t
start=time.monotonic()
out=open('output.txt','w',encoding='utf8')
def log(*s):
    print(*s, file=out, flush=True);print(*s,flush=True)
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
log('D190-v | 2026-12-27 | same-model new implementation | PREREG.md',sha('PREREG.md'),'replay.py',sha('replay.py'))
text=(author/'output.txt').read_text()
watch=[Path(WDIR)/'model.safetensors',Path(WDIR)/'config.json',Path(ROOT)/'daughter.py',here.parents[1]/'tools/common.py',archive]
files=watch+sorted(author.iterdir())
pins={p:sha(p) for p in files}
for p,h in pins.items():
    log('initial',p.name,h)
    if p in watch or p.name in ('PREREG.md','analyze.py'):
        assert all(f'{tag} {p.name} sha256 {h}' in text for tag in ('START','END'))
    if p.name=='summarize.py': assert 'Script sha256 '+h in text
assert pins[watch[0]]=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
for nm in ['PREREG.md','analyze.py','scores.jsonl.gz','SUPPLEMENT.md','summarize.py','output.txt','brief.md']:
    log('mtime',nm,time.strftime('%Y-%m-%d %H:%M:%S %z',time.localtime((author/nm).stat().st_mtime)))
assert (author/'PREREG.md').stat().st_mtime < (author/'analyze.py').stat().st_mtime < (author/'natural.json.gz').stat().st_mtime
assert (author/'scores.jsonl.gz').stat().st_mtime < (author/'SUPPLEMENT.md').stat().st_mtime < (author/'output.txt').stat().st_mtime < (author/'brief.md').stat().st_mtime

t.set_grad_enabled(False);t.set_default_dtype(t.float64)
m=load(threads=1);w=m.W
log('runtime CPU',m.embed.device,'dtype',m.embed.dtype,'threads',t.get_num_threads(),'nice',os.nice(0))
assert t.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==t.float64
PUNCT='。？！'; breaks='~\n'; ids=m.id; stop=ids['。']; br=m.encode(breaks)
forms=[''.join(z) for z in itertools.product(PUNCT,repeat=2)]
lengths=[3,6,8,10,11,12,13,14,16];offset=53000001
han={c for c in m.vocab if unicodedata.name(c,'').startswith('CJK UNIFIED IDEOGRAPH-')}
hanids=sorted(ids[c] for c in han)
assert len(han)==376 and len(m.vocab)==384
log('Unicode Han',len(han),'excluded',repr(''.join(c for c in m.vocab if c not in han)))
with gzip.open(archive,'rt',encoding='utf8') as f: pages=[json.loads(line) for line in f]
assert len(pages)==290000 and all(len(p)==81 and p[0]=='~' for p in pages) and set(''.join(pages))<=set(m.vocab)-{'＊'}
for i in (0,2048,2049,2815,4096,len(pages)-1):
    assert m.generate('~',80,.85,offset+i)==pages[i]
    log('D53 stock generation exact seed',offset+i,'temperature 0.85')
ritual=m.generate('~',80,.85,20261227)
assert ritual==(author/'poem.txt').read_text() and ritual.replace('\n','⏎') in text
log('ritual replay exact seed 20261227',ritual.replace('\n','⏎'))

def ribbons(begin,n):
    d={}
    for i in range(begin,begin+2048,2):
        material=''.join(filter(han.__contains__,pages[i+1]))
        if len(material)>=24:
            d[offset+i]=(pages[i][:8+len(d)%33],material[:24])
            if len(d)==n: break
    assert len(d)==n
    log('ribbon sources first',min(d),'last',max(d),'count',n,'donor +1; history 8..40, donor 24 Han')
    return d
anchor=ribbons(0,512);controlled=ribbons(2048,384)
assert max(anchor)+1<min(controlled) and max(controlled)+1<offset+4096

def natural():
    # Scan by the rightmost sign after an uninterrupted Han run. Record only each first prefix.
    groups=defaultdict(list); bands=['short','long']
    for i in range(4096,len(pages)):
        s=pages[i]; local={};k=0
        for end,c in enumerate(s):
            if c in han:
                k+=1;continue
            j=end-k-1
            if (2<=k<=4 or 12<=k<=20) and j>=1 and c in PUNCT and s[j] in breaks and s[j-1] in PUNCT:
                band='short' if k<5 else 'long'
                key=(offset+i,j,end)
                local.setdefault(band,key);local.setdefault(band+s[j-1]+c,key)
            k=0
        for name,key in local.items():groups[name].append(key)
    rng=random.Random(190027)
    draw=lambda a: sorted(rng.sample(a,min(len(a),192)))
    full={b:draw(groups[b]) for b in bands}
    obs={b+c:draw(groups[b+c]) for b in bands for c in forms}
    paired={}; allobs=set(p for seq in obs.values() for p in seq)
    def ident(key):return key[1:]+(pages[key[0]-offset][key[1]],)
    for b in bands:
        assert 'natural background %s eligible %d selected %d'%(b,len(groups[b]),len(full[b])) in text
        log('natural background',b,'eligible',len(groups[b]),'draw',len(full[b]))
        for pq in forms:
            label=b+pq;pop=groups[label];sel=obs[label];a,b0=[sum(ident(z)[-1]=='~' for z in q) for q in (pop,sel)]
            line=f'natural cell {b} {pq} eligible {len(pop)} T {a} N {len(pop)-a} draw {len(sel)} T {b0} N {len(sel)-b0}'
            assert line in text;log(line)
            if pq==forms[0]:continue
            a=list(groups[b+forms[0]]);rng.shuffle(a)
            pool=defaultdict(list)
            for key in a:pool[ident(key)].append(key)
            test=list(pop);rng.shuffle(test)
            used=set();result=[]
            for item in test:
                if item[0] in used:continue
                match=next((v for v in reversed(pool[ident(item)]) if v[0]!=item[0] and v[0] not in used),None)
                if match is not None:
                    result.append((item,match));used.update((item[0],match[0]));allobs.update((item,match))
                    if len(result)==192:break
            assert len(used)==len(result)*2
            paired[label]=result
    with gzip.open(author/'natural.json.gz','rt') as f: expected=json.load(f)
    assert expected==json.loads(json.dumps(dict(full=full,observed=obs,matched=paired)))
    log('all natural draws reproduced at seed 190027; exact matched pairs',sum(map(len,paired.values())),'unique observed sites',len(allobs))
    return {'natshort':set(full['short']),'natlong':set(full['long']),'obs':allobs}
nat=natural()

# Independently compute the complete model for equal-length batches using explicit Q,K,V,
# with no padding or tabled QK products. Reuse common states before the last position.
def rms(z):return z*t.rsqrt((z*z).mean(dim=-1,keepdim=True)+1e-6)
def ff(z,layer):
    a=t.nn.functional.linear(rms(z),w[f'layers.{layer}.first'])
    return z+t.nn.functional.linear(t.maximum(a,t.zeros_like(a)),w[f'layers.{layer}.second'])
def delay(k):
    result=k.clone();result[:,0,:64]=0;result[:,1:,:64]=k[:,:-1,:64]
    return result
emb=w['input.word'].T+w['descriptors'].T@w['input.meaning'].T
unemb=w['output.word']+w['output.meaning']@w['descriptors']
scale=emb.shape[-1]**-.5
projs={}
for head in (0,1):
    pref=f'layers.0.heads.{head}.'
    projs[head]=[rms(emb)@w[pref+c].T for c in 'qkv']+[w[pref+'o'].T]
assert (emb-m.embed).abs().max()<1e-13 and (unemb-m.unembed.T).abs().max()<1e-13
q0,k0=projs[0][:2]
for p,q in forms:
    change=(q0[ids[q],:64]@(k0[stop,:64]-k0[ids[p],:64]))*scale
    line=next(s for s in text.splitlines() if s.startswith('content '+p+q+' '))
    assert line.endswith('K shift %+.5f'%change)
    log('content',p+q,'K shift %+.5f'%change)

def finish(past,last):
    # All edits share the earlier states except the all-reads key patch, handled separately.
    n=past.size(1);z=ff(t.cat([past,last],1),0);h=rms(z);tail=h[:,n:]; y=z[:,n:]
    for head in range(2):
        pref=f'layers.1.heads.{head}.'
        q=tail@w[pref+'q'].T; k=h@w[pref+'k'].T
        pk=delay(k[:,:n]);fk=k[:,n:].clone();fk[:,:,:64]=k[:,n-1:n,:64]
        logits=t.cat((q@pk.transpose(1,2),(q*fk).sum(-1,keepdim=True)),2)*scale
        a=t.softmax(logits+w['position.'+str(head)][n,:n+1],dim=2)
        v=h@w[pref+'v'].T
        y=y+(a[:,:,:n]@v[:,:n]+a[:,:,n:]*v[:,n:])@w[pref+'o'].T
    return (rms(ff(y,1))@unemb+w['bias'][n]).softmax(-1)

max_stock=0.; max_sham=0.; nstock=0; max_weight=0.
def score(batch,compare=False):
    global max_stock,nstock,max_sham,max_weight
    token=t.tensor([m.encode(s[:j]+x+s[j+1:]) for s,j in batch for x in breaks])
    b,n=token.shape; r=t.arange(b);j=t.tensor([j for _,j in batch]).repeat_interleave(2)
    mask=t.ones(n,n,dtype=t.bool).triu(1)
    Q,K,V,O=projs[1]
    l1=(Q[token]@delay(K[token]).transpose(1,2))*scale+w['position.1'][:n,:n]
    residual=emb[token]+(l1.masked_fill(mask,-t.inf).softmax(-1)@V[token])@O
    Q,K,V,O=projs[0]
    q=Q[token];k=delay(K[token]); v=V[token];pos=w['position.0'][:n,:n]
    patched=k.clone();patched[r,j,:64]=K[stop,:64]
    def dot(q,k):return (q@k.transpose(1,2))*scale
    def pool(keys):
        a=(dot(q,keys)+pos).masked_fill(mask,-t.inf).softmax(-1)
        return residual[:,:-1]+(a[:,:-1]@v)@O,a[:,-1]
    hist,live=pool(k);other,kpatch=pool(patched)
    u=Q[stop].expand(b,1,-1);z=dot(q[:,-1:],k).squeeze(1)+pos[-1]
    zu=dot(u,k).squeeze(1)+pos[-1];zku=dot(u,patched).squeeze(1)+pos[-1]
    def cut(s,where):
        out=s.clone();out[r,where]=-t.inf;return out.softmax(1)
    donor=token.clone();donor[r,j-1]=stop;donor[:,-1]=stop
    goal=(dot(u,delay(K[donor])).squeeze(1)+pos[-1]).softmax(-1)[r,j]
    mass=live*((1-goal)/(1-live[r,j])).unsqueeze(1);mass[r,j]=goal
    a=t.stack([live,cut(z,j),cut(z,j-1),kpatch,zu.softmax(-1),zku.softmax(-1),cut(zu,j),mass],dim=1)
    max_weight=max(max_weight,float((a.sum(-1)-1).abs().max()))
    writes=residual[:,-1:]+(a@v)@O
    prob=t.cat([finish(hist,writes),finish(other,writes[:,3:4])],dim=1)
    if compare:
        cache={};stock=m.forward(token,cache)[:,-1].exp()
        stock.scatter_add_(1,token,-cache['copy'][:,-1]);stock/=stock.sum(1,keepdim=True)
        max_stock=max(max_stock,float((stock-prob[:,0]).abs().max()));nstock+=b
        assert t.allclose(cache['layers.0.heads.0'][:,-1],live,atol=1e-12,rtol=0.)
    for cond,variant in [(token[r,j-1]==stop,3),(token[:,-1]==stop,4),((token[r,j-1]==stop)&(token[:,-1]==stop),5),((token[r,j-1]==stop)&(token[:,-1]==stop),7),(token[r,j-1]==stop,8)]:
        if cond.any():max_sham=max(max_sham,float((prob[cond,0]-prob[cond,variant]).abs().max()))
    wt=t.cat((a[r,:,j],kpatch[r,j,None]),1)
    probsign=prob[:,:,br];odds=(probsign/prob[:,:,hanids].sum(2,keepdim=True)).log()
    delta=odds[1::2]-odds[::2];g=delta[:,:,1]-delta[:,:,0]
    return t.cat([g[:,:,None],delta.flip(2),wt[::2,:,None],wt[1::2,:,None],odds[::2],odds[1::2],probsign[::2],probsign[1::2]],dim=-1)

def form(ribbon,gap,c):
    prior,tail=ribbon
    s=prior+tail[:-gap]+c[0]+'~'+tail[-gap:]+c[1]
    j=len(s)-gap-2;assert s[j]=='~' and s[:j-1]+s[j+1:-1]==prior+tail
    return s,j

def batches(listing):
    bylen=defaultdict(list)
    for i,(s,j) in enumerate(listing):bylen[len(s)].append(i)
    for length in sorted(bylen):
        ind=bylen[length]
        for start_ in range(0,len(ind),28):
            ix=ind[start_:start_+28];yield ix,[listing[i] for i in ix]

for gap in (3,16):
    lines=[form(src,gap,'。。') for src in anchor.values()]
    data=t.empty(512,2)
    for ix,b in batches(lines):data[ix]=score(b,compare=(min(ix)==0))[:,:2,0]
    g,gc=data.mean(0);match=f'D123 controlled Q k {gap} G {g:+.5f} cut {gc:+.5f}'
    assert match in text;log('independent',match)

# Decode and check all row keys before comparing to model. Derive prefixes from D53, not scores.
seen=set();panels=Counter();listing=[];ref=[];labels=[]
with gzip.open(author/'scores.jsonl.gz','rt') as f:
    for line in f:
        name,seed,j,e,gap,pq,x,c,v=json.loads(line)
        assert c in forms and gap==e-j-1 and len(v)==9 and all(len(z)==13 for z in v)
        ix=(name,seed,j,e,c);assert ix not in seen;seen.add(ix)
        if name=='grid':
            assert gap in lengths and pq==x=='-'
            s,loc=form(controlled[seed],gap,c)
            assert loc==j and len(s)==e+1
        else:
            assert (seed,j,e) in nat[name]
            page=pages[seed-offset];assert pq==page[j-1]+page[e] and page[j]==dict(T='~',N='\n')[x]
            assert name!='obs' or pq==c
            s=page[:j-1]+c[0]+page[j:e]+c[1]
        assert all(h in han for h in s[j+1:-1]) and '＊' not in s
        listing.append((s,j));panels[name]+=1;labels.append(name);ref.append(v)
assert panels=={'grid':len(controlled)*len(forms)*len(lengths),**{p:len(n)*(1 if p=='obs' else len(forms)) for p,n in nat.items()}}
log('source coverage PASS',dict(panels),'total',sum(panels.values()),'unpaired prefixes',2*sum(panels.values()))
ref=t.tensor(ref);mx=t.zeros(13);seenpanels=set();done=0
for ix,b in batches(listing):
    sample={labels[i] for i in ix};probe=bool(sample-seenpanels) or done%400==0;seenpanels.update(sample)
    replay=score(b,compare=probe);dif=(replay-ref[ix]).abs();mx=t.maximum(mx,dif.amax((0,1)))
    assert dif.max()<5.1e-11,(ix,dif.max())
    done+=1
    if done%400==0:print('batch',done,round(time.monotonic()-start,2),flush=True)
assert max_stock<1e-9 and max_sham<1e-9 and max_weight<1e-12
log('replayed ALL 9 conditions live cut ctrl K U KU Ucut mass Kall on every row; numeric cells',ref.numel())
for field,err in zip('G RN RT aT aN LtT LnT LtN LnN ptT pnT ptN pnN'.split(),mx.tolist()):log('max archive error after rounding',field,'%.9g'%err)
log('vs stock forward minus copy, n',nstock,'max abs probability',max_stock,'self donors',max_sham,'normalization',max_weight)
log('ALL MODEL ROWS PASS | unchanged files',len(pins),'elapsed sec',round(time.monotonic()-start,2))
assert all(sha(p)==h for p,h in pins.items())
log('verified before/after SHA256 original inputs, all D190 files and stock weights',sha(watch[0]))
out.close()
