"""D153-v. Independent stock-forward replay, from archived texts and donor seeds.
Run with the 20261227 dpy wrapper. No worker modules are imported.
"""
import sys
sys.dont_write_bytecode = True
import csv, copy, hashlib, math, os, random, re, time, json
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple
import torch
sys.path.insert(0,str(Path('../../tools').resolve()))
from common import load, WDIR, ROOT

home=Path.cwd()
assert home.name=='20261227-burn-D153-v'
target=home.parent/'20261227-burn-D153'
prior=home.parent/'20261225-burn-D15-repl.cut1'
weight=Path(WDIR)/'model.safetensors'
plan=home/'PREREG.md'
clock=time.monotonic()
logfile=open('output.txt','x',encoding='utf8')
def log(*a):
    print(*a,flush=True); print(*a,file=logfile,flush=True)
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def stamp(label):
    assert digest(weight)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert digest(plan)=='612adb291ba6171a7a98911897fc9e161b08d8251edb6bd27d3f2085972acfcb'
    log(label,'weights sha256',digest(weight),'verification PREREG sha256',digest(plan),'elapsed',round(time.monotonic()-clock,2))

def inventory():
    stamp('START D153-v')
    out=(target/'output.txt').read_text(); old=(prior/'output.txt').read_text()
    assert digest(target/'output.txt') in (target/'checks.txt').read_text()
    assert digest(target/'PREREG.md')=='9628b7eaee83bf074acef4871df5e80cc5431996262ea5c295f039fa3bc3b1cd'
    assert (target/'PREREG.md').stat().st_mtime < (target/'DEVIATIONS.md').stat().st_mtime < (target/'analyze.py').stat().st_mtime < (target/'anchor.tsv').stat().st_mtime < (target/'fresh.txt').stat().st_mtime < (target/'direct.tsv').stat().st_mtime < (target/'ADDENDUM.md').stat().st_mtime < (target/'output.txt').stat().st_mtime < (target/'brief.md').stat().st_mtime
    for d,logsrc in ((target,out),(prior,old)):
        registered=logsrc.split('EXPLORATORY APPENDIX')[0]
        assert hashlib.sha256(registered.encode()).hexdigest() in logsrc
        assert digest(weight) in registered and digest(d/'PREREG.md') in registered
        log('registration + intact pre-append log',d.name,digest(d/'PREREG.md'),hashlib.sha256(registered.encode()).hexdigest())
    for name in 'PREREG.md ADDENDUM.md analyze.py supplement.py reader.py anchor.tsv literal.tsv strict.tsv direct.tsv pairs.tsv label_null.tsv poem.txt fresh.txt bank.txt'.split():
        assert digest(target/name) in out
    assert digest(Path(ROOT)/'daughter.py') in out
    assert (target/'DEVIATIONS.md').read_text().strip() in out
    for name in 'controls.py base.py scoring.py appendix.py ADDENDUM.md fresh.txt donor_slots.tsv'.split(): assert digest(prior/name) in old
    for name in 'fresh.txt donor_slots.tsv output.txt'.split(): assert digest(prior/name) in out
    log('all bound experimental inputs, data, code, deviations and output hashes checked; source D153 output',digest(target/'output.txt'))
    log('D153 files frozen at start')
    hashes={f.name:digest(f) for f in sorted(target.iterdir())}
    (home/'source_manifest.json').write_text(json.dumps(hashes,indent=1)+'\n')
    return hashes

breaks='\n~？！。'
skip='了呢啊呀嗎吧啦嘛也兮的著過麼兒二耳而'
HAN=re.compile('[一-鿿]')
def parse(text):
    # Each match is one closed run. Ignore empty runs. Explicit stanza boundary.
    by_stanza=defaultdict(list)
    for part in re.finditer(r'([^\n~？！。]*)[\n~？！。]',text):
        pts=[a.start() for a in HAN.finditer(text,*part.span(1))]
        if pts: by_stanza[text.count('~',0,pts[-1])].append(pts[-1])
    for arr in by_stanza.values():
        for u,v in pairwise(arr):
            if text[u] not in skip and text[v+1] in breaks: return u,v

def pages(root, file, first, n):
    texts=(root/file).read_text().splitlines()[:n]
    assert len(texts)==n and all(len(t)==81 and t.startswith('~') and '＊' not in t for t in texts)
    return {first+i:t.replace('⏎','\n') for i,t in enumerate(texts)}

def test_strings(m,corpus):
    labels=list(corpus)
    assert all(all(c in m.id for c in text) for text in corpus.values())
    spot=[labels[0],labels[len(labels)//2],labels[-1]]
    for seed in spot: assert m.generate(seed=seed)==corpus[seed]
    # Teacher forced, but resample each step from its own seed's generator in order.
    errors=0
    for off in range(0,len(labels),32):
        chunk=labels[off:off+32]
        ids=torch.tensor([m.encode(corpus[seed]) for seed in chunk])
        lp=m.forward(ids[:,:-1]); lp[:,:,1]=-torch.inf
        for seed,truth,dist in zip(chunk,ids[:,1:],(lp/.85).softmax(2)):
            g=torch.Generator().manual_seed(seed)
            test=torch.cat([torch.multinomial(row,1,generator=g) for row in dist])
            errors+=int((truth!=test).sum())
    log('stock sample stream',labels[0],'..',labels[-1],'poems',len(labels),'T=0.85 steps=80, stock.generate',spot,'mismatches',errors,'of',len(labels)*80)
    assert errors==0

class Spot(NamedTuple):
    seed:int; text:str; cue:int; dons:str; cells:tuple
    def info(self):
        x=self.text
        data=dict(seed=self.seed,previous_index=self.cue,endpoint_index=len(x),previous=x[self.cue],lag=len(x)-self.cue,
                  follower=x[self.cue+1].replace('\n','⏎'), seen_donor=int(bool(set(x)&set(self.dons))))
        for letter,ch,group in zip('AB',self.dons,self.cells):
            data.update({'donor_'+letter:ch,'row_'+letter:family[ch],'n_'+letter:len(group),'members_'+letter:group})
        return data
    @property
    def words(self): return ''.join(self.cells)
    @property
    def is_end(self): return self.text[self.cue+1] in breaks

def draw(i,j,seq,seed,rng,unseen):
    hist=seq[:j]
    available=[w for w in family if family[w]!=family[seq[i]] and (not unseen or w not in hist)]
    for _ in range(10000):
        donors=''.join(rng.sample(available,2))
        if len({family[w] for w in donors})<2: continue
        members=tuple(''.join(w for w,r in family.items() if r==family[d] and w not in donors+hist) for d in donors)
        if all(members): return Spot(seed,hist,i,donors,members)
    raise AssertionError('no eligible members')

def collect(corpus,rngseed,size,fresh):
    r1=random.Random(rngseed); r2=random.Random(1530861002)
    plain=[]; strict=[]
    for seed,seq in corpus.items():
        site=parse(seq)
        if site is None: continue
        orig=draw(*site,seq,seed,r1,False); plain.append(orig)
        if fresh:
            alt=draw(*site,seq,seed,r2,True) if set(orig.dons)&set(orig.text) else orig
            assert not (set(alt.text)&set(alt.dons+alt.words)); strict.append(alt)
        if len(plain)==size: break
    assert len(plain)==size
    return plain,strict

def controls(sites,bank):
    # Enumerate from each potential inside-line character to all later eligible endpoints,
    # independent of the target's implementation or its retained set.
    keys=defaultdict(list)
    for seed,text in bank.items():
        for hit in re.finditer('[一-鿿](?=[\n~？！。])',text):
            k=hit.start(); start=text.rfind('~',0,k)+1
            for h in range(start,k-1):
                if text[h] in family and HAN.match(text[h+1]):
                    keys[text[h],k-h].append((seed,k,h))
    used=set(); pairs={}; skipped=Counter()
    for s in sites:
        j=len(s.text); possibles=keys[s.text[s.cue],j-s.cue]
        for seed,k,h in sorted(possibles,key=lambda item:(abs(item[1]-j),item[0],item[1])):
            prefix=bank[seed][:k]
            if seed in used or set(s.dons)&set(prefix):continue
            intersection=tuple(''.join(w for w in group if w not in prefix) for group in s.cells)
            if not all(intersection):continue
            mate=Spot(seed,prefix,h,s.dons,intersection)
            assert not mate.is_end and prefix[h]==s.text[s.cue] and k-h==j-s.cue
            assert not set(mate.dons+mate.words)&set(prefix+s.text)
            used.add(seed); pairs[s.seed]=mate
            break
        else: skipped['unavailable' if possibles else 'none']+=1
    assert len(used)==len(pairs) and not used.intersection(pairs)
    log('independent greedy match',len(used),'/',len(sites),'disjoint unique pairs, unmatched',dict(skipped))
    return pairs

# Stock .forward on a separate ordinary sequence for every (member, donor).
# Rebuild the cue's whole vector from a spliced descriptor, not a vector delta.
# Keep the stock mixed log-p for the choice. Price all after-candidate arms using
# unnormalized weights, marginalize IDs, raise to inverse temperature, normalize.
class Input:
    def __init__(self,site):
        self.index=site.cue
        c=m.id[site.text[site.cue]]
        cards=W['descriptors'][:,[c,c]].clone()
        cards[96:115]=W['descriptors'][96:115,m.encode(site.dons)]
        self.vec=(W['input.meaning']@cards+W['input.word'][:,c,None]).T
    def __getitem__(self,idx):
        a=m.embed[idx]
        a[:,self.index]=self.vec.repeat(len(idx)//2,1)
        return a

maxima=defaultdict(float)
counts=Counter()

def gap(label,error):
    error=float(error)
    assert 0<=error<1e-8,(label,error)
    maxima[label]=max(maxima[label],error)

def price(s,sign,full):
    ref=copy.copy(m); ref.embed=Input(s)
    slot=s.cue+1
    letters=m.encode(s.words); n=len(letters)
    pref=m.encode(s.text)
    ids=torch.tensor([pref+[w] for w in letters for _ in 'AB'])
    assert not set(letters)&set(pref+m.encode(s.dons))
    captured={}
    def pull(z,which,layer):
        a=m._scores(z,which,layer)
        if which=='pointer':
            captured['scores']=a[:,-1].clone()
            captured['z']=z[:,[-1,s.cue]].clone()
        return a
    ref._scores=pull
    result=ref.forward(ids)
    counts['stock forward sequences']+=len(ids)
    logits=result[:,-2].reshape(n,2,-1)
    gap('causal invariance', (logits-logits[:1]).abs().max())
    token=logits[0].clone(); token[:,1]=-math.inf
    p=(token/.85).softmax(1)[:,letters]
    post=result[:,-1].clone(); post[:,1]=-math.inf
    prob=(post/.85).softmax(1)
    def two(x):return x.reshape(n,2).T.contiguous()
    out={'p':p,'full':two(prob[:,close].sum(1))}
    if not full: return out
    v=captured['z'][:,0]@m.unembed.T + W['bias'][len(pref)]
    raw=captured['scores']; key=captured['z'][:,1]
    out['score']=two(raw[:,slot]); out['predecessor']=two(((captured['z'][:,0]@W['pointer.q'][:64].T)*(key@W['pointer.k'][:64].T)).sum(1)/math.sqrt(m.c['width']))
    out['normalized']=two((raw[:,slot]-torch.logsumexp(torch.cat((raw,v),dim=1),1)).exp())
    weights=v.exp(); copied=raw.exp(); symbol=m.id[sign]
    switch=pref[s.cue] if s.is_end else symbol
    assert (switch in close)!=(pref[slot] in close)
    # Remove that one summand only, then add it back to either destination.
    without=copied.clone(); without[:,slot]=0.
    cut=weights.scatter_add(1,ids,without)
    fullmass=cut.clone(); fullmass[:,pref[slot]]+=copied[:,slot]
    retag=cut.clone(); retag[:,switch]+=copied[:,slot]
    gap('pre-temperature mixture', (fullmass/fullmass.sum(1,keepdim=True)-result[:,-1].exp()).abs().max())
    for name,values in [('full',fullmass),('off',weights),('cut',cut),('retag',retag)]:
        values[:,1]=0.; powered=values.pow(1/.85); q=powered/powered.sum(1,keepdim=True)
        if name=='full': gap('post-temperature probabilities',(q-prob).abs().max())
        out[name]=two(q[:,close].sum(1)); out['sign_'+name]=two(q[:,symbol])
    return out

# Two within-family ratios with opposite orientations; cancellation does not require
# any equality of the family probabilities. Normalize the weights explicitly.
def logmean(x,k):
    a=x[:,:k].sum(1); b=x[:,k:].sum(1)
    return (math.log(float(a[0]/a[1]))+math.log(float(b[1]/b[0])))/2

def effects(d,k,full=False,w=None):
    p=d['p']; joint=p*d['full']
    out={'J':logmean(joint,k),'T':logmean(p,k)}; out['R']=out['J']-out['T']
    for group,vals in zip('AB',(joint[:,:k],joint[:,k:])):
        for donor,v in zip('AB',vals):out['joint_'+donor+group]=float(v.sum())
    if not full:return out
    if w is None:w=torch.exp(p.log().mean(0))
    w=torch.cat([x/x.sum() for x in (w[:k],w[k:])])
    for arm in ['full','off','cut','retag']:
        suff='' if arm=='full' else '_'+arm
        out['F'+suff]=logmean(d[arm]*w,k)
        out['exact'+suff]=logmean(d['sign_'+arm]*w,k)
        if suff:out['R'+suff]=logmean(p*d[arm],k)-out['T']
    out['equal']=logmean(d['full'],k)
    out['slot_factor_log']=logmean(d['normalized']*w,k)
    for label in ('score','predecessor','normalized'):
        diff=(d[label][0]-d[label][1])*w
        out[label]=float(diff[:k].sum()-diff[k:].sum())/2
    out['other_half']=out['score']-out['predecessor']
    f=out['F']; c=out['F_cut']; off=out['F_off']; r=out['R']
    out.update(mix=r-f,loss=f-c,off_loss=f-off,value=f-out['F_retag'],fixed_half=f-r/2,cut_test=c-f/2,off_test=off-f/2)
    return out

def fake(d,k):
    # Replay exact random deals but sort rather than select top k; the weights are not permuted across words.
    p=d['p']; w=p.prod(0).sqrt()
    ranks=torch.rand(199,len(w),generator=nullrng,dtype=torch.float64).argsort(1,descending=True)
    def deal(q):
        sums=(q*w)[:,ranks]
        a=sums[:,:,:k].sum(2); b=sums[:,:,k:].sum(2)
        return ((a[0]/a[1]).log()+(b[1]/b[0]).log())/2
    base=deal(d['full']); nulls[:,0]+=base; nulls[:,1]+=base-deal(d['cut'])
    plant=p.clone();plant[0,:k]*=1.01;plant[1,k:]*=1.01
    plant=plant/(1-p.sum(1)+plant.sum(1))[:,None]
    pc=effects({'p':plant,'full':d['full']},k); ref=effects(d,k)
    for name in ('T','J','R'):
        gap('synthetic multiplier',abs(pc[name]-ref[name]-(0. if name=='R' else math.log(1.01))))

def readtsv(p):
    with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))

def record(table,meta,res):
    n=counts[table]; row=tables[table][n]
    for k,x in meta.items(): assert str(x)==row[k], (table,n,k,x,row.get(k))
    err=0.
    for k in set(row)-set(meta):
        assert k in res, (k,n,table)
        err=max(err,abs(float(row[k])-res[k]))
    gap('table '+table,err);counts[table]+=1
    if table!='old':print(json.dumps([table,meta,res],ensure_ascii=False,allow_nan=False),file=recomputed)

def match(s,d,other):
    sign=s.text[s.cue+1]; u=price(other,sign,True)
    select=[s.words.index(c) for c in other.words]; e={k:v[:,select] for k,v in d.items()}
    w=(e['p'].prod(0)*u['p'].prod(0)).pow(.25); a=len(other.cells[0]); end=effects(e,a,True,w); ctrl=effects(u,a,True,w)
    meta=s._replace(cells=other.cells).info(); k=len(other.text)
    meta.update(control=other.seed,h=other.cue,k=k,nonbreak=other.text[other.cue+1],position_gap=abs(len(s.text)-k),pointer_lag=k-other.cue-1)
    vals={'end_'+key:v for key,v in end.items()}|{'nonfinal_'+key:v for key,v in ctrl.items()}
    for key,which in [('diff_F','F'),('diff_cut','F_cut'),('diff_off','F_off'),('diff_loss','loss')]:vals[key]=end[which]-ctrl[which]
    vals.update(end_value_gain=end['F']-end['F_retag'],nonfinal_value_gain=ctrl['F_retag']-ctrl['F'])
    if not counts['pairs']:log('first common pair',s.seed,s.text,other.seed,other.text,'cue index',s.cue,other.cue,'cue',s.text[s.cue],'followers',sign,other.text[other.cue+1],'donors',*s.dons,'rows',*[family[w] for w in s.dons])
    record('pairs',meta,vals)

@torch.inference_mode()
def main():
    global m,W,close,family,recomputed,tables,nullrng,nulls
    hashes=inventory()
    m=load(threads=1); W=m.W;close=m.encode(breaks)
    assert m.embed.dtype==torch.float64 and m.embed.device.type=='cpu' and torch.get_num_threads()==1 and 1 not in close
    log('CPU float64 threads',torch.get_num_threads(),'nice',os.nice(0),'replay.py',digest(Path(__file__)))
    family={w:96+int(torch.argmax(W['descriptors'][96:115,z])) for z,w in enumerate(m.vocab) if HAN.fullmatch(w) and w not in skip}
    log('family rows 96-114 excluding',skip,'eligible',len(family),'counts',dict(sorted(Counter(family.values()).items())))
    tables={n:readtsv(target/(n+'.tsv')) for n in ('anchor','strict','literal','direct','pairs','label_null')}
    tables['old']=readtsv(prior/'donor_slots.tsv')
    recomputed=open('recomputed.jsonl','x',encoding='utf8')
    older=pages(prior,'fresh.txt',615150001,1026)
    test_strings(m,older)
    old,_=collect(older,615159600,1024,False)
    for s in old:
        data=price(s,None,False); ans=effects(data,len(s.cells[0]))
        record('anchor',s.info(),ans)
        h={k:v for k,v in s.info().items() if k in tables['old'][0]}
        record('old',h,ans|dict(delta_token=ans['T'],delta_joint=ans['J'],delta_plant=ans['J']+math.log(1.05)))
    log('historical D15-repl.cut1 exact slots and original masses, contrasts + plant',counts['old'],'vs D153 replay',counts['anchor'],'max errors',maxima['table old'],maxima['table anchor'])
    stamp('Anchor replay passed')
    q=pages(target,'fresh.txt',1530867001,2048); bank=pages(target,'bank.txt',1530870001,1536)
    for c in q,bank:test_strings(m,c)
    assert not (set(q)&set(bank))
    assert m.generate(seed=20261227)+'\n'==(target/'poem.txt').read_text()
    log('stock.generate ritual 20261227 identical',digest(target/'poem.txt'))
    plain,strict=collect(q,1530861001,1536,True)
    direct=[s for s in strict if s.is_end]; pairs=controls(direct,bank)
    log('first eligible strict pages',len(strict),'last',strict[-1].seed,'seen donors redrawn',sum(a!=b for a,b in zip(plain,strict)),'direct',len(direct),'signs',dict(Counter(s.text[s.cue+1] for s in direct)),'candidate exposures',sum(len(s.words) for s in direct))
    nullrng=torch.Generator().manual_seed(1530862001);nulls=torch.zeros(199,2,dtype=torch.float64)
    for orig,s in zip(plain,strict):
        k=len(s.cells[0]); sign=s.text[s.cue+1]; d=price(s,sign,s.is_end)
        sc=effects(d,k,s.is_end)
        lc=sc if orig==s else effects(price(orig,None,False),len(orig.cells[0]))
        record('literal',orig.info(),lc);record('strict',s.info(),sc)
        if s.is_end:
            record('direct',s.info(),sc); fake(d,k)
            if s.seed in pairs:match(s,d,pairs[s.seed])
        if counts['strict']%384==0:log('scored strict',counts['strict'],'elapsed',round(time.monotonic()-clock,2))
    for ix,(a,b) in enumerate((nulls/len(direct)).tolist(),1):record('label_null',dict(deal=ix),dict(F=a,loss=b))
    recomputed.close()
    for k,rows in tables.items():assert len(rows)==counts[k],k
    log('all fields checked against original files; counts',dict(counts))
    for k,v in maxima.items():log('max abs error',k,format(v,'.5g'))
    assert maxima['synthetic multiplier']<1e-9
    assert hashes=={p.name:digest(p) for p in target.iterdir()}
    log('recomputed.jsonl sha256',digest(Path('recomputed.jsonl')))
    stamp('END MODEL REPLAY PASS')

if __name__=='__main__': main()
