"""D129-v: independent design replay, model reimplementation, and all arm/slot checks. Run via dpy."""
import sys
sys.dont_write_bytecode = True
import math, os, hashlib, time, random, itertools, re, json, gzip
from pathlib import Path
from collections import Counter, defaultdict
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent
assert HERE==Path.cwd() and HERE.name=='20261227-burn-D129-v'
ORIG=HERE.with_name('20261227-burn-D129')
D81=HERE.with_name('20261225-burn-D81')
sys.path.insert(0, str(HERE.parents[1]/'tools'))
from common import load, WDIR
import torch as t
t.set_num_threads(1)
t.set_grad_enabled(False)
t.set_default_dtype(t.float64)
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
WP=Path(WDIR)/'model.safetensors'
LOG=(ORIG/'output.txt').read_text()
START=time.monotonic()

def record(*a): print(*a,flush=True)

def seals():
    docs=[WP,HERE/'PREREG.md',D81/'prepare.py',ORIG/'PREREG.md',ORIG/'sample.py',ORIG/'stock.jsonl.gz',ORIG/'measures.json.gz',ORIG/'analyze.py',ORIG/'display.py',ORIG/'poem.txt',ORIG/'output.txt']
    hashes={str(p.relative_to(HERE.parent)) if p.is_relative_to(HERE.parent) else p.name:sha(p) for p in docs}
    assert sha(WP)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert sha(HERE/'PREREG.md')=='4908305855598b2fed02d37803523596d894c645c3b261aa95973d04a709abb9'
    assert all(sha(p) in LOG for p in docs if p not in (HERE/'PREREG.md',ORIG/'output.txt'))
    manifest=json.loads((ORIG/'measure.lock').read_text())
    assert all((ORIG/p).parent==ORIG and sha(ORIG/p)==v for p,v in manifest.items())
    for name in ['sample.log','measure.log','DEVIATIONS.md']:
        assert (ORIG/name).read_text() in LOG
    meta=json.loads((ORIG/'sample.json').read_text())
    assert (meta['registration'],meta['generator'],meta['corpus_sha'])==tuple(manifest[x] for x in ['PREREG.md','sample.py','stock.jsonl.gz'])
    assert (meta['n'],meta['first_seed'],meta['replay'])==(16384,1291227001,878)
    # Completion timestamps, not creation: sample.log closes after writing stock.jsonl.gz.
    before=['PREREG.md','sample.py','stock.jsonl.gz','sample.log','experiment.py','measures.json.gz','measure.lock','output.txt','brief.md']
    times=[(ORIG/f).stat().st_mtime for f in before]
    assert times==sorted(times)
    return hashes

def fetch():
    with gzip.open(ORIG/'stock.jsonl.gz','rt') as f: books=[json.loads(l) for l in f]
    with gzip.open(ORIG/'measures.json.gz','rt') as f: obs=json.load(f)
    assert obs['layout']==['slot',['raw','vocab','sample085','dropTwo'],['all','unseen','seen'],['stock','opposite','same','unrelated'],['donor','original']]
    assert obs['panel_layout']==['pick',['all','unseen','seen'],'stock, opposite followed by 39 axes',['donor','original']]
    return books,obs

def chronology():
    prev=(D81/'output.txt').read_text()
    assert json.loads((D81.with_name(D81.name+'-v')/'VERDICT.json').read_text())['verdict']=='PASS'
    for key in ['PRIMARY 108:','108 far:']:
        line,=[z for z in prev.splitlines() if z.startswith(key)]
        assert line in LOG
        record('D81 exact source:',line)
    assert '81000001..81103000' in prev
    assert '151225001..151234600' in (HERE.with_name('20261225-burn-D15-repl')/'PREREG.md').read_text()
    tmp=(HERE.with_name('20261227-burn-D107')/'PREREG.md').read_text()
    assert 'starting 1071227001' in tmp and '12288' in tmp and '32768' in tmp
    assert 81103000<151225001<151234600<1071227001<=1071227001+12288+32768-1<1291227001
    record('Seed disjoint from D81 81000001..81103000, D15-repl 151225001..151234600, D107',1071227001,'..',1071227001+12288+32768-1)
    for f in ['PREREG.md','sample.log','measure.log','measure.lock','DEVIATIONS.md','output.txt','brief.md']:
        record('D129 last write',f,time.strftime('%F %T %Z',time.localtime((ORIG/f).stat().st_mtime)))

def generated(m,books,obs):
    assert len(books)==16384 and obs['first_seed']==1291227001 and obs['vocabulary']==m.vocab
    assert all(len(b)==81 and b[0]=='~' and '＊' not in b and not set(b).difference(m.id) for b in books)
    first=obs['first_seed']; spread=[(len(books)-1)*i//15 for i in range(16)]
    assert str(spread) in LOG
    other=[1]+random.Random(91627129).sample([a for a in range(len(books)) if a not in spread+[1]],15)
    for which,ids in [('original',spread),('additional',other)]:
        for k in ids: assert m.generate('~',80,temperature=.85,seed=first+k)==books[k], k
        record(f'{which} stock generate() equality {len(ids)}/{len(ids)} offsets',ids)
    assert m.generate('~',80,temperature=.85,seed=20261227)+'\n'==(ORIG/'poem.txt').read_text()
    record('Stock JSONL',f'{len(books):,}','seeds',first,'..',first+len(books)-1,'starter ~, length 81, 80 draws T=0.85; ritual poem 20261227 exact')

def categories(m):
    # D15 recovered marks, not the rescaled/centered raw values in the checkpoint.
    sheet={}
    for line in (HERE.with_name('20261224-wave2-D15')/'sheet.tsv').read_text().splitlines()[1:]:
        c,_,_,sound=line.split('\t')
        sheet[c]=[int(z.split(':')[0]) for z in sound.split() if z.endswith(':1') and 96<=int(z.split(':')[0])<=114]
    rows={}
    for k,ch in enumerate(m.vocab):
        if not ('\u4e00'<=ch<='\u9fff'): continue
        marks=sheet[ch]
        if ch in '兒而耳二':
            assert not marks
            continue
        r,=marks
        assert r==int(m.W['descriptors'][96:115,k].argmax())+96
        rows[k]=r
    pool={r:[k for k,v in rows.items() if v==r] for r in range(96,115)}
    assert len(rows)==372 and set(rows.values())==set(pool)
    prev=(D81/'output.txt').read_text()
    for r,ids in pool.items():
        name=m.decode(ids)
        line,=[line for line in prev.splitlines() if line.startswith(f'{r}-') and name in line]
        record('D81 unique full mark',r,len(ids),name)
    assert set(m.decode(pool[108]))==set('音君心新今金盡雲琴親信尋') and set(m.decode(pool[110]))==set('夢聲生風等曾更疼成能燈冷逢')
    return rows,pool

def natural(b):
    # Within each ~ split collect the ordered offset lists of completed Han-bearing clauses.
    start=0
    for chunk in b.split('~'):
        old=None; indices=[]
        for j,char in enumerate(chunk,start):
            if '\u4e00'<=char<='\u9fff':indices.append(j)
            if char in '。？！\n' and indices:
                if old is not None: yield old,indices
                old=indices[-1]; indices=[]
        if start+len(chunk)<len(b) and indices and old is not None: yield old,indices
        start+=len(chunk)+1

def assignments(m,books,obs,rows,pool):
    rng,rngd,rngm,rngp=map(random.Random,[12901,12902,12904,12909]); unrel=sorted(set(pool)-{108,110})
    pages=[]; ne=Counter(); adj=0
    for j,b in enumerate(books):
        es=[]
        for i,inds in natural(b):
            adj+=1; fam=rows.get(m.id[b[i]])
            if fam in (108,110):
                es.append((i,inds,fam)); ne[fam]+=1
        if not es:continue
        i,inds,r=rng.choice(es); own=m.id[b[i]]
        cols=[rngd.choice(pool[218-r]),rngd.choice([a for a in pool[r] if a!=own])]
        cols.extend(rngd.choice(pool[s]) for s in rngd.sample(unrel,2))
        pages.append(dict(poem=j,cue=i,han=inds,slot=inds[-1],way=int(r==110),donors=cols))
    n=len(pages)
    assert pages==obs['slots'][:obs['n']] and n==obs['n']
    ways=[[j for j,p in enumerate(pages) if p['way']==w] for w in [0,1]]
    record('Rebuilt slots and donors exact: completed same-stanza adjacencies',adj,'eligible',sum(ne.values()),ne,'selected',f'{n:,}',[f'{len(l):,}' for l in ways])
    assert adj==172301 and ne=={108:5203,110:6822} and [len(l) for l in ways]==[3000,4036]
    checked=set(); pairs=[]; avail=[]
    # Prioritize the same preceding token, then similar absolute position. Draw ties in pool order.
    for labels in ways:
        ids=labels.copy(); rngm.shuffle(ids); h=len(ids)//2
        candidates=defaultdict(list); support=0
        for j in ids[h:]:
            pp=pages[j]; s=books[pp['poem']]; c=pp['cue']; ix=pp['han']
            for rank,pos in enumerate(ix[:-1],1):
                candidates[(rank,pos-c,s[c:ix[0]])].append((j,pos,s[pos-1]))
        for e in ids[:h]:
            p=pages[e]; s=books[p['poem']]; a=p['cue']; z=p['slot']; ix=p['han']
            possible=candidates.get((len(ix),z-a,s[a:ix[0]]),[]); support+=bool(possible)
            scores=[(v!=s[z-1],abs(z-k),rngm.random(),jj,k) for jj,k,v in possible if jj not in checked]
            if not scores:continue
            diff,_,_,jj,k=min(scores); checked.add(jj)
            y=pages[jj].copy(); y.update(slot=k,donors=p['donors'])
            assert k!=y['han'][-1] and y['han'].index(k)+1==len(ix) and y['way']==p['way']
            pairs.append([e,len(pages),not diff]); pages.append(y)
        avail.append(support)
    assert pairs==obs['matches'] and pages==obs['slots'] and len({pages[j]['poem'] for p in pairs for j in p[:2]})==2*len(pairs)
    assert all(books[pages[i]['poem']][pages[i]['slot']-1]==books[pages[j]['poem']][pages[j]['slot']-1] if same else books[pages[i]['poem']][pages[i]['slot']-1]!=books[pages[j]['poem']][pages[j]['slot']-1] for i,j,same in pairs)
    record('Match algorithm exact; disjoint pairs',f'{len(pairs):,}', 'available',avail,'by direction',Counter(pages[x]['way'] for x,_,_ in pairs),'prev exact',sum(k for _,_,k in pairs),'non-openings',sum(len(pages[x]['han'])>1 for x,_,_ in pairs))
    picks=sum([rngp.sample(ids,384) for ids in ways],[]); picks.sort(key=lambda i:pages[i]['slot'])
    axes=rngp.sample(list(itertools.combinations(unrel,2)),39)
    axis_chars=[m.decode([rngp.choice(pool[lo]),rngp.choice(pool[hi])]) for lo,hi in axes]
    assert picks==obs['picks'] and axis_chars==obs['axis_chars'] and len(set(axes))==39
    record('Panel assignments exact 39 distinct row pairs; 384 per direction, total',len(picks))
    p=pages[0]; example=books[p['poem']][:p['slot']]; assert example.endswith('聲音。知') and m.decode(p['donors'][:2])=='疼新' and m.vocab[m.id[example[p['cue']]]]=='音'
    record('Example from actual seed',obs['first_seed']+p['poem'],repr(example),'cross/same',m.decode(p['donors'][:2]),'observed',books[p['poem']][p['slot']])
    return [SimpleNamespace(**p) for p in pages]

class Readout:
    # No imported D129 functions and no use of the stock forward for measured scores.
    def __init__(self,m):
        self.m=m; W=m.W
        self.D=W['descriptors'].T.contiguous(); self.M=W['input.meaning'].T.contiguous(); self.X=W['input.word'].T.contiguous()
        self.E=self.X+self.D@self.M; self.U=W['output.word']+W['output.meaning']@W['descriptors']
        assert t.allclose(self.E,m.embed,atol=1e-14,rtol=0) and t.equal(self.U.T,m.unembed)
        self.W=W
        self.VO={n:W[n+'.v'].T@W[n+'.o'].T for n in (f'layers.{i}.heads.{j}' for i in [0,1] for j in [0,1])}
        self.ct=0; self.normerr=0.; self.anchor=0.
    def replace(self,cues,donors):
        cards=self.D[cues].clone(); cards[:,96:115]=self.D[donors,96:115]
        assert t.equal(cards[:,:96],self.D[cues,:96]) and t.equal(cards[:,115:],self.D[cues,115:])
        return self.X[cues]+cards@self.M
    def projection(self,low,high):
        direction=(self.D[high,96:115]-self.D[low,96:115])@self.M[96:115]
        return direction/direction.norm(dim=-1,keepdim=True)
    def inputs(self,ids,loc,don,w,axes):
        b=t.arange(len(ids)); cue=ids[b,loc]; base=self.E[cue]; alt=self.replace(cue,don[:,0]); size=(alt-base).norm(dim=1)
        if axes is None:
            controls=base+size[:,None]*self.projection(don[:,2],don[:,3]); same=self.replace(cue,don[:,1]); edited=t.stack((base,alt,same,controls),dim=1)
            eq=edited[:,3:]
        else:
            unit=self.projection(axes[:,0],axes[:,1]); edited=base[:,None]+((1-2*w)*size)[:,None,None]*unit[None]; eq=edited
        self.normerr=max(self.normerr,float(((eq-base[:,None]).norm(dim=-1)-size[:,None]).abs().max()))
        arm=len(edited[0]); x=self.E[ids][:,None].expand(-1,arm,-1,-1).clone(); x[b,:,loc,:]=edited
        x=x.flatten(0,1); labels=ids[:,None].expand(-1,arm,-1).reshape(len(x),-1)
        assert t.equal(labels.view(len(ids),arm,-1),ids[:,None].expand(-1,arm,-1))
        self.ct+=len(x)
        return x,labels,arm
    def predict(self,x,ids):
        W=self.W; length=x.size(1); upper=t.ones(length,length,dtype=t.bool).triu(1)
        def norm(z): return z*t.rsqrt((z*z).mean(dim=2,keepdim=True)+1e-6)
        def score(h,layer,j,final=False):
            # Shift half of projected keys using slicing, mask future slots exactly.
            q=(h[:,-1:] if final else h)@W[layer+'.q'].T; k=h@W[layer+'.k'].T
            delayed=k.roll(1,dims=1); delayed[:,0,:64]=0.; delayed[:,:,64:]=k[:,:,64:]
            z=t.bmm(q,delayed.transpose(1,2))*math.sqrt(1./128.)
            z+=W['position.'+str(j)][length-z.size(1):length,:length]
            return z if final else z.masked_fill_(upper,-math.inf)
        for i in (0,1):
            h=norm(x); root=f'layers.{i}'
            for j in (0,1):
                n=root+'.heads.'+str(j); att=score(h,n,j).softmax(-1)
                x=x+t.bmm(att,h@self.VO[n])
            x=x+((norm(x)@W[root+'.first'].T).clamp_min_(0.)@W[root+'.second'].T)
        h=norm(x); copy=score(h,'pointer',2,True).squeeze(1)
        logits=h[:,-1]@self.U+W['bias'][length-1]; vocab=logits.softmax(1)
        share=(copy.logsumexp(1)-logits.logsumexp(1)).sigmoid_().unsqueeze(1)
        raw=(1-share)*vocab; raw.scatter_add_(1,ids,share*copy.softmax(1))
        assert (raw.sum(1)-1).abs().max()<1e-12
        samp=raw.pow(1/.85); samp[:,1]=0.; samp/=samp.sum(1,keepdim=True)
        return raw,vocab,samp

def check_gate(m,pages,books):
    # Replay D129's separate reported tolerance with the stock forward and both ways of constructing cue embeddings.
    import copy
    def text(p): return books[p.poem][:p.slot]
    def repeated(p): return text(p).count(text(p)[p.cue])>1
    pp=[]
    for w,r in itertools.product((0,1),(False,True)):
        pp.extend([p for p in pages if p.way==w and repeated(p)==r][:5])
    ids=t.nn.utils.rnn.pad_sequence([t.tensor(m.encode(text(p))) for p in pp],batch_first=True)
    W=m.W; cols=W['input.meaning'][:,96:115]@W['descriptors'][96:115]
    q=t.tensor([p.cue for p in pp]); ix=t.arange(len(q)); tok=ids[ix,q]; donors=t.tensor([p.donors for p in pp]); off=t.tensor([p.slot-1 for p in pp]); arms=4
    sub=cols.T[donors[:,0]]-cols.T[tok]; sm=cols.T[donors[:,1]]-cols.T[tok]; alt=cols.T[donors[:,3]]-cols.T[donors[:,2]]
    changes=t.stack([sub*0,sub,sm,alt*(sub.norm(dim=1)/alt.norm(dim=1))[:,None]],1)
    class Prefetched:
        def __init__(self,x): self.x=x
        def __getitem__(self,i): return self.x
    def pred(i,x):
        obj=copy.copy(m); obj.embed=Prefetched(x); return obj.forward(i)
    feed=ids.repeat_interleave(arms,0); em=m.embed[feed]; em[t.arange(len(feed)),q.repeat_interleave(arms)]+=changes.flatten(0,1)
    prob=pred(feed,em)[t.arange(len(feed)),off.repeat_interleave(arms)].exp().view(len(ids),arms,-1)
    assert t.equal(prob[:,0],m.forward(ids)[ix,off].exp())
    err=0.
    for i,p in enumerate(pp):
        active=ids[i:i+1,:p.slot]
        for k in (0,1,2):
            x=m.embed[active]; loc=tok[i]
            if k:
                d=W['descriptors'][:,loc].clone(); d[96:115]=W['descriptors'][96:115,p.donors[k-1]]
                x[0,p.cue]=W['input.word'][:,loc]+W['input.meaning']@d
            assert (x-em[arms*i+k,:p.slot]).abs().max()<1e-12
            err=max(err,float((prob[i,k]-pred(active,x)[0,-1].exp()).abs().max()))
    record('D129 validation replay: doubled stock forward, independent rebuild',len(pp),'prefixes incl',sum(repeated(p) for p in pp),'repeated; max abs error',f'{err:.3g}')
    assert f'max raw error={err:.3g}' in LOG and err<1e-10

def measure(m,obs,books,pages,pool):
    net=Readout(m); allids=t.tensor([m.encode(b) for b in books]); codes=t.tensor([p.poem for p in pages]); cues=t.tensor([p.cue for p in pages]); donors=t.tensor([p.donors for p in pages]); ways=t.tensor([p.way for p in pages]); n=len(pages)
    data=t.tensor(obs.pop('data')); tv=t.tensor(obs.pop('tv')); counts=t.tensor(obs.pop('counts')); panel=t.tensor(obs.pop('panel')); picks=obs['picks']
    assert tuple(data.shape)==(n,4,3,4,2) and tuple(panel.shape)==(768,3,41,2) and tuple(tv.shape)==(n,4)
    assert t.equal(data[picks,0,:,:2],panel[:,:,:2])
    axes=t.tensor([m.encode(x) for x in obs['axis_chars']]); ax_parts=axes.split(13); breaks=defaultdict(list)
    for j,x in enumerate(pages): breaks[x.slot].append(j)
    def masks(p):
        # literal character-set logic, no pad tokens and no arm-dependent masks
        b=books[p.poem]; avail=set(m.encode(b[:p.slot])); all_masks=[]
        for exc in [2,1]:
            banned={m.id[b[p.cue]],*p.donors[:exc]}; both=[set(pool[110-2*p.way])-banned,set(pool[108+2*p.way])-banned]
            all_masks.append([[sorted(x) for x in both],[sorted(x-avail) for x in both],[sorted(x&avail) for x in both]])
        return all_masks
    ms=t.zeros(n,2,3,2,len(m.vocab),dtype=t.bool)
    for j,p in enumerate(pages):
        for h,read in enumerate(masks(p)):
            for g,split in enumerate(read):
                for f,words in enumerate(split): ms[j,h,g,f,words]=True
    assert t.equal(ms[:,0].sum(-1),counts)
    assert (counts[:,1]>0).all()
    # Instead of storing more model outputs, check every saved scalar directly at its own slot.
    err=t.zeros(4); pe=te=le=ve=0.; unit=0
    def masses(dist,mask):
        return (dist[:,:,None,None,:]*mask[:,None]).sum(-1).transpose(1,2)
    def compare(expected,actual):
        assert t.equal(expected==0,actual==0)
        return max(float((expected-actual).abs().max()),0.),float((expected.clamp_min(1e-300).log()-actual.clamp_min(1e-300).log()).abs().max())
    for length,group in sorted(breaks.items()):
        for idx in t.tensor(group).split(24):
            ids=allids[codes[idx],:length]; x,feed,arms=net.inputs(ids,cues[idx],donors[idx],ways[idx],None)
            a,v,s=[z.reshape(len(idx),arms,-1) for z in net.predict(x,feed)]
            if idx[0]==group[0]:
                stock=m.forward(ids[:1])[0,-1].exp(); net.anchor=max(net.anchor,float((a[0,0]-stock).abs().max()))
            sm=ms[idx]; pr=t.stack([masses(a,sm[:,0]),masses(v,sm[:,0]),masses(s,sm[:,0]),masses(a,sm[:,1])],dim=1)
            assert pr.isfinite().all()
            _,ee=compare(data[idx],pr); le=max(le,ee); err=t.maximum(err,(pr-data[idx]).abs().amax(dim=(0,2,3,4)))
            te=max(te,float(((a-a[:,:1]).abs().sum(-1)*.5-tv[idx]).abs().max()))
            ot=pr[:,:2,1].log().diff(dim=-1); ve=max(ve,float((ot[:,0]-ot[:,1]).abs().max()))
            unit+=len(idx)
    assert unit==n and max(le,err.max(),te,ve,net.anchor)<1e-10
    record('INDEPENDENT FORWARD all',unit,'exact-length prefixes, 4 arms; counts all/seen/unseen exact; max stock error vs stock code across',len(breaks),'lengths =',net.anchor)
    record('Max mass errors raw, vocab, temperature, 2-exclusion',err.tolist(),'all scalar checks',data.numel(),'TV max',te,'max abs log mass error',le,'unseen vocab-only log ratio max error',ve,'elapsed',time.monotonic()-START)
    bylength=defaultdict(list)
    for j,index in enumerate(picks):bylength[pages[index].slot].append(j)
    for length,group in bylength.items():
        for js in t.tensor(group).split(6):
            idx=t.tensor(picks)[js]; ids=allids[codes[idx],:length]; pred=[]
            for z in ax_parts:
                x,feed,arms=net.inputs(ids,cues[idx],donors[idx],ways[idx],z)
                p=net.predict(x,feed)[0].reshape(len(idx),arms,-1)
                pred.append(masses(p,ms[idx,0]))
            pred=t.cat(pred,dim=2); a,b=compare(panel[js,:,2:],pred); pe=max(pe,a); le=max(le,b)
    assert max(le,pe,net.normerr)<1e-10
    record('Full coherent placebo replay,',len(picks),'pages,',len(axes),'directions with reversal; max panel mass error',pe,'max across all log masses',le,'norm error',net.normerr,'model probe rows',net.ct)
    record('All per-page counts, zero patterns, TVs, four readouts and coherent panel verified. Elapsed seconds',time.monotonic()-START)

if __name__=='__main__':
    record('D129-v stock, design and measurement audit',time.strftime('%F %T %Z'))
    initial=seals(); record('SHA256 before',initial); chronology(); books,obs=fetch()
    try: m=load(threads=1)
    except Exception as exc:
        Path('blocked.txt').write_text(f'blocked: {exc}\n'); raise
    assert t.get_num_threads()==1 and os.nice(0)>=15 and m.embed.device.type=='cpu' and m.embed.dtype==t.float64
    record('torch',t.__version__,'threads',t.get_num_threads(),'device',m.embed.device,'nice',os.nice(0))
    weights=[v.clone() for v in (*m.W.values(),m.embed,m.unembed)]
    generated(m,books,obs); rows,pool=categories(m); pp=assignments(m,books,obs,rows,pool); check_gate(m,pp,books)
    measure(m,obs,books,pp,pool)
    assert all(t.equal(x,y) for x,y in zip(weights,(*m.W.values(),m.embed,m.unembed)))
    after=seals(); assert initial==after; record('After: model and registration SHA256 intact; input, output and all weight tensors unchanged',sha(WP),sha(ORIG/'PREREG.md'),sha(HERE/'PREREG.md'))
    record('MODEL AND DATA CHECKS PASS')
