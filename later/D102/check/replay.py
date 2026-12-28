"""D102-v: from run directory via dpy replay.py. No D102 code imports or execution.
Adjudicate the two event files at the observation level before using them as
sufficient records in analyze.py. Local RAM hooks, stock weights, CPU double.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import csv, gzip, json, hashlib, math, os, time, traceback, re
from collections import Counter, defaultdict
from datetime import datetime
HERE=Path(__file__).resolve().parent
assert __debug__ and HERE==Path.cwd()
ORIG=HERE.parent/'20261227-burn-D102'
OLD=HERE.parent/'20261225-burn-D02-repl'
BASE=Path('~/Projects/daughter-eim1')
WD=BASE/'weights/daughter-eim1'
TOOL=HERE.parents[1]/'tools'
sys.path.insert(0,str(TOOL))
S=1271020000
N=6400
H=1264
T=80
U=97
cut=0.714310359104622
report=(ORIG/'output.txt').read_text()

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def log(*args):
    print(*args,file=out,flush=True)
    print(*args,flush=True)

def guards(stage):
    log(stage,datetime.now().astimezone().isoformat())
    assert sha(HERE/'PREREG.md')=='6fca8c11d4941251f513c7ef4b7e31274155cbb05d55257cec5e8b852234af5f'
    assert sha(ORIG/'PREREG.md')=='2d1661e618572e78c7ae5fd3f99bd882fb9b2bfae47645b0f8f97bcc38322b38'
    assert sha(WD/'model.safetensors')=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert sha(OLD/'cuts-C.tsv')=='ea3f5ab5f63ff7cf3d3cda2e0245fe88f2bf035ea05d36f913f8991f3ce0ee08'
    for p in [WD/'model.safetensors',WD/'config.json',TOOL/'common.py',BASE/'daughter.py',ORIG/'PREREG.md',ORIG/'analyze.py',*[OLD/f for f in ['cuts-B.tsv','cuts-C.tsv','poems-C.jsonl','stream.py']]]:
        assert all(stage2+' '+p.name+' sha256 '+sha(p) in report for stage2 in ('PRE','POST'))
    for f in ['poems.jsonl','poem.txt','natural-events.tsv.gz','grid-events.tsv.gz']:
        assert sha(ORIG/f) in report
    for p in [WD/'model.safetensors',HERE/'PREREG.md',Path(__file__)]:log(stage,p.name,'sha256',sha(p))
    snapshot={p.name:sha(p) for p in ORIG.iterdir() if p.is_file()}
    if stage=='PRE':
        for k,v in sorted(snapshot.items()):log('D102 source',k,v)
        assert (ORIG/'design.py').stat().st_mtime < (ORIG/'PREREG.md').stat().st_mtime < (ORIG/'analyze.py').stat().st_mtime < (ORIG/'poems.jsonl').stat().st_mtime < (ORIG/'brief.md').stat().st_mtime
        log('D102 chronology and both sets of pins agree with disk')
    return snapshot

def setup():
    global m,w,t,daughter,J,X,write,norm,base_rms
    try:
        import torch as t
        from common import load, WDIR
        import daughter
        assert Path(WDIR)==WD
        m=load(threads=1)
    except Exception as exc:
        log('blocked:',repr(exc));raise
    w=m.W; base_rms=daughter.rms_norm
    write=w['layers.1.second']
    norm=t.linalg.vector_norm(write,dim=0)
    J,X=m.encode('見相')
    assert X==64 and m.id['＊']==1 and norm.min()>0
    assert t.get_num_threads()==1 and os.nice(0)>=15 and write.dtype==t.float64 and write.device.type=='cpu'
    log('D102-v stock',t.__version__,write.device,write.dtype,'threads',t.get_num_threads(),'nice',os.nice(0),'id(見)',J)

def pages(p,s,n):
    rows=[json.loads(z) for z in p.open()]
    assert len(rows)==n and [r['seed'] for r in rows]==list(range(s,s+n))
    assert all(set(r)=={'seed','text'} and len(r['text'])==T+1 and r['text'][0]=='~' for r in rows)
    x=t.tensor([m.encode(r['text']) for r in rows]);assert not (x==1).any()
    return x

def anchor():
    for arm in ['B','C']:
        row,=[r for r in csv.DictReader((OLD/f'cuts-{arm}.tsv').open(),delimiter='\t') if r['layer']=='1' and r['neuron']==str(U)]
        assert row['passes']==str(int(arm=='C')) and row['target']=='相' and int(row['id'])==64
        log('D02-repl',arm,'L1 n97',row)
    assert row['threshold_ge']==str(cut)
    ids=pages(OLD/'poems-C.jsonl',183758000,480)[:,:T]
    a=[]
    for b in ids.split(32):
        cache={}; m.forward(b,cache); a.append(cache['layers.1.mlp'][:,:,U].clone())
    a=t.cat(a); active=a>=cut; tag=ids==X
    counts=[int(z.sum()) for z in (active&tag,active,tag)]
    assert counts==[int(row[k]) for k in ('hits','fires','support')]
    # Check inclusive cut against the middle of the boundary activations on C.
    mid=(a[active].min().item()+a[~active].max().item())/2
    assert abs(mid-cut)<1e-12
    log('C replay',len(ids),'poems; current 相 if L1 n97 >=',cut,'hits/calls/targets',counts,'boundary midpoint',mid,'PASS')

def controls(ids):
    c=Counter(ids.flatten().tolist());free={i for i in c if '\u4e00'<=m.vocab[i]<='\u9fff'}-set(m.encode('相聽夢見'))
    allids=m.encode('相聽夢')
    for cue in allids[:]:
        near=sorted(free,key=lambda i:(abs(math.log(c[i])-math.log(c[cue])),i))[:3]
        allids.extend(near);free-=set(near)
        log('Nearest log frequencies',[(m.vocab[i],c[i]) for i in [cue]+near])
    assert m.decode(allids)=='相聽夢暖青願字月名得說歌'
    return allids

def drawprobs(lp):
    q=lp.clone();q[...,1]=-t.inf
    return t.softmax(q/0.85,dim=-1)

def stock(ids):
    # Tap only inputs to the last RMS in this process. No model source or weight edits.
    saved=[]
    def tap(x):
        saved[:]=[x]
        return base_rms(x)
    cache={}
    daughter.rms_norm=tap
    try: lp=m.forward(ids,cache)
    finally: daughter.rms_norm=base_rms
    return lp,cache['layers.1.mlp'],saved[0]

def sampler(ids,lp,start):
    # Check all draws by prefix induction: each saved next id must be exactly
    # what stock softmax and that seed's next RNG draw produce at this input.
    for i,p in enumerate(drawprobs(lp)):
        gen=t.Generator().manual_seed(start+i)
        draws=t.cat([t.multinomial(q,1,generator=gen) for q in p])
        assert t.equal(draws,ids[i,1:]),(start+i,(draws!=ids[i,1:]).nonzero().tolist())

def ledger(x,a):
    call=a>=cut; target=x==X;good=call&target;err=call&~target
    counts=t.stack([v.sum(1) for v in (good,call,target,err,target&~call,call&target[t.arange(len(x))-1])],1)
    saved=list(csv.reader((ORIG/'read.tsv').open(),delimiter='\t'))
    assert saved[0]==['seed','hits','calls','targets','false_positive','miss','shift_hits']
    assert [list(map(int,r)) for r in saved[1:]]==[[S+i]+v for i,v in enumerate(counts.tolist())]
    pairs=(target|call).nonzero().tolist();worst=0
    with (ORIG/'calls-or-targets.tsv').open() as f:
        for (i,j),r in zip(pairs,csv.DictReader(f,delimiter='\t'),strict=True):
            assert (int(r['seed']),int(r['t']),r['char'],int(r['call']),int(r['target']))==(S+i,j,repr(m.vocab[x[i,j]]),int(call[i,j]),int(target[i,j]))
            worst=max(worst,abs(float(r['activation'])-a[i,j].item()))
    assert worst<1e-9
    log('READ per poem and per call/target ledgers verified',len(x),len(pairs),'max discrepancy',worst,'min margin',float(abs(a-cut).min()))
    log('READ hits calls targets FP FN shift',counts.sum(0).tolist(),'contributing poems',counts.bool().sum(0).tolist())
    log('false alarms',Counter(m.decode(x[err].tolist())))
    log('prevalence %.3f%%'%(100*target.double().mean().item()))

def load_events(mode):
    rows={}
    with gzip.open(ORIG/(mode+'-events.tsv.gz'),'rt') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            seed=int(r.pop('seed')); ch=r.pop('cue'); k=(seed-S,int(float(r['pos'])),ch)
            assert k not in rows
            rows[k]={field:float(x) if x!='NA' else math.nan for field,x in r.items()}
    return rows

class Intervention:
    # Directly edit only the last input's post-ReLU cache for independent stock checks.
    def __init__(self,unit,value):self.unit=unit;self.value=value;self.n=0
    def __setitem__(self,k,v):
        if k=='layers.1.mlp':
            self.n+=1
            v[t.arange(len(v)),-1,self.unit]=self.value

class Study:
    def __init__(self,mode,cues):
        self.mode=mode; self.cues=cues;self.rows=load_events(mode)
        self.count=len(self.rows);self.maxerr=defaultdict(float)
        self.sums=defaultdict(lambda:t.zeros(384,dtype=t.double));self.n=Counter(); self.gains=Counter()
        self.nd=Counter();self.hooks=Counter();self.samples=Counter()
    def compare(self,k,a,b):
        assert a.shape==b.shape and t.equal(a.isnan(),b.isnan()),k
        delta=(a-b).nan_to_num().abs().max().item()
        self.maxerr[k]=max(self.maxerr[k],delta)
        assert delta<1e-9,(k,delta)
    def process(self,ids,pids,rows,pos,lp,act,h):
        if not len(rows):return
        # rows are indices inside this stock batch, repetitions allowed. No
        # stimulus filtering on RHS. Prefix for all edits ends at pos inclusive.
        ct=ids[rows,pos]; cids=[self.cues.index(i) for i in ct.tolist()]
        original=[self.rows.pop((p,j,m.vocab[v])) for p,j,v in zip(pids.tolist(),pos.tolist(),ct.tolist(),strict=True)]
        a=act[rows,pos]; strength=a[:,U]; excess=(strength-cut).clamp_min(0)
        h0=h[rows,pos]; context=base_rms(h)
        allrows=t.arange(len(rows));last=lp[rows,pos]
        raw=last.exp(); p0=drawprobs(last)
        record={'poem':pids,'pos':pos,'cue_index':t.tensor(cids),'act':strength,'high':strength>=cut,'excess':excess,'stock':p0[:,J],'raw':raw[:,J]}
        # Alternative output calculation, neither stock _scores nor the original
        # worker's code: bilinear score in residual space (two matrices), add
        # previous-position term after shifting, exponentiate before gathering
        # by id, then power-normalize AFTER gathering and blocking ＊.
        B,C=[q.T@k/math.sqrt(128) for q,k in zip(w['pointer.q'].chunk(2,0),w['pointer.k'].chunk(2,0))]
        def predict(idx,new):
            vec=new*t.rsqrt((new*new).mean(1,keepdim=True)+1e-6)
            rid=rows[idx]; time=pos[idx]; hidden=context[rid]
            scores=t.bmm(hidden,t.stack([vec@B,vec@C],2))
            scores[t.arange(len(idx)),time,1]=((vec@C)*vec).sum(1)
            logits=scores[:,:,1]+w['position.2'][time,:ids.shape[1]]
            logits[:,1:]+=scores[:,:-1,0]
            logits[t.arange(ids.shape[1])[None,:]>time[:,None]]=-t.inf
            mass=(vec@m.unembed.T+w['bias'][time]).exp()
            mass.scatter_add_(1,ids[rid],logits.exp())
            rawp=mass/mass.sum(1,keepdim=True)
            temp=mass.pow(1/0.85);temp[:,1]=0
            return temp/temp.sum(1,keepdim=True),rawp
        def hook(name,ix,units,values,pred):
            if not len(ix):return
            for k in pos[ix].unique().tolist():
                sub=(pos[ix]==k).nonzero().flatten(); cur=ix[sub]
                page=ids[rows[cur],:k+1].contiguous(); fn=Intervention(units[sub],values[sub])
                test=drawprobs(m.forward(page,fn)[:,-1]);assert fn.n==1
                self.compare('direct_hook_'+name,test,pred[sub]); self.hooks[name]+=len(sub)
        def intervene(unit,vals,name):
            p=p0.clone();r=raw.clone();ix=(a[:,unit]!=vals).nonzero().flatten()
            if len(ix):
                new=h0[ix]+(vals[ix]-a[ix,unit])[:,None]*write[:,unit]
                p[ix],r[ix]=predict(ix,new)
                # All above-cut 相 clip & mute cases plus other cues for a
                # spread of lengths. Forced and calibration checks sampled.
                if name in ('clip','mute'):
                    hold=ix[(strength[ix]>=cut) | ((pids[ix]%211==7)&(pos[ix]%3==1))]
                else:hold=ix[(pids[ix]%401==1) & (t.tensor(cids)[ix]<3)]
                hook(name,hold,t.full_like(hold,unit),vals[hold],p[hold])
            return p,r
        def logodds(p):
            v=p[:,J];return v.log()-(-v).log1p()
        test,q=predict(allrows,h0); self.compare('original unedited',test,p0); self.compare('original raw',q,raw)
        for label,vals in [('clip',strength.clamp_max(cut)),('mute',t.zeros_like(strength))]:
            pred,raw1=intervene(U,vals,label)
            loss=100*(p0-pred)
            record[label]=pred[:,J];record[label+'_pp']=loss[:,J]
            record[label+'_raw_pp']=100*(raw[:,J]-raw1[:,J]);record[label+'_logodds']=logodds(p0)-logodds(pred)
            for v in ct.unique().tolist():
                key=(m.vocab[v],label); part=loss[ct==v]
                self.sums[key]+=part.sum(0);self.n[key]+=len(part);self.gains[key]+=part.clamp_min(0).sum().item()
            # Feasibility from the actual residual lengths. Use normalized
            # write vectors for the donor, not raw neuron-space matching.
            required=(strength-vals)*norm[U]
            ok=(required[:,None]>0)&(a*norm>=required[:,None]); ok[:,U]=False
            cnt=ok.sum(1);cost=t.zeros_like(strength);wins=t.zeros_like(strength)
            assert not (loss[required==0]!=0).any()
            elig=ok.nonzero()
            for block in elig.split(256):
                if not len(block):continue
                ix,unit=block.T;d=required[ix];v=write.T[unit]; amp=t.sqrt((v*v).sum(1))
                delta=v/amp[:,None]*d[:,None]
                self.compare('residual norm',t.linalg.vector_norm(delta,dim=1),d)
                val=a[ix,unit]-d/amp;assert (val>=0).all() and (unit!=U).all()
                dp,_=predict(ix,h0[ix]-delta)
                cost.scatter_add_(0,ix,100*(p0[ix,J]-dp[:,J]));wins.scatter_add_(0,ix,(dp[:,J]>pred[ix,J]).double())
                self.nd[label]+=len(unit)
                pick=(ix*137+unit*23+pids[ix])%1543==1
                hook(label+'_donor',ix[pick],unit[pick],val[pick],dp[pick])
            record[label+'_n']=cnt;record[label+'_donor_pp']=cost/cnt;record[label+'_beat']=wins/cnt
        ctrl,_=intervene(64,t.zeros_like(strength),'n64');record['n64_pp']=100*(p0[:,J]-ctrl[:,J])
        if self.mode=='grid':
            low,_=intervene(U,t.full_like(strength,cut),'low');high,_=intervene(U,t.full_like(strength,cut+.1),'high')
            record['equal_pp']=100*(high[:,J]-low[:,J]);record['equal_logodds']=logodds(high)-logodds(low)
        assert set(record)==set(original[0])
        for k,v in record.items():
            self.compare(k,v.double(),t.tensor([r[k] for r in original],dtype=t.double))
    def finish(self):
        assert not self.rows and self.hooks['clip'] and self.hooks['mute'] and self.hooks['clip_donor']
        log(self.mode,'PASS event keys, fields and NA pattern',self.count,'rows;',len(self.maxerr),'error checks; max',max(self.maxerr.values()))
        log(self.mode,'recomputed donor edits',dict(self.nd),'total',self.nd.total(),'direct stock interventions',dict(self.hooks))
        assert f"'donor_edits': {self.nd.total()}" in report
        log(self.mode,'max absolute error by field vs source TSV / stock reference',dict(self.maxerr))
        for (ch,label),vec in sorted(self.sums.items()):
            key=(ch,label);n=self.n[key];g=self.gains[key]
            if g==0:
                assert f'{self.mode} {ch} {label} no positive mass, rank undefined' in report
                continue
            rank=int((vec>vec[J]).sum())+1; top=(vec/n).argsort(descending=True)[:5]
            s=' '.join(f'{m.vocab[i]!r}:{vec[i]/n:+.6f}' for i in top.tolist())
            line=f'OUTPUT {self.mode} {ch} {label} 見 rank={rank}/384 signed_net_over_positive={float(vec[J])/g:.6f} total_positive_pp={g/n:.6f} top mean pp {s}'
            assert line in report,line
            if ch=='相':
                log(line)
                assert m.vocab[top[0]]=='知' and rank==2
                log(self.mode,ch,label,'top loss 知 %.3f 見 %.3f pp'%(vec[top[0]]/n,vec[J]/n))
        log(self.mode,'all vocabulary rankings/positive shares checked',len(self.n))

def run():
    anchor()
    poems=pages(ORIG/'poems.jsonl',S,N);x=poems[:,:T];cues=controls(x)
    checks=[S,S+5,S+N//2,S+N-1]
    for seed in checks:
        assert m.generate('~',n=T,temperature=.85,seed=seed)==m.decode(poems[seed-S].tolist())
    assert m.generate('~',n=T,temperature=.85,seed=20261227)==(ORIG/'poem.txt').read_text()
    log('Stock.generate exact selected seeds',checks,'ritual poem.txt 20261227 verified; all temp 0.85')
    keep=t.zeros(len(m.vocab),dtype=t.bool);keep[cues]=True
    natural=Study('natural',cues);acts=[]
    for i in range(0,N,48):
        b=x[i:i+48];lp,a,h=stock(b);sampler(poems[i:i+48],lp,S+i)
        acts.append(a[:,:,U].clone());r,p=t.where(keep[b])
        natural.process(b,r+i,r,p,lp,a,h)
    log('Teacher-forced stock RNG replay',N,'/',N,'poems',S,'..',S+N-1,'~ then',T,'draws. Tokens',x.numel(),'mismatches 0')
    ledger(x,t.cat(acts)); natural.finish()
    grid=Study('grid',cues)
    for pos in range(1,T):
        samples=t.arange(pos-1,H,T-1);assert len(samples)==16
        idx=samples.repeat(len(cues));r=t.arange(len(idx))
        b=x[idx,:pos+1].clone();b[:,pos]=t.tensor(cues).repeat_interleave(len(samples))
        lp,a,h=stock(b);grid.process(b,idx,r,t.full_like(r,pos),lp,a,h)
    grid.finish()

if __name__=='__main__':
    with open('replay.txt','w') as out:
        try:
            snap=guards('PRE');setup()
            with t.inference_mode():run()
            assert guards('POST')==snap
            log('D102-v COMPLETE replay PASS, D102 files and weights unchanged')
        except Exception:
            log(traceback.format_exc());raise
