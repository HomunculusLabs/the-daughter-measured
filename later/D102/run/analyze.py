"""D102. From this directory: dispatcher/dpy analyze.py
No autograd, no edits to any tensors belonging to the model. All outputs local.
"""
import sys
sys.dont_write_bytecode = True
import csv, gzip, hashlib, json, math, os, time, traceback
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
assert Path.cwd() == HERE and __debug__
D02 = HERE.parent/'20261225-burn-D02-repl'
ROOT = Path('~/Projects/daughter-eim1')
MODEL = ROOT/'weights/daughter-eim1/model.safetensors'
REG = HERE/'PREREG.md'
FROZEN = {
    REG:'2d1661e618572e78c7ae5fd3f99bd882fb9b2bfae47645b0f8f97bcc38322b38',
    MODEL:'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',
    MODEL.with_name('config.json'):'36905e2a909714a867c95c0b68c1d2563d7e7048c81532bddb2acd359bc80092',
    ROOT/'daughter.py':'f1afeb0d0acbd0552134c7456c0be9619642d320530636df6fdfe314b4d35dfb',
    D02/'cuts-C.tsv':'ea3f5ab5f63ff7cf3d3cda2e0245fe88f2bf035ea05d36f913f8991f3ce0ee08',
    D02/'cuts-B.tsv':'38e9c403f9b921c10999ae1eb9a8475608c93175b8e31f07670d960c70caa287',
    D02/'stream.py':'778fb406e17491aed237bbcf0b5db92b26ea651d2e44bdb5f3277c643c8da834',
    D02/'poems-C.jsonl':'1b6b821fa364cadcf54e58f36e2b06b7692ac3968bcc5745b1a3c3f0f3047b1c',
    HERE.parents[1]/'tools/common.py':'99b8ab5645c1c93a8c4d10b030f6e2fb8fce088603328debcd12e6d91d8e6cc5',
}
UNIT, VIP, CUT = 97, '相聽夢', 0.714310359104622
N, T, SEED, TEMP, BOOTS, GRID = 6400, 80, 1271020000, 0.85, 5000, 1264
START = time.monotonic()

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def log(*args): print(*args, file=out, flush=True)
def progress(*args): print(f'[{time.monotonic()-START:.1f}s]', *args, flush=True)
def integrity(tag):
    log(tag,datetime.now().astimezone().isoformat(timespec='seconds'))
    for p,expected in FROZEN.items():
        actual = sha(p)
        log(tag,p.name,'sha256',actual)
        assert actual == expected, p
    log(tag,'analyze.py sha256',sha(__file__))

def setup():
    global t, F, m, W, rms, Stream, X, J, L, E, D
    sys.path.insert(0,str(HERE.parents[1]/'tools'))
    sys.path.insert(0,str(D02))
    try:
        import torch as t
        from common import load, WDIR
        from daughter import rms_norm as rms
        from stream import Stream
        assert Path(WDIR)/'model.safetensors' == MODEL
        m = load(threads=1)
    except Exception as ex:
        log('blocked:', repr(ex)); raise
    F = t.float64
    W = m.W
    X,J,L = [m.id[c] for c in '相見聽']
    E = W['layers.1.second'].T.contiguous()
    D = E.norm(dim=1)
    assert (D>0).all() and X == 64 and m.id['＊']==1
    assert tuple(m.c[k] for k in ('layers','heads','width','vocab'))==(2,2,128,384)
    log('torch',t.__version__,m.embed.dtype,m.embed.device,'threads',t.get_num_threads(),'nice',os.nice(0))
    assert m.embed.dtype==F and m.embed.device.type=='cpu' and t.get_num_threads()==1 and os.nice(0)>=15
    log('D102 | D02-repl frozen any-cut read, then cue-only write | EIM-1 | D79 and D32 are context, not data')
    for arm in ('B','C'):
        with (D02/f'cuts-{arm}.tsv').open(encoding='utf8',newline='') as f:
            row, = [r for r in csv.DictReader(f,delimiter='\t') if (r['layer'],r['neuron'])==('1','97')]
        log('discovery only',arm,row)
        if arm=='C':
            assert (row['target'],row['id'],row['threshold_ge'])==('相','64',str(CUT))
            assert [int(row[k]) for k in ('hits','fires','support')]==[42,45,46]
    log(f'FREEZE L1 n97 >= {CUT} on current 相 inclusive; 90% precision and 90% recall, no refit')

def error(x,y):
    assert x.shape==y.shape
    return (x-y).abs().max().item()

def sampled(lp):
    z = lp/TEMP
    z[...,1] = -t.inf
    return z.softmax(-1)

def anchor():
    lines=[json.loads(s) for s in (D02/'poems-C.jsonl').read_text().splitlines()]
    assert [x['seed'] for x in lines]==list(range(183758000,183758480))
    pages=t.tensor([m.encode(x['text']) for x in lines])
    assert pages.shape==(480,81) and not (pages==1).any()
    pages=pages[:,:T]
    a=[]
    for ids in pages.split(48):
        cache={}; m.forward(ids,cache); a.append(cache['layers.1.mlp'][:,:,UNIT].clone())
    a=t.cat(a); call=a>=CUT; true=pages==X
    counts=[int(x.sum()) for x in (true&call,call,true)]
    log(f'ANCHOR C archived poems={len(pages)} positions={pages.numel()} hits/calls/targets={counts} P={counts[0]/counts[1]:.6f} R={counts[0]/counts[2]:.6f} nearest_cut={float((a-CUT).abs().min()):.8g}')
    assert counts==[42,45,46]
    log('ANCHOR C PASS, excluded from fresh data')

def generate():
    # The incremental code is hash-pinned to D02-repl. Use stock cache for measurement.
    log(f'Fresh seeds={SEED}..{SEED+N-1} poems={N} ~ + {T} draws T={TEMP}, block ＊, positions 0..79 Npos={N*T}')
    reader=Stream(m)
    pages=[]; activations=[]; refs=[]; ma=ml=0.
    batch=64
    for start in range(SEED,SEED+N,batch):
        rng=[t.Generator().manual_seed(s) for s in range(start,min(start+batch,SEED+N))]
        state=reader.blank(); toks=[t.full((len(rng),),m.id['~'],dtype=t.long)]
        act=[]; probs=[]
        for i in range(T):
            state,a,_,lp=reader.step(toks[-1],state,i)
            act.append(a[:,128+UNIT].clone()); probs.append(lp)
            toks.append(t.cat([t.multinomial(q,1,generator=g) for q,g in zip(sampled(lp),rng,strict=True)]))
        full=t.stack(toks,1); pages.append(full)
        assert not (full==1).any()
        cache={}; orig=m.forward(full[:,:T],cache)
        activations.append(cache['layers.1.mlp'][:,:,UNIT].clone())
        refs.append(sampled(orig)[:,:,J].clone())
        ma=max(ma,error(t.stack(act,1),activations[-1])); ml=max(ml,error(t.stack(probs,1),orig))
        assert ma<1e-9 and ml<1e-9
        if len(pages)%20==0: progress('new poems',start+len(rng)-SEED)
    raw=t.cat(pages)
    probes=[0, N//2, N-1]
    for i in probes:
        assert m.decode(raw[i].tolist()).encode()==m.generate('~',T,temperature=TEMP,seed=SEED+i).encode()
    with open('poems.jsonl','w',encoding='utf8') as f:
        for i,ids in enumerate(raw.tolist()):
            print(json.dumps(dict(seed=SEED+i,text=m.decode(ids)),ensure_ascii=False),file=f)
    log(f'GENERATION PASS stock generates matched seeds={[SEED+i for i in probes]}; all positions vs forward max_abs logp={ml:.3g} n97={ma:.3g} poems.jsonl sha256={sha("poems.jsonl")}')
    return raw[:,:T].contiguous(),t.cat(activations),t.cat(refs)

def choose(pages):
    cnt=t.bincount(pages.flatten(),minlength=384).tolist()
    train=((W['bias'][0].exp()*57714/384).round().long()-1).tolist()
    assert sum(train)==57330
    controls=[]; used=set(VIP+'見')
    for c in VIP:
        avail=[i for i,ch in enumerate(m.vocab) if '\u4e00'<=ch<='\u9fff' and cnt[i]>0 and ch not in used]
        v=cnt[m.id[c]]
        top=sorted(avail,key=lambda k:(abs(math.log(cnt[k]/v)),k))[:3]
        chosen=m.decode(top); used.update(chosen); controls.append(chosen)
        log(f'FREQ match {c}: generated count / bias census (D17) / generated ratio vs cue', ' '.join(f'{m.vocab[k]}={cnt[k]}/{train[k]}/{cnt[k]/v:.5f}' for k in [m.id[c],*top]))
    cues=VIP+''.join(controls)
    assert len(set(cues))==12
    return cues

class Cases:
    """All rows in a batch have length t+1 and are truncated right at the cue."""
    def __init__(self,ids):
        self.ids=ids; self.pos=ids.shape[1]-1
        x=m.embed[ids]
        for l in range(2):
            h=rms(x); d=0
            for i in range(2):
                k=f'layers.{l}.heads.{i}'
                att=m._scores(h,k,i).softmax(-1)
                d=d+(att @ (h@W[k+'.v'].T))@W[k+'.o'].T
            x=x+d
            a=(rms(x)@W[f'layers.{l}.first'].T).relu()
            x=x+a@W[f'layers.{l}.second'].T
        self.act=a[:,-1].contiguous(); self.x=x[:,-1].contiguous()
        self.a=self.act[:,UNIT]
        # Delayed first half of the cue's key belongs to t-1. At t, only
        # the second half changes. No change at all to any earlier key.
        assert self.pos>=1
        key=rms(x[:,:-1])@W['pointer.k'].T
        first=t.cat((t.zeros_like(key[:,:1,:64]),key[:,:,:64]),dim=1)
        self.keys=t.cat((first[:,:-1],key[:,:,64:]),dim=2)
        self.last=first[:,-1].contiguous()

    def read(self,x,rows=None):
        h=rms(x)
        q=h@W['pointer.q'].T
        last=self.last if rows is None else self.last[rows]
        cur=t.cat([last,h@W['pointer.k'][64:].T],1)
        keys=self.keys if rows is None else self.keys[rows]
        past=t.bmm(keys,q[:,:,None]).squeeze(-1)
        ptr=t.cat([past,(q*cur).sum(1,keepdim=True)],1)/math.sqrt(128)+W['position.2'][self.pos,:self.pos+1]
        vocab=h@m.unembed.T+W['bias'][self.pos]
        joint=t.cat((vocab,ptr),1).softmax(1)
        ids=self.ids if rows is None else self.ids[rows]
        raw=joint[:,:384].scatter_add(1,ids,joint[:,384:])
        return sampled(raw.log()),raw

    def remove(self,j,d): return self.read(self.x-d[:,None]*E[j])

    def donors(self,dose,stock,treated,checks):
        # Only reduce the activation of a single other available unit at a time.
        length=dose*D[UNIT]
        req=length[:,None]/D[None,:]
        ok=(req<=self.act)&(dose[:,None]>0); ok[:,UNIT]=False
        n=ok.sum(1); r,j=ok.nonzero(as_tuple=True)
        cost=t.zeros_like(dose); win=t.zeros_like(dose)
        if len(r):
            delta=req[r,j,None]*E[j]
            checks['norm_error']=max(checks['norm_error'],error(delta.norm(dim=1),length[r]))
            assert (self.act[r,j]>=req[r,j]).all() and (j!=UNIT).all()
            for ix in t.arange(len(r)).split(512):
                rr=r[ix]; p,_=self.read(self.x[rr]-delta[ix],rr)
                cost.index_add_(0,rr,stock[rr,J]-p[:,J]); win.index_add_(0,rr,(treated[rr,J]<p[:,J]).double())
            checks['donor_edits']+=len(r)
        # zero-count rows are *excluded* in the paired ratios, also NaN in TSV.
        return n.double(),cost/n.clamp_min(1),win/n.clamp_min(1)

class Hook(dict):
    def __init__(self,j,val):
        super().__init__(); self.j=j; self.val=val; self.used=0
    def __setitem__(self,k,v):
        if k=='layers.1.mlp':
            v[0,-1,self.j]=self.val
            self.used+=1
        super().__setitem__(k,v)

def compare_hook(b,i,checks):
    # Independent replay on the stock implementation; cache fires before .second.
    a=b.a[i].item(); tests=[(UNIT,a,'stock'),(UNIT,0.,'mute'),(UNIT,min(CUT,a),'clip'),(UNIT,CUT+.10,'equalhi'),(UNIT,CUT,'equallo'),(64,0.,'n64')]
    for d in (a,max(a-CUT,0.)):
        if d<=0: continue
        elig=(b.act[i]>=d*D[UNIT]/D); elig[UNIT]=False
        if elig.any():
            j=int(elig.nonzero()[0,0]); tests.append((j,float(b.act[i,j]-d*D[UNIT]/D[j]),'donor'))
    for j,val,kind in tests:
        h=Hook(j,val)
        lp=m.forward(b.ids[i:i+1],h)[0,-1]; assert h.used==1
        check=b.x[i:i+1]+(val-b.act[i,j])*E[j]
        pred,raw=b.read(check,t.tensor([i]))
        checks['hook_error']=max(checks['hook_error'],error(pred[0],sampled(lp)),error(raw[0],lp.exp()))
        checks['hooks'][kind]=checks['hooks'].get(kind,0)+1
        if kind=='clip' and a>CUT: checks['active_clips']+=1

# All costs in this program are in percentage points unless labeled otherwise.
def run_cases(which,pages,acts,refs,cues):
    grid=which=='grid'; size=GRID if grid else N
    cueids=t.tensor(m.encode(cues)); mapcue=t.full((384,),-1,dtype=t.long); mapcue[cueids]=t.arange(len(cues))
    if grid:
        poem=t.arange(size).repeat_interleave(len(cues)); typ=t.arange(len(cues)).repeat(size); pos=1+poem%79
    else:
        poem,pos=(mapcue[pages]>=0).nonzero(as_tuple=True); typ=mapcue[pages[poem,pos]]
    assert pos.min()>=1
    checks=dict(norm_error=0.,hook_error=0.,activation_error=0.,P_error=0.,donor_edits=0,hooks={},active_clips=0)
    sums=t.zeros((len(cues),2,384),dtype=F); gains=t.zeros((len(cues),2),dtype=F)
    records=[]
    for k in range(1,T):
        for ix in (pos==k).nonzero().flatten().split(96):
            if not len(ix): continue
            p=poem[ix]; u=typ[ix]; ids=pages[p,:k+1].clone(); ids[:,-1]=cueids[u]
            b=Cases(ids); a=b.a
            prob,raw=b.read(b.x)
            if not grid:
                checks['activation_error']=max(checks['activation_error'],error(a,acts[p,k]))
                checks['P_error']=max(checks['P_error'],error(prob[:,J],refs[p,k]))
                assert t.equal(a>=CUT,acts[p,k]>=CUT)
            if k in (1,7,16,37,54,72,79) and ix[0]==(pos==k).nonzero()[0,0]:
                for v in (0,1,2,3):
                    z=(u==v).nonzero().flatten()
                    if len(z): compare_hook(b,int(z[a[z].argmax()]),checks)
            excess=(a-CUT).relu()
            row=dict(poem=p.double(),pos=pos[ix].double(),cue_index=u.double(),act=a,high=(a>=CUT).double(),excess=excess,stock=prob[:,J],raw=raw[:,J])
            for col,(label,dose) in enumerate([('clip',excess),('mute',a)]):
                new,nraw=b.remove(UNIT,dose)
                if (dose==0).any(): assert error(new[dose==0],prob[dose==0])<1e-12
                diff=prob-new
                sums[:,col].index_add_(0,u,diff); gains[:,col].index_add_(0,u,diff.relu().sum(1))
                row[label]=new[:,J]
                row[label+'_pp']=100*diff[:,J]
                row[label+'_raw_pp']=100*(raw[:,J]-nraw[:,J])
                row[label+'_logodds']=t.logit(prob[:,J])-t.logit(new[:,J])
                n,dcost,win=b.donors(dose,prob,new,checks)
                row[label+'_n']=n; row[label+'_donor_pp']=100*dcost; row[label+'_beat']=win
            pc,_=b.remove(64,b.act[:,64]); row['n64_pp']=100*(prob[:,J]-pc[:,J])
            if grid:
                hi,_=b.remove(UNIT,a-(CUT+.10)); lo,_=b.remove(UNIT,a-CUT)
                row['equal_pp']=100*(hi[:,J]-lo[:,J]); row['equal_logodds']=t.logit(hi[:,J])-t.logit(lo[:,J])
            keys=list(row); records.append(t.stack(list(row.values()),1))
        if k%20==0: progress(which,'history length through',k)
    arr=t.cat(records); assert arr.isfinite().all() and len(arr)==len(pos)
    assert checks['active_clips']>0 and checks['hooks']['donor']>0
    assert max(checks[k] for k in ('norm_error','hook_error','activation_error','P_error'))<1e-9
    log(which,'CHECKS PASS actual stock hook and write-norm matches',checks)
    data=dict(zip(keys,arr.T,strict=True)); typ=data['cue_index'].long()
    if grid:
        assert (t.bincount(typ)==size).all() and len((data['poem']*len(cues)+typ).unique())==len(arr)
    with gzip.open(which+'-events.tsv.gz','wt',encoding='utf8') as f:
        print('seed','cue',*keys,sep='\t',file=f)
        for event in arr.tolist():
            e=dict(zip(keys,event,strict=True))
            for lab in ['clip','mute']:
                if not e[lab+'_n']: e[lab+'_donor_pp']=e[lab+'_beat']='NA'
            print(SEED+int(e['poem']),cues[int(e['cue_index'])],*e.values(),sep='\t',file=f)
    log(which,f'events={len(arr)} poem clusters={size} events sha256={sha(which+"-events.tsv.gz")}')
    for idx,ch in enumerate(cues):
        count=int((typ==idx).sum())
        for col,lab in enumerate(['clip','mute']):
            v=sums[idx,col]; npos=gains[idx,col].item()
            assert abs(float(v[J])*100-float(data[lab+'_pp'][typ==idx].sum()))<1e-8
            if npos<=1e-12:
                log(which,ch,lab,'no positive mass, rank undefined'); continue
            top=v.topk(5).indices.tolist(); rank=1+int((v>v[J]).sum())
            log(f'OUTPUT {which} {ch} {lab} 見 rank={rank}/384 signed_net_over_positive={float(v[J])/npos:.6f} total_positive_pp={100*npos/count:.6f} top mean pp', ' '.join(f'{m.vocab[i]!r}:{float(v[i])*100/count:+.6f}' for i in top))
    return data

def bootstrap(mat,seed):
    # mat contains per-poem additive contributions only. Multinomial resampling
    # from the complete set including poems with zero occurrences.
    n=len(mat); rng=t.Generator().manual_seed(seed)
    rows=[mat.sum(0,keepdim=True)]
    for i in range(0,BOOTS,100):
        r=t.randint(n,(min(100,BOOTS-i),n),generator=rng)
        w=t.zeros(r.shape,dtype=F).scatter_add_(1,r,t.ones(r.shape,dtype=F))
        rows.append(w@mat)
    return t.cat(rows)

def ci(x,alpha=.05):
    ok=x[1:][x[1:].isfinite()]
    if not len(ok): return (float('nan'),float('nan'))
    return tuple(t.quantile(ok,t.tensor([alpha/2,1-alpha/2],dtype=F)).tolist())

def fmt(x,alpha=.05):
    lo,hi=ci(x,alpha); missing=int((~x[1:].isfinite()).sum())
    return f'{x[0].item():.6f} [{lo:.6f}, {hi:.6f}]'+(f' undefined={missing}' if missing else '')

def reading(pages,a):
    y=pages==X; call=a>=CUT; tp=call&y; fp=call&~y; fn=~call&y
    shifted=call&y.roll(1,dims=0)
    per=t.stack([x.sum(1) for x in [tp,call,y,fp,fn,shifted]],1)
    with open('read.tsv','w') as f:
        print('seed\thits\tcalls\ttargets\tfalse_positive\tmiss\tshift_hits',file=f)
        for i,row in enumerate(per.tolist()): print(SEED+i,*row,sep='\t',file=f)
    hits,calls,trues,false,miss,sh=bootstrap(per.double(),10227).T
    prec=hits/calls; rec=hits/trues
    log('\nREAD stock at frozen cutoff; ratios of counts; 95% whole-poem intervals')
    log(f'counts hits={int(hits[0])} calls={int(calls[0])} targets={int(trues[0])} FP={int(false[0])} FN={int(miss[0])} TP/calls={int(hits[0])}/{int(calls[0])} TP/target={int(hits[0])}/{int(trues[0])}')
    log('poems with hits/calls/targets/FP/FN:',*[int(v.any(1).sum()) for v in (tp,call,y,fp,fn)])
    log('precision',fmt(prec),'recall',fmt(rec),'prevalence',fmt(trues/pages.numel()),'false alarm rate',fmt(false/(pages.numel()-trues)))
    log('percent precision',fmt(100*prec),'recall',fmt(100*rec),'lift',fmt(prec/(trues/pages.numel())))
    log(f'shift baseline offset=1 poem same position hits={int(sh[0])} precision={float(sh[0]/calls[0]):.6f} recall={float(sh[0]/trues[0]):.6f} min distance to frozen cut={float((a-CUT).abs().min()):.9g}')
    dist=t.bincount(pages[fp],minlength=384)
    log('false calls', ' '.join(f'{m.vocab[i]!r}:{int(dist[i])}' for i in dist.argsort(descending=True).tolist() if dist[i]))
    with open('calls-or-targets.tsv','w',encoding='utf8') as f:
        print('seed\tt\tchar\tactivation\tcall\ttarget',file=f)
        for i,k in (call|y).nonzero().tolist():
            print(SEED+i,k,repr(m.vocab[int(pages[i,k])]),float(a[i,k]),int(call[i,k]),int(y[i,k]),sep='\t',file=f)
    point=bool(min(prec[0],rec[0])>=.90)
    verdict='SUPPORTED' if min(ci(prec)[0],ci(rec)[0])>=.90 else ('REFUTED' if min(ci(prec)[1],ci(rec)[1])<.90 else 'UNRESOLVED')
    log('READ 90/90 point transfer',point,'interval verdict',verdict)
    return point,verdict

def summarize(which,data,cues):
    # No more than one history per poem in the grid; group natural repeats.
    grid=which=='grid'; size=GRID if grid else N
    idx=data['poem'].long()*len(cues)+data['cue_index'].long()
    one=t.ones_like(data['act']); high=data['high']
    vals={'count':one}
    for key in ('act','high','excess','stock','raw','clip','mute','clip_pp','mute_pp','clip_raw_pp','mute_raw_pp','clip_logodds','mute_logodds','n64_pp','equal_pp','equal_logodds'):
        if key in data: vals[key]=data[key]
    for lab in ('clip','mute'):
        mask=(data[lab+'_n']>0).double()
        vals[lab+'_dose']=(data['excess' if lab=='clip' else 'act']>0).double()
        vals[lab+'_ok']=mask
        vals[lab+'_high_sum']=data[lab+'_pp']*high
        vals[lab+'_num']=data[lab+'_n']
        vals[lab+'_self']=data[lab+'_pp']*mask
        vals[lab+'_other']=data[lab+'_donor_pp']*mask
        vals[lab+'_win']=data[lab+'_beat']*mask
    mat=t.zeros((size*len(cues),len(vals)),dtype=F)
    mat.index_add_(0,idx,t.stack(list(vals.values()),1))
    res=bootstrap(mat.reshape(size,-1),10228 if grid else 10227).reshape(BOOTS+1,len(cues),len(vals))
    z=dict(zip(vals,res.unbind(-1),strict=True)); cnt=z['count']
    means={k:v/cnt for k,v in z.items()}; means['count']=cnt
    log(f'\nCAUSAL {which}: P(見) after copy then mask and T=0.85; costs stock minus intervention, pp. Unmasked raw mixed P T=1 secondary. Δ log odds in nats.')
    for i,c in enumerate(cues):
        A={k:v[:,i] for k,v in means.items()}; B={k:v[:,i] for k,v in z.items()}
        prefix=f'{which} {c}'
        log(f'{prefix} n={int(B["count"][0])} poems={int((mat[i::len(cues),0]>0).sum())} high={int(B["high"][0])} high_rate={fmt(A["high"])} mean_a={float(A["act"][0]):.6f} mean_excess={float(A["excess"][0]):.6f}')
        log(prefix,'P stock',fmt(A['stock']),'clip',fmt(A['clip']),'mute',fmt(A['mute']))
        log(prefix,'P percent stock clip mute',*[f'{float(100*A[k][0]):.6f}' for k in ('stock','clip','mute')])
        log(prefix,'loss_pp clip',fmt(A['clip_pp']),'mute',fmt(A['mute_pp']),'n64 mute',fmt(A['n64_pp']))
        log(prefix,'Δ log odds clip',fmt(A['clip_logodds']),'mute',fmt(A['mute_logodds']))
        log(prefix,'raw P',fmt(A['raw']),'loss_pp clip',fmt(A['clip_raw_pp']),'mute',fmt(A['mute_raw_pp']))
        if float(A['mute_pp'][0])>0:
            log(prefix,'clip/full %',fmt(100*A['clip_pp']/A['mute_pp']))
        if B['high'][0]>0:
            log(prefix,'high only loss_pp clip',fmt(B['clip_high_sum']/B['high']),'mute',fmt(B['mute_high_sum']/B['high']))
        for lab in ['clip','mute']:
            ok=B[lab+'_ok']; dose=B[lab+'_dose']
            if ok[0]==0:
                log(prefix,lab,f'no matches: {int(ok[0])}/{int(dose[0])} positive doses'); continue
            log(prefix,lab,f'matched={int(ok[0])}/{int(dose[0])} coverage={float(ok[0]/dose[0]):.6f} mean_donors={float(B[lab+"_num"][0]/ok[0]):.4f}',
                'self_pp',fmt(B[lab+'_self']/ok),'other_pp',fmt(B[lab+'_other']/ok),'gap_pp',fmt((B[lab+'_self']-B[lab+'_other'])/ok),'beat',fmt(B[lab+'_win']/ok))
        if grid: log(prefix,'equal forced +0.10 over cutoff: pp',fmt(A['equal_pp']),'Δ log odds',fmt(A['equal_logodds']))
    if grid:
        for i,c in enumerate(VIP):
            pick=slice(3+i*3,6+i*3)
            log('GRID control mean for',c,cues[pick],'P',fmt(means['stock'][:,pick].mean(1)),
                'loss_pp clip',fmt(means['clip_pp'][:,pick].mean(1)),'mute',fmt(means['mute_pp'][:,pick].mean(1)))
            for k in ['clip_pp','mute_pp','clip_logodds','mute_logodds','equal_pp','equal_logodds']:
                v=means[k]
                log('PAIRED',c,'minus',cues[pick],k,fmt(v[:,i]-v[:,pick].mean(1)))
                if i==0:
                    for j in (1,2): log('PAIRED',c,'minus',cues[j],k,fmt(v[:,0]-v[:,j]))
    return means,z

def joint(natural,grid,cues):
    n,_=natural; g,z=grid
    def decision(stats,coverage=True,bar=0):
        bounds=[ci(x) for x in stats]
        if any(hi<=bar for lo,hi in bounds): return 'REFUTED'
        if not coverage or not all(lo>bar for lo,hi in bounds): return 'UNRESOLVED'
        return 'SUPPORTED'
    full=[v['mute_pp'][:,0] for v in (n,g)]
    tail=[v['clip_pp'][:,0] for v in (n,g)]
    contrasts=[tail[1]-g['clip_pp'][:,j] for j in (1,2)]
    contrasts.append(tail[1]-g['clip_pp'][:,3:6].mean(1))
    ok=z['clip_ok'][:,0]; dose=z['clip_dose'][:,0]
    gap=(z['clip_self'][:,0]-z['clip_other'][:,0])/ok
    supported=bool(ok[0]>=100 and ok[0]>=.90*dose[0])
    calibrated=bool(n['n64_pp'][0,1]>=1)
    log('\nWRITE registered tests: 95% intervals; primary conjunction (not selectable)')
    log('natural 聽 n64 cue-only mute 1 pp calibration',fmt(n['n64_pp'][:,1]),'pass',calibrated)
    log('positive full vote 相:',decision(full),'positive excess vote 相:',decision(tail))
    log('grid clip cost difference vs 聽,夢,controls',cues[3:6],*[fmt(x) for x in contrasts])
    log('grid clip donor difference',fmt(gap),'coverage gate',supported,'minimum 100 histories and 90%')
    log('preferential tail vote 相:',decision(tail+contrasts+[gap],supported),'material both >0.10 pp:',decision(tail,bar=.1))
    for label in ['clip','mute']:
        for j in (1,2):
            q=[v[label+'_pp'][:,j] for v in (n,g)]
            log('SHARED 97.5% intervals natural/grid',label,cues[j],*[fmt(e,.025) for e in q],'positive both',all(ci(e,.025)[0]>0 for e in q))
    if not calibrated: log('CAUTION no strong null claim: sensitivity failed')
    progress('write and bootstrap complete')

def main():
    integrity('PRE'); setup()
    log('Uncertainty: 5000 paired whole-poem percentile draws, seeds 10227/10228 natural/grid; 95% unless marked. Fixed controls, conditional on this model.')
    with t.inference_mode():
        anchor(); progress('anchor passed')
        pages,a,ref=generate()
        cues=choose(pages)
        point,read=reading(pages,a)
        log('Grid first',GRID,'poems: one prefix each, lengths 1..79 x 16. Cues',cues)
        progress('generation and read complete')
        grid=summarize('grid',run_cases('grid',pages,a,ref,cues),cues)
        natural=summarize('natural',run_cases('natural',pages,a,ref,cues),cues)
        joint(natural,grid,cues)
        Path('poem.txt').write_text(m.generate('~',80,temperature=.85,seed=20261227),encoding='utf8')
        log('ritual poem.txt excluded stock seed=20261227 sha256',sha('poem.txt'))
    integrity('POST')
    log('D102 COMPLETE, integrity PASS weights and registration unchanged. Read point transfer',point,'interval verdict',read)
    log(f'elapsed {time.monotonic()-START:.2f} s')
    progress('integrity passed; output.txt complete')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8') as out:
        try: main()
        except Exception:
            log('STOPPED',traceback.format_exc()); raise
