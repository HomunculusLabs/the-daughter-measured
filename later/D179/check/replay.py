"""D179-v: derive the experiment from decoded text and an unmodified stock forward.
Run via dpy replay.py from this verifier's cwd. No imports from the source run.
"""
import sys
sys.dont_write_bytecode=True
import csv, json, re, math, hashlib, gzip, os, itertools as it
from collections import Counter, defaultdict
from pathlib import Path
import torch
sys.path.insert(0,str(Path('../../tools').resolve()))
import common
S=Path('../20261227-burn-D179')
D=Path('../20261227-burn-D110')
W=Path(common.WDIR)/'model.safetensors'
N=2560; first=917942001; T=80; temp=.85
here=Path.cwd()
assert here == Path(__file__).resolve().parent and here.name=='20261227-burn-D179-v'
def hashfile(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
logfile=open('replay.txt','w',encoding='utf8')
def log(*values): print(*values,file=logfile,flush=True)
err=defaultdict(float)
def near(key,a,b):
    mx=float(torch.as_tensor(a-b).abs().max())
    assert mx<1e-9,(key,mx)
    err[key]=max(err[key],mx)

def provenance():
    expect='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    rp='67a87fc11be4ec1e6c0d113d47d063fa84a585dd31b517150082565e8fc535af'
    assert hashfile(W)==expect and hashfile(S/'PREREG.md')==rp
    assert hashfile('PREREG.md')=='7071f6440da9a9a1585ad8fcc92f80bc82d71e46c212e83133fd1ce77463c365'
    log('D179-v fresh same-model check | verifier PREREG',hashfile('PREREG.md'))
    log('2026-12-27 execution note: initial import of optional numpy failed before model load; used torch only, no installs, no change in design.')
    log('START weights',hashfile(W),'stock daughter.py',hashfile(Path(common.ROOT)/'daughter.py'))
    evidence=(S/'output.txt').read_text()
    meta=json.loads((S/'generation.json').read_text())
    assert meta==json.loads(evidence.splitlines()[2].removeprefix('Phase A stock text '))
    assert meta['before']==meta['after']==dict(weights_sha256=expect,PREREG_sha256=rp,pages_py_sha256=hashfile(S/'pages.py'),daughter_py_sha256=hashfile(Path(common.ROOT)/'daughter.py'))
    assert (meta['first'],meta['n'],meta['draws'],meta['temperature'],meta['threads'],meta['nice'])==(first,N,T,temp,1,15)
    assert meta['text_sha256']==hashfile(S/'stock.jsonl')
    seals=json.loads(evidence.splitlines()[0].split('load ')[1]); assert all(v==hashfile(S/f) for f,v in seals.items())
    log('D179 generation',meta['start'],meta['end'],'selection',evidence.split()[0], 'measurement start',evidence.splitlines()[3].split()[0])
    assert meta['start'] <= meta['end'] < evidence.split()[0] <= evidence.splitlines()[3].split()[0]
    timeline='size.py PREREG.md pages.py stock.jsonl generation.json analyze.py plan.jsonl prefixes.tsv poem.txt POSTHOC.md weighting.py output.txt brief.md receipts.py'.split()
    mt=[(S/name).stat().st_mtime_ns for name in timeline]
    assert mt==sorted(mt)
    log('D179 mtime order',' < '.join(timeline))
    cut=hashlib.sha256(evidence.partition('\nPOST HOC ONLY')[0].encode()).hexdigest()
    assert cut in (S/'POSTHOC.md').read_text() and cut in evidence and hashfile(S/'prefixes.tsv') in (S/'POSTHOC.md').read_text()
    log('Registered output before separately marked post hoc',cut)
    manifest={p.name:hashfile(p) for p in sorted(S.iterdir()) if p.is_file()}
    for name,d in manifest.items():
        if name not in ['size.py','receipts.py','output.txt','brief.md','index_line.txt','followups.json']: assert d in evidence,name
        log('D179',name,d)
    prior=(D/'output.txt').read_text()
    for row in prior.splitlines():
        if row.startswith(('calibration seeds','test seeds','C-prior periods','C-prior swap +','POSTHOC complement:')): log('D110',row)
    assert 'test seeds 487319513 through 487322584 poems 3072' in prior and first>487322584
    assert 'C-prior periods 5573' in prior and 'C-prior swap +0.97599 [+0.66804, +1.28393]' in prior
    assert json.loads((D/'followups.json').read_text())[0]['goal'] in Path('dispatcher/tasks/D179.md').read_text()
    half=.308*math.sqrt(3072/N)
    log('D110 extrapolation before extra exclusions n=%.2f 95%% half=%.5f pp MDE80=%.5f pp'%(5573*N/3072,half,half*2.802/1.96))
    return manifest

def choose_proxy(s,targets,donors,han,sym):
    # Cartesian search over locally allowed options, with injectivity checked on entire maps.
    options=[]
    for j,d in zip(targets,donors[1:],strict=True):
        candidates=han.difference(donors)
        candidates={b for b in candidates if s[b]!=s[d]}
        if sym:
            choices=[(j-r,j+r) for r in range(1,4) if {j-r,j+r}<=candidates]
        else:
            choices=[(p,) for p in sorted(candidates,key=lambda p:(abs(p-j),p)) if abs(p-j)<=2]
        if not choices: return None
        options.append(choices)
    for trial in it.product(*options):
        maps=list(map(list,zip(*trial)))
        if all(len(set(m))==len(targets) for m in maps): return maps
    return None

def text_plan():
    data=[json.loads(row) for row in (S/'stock.jsonl').read_text().splitlines()]
    assert [p[0] for p in data]==list(range(first,first+N))
    plans=[]; periods=0; lags=[]; spans=[]; sym=[]
    for seed,text in data:
        assert len(text)==T+1 and text.startswith('~') and '＊' not in text
        for t,ch in enumerate(text[:-1]):
            if ch!='。': continue
            periods+=1
            s=text[:t+1]
            # The last mark must itself be a full-stop follower (a nearer nonpair disqualifies).
            if not re.search('。~[^~]{1,5}\\Z',s): continue
            marks=[m.end()-1 for m in re.finditer('。~',s)][::-1]
            others=sorted({j for j,c in enumerate(s) if c=='~' and j}-set(marks),reverse=True)
            k=len(marks)-1
            han={j for j,c in enumerate(s) if 0x4e00<=ord(c)<=0x9fff}
            pool=sorted(han.intersection({h+1 for h in han}))
            used=set(); ds=[]
            for j in marks:
                b=min((b for b in pool if s[b] not in used),key=lambda b:abs(j-b),default=None)
                if b is None: break
                ds.append(b); used.add(s[b])
            ref=bool(ds) and len({s[i] for i in han})>=2
            full=len(ds)==k+1
            entry=dict(seed=seed,t=t,k=k,a=marks[0],marks=marks,other=others,donors=ds,ref=ref,full=full)
            if full and k:
                entry.update(P=[0],J=[marks[1]])
                if others: entry['X']=others[:1]
                if k<=1+len(others): entry['M']=([0]+others)[:k]
                h=choose_proxy(s,marks[1:],ds,han,False)
                if h:
                    entry['H']=h[0]
                    for j,b,r in zip(marks[1:],ds[1:],h[0],strict=True):
                        lags.append(j-r); spans.append(abs(r-b)-abs(j-b))
                y=choose_proxy(s,marks[1:],ds,han,True)
                if y:
                    entry['Hminus'],entry['Hplus']=y
                    for j,l,r in zip(marks[1:],*y,strict=True):
                        assert j-l==r-j and 0<r-j<=3
                        sym.extend([j-l,j-r])
            plans.append(entry)
    saved=[json.loads(l) for l in (S/'plan.jsonl').read_text().splitlines()]
    for a,b in zip(plans,saved,strict=True): assert a==b,(a,b)
    log('Stock',first,'to',first+N-1,'poems',len(data),'draws per poem',T,'masked ＊ temperature',temp)
    log('Selection verified exact all fields: periods',periods,'depth 1..5 after latest 。~',len(plans),'no newest donor',sum(not x['donors'] for x in plans),'partial',sum(bool(x['donors']) and not x['full'] for x in plans),'complete',sum(x['full'] for x in plans))
    log('k : Y, no donor, partial, full, ref, X, M, H, Hsym')
    for k in sorted({x['k'] for x in plans}):
        rows=[x for x in plans if x['k']==k]
        nums=[len(rows),sum(not x['donors'] for x in rows),sum(bool(x['donors']) and not x['full'] for x in rows),sum(x['full'] for x in rows),sum(x['ref'] for x in rows),*[sum(v in x for x in rows) for v in ['X','M','H','Hplus']]]
        txt=' '.join(map(str,['k',k,*nums])); log(txt); assert txt in (S/'output.txt').read_text().splitlines()
    assert max(map(abs,lags))<=2 and max(map(abs,spans))<=2 and sum(sym)==0
    for key,vals in [('H',lags),('Hsym',sym)]:
        log(key,'proxy slots',len(vals),'mean lag error %+.5f abs %.5f'%(sum(vals)/len(vals),sum(map(abs,vals))/len(vals)),'counts',sorted(Counter(vals).items()))
    log('H max abs span difference',max(map(abs,spans)),'Hsym exact targetwise lag centering; same donor in each arm')
    return data,plans

modes=['raw','mask','sample']
def values(prob):
    # Power-normalize pooled id probabilities, not a softmax of unpooled copy positions.
    assert (prob>0).all()
    z=prob[0]; p=prob.clone(); p[1]=0.0
    adj=p.pow(1/temp)
    return torch.stack([z,z/p.sum(),adj[0]/adj.sum()])

def interventions(p):
    n=tuple(zip(p['marks'][:1],p['donors'][:1],strict=True))
    arms={'S':(), 'N':n}
    if p['full']:
        old=tuple(zip(p['marks'][1:],p['donors'][1:],strict=True))
        arms.update(O=old,B=n+old)
        for name in ('J','M','X','P','H','Hminus','Hplus'):
            if name in p:
                arms[name]=n+tuple(zip(p[name],p['donors'][1:1+len(p[name])],strict=True))
    return arms

counts=Counter()
def score(p,ids,raw,ptr,v):
    # Main computation: start with observed stock distribution; add signed deltas
    # only at the two affected character ids per swap. Validate by a second,
    # label-permutation+bincount computation from OFF on every arm.
    a=p['a']; k=p['k']; t=p['t']; ds=p['donors']; marks=p['marks']
    g=math.fsum(ptr.tolist())
    assert 0<g<1 and (ptr>=0).all() and ids[-1]!=0 and all(ids[j]==0 for j in marks)
    hist=torch.bincount(ids,minlength=len(v))
    result=dict(seed=p['seed'],t=t,k=k,a=a,K=hist[0],g=g,depth=t-a,full=int(p['full']),ref=int(p['ref']))
    for key,loc in [('new',[a]),('old',marks[1:]),('other',p['other']),('prompt',[0]),('dn',ds[:1]),('do',ds[1:])]:
        mass=math.fsum(ptr[i] for i in loc)
        result['q_'+key]=mass/g; result['pp_'+key]=100*mass
    result.update(Dnew=result['q_new']-result['q_dn'],Dold=result['q_old']-result['q_do'],pp_displaced=100*g*v[0],q_tilde=ptr[ids==0].sum()/g)
    off=values(v)
    result.update({key+'_OFF':100*w for key,w in zip(modes,off)})
    mixes={}; factorial_labels={}
    for name,moves in interventions(p).items():
        counts['maps']+=1; counts['swaps']+=len(moves)
        assert len(set(it.chain.from_iterable(moves)))==2*len(moves)
        labels=ids.clone(); mix=raw.clone()
        for i,j in moves:
            assert i<t and j<t and ids[i]!=ids[j]
            delta=ptr[i]-ptr[j]
            mix[ids[i]]-=delta; mix[ids[j]]+=delta
            labels[i],labels[j]=ids[j],ids[i]
        assert torch.equal(hist,torch.bincount(labels,minlength=len(v)))
        copy=torch.bincount(labels,weights=ptr,minlength=len(v))
        near('fixed gate',copy.sum(),g); near('sum',mix.sum(),1.)
        near('signed-delta vs OFF+relabelled',mix,(1-g)*v+copy)
        if name in ('S','N','O','B'):
            mixes[name]=mix; factorial_labels[name]=labels
        result['D_'+name]=(ptr[ids==0].sum()-copy[0])/g
        diffs=100*(values(mix)-off)
        for mode,w in zip(modes,diffs): result[mode+'_'+name]=w
        near('budget accounting',diffs[0]/100,copy[0]-g*v[0]); near('mask unchanged',mix[1],raw[1])
    if 'Hplus' in p:
        for b in modes+['D']:
            result[b+'_Hsym']=(result.pop(b+'_Hplus')+result.pop(b+'_Hminus'))/2
    near('newest',raw[0]-mixes['N'][0],g*result['Dnew'])
    if p['full']:
        near('raw factorial independent',mixes['B']-mixes['O']-mixes['N']+mixes['S'],0.)
        near('older loss',mixes['N'][0]-mixes['B'][0],g*result['Dold'])
        for name in ['H','Hsym']:
            if 'raw_'+name in result: near('Han sham no raw change',result['raw_'+name],result['raw_N'])
    return {k:(v.item() if torch.is_tensor(v) else v) for k,v in result.items()},factorial_labels

class Off(common.Daughter):
    def _scores(self,x,name,index):
        if name=='pointer':
            self.final=x
            return x.new_full((x.shape[0],x.shape[1],x.shape[1]),-torch.inf)
        return super()._scores(x,name,index)

@torch.inference_mode()
def replay(data,plans):
    torch.set_default_dtype(torch.float64)
    m=common.load(threads=1)
    assert m.embed.dtype==torch.float64 and m.embed.device.type=='cpu' and torch.get_num_threads()==1 and os.nice(0)>=15
    assert m.id['~']==0 and m.id['＊']==1 and len(m.vocab)==384
    log('CPU',torch.__version__,m.embed.dtype,'threads',torch.get_num_threads(),'nice',os.nice(0))
    off=Off.__new__(Off); off.__dict__.update(vars(m))
    assert m.generate('~',80,temperature=temp,seed=20261227)+'\n'==(S/'poem.txt').read_text()
    log('Ritual poem 20261227 matched exactly')
    for i in (0,N//2,N-1,17):
        seed,txt=data[i]
        assert m.generate('~',T,temperature=temp,seed=seed)==txt
    log('Literal generate matched at original checks plus extra:',*[data[i][0] for i in (0,N//2,N-1,17)])
    lookup=defaultdict(list)
    for p in plans:
        if p['donors']: lookup[p['seed']].append(p)
    rows=[]
    for base in range(0,N,64):
        batch=data[base:base+64]
        whole=torch.tensor([[m.id[ch] for ch in txt] for seed,txt in batch]); x=whole[:,:-1]
        cache={}; stock_lp=m.forward(x,cache); copy=cache['copy']
        voff=off.forward(x).exp()
        # Replay all next characters, poem by poem using the stock sampler.
        lp=stock_lp.clone(); lp[:,:,1]=-torch.inf; prob=torch.softmax(lp/temp,dim=2)
        measured=[]
        for b,(seed,txt) in enumerate(batch):
            rng=torch.Generator(device='cpu').manual_seed(seed)
            choices=torch.cat([torch.multinomial(probs,1,generator=rng) for probs in prob[b]])
            counts['draws']+=len(choices); counts['mismatches']+=int((choices!=whole[b,1:]).sum())
            assert choices.equal(whole[b,1:]),seed
            for p in lookup[seed]: measured.append((b,p['t'],p))
        ix=torch.tensor([b for b,t,p in measured]); tm=torch.tensor([t for b,t,p in measured]);
        c=copy[ix,tm]; stock=stock_lp[ix,tm].exp(); v=voff[ix,tm]
        assert not (c*(torch.arange(T)[None,:]>tm[:,None])).any()
        # Independent clip check for a different deterministic row of every batch.
        chk=(base+11)%len(measured); b,t,_=measured[chk]
        xx=x[b:b+1,:t+1]; part={}; vv=m.forward(xx,part).exp()
        near('clip stock',vv[0,-1],stock[chk])
        near('clip ptr',part['copy'][0,-1],c[chk,:t+1])
        padded={a:torch.zeros((len(measured),T),dtype=torch.long) for a in 'SNOB'}
        inds=[]
        for r,(b,t,p) in enumerate(measured):
            out,labs=score(p,x[b,:t+1],stock[r],c[r,:t+1],v[r])
            near('sampler vs teacher',out['sample_S']/100+out['sample_OFF']/100,prob[b,t,0].item())
            rows.append(out)
            if p['full']:
                inds.append(r)
                for a,labels in labs.items(): padded[a][r,:t+1]=labels
        # Separate source-order diagnostic only: reproduce their floating-point max,
        # not used for our delta estimator or for the TSV check.
        vocab=(off.final[ix,tm]@m.unembed.T+m.W['bias'][tm]).softmax(-1)
        near('OFF logits',vocab,v)
        const=(1-c.sum(-1,keepdim=True))*vocab
        ordered={a:(const+torch.zeros_like(const).scatter_add_(1,padded[a],c))[inds] for a in 'SNOB'}
        near('source-order raw factorial', ordered['B']-ordered['O']-ordered['N']+ordered['S'],0.)
        near('clip OFF',off.forward(xx)[0,-1].exp(),v[chk])
        counts['clips']+=1
        if (base+len(batch))%512==0: print('verified poems',base+len(batch),flush=True)
    log('Stock draws replayed',counts['draws'],'mismatches',counts['mismatches'],'clipped prefixes',counts['clips'])
    log('Genuine maps including identities S and defined equivalent arms only',counts['maps'],'disjoint transpositions',counts['swaps'])
    assert counts['draws']==N*T and counts['swaps']==84076
    return rows

def compare(rows):
    complete=[r for r in rows if r['full']]
    with (S/'prefixes.tsv').open(newline='') as f:
        src=csv.DictReader(f,delimiter='\t')
        for r,given in zip(complete,src,strict=True):
            cols=set(r)-{'full','ref','depth'}
            assert cols=={k for k,v in given.items() if v!=''}
            counts['blanks']+=len(given)-len(cols)
            for k in cols:
                gap=abs(r[k]-float(given[k])); counts['numeric']+=1
                assert gap<1e-9,(r['seed'],r['t'],k,gap)
                err['TSV all numeric incl pp']=max(err['TSV all numeric incl pp'],gap)
    log('prefixes.tsv rows',len(complete),'columns',len(src.fieldnames),'numeric',counts['numeric'],'blank',counts['blanks'],'all agree')
    for k,e in sorted(err.items()): log('max error',k,'%.6e'%e)
    fields=sorted(set().union(*(set(r) for r in rows)))
    with gzip.open('recomputed.tsv.gz','wt',newline='') as f:
        wr=csv.DictWriter(f,fields,delimiter='\t',lineterminator='\n'); wr.writeheader(); wr.writerows(rows)
    log('Own recomputed.tsv.gz includes reference-only donor cases',len(rows),hashfile('recomputed.tsv.gz'))

if __name__=='__main__':
    start=provenance()
    data,plans=text_plan()
    results=replay(data,plans)
    compare(results)
    assert all(hashfile(S/n)==d for n,d in start.items())
    assert hashfile(W)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    log('END weights',hashfile(W),'source files untouched; verifier PREREG',hashfile('PREREG.md'))
    log('REPLAY COMPLETE'); logfile.close()
    print('REPLAY COMPLETE',dict(counts),dict(err))
