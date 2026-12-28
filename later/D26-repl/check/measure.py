"""Independent stock replay; no replication-worker code or analysis caches used as inputs.
Run with campaign dpy. Logging confined to current verifier run.
"""
import sys
sys.dont_write_bytecode=True
import hashlib, gzip, json, csv, os, time, traceback, copy
from pathlib import Path
from collections import defaultdict
root=Path(__file__).resolve().parent
assert root==Path.cwd()
R=root.parent/'20261225-burn-D26-repl'
O=root.parent/'20261224-wave4-D26'
sys.path.insert(0,str(root.parents[1]))
from tools.common import load, WDIR
import torch as th

logfile=open('measure.txt','w',encoding='utf8',buffering=1)
start=time.perf_counter()
def say(*a):
    print(*a,file=logfile); print(f'{time.perf_counter()-start:.1f}s',*a,flush=True)

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def pins():
    vals=[digest(p) for p in (Path(WDIR)/'model.safetensors',R/'PREREG.md',root/'PREREG.md')]
    say('weights, target and verifier registration SHA256',*vals)
    assert vals==['7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90','629394c3ca9fd8049425a1d47691795b1fc7cf8072e7df114bf3ef24a5829634','e05ce57ef0a6d4845174326e6abb1618524b959e1eb04001b5c0d0d860277f70']

def poems(p):
    with gzip.open(p,'rt',encoding='utf8') as f: return [json.loads(x) for x in f]

def table(p):
    with (R/p).open(encoding='utf8') as f: return list(csv.DictReader(f,delimiter='\t'))

def site_indices(text,seed):
    loc=[(i,j) for i,w in enumerate(text) for j in range(2,80) if w[j]=='疼']
    gen=th.Generator().manual_seed(seed)
    keys=th.rand(len(loc), generator=gen).tolist()
    pick={}
    for key,(i,j) in sorted(zip(keys,loc)):
        if i not in pick: pick[i]=j
    say('eligible sites, distinct poems',len(loc),len(pick),'priority seed',seed)
    return list(pick.items())[:300]

# All histories scored to their actual end, no padding. Read every changed
# input through the stock model. A tensor-index view lets each batch member
# substitute arbitrary final inputs without changing copy ids or earlier inputs.
class Lookup:
    def __init__(self,source,change): self.data,self.change=source,change
    def __getitem__(self,ix):
        y=self.data[ix]
        y[:,-1]=self.change
        return y

def interval(x,level=95,prec=2):
    q=(100-level)/200
    values=th.quantile(x,th.tensor([q,1-q],dtype=x.dtype))
    return '['+', '.join(f'{s:+.{prec}f}' for s in values.tolist())+']'

def site_run(m,text,arm,first,seed,people,active,off):
    where=site_indices(text,seed)
    assert len(where)==300 and len(set(i for i,k in where))==300
    N=len(where)
    grouped=defaultdict(list)
    for slot,(i,k) in enumerate(where): grouped[k].append((slot,m.encode(text[i][:k+1])))
    # S4: batch all alternative suffixes within each exact prefix length.
    suffix=[a+b for b in '疼愛' for a in '我你妳頭手身眼髮心']
    ids=th.tensor([m.encode(s) for s in suffix])
    pred=th.empty(N,len(ids),dtype=th.double)
    ref=th.empty(N,len(m.vocab),dtype=th.double)
    def p(x):return x[...,people].sum(-1)
    for k,sets in grouped.items():
        idx,hist=zip(*sets); batch=th.tensor(hist)
        ref[list(idx)]=m.forward(batch)[:,-1].exp()
        xs=batch.repeat_interleave(len(ids),0)
        xs[:,-2:]=ids.repeat(len(batch),1)
        answers=th.cat([p(m.forward(sub)[:,-1].exp()) for sub in xs.split(48)])
        pred[list(idx)]=answers.reshape(len(batch),-1)
    measures=dict(zip(suffix,pred.T)); measures['stock_person']=p(ref)
    sample=th.randint(N,(2000,N),generator=th.Generator().manual_seed(seed+99))
    marg=pred.reshape(N,2,9)
    agg=th.stack([marg[:,:,3:8].mean(-1),marg[:,:,:3].mean(-1)],-1)
    ratios=agg[:,:,0].mean(0)/agg[:,:,1].mean(0)
    boot=agg[sample].sum(1); rb=boot[:,:,0]/boot[:,:,1]
    rel=ratios[0]/ratios[1]; rel_boot=rb[:,0]/rb[:,1]
    for i,c in enumerate('疼愛'):
        say(arm,'S4',c,f'{ratios[i]:.2f}',f'{ratios[i]:.4f}',interval(rb[:,i],95,4))
    say('S4 疼/愛',f'{rel:.4f}',interval(rel_boot,95,4),'switch?',bool(ratios[0]<=.50 and rel<=.75 and th.quantile(rel_boot,.975)<1))
    assert ratios[0]>.5 and rel>.75
    # S9: subtract just the active level minus the modal level of each row
    # from the existing input. Preserve all earlier occurrences of other tokens.
    j=m.id['疼']; w=m.W; D=w['descriptors']; h=w['input.meaning']
    say(arm,'S9 stock PERSON',f'{p(ref).mean():.1%}')
    arms={'LOVE':[10,11],'HURT':[31,45,87],'OWN':[],'ALL':active}
    arms.update({f'tag{r}':[r] for r in active})
    changed=[]
    for name,rows in arms.items():
        shift=w['input.word'][:,j] if name=='OWN' else h[:,rows]@(D[rows,j]-off[rows])
        temp=copy.copy(m); temp.embed=m.embed.clone(); temp.embed[j]-=shift
        probs=th.empty_like(ref)
        for k,sets in grouped.items():
            idx,hist=zip(*sets)
            probs[list(idx)]=temp.forward(th.tensor(hist))[:,-1].exp()
        diff=probs-ref; pc=p(diff)*100; tv=diff.abs().sum(1)*50
        measures['pp_'+name]=pc; measures['tv_pp_'+name]=tv
        boot=pc[sample].mean(-1)
        say(arm,name,','.join(map(str,rows)),'pp',f'{pc.mean():+.1f}',f'{pc.mean():+.2f}','95%',interval(boot),'90%',interval(boot,90),'TV pp',f'{tv.mean():.2f}')
    diff=measures['pp_LOVE']-measures['pp_HURT']
    say(arm,'LOVE-HURT',f'{diff.mean():+.2f}',interval(diff[sample].mean(-1)))
    assert measures['pp_OWN'].mean()<-5 and measures['pp_LOVE'].mean()<-5
    assert th.quantile(diff[sample].mean(-1),.975)<0
    assert th.quantile(measures['pp_HURT'][sample].mean(-1),th.tensor([.05,.95],dtype=th.double)).abs().max()<2
    # Compare only after computing. Include all suffixes, all sites and all TV values.
    expected=table(arm+'-sites.tsv')
    assert [(int(t['seed'])-first,int(t['position'])) for t in expected]==where
    assert set(expected[0])==set(measures)|{'seed','position'}
    err=max(abs(x.item()-float(row[key])) for key,a in measures.items() for x,row in zip(a,expected))
    say(arm,'all matched sites',N,'numeric fields checked',len(measures)*N,'max abs error',err)
    assert err<1e-10

# All matched histories sent to stock forward in full; read the normalized
# final residual as it goes into the pointer to get the vocabulary logits.
def panel_run(m,text,first,people,on):
    ids=th.where(on[79])[0]; symbols=[m.vocab[i] for i in ids]
    other=ids[ids!=m.id['愛']]; donors=[m.vocab[i] for i in other]+['zero']
    neutral={m.vocab[i] for i in ids if not on[10,i] and not on[11,i]}
    s=len(ids); t=len(donors); V=len(m.vocab); pt=m.id['疼']
    card=m.W['input.meaning']@m.W['descriptors'][:,pt]; bank=m.W['input.word']
    repl=bank[:,other].T
    repl=repl*(bank[:,pt].norm()/repl.norm(dim=-1))[:,None]
    assert (repl.norm(dim=-1)-bank[:,pt].norm()).abs().max()<1e-12
    altered=th.cat((card+repl,card[None,:]),0)
    n=512
    results=th.empty((n,s,4),dtype=th.double)
    tests=th.empty((n,t),dtype=th.double)
    keep=[i for i in range(V) if i not in people]
    def divergence(p,q):
        mid=(p+q)/2
        return ((p*(p/mid).log2()).sum(-1)+(q*(q/mid).log2()).sum(-1))/2
    def condition(x):
        z=x[...,keep]; return z/z.sum(-1,keepdim=True)
    def score(batch,vecs=None):
        a=copy.copy(m)
        if vecs is not None: a.embed=Lookup(m.embed,vecs)
        saved=[]
        def tap(x,name,index):
            if name=='pointer': saved.append(x[:,-1,:].clone())
            return m._scores(x,name,index)
        a._scores=tap
        full=a.forward(batch)[:,-1].exp(); z,=saved
        voc=(z@m.unembed.T+m.W['bias'][batch.size(1)-1]).softmax(-1)
        return full,voc
    selferr=0.
    for k in range(1,65):
        for u in range(k-1,n,64):
            prefix=th.tensor(m.encode(text[u][:k]))
            batch=th.cat([prefix.expand(s,k),ids[:,None]],1)
            F,V0=score(batch); pF,pV=F[symbols.index('愛')],V0[symbols.index('愛')]
            results[u,:,0]=F[:,people].sum(1)
            results[u,:,1]=divergence(F,pF)
            results[u,:,2]=divergence(V0,pV)
            results[u,:,3]=divergence(condition(V0),condition(pV))
            inp=th.cat([prefix,th.tensor([pt])]).expand(t,k+1)
            FF,V1=score(inp,altered)
            tests[u]=divergence(V1,pV)
            selferr=max(selferr,(FF[donors.index('疼')]-F[symbols.index('疼')]).abs().max().item())
        if not k%16: say('stock matched histories complete',k*n//64,'of',n)
    assert selferr<1e-12
    say('panel pages',n,'stock queries',n*(s+t),'including original gate subset',len([0,9,18,32,54,63,511])*(s+t),'self error',selferr)
    fields=['person','js_full','js_vocab','js_outside','own_js']
    out={c:{f:results[:,i,j] for j,f in enumerate(fields[:4])} for i,c in enumerate(symbols)}
    for i,c in enumerate(donors):out.setdefault(c,{})['own_js']=tests[:,i]
    rank={}; sel=th.randint(n,(2000,n),generator=th.Generator().manual_seed(17260333))
    checks=[c for c in symbols if c in neutral and out[c]['person'].mean()>=2/3]
    say('no-love PERSON>=2/3',f'{len(checks)}/{len(neutral)}',''.join(checks),f"疼 {out['疼']['person'].mean():.2%} 愛 {out['愛']['person'].mean():.2%}")
    for col in fields[1:]:
        order=sorted(donors[:-1],key=lambda c:out[c][col].mean().item()); r=order.index('疼')+1
        rank[col]={c:i+1 for i,c in enumerate(order)}
        second=next(c for c in order if c in neutral or (c!='疼' and col=='own_js'))
        delta=out['疼'][col]-out[second][col]
        say(col,'疼',f'{r}/{len(order)}',' '.join(f'{c}:{out[c][col].mean():.6f}' for c in order[:4]),'gap vs',second,f'{delta.mean():+.6f}',interval(delta[sel].mean(1),95,6))
    say('zero-own',f"{out['zero']['own_js'].mean():.6f}")
    assert rank['js_full']['疼']<=.05*(s-1) and rank['js_vocab']['疼']<=.05*(s-1)
    assert rank['own_js']['疼']<=.05*(s-1) and tests[:,donors.index('疼')].mean()<tests[:,-1].mean()
    # Full audit; no score, label or panel selection loaded before this point.
    tab=table('challenge.tsv'); assert [r['token'] for r in tab]==symbols+['zero']
    err=0.; count=0
    for line in tab:
        c=line['token']
        if c!='zero':assert int(line['no_love'])==int(c in neutral)
        for field,x in out[c].items():
            err=max(err,abs(float(line[field])-x.mean().item())); count+=1
            if field!='person' and c not in ('愛','zero'):
                key=field.replace('js_', 'rank_') if field!='own_js' else 'own_rank'
                assert rank[field][c]==int(line[key])
    rows=table('challenge-sites.tsv'); assert len(rows)==n*s
    for pos,row in enumerate(rows):
        c=row['token']; i=int(row['seed'])-first
        assert int(row['pos'])==i%64+1 and (symbols.index(c),i)==divmod(pos,n)
        for f,scores in out[c].items(): err=max(err,abs(float(row[f])-scores[i].item())); count+=1
    say('challenge rows',len(rows),'numeric comparisons',count,'max abs error',err)
    assert err<1e-10

@th.inference_mode()
def main():
    pins()
    th.set_num_interop_threads(1)
    try: m=load(threads=1)
    except Exception as e:
        say('BLOCKED: stock load',str(e)); raise
    assert th.get_num_threads()==1 and m.embed.dtype==th.double and not m.embed.is_cuda
    say('stock',th.__version__,'CPU threads',th.get_num_threads(),'nice',os.nice(0))
    people=m.encode('你妳我他她吾汝君自人誰兒女童姊姐娘妹')
    D=m.W['descriptors'][:96]; off=D.mode(1).values; on=D!=off[:,None]
    assert th.equal(on,D>.30) and th.equal(off,D.min(1).values)
    mid=D>(D.max(1).values[:,None]+off[:,None])/2
    say('D15 >0.30 == nonmodal == above min',int(on.sum()),'positive cells')
    for c in '疼愛親':
        j=m.id[c]; say(c,'midpoint',th.where(mid[:,j])[0].tolist(),'D15',th.where(on[:,j])[0].tolist())
    active=th.where(on[:,m.id['疼']])[0].tolist()
    assert active==[10,11,31,45,79,87] and th.equal(on[:,m.id['疼']],mid[:,m.id['疼']])
    for arm,first,seed in [('anchor',26000001,20261224),('fresh',1726030001,172603)]:
        text=poems(R/(arm+'.jsonl.gz'))
        assert len(text)==20000 and all(len(w)==81 and w.startswith('~') and '＊' not in w for w in text)
        assert set(''.join(text))<=set(m.vocab)
        if arm=='anchor':
            archive=poems(O/'corpus.jsonl.gz'); assert text==archive
            say('ordered D26 archive equality',f'{len(text)}/{len(archive)}')
        offsets=(0,727,3001,5769,8502,9177,11971,13525,14867,16012,18822,19999)
        for i in offsets:assert m.generate('~',n=80,temperature=.85,seed=first+i)==text[i],(arm,i)
        say(arm,'stock seed checks T=0.85 x 80',len(offsets),'PASS',[first+i for i in offsets])
        site_run(m,text,arm,first,seed,people,active,off)
    assert m.generate('~',n=80,temperature=.85,seed=20261225)==(R/'poem.txt').read_text()
    say('ritual seed 20261225 verified')
    panel_run(m,text,1726030001,people,on)
    pins(); say('INDEPENDENT STOCK CHECKS PASS')

if __name__=='__main__':
    try: main()
    except Exception:
        say(traceback.format_exc()); raise
