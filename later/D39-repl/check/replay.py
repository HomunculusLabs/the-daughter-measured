"""D39-repl-v: complete teacher-forced stock replay, no study code imports.
Use dpy replay.py from the verification directory. Writes only here.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import csv, gzip, hashlib, os, time, traceback, importlib.util
from datetime import datetime
import torch
sys.path.insert(0, str(Path.cwd().parents[1]/'tools'))
from common import load, WDIR, Daughter
R=Path('../20261225-burn-D39-repl')
O=Path('../20261224-wave5-D39')
HERE=Path(__file__).resolve().parent
assert HERE==Path.cwd() and HERE.name=='20261225-burn-D39-repl-v'
MODEL=Path(WDIR)/'model.safetensors'
WANT='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
FILE=open('output.txt','w',buffering=1)
START=time.monotonic()
def say(*args):
    print(*args,file=FILE,flush=True)
    print(*args,flush=True)
def progress(*args):
    with open('progress.log','a') as fh: print(datetime.now().astimezone().isoformat(),round(time.monotonic()-START,2),*args,file=fh)
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def check_files():
    report=(R/'output.txt').read_text()
    for path in [MODEL,R/'PREREG.md',R/'analyze.py',R/'output.txt',O/'output.txt',Path(WDIR).parents[1]/'daughter.py',Path(WDIR)/'config.json',R/'brief.md',R/'index_line.txt',Path('PREREG.md')]:
        fp=digest(path); say('sha256',str(path),fp)
        if path in [MODEL,R/'PREREG.md',R/'analyze.py']:
            assert report.count(fp)>=2
        if path in [O/'output.txt',Path(WDIR).parents[1]/'daughter.py',Path(WDIR)/'config.json']: assert fp in report
    assert digest(MODEL)==WANT
    say('study mtimes (local)')
    for name in ['PREREG.md','format_probe.py','deviations.md','analyze.py','anchor-stock.txt.gz','anchor-poems.tsv','fresh-stock.txt.gz','fresh-poems.tsv','cold-stock.txt.gz','cold-poems.tsv','output.txt','brief.md','index_line.txt']:
        say(name,datetime.fromtimestamp((R/name).stat().st_mtime).astimezone().isoformat())
    say('numpy module found:', importlib.util.find_spec('numpy') is not None)
    return digest(R/'output.txt'),digest(R/'PREREG.md'),digest(Path('PREREG.md'))

def build(m):
    # Determine exact equivalence classes by pairwise equality on the descriptor columns.
    features=m.W['descriptors'].T
    unique,ids,mult=torch.unique(features,dim=0,return_inverse=True,return_counts=True)
    twins=[torch.where(ids==i)[0] for i in torch.where(mult>1)[0]]
    names=[m.decode(g.tolist()) for g in twins]
    assert set(map(frozenset,names))==set(map(frozenset,['~。\n？！','， ','裏裡']))
    say('identical groups:',[s.replace('\n','⏎').replace(' ','␣') for s in names])
    allmodels=[m]
    for cut in [('descriptors',),('bias',),('input.word','output.word'),('average',)]:
        w={k:v.detach().clone() for k,v in m.W.items()}
        if cut==('average',):
            for key in ['input.word','output.word']:
                for group in twins:
                    cols=group.tolist()
                    avg=sum(m.W[key][:,i] for i in cols)/len(cols)
                    for i in cols: w[key][:,i]=avg
            changed={'input.word','output.word'}
        else:
            changed=set(cut)
            for key in cut: w[key]=torch.zeros_like(w[key])
        model=Daughter(w,dict(config=m.c,vocab=m.vocab))
        assert {k for k in m.W if not torch.equal(m.W[k],model.W[k])}==changed
        allmodels.append(model)
    return allmodels

def readtext(m,phase,arm,n):
    fn=R/f'{phase}-{arm}.txt.gz'; body=gzip.decompress(fn.read_bytes())
    h=hashlib.sha256(body).hexdigest()
    assert h in (R/'output.txt').read_text()
    if phase=='anchor':
        ref=O/('corpus-intact.txt.gz' if arm=='stock' else 'corpus-census.txt.gz')
        assert body==gzip.decompress(ref.read_bytes()) and digest(ref) in (R/'output.txt').read_text()
        say('anchor decompressed bytes equal to',ref.name,f'{n}/{n}',h)
    lines=body.decode().split('\n'); assert lines.pop()==''
    poems=[line.replace('⏎','\n') for line in lines]
    assert len(poems)==n and all(s[0]=='~' and len(s)==81 for s in poems)
    tokens=torch.tensor([[m.id[ch] for ch in s] for s in poems]); assert not (tokens==1).any()
    return poems,tokens

def redraw(logp,target,seed,temp):
    # One generator per poem, one stock multinomial call per step, using true past tokens only.
    raw=logp.clone(); raw[...,1]=-torch.inf
    weights=(raw/temp).softmax(dim=-1)
    for i,prob in enumerate(weights.unbind(0)):
        g=torch.Generator().manual_seed(seed+i)
        draws=torch.cat([torch.multinomial(p,1,generator=g) for p in prob.unbind(0)])
        if not torch.equal(draws,target[i]):
            j=int(torch.where(draws!=target[i])[0][0]); raise AssertionError(('replay',seed+i,j,int(draws[j]),int(target[i,j])))

def summarize(m,p,base,d,c,s,a,shift):
    # Work in raw log losses over candidates. Never alter the stock log-prob tensor.
    y=p[:,1:]; xx=p[:,:-1]
    def take(scores,idx): return scores.gather(-1,idx.unsqueeze(-1)).squeeze(-1)
    def partition(idx):
        losses=torch.stack([take(h,idx) for h in (d,c,s)],2)
        first_two,order=losses.topk(2,dim=2)
        best=first_two[:,:,0]; gap=best-first_two[:,:,1]
        flags=torch.where(best<=0,3,torch.where(gap<=1e-9,4,order[:,:,0]))
        return losses,flags
    loss,labels=partition(y)
    avg=take(base-a,y)
    vocab=base.clone(); vocab[:,:,1]=-torch.inf
    greedy=vocab.argmax(-1)
    _,arglabels=partition(greedy)
    tags=['D','C','S','none','tie']
    fields={k:labels==j for j,k in enumerate(tags)}
    fields.update(argmaxD=arglabels==0,topmatch=greedy==y,hurt_D=loss[:,:,0],hurt_C=loss[:,:,1],hurt_S=loss[:,:,2],avg_cost=avg)
    # At least 6th place iff none of the last five inputs was a tilde; pad with prompt.
    stops=xx==m.id['~']
    delayed=torch.nn.functional.pad(stops,(4,0),value=True).unfold(1,5,1).any(-1)
    love=torch.isin(y,torch.tensor([m.id['你'],m.id['愛']]))
    marks=torch.isin(y,torch.tensor([m.id[ch] for ch in '？！。，~ \n']))
    masks={'open':stops,'late':~delayed,'love':love,'other':~love,'tilde':y==m.id['~'],'nl':y==m.id['\n'],'sign':marks,'word':~marks}
    for k,mask in masks.items():
        fields[k]=mask
        for symbol in ('D','S'): fields[k+'_'+symbol]=mask & fields[symbol]
    fields.update(tilde_avg=avg*masks['tilde'],nl_avg=avg*masks['nl'],after_open_C=stops & fields['C'])
    if shift is not None:
        shifted,shflag=partition(shift)
        for j,k in enumerate(tags): fields['shift'+k]=shflag==j
        fields.update(shift_hurt=shifted[:,:,0],shift_same=shift==y)
        isdict=(d>0) & ((d-c)>1e-9) & ((d-s)>1e-9)
        assert torch.equal(take(isdict,y),labels==0) and torch.equal(take(isdict,greedy),arglabels==0)
        for key,temp in [('E85',0.85),('E50',0.50)]:
            # Separate computation from the study: power and normalize rather than softmax.
            weight=vocab.exp().pow(1/temp)
            fields[key]=(weight*isdict).sum(-1)/weight.sum(-1)
    return {k:v.sum(1) for k,v in fields.items()},labels,loss,avg

def replay(models,phase,seed,n,temp):
    progress('begin',phase)
    m,nd,nc,ns,avg=models
    seq,x=readtext(m,phase,'stock',n)
    if phase!='cold': offseq,off=readtext(m,phase,'noC',n)
    else: off=None
    say('phase',phase,'seeds',f'{seed}..{seed+n-1}','N',n,'T',f'{temp:.2f}','draws/arm',n*80)
    for j in [0,n//2,n-1]:
        assert m.generate('~',n=80,temperature=temp,seed=seed+j)==seq[j]
        if off is not None: assert nc.generate('~',n=80,temperature=temp,seed=seed+j)==offseq[j]
    say('stock generate spot checks per arm exact',seed,seed+n//2,seed+n-1)
    diag=torch.load(R/f'{phase}-steps.pt',map_location='cpu',weights_only=True)
    assert torch.equal(x,diag['tokens'].long())
    with (R/f'{phase}-poems.tsv').open() as fh: table=list(csv.DictReader(fh,delimiter='\t'))
    assert len(table)==n
    reference={k:torch.tensor([float(row[k]) for row in table],dtype=torch.float64) for k in table[0]}
    sums={k:[] for k in reference}
    if phase!='anchor':
        prev=torch.arange(n); prev[prev%64==0]+=64; prev-=1
        shifted=x[prev,1:]
        assert torch.equal(shifted.sort(0).values,x[:,1:].sort(0).values) and (prev!=torch.arange(n)).all()
    maxH=maxA=0.
    for start in range(0,n,16):
        end=min(start+16,n); idx=slice(start,end)
        window=x[idx,:-1]
        if off is not None: redraw(nc.forward(off[idx,:-1]),off[idx,1:],seed+start,temp)
        base=m.forward(window)
        redraw(base,x[idx,1:],seed+start,temp)
        d,c,s=[base-model.forward(window) for model in (nd,nc,ns)]
        result,labels,loss,aver=summarize(m,x[idx],base,d,c,s,avg.forward(window),None if phase=='anchor' else shifted[idx])
        result['seed']=torch.arange(seed+start,seed+end)
        result['aini']=torch.tensor([p.count('愛你') for p in seq[idx]])
        if off is not None: result['aini_Coff']=torch.tensor([p.count('愛你') for p in offseq[idx]])
        assert torch.equal(labels,diag['labels'][idx].long()),(phase,start,'labels')
        maxH=max(maxH,float((loss-diag['hurt_DCS'][idx]).abs().max()))
        maxA=max(maxA,float((aver-diag['avg_cost'][idx]).abs().max()))
        assert maxH<1e-9 and maxA<1e-9
        assert set(result)==set(reference)
        for k,val in result.items(): sums[k].append(val.double())
        if end%256==0 or end==16 or end==n: progress(phase,end,'of',n)
    z={k:torch.cat(vs) for k,vs in sums.items()}
    err={k:float((col-reference[k]).abs().max()) for k,col in z.items()}
    say(phase,'all stock seeded draws match',n*80*(1+int(off is not None)),'all label matches',n*80,'max errors vs diagnostic emitted hurts',maxH,'avg',maxA)
    say(phase,'all per-seed TSV fields checked',len(err),'rows',n,'max abs deviation',max(err.values()),max(err,key=err.get))
    assert max(err.values())<1e-9,err
    with open(f'{phase}.tsv','w',newline='') as out:
        w=csv.writer(out,delimiter='\t',lineterminator='\n'); w.writerow(z); w.writerows(zip(*(values.tolist() for values in z.values())))
    for k in ['D','C','S','none','tie','argmaxD','E85','E50','shiftD','shiftC','shiftS','shiftnone','shifttie']:
        if k in z: say(phase,k,float(z[k].sum()),f'{100*z[k].mean()/80:.4f}%')
    for k in ['hurt_D','hurt_C','hurt_S','shift_hurt']:
        if k in z: say(phase,k,f'{z[k].mean()/80:+.8f}',f'{z[k].mean()/80:+.3f}')
    say(phase,'free 愛你',*(f'{k} {int(z[k].sum())} ({z[k].mean():.3f})' for k in ['aini','aini_Coff'] if k in z))
    progress(phase,'compared all')

@torch.inference_mode()
def main():
    say('D39-repl-v 20261225-burn-D39-repl-v',datetime.now().astimezone().isoformat())
    signatures=check_files()
    model=load(threads=1)
    assert torch.get_num_threads()==1 and model.embed.device.type=='cpu' and model.embed.dtype==torch.float64 and model.id['＊']==1
    say('torch',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0),'dtype',model.embed.dtype)
    models=build(model)
    for args in [('anchor',3900001,2000,0.85),('fresh',73952001,4096,0.85),('cold',73952001,4096,0.50)]: replay(models,*args)
    assert model.generate('~',n=80,temperature=.85,seed=20261225)+'\n'==(R/'poem.txt').read_text()
    fresh=load(threads=1)
    assert all(torch.equal(model.W[k],fresh.W[k]) for k in model.W)
    say('ritual seed 20261225 exact, in-memory tensors identical to fresh load',len(model.W))
    assert signatures==(digest(R/'output.txt'),digest(R/'PREREG.md'),digest(Path('PREREG.md')))
    assert digest(MODEL)==WANT
    say('post replay',digest(MODEL),'verifier prereg',digest(Path('PREREG.md')),'study prereg',digest(R/'PREREG.md'))
    say('REPLAY PASS elapsed seconds',round(time.monotonic()-START,2))
    progress('complete')
try: main()
except Exception:
    traceback.print_exc(file=FILE); progress('error'); raise
