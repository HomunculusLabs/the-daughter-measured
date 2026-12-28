"""2026-12-27. Post hoc only. dpy explore.py after dpy analyze.py.
The registered audit shows 想起來 in the A bucket and a large 'rest' component.
Re-read the same matched prompts. Remove 來 from A, NOT from the model. Locate
terms in the signed TV separation, not inferred causes. No verdict changes.
"""
import sys
sys.dont_write_bytecode=True
from contextlib import redirect_stdout
from pathlib import Path
from collections import defaultdict,Counter
import math,itertools as it,csv,gzip,json,io
import analyze as a
from analyze import N,S,P,A,NEG,C,B,M,torch,DT,load,show,grouped


def stats(d,controls):
    # Paired 0.5*L1 contributions, decomposed into individual output characters.
    def avg(ids): return torch.stack([d[i,j] for i,j in ids]).mean(0)
    n=[1,2,3]
    return avg(it.product(n,controls))-.5*(avg(it.combinations(n,2))+avg(it.combinations(controls,2)))

def bychar(x,frame,mode,model):
    d={}
    for i,j in it.combinations(range(1,16),2):
        d[i,j]=.5*(x[:,:,i]-x[:,:,j]).abs().mean((0,1))
    ar=x.mean((0,1)); r=ar[1:4].mean(0)
    for name,controls in [('C',list(range(4,10))),('B',list(range(10,16)))]:
        z=stats(d,controls); c=ar[controls].mean(0)
        k=z.argsort(descending=True)[:8].tolist()
        print('by id',frame,mode,name,'sum=%+.6f'%z.sum(),'largest terms: char:contribution/N_mean/control_mean',
              *[f'{show(model.vocab[i])}:{z[i]:+.6f}/{r[i]:.5f}/{c[i]:.5f}' for i in k])
        if frame=='想' and mode=='stock':
            assert (f'{z.sum():+.6f}' in next(row for row in mainlines if row.startswith('rank 想 stock full '+name+' ')))
            top_rest=[i for i in z.argsort(descending=True).tolist() if i in a.CAT['rest']][:3]
            print('top rest',name,model.decode(top_rest),'sum=%+.6f'%z[top_rest].sum(),
                  'part of full signed score %.2f%%'%(100*z[top_rest].sum()/z.sum()))
            for j in [0,1,2,3,*controls]: print('top rest raw',name,show(M[j]),a.fmt(ar[j,top_rest]))
            for take in [1,3]:
                drop=top_rest[:take]; y=x.clone(); y[...,drop]=0; y=a.norm(y)
                ds=a.differences(y); u,own,rank,mar,ok=a.score_form(ds.mean(0)[a.SEL]); q=0 if name=='C' else -1
                print('remove observed leading rest outcomes and renormalize',name,model.decode(drop),'score=%+.6f'%own[q],
                      f'{int(rank[q])}/84','pass',bool(ok[q]))
            print('P+A share of additive signed score (%s) %.2f%%'%(name,100*z[model.encode(P+A)].sum()/z.sum()),
                  'rest %.2f%%'%(100*z[a.CAT['rest']].sum()/z.sum()))

def score_paths():
    with gzip.open('paths.tsv.gz','rt',encoding='utf8') as f:
        r=csv.DictReader(f,delimiter='\t'); idx=['O。|想','唱。|想','O了|想','唱歌|想','OA|想']
        for mode in ['stock','off']:
            vals=torch.tensor([[float(u[k]) for k in idx] for u in it.islice(r,N*2*len(M))],dtype=DT).reshape(N,2,len(M),-1)
            print('unrounded short paths',mode,*idx)
            for g,j in a.GROUP.items(): print('paths',mode,g,*[f'{v:.9f}' for v in vals[:,:,j].mean((0,1,2))])
        assert next(r,None) is None

def output_audit():
    # Recount literal patterns from the archive independently of the original per-site loop.
    with gzip.open(a.D53,'rt',encoding='utf8') as f:
        x='|'.join(json.loads(t) for t in it.islice(f,10000,None))
    print('literal recount on spontaneous poems; examples from fixed sample unbracketed')
    for pat in ['我想你。','我想你來。','想你的聲音。','我想唱你名字。','我不想叫了。','想起來了。','我也想起來。','想要聽見。','沒想念你。','想你','想唱','想起來']:
        print('literal',pat,x.count(pat))
    for f in ('想','想要','想起'):
        n=sum(x.count(f+c) for c in A); k=x.count(f+'來')
        print('archive',f,'A starts that are 來',f'{k}/{n}',f'{k/n:.2%}','A without 來',n-k)
    for neg in NEG:
        n=sum(x.count(z+s+neg+'想') for s in S for z in '~\n。，')
        print('boundary + subject +',neg+'想',n)

def score_inputs():
    # Verify the forward pass below against all original per-arm stock/off P,A,Q scores.
    saved=torch.zeros((3,2,N,2,len(M),3),dtype=DT)
    with gzip.open('scores.tsv.gz','rt',encoding='utf8') as f:
        reader=csv.DictReader(f,delimiter='\t')
        for k,frame in enumerate(a.FRAME[:3]):
            for j,mode in enumerate(['stock','off']):
                r=list(it.islice(reader,N*2*len(M)))
                assert all((t['frame'],t['mode'],int(t['row']),t['subject'],t['slot'])==(frame,mode,u,s,show(g)) for t,(u,s,g) in zip(r,it.product(range(N),S,M)))
                saved[k,j]=torch.tensor([[float(t[u]) for u in ('P','A','Q')] for t in r],dtype=DT).reshape(N,2,len(M),3)
    return saved

def forward(model,xs,tail):
    # Independent no-padding readout in exact-length batches. Read 想 itself in the same pass.
    jobs=defaultdict(list); table=torch.empty((2,2,N,2,len(M),384),dtype=DT)
    for n,s,j in it.product(range(N),range(2),range(len(M))):
        y=xs[n]+S[s]+M[j]+'想'+tail
        jobs[len(y)].append(((n,s,j),model.encode(y)))
    for group in jobs.values():
        for u in range(0,len(group),64):
            loc,ids=zip(*group[u:u+64]); ids=torch.tensor(ids); cache={}; raw=model.forward(ids,cache)[:,-2:].exp()
            cp=torch.zeros_like(raw).scatter_add_(2,ids[:,None,:].expand(-1,2,-1),cache['copy'][:,-2:])
            both=torch.stack([raw,raw-cp]); both[...,1]=0
            dest=(slice(None),slice(None),*(torch.tensor(v) for v in zip(*loc)))
            table[dest]=a.norm(both).permute(2,0,1,3)
    return table

def describe(frame,mode,p,model,ref):
    person=p[...,model.encode(P)].sum(-1); action=p[...,model.encode(A)].sum(-1)
    q=action/(person+action); newA=action-p[...,model.id['來']]; q0=newA/(person+newA)
    err=(torch.stack([person,action,q],-1)-ref).abs().max().item()
    assert err<1e-10
    print('GATE fresh exact-length forward vs per-cell saved P,A,Q',frame,mode,ref.numel(),'maxerr %.2g'%err)
    print('format',frame,mode,'P A Q A-without-來 Q-without-來')
    v=torch.stack([person,action,q,newA,q0]); pc=(v.mean((1,2))*100)
    for g in ['empty','N','C','B',*NEG]:
        r=grouped(pc,g)
        print('rates',frame,mode,g,*(f'{x:.2f}%' for x in r),'Q recalculated %.5f'%(r[-1]/100))
    if frame=='想':
        for g in ['empty','N','C','B',*NEG]:
            print('given 我',mode,g,'你 %.2f%% 唱 %.2f%%'%tuple(100*grouped(p[:,0,:,model.id[c]].mean(0),g) for c in '你唱'))
        for base in ['empty','C','B']:
            print('N minus',base,mode,'P A Q (pp)',*(f'{h:+.2f}' for h in grouped(pc,'N')[:3]-grouped(pc,base)[:3]))
            delta=torch.stack([grouped(q.mean(1),k)-grouped(q.mean(1),base) for k in ['N',*NEG]],1)*100
            lo,hi=a.interval(a.WB@delta)
            print('Q pp vs',base,mode,*[f'{k} {mu:+.2f} [{l:+.2f}, {h:+.2f}]' for k,mu,l,h in zip(['N',*NEG],delta.mean(0),lo,hi)])
            print('Q without 來 N minus',base,mode,a.ci(grouped(q0.mean(1),'N')-grouped(q0.mean(1),base)))
        a.evaluate_dist(a.q_diffs(q0),frame+' '+mode+' Q omitting 來',grid=True)
    bychar(p,frame,mode,model)
    return q0.mean(1)

@torch.inference_mode()
def main():
    global mainlines
    mainlines=Path('output.txt').read_text().splitlines()
    assert 'GATE pinned hashes and numerical checks PASS; complete' in '\n'.join(mainlines)
    print('\n2026-12-27 EXPLORATORY / POST HOC, same panel. Not a new verdict. dpy explore.py. Percent formatting of registered outcomes; precision on short paths; terms behind rest; 來 exclusion motivated by the audit.')
    print('explore.py',a.sha(__file__))
    for p,h in a.PINS.items(): assert a.sha(p)==h
    for f in ('PREREG.md','analyze.py'): assert 'START '+f+' sha256 '+a.sha(f) in mainlines
    for f in ('panel.jsonl','paths.tsv.gz','scores.tsv.gz'): assert 'file '+f+' '+a.sha(f) in mainlines
    model=load(threads=1); assert torch.get_num_threads()==1
    a.WB=a.make_boot(); a.PANELS,a.TRIOS,a.SEL,a.COEFF,a.MARG=a.plan_scores(); a.CAT=a.catidx(model); a.I=model.id
    output_audit(); score_paths(); saved=score_inputs()
    xs=[json.loads(z)['X'] for z in Path('panel.jsonl').read_text().splitlines()]
    no_lai={}
    for j,tail in enumerate('要起',1):
        tab=forward(model,xs,tail)
        for i in range(j-1,2):
            k=0 if i==0 else j
            for r,mode in enumerate(['stock','off']): no_lai[k,mode]=describe(a.FRAME[k],mode,tab[i,r],model,saved[k,r])
        del tab
    for mode in ['stock','off']:
        for g in ['empty','N','C','B']:
            print('Q 想要−想起 removing 來',mode,g,a.ci(grouped(no_lai[1,mode]-no_lai[2,mode],g)))
    assert a.sha(a.WT)==a.PINS[a.WT]
    print('END exploratory model.safetensors sha256',a.sha(a.WT),'PREREG.md',a.sha('PREREG.md'),'unchanged')

if __name__=='__main__':
    with redirect_stdout(io.StringIO()) as out: main()
    prior=Path('output.txt').read_text().split('\n2026-12-27 EXPLORATORY / POST HOC')[0]
    Path('output.txt').write_text(prior+out.getvalue(),encoding='utf8')
