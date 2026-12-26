"""D80-v, independent direct-stock anchor and prevalence run, no import from worker."""
import sys,hashlib,gzip,time,copy
sys.dont_write_bytecode=True
from pathlib import Path
sys.path.insert(0,str(Path.cwd().parents[1]))
from tools.common import WDIR,load
import torch
from daughter import Daughter
start=time.monotonic()
root=Path('../20261225-burn-D80')
wt=Path(WDIR)/'model.safetensors'
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def corpus(model,arm):
    ismain=arm=='on'
    src=Path('../20261224-wave4-D30' if ismain else '../20261224-wave4-D37')/f'corpus-{arm}.txt.gz'
    with gzip.open(src,'rt') as f:
        text=[s.removesuffix('\n').replace('⏎','\n') for s in f]
    assert all(len(t)==81 and t.startswith('~') for t in text)
    assert len(text)==(20000 if ismain else 4000)
    x=torch.tensor([model.encode(t) for t in text])
    assert not x.eq(1).any()
    return text,x,src

def variant(m,ab):
    # Do not touch the original instance. Pointer muted before the joint softmax.
    d=copy.deepcopy(m)
    if ab=='own': d.embed=(m.W['input.meaning']@m.W['descriptors']).T
    if ab=='table': d.embed=m.W['input.word'].T
    if ab in ('m0','m1'): d.W['layers.'+ab[1]+'.second'].zero_()
    if ab=='a0':
        for h in range(2): d.W[f'layers.0.heads.{h}.o'].zero_()
    if ab=='ptr': d.W['position.2'].fill_(-torch.inf)
    return d

def main():
    sys.stdout=open('output.txt','w',buffering=1)
    print('D80-v | 2026-12-25 | runs/20261225-burn-D80-v verifying runs/20261225-burn-D80')
    print('PREREG.md',sha('PREREG.md'),'anchor.py',sha(__file__))
    out=(root/'output.txt').read_text()
    for nm in ('PREREG.md','analyze.py','output.txt','brief.md','index_line.txt','verify.py','verify.txt','poem.txt'):
        p=root/nm; print('D80',nm,sha(p),'mtime',p.stat().st_mtime)
        if nm in ('PREREG.md','analyze.py'): assert sha(p) in out
    assert (root/'PREREG.md').stat().st_mtime < (root/'analyze.py').stat().st_mtime < (root/'output.txt').stat().st_mtime
    assert sha(wt)==expected
    print('weights start',sha(wt),'model',sha(Path(WDIR).parents[1]/'daughter.py'))
    torch.set_grad_enabled(False); m=load(threads=1)
    print('direct stock',torch.__version__,torch.get_num_threads(),'thread',m.embed.dtype)
    q=m.id['月']; c1,c2=m.encode('冬歲')
    assert m.generate('~',80,temperature=.85,seed=20261225)+'\n'==(root/'poem.txt').read_text()
    print('ritual seed 20261225 PASS')
    for arm in ('intact','table','m0','m1','ptr','own','on'):
        text,x,path=corpus(m,arm); seed=30000001 if arm=='on' else 3700001
        assert sha(path) in out
        print(path.name,sha(path),len(text),'seeds',str(seed)+'..'+str(seed+len(x)-1),'~ + 80 draws 0.85')
        d=variant(m,arm)
        sample=[0,len(text)//2,len(text)-1,817] if arm in ('intact','on') else [len(text)//2,817]
        for i in sample:
            new=d.generate('~',80,temperature=.85,seed=seed+i)
            assert new==text[i],(arm,seed+i)
        print('verified generate',arm,*[seed+i for i in sample])
        if arm=='intact': old=x
        for char in '冬歲':
            n=sum(t[:-1].count(char) for t in text); k=sum(t.count(char+'月') for t in text)
            if arm=='on':
                total=sum(t.count('月') for t in text); np=sum(char in t[:-1] for t in text)
                desc=f'{char} sites {n} poems {np} sampled 月 {k}'
                print('D30',desc,'total',total,'share %.2f%%'%(100*k/total)); assert desc in out and f'written {k} share {100*k/total:.2f}%' in out
            else:
                desc=f'D37 free {arm} {char} {k}/{n} = {100*k/n:.2f}%'
                print(desc); assert desc in out
    print('seconds after archive gates',time.monotonic()-start)
    # group by poem; direct forward including masked future slots on all queried D37 pages
    inp=old[:,:-1]; subset=inp[((inp==c1)|(inp==c2)).any(1)]
    results={}
    for arm in ('intact','table','m0','m1','ptr','own','a0'):
        d=variant(m,arm)
        scores=torch.cat([d.forward(z)[:,:,q].exp() for z in subset.split(40)])
        results[arm]=torch.stack([scores[subset==c].mean() for c in [c1,c2]])
    for i,c in enumerate((c1,c2)):
        e=m.embed[c]; b=(e/torch.sqrt(torch.dot(e,e)/e.numel()+1e-6)@m.unembed.T+m.W['bias'][0]).softmax(-1)[q]
        p=results['intact'][i]; vals=[f'{p*100:.2f}%',f'{b*100:.2f}%']+[f'{100*(1-v[i]/p):.1f}%' for k,v in results.items() if k!='intact']
        rec=' '.join([str(int((subset==c).sum()))]+vals)
        print('D37',m.vocab[c],'n raw lookup loss table M0 M1 P own A0',rec); assert rec in out
    print('D37 PASS, seconds',time.monotonic()-start)
    # Recompute raw probabilities over whole pages; no dependence on the other experiment.
    inp=x[:,:-1]; total=torch.zeros(len(m.vocab),dtype=torch.double); freq=torch.bincount(inp.flatten(),minlength=len(total))
    stock=[]
    for j,z in enumerate(inp.split(40)):
        raw=m.forward(z)[:,:,q].exp()
        total+=torch.bincount(z.flatten(),weights=raw.flatten(),minlength=len(total))
        stock.append(raw)
        if j%100==0: print('pages',j*40,'time',time.monotonic()-start,flush=True)
    avg=total/freq.clamp_min(1)
    print('D30 ~ all raw T=1 input sites',inp.numel(),'overall %.3f%%'%(100*total.sum()/inp.numel()))
    for th in (100,500):
        order=avg.masked_fill(freq<th,-1).topk(10).indices.tolist()
        best=', '.join('%s %.2f%% (%s)'%(m.vocab[i].replace(' ','␣'),100*avg[i],int(freq[i])) for i in order)
        print('raw minimum',th,'eligible',int((freq>=th).sum()),best); assert best in out and order[:2]==[c1,c2]
    # 2026-12-25: original run reached both assertions, then the optional
    # np.save cache failed because NumPy is absent. No cache is needed:
    # effects.py evaluates stock at the queried sites independently.
    assert sha(wt)==expected
    print('anchor direct stock PASS',sha(wt),'seconds',time.monotonic()-start)
if __name__=='__main__':
    main()
    if Path('effects.py').exists():
        # Optional next stage in this same single-threaded dpy invocation.
        import runpy
        sys.stdout.flush()
        runpy.run_path('effects.py',run_name='__main__')
