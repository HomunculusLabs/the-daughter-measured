"""D123 unscored diagnostic and numerical checks; use task dpy after analyze.py."""
import sys
sys.dont_write_bytecode=True
import gzip, hashlib, json, io, warnings, contextlib
from pathlib import Path
from collections import defaultdict
warnings.filterwarnings('ignore',message='Failed to initialize NumPy')
sys.path.insert(0,str(Path.cwd().parents[1]))
from tools.common import load, WDIR, torch as t
from daughter import rms_norm

D53=Path('../20261225-wave7-D53/poems.jsonl.gz')
P=Path('pairs.jsonl.gz'); OUT=Path('output.txt'); WT=Path(WDIR)/'model.safetensors'

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def audit(label):
    result={}
    for p in [WT,D53,P,Path('PREREG.md'),Path('SUPPLEMENT.md'),Path('supplement.py')]:
        result[p]=sha(p); print(label,p.name,result[p])
    assert result[WT]=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert result[D53]=='fba3be7c1d77f2e0d7f32e5ca6f3966054b08d95fbebdb59dddadf861ab5f5cf'
    return result

def full_patch(ids):
    # All positions recomputed in both arms (unlike primary's final-only cache).
    # Average ReLU activations before the linear second matrix, rather than the writes.
    def layer(x,l):
        y=rms_norm(x); heads=[]
        for i in [0,1]:
            n=f'layers.{l}.heads.{i}'
            a=m._scores(y,n,i).softmax(-1)
            heads.append(a@(y@w[n+'.v'].T)@w[n+'.o'].T)
        return x+heads[0],heads[1]
    def ffn(x,l,tie):
        act=t.relu(rms_norm(x)@w[f'layers.{l}.first'].T)
        if tie:
            mask=t.ones(x.size(1),dtype=t.bool)
            if tie=='past':mask[-1]=False
            if tie=='current':mask[:-1]=False
            act[:,mask]=act[:,mask].mean(0,keepdim=True)
        return act@w[f'layers.{l}.second'].T
    def diff(x):
        u=rms_norm(x[:,-1])@m.unembed.T+w['bias'][x.size(1)-1]
        return (u[1,N]-u[1,T])-(u[0,N]-u[0,T])
    a,b=layer(m.embed[ids],0); x=a+b; out={}
    for tie in [None,'all','past','current']:
        pre,h=layer(x+ffn(x,0,tie),1)
        z=pre+h; M=ffn(z,1,None); base=diff(z+M)
        if tie in [None,'all']:
            pretag='M11_0' if tie else 'M11_1'
            out[pretag+'1']=base; out[pretag+'0']=diff(z+ffn(z,1,'current'))
        else: out[tie+'11']=base
        if tie in [None,'past']:
            donor=pre+h.flip(0)
            for mode,v in [('live',ffn(donor,1,None)),('freeze',M)]:
                out['paste_'+(tie or 'none')+'_'+mode]=(base-diff(donor+v))/2
    return out

def read(ids,j,cut):
    standard=m._scores
    def scores(x,name,i):
        v=standard(x,name,i)
        if name=='layers.0.heads.0': v[t.arange(len(ids)),-1,j]=-t.inf
        return v
    cache={}
    try:
        if cut:m._scores=scores
        y=m.forward(ids,cache)[:,-1].exp()
    finally:m._scores=standard
    ptr=cache['copy'][:,-1]; y.scatter_add_(1,ids,-ptr)
    v=y/y.sum(1,keepdim=True)
    assert (v>0).all()
    u=v[:,[T,N]]; ref=v[:,han].sum(1,keepdim=True)
    return t.cat([u.log()-ref.log(),u],dim=1).reshape(-1,2,4)

def source(d,poems):
    s=d['seed']; prefix=poems[s]; j=d['j']
    if d['panel'].startswith('Q'):
        words=''.join(c for c in poems[s+1] if '\u3400'<=c<='\u9fff')[:24]
        history=prefix[:8+((s-53000001)//2)%33]
        text=history+words[:24-d['k']]+'。~'+words[24-d['k']:]+'。'
    else:
        text=prefix[:d['end']+1]; assert text[j]==d['origin']
    assert len(text)==1+d['end'] and text[j-1]=='。' and len(text[j+1:-1])==d['k'] and text[-1]=='。'
    return [m.encode(text[:j]+c+text[j+1:]) for c in '~\n']

def main():
    global m,w,N,T,han
    print('\n== D123 unscored supplement | effect of L0H0 X link, intact minus cut, within each input arm ==')
    before=audit('supplement start'); m=load(threads=1); w=m.W; T,N=m.encode('~\n')
    assert t.get_num_threads()==1 and m.embed.device.type=='cpu'
    han=[i for i,x in enumerate(m.vocab) if '\u3400'<=x<='\u9fff']; assert len(han)==376
    names=('natural_2-4','natural_12-20','Q3','Q16'); sel={n:defaultdict(list) for n in names}; seeds=set()
    with gzip.open(P,'rt') as f:
        for row in f:
            d=json.loads(row); name=d['panel']
            if name in names:
                sel[name][d['end']].append(d); seeds.add(d['seed'])
                if name.startswith('Q'):seeds.add(d['seed']+1)
    with gzip.open(D53,'rt') as f: poems={s:json.loads(r) for s,r in enumerate(f,53000001) if s in seeds}
    print('Vocabulary-only from stock minus copy. Columns: change in log P(out)/P(Han), 95% whole-pair percentile interval (2000); P intact, cut. T=~ N=⏎.')
    worst=patch=0.; checked=full=0
    for name in names:
        blocks=[]; sources=[]
        for end,group in sorted(sel[name].items()):
            for u in range(0,len(group),16):
                rows=group[u:u+16]; ids=t.tensor([r for d in rows for r in source(d,poems)])
                j=t.tensor([d['j'] for d in rows]).repeat_interleave(2)
                live,cut=read(ids,j,False),read(ids,j,True)
                for v,tag in [(live,'11'),(cut,'01')]:
                    r=v[:,1,:2]-v[:,0,:2]
                    for key,column in [('RN',r[:,1]),('RT',r[:,0]),('G',r[:,1]-r[:,0])]:
                        worst=max(worst,float((column-t.tensor([d[key+tag] for d in rows],dtype=t.float64)).abs().max()))
                if u==0:
                    z=full_patch(ids[:2]); full+=1
                    patch=max(patch,max(abs(float(x)-rows[0][key]) for key,x in z.items()))
                blocks.append(t.stack([live,cut],1)); checked+=len(rows); sources.extend(d['seed'] for d in rows)
        order=t.argsort(t.tensor(sources)); x=t.cat(blocks)[order]; k=len(x)
        assert len(set(sources))==k==(512 if name.startswith('Q') else 640)
        gen=t.Generator().manual_seed(123027+k); draw=t.randint(k,(2000,k),generator=gen)
        for i,arm in enumerate('TN'):
            for j,y in enumerate('TN'):
                delta=x[:,0,i,j]-x[:,1,i,j]; b=delta[draw].mean(1)
                lo,hi=t.quantile(b,t.tensor([.025,.975],dtype=b.dtype)).tolist()
                print(f'{name} n={k} X={arm} out={y} link={float(delta.mean()):+.5f} [{lo:+.5f},{hi:+.5f}] P_live={x[:,0,i,j+2].mean():.5f} P_cut={x[:,1,i,j+2].mean():.5f}')
    print('Check stored G and R vs full stock path, paired pages',checked,'worst absolute error %.3e (includes storage rounding)'%worst)
    print('Check MLP ties and H transplants vs full rows, paired pages',full,'worst absolute error %.3e (includes storage rounding)'%patch)
    assert max(worst,patch)<1e-8
    assert before==audit('supplement end')
    print('D123 SUPPLEMENT COMPLETE | numerical checks PASS | no verdict changes')

if __name__=='__main__':
    old=OUT.read_text(); assert 'D123 COMPLETE' in old and 'D123 SUPPLEMENT COMPLETE' not in old
    text=io.StringIO()
    with contextlib.redirect_stdout(text):main()
    assert OUT.read_text()==old
    with OUT.open('a',encoding='utf8') as f:f.write(text.getvalue())
    print(text.getvalue())
