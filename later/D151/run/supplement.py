"""D151 supplementary diagnostics after analyze.py; see POSTHOC.md. No model inference."""
import sys
sys.dont_write_bytecode=True
import os, csv, re, json, hashlib, io, contextlib
from collections import defaultdict, Counter
from pathlib import Path
here=Path(__file__).resolve().parent
assert Path.cwd()==here
os.environ['TMPDIR']=str(here)
import torch
D=torch.float64
torch.set_num_threads(1)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
out=Path('output.txt'); raw=out.read_text()
if 'BEGIN D151 DESCRIPTIVE ADDENDUM' in raw: raise RuntimeError('already appended')
assert 'D151 VERDICT: REFUTED' in raw and 'pins PASS' in raw
assert sha('matched.tsv') in raw and sha('fresh.jsonl') in raw
wt=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
assert sha(wt) in raw and sha('PREREG.md') in raw
units=[8,30]
cut=[float(re.search(rf'B natural n{u} Bcut=(\S+)',raw)[1]) for u in units]

def standardize():
    tables=[]
    for tag in ['uniform forced','sampled']:
        rows={}
        for line in raw.splitlines():
            if not line.startswith('fresh '+tag+' 。 prev='): continue
            label=line.split('prev=')[1].split()[0]; n=int(re.search(' n=(\\d+)',line)[1]); hits=list(map(int,re.findall('hits=(\\d+)/',line)))
            rows[label]=(n,hits)
        tables.append(rows)
    f,n=tables; cells=['Han','~','⏎','␣','。','，','？','！']
    for table,name in zip(tables,('forced','sampled')):
        tot=table['all'][0]; sep=table['boundary'][0]
        assert sum(table[c][0] for c in cells)==tot
        print(name,f'boundary last {sep}/{tot} ({100*sep/tot:.2f}%)')
        for j,u in enumerate(units):
            assert sum(table[c][1][j] for c in cells)==table['all'][1][j]
            print(name,f'n{u} recall in %',' '.join(f'{c}={100*table[c][1][j]/table[c][0]:.2f}' for c in ['all','boundary']+cells))
    for j,u in enumerate(units):
        orig=f['all'][1][j]/f['all'][0]; end=n['all'][1][j]/n['all'][0]
        mix=sum((f[c][1][j]/f[c][0])*n[c][0] for c in cells)/n['all'][0]
        print(f'n{u} reweight forced R to sampled predecessor mix | forced {100*orig:.2f}% standardized {100*mix:.2f}% sampled {100*end:.2f}% | total {100*(end-orig):+.2f} pp, mix {100*(mix-orig):+.2f} pp, residual {100*(end-mix):+.2f} pp. Han pooled, separate signs. Order-dependent.')

def pairs():
    x={}
    for line in Path('fresh.jsonl').read_text().splitlines():
        b,i,s=json.loads(line); x[b,i]=s
    bank=defaultdict(dict); seen=set(); used=set()
    with Path('matched.tsv').open() as f:
        for row in csv.DictReader(f,delimiter='\t'):
            t,b,i=[int(row[k]) for k in ('t','block','row')]; c=row['mark']; prefix=json.loads(row['prefix'])
            assert prefix==x[b,i][:t] and prefix[-1] not in '~\n 。，？！'
            if c=='。':
                assert (b,i,t) not in seen
                seen.add((b,i,t)); used.add((b,i))
            key=int(row['pair']); side=row['side']
            assert (c,side) not in bank[key]
            bank[key][c,side]=row
    d=[bank[i] for i in range(len(bank))]
    def key(s):
        last=max(s.rfind(c) for c in '~\n 。，？！'); return len(s),s[-1],last,s[last],s.rfind('~')
    for z in d:
        assert len(z)==8 and z['。','H']['block']==z['。','L']['block']
        h,l=[json.loads(z['。',side]['prefix']) for side in 'HL']
        assert key(h)==key(l) and h!=l
        assert float(z['。','H']['prior'])>=.15 and float(z['。','L']['prior'])<=.05
        for side in 'HL':
            assert all(z[c,side]['prefix']==z['。',side]['prefix'] for c in '，？！')
    print(f'Round-trip PASS: {len(d)} pairs, {len(seen)} distinct sites from {len(used)} continuations')
    def col(name,c='。'): return torch.tensor([[float(z[c,k][name]) for k in 'HL'] for z in d],dtype=D)
    bl=col('block')[:,0].long(); mask=torch.tensor([json.loads(z['。','H']['prefix']).count('~')==1 for z in d]); n=len(d)
    fmt=lambda v:f'{v:+.2f}'
    def meanpair(label,q):
        h,l=q.mean(0)*100
        print(label,f' H {h:.2f}% L {l:.2f}% difference {fmt(h-l)} pp')
    meanpair('pre P(。)',col('prior'))
    for label in ('newline','tilde'):
        for law in ('raw','writer'): meanpair('stock '+law+' '+label,col('stock_'+law+'_'+label))
    data={}
    for j,u in enumerate(units):
        for c in '。，？！':
            a=col('n'+str(u),c); r=(a>cut[j]).double(); meanpair(f'{c} calls n{u}',r)
            if c!='。': continue
            for name,sel in [('first',mask),('later',~mask)]:
                meanpair(f'{name} n={int(sel.sum())} n{u}',r[sel])
            data[f'n{u} call gap']=r[:,0]-r[:,1]; data[f'n{u} act/cut gap']=(a[:,0]-a[:,1])/cut[j]
        for label in ('newline','tilde'):
            for law in ('raw','writer'):
                term='_'+law+'_'+label; q=col('stock'+term); z=col(f'off{u}'+term); sw=col(f'swap{u}'+term)
                meanpair(f'muted n{u} {label} {law}',z)
                loss=100*(q-z); lr=torch.logit(q)-torch.logit(z)
                tr=100*(q-sw)*torch.tensor([1.,-1.],dtype=D); t=tr.mean(); pooled=loss.mean()
                print(f'{law} {label} n{u}: intact−mute pooled {pooled:+.3f} pp, H {loss[:,0].mean():+.3f} L {loss[:,1].mean():+.3f}; geometric odds ratio {lr.mean().exp():.4f}; exchange {t:+.4f} pp; mean abs per recipient {tr.abs().mean():.4f} pp; |exchange| >=0.25 pp {int((tr.abs()>=.25).sum())}/{tr.numel()}')
                assert f'{t:+.6f}' in raw and f'{pooled:+.6f}' in raw
                if law=='raw': data[f'n{u} {label} exchange pp']=tr.mean(1)
    print('Exploratory random signs: 9999 additional draws, seed 151272001. Quantiles of ABSOLUTE means, no inferential p values.')
    g=torch.Generator().manual_seed(151272001); v=torch.stack(list(data.values()),1)
    summary=torch.zeros((32,len(data)),dtype=D).index_add_(0,bl,v)
    placebo=torch.randint(0,2,(n,),generator=torch.Generator().manual_seed(151272000)).double()*2-1
    for typ,tensor in [('pair',v),('block',summary)]:
        null=((torch.randint(0,2,(9999,len(tensor)),generator=g).double()*2-1)@tensor/n).abs()
        qq=null.quantile(torch.tensor([.95,.99],dtype=D),dim=0)
        for j,label in enumerate(data):
            print(typ,label,f'observed={v[:,j].mean():+.6f} original pair placebo={(v[:,j]*placebo).mean():+.6f} absQ95={qq[0,j]:.6f} absQ99={qq[1,j]:.6f}')

buf=io.StringIO()
with contextlib.redirect_stdout(buf):
    print('\nBEGIN D151 DESCRIPTIVE ADDENDUM | 2026-12-27 | after verdict, see POSTHOC.md | source: runs/20261225-burn-D02-repl.cut1')
    print('primary log sha256 before append',sha(out)); print('supplement.py sha256',sha('supplement.py'))
    standardize(); pairs()
    print('No registered deviations. Extra diagnostic only; not a new vote. D151 VERDICT: REFUTED 0/3')
    print('PREREG sha256',sha('PREREG.md')); print('weights sha256',sha(wt))
with out.open('a') as f: f.write(buf.getvalue())
print(buf.getvalue())
