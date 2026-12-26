"""Exploratory interpretation only, after D100's preregistered run.
No model calls. dpy explore.py appends one labelled block to output.txt.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from hashlib import sha256
from contextlib import redirect_stdout
from io import StringIO
import csv
import torch

torch.set_num_threads(1)
assert Path(__file__).resolve().parent==Path.cwd()
receipt=Path('output.txt')
old=receipt.read_text(encoding='utf8')
assert 'D100 REGISTERED VERDICT PARTIALLY SUPPORTED 2/3' in old
assert 'GATE hashes unchanged and numerical checks PASS' in old
assert 'POSTHOC split' not in old
assert sha256(Path('contrasts.tsv').read_bytes()).hexdigest() in old
sub='我你'; marks='∅不沒別也還又只真再'; n=512
D=torch.float64
# [background,subject,marker,next token of pair = 你,我]
y=torch.full((n,2,len(marks),2),float('nan'),dtype=D)
with open('contrasts.tsv',encoding='utf8') as f:
    for row in csv.DictReader(f,delimiter='\t'):
        if row['subject'] in sub:
            y[int(row['panel_row']),sub.index(row['subject']),marks.index(row['marker'])]=torch.tensor(
                [float(row['after愛_P你']),float(row['after愛_P我'])],dtype=D)
assert y.isfinite().all() and (y>0).all()
y=torch.cat((y,y[:,:,4:].mean(2,keepdim=True)),2)
mass=y.sum(3)
share=y[:,:,:,0]/mass

def gap(a):
    return a[:,0]-a[:,1]

def dec(j,k):
    # Exact symmetric product difference: Rj*Fj-Rk*Fk
    press=gap((mass[:,:,j]-mass[:,:,k])*(share[:,:,j]+share[:,:,k])*.5)
    choice=gap((share[:,:,j]-share[:,:,k])*(mass[:,:,j]+mass[:,:,k])*.5)
    actual=gap(y[:,:,j,0]-y[:,:,k,0])
    assert (actual-press-choice).abs().max()<1e-12
    return torch.stack((actual,press,choice,gap(share[:,:,j]-share[:,:,k])),1)

buf=StringIO()
with redirect_stdout(buf):
    print('\nPOSTHOC split | 2026-12-25 | exploratory only; no change to D100 registered verdict')
    print('Method: dpy explore.py from contrasts.tsv after analyze.py; sha256 explore.py',sha256(Path(__file__).read_bytes()).hexdigest())
    print('Prompt by prompt R=P(你)+P(我); F=P(你)/R. Means are unweighted over identical X. C averages distributions before division.')
    print('rows mean R(我 subject), R(你 subject), R(both), F(我 subject), F(你 subject), gap on F')
    for i,m in enumerate(marks+'C'):
        print(m,*[f'{float(x.mean()):.5f}' for x in (mass[:,0,i],mass[:,1,i],mass[:,:,i],share[:,0,i],share[:,1,i],gap(share[:,:,i]))])
    raw=dec(0,1); c=dec(-1,1); insertion=dec(0,-1)
    print('Identity for change in G, paired by prompt: ΔR * midpoint(F) + ΔF * midpoint(R); not a causal mediation estimate.')
    for name, data in [('bare minus 不',raw),('C minus 不',c),('bare minus C',insertion)]:
        print(name,'ΔG %.5f mass_term %.5f choice_term %.5f ΔgapF %.5f'%tuple(data.mean(0)),
              'ratio of mean mass term to mean ΔG %.2f%%'%(100*float(data[:,1].mean()/data[:,0].mean())))
    print('Sensitivity of G(不)-G(C) to omitting one control, others still equally weighted:')
    g=gap(y[:,:,:,0]).mean(0)
    for j in range(4,10):
        print('omit',marks[j],'%.5f'%(g[1]-(6*g[-1]-g[j])/5))
    print('Additional paired stratified 99% intervals, independent resampling seed 10026, 200000 draws; assess MC jitter of borderline endpoint, not a second sample.')
    x=torch.column_stack((-c[:,0],raw[:,0],raw[:,1],raw[:,2],raw[:,3],c[:,3]))
    res=[];gen=torch.Generator().manual_seed(10026)
    for batch in range(200):
        ids=torch.randint(n//2,(1000,n),generator=gen)
        ids[:,n//2:]+=n//2
        wt=torch.zeros((1000,n),dtype=D)
        wt.scatter_add_(1,ids,torch.ones_like(wt))
        res.append(wt@x/n)
    bs=torch.cat(res,0)
    vals=torch.cat((bs,(bs[:,2]/bs[:,1]).unsqueeze(1)),1)
    q=torch.quantile(vals,torch.tensor([.005,.995],dtype=D),dim=0)
    for i,label in enumerate(['G(不)-G(C)','G(bare)-G(不)','mass_term','choice_term','ΔgapF(bare minus 不)','ΔgapF(C minus 不)','mass fraction']):
        print(label,'[%.6f, %.6f]'%tuple(q[:,i]))
    print('GATE posthoc decomposition identity PASS | no model or weight edits; end exploratory block')
with receipt.open('a',encoding='utf8') as log:
    log.write(buf.getvalue())
print('done: posthoc block appended')
