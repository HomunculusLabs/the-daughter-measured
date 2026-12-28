"""Mechanical audit. Run via dpy verify.py only after analyze.py has exited.
Checks archived replay, saved labels and sufficient statistics, sampled stock calculations,
and literal presence of numeric claims. No interaction with other runs beyond D39 input.
"""
import sys
sys.dont_write_bytecode=True
import csv,gzip,hashlib,re
from pathlib import Path
from collections import Counter
from math import isclose
import torch
sys.path.insert(0,str(Path.cwd().parents[1]/'tools'))
from common import load, WDIR, Daughter

out=Path('output.txt').read_text()
checks=Counter()
def ck(cat,truth,*context):
    if not bool(truth): raise AssertionError((cat,context))
    checks[cat]+=1

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def text(path):
    return [line.replace('⏎','\n').replace('␣',' ') for line in gzip.decompress(Path(path).read_bytes()).decode().splitlines()]

def literal():
    # Keep the compound labels, and check the numerical parts too.
    for name in ['brief.md','index_line.txt']:
        s=Path(name).read_text()
        nums=re.findall(r'[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?',s)
        for v in nums: ck('reported numbers',v in out,name,v)
        print(name,len(nums),'numeric mentions found in output.txt')
    ck('one line',len(Path('index_line.txt').read_text().splitlines())==1)
    for t in ['tags: [daughter-eim1, brief, runner-astra]','## Verified','## What it means','## Open questions']:
        ck('sections', t in Path('brief.md').read_text(),t)

def identity():
    for path in ['PREREG.md','analyze.py',Path(WDIR)/'model.safetensors']:
        x=digest(path); ck('start/end sha',out.count(x)>=2,path)
        print('sha256',path.name if isinstance(path,Path) else path,x)

@torch.inference_mode()
def checks_on_data():
    identity()
    stock=load(threads=1)
    alternatives=[]
    for parts in [('descriptors',),('bias',),('input.word','output.word'),('input.word','output.word','avg')]:
        altered={k:val.clone() for k,val in stock.W.items()}
        if 'avg' not in parts:
            for key in parts: altered[key].fill_(0)
        else:
            for group in ('~。\n？！','， ','裏裡'):
                for key in parts[:2]:
                    cols=stock.encode(group)
                    for i in cols: altered[key][:,i]=sum(stock.W[key][:,j] for j in cols)/len(cols)
        alternatives.append(Daughter(altered,{'config':stock.c,'vocab':stock.vocab}))
    for tag,first,count in [('anchor',3900001,2000),('fresh',73952001,4096),('cold',73952001,4096)]:
        if tag!='anchor' and 'PHASE 1 ANCHOR PASS' not in out: break
        if tag=='cold' and 'coldE %' not in out: break
        raw=torch.load(tag+'-steps.pt',map_location='cpu',weights_only=True)
        poems=text(tag+'-stock.txt.gz')
        t=torch.tensor([stock.encode(p) for p in poems])
        ck('token archive',t.shape==(count,81) and torch.equal(t,raw['tokens'].long()),tag)
        without=None if tag=='cold' else text(tag+'-noC.txt.gz')
        if tag=='anchor':
            for label,body in [('intact',poems),('census',without)]:
                ck('archived text equality',text('../20261224-wave5-D39/corpus-'+label+'.txt.gz')==body,label)
        loss=raw['hurt_DCS']; y=t[:,1:]
        top,order=torch.topk(loss,2)
        labels=order[:,:,0].clone()
        labels[(top[:,:,0]-top[:,:,1])<=1e-9]=4
        labels[top[:,:,0]<=0]=3
        ck('labels',torch.equal(labels,raw['labels'].long()),tag)
        ck('finite',torch.isfinite(loss).all() and torch.isfinite(raw['avg_cost']).all(),tag)
        with open(tag+'-poems.tsv') as f: rows=list(csv.DictReader(f,delimiter='\t'))
        ck('seeds',[int(r['seed']) for r in rows]==list(range(first,first+count)),tag)
        def agree(name,v):
            extracted=torch.tensor([float(r[name]) for r in rows],dtype=torch.float64)
            ck('poem column',torch.allclose(extracted,v.double(),rtol=0,atol=1e-10),tag,name)
        for k,code in enumerate(('D','C','S','none','tie')): agree(code,(labels==k).sum(1))
        for k,code in enumerate('DCS'): agree('hurt_'+code,loss[:,:,k].sum(1))
        last=torch.zeros(count,dtype=torch.long); place=torch.zeros_like(y)
        for j in range(80):
            last=(last+1)*(t[:,j]!=stock.id['~'])
            place[:,j]=last+1
        special=(y==stock.id['愛'])|(y==stock.id['你'])
        signs=torch.isin(y,torch.tensor(stock.encode('~\n 。？！ ，')))
        for name,mask in [('open',place==1),('late',place>=6),('love',special),('other',~special),('tilde',y==0),('nl',y==stock.id['\n']),('sign',signs),('word',~signs)]:
            agree(name,mask.sum(1)); agree(name+'_S',(mask & (labels==2)).sum(1)); agree(name+'_D',(mask&(labels==0)).sum(1))
        agree('tilde_avg',(raw['avg_cost']*(y==0)).sum(1))
        agree('aini',torch.tensor([p.count('愛你') for p in poems]))
        if without is not None: agree('aini_Coff',torch.tensor([p.count('愛你') for p in without]))
        # Use another block, not the first seeds used by analyze.py. Stat checks against
        # stock forward include every candidate for 64 poems, not just realized tokens.
        idx=slice(128,192); ids=t[idx,:-1]; target=y[idx]
        main=stock.forward(ids)
        diff=torch.stack([main-m.forward(ids) for m in alternatives[:3]],-1)
        actual=diff.gather(2,target[...,None,None].expand(-1,-1,1,3)).squeeze(2)
        err=(loss[idx]-actual).abs().max().item()
        ck('stock scores',err<1e-9,tag,err)
        avg=(main-alternatives[-1].forward(ids)).gather(2,target.unsqueeze(-1)).squeeze(2)
        ck('stock averaged scores',torch.allclose(avg,raw['avg_cost'][idx],rtol=0,atol=1e-9))
        mx,ix=diff.max(-1)
        ix[(mx[...,None]-diff<=1e-9).sum(-1)>1]=4; ix[mx<=0]=3
        main[...,1]=-torch.inf
        def small(name,vals):
            data=torch.tensor([float(r[name]) for r in rows[idx]],dtype=torch.double)
            ck('stock all-candidate check',torch.allclose(data,vals.double(),atol=1e-9,rtol=0),tag,name)
        small('argmaxD',(ix.gather(-1,main.argmax(-1,keepdim=True))==0).sum((1,2)))
        if tag!='anchor':
            rotated=torch.cat([target[-1:],target[:-1]],dim=0)
            shifted=ix.gather(-1,rotated.unsqueeze(-1)).squeeze(-1)
            for k,code in enumerate(('D','C','S','none','tie')): small('shift'+code,(shifted==k).sum(1))
            small('shift_hurt',diff[:,:,:,0].gather(-1,rotated.unsqueeze(-1)).sum((1,2)))
            for key,temp in [('E85',.85),('E50',.50)]:
                weights=main.exp().pow(1/temp)
                small(key,((weights*(ix==0)).sum(-1)/weights.sum(-1)).sum(-1))
        print(tag,'exact emitted partition counts',[(labels==k).sum().item() for k in range(5)],'stock max |Δhurt|',err)
        for k,name in enumerate(('D','C','S','none','tie')):
            a=int((labels==k).sum()); ck('output counts',f'\n{name} {a} {100*a/labels.numel():.6f}%' in out,name)
        ck('generation',stock.generate('~',80,temperature=.50 if tag=='cold' else .85,seed=first+count-1)==poems[-1])
        if without is not None: ck('generation',alternatives[1].generate('~',80,temperature=.85,seed=first+count-1)==without[-1])
    ck('poem',stock.generate('~',80,temperature=.85,seed=20261225)+'\n'==Path('poem.txt').read_text())
    ck('post verification SHA',digest(Path(WDIR)/'model.safetensors') in out)

if __name__=='__main__':
    # Run under dpy, likewise for literal-only mode.
    if '--literal-only' not in sys.argv: checks_on_data()
    if '--data-only' not in sys.argv: literal()
    result='Mechanical checks PASS: '+str(sum(checks.values()))+'\n'+str(dict(checks))+'\n'
    print(result)
    if not sys.argv[1:]: Path('verify.txt').write_text(result)
