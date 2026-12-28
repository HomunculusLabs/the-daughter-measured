"""Run stock.py with dpy before this file; audit on literal, untruncated generated pages."""
import sys
sys.dont_write_bytecode=True
from rescore import evaluate,src,digest,weights,expected,ROOT,Path,panels,raw_source
import torch as th
from collections import Counter,defaultdict
import math,hashlib,json,re,contextlib,os
from datetime import datetime

out=(src/'output.txt').read_text(encoding='utf8')
lines=out.splitlines()
assert Path.cwd()==Path(__file__).resolve().parent and Path.cwd().name=='20261227-burn-D124-v'

def documents():
    print('D124-v audit',datetime.now().astimezone().isoformat())
    files={f.name:digest(f) for f in sorted(src.iterdir()) if f.is_file()}
    for name,h in files.items():print('Source',name,h)
    for f in ['PREREG.md','analyze.py','trace.tsv','poem.txt']:assert files[f] in out
    assert files['PREREG.md']=='f0dc306d41679bdc67de11b568ab982984618c37459861f431c3ba351c72df3c'
    assert files['output.txt']=='d99c79e8c4d8be085c9ce34a660d73dcb9e0ce65e249c6149e87b9a6a9edabec'
    assert out.count(files['PREREG.md'])==2 and out.count(expected)==2
    assert digest(Path(ROOT)/'daughter.py') in out and digest(raw_source/'output.txt') in out
    print('Stock source',digest(Path(ROOT)/'daughter.py'),'D76 output',digest(raw_source/'output.txt'))
    assert files['poem.txt']==digest('poem.txt') and files['poem.txt'] in lines[344]
    print('Stock seed 20261227 poem.txt matches byte-for-byte',files['poem.txt'])
    assert digest('stock.jsonl')=='74ee42c7b551fabbed90f590d5b22412bd9f2150402de4d1db88c55f94ac41cc'
    print('stock.py then analyze.py; verifier PREREG',digest('PREREG.md'))
    assert digest('PREREG.md')=='8d1d861d2cc75698d409fb10d551632370b73a76daeed6c746b0a3019f53ebbd'
    reg=(src/'PREREG.md').read_bytes(); prefix=reg.split(b'### 2026-12-27')[0].rstrip()+b'\n'
    initial=hashlib.sha256(prefix).hexdigest()
    print('Registration pre-repair text with final newline',initial,'matches stated original',initial in lines[9])
    for f in ['PREREG.md','analyze.py','output.txt','trace.tsv','brief.md']:
        print('mtime',f,datetime.fromtimestamp((src/f).stat().st_mtime).astimezone().isoformat())
    print('Source threshold rules in PREREG: main > +0.010 and specificity > 0; equivalence ±0.010; both concentrations > +0.005 (0.5000 pp); n>=256.')
    assert 'PASS stock, arithmetic, design and digest gates.' in lines[-1]
    assert (src/'index_line.txt').read_text().count('\n')<=1
    brief=(src/'brief.md').read_text();index=(src/'index_line.txt').read_text()
    assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D124')
    assert all(h in brief for h in ('## Verified','## What it means','## Open questions')) and len(index.splitlines())==1
    follow=json.loads((src/'followups.json').read_text())
    assert isinstance(follow,list) and len(follow)<=2
    for item in follow:
        assert set(item)=={'title','goal'} and all(isinstance(v,str) and v for v in item.values())
        print('Follow-up:',item['title'])
    print('Follow-ups',len(follow),'valid; index single line, brief sections and runner tag present.')
    return files

def summarize(chosen,inputs,results):
    d={}
    for q,name in enumerate(panels):
        pair=[r for i,r in enumerate(results) if (i//2)%3==q]
        d[name]={key:th.tensor([r[key] for r in pair]).reshape(len(chosen),2) for key in pair[0].keys()}
    a=d['main']; single=a['dg'];n=single.size(0)
    values={p+'.'+key:block.mean(1) for p in panels for key,block in d[p].items() if key!='g_original'}
    for key in ('dg','dH','HL','dL','dC','minus_dV','abs_dg'):
        values['net.'+key]=values['main.'+key]-values['sham.'+key]
    values.update({'main.dg_minus_fit':values['main.dg']-values['main.dfit'],
                   'main.abs_balanced_dg':values['main.dg'].abs(),
                   'main.opp_signs':(single.sign().diff(dim=1).abs()==2).double().flatten()})
    picks=th.randint(n,(4000,n),generator=th.Generator().manual_seed(1242767))
    # Counts via independent binning; directly index the sample for the critical endpoints as a crosscheck.
    mult=th.bincount((picks+th.arange(4000)[:,None]*n).flatten(),minlength=4000*n).reshape(4000,n).double()
    assert th.all(mult.sum(1)==n)
    names=list(values);m=th.stack(list(values.values()),1);avg=m.mean(0)
    boot=(mult/n)@m
    for name in ('main.dg','main.dH','main.HL','net.dg'):
        assert (values[name][picks].mean(1)-boot[:,names.index(name)]).abs().max()<1e-14
    # Linear percentile interpolation via sorting, not the worker's torch.quantile.
    b=boot.sort(dim=0).values
    def pct(q):
        z=(len(b)-1)*q; k=int(z);return b[k]+(z-k)*(b[k+1]-b[k])
    stats={name:(x,lo,hi) for name,x,lo,hi in zip(names,avg.tolist(),pct(.025).tolist(),pct(.975).tolist())}
    print('Bootstrap: winner average per prefix, paired by seed, 95% percentile 4000 resamples, seed 1242767')
    checked=Counter()
    for no,line in enumerate(lines,1):
        if not re.match(r'^(?:main|sham|observed|net)\.',line):continue
        name=line.split()[0];x,lo,hi=stats[name];pp=line.endswith(' pp')
        est=(f'{100*x:+.4f} [{100*lo:+.4f}, {100*hi:+.4f}] pp' if pp else f'{x:+.7f} [{lo:+.7f}, {hi:+.7f}]')
        assert line.split(None,1)[1]==est,(no,name,line,est)
        checked[name,pp]+=1
        print(f'L{no} {name} {est}')
    assert {k for k,p in checked if not p}==set(stats) and max(checked.values())==1
    print('All reproduced: raw statistic rows',len(stats),'pp rows',len(checked)-len(stats),'total',len(checked),'point/endpoint comparisons',3*len(checked))
    sd=values['main.dg'].std().item()
    print('Planning n',n,'assumed SD 0.05 MDE',f'{2.8*.05/math.sqrt(n):.5f}','2-sided 5%, power 80%; balanced SD',f'{sd:.7f}','MDE',f'{2.8*sd/math.sqrt(n):.7f}')
    assert f'{2.8*.05/math.sqrt(n):.5f}' in lines[327] and f'{sd:.7f}' in lines[327] and f'{2.8*sd/math.sqrt(n):.7f}' in lines[327]
    print('Sensitivity: main H balanced SD',f"{values['main.dH'].std():.7f}",'normal MDE',f"{2.8*values['main.dH'].std()/math.sqrt(n):.7f}")
    print('Diagnostic: absolute within-template winner-specific component vs balanced component, pp',f'{single.diff(dim=1).abs().mean()*50:.7f}',f'{single.mean(1).abs().mean()*100:.7f}')
    print('Probability of latest follower up on single swaps',int((a['drecentP']>0).sum()),'out of',single.numel(),'balanced up',int((values['main.drecentP']>0).sum()),'out of',n)
    sing=f'Single swaps: {single.numel()} up {int((single>0).sum())} exact ties {int((single==0).sum())} over 0.010 absolute {int((single.abs()>.01).sum())}'
    print(sing);assert sing in out
    g=a['g_original'][:,0]; nat=th.tensor([e[1][e[2][0]]==e[1][e[2][1]] for e in chosen])
    for truth in (True,False):
        f=nat==truth
        group=('original agree' if truth else 'original varied')+f" n={int(f.sum())} g={g[f].mean():.7f} main dg={values['main.dg'][f].mean():+.7f} observed dg={values['observed.dg'][f].mean():+.7f} observed dH={values['observed.dH'][f].mean():+.7f}"
        print(group);assert group in out
    gap=f'original between-group g gap {g[nat].mean()-g[~nat].mean():+.7f}'
    print(gap);assert gap in out
    for label,z in [('single dg',single),('balanced dg',values['main.dg']),('balanced dH',values['main.dH'])]:
        quant='descriptive quantiles 05/50/95 '+label+' '+' '.join(f'{u:+.7f}' for u in th.quantile(z,th.tensor([.05,.5,.95])))
        print(quant);assert quant in out
    gate=stats['main.dg']; H=stats['main.dH'];HL=stats['main.HL']
    assert n>=256 and -.010<gate[1]<gate[2]<0<.010 and stats['net.dg'][2]<0
    assert 0<H[1]<H[2]<.005 and 0<HL[1]<HL[2]<.005
    assert stats['main.T_abs_minus_S_abs'][1]>0
    print('Registered gate opening REFUTED; mean equivalent, small negative. Concentration size REFUTED, positive for full and label. Target has larger mean absolute C patch.')
    print('First eligible prefix',chosen[0][0],json.dumps(chosen[0][1],ensure_ascii=False))
    for i,x in enumerate(inputs[0]['main']):
        role='av'[i%2]; ex='main '+role+' '+json.dumps(x,ensure_ascii=False)+' '+' '.join(f"{k}={a[k+'_'+role][0,i//2]:.7f}" for k in ('g','H','C','V'))
        assert ex in out;print(ex)

def match_text():
    # Explicit crosswalk to semantic endpoint lines, including first worked example, percentages, and counts.
    anchors={2:[1],4:[1],10:[340,342,341,344,343],12:[7,8,14,44],14:[282,283,284,285,287,289,337],
             15:[302,303,304,338,316,313,312],16:[18,85,306,307,305,308],20:[60,54,61],
             26:[291,97,101],27:[292,106,110],29:[298,102,111,119,120],33:[299,300],35:[319,322,324,325],
             37:[6],39:[17,29]}
    regex=r'D\d+|[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?'
    print('Numeral crosswalk (token count includes D-ids and runner tag digits); line numbers refer to original output.txt')
    for f in ('brief.md','index_line.txt','followups.json'):
        total=0
        for line_no,b in enumerate((src/f).read_text().splitlines(),1):
            tokens=re.findall(regex,b)
            if not tokens: continue
            if f=='brief.md':span=anchors[line_no]
            elif f=='index_line.txt':span=[1,8,284,285,304,338,305,292,291]
            else:span=[1,6]
            block='\n'.join(lines[q-1] for q in span)
            for t in tokens:
                assert t in out and (t in block or t in ('D124','D76','1')),(t,b,span)
            total+=len(tokens)
            print(f'{f}:{line_no} ->',','.join(str(q) for q in span),':',' '.join(tokens))
        print(f,'tokens',total,'missing 0')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8',buffering=1) as fp,contextlib.redirect_stdout(fp):
        files=documents()
        chosen,inputs,results=evaluate()
        summarize(chosen,inputs,results)
        match_text()
        print('Verifier weights end',digest(weights),'PREREG',digest('PREREG.md'))
        assert digest(weights)==expected and digest('PREREG.md')=='8d1d861d2cc75698d409fb10d551632370b73a76daeed6c746b0a3019f53ebbd'
        assert files=={f.name:digest(f) for f in sorted(src.iterdir()) if f.is_file()}
        print('All source artifacts unchanged; D124-v numerical and design audit passed.')
    print('D124-v checks completed; read output.txt')
