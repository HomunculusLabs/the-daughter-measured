"""D139 post hoc: is the relative interaction an absolute increase? See POSTHOC.md."""
import sys
sys.dont_write_bytecode=True
import csv,json,io,re,hashlib
from pathlib import Path
import analyze as a
from analyze import torch,sha,gate,say,K,OD
MARK='--- D139 post hoc, 2026-12-27 | absolute vs relative ---'

@torch.inference_mode()
def run():
    path=Path('output.txt')
    base=path.read_text().split(MARK)[0]
    digest=hashlib.sha256(base.encode()).hexdigest()
    assert digest=='55496dfb8fa6a7f130b966aab5092aa66d6fc702d1d00013ab3ef9767f8de787'
    assert sha('pages.tsv') in base and sha('analyze.py') in base
    a.LOG=io.StringIO()
    say(MARK)
    say('original output',digest,'split.py',sha('split.py'),'POSTHOC.md',sha('POSTHOC.md'))
    say('weights start',sha(a.WPATH)); assert sha(a.WPATH)==a.PIN
    m=a.load(threads=1)
    with open('pages.tsv',encoding='utf-8') as f:
        prim=[json.loads(r['history_json']) for r in csv.DictReader(f,delimiter='\t') if r['panel']=='primary']
    assert len(prim)==128
    ci=a.Intervals(len(prim))
    pred=[]
    for p in prim:
        s=[p+arm+x+'。我的' for x in a.X[:K+1] for arm in a.A[:2]]
        cond=a.predict(m,s,True)[-1]
        pred.append(cond.reshape(K+1,2,4,len(a.Y)))
    pred=torch.stack(pred)
    for j,mode in enumerate(a.MODES[:2]):
        block=base.split('==== primary '+mode+' ====')[1].split('====')[0]
        for arm,tag in enumerate('UM'):
            say('Primary',mode,tag,'AFTER 我的: compare 年年 to ordinary X')
            q=pred[:,:,arm,j,:]
            name=q[:,K,K]; name0=q[:,:K,K]
            den=q[:,K,:K]; den0=q[:,:K,:K][:,OD]
            say(f'  arithmetic P(名字): 年年 {name.exp().mean()*100:.5f}% ordinary {name0.exp().mean()*100:.5f}%')
            num=name-name0.mean(1)
            de=den.mean(1)-den0.mean(1)
            ci('absolute 名字 ratio',num)
            ci('ordinary Y ratio',de)
            i=ci('relative residual',num-de)
            assert '  '+tag+f' interaction I: {i[0]:.5f}×' in block
            alt=den.exp().mean(1).log()-den0.exp().mean(1).log()
            ci('sensitivity: arithmetic ordinary Y ratio',alt)
            ci('sensitivity: relative residual',name-name0.exp().mean(1).log()-alt)
    say('weights end',sha(a.WPATH))
    gate('absolute splits reproduce all sampler interactions; weights unchanged',sha(a.WPATH)==a.PIN and '_scores' not in vars(m))
    say('D139 POSTHOC COMPLETE | ALL INTEGRITY GATES PASS')
    print(a.LOG.getvalue(),end='')
    if path.read_text()==base:
        with open(path,'a',encoding='utf-8') as f: f.write(a.LOG.getvalue())
    else:
        assert path.read_text()==base+a.LOG.getvalue()

if __name__=='__main__': run()
