"""D103 | Post-hoc arithmetic of the reversal. Run via dpy explain.py AFTER dpy analyze.py.
See POSTHOC.md. No new draws or tuning. Appends only after all computations succeed.
"""
import sys
sys.dont_write_bytecode=True
import csv, io, json
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
import analyze as a
from analyze import t,s,B,P,T,F,FIRST,sha


def direct(y, order, k):
    x = y[order]
    x = x - x.mean(0,keepdim=True)
    gram = x @ x.T
    energy = gram.trace()
    e = gram.diagonal()[:k].sum()/energy
    sq = (gram/energy).square()
    dd = sq[:k,:k].sum()
    do = sq[:k,k:].sum()+sq[k:,:k].sum()
    oo = sq[k:,k:].sum()
    q = sq.sum()
    a.check_error('group identity',q-dd-do-oo)
    weight = 2*e*(1-e)
    return dict(Q=q,PR=1/q,DD=dd,DO=do,OO=oo,eD=e,weight=weight,cos2=do/weight)


def run(prior):
    print('\nEXPLORATORY EXTENSION | patch accounting | 2026-12-27 | see POSTHOC.md. No change to registered verdict.')
    print(datetime.now().astimezone().isoformat(),'primary output.txt sha256',sha('output.txt'))
    for fn in ('POSTHOC.md','explain.py'): print(fn,'sha256',sha(fn))
    for fn in ('blocks.tsv','analyze.py','sample.py','PREREG.md','fresh.jsonl'):
        assert sha(fn) in prior
    s.check('EXPLORATORY START')
    m = s.model()
    with open('blocks.tsv',encoding='utf8') as inp:
        log = list(csv.DictReader(inp,delimiter='\t'))
    text = [json.loads(row) for row in Path('fresh.jsonl').read_text(encoding='utf8').splitlines()]
    assert len(log)==B and [row['seed'] for row in text]==list(range(FIRST,FIRST+B*P))
    seqs = t.tensor([s.parse(m,row['text']) for row in text]).view(B,P,T)
    rows = []
    for page,old in zip(seqs,log):
        nat,hist = a.states(m,page)
        n = a.flat(nat[-1])
        D = page.flatten()==m.id['。']
        order = t.cat((t.where(D)[0],t.where(~D)[0]))
        k = int(D.sum())
        assert k==int(old['stops'])
        trials = []
        for shift in range(1,P):
            arm,_ = a.states(m,page,hist,(t.arange(P)+shift)%P)
            borrowed = a.flat(arm[-1])
            patch = borrowed.clone()
            patch[D] = n[D]
            raw = direct(borrowed,order,k)
            fixed = direct(patch,order,k)
            vals = {'M_'+key:float(v) for key,v in raw.items()}
            vals.update({'P_'+key:float(v) for key,v in fixed.items()})
            w,v = raw['weight'],fixed['weight']
            x,y = raw['cos2'],fixed['cos2']
            vals['weightPart'] = float((v-w)*(x+y)/2)
            vals['cosinePart'] = float((y-x)*(w+v)/2)
            a.check_error('mixed factor identity',fixed['DO']-raw['DO']-vals['weightPart']-vals['cosinePart'])
            trials.append(vals)
        row = {key:sum(sample[key] for sample in trials)/len(trials) for key in trials[0]}
        for key in ('PR','Q','DD','DO','OO','eD'):
            a.check_error('M direct vs ledger',row['M_'+key]-float(old['post_M_'+key]))
        a.check_error('P direct vs ledger',row['P_PR']-float(old['post_dotBoth']))
        rows.append(row)
    with open('patch_terms.tsv','w',encoding='utf8') as out:
        write = csv.DictWriter(out,fieldnames=['first_seed']+list(rows[0]),delimiter='\t',lineterminator='\n')
        write.writeheader()
        for record,src in zip(rows,log): write.writerow(dict(first_seed=src['first_seed'],**record))
    bs = a.Bootstrap(rows)
    print('Direct centered Gram calculation. M = mismatched, P = natural stop patch on M. Post-RMS, 95% whole-block intervals.')
    print('Mixed component DO = weight (twice product of group energy shares) × cos2 (energy-weighted squared cosine); split product change symmetrically.')
    for key in ('PR','Q','DD','DO','OO','eD','weight','cos2'):
        x,y = bs['M_'+key],bs['P_'+key]
        print(f'{key:9} M {x.mean():.9f} P {y.mean():.9f} P-M {a.fmt(bs.stat(y-x),9)}')
    for key in ('weightPart','cosinePart'): bs.report(key+' of P-M DO',bs[key],digits=9)
    for k,v in a.errors.items(): print('max error',k,f'{v:.4e}')
    print('patch_terms.tsv sha256',sha('patch_terms.tsv'))
    s.check('EXPLORATORY END')
    print('EXPLORATORY check PASS; registered result unchanged.')

if __name__=='__main__':
    existing = Path('output.txt').read_text(encoding='utf8')
    assert 'all gates PASS' in existing and 'EXPLORATORY EXTENSION' not in existing
    buf = io.StringIO()
    with t.no_grad(),redirect_stdout(buf): run(existing)
    assert Path('output.txt').read_text(encoding='utf8')==existing
    with open('output.txt','a',encoding='utf8') as out: out.write(buf.getvalue())
    print(buf.getvalue(),end='')
