"""Post-registration engineering gates and wording checks. Run with dpy after review.py."""
import sys
sys.dont_write_bytecode=True
import gzip,contextlib,io,itertools
from checks import *
from replay import m,t,idx,prefix,tail,show,sampled,tv

print('SUPPLEMENT verifier only 2026-12-25',sha('SUPPLEMENT.md'))
assert 'D98-v independent computations COMPLETE' in Path('output.txt').read_text()
src=rows('S'); earlier=[]; pure=set()
for row in src:
    text=row['prefix']+'。'
    for w,d,j,*_ in lines(text):
        if d=='。' and ('你' in w or '妳' in w) and '我' not in w and ban.isdisjoint(w):
            if j!=row['position']:earlier.append(row['seed'])
            break
    else: raise ValueError(row['seed'])
    if not ('？' in text or not ban.isdisjoint(text)):pure.add(row['seed'])
print('Among sampled S, earlier first addressed statement if spaces allowed:',len(earlier),'of',len(src),earlier)
print('S without any earlier ？ or 嗎呢誰何怎麼哪 on the whole page:',len(pure))
print('Reproducing original gate only (read-only import, no original experiment or author writes)')
for key in ['natural.py','circuit.py']:assert sha(orig/key) in log
sys.path.insert(0,str(orig));import circuit
assert Path(circuit.__file__)==orig/'circuit.py'
with gzip.open(archive,'rt') as f: poems=list(map(json.loads,itertools.islice(f,122)))
r=io.StringIO()
with contextlib.redirect_stdout(r):circuit.Tail(m).check(poems)
print(r.getvalue(),end='');assert r.getvalue() in log
print('Original cached-vs-stock gate matched verbatim',flush=True)
# Use independent verifier reader for the unrelated signs, on each context.
for cohort in ['U','S']:
    samples=rows(cohort); out=[]; signs='？！\n~，'
    for pos,bypos in itertools.groupby(samples,lambda r:r['position']):
        ls=list(bypos)
        for j in range(0,len(ls),64):
            b=ls[j:j+64];bank=prefix(t.tensor([m.encode(d['prefix']) for d in b]));runs=[]
            for s in ['？。！。','\n。~。','，。？。']:
                toks=t.tensor(m.encode(s))[None,:,None].expand(len(b),-1,-1)
                p,w=tail(bank,toks);pat=tail(bank,toks,'L0H1',w)[0]
                mov=tv(sampled(p),sampled(pat)).reshape(len(b),2,2).mean(-1)
                runs.append(mov)
            block=t.cat(runs,dim=1);assert (block[:,0]-block[:,5]).abs().max().item()<1.e-12
            out.append(block[:,:5])
    full=t.cat(out,0);assert len(full)==len(samples)
    if cohort=='U':
        assert 'U swap L0H1    movement='+show(full[:,0]) in log
        assert 'U！vs。 swap L0H1    movement='+show(full[:,1]) in log
    for label,x in [(cohort,full)]+([('S neither mark nor interrogative word on page',full[[i for i,r in enumerate(samples) if r['seed'] in pure]])] if cohort=='S' else []):
        for j,ch in enumerate(signs):
            print('verifier exploratory',label,len(x),repr(ch),'vs 。 L0H1 movement',show(x[:,j]),'difference from ？',show(x[:,j]-x[:,0]))
    tick(cohort,'stress checks')
gate('SUPPLEMENT END');print('SUPPLEMENT PASS: gates and measurements complete')
