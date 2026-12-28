"""Tabular margin/inference checks on the archived answers; no new outcomes or tests."""
from pathlib import Path as P
import csv,json,re,math,collections,statistics
out=P('output.txt').read_text();lines=out.splitlines()
rows=list(csv.DictReader(P('ledger.tsv').read_text().splitlines(),delimiter='\t'))
assert len(rows)==1600
for role in ('grade','guess'):
    counts=collections.Counter(); raw=collections.Counter(); ids=set()
    for j,root in enumerate(P(role+'.order').read_text().splitlines(),1):
        c=collections.Counter()
        for i in ['1','2']:
            for line in (P(root)/('answers'+i+'.txt')).read_text().splitlines():
                n,v,linecue=line.split(); assert (j,int(n)) not in ids
                ids.add((j,int(n)));c[v]+=1;raw[v]+=1
        part=next(line for line in lines if line.startswith(f'{role} {j}: '))
        assert str(sorted(c.items())) in part
    for h in '01':
        for a in ['stock','fork']:
            for d in 'UP':
                rr=[r for r in rows if r['arm']==a and r['H']==h and r['display']==d]
                assert len(rr)==200
                c=collections.Counter(r[role] for r in rr);counts+=c
                z=[c[v] for v in ('012' if role=='grade' else 'SF')];n=c['2' if role=='grade' else a[0].upper()]
                assert f'{a[0].upper()}{d}: {z} {n}/200' in out
    print(role,counts,raw,flush=True);assert counts==raw and len(ids)==len(rows)
    for i in '1234':
        for b in range(10):
            rrs=[x for x in rows if x[role+'_reader']==i and (int(x[role+'_id'])-1)//40==b];assert len(rrs)==40
            assert set(collections.Counter((x['arm'],x['display'],x['H']) for x in rrs).values())=={5}
    for h in '01':
        for q in range(50):
            rr=[r for r in rows if r['H']==h and int(r[role+'_q'])==q]
            assert len(rr)==16
            assert len(set((r['arm'],r['display'],r[role+'_reader']) for r in rr))==16
            assert len(set((r['seed'],r[role+'_reader']) for r in rr))==16
    errors=[r for r in rows if len(r[role+'_cue']) not in range(2,6) or r[role+'_cue'] not in r['visible']]
    assert f'exact witnesses {len(rows)-len(errors)}/1600 errors {len(errors)}' in out
    print(role,'all book and quartet margins and witnesses verified')
for h in '01':
    rr=[r for r in rows if r['H']==h];a=collections.Counter((r['arm'],r['display']) for r in rr if r['grade']=='2')
    print('top grades H',h,a)
    for status in ['stock','fork']:
        changed=[r for r in rr if r['arm']==status and r[status+'_change']=='1']; assert not len(changed)%2
        if not changed:assert h=='0';continue
        n=len(changed)//2; p,u=(len([r for r in changed if r['grade']=='2' and r['display']==d]) for d in 'PU');print(status,'changes from',u,'to',p,'of',n)
        assert f'{status} changed union {u}/{n} preserve {p}/{n}' in out
q=2332/5702
print('population q',q,'exact point',q*((2-3)-(21-25))/200*100,'exact raw',q*1+(1-q)*1.5)
print('MDI crosscheck',100*(statistics.NormalDist().inv_cdf(.975)+statistics.NormalDist().inv_cdf(.8))*q*math.sqrt(.32*(1+144/2332)/200))
print('PASS 2 independent response margins, IDs, grade cells, block and Latin constraints, witness checks')
