"""Mechanical receipt and pairing checks, different route: item/TSV and maximum matching by augmenting paths."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import Counter
import csv,json,math,re,hashlib
from statistics import mean
from fractions import Fraction as F

def table(name):return list(csv.DictReader(open(name,encoding='utf8'),delimiter='\t'))
def raw(d):
    lines=[]
    for p in sorted(Path(d).glob('answers*.txt')):lines.extend([l.split() for l in p.read_text().splitlines() if l.strip()])
    data={}
    for p in sorted(Path(d).glob('page*.txt')):
        for l in p.read_text().splitlines():
            s,text,*more=l.split('\t');a,b,c=lines[int(s)-1];assert a==s
            if d in ['fern','ash']:assert b==more[0] and len(b)==len(c)
            else:assert b==text[:2]
            assert text not in data;data[text]=c
    assert len(data)==len(lines);return data

def verify():
    items=table('items.tsv'); pairs=table('matches.tsv'); o=Path('primary.txt').read_text()
    refs={v['id']:v for v in items};r=raw('fern');b=raw('birch');s=raw('reed')
    opts={'玉':'Jade','月':'Moon','花':'Blossom','鈴':'Bell','燈':'Lamp','舟':'Boat','-':'None'}
    assert len(items)==len(refs)==len(r)==len(b)==len(s)
    for v in items:
        t=v['text'];g=v['g'];assert b[t]==v['chosen'] and v['grade']==s[t] and r[t]==v['codes']
        if g!='-':assert r[t][v['role_string'].index(g)]==v['role']
        assert (b[t]==opts[g])==bool(int(v['hit']))
    print('Rejoined via unique Chinese, not row indices',len(items),'hits incl controls/None',sum(int(v['hit']) for v in items))
    m=[a for a in items if a['arm']=='main']
    for g in ['ALL','玉','月','花']:
        vs=[v for v in m if g=='ALL' or v['g']==g]
        c=Counter(a['role'] for a in vs); roles=' '.join(str(c[k]) for k in 'NPAO')
        assert f'coverage {g} n {len(vs)} N P A O '+roles in o
        print(g,roles,'X兒',Counter(a['role'] for a in vs if a['g']+'兒' in a['text']))
    for kind in ['primary','tight','suffix-fixed','shape-fixed']:
        cal=.075 if kind=='tight' else .15
        keys=['g','h']+{'suffix-fixed':['suffix'],'shape-fixed':['l','r']}.get(kind,[])
        link={x['id']:[y['id'] for y in m if y['role']=='P' and all(x[k]==y[k] for k in keys) and abs(float(x['lp'])-float(y['lp']))<=cal] for x in m if x['role']=='N'}
        def augment(u,seen):
            for v in link[u]:
                if v not in seen:
                    seen.add(v)
                    if v not in matched or augment(matched[v],seen):matched[v]=u;return True
            return False
        matched={}
        for u in link:augment(u,set())
        select=[x for x in pairs if x['design']==kind];assert len(select)==len(matched)
        assert len(select)*2==len({x[k] for x in select for k in ['N','P']})
        for x in select:
            assert x['P'] in link[x['N']]
            for k in ['N','P']:
                v=refs[x[k]];assert v['role']==k and v['text']==x[k+'_text'] and v['chosen']==x[k+'_choice'] and v['ready']==x[k+'_ready']
        print(kind,'max matches verified',len(select))
        if kind=='primary':
            for g in ['POOLED','玉','月','花']:
                cut=[x for x in select if g=='POOLED' or x['g']==g]
                q=o.split('--- '+g+' pairs ')[1].split('---')[0]
                n=len(cut);assert int(q.split()[0])==n
                for k in ['N','P']:
                    rec=sum(int(refs[x[k]]['hit']) for x in cut);good=sum(int(x[k+'_ready']) for x in cut)
                    assert f'{k} target {rec}/{n}' in q and f'ready {good}/{n}' in q
                d=[abs(float(x['gap'])) for x in cut];print(g,'mean abs gap',format(mean(d),'.5f'),'max',format(max(d),'.5f'),'ready table',Counter(x['N_ready']+x['P_ready'] for x in cut))
                assert format(mean(d),'.5f') in q and format(max(d),'.5f') in q
    for file in ['dual-prep.txt','prep.txt']:
        a=Path(file).read_text()
        if file.startswith('dual'):
            rows=re.findall(r'clause \d eligible (\d+) selected (\d+)',a);eligible,taken=[sum(map(int,v)) for v in zip(*rows)];tot=Counter(x['arm'] for x in json.loads(Path('dual.json').read_text()))
            print(file,'cells',len(rows),'eligible',eligible,'selected',taken,'panel',tot)
            assert f'scored {eligible}' in a and taken==tot['dual']
        else:
            rows=re.findall(r'pool and scored .*? (\d+) (\d+)\n',a);eligible,taken=[sum(map(int,v)) for v in zip(*rows)];print(file,'eligible',eligible,'scored',taken)
            assert f'candidates {eligible}' in a and f'scored {taken}' in a
    print('All checks passed')
if __name__=='__main__':verify()
