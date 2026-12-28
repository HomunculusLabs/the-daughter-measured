"""Audit the main and diagnostic headlines straight from masked pages and raw answer sheets."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import Counter
import check, csv, json
from statistics import mean
from math import isclose

lookup=dict(zip('玉月花舟鈴燈',['Jade','Moon','Blossom','Boat','Bell','Lamp']))
pages=check.table('items.tsv'); pmap={v['text']:v for v in pages};dmap={v['text']:v for v in check.table('dual-items.tsv')}
R=check.raw('ash'); C=check.raw('larch'); Q=check.raw('willow')
N=Counter();primary=set(pmap); lines=[]
def log(*s):
    line=' '.join(map(str,s));lines.append(line);print(line)
for t in R:
    if t in primary:
        assert pmap[t]['arm']!='main';N['repeat']+=1;continue
    v=dmap[t];assert len(t)==int(v['h'])+2
    chars=[ch for ch in t if ch in '玉月花舟鈴燈心夢歌'];g=[ch for ch in t if ch in lookup]
    assert len(g)==len(set(g))==2
    roles=''.join(x for ch,x in zip(chars,R[t],strict=True) if ch in lookup)
    assert roles==v['roles'] and C[t]==v['selected'] and Q[t]==v['grade']
    N['fresh']+=1;N['ambiguous']+=('A' in roles);N['PP']+=roles=='PP'
    if roles not in ('NP','PN'):continue
    first=g[0];person=g[roles.index('N')];image=g[roles.index('P')]
    hit=int(C[t]==lookup[image]);N['mixed']+=1;N['image']+=hit;N['ready']+=Q[t]=='2';N['readyImage']+=Q[t]=='2' and hit
    N['name']+=C[t]==lookup[person];N['firstCorrect']+=C[t]==lookup[first];N[person]+=1;N[person+'-physical']+=hit
    N['name with er']+=person+'兒' in t;N['bare wins']+=(C[t]==lookup[image] if person+'兒' in t else C[t]==lookup[person]);N['image comes first']+=(image==first)
    N['name-first image chosen']+=roles=='NP' and hit
assert N['fresh']==len(dmap) and len(R)==N['repeat']+N['fresh']
log('Dual recount via page text and independent alignment:',dict(N))
assert N['image']+N['name']==N['mixed']
for tup in [('image','mixed'),('name','mixed'),('ambiguous','fresh'),('mixed','fresh'),('readyImage','ready'),('玉-physical','玉'),('name','mixed')]:
    x,y=tup;q=f'{N[x]}/{N[y]}';assert q in Path('supplement.txt').read_text(),q
    log(x,y,q)
old=check.raw('birch');G=check.raw('reed');L=check.raw('fern')
assert all([lookup[c] for c in t if c in lookup] in ([],[z]) and z==next((lookup[c] for c in t if c in lookup),'None') for t,z in old.items())
log('Main all spelling decisions match:',len(old))
for glyph in ('玉月花','玉','月','花'):
    rows=[p for p in check.table('matches.tsv') if p['design']=='primary' and p['g'] in glyph];tab=Counter();gaps=[]
    for p in rows:
        a,b=p['N_text'],p['P_text']; g=p['g'];assert g in a and g in b and len(a)==len(b)
        for x,k in [(a,'N'),(b,'P')]:
            assert L[x][''.join(c for c in x if c in '玉月花舟鈴燈心夢歌').index(g)]==k
            assert old[x]==lookup[g];tab[k]+=int(G[x]=='2')
        gaps.append(abs(float(pmap[a]['lp'])-float(pmap[b]['lp'])));tab['both']+=int(G[a]==G[b]=='2')
    assert max(gaps)<=.15
    log('Primary',glyph,'pairs',len(rows),'both recovered, ready',tab,'mean absolute gap %.5f'%mean(gaps),'max %.5f'%max(gaps))
log('Ledger checks PASS')
Path('reconcile.txt').write_text('\n'.join(lines)+'\n')
