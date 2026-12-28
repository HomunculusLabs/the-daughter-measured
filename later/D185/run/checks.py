"""Read-only mechanical checks apart from writing checks.txt in D185.
No optional packages, no model inference. Use dpy checks.py.
"""
import sys
sys.dont_write_bytecode=True
import hashlib, re, json, csv, gzip, itertools
from collections import defaultdict,Counter
from pathlib import Path
from functools import cache

p=Path
R=p('..');here=Path.cwd()
O=R/'20261227-burn-D112'
def get(f):return json.loads(p(f).read_text())
def tab(f):
    with p(f).open() as stream:return list(csv.DictReader(stream,delimiter='\t'))
def H(s):return ''.join(c for c in s if '\u3400'<=c<='\u9fff')
def sha(f):return hashlib.sha256(p(f).read_bytes()).hexdigest()
lines=[]
def log(*s):
    msg=' '.join(map(str,s));print(msg,flush=True);lines.append(msg)

def sources(panel,unique):
    old=get(O/'panel.json')+get(O/'dual.json');ban_s={v['seed'] for v in old}
    ban_t={H(v['text']) for v in old}|{H(v['scroll']) for v in tab(R/'20261225-burn-D35-reread/paired.tsv')}
    assert not {v['seed'] for v in panel}&ban_s and not {H(v['text']) for v in panel}&ban_t
    fresh={v['seed']:v for v in panel};assert len(fresh)==len(panel)==len({H(v['text']) for v in panel})
    seen=set();passed=set();freq=Counter();diff=Counter();tested=0
    vocab=set(get('~/Projects/daughter-eim1/weights/daughter-eim1/config.json')['vocab'])
    for path,first,count in [('20261225-wave7-D53/poems.jsonl.gz',53000001,290000),('20261225-burn-D81/stock.jsonl.gz',81000001,103000)]:
        with gzip.open(R/path,mode='rt',encoding='utf-8') as src:
            for i,l in enumerate(src):
                s=json.loads(l);seed=first+i
                assert len(s)==81 and s[0]=='~' and '＊' not in s
                tested+=1
                for x in '月玉花':freq[x]+=s.count(x)
                if seed in ban_s:continue
                if seed in fresh:
                    v=fresh[seed];txt=s[v['start']:v['end']];assert set(txt)<=vocab
                    assert H(txt)==H(v['text'])==v['x']+v['y'] and '~' not in txt[:-1]
                    assert v['text']==v['x']+(txt[len(v['x'])] if txt[len(v['x'])] in '。，？！' else '。')+v['y']+(txt[-1] if txt[-1] in '。？！' else '。')
                    passed.add(seed)
                if len(set(s)&set('玉月花'))<2:continue
                segments=[]
                for a in re.finditer('[\u3400-\u9fff]+',s):
                    if a.end()==len(s):break
                    segments.append((a.start(),a.end(),a.group()))
                for (i1,j1,x),(i2,j2,y) in itertools.pairwise(segments):
                    if not (3<=len(x)<=7 and 3<=len(y)<=7 and 8<=len(x+y)<=12) or '~' in s[j1:i2]:continue
                    def motif(cl):return re.sub('[^玉月花舟鈴燈]','',cl)
                    a,b=motif(x),motif(y)
                    if len(a)!=1 or len(b)!=1 or a==b or a not in '玉月花' or b not in '玉月花':continue
                    if any(z in cl for cl in (x,y) for z in ('歲月','年月')):continue
                    bi=list(itertools.pairwise(x))+list(itertools.pairwise(y))
                    if len(set(bi))!=len(bi) or any(c==d for c,d in bi):continue
                    w=x+y;s1=a+'兒' in x;s2=b+'兒' in y
                    if w.count('兒')!=s1+s2 or s1!=s2 or w in ban_t or w in seen:continue
                    seen.add(w);v=unique[w];assert (int(v['seed']),int(v['start']),int(v['end']),v['x'],v['y'],v['g'],v['suffix'])==(seed,i1,j2+1,x,y,a+b,'E' if s1 else 'B')
                    diff[v['suffix']]+=1
        assert i+1==count
    assert set(unique)==seen and passed==set(fresh) and dict(freq)==get('frequencies.json')
    log('Second Han-run parser, source/offset checks PASS:',tested,'poems',dict(diff),'verified entire panel',len(passed),'frequencies',freq)

def reconstruct(unique,targets):
    selected=[];used=set();counts=Counter()
    for v in sorted(unique.values(),key=lambda v:(v['suffix']=='B',int(v['seed']),int(v['start']))):
        if v['seed'] in used:assert v['state']=='seed';continue
        if counts[v['x']]==3 or counts[v['y']]==3: assert v['state']=='clause';continue
        used.add(v['seed']);counts.update([v['x'],v['y']]);selected.append(v)
    def ok(x,y):return x['h']==y['h'] and x['suffix']==y['suffix'] and x['g']==y['g'] and abs(float(x['lp'])-float(y['lp']))<=.15
    Y={v['seed'] for x,y in itertools.combinations(selected,2) if ok(x,y) for v in (x,y)}
    assert {str(t['seed']) for t in targets}==Y
    edges={tuple(sorted((a['id'],b['id']))) for a,b in itertools.combinations(targets,2) if ok(a,b)}
    ledger=tab('edges.tsv');actual={tuple(sorted([int(a['left']),int(a['right'])])) for a in ledger}
    assert edges==actual and len(actual)==len(ledger)
    log('All-vs-all structural edge reconstruction PASS:',len(edges),'edges, vertices',len(Y));return edges

def prove(targets,edges):
    # Verify lower-bound witnesses and upper bounds directly; no matching solver used.
    byid={v['id']:v for v in targets};types=defaultdict(set)
    for v in targets:types[v['g'],v['suffix'],v['h']].add(v['id'])
    N=set('我你妳她君汝吾喚叫喊問說答愛疼想念名姊妹娘姐呀啊嗎呢')
    P={'花':'朵開落枝葉香紅春吹雨梨桃荷樹蝶','玉':'白青金珠買賣戴碎手光色帶衣絲似如像清','月':'明夜天照光影星雲輪滿上落空亮清'}
    def ok(a,idx,mode):
        v=byid[a];parts=[v['x'],v['y']];g=v['g'][1-idx]
        return mode=='free' or (not N.isdisjoint(parts[idx]) and (mode=='local_N' or bool(set(P[g])&set(parts[1-idx]))))
    seen=set();cnt=Counter();full=Counter();seen_edges=Counter();caps=Counter()
    for cert in get('capacity.json'):
        g,s,h,m=[cert[k] for k in ['g','suffix','h','mode']];key=(g,s,h,m);assert key not in seen;seen.add(key)
        S=types[g,s,h];assert S==set(cert['ids']);cut=set(cert['barrier']);assert cut<=S
        es={(x,y) for x,y in itertools.combinations(sorted(S),2) if (x,y) in edges and any(ok(x,k,m) and ok(y,1-k,m) for k in (0,1))}
        assert len(es)==cert['edges'];seen_edges[s,m]+=len(es)
        for i,j in cert['pairs']:assert tuple(sorted((i,j))) in es
        n=len(cert['pairs']);assert len({v for e in cert['pairs'] for v in e})==n*2
        # Any matching uses at most |cut| edges touching cut, plus pairs entirely
        # within connected components of what remains. Count via set union.
        ds={i:{i} for i in S-cut}
        for i,j in es:
            if i in ds and j in ds and ds[i] is not ds[j]:
                both=ds[i]|ds[j]
                for k in both:ds[k]=both
        parts={tuple(sorted(v)) for v in ds.values()};upper=len(cut)+sum(len(t)//2 for t in parts)
        assert n==upper
        cnt[s,m]+=n;caps[g,s,m]+=n;full[s,m]+=1
    assert len(seen)==len(types)*3 and all((g,s,h,m) in seen for g,s,h in types for m in ['free','local_N','local_NP'])
    log('All matching and barrier certificates independently counted PASS',len(seen))
    for s in 'EB':
        for k in ['free','local_N','local_NP']:log(s,k,'max pairs',cnt[s,k],'edges',seen_edges[s,k])
        log(s,'possible free pairs without 花',sum(v for (g,t,m),v in caps.items() if t==s and m=='free' and '花' not in g))
    # Exploratory cross-tab, not a new matching condition. No role assignments.
    old=tab('old-occurrences.tsv');prior={(r['g'],r['suffix'],r['role']) for r in old}
    for v in old:
        assert int(v['personal'])==bool(N.intersection(v['clause'])) and int(v['physical'])==bool(set(P[v['g']]).intersection(v['clause']))
    joint=sum(v for (g,t,m),v in caps.items() if m=='local_NP' and all((c,t,r) in prior for c in g for r in 'NP'))
    log('Post hoc intersection of the two diagnostic assumptions:',joint,'possible pairs. Not a role count.')
    for s in 'EB':
        hist=[a for a in old if a['suffix']==s];log('D112',s,'roles',dict(Counter(v['role'] for v in hist)))
    mixed=tab(O/'dual-items.tsv');mix=[r for r in mixed if r['roles'] in ('NP','PN')]
    assert all(r['srole']=='N' and r['brole']=='P' for r in mix)
    log('Old mixed competition check',len(mix),'bare wins',sum(int(r['bare_hit']) for r in mix),'ready',sum(int(r['ready']) for r in mix))

def main():
    panel=get('panel.json');targets=[v for v in panel if v['arm']=='test']
    early=tab('candidates.tsv');unique={v['x']+v['y']:v for v in early};assert len(early)==len(unique)
    sources(panel,unique);edges=reconstruct(unique,targets);prove(targets,edges)
    for file in ['frozen.sha256']:
        for line in p(file).read_text().splitlines():
            h,fp=line.split('  ');assert sha(fp)==h
    assert not list(p('sessions').rglob('answers*.txt'))
    log('Frozen manifest OK; no fresh answers. Original output sha256',sha('output.txt'))
    p('checks.txt').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main()
