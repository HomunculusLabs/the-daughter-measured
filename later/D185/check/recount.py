"""D185-v. Independent scan, stock likelihoods, structural counts and stress checks. No imports of sibling code."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations,pairwise,permutations
from hashlib import sha256
from math import fsum
import os,json,csv,gzip,re
sys.path.insert(0,str(Path('../..').resolve()))
from tools.common import load, WDIR
import torch

T=Path('../20261227-burn-D185'); OLD=Path('../20261227-burn-D112')
D35=Path('../20261225-burn-D35-reread/paired.tsv'); W=Path(WDIR)/'model.safetensors'
CARD=Path('dispatcher/tasks')
SOURCES=[('D53',Path('../20261225-wave7-D53/poems.jsonl.gz'),53000001,290000),('D81',Path('../20261225-burn-D81/stock.jsonl.gz'),81000001,103000)]
out=(T/'output.txt').read_text()
lines=[]
def say(*a):
    s=' '.join(map(str,a));print(s,flush=True);lines.append(s)
def js(p):return json.loads(p.read_text())
def tab(p):
    with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
def digest(p):return sha256(p.read_bytes()).hexdigest()
def check(s):assert s in out, s
def han(t):return ''.join(c for c in t if '\u3400'<=c<='\u9fff')
F='玉月花'; M=F+'舟鈴燈'; PAIRS=[''.join(q) for q in permutations(F,2)]
P={'玉':'白玉 碎玉 戴玉 買玉 玉石','月':'月光 明月','花':'朵花 花開','舟':'舟上 小舟 輕舟 一舟 孤舟 乘舟 舟中 舟行 扁舟 歸舟 舟去 舟來 舟遠 舟隨','鈴':'鈴聲 鈴響 風鈴 銀鈴 銅鈴 小鈴 鈴音 鈴兒響 金鈴 響鈴','燈':'點燈 燈火 燈光 燈下 燈前 一盞燈 紅燈 青燈 明燈 燈照 燈影 燈亮'}
BAN=set('夜星宵夕影光雲天霜明冬枝葉朵梨桃荷蝶草樹木香春開落紅綠珠金青石戴雪水江潮流橋河船海火盞照亮響鐵銀鐘')
old_rows=js(OLD/'panel.json')+js(OLD/'dual.json')
used={q['seed'] for q in old_rows}
usedtxt={han(q['text']) for q in old_rows}|{han(q['scroll']) for q in tab(D35)}

def parsed(s):
    # Iterate boundary positions, carry only closed runs within a stanza.
    last=None;start=1
    for i in range(1,len(s)):
        ch=s[i]
        if ch not in '~。，？！ \n':continue
        if i>start:
            y=s[start:i]
            if last is not None and 3<=len(y)<=7:
                j,x,stop=last; w=x+y
                if 8<=len(w)<=12 and not any(k in u for u in (x,y) for k in ('歲月','年月')):
                    links=list(pairwise(x))+list(pairwise(y))
                    if len(set(links))==len(links) and all(c!=d for c,d in links):
                        assert w==han(w)
                        yield j,i+1,x,y,x+(stop if stop in '，。？！' else '。')+y+(ch if ch in '。？！' else '。')
            last=(start,y,ch) if 3<=len(y)<=7 else None
        if ch=='~':last=None
        start=i+1

def rec(src,seed,a,b,x,y,t,g,suf,arm):
    return dict(src=src,seed=seed,start=a,end=b,x=x,y=y,text=t,g=g,suffix=suf,arm=arm,h=len(x+y))

def control(x,y):
    w=x+y;mot=[c for c in w if c in M]
    if not mot:
        if BAN.isdisjoint(w) and any(c in '心夢歌' for c in w) and any(c in '愛你我想唱聽聲念' for c in w):return '-'
    elif len(mot)==1:
        g=mot[0]
        if all(g+'兒' not in a for a in (x,y)) and any(k in a for a in (x,y) for k in P[g].split()):return g

def rescan(m):
    uniq={}; ctrl=[];counts=Counter(); total=Counter();replay=[];oldmap=defaultdict(list)
    for u in old_rows:oldmap[u['seed']].append(u)
    for src,path,first,n in SOURCES:
        c=Counter();frequency=Counter();h=digest(path);check(h)
        with gzip.open(path,'rt') as file:
            for sn,ln in enumerate(file,first):
                s=json.loads(ln);assert len(s)==81 and s.startswith('~') and '＊' not in s
                c['total']+=1
                if sn-first in (0,n//2,n-1):
                    assert m.generate('~',n=80,seed=sn,temperature=.85)==s
                    replay.append(sn)
                for g in F:frequency[g]+=s.count(g)
                if sn in used:
                    for prior in oldmap.pop(sn):assert han(s[prior['start']:prior['end']])==han(prior['text'])
                    c['old_seeds']+=1;continue
                # Keep controls for a fresh, independent pass over ordered eligibility.
                has_two=sum(z in s for z in F)>=2
                if not has_two and not ('玉' in s or any(z in s for z in M[1:]) or any(z in s for z in '心夢歌')):continue
                for i,j,x,y,t in parsed(s):
                    g=control(x,y)
                    if g:ctrl.append(rec(src,sn,i,j,x,y,t,g,'-','neg' if g=='-' else 'pos'))
                    if not has_two:continue
                    a,b=[''.join(z for z in w if z in M) for w in (x,y)]
                    if len(a)!=1 or len(b)!=1 or a+b not in PAIRS:continue
                    c['two']+=1
                    u=x.replace(a+'兒',a);v=y.replace(b+'兒',b)
                    if '兒' in u+v:c['extra_er']+=1
                    elif (u==x)!=(v==y):c['unequal']+=1
                    elif x+y in usedtxt:c['old_text']+=1
                    elif x+y in uniq:c['duplicate']+=1
                    else:
                        mode='B' if x==u else 'E';c[mode]+=1
                        uniq[x+y]=rec(src,sn,i,j,x,y,t,a+b,mode,'test')
        assert sn==first+n-1 and c['total']==n
        check(src+' attrition '+str(dict(sorted(c.items()))))
        say(src,first,'..',sn,h,dict(c),'total word occurrences',dict(frequency));total+=c;counts+=frequency
    assert not oldmap and len(replay)==6 and js(T/'frequencies.json')==counts
    say('D53 + D81 saved poems',total['total'],'on, ~ starter, 80 draws T=0.85, stock replay 6/6 seeds',*replay)
    say('D112 seed exclusions',len(used),'D112 + D35 banned wordings',len(usedtxt),'preselection',dict(total),'old wording',total['old_text'],'total candidates',len(uniq),'combined frequency',dict(counts))
    assert m.generate('~',n=80,seed=20261227,temperature=.85)+'\n'==(T/'poem.txt').read_text()
    say('Ritual 20261227 matches',digest(T/'poem.txt'))
    return list(uniq.values()),ctrl

def score(m,row):
    # Unbatched input. Stable sum of unmasked next-token log probabilities over printed string.
    ids=[m.id[c] for c in '~'+row['text']];assert 1 not in ids
    lp=m.forward(torch.tensor(ids[:-1]).view(1,-1))[0]
    row['lp']=fsum(lp[range(len(ids)-1),ids[1:]].tolist())/len(row['text'])

def keys(v,perclause=False):return (v['suffix'],v['g'],v['h'],len(v['x']) if perclause else None)

def graph(rows,d=.15,perclause=False):
    bins=defaultdict(list)
    for q in rows:bins[keys(q,perclause)].append(q)
    for vv in bins.values():
        for a,b in combinations(vv,2):
            z=abs(a['lp']-b['lp'])
            if z<=d:yield a,b,z

def independent_cap(rows,d=.15,perclause=False):
    # A component at a scalar threshold includes a path through all members
    # (successive order statistics). Its floor(size/2) bound is attainable.
    bins=defaultdict(list);result=Counter()
    for q in rows:bins[keys(q,perclause)].append(q['lp'])
    for k,ls in bins.items():
        v=sorted(ls);cuts=[0]+[i for i in range(1,len(v)) if v[i]-v[i-1]>d]+[len(v)]
        result[k[:2]]+=sum((right-left)//2 for left,right in pairwise(cuts))
    return result

def select(pool,controls):
    chosen=[];seeds=set();cl=Counter();drops=Counter()
    for q in sorted(pool,key=lambda q:(-int(q['suffix']=='E'),q['seed'],q['start'])):
        x,y=q['x'],q['y']
        if q['seed'] in seeds:q['state']='seed'
        elif cl[x]>=3 or cl[y]>=3:q['state']='clause'
        else:
            seeds.add(q['seed']);cl.update((x,y));chosen.append(q);q.update(state='alone',neighbors=0)
        if q['state']!='alone':drops[q['state']]+=1
    edges=list(graph(chosen))
    for a,b,_ in edges:
        for q in (a,b):q['state']='kept';q['neighbors']+=1
    eligible=[q for q in chosen if q['neighbors']>0]
    say('Thinning',dict(drops),'retain',len(chosen),'isolated',len(chosen)-len(eligible),'test',len(eligible),'edges',len(edges))
    keep=list(eligible);seeds=used|{q['seed'] for q in eligible};texts=usedtxt|{q['x']+q['y'] for q in eligible}
    cl=Counter(k for q in eligible for k in (q['x'],q['y']));ct=Counter()
    for q in controls:
        x,y,g=q['x'],q['y'],q['g']
        if ct[g]>=(30 if g=='-' else 6) or cl[x]>=3 or cl[y]>=3 or q['seed'] in seeds or x+y in texts:continue
        keep.append(q);ct[g]+=1;seeds.add(q['seed']);texts.add(x+y);cl.update((x,y))
    for idx,q in enumerate(keep,1):q['id']=idx
    say('Controls',sum(ct[g] for g in M),'lexical positives,',ct['-'],'negatives',dict(ct),'panel',len(keep),'max clause reuse',max(cl.values()))
    say('Overlap of controls with any qualified candidate seed before thinning:',len({q['seed'] for q in keep if q['arm']!='test'} & {q['seed'] for q in pool}))
    return eligible,keep,edges

def verify_tables(pool,keep,edges):
    diff=[]
    for q,r in zip(pool,tab(T/'candidates.tsv'),strict=True):
        assert all(str(q.get(k,''))==r[k] for k in r if k!='lp'),(q,r)
        diff.append(abs(q['lp']-float(r['lp'])))
    for q,r in zip(keep,js(T/'panel.json'),strict=True):
        assert q.keys()==r.keys() and all(q[k]==r[k] for k in q if k!='lp'),(q,r)
        diff.append(abs(q['lp']-r['lp']))
    actual={tuple(sorted([a['id'],b['id']])):z for a,b,z in edges}
    es=tab(T/'edges.tsv');expected={tuple(sorted([int(x['left']),int(x['right'])])):float(x['gap']) for x in es}
    assert len(actual)==len(edges)==len(es) and actual.keys()==expected.keys()
    edge_err=max(abs(expected[k]-actual[k]) for k in actual)
    assert max(diff)<1e-12 and edge_err<1e-12
    assert len(keep)==len({q['seed'] for q in keep})==len({han(q['text']) for q in keep})
    assert not ({q['seed'] for q in keep}&used or {han(q['text']) for q in keep}&usedtxt)
    say('candidates.tsv, panel.json and edges.tsv: all rows and offsets OK, D112 seeds and D112/D35 unpunctuated text overlaps 0. Score & gap max errors',max(diff),edge_err)

def summarize(pool,eligible):
    counts=(Counter(keys(v)[:2] for v in pool),independent_cap(pool),Counter(keys(v)[:2] for v in eligible),independent_cap(eligible),independent_cap(eligible,.075),independent_cap(eligible,perclause=True))
    for suffix in ('E','B','EB'):
        for g in (PAIRS+['all'] if suffix!='EB' else ['all']):
            a,b,c,d,e,f=[sum(ct[s,p] for s in suffix for p in PAIRS if p==g or g=='all') for ct in counts]
            row=f'{suffix} {g} unique {a} pre-thin upper {b} panel {c} ceiling {d} tighter 0.075 {e} ordered lengths {f}'
            say(row);check(row)
        j,other=[sum(counts[3][s,p] for p in PAIRS for s in suffix if ('玉' in p)==want) for want in (True,False)]
        say(suffix,'jade',j,'moon/flower',other,'disjoint pairs')
    # Stress-test the scope of the headline using untouched structural inputs.
    for name,rows in [('before thinning',pool),('frozen panel',eligible)]:
        jade=[q for q in rows if q['suffix']=='E' and '玉' in q['g']]
        ee=list(graph(jade));ee2=list(graph(jade,perclause=True));moon=[q for q in rows if q['suffix']=='E' and '玉' not in q['g']]
        say('E',name,'jade rows',len(jade),'edges',len(ee),'upper',sum(independent_cap(jade).values()),'ordered length edges',len(ee2),'nonjade edges',sum(1 for _ in graph(moon)))
        for a,b,d in ee:say('  ',a['g'],a['seed'],b['seed'],'gap',round(d,8),'equal shape',len(a['x'])==len(b['x']),'selection',a['state'],b['state'])
        # Small enough for exhaustive subset check: same source constraints,
        # ignoring greedy prioritization only. Not an alternative analysis sample.
        def witness(edges):
            for n in range(min(len(edges),len(jade)//2),-1,-1):
                for sample in combinations(edges,n):
                    vs=[q for a,b,_ in sample for q in (a,b)]
                    if len({v['seed'] for v in vs})!=len(vs):continue
                    if max(Counter(w for v in vs for w in [v['x'],v['y']]).values(),default=0)>3:continue
                    return n
        say('E jade',name,'disjoint witnesses respecting seed & clause caps',witness(ee),'same ordered lengths',witness(ee2))

@torch.inference_mode()
def main():
    assert Path.cwd().name=='20261227-burn-D185-v'
    say('D185-v independent preflight. PREREG.md',digest(Path('PREREG.md')))
    for f in [T/'PREREG.md',CARD/'D185.md',OLD/'panel.json',OLD/'dual.json',D35]:
        h=digest(f);check(h);say('input pin',f,h)
    h=digest(W);assert h=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90';say('stock before',h)
    try:m=load(threads=1)
    except Exception as e:Path('blocked.txt').write_text('blocked: '+str(e)+'\n');raise
    assert torch.get_num_threads()==1 and all(z.device.type=='cpu' for z in m.W.values())
    say('torch CPU threads',torch.get_num_threads(),'nice',os.nice(0))
    pool,ctrl=rescan(m)
    for v in pool:score(m,v)
    eligible,keep,edges=select(pool,ctrl)
    for v in keep:
        if v['arm']!='test':score(m,v)
    verify_tables(pool,keep,edges);summarize(pool,eligible)
    say('stock after',digest(W));assert digest(W)==h
    Path('recount.txt').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
