"""D172 source/panel and prespecified spelling audit. Called by analyze.py only."""
import csv, gzip, json, itertools
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
ARCH = BASE / '20261225-burn-D81/stock.jsonl.gz'
D53 = BASE / '20261225-wave7-D53/poems.jsonl.gz'
D100 = BASE / '20261225-burn-D100'
D105 = BASE / '20261227-burn-D105'
FIRST, CUT, SIZE = 81000001, 3000, 384
S, N, C, B = '我你', '不沒別', '也還又只真再', '都就很曾總更'
M = ['', *N, *C, *B]
V = '想愛疼忘記見唱來去'
EDGE = '~\n。，'
H, P = '。？！\n~', '， '
T = '時年歲日夜今昨春夏秋冬夕宵昔季午'
L = '名聲歌花夢人心字風影雨衣頭髮水雪娘家手身星燈耳舟酒山雲樹蝶淚窗琴紙眼詩情兒女姊妹姐路草木橋門袖江葉'
PART, PRON = '呢吧嗎了呀啊嘛啦', '我你妳她他君汝吾'
WORDS = ['時候','歲月','名字','聲音','眼淚','花兒','月亮']
LABEL = 'HPTLO'
CLASS = {c:k for k,chars in zip(LABEL,[H,P,T,L]) for c in chars}

def vis(x): return x.replace('\n','⏎').replace(' ','␣') or '∅'
def cls(x): return CLASS.get(x[0],'O') if x else 'end'

def source(m,poem):
    with gzip.open(ARCH,'rt') as f: poems=[json.loads(line) for line in f]
    assert len(poems)==103000 and all(p.startswith('~') and len(p)==81 for p in poems)
    assert set(''.join(poems)) <= set(m.vocab)-{'＊'}
    check=[i*(len(poems)-1)//11 for i in range(12)]
    assert all(poem(m,FIRST+i)==poems[i] for i in check)
    print('PASS source D81',len(poems),'stock poems ~ + 80 draws T=0.85 seeds',FIRST,FIRST+len(poems)-1,
          '12/12 live matches',*[FIRST+i for i in check])
    # Filter entire candidate X, not only exact duplicate poems or previous selected sites.
    pool=[]; by=defaultdict(set)
    for i,p in enumerate(poems[:CUT]):
        t=next((j for j in range(12,61) if p[j] in S and p[j-1] in EDGE),None)
        if t is not None:
            x=p[:t]; pool.append((FIRST+i,x,p[t])); by[x[:12]].add(x)
    def matches(rows,n):
        hit=set(); z=0
        for p in rows:
            z+=1
            hit.update(x for x in by.get(p[:12],()) if p.startswith(x))
        assert z==n
        return hit
    with gzip.open(D53,'rt') as f: prior=matches(map(json.loads,f),290000)
    with (D100/'corpus.jsonl').open() as f: old=matches(map(json.loads,f),8192)
    reserved=matches(poems[CUT:],100000)
    used=set(); eligible={s:[] for s in S}; banned=prior|old|reserved
    for seed,x,s in pool:
        if x in used or x in banned: continue
        used.add(x); eligible[s].append((seed,x,s))
    assert min(map(len,eligible.values()))>=SIZE//2
    panel=[row for s in S for row in eligible[s][:SIZE//2]]
    xs=[a[1] for a in panel]
    assert len(set(xs))==len({a[0] for a in panel})==SIZE and not banned.intersection(xs)
    for folder in (D100,D105):
        previous={json.loads(t)['X'] for t in (folder/'panel.jsonl').read_text().splitlines()}
        assert not previous.intersection(xs)
    with open('panel.jsonl','w') as f:
        for seed,x,s in panel: print(json.dumps(dict(seed=seed,X=x,realized=s),ensure_ascii=False),file=f)
    print('X pool',CUT,'candidates',len(pool),'distinct',sum(map(len,by.values())),
          'distinct candidate overlaps D53 D100 reserved (not additive)',len(prior),len(old),len(reserved),
          'eligible unique by stratum',[(s,len(v)) for s,v in eligible.items()])
    print('PASS X',len(xs),'unique backgrounds;',SIZE//2,'per realized stratum; shared prefixes with D53 290000, D100 8192, audit 100000: 0; overlap D100 and D105 panels 0; X length range',min(map(len,xs)),max(map(len,xs)))
    return xs,poems[CUT:]

def audit(poems):
    print('\nUNPROMPTED spelling audit. T=0.85; seeds',FIRST+CUT,'through',FIRST+CUT+len(poems)-1,
          'poems',len(poems),'80 draws each. Site counts include repeats; #poems deduplicated within each cell.')
    print('all=any predecessor; remainder=no listed marker (NOT blank); edge=immediate boundary then S then indicated insert. V_end/的_end/one = truncation immediately after V/的/one more token. H hard, P pause, T time, L noun-like, O remaining Han.')
    table=defaultdict(Counter); last={}; starts=defaultdict(Counter); left=defaultdict(Counter)
    samples=defaultdict(list); follow=defaultdict(Counter); strings=defaultdict(Counter)
    def example(key):
        arr=samples[key]
        if len(arr)<8 and (not arr or arr[-1][0]!=seed):
            arr.append((seed,i,vis(p[max(0,i-13):i+17])))
    def count_follow(k,tail):
        follow[k][cls(tail)]+=1
        strings[k][vis(tail[:2])]+=1
    total=Counter(); nt=0
    for seed,p in enumerate(poems,FIRST+CUT):
        for i,v in enumerate(p):
            if v=='的' and p.startswith('時候',i+1):
                example('any的時候'); count_follow('any的時候',p[i+3:]); nt+=1
            if v not in V: continue
            total[v]+=1
            m=p[i-1] if p[i-1] in N+C+B else ''
            g=('N' if m in N else 'C' if m in C else 'B') if m else 'remainder'
            rows=['all',g]+([m] if m else [])
            u=i-1-len(m)
            if u>=1 and p[u] in S and p[u-1] in EDGE:
                rows+=['edge'+vis(m)]
                if m: rows+=['edge'+g]
            isde=p[i+1:i+2]=='的'
            if isde:
                tail=p[i+2:]; k=cls(tail); pair=tail[:2]
                particle=bool(len(tail)>1 and tail[0] in PART and tail[1] in H)
                extra=[k if k!='end' else '的_end']
                if len(tail)==1: extra+=['one']
                if pair in WORDS: extra+=[pair]
                if particle: extra+=['particleH']
                if tail and tail[0] in PRON: extra+=['pronoun']
                starts[v][vis(tail[:1])]+=1; left[v][vis(p[max(0,i-2):i])]+=1
                if v=='想':
                    example('想的:'+k)
                    if g=='N': example(m+'想的')
                    if pair=='時候': example('想的時候')
                    if pair in WORDS[2:6]: example('想的:noun-check')
                    if tail and tail[0] in PRON: example('想的:pronoun')
                if v!='想' and g=='N':
                    if pair=='時候': example('N+other-V的時候')
                    if k=='H': example('N+other-V的:H')
                for tag in ['allV',v]+(['N+'+v] if g=='N' else []):
                    if pair in WORDS: count_follow(tag+'的'+pair,tail[2:])
                    if tail and tail[0] in PRON: count_follow(tag+'的pronoun',tail[1:])
            for key in rows:
                z=table[v,key]; z['V']+=1
                if i==len(p)-1: z['V_end']+=1
                if isde:
                    z['V的']+=1; z.update(extra)
                    if last.get((v,key))!=seed: z['#poems']+=1; last[v,key]=seed
    names=['V','V_end','V的','#poems',*LABEL,'的_end','one',*WORDS,'particleH','pronoun']
    order=['all','remainder','N','C','B',*M[1:],'edge∅','edgeN','edgeC','edgeB',*['edge'+m for m in M[1:]]]
    # Independent string counts, without joining poems at eligible characters.
    text='|'.join(poems)
    assert nt==text.count('的時候')
    print('all literal 的時候 sites',nt)
    print('audit V row',' '.join(names))
    with open('audit.tsv','w') as f:
        out=csv.writer(f,delimiter='\t',lineterminator='\n'); out.writerow(['verb','group',*names])
        for v in V:
            a=table[v,'all']; assert a['V']==total[v]==text.count(v) and a['V的']==text.count(v+'的')
            assert all(a[k]==sum(table[v,g][k] for g in ['remainder','N','C','B']) for k in names if k!='#poems')
            assert all(a[w]==text.count(v+'的'+w) for w in WORDS)
            for m in M:
                assert table[v,'edge'+vis(m)]['V的']==sum(text.count(z+s+m+v+'的') for z in EDGE for s in S)
            for key in order:
                t=table[v,key]; assert t['V的']==sum(t[c] for c in LABEL)+t['的_end']
                row=[v,key,*[t[k] for k in names]]; out.writerow(row)
                if v=='想' or key in ['all','N','C','B','edgeN']: print('audit',*row)
            print('most frequent starts after',v+'的',starts[v].most_common(15),'preceding pairs',left[v].most_common(10))
            for key in ['all','N','C','B','edge∅','edgeN']:
                z=table[v,key]; d=z['V的']-z['的_end']; n=d-z['one']
                if d and (v=='想' or key=='N'):
                    print('uncensored',v,key,*[f'{k}={z[k]}/{d}={z[k]/d:.2%}' for k in LABEL],
                          *([f'時候={z["時候"]}/{n}={z["時候"]/n:.2%}',f'noun-check={sum(z[w] for w in WORDS[2:6])}/{n}'] if n else []))
    print('PASS independent spelling counters. Continuations after exact strings, bins then top following pairs; end=right censor.')
    with open('after.tsv','w') as f:
        print('key\tsites\tH\tP\tT\tL\tO\tend\ttop',file=f)
        for tag,t in sorted(follow.items()):
            row=[tag,t.total(),*[t[k] for k in [*LABEL,'end']],strings[tag].most_common(8)]
            print(*row,sep='\t',file=f)
            if tag.startswith(('any','allV','想','N+想')): print('follow',*row)
    print('READ seed position (0=initial ~; index V, or 的 for any的時候); clipped context, ⏎ newline, ␣ space. First per seed within row.')
    for tag in [*[m+'想的' for m in N],*['想的:'+k for k in LABEL],'想的時候','想的:noun-check','想的:pronoun','N+other-V的時候','N+other-V的:H','any的時候']:
        print('READ',tag,'shown',len(samples[tag]))
        for row in samples[tag]: print('sample',tag,*row)

def elicited(m,xs):
    print('\nELICITED (not unprompted), stock 10 draws after supplied 想; T=0.85; 的 not supplied. Show ALL 的 hits.')
    cnt=Counter(); types=defaultdict(Counter)
    subset=xs[:48]+xs[SIZE//2:SIZE//2+48]
    with open('elicited.jsonl','w') as f:
        for i,(x,s,a) in enumerate(itertools.product(subset,S,M[:4])):
            seed=172270001+i; prompt=x+s+a+'想'; result=m.generate(prompt,10,temperature=.85,seed=seed)
            assert result.startswith(prompt) and len(result)==len(prompt)+10
            tail=result[len(prompt):]; cnt[vis(a)]+=1
            print(json.dumps([seed,prompt,tail],ensure_ascii=False),file=f)
            if tail[0]=='的':
                types[vis(a)][cls(tail[1:])]+=1
                print('elicited',seed,vis(prompt[-14:]+tail))
    for a,n in cnt.items(): print('elicited totals',a,f'{types[a].total()}/{n}',dict(types[a]))
    print('elicited n',sum(cnt.values()),'hits',sum(x.total() for x in types.values()))
