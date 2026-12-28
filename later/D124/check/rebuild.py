"""Reconstruct the registered sampling and counterbalancing independently of D124 code/trace."""
import random,json,csv,unicodedata,math,sys,runpy
from itertools import permutations
from collections import Counter,defaultdict
from stock import src,digest

def han(ch):return unicodedata.name(ch,'').startswith('CJK UNIFIED IDEOGRAPH-')
def suffix(x):
    return tuple(sum(x[:r].endswith(x[-w:]) for r in range(1,len(x))) for w in range(1,4))
def recency(x):return {c:n for n,c in enumerate(x)}

def menu(x):
    seen=defaultdict(list)
    for t,ch in enumerate(x):
        seen[ch].append(t)
        if t<36 or len(seen[ch])!=3 or not han(ch): continue
        p,q,_=seen[ch]
        if (p+6>q or q+11>t or not han(x[p+1]) or not han(x[q+1])):continue
        letters=sorted(set(filter(han,x[t-9:t])))
        if len(letters)<2:continue
        spares=[n for n in range(1,q-3) if n not in range(p-3,p+4) and x[n-1]!=ch and han(x[n])]
        valid=[(a,b) for a,b in permutations(spares,2) if x[a-1]!=x[b-1] and abs(a-b)>=4]
        if valid:yield x[:t+1],p,q,letters,valid

def draw(seed,x,counts):
    options=list(menu(x))
    if not options:return
    r=random.Random(seed+1_240_000_000)
    page,p,q,letters,pairs=r.choice(options)
    aa,bb=r.sample(letters,2)
    i,j=r.choice(pairs)
    targets=p+1,q+1,i,j
    assert len(set(targets))==4 and not {aa,bb}&{page[-1]}
    assert len(set(page[k-1] for k in targets))==3 and page[p]==page[q]==page[-1]
    exclude={aa,bb,page[-1],page[i-1],page[j-1]}
    def choose_y(history):
        nums=Counter(filter(han,history))
        allowed=set(nums)-exclude
        slop=min(abs(nums[k]-2) for k in allowed)
        return r.choice(sorted(k for k in allowed if abs(nums[k]-2)==slop))
    old=r.getstate()
    sham=choose_y(''.join(c for n,c in enumerate(page[:-1]) if n not in targets))
    counts['sham_oldcount_'+str(sum(c==sham for k,c in enumerate(page[:-1]) if k not in targets))]+=1
    r.setstate(old)
    old_choice=choose_y(page[:-1])
    counts['would_lose_sham']+=any(page[k]==old_choice for k in targets)
    u,v=page[p+1],page[q+1]
    counts['original_agree']+=u==v
    if u==v:v=r.choice(sorted(set(letters)-{u}))
    assert u!=v and page[-1] not in (u,v)
    return (seed,page,targets,(aa,bb),sham,(u,v))

def panels(entry,counts):
    seed,page,targets,labels,sham,observed=entry
    p1,q1,i,j=targets
    t=len(page)-1
    for panel,end,ab in (('main',page[-1],labels),('sham',sham,labels),('observed',page[-1],observed)):
        variants=[]
        for a,b in (ab,ab[::-1]):
            cons=list(page)
            cons[-1]=end
            cons[p1]=cons[q1]=a
            cons[i]=cons[j]=b
            var=cons[:]
            var[i],var[p1]=var[p1],var[i]
            assert [k for k in range(t) if cons[k]!=var[k]]==sorted((i,p1))
            assert cons[q1-4:]==var[q1-4:]
            l,r=''.join(cons),''.join(var)
            if panel=='main':
                counts['unchanged_min']=min(counts.get('unchanged_min',999),len(l)-max(p1,i)-1)
            if panel=='sham':
                counts['sham_suffix_disagreement']+=suffix(l)!=suffix(r)
            else:
                assert suffix(l)==suffix(r)==suffix(page)
            variants.extend((l,r))
        for k,f in enumerate(variants):
            assert sorted(f)==sorted(variants[0]) and f[-10:]==page[-10:-1]+end
            assert f.rfind('~')==page.rfind('~')
            where=[n+1 for n,c in enumerate(f[:-1]) if c==end]
            if panel!='observed': assert recency(f)==recency(variants[0])
            if panel!='sham':
                assert where==[p1,q1] and (f[p1]!=f[q1])==bool(k%2)
                assert f[max(0,p1-4):p1]==page[max(0,p1-4):p1] and f[q1-4:q1]==page[q1-4:q1]
            else:
                assert not set(where)&set(targets)
                assert all(f[h]==variants[0][h] for h in where)
        assert all(sorted(chars[:4:2])==sorted(chars[1:4:2]) for chars in zip(*variants))
        counts[panel+'_layouts']+=len(variants)
        yield panel,variants,ab

def prepare():
    c=Counter()
    pages=[json.loads(line) for line in open('stock.jsonl',encoding='utf8')]
    assert [seed for seed,_ in pages]==list(range(124270001,124270905))
    selected=[d for seed,x in pages if (d:=draw(seed,x,c)) is not None]
    assert len(selected)==512 and selected[-1][0]==pages[-1][0]
    cues=Counter(z[1][-1] for z in selected)
    uniq=len(set(z[1] for z in selected))
    print('D124-v: regenerated stock.jsonl',digest('stock.jsonl'))
    print('Stock 0.85 ~ + 79, seeds',pages[0][0],pages[-1][0],'screened',len(pages),'used',len(selected),'unique',uniq,'Han cues',len(cues))
    assert len(cues)==63 and uniq==512
    print('cue histogram',' '.join(c+':'+str(n) for c,n in cues.most_common()))
    data=(src/'output.txt').read_text().splitlines()
    assert dict((s.split(':')[0],int(s.split(':')[1])) for s in data[8].split()[2:])==dict(cues)
    print('Range t',min(len(z[1])-1 for z in selected),max(len(z[1])-1 for z in selected),'suffix2,3 repeats',*[sum(suffix(z[1])[w]>0 for z in selected) for w in (1,2)])
    table=list(csv.DictReader((src/'trace.tsv').open(newline='',encoding='utf8'),delimiter='\t'))
    assert len(table)==len(selected)*6
    inputs=[]
    for k,z in enumerate(selected):
        seed,page,(p1,q1,i,j),labels,sham,observed=z
        inputs.append({})
        for n,(panel,versions,ab) in enumerate(panels(z,c)):
            inputs[-1][panel]=versions
            for o in range(2):
                r=table[k*6+n*2+o]
                assert int(r['seed'])==seed and json.loads(r['prefix_json'])==page and panel==r['panel']
                assert [int(r[h]) for h in ('t','p','q','i','j')]==[len(page)-1,p1-1,q1-1,i,j]
                assert (r['winner'],r['other'],r['terminal'])==(ab[o],ab[1-o],versions[0][-1])
                c['validated_trace_design_rows']+=1
    print('Rebuilt all designs; counterbalance, order, last occurrences, cues, histograms, suffixes and controls checked.',dict(c))
    assert (c['would_lose_sham'],c['sham_suffix_disagreement'],c['unchanged_min'])==(121,14,16)
    print('D76 frozen rule, unclipped delta',f'{-0.167696044*math.log(2/3):+.7f}')
    return selected,inputs,table,c
