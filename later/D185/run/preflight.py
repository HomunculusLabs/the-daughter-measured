"""Freeze D185 from saved poems. No reading of responses. dpy preflight.py"""
import sys
sys.dont_write_bytecode=True
import gzip, json, re, os
from collections import Counter
from design import *
sys.path.insert(0,str(Path('../..').resolve()))
from tools.common import load
import torch

D35=PARENT/'20261225-burn-D35-reread/paired.tsv'
SOURCES=[('D53',PARENT/'20261225-wave7-D53/poems.jsonl.gz',53000001,290000,'fba3be7c1d77f2e0d7f32e5ca6f3966054b08d95fbebdb59dddadf861ab5f5cf'),('D81',PARENT/'20261225-burn-D81/stock.jsonl.gz',81000001,103000,'82f11801392189df8234e12f3403ed725879b77c7bf082457da6c22ac8a9e833')]
OLDHASH={OLD/'panel.json':'197b2bb2195c20403cc8cba2d39e60e8fcd9ffc4fd88a0e492d76e0e1f4ddcaa',OLD/'dual.json':'8d9f0c6534877965fe8f612f47cf46fb55dec9f9e8c050fb143537d15d2c05c9',D35:'e7c56bad18ab4c84a37a5884aaedefa2b31a7405756cb6cd085ec93f37c75098'}
CLOSED=re.compile(r'([^~。，？！ \n]+)([~。，？！ \n])')
DOUBLE=re.compile(r'(.)\1')
POS={g:re.compile(v) for g,v in zip(M,['白玉|碎玉|戴玉|買玉|玉石','月光|明月','朵花|花開','舟上|小舟|輕舟|一舟|孤舟|乘舟|舟中|舟行|扁舟|歸舟|舟去|舟來|舟遠|舟隨','鈴聲|鈴響|風鈴|銀鈴|銅鈴|小鈴|鈴音|鈴兒響|金鈴|響鈴','點燈|燈火|燈光|燈下|燈前|一盞燈|紅燈|青燈|明燈|燈照|燈影|燈亮'])}
NEG=set('夜星宵夕影光雲天霜明冬枝葉朵梨桃荷蝶草樹木香春開落紅綠珠金青石戴雪水江潮流橋河船海火盞照亮響鐵銀鐘')
logs=[]
def note(*args):
    line=' '.join(str(x) for x in args);print(line,flush=True);logs.append(line)

def poems(path):
    with gzip.open(path,'rt',encoding='utf8') as f:
        for ln in f:yield json.loads(ln)

def form(s):
    parts=list(CLOSED.finditer(s))
    for a,b in zip(parts,parts[1:]):
        x,y=a[1],b[1];n=len(x)+len(y)
        if not (3<=len(x)<=7 and 3<=len(y)<=7 and 8<=n<=12) or '~' in s[a.end(1):b.start()]:continue
        if DOUBLE.search(x) or DOUBLE.search(y) or han(x+y)!=x+y:continue
        if len({v[i:i+2] for v in [x,y] for i in range(len(v)-1)})!=n-2:continue
        t=x+(a[2] if a[2] in '，。？！' else '。')+y+(b[2] if b[2] in '。？！' else '。')
        if '歲月' in t or '年月' in t:continue
        yield x,y,t,a.start(),b.end()

def scan(m,used,ban):
    seen=set();pool=[];freq=Counter();agg=Counter();nrep=0
    for src,path,start,n,pin in SOURCES:
        assert sha(path)==pin;note('source',src,'seeds',start,'..',start+n-1,'poems',n,'sha256',pin)
        ct=Counter()
        for i,s in enumerate(poems(path)):
            assert len(s)==81 and s[0]=='~' and '＊' not in s
            seed=start+i
            if i in (0,n//2,n-1):
                assert m.generate('~',80,temperature=.85,seed=seed)==s,seed;nrep+=1
            ct['total']+=1
            for g in F:freq[g]+=s.count(g)
            if seed in used:ct['old_seeds']+=1;continue
            if sum(c in s for c in F)<2:continue
            for x,y,t,a,b in form(s):
                gx=''.join(c for c in x if c in M);gy=''.join(c for c in y if c in M)
                if len(gx)!=1 or len(gy)!=1 or gx not in F or gy not in F or gx==gy:continue
                ct['two']+=1
                sx=gx+'兒' in x;sy=gy+'兒' in y
                if t.count('兒')!=sx+sy:ct['extra_er']+=1;continue
                if sx!=sy:ct['unequal']+=1;continue
                if x+y in ban:ct['old_text']+=1;continue
                if x+y in seen:ct['duplicate']+=1;continue
                seen.add(x+y);kind='E' if sx else 'B';ct[kind]+=1
                pool.append(dict(src=src,seed=seed,start=a,end=b,x=x,y=y,text=t,g=gx+gy,h=len(x+y),suffix=kind,arm='test'))
        assert i+1==n and ct['two']==sum(ct[c] for c in ('extra_er','unequal','old_text','duplicate','E','B'))
        agg+=ct;note(src,'attrition',dict(sorted(ct.items())))
    note('TOTAL',agg['total'],'saved stock poems; pointer on, bare ~, T=0.85, 80 draws; exact stock spot replays',f'{nrep}/6')
    note('Exclusions: old seeds',agg['old_seeds'],'then dual form',agg['two'],'minus extra 兒',agg['extra_er'],'unequal suffix',agg['unequal'],'old wording',agg['old_text'],'duplicate wording',agg['duplicate'],'=',len(pool),'unique; E',agg['E'],'B',agg['B'])
    note('Glyph frequency before filtering',dict(freq));assert len(set(freq.values()))==len(F)
    return pool,dict(freq)

def score(m,items):
    for h in range(8,13):
        rows=[v for v in items if v['h']==h]
        for i in range(0,len(rows),64):
            batch=rows[i:i+64]
            ids=torch.tensor([m.encode('~'+v['text']) for v in batch]);assert ids.shape[1]==h+3 and not (ids==1).any()
            lp=m.forward(ids[:,:-1]).gather(2,ids[:,1:,None]).squeeze(2).mean(1)
            for v,q in zip(batch,lp.tolist(),strict=True):v['lp']=q
    assert all(v['lp']<0 for v in items)

def select(pool):
    rows=[];seeds=set();clauses=Counter();drop=Counter()
    for a in sorted(pool,key=lambda v:(v['suffix']!='E',v['seed'],v['start'])):
        x=a['x'];y=a['y']
        if a['seed'] in seeds:drop['seed']+=1;a['state']='seed';continue
        if max(clauses[x],clauses[y])>=3:drop['clause']+=1;a['state']='clause';continue
        rows.append(a);seeds.add(a['seed']);clauses.update([x,y]);a['state']='alone';a['neighbors']=0
    edges=[]
    for _,v in bins(rows):
        for i,a in enumerate(v):
            for b in v[i+1:]:
                if not compatible(a,b):break
                edges.append((a,b))
                for k in (a,b):k['state']='kept';k['neighbors']+=1
    saved=[a for a in rows if a['neighbors']]
    note('Thinning: reused poem',drop['seed'],'clause cap',drop['clause'],'left',len(rows),'no partner',len(rows)-len(saved),'kept for reading',len(saved),'admissible unordered edges',len(edges))
    assert len(freepairs(rows))==len(freepairs(saved))
    return saved,edges

def controls(items,used,ban):
    seeds=used|{a['seed'] for a in items};seen=ban|{a['x']+a['y'] for a in items}
    clauses=Counter(z for a in items for z in (a['x'],a['y']))
    ct=Counter();out=[]
    for src,path,start,n,pin in SOURCES:
        for seed,s in enumerate(poems(path),start):
            if seed in seeds:continue
            todo={g for g in M if ct[g]<6};neg=ct['-']<30
            if not todo and not neg:break
            if not neg and not todo.intersection(s):continue
            for x,y,t,a,b in form(s):
                if x+y in seen or max(clauses[x],clauses[y])>=3:continue
                gs=''.join(c for c in x+y if c in M)
                if len(gs)==1 and gs in todo and gs+'兒' not in t and POS[gs].search(t):g=gs
                elif neg and not gs and not NEG.intersection(t) and set(t).intersection('心夢歌') and set(t).intersection('愛你我想唱聽聲念'):g='-'
                else:continue
                ct[g]+=1;seen.add(x+y);seeds.add(seed);clauses.update([x,y])
                out.append(dict(src=src,seed=seed,start=a,end=b,x=x,y=y,text=t,g=g,h=len(x+y),suffix='-',arm='neg' if g=='-' else 'pos'))
                break
    note('Fresh positive controls',sum(ct[g] for g in M),{g:ct[g] for g in M},'negatives',ct['-']);return out

@torch.inference_mode()
def main():
    assert sha('PREREG.md')==PR and sha(CARD)==CSHA and sha(W)==WSHA
    note('D185 | EIM-1 | 2026-12-27 | PREREG.md sha256',PR)
    note('D185.md sha256',CSHA);note('weights before',WSHA)
    for f,h in OLDHASH.items():assert sha(f)==h;note('exclusion input',f,h)
    prior=json.loads((OLD/'panel.json').read_text())+json.loads((OLD/'dual.json').read_text())
    used={v['seed'] for v in prior};ban={han(v['text']) for v in prior}|{han(v['scroll']) for v in table(D35)}
    note('D112 primary plus dual unique source seeds',len(used),'D112 + D35 banned Han strings',len(ban))
    try:m=load(threads=1)
    except Exception as e:static('blocked.txt','blocked: '+str(e)+'\n');raise
    assert torch.get_num_threads()==1 and all(t.device.type=='cpu' for t in m.W.values());note('CPU threads=1 nice',os.nice(0))
    pool,freq=scan(m,used,ban);score(m,pool);test,edges=select(pool)
    note('Matching within ordered glyph pair × suffix (E both X兒, B both bare) × total Han length; mean stock log probability after ~ with marks; caliper 0.15 nat/character')
    note('Rows and structural capacities ONLY; no reader roles. Form each 3–7 Han, combined 8–12.')
    for k in ['E','B','EB']:
        for g in list(PAIRS)+['all'] if k!='EB' else ['all']:
            a,b=([v for v in vs if v['suffix'] in k and g in ('all',v['g'])] for vs in (pool,test))
            pairs=freepairs(b)
            note(k,g,'unique',len(a),'pre-thin upper',len(freepairs(a)),'panel',len(b),'ceiling',len(pairs),'tighter 0.075',len(freepairs(b,.075)),'ordered lengths',len(freepairs(b,shape=True)))
    ne=len(freepairs([v for v in test if v['suffix']=='E']));nb=len(freepairs([v for v in test if v['suffix']=='B']))
    note('Target',NMIN,'pairs; both E best possible',ne,'both B best possible',nb,'pooled best possible',ne+nb)
    note('Necessary at threshold even granting every E pair: B pairs >=',max(0,NMIN-ne),'distinct bare name readings >=',2*max(0,NMIN-ne))
    cs=controls(test,used,ban);score(m,cs);panel=test+cs
    for i,v in enumerate(panel,1):v['id']=i
    words={a['x']+a['y'] for a in panel};seeds={a['seed'] for a in panel};cl=Counter(z for v in panel for z in (v['x'],v['y']))
    assert len(seeds)==len(words)==len(panel) and not used&seeds and not ban&words and max(cl.values())<=3
    note('Panel including controls',len(panel),'unique seeds',len(seeds),'unique unpunctuated texts',len(words),'D112 seeds overlap 0, D112/D35 wordings overlap 0, max clause reuse',max(cl.values()))
    err=0.
    for v in panel:
        ids=m.encode('~'+v['text']);p=m.forward(torch.tensor([ids[:-1]]))[0]
        err=max(err,abs(sum(p[i,j].item() for i,j in enumerate(ids[1:]))/(len(ids)-1)-v['lp']))
    assert err<1e-10;note('Max abs LP error checked vs individual stock calls',err)
    static('candidates.tsv',tsv(pool,'src seed start end x y text g h suffix arm lp state neighbors id'.split()))
    static('panel.json',textjson(panel));static('frequencies.json',textjson(freq))
    static('edges.tsv',tsv([dict(left=a['id'],right=b['id'],gap=abs(a['lp']-b['lp'])) for a,b in edges],['left','right','gap']))
    static('poem.txt',m.generate('~',80,temperature=.85,seed=20261227)+'\n');note('Separate ritual poem seed 20261227')
    verify_manifest(OLD,OLD/'dual.sha256')
    files=[]
    for p,s in sheets(panel):static(p,s);files.append(p)
    note('Frozen 3 isolated task packets, distinct permutations 18511 18512 18513; menu 18514; pages/reader',(len(panel)+59)//60,'items/reader',len(panel))
    manifest=''.join(f'{sha(f)}  {f}\n' for f in ['PREREG.md','design.py','preflight.py','candidates.tsv','panel.json','frequencies.json','edges.tsv','poem.txt']+files)
    static('frozen.sha256',manifest);note('panel.json SHA256',sha('panel.json'),'frozen.sha256 SHA256',sha('frozen.sha256'))
    assert sha(W)==WSHA;note('weights after scoring',sha(W));static('preflight.txt','\n'.join(logs)+'\n')

if __name__=='__main__':main()
