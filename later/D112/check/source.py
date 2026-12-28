"""D112-v | Independent sampling replay. Uses stock model and saved D53, no imports from D112."""
import sys
sys.dont_write_bytecode=True
import csv, json, gzip, hashlib, random, re, math
from pathlib import Path
from collections import Counter, defaultdict
from statistics import fmean
sys.path.insert(0, str(Path('../..').resolve()))
from tools.common import load, WDIR
import torch
run=Path('../20261227-burn-D112')
prev=Path('../20261225-burn-D35-reread')
d35=Path('../20261224-wave4-D35')
D=Path('../20261225-wave7-D53/poems.jsonl.gz')
w=Path(WDIR)/'model.safetensors'
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
orig=(run/'output.txt').read_text()
receipt=[]
def log(*args):
    txt=' '.join(map(str,args));print(txt,flush=True);receipt.append(txt)
log('D112-v 2026-12-27; same-engine verifier. Source replay. PREREG.md',digest(Path('PREREG.md')))
fixed='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
assert digest(w)==fixed and fixed in orig
log('weights before',digest(w));torch.set_grad_enabled(False);model=load(threads=1)
assert torch.get_num_threads()==1 and all(x.device.type=='cpu' for x in model.W.values())
log('load(threads=1), CPU, stock Daughter.forward. D53 digest',digest(D))
assert digest(D) in orig and digest(prev/'paired.tsv') in orig
with (prev/'paired.tsv').open() as f: earlier=list(csv.DictReader(f,delimiter='\t'))
shown={}
for i,s in enumerate(('sheet.txt','sheet2.txt'),1):
    for a,b in re.findall(r'^(\d+)\s+([^\s]+)',(d35/s).read_text(),re.M):
        assert (str(i),a) not in shown; shown[str(i),a]=b
assert shown=={(v['sheet'],v['orig_id']):v['scroll'] for v in earlier}
assert json.loads((prev.parent/(prev.name+'-v')/'VERDICT.json').read_text())['verdict']=='PASS'
assert not (prev.parent/(prev.name+'-v')/'brief.md').exists()
old={''.join(z for z in txt if '\u3400'<=z<='\u9fff') for txt in shown.values()}
log('D35 sheets -> D35-reread entries',len(shown),'distinct',len(set(shown.values())),'unpunctuated',len(old),'sha',digest(prev/'paired.tsv'))
log('D35 analyze.py: D11 BOOK 104800..105759, D23 ON/D35 OFF 260000..269599 and R1-3 300000..338399 below D53.')
original=json.loads((run/'panel.json').read_text()); extension=json.loads((run/'dual.json').read_text());fresh=[v for v in extension if v['arm']=='dual']
main_seeds=set(v['seed'] for v in original); sampled={v['seed']:v for v in original+fresh}
assert len(main_seeds)==len(original) and len(sampled)==len(original)+len(fresh)
assert len({z['x']+z['y'] for z in sampled.values()})==len(sampled)
assert all(z['x']+z['y'] not in old for z in sampled.values())
seeds={53000001,53100000,53200000,53290000,53003706,53044828}|set(random.Random(99112).sample(sorted(sampled),6))
assert model.generate('~',80,temperature=.85,seed=20261227)+'\n'==(run/'poem.txt').read_text()
log('D112 ritual replay exact seed 20261227',digest(run/'poem.txt'))
# Scan closures, independently of the original regex, and use same priority lexica.
focus='玉月花'; glyphs=focus+'舟鈴燈'; marks='~。，？！ \n'
addr=set('我你妳她君汝吾喚叫喊問說答愛疼想念名姊妹妹娘姐呀啊嗎呢')
images=dict(zip(focus,map(set,['白青金珠買賣戴碎手光色帶衣絲似如像清','明夜天照光影星雲輪滿上落空亮清','朵開落枝葉香紅春吹雨梨桃荷樹蝶'])))
no=set('夜星宵夕影光雲天霜明冬枝葉朵梨桃荷蝶草樹木香春開落紅綠珠金青石戴雪水江潮流橋河船海火盞照亮響鐵銀鐘')
colloc=dict(zip(glyphs,[s.split() for s in ['白玉 碎玉 戴玉 買玉 玉石','月光 明月','朵花 花開','舟上 小舟 輕舟 一舟 孤舟 乘舟 舟中 舟行 扁舟 歸舟 舟去 舟來 舟遠 舟隨','鈴聲 鈴響 風鈴 銀鈴 銅鈴 小鈴 鈴音 鈴兒響 金鈴 響鈴','點燈 燈火 燈光 燈下 燈前 一盞燈 紅燈 青燈 明燈 燈照 燈影 燈亮']]))
calendar=re.compile('[歲年冬正十幾個每一二三四七上來下本]月|月[份前後初]')
def candidates(s):
    first=None; start=0
    for i,ch in enumerate(s):
        if ch not in marks:continue
        if i>start:
            if first is not None:
                j,x,mid=first;y=s[start:i];n=len(x)+len(y)
                if 3<=len(y)<=7 and 8<=n<=12:
                    xy=x+y
                    if all('\u3400'<=a<='\u9fff' for a in xy):
                        bg=list(zip(x,x[1:]))+list(zip(y,y[1:]))
                        if len(set(bg))==len(bg) and all(a!=b for a,b in bg):
                            yield j,i+1,x,y,x+(mid if mid in '。，？！' else '。')+y+(ch if ch in '。？！' else '。')
            first=(start,s[start:i],ch) if 3<=i-start<=7 else None
        if ch=='~':first=None
        start=i+1
shapes=excluded=0
m_groups=defaultdict(list);d_groups=defaultdict(list);used_words=set();dual_words=set();found={};verified=set();poems=set()
with gzip.open(D,'rt') as stream:
    for seed,line in enumerate(stream,53000001):
        s=json.loads(line);assert s.startswith('~') and len(s)==81
        if seed in seeds:
            assert s==model.generate('~',80,temperature=.85,seed=seed);verified.add(seed)
        if seed in sampled:poems.add(s)
        for start,end,x,y,display in candidates(s):
            shapes+=1;xy=x+y
            if xy in old:excluded+=1;continue
            if seed in sampled and sampled[seed]['start']==start:
                v=sampled[seed];assert (end,x,y,display)==(v['end'],v['x'],v['y'],v['text']);found[seed]=s[start:end]
            here=''.join(c for c in xy if c in glyphs)
            if '歲月' in display or '年月' in display:continue
            if len(here)==2:
                if seed in main_seeds or xy in dual_words or not (set(here)<=set(focus) and len(set(here))==2 and here[0] in x and here[1] in y and xy.count('兒')==1):continue
                if here[0]+'兒' in x:j=0
                elif here[1]+'兒' in y:j=1
                else:continue
                dual_words.add(xy);d_groups[here,j].append(dict(seed=seed,x=x,y=y,h=len(xy),text=display,start=start,end=end,g=here,idx=j,cue=int(bool(addr.intersection((x,y)[j]))),arm='dual'))
                continue
            if len(here)>1 or xy in used_words:continue
            chars=set(xy);g=here or '-';suffix=g+'兒' in display
            if not here:
                if no & chars or not chars.intersection('心夢歌') or not chars.intersection('愛你我想唱聽聲念'):continue
                kind='negative';cue=anchor=0
            else:
                anchor=int(not suffix and any(a in display for a in colloc[g]))
                if g in focus:
                    kind='bare' if not suffix else 'address' if addr&chars else 'suffix'
                    cue=-1 if g=='月' and calendar.search(display) else int(bool(images[g]&chars))
                elif not suffix:kind='control';cue=anchor
                else:continue
            used_words.add(xy)
            m_groups[g,kind,cue,anchor].append(dict(seed=seed,start=start,end=end,g=g,x=x,y=y,h=len(xy),text=display,kind=kind,cue=cue,anchor=anchor,strict=int(len(x)==len(y) and len(chars)==len(xy) and 4<=len(x)<=7),l=len(x),r=len(y)))
assert seed==53290000 and verified==seeds and set(found)==set(sampled) and len(poems)==len(sampled)
log('D53 stock pointer ON, bare ~ temperature 0.85, 80 draws:',seed-53000000,'seeds 53000001..'+str(seed),'exact replay',len(verified),sorted(verified))
for title,rows in [('panel',original),('fresh diagnostic',fresh)]:
    log(title,'sources and offsets',len(rows),'boundary differences',sum(found[v['seed']]!=v['text'] for v in rows),'word-only overlap D35',len(old & {v['x']+v['y'] for v in rows}))
log('distinct selected D53 poem bodies',len(poems),'primary / fresh diagnostic seed overlap',len(main_seeds&{v['seed'] for v in fresh}))
log('shape count',shapes,'old removed',excluded,'primary candidates',len(used_words),'dual',len(dual_words))
assert f'Closed shapes {shapes} old unpunctuated texts removed (occurrences) {excluded} pre-cap distinct candidates {len(used_words)}' in orig
# Recompute all candidate scores as cross entropy on rendered inscriptions, including both marks.
prng=random.Random(11201);stock=[]
for k in sorted(m_groups):
    vs=m_groups[k];limit=len(vs) if k[0]=='玉' else (2400 if k[0] in focus else 600)
    sub=prng.sample(vs,min(len(vs),limit));stock.extend(sub)
    assert ' '.join(map(str,['pool and scored',*k,len(vs),len(sub)]))+'\n' in orig
bylen=defaultdict(list)
for v in stock+[v for vs in d_groups.values() for v in vs]:bylen[len(v['text'])].append(v)
for length,rows in bylen.items():
    for b in range(0,len(rows),83):
        batch=rows[b:b+83];tokens=torch.tensor([model.encode('~'+r['text']) for r in batch]);assert not (tokens==1).any()
        pred=model.forward(tokens[:,:length]);loss=torch.nn.functional.nll_loss(pred.transpose(1,2),tokens[:,1:],reduction='none')
        for a,lp in zip(batch,loss.tolist(),strict=True):a['lp']=-fmean(lp)
log('rescored via forward + NLL: primary',len(stock),'dual',len(dual_words),'all groups checked',len(m_groups))
# Greedy selection without bisection or indexing the source picks.
def free(a):return a['seed'] not in used and lines[a['x']]<3 and lines[a['y']]<3
def take(a,arm,block=None):
    assert free(a);used.add(a['seed']);lines.update([a['x'],a['y']]);picked.append(dict(a,arm=arm,id=len(picked)+1));
    if block is not None:picked[-1].update(block=block)
used=set();lines=Counter();picked=[]
priority=lambda v:(-v['cue'],-v['lp'],v['seed'])
for g in focus:
    n=0;rows=[v for v in stock if v['g']==g]
    for kind,target in [('suffix',20),('bare',56)]:
        for slot in ('address','suffix'):
            addresses=[v for v in rows if v['kind']==slot]
            for v in sorted((v for v in rows if v['kind']==kind),key=priority):
                if n==target:break
                if not free(v):continue
                allowed=(a for a in addresses if a['h']==v['h'] and abs(a['lp']-v['lp'])<=.15 and a['seed']!=v['seed'] and free(a) and not {a['x'],a['y']}&{v['x'],v['y']})
                u=min(allowed,key=lambda a:(abs(a['lp']-v['lp']),a['seed']),default=None)
                if u:
                    n+=1;take(u,'main',g+str(n));take(v,'main',g+str(n))
    log('main proposals',g,n,Counter(a['kind'] for a in picked if a['g']==g))
for g in glyphs+'-':
    need=30 if g=='-' else 10
    for v in sorted((v for v in stock if v['g']==g and (g not in focus or v['anchor'])),key=lambda v:(-v['anchor'],-v['lp'],v['seed'])):
        if not need:break
        if free(v):take(v,'pos' if g!='-' else 'neg','-');need-=1

def compare(selected,expected):
    assert len(selected)==len(expected)
    for a,b in zip(selected,expected):
        assert a.keys()==b.keys()
        for k in a:
            if k!='lp':assert a[k]==b[k],(k,a,b)
    maxerr=max(abs(a['lp']-b['lp']) for a,b in zip(selected,expected));assert maxerr<1e-11
    log('matching panel fields, order, and scores',len(selected),'max |delta lp|',maxerr,'max clause repeats',max(lines.values()))
compare(picked,original)
controls=[v for v in picked if v['arm']!='main'];lines=Counter(x for v in controls for x in (v['x'],v['y']));picked=[]
for (g,j),rows in sorted(d_groups.items()):
    n=0
    for a in sorted(rows,key=priority):
        if n==18:break
        if free(a):take(a,'dual');n+=1
    assert f'Dual glyphs {g} suffix in clause {j+1} eligible {len(rows)} selected {n}\n' in orig
for v in controls:picked.append(dict(v,id=len(picked)+1))
compare(picked,extension)
log('dual cells validated',len(d_groups),'controls repeated',len(controls))
assert digest(w)==fixed
log('weights after',digest(w),'PASS source replay')
Path('source.txt').write_text('\n'.join(receipt)+'\n')
