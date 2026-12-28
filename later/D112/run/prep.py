"""D112 deterministic sampling; dpy prep.py in this directory. No reader outcomes used."""
import sys
sys.dont_write_bytecode=True
import csv, gzip, json, re, random, hashlib, math, bisect
from pathlib import Path
from collections import defaultdict,Counter
sys.path.insert(0,str(Path('../..').resolve()))
from tools.common import load, WDIR
import torch

W=Path(WDIR)/'model.safetensors'
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
D=Path('../20261225-wave7-D53/poems.jsonl.gz')
prev=Path('../20261225-burn-D35-reread/paired.tsv')
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
log=[]
def note(*a):
    s=' '.join(map(str,a)); print(s,flush=True);log.append(s)

def frozen(path,s):
    p=Path(path)
    if p.exists():assert p.read_text()==s, p
    else:p.write_text(s)

START=53000001
focal='玉月花'; motifs=focal+'舟鈴燈'; sep='~。，？！ \n'
closed=re.compile(r'([^~。，？！ \n]+)([~。，？！ \n])')
address=set('我你妳她君汝吾喚叫喊問說答愛疼想念名姊妹妹娘姐呀啊嗎呢')
image={g:set(s) for g,s in zip(focal,['白青金珠買賣戴碎手光色帶衣絲似如像清','明夜天照光影星雲輪滿上落空亮清','朵開落枝葉香紅春吹雨梨桃荷樹蝶'])}
positive={'玉':'白玉|碎玉|戴玉|買玉|玉石','月':'月光|明月','花':'朵花|花開','舟':'舟上|小舟|輕舟|一舟|孤舟|乘舟|舟中|舟行|扁舟|歸舟|舟去|舟來|舟遠|舟隨', '鈴':'鈴聲|鈴響|風鈴|銀鈴|銅鈴|小鈴|鈴音|鈴兒響|金鈴|響鈴','燈':'點燈|燈火|燈光|燈下|燈前|一盞燈|紅燈|青燈|明燈|燈照|燈影|燈亮'}
negset=set('夜星宵夕影光雲天霜明冬枝葉朵梨桃荷蝶草樹木香春開落紅綠珠金青石戴雪水江潮流橋河船海火盞照亮響鐵銀鐘')

def scan(m):
    with prev.open() as f: old=[x['scroll'] for x in csv.DictReader(f,delimiter='\t')]
    assert len(old)==1107
    banned={re.sub('[^\u3400-\u9fff]','',s) for s in old}
    note('D35-reread exclusion rows',len(old),'distinct',len(set(old)),'sans marks',len(banned),'sha256',sha(prev))
    note('D11 book (100000 base), D23 ON / D35 OFF 260000..269599, D35 R1/R2/R3 within 300000..338399; disjoint D53 seeds.')
    counts=Counter();unique={};replay=0
    with gzip.open(D,'rt',encoding='utf-8') as f:
        for i,line in enumerate(f):
            s=json.loads(line); seed=i+START
            assert s[0]=='~' and len(s)==81
            if i in [0,99999,199999,289999]:
                assert m.generate('~',80,temperature=.85,seed=seed)==s
                replay+=1
            prevmatch=None
            for b in closed.finditer(s):
                a=prevmatch;prevmatch=b
                if not a or '~' in s[a.end(1):b.start()]:continue
                x,y=a[1],b[1]; ns=len(x)+len(y)
                if not (3<=len(x)<=7 and 3<=len(y)<=7 and 8<=ns<=12):continue
                full=x+y
                if not re.fullmatch('[\u3400-\u9fff]+',full) or re.search(r'(.)\1',x) or re.search(r'(.)\1',y):continue
                if len({z[j:j+2] for z in (x,y) for j in range(len(z)-1)})!=ns-2:continue
                counts['form']+=1
                if full in banned:counts['old']+=1;continue
                if full in unique:continue
                gs=[z for z in full if z in motifs]
                t=x+(a[2] if a[2] in '，。？！' else '。')+y+(b[2] if b[2] in '。？！' else '。')
                C=set(full)
                if not gs:
                    if C & negset or not C.intersection('心夢歌') or not C.intersection('愛你我想唱聽聲念'):continue
                    g='-';bucket='negative';cue=0;anchor=0
                elif len(gs)==1:
                    g=gs[0];suffix=g+'兒' in t
                    anchor=int(bool(re.search(positive[g],t)) and not suffix)
                    if g in focal:
                        if '歲月' in t or '年月' in t:continue
                        bucket='address' if suffix and C & address else 'suffix' if suffix else 'bare'
                        cue=int(bool(C & image[g]))
                        if g=='月' and re.search('[歲年冬正十幾個每一二三四七上來下本]月|月[份前後初]',t):cue=-1
                    else:
                        if suffix: continue
                        cue=anchor;bucket='control'
                else:continue
                unique[full]=dict(seed=seed,start=a.start(),end=b.end(),text=t,g=g,h=ns,l=len(x),r=len(y),x=x,y=y,kind=bucket,cue=cue,anchor=anchor,strict=int(4<=len(x)<=7 and len(x)==len(y) and len(C)==ns))
    assert i+1==290000 and replay==4
    note('D53 stock pointer ON ~ T=0.85 80 draws',i+1,'poems seeds',START,'to',seed,'generate exact spots 4/4; source SHA256',sha(D))
    note('Closed shapes',counts['form'],'old unpunctuated texts removed (occurrences)',counts['old'],'pre-cap distinct candidates',len(unique))
    groups=defaultdict(list)
    for v in unique.values():groups[v['g'],v['kind'],v['cue'],v['anchor']].append(v)
    rng=random.Random(11201);pop=[]
    for k,vs in sorted(groups.items()):
        cap=len(vs) if k[0]=='玉' else 2400 if k[0] in focal else 600
        sub=rng.sample(vs,min(cap,len(vs)));pop.extend(sub)
        note('pool and scored',*k,len(vs),len(sub))
    return pop,banned

def score(m,items):
    for h in range(8,13):
        cur=[a for a in items if a['h']==h]
        for i in range(0,len(cur),128):
            batch=cur[i:i+128]
            ids=torch.tensor([m.encode('~'+v['text']) for v in batch]);assert not (ids==1).any()
            lp=m.forward(ids[:,:-1]).gather(2,ids[:,1:,None]).squeeze(-1).mean(1)
            for row,val in zip(batch,lp.tolist(),strict=True):row['lp']=val
    note('stock forward mean log probability scored',len(items))

def pick(pop):
    used=set();lc=Counter();panel=[]
    def free(v):return v['seed'] not in used and max(lc[v['x']],lc[v['y']])<3
    def take(v,arm,block):
        assert free(v); used.add(v['seed']);lc.update([v['x'],v['y']]);panel.append(dict(v,arm=arm,block=block,id=len(panel)+1))
    for g in focal:
        vals=[v for v in pop if v['g']==g];addr=defaultdict(list)
        for v in sorted(vals,key=lambda a:a['lp']):
            if v['kind']!='bare':addr[v['h'],v['kind']].append(v)
        lps={k:[v['lp'] for v in vs] for k,vs in addr.items()}
        total=0
        for kind,quota in [('suffix',20),('bare',56)]:
            vs=[v for v in vals if v['kind']==kind]; n=0
            for slot in ['address','suffix']:
                for v in sorted(vs,key=lambda a:(-a['cue'],-a['lp'],a['seed'])):
                    if total>=quota:break
                    if not free(v):continue
                    key=v['h'],slot
                    if key not in lps:continue
                    a=bisect.bisect_left(lps[key],v['lp']-.15);b=bisect.bisect_right(lps[key],v['lp']+.15)
                    eligible=[u for u in addr[key][a:b] if free(u) and u['seed']!=v['seed'] and {v['x'],v['y']}.isdisjoint([u['x'],u['y']])]
                    if not eligible:continue
                    u=min(eligible,key=lambda a:(abs(a['lp']-v['lp']),a['seed']))
                    total+=1;n+=1;take(u,'main',g+str(total));take(v,'main',g+str(total))
            note('selected proposal pairs',g,kind,n)
    for g in motifs+'-':
        avail=[v for v in pop if v['g']==g and (v['anchor'] or g not in focal)]
        n=0
        for v in sorted(avail,key=lambda a:(-a['anchor'],-a['lp'],a['seed'])):
            if n>=(30 if g=='-' else 10):break
            if not free(v):continue
            take(v,'neg' if g=='-' else 'pos','-');n+=1
        note('control selected',g,n,'strong phrase',sum(v['anchor'] for v in panel if v['arm']=='pos' and v['g']==g))
    return panel

@torch.inference_mode()
def main():
    note('D112 | Daughter EIM-1 | 2026-12-27 | saved poems + masked readers | D35-reread-v PASS; no replacement brief')
    note('PREREG.md SHA256',sha('PREREG.md'));assert sha('PREREG.md')=='9d8c808e88d9d4d954a6aa47dd3b4fce30cc12210f9ef98d6f10d372b52b2512'
    note('weights before',sha(W));assert sha(W)==expected
    m=load(threads=1);assert torch.get_num_threads()==1 and all(t.device.type=='cpu' for t in m.W.values());note('CPU threads=1')
    pop,banned=scan(m);score(m,pop);panel=pick(pop)
    n=len(panel);assert n==len(set(v['seed'] for v in panel))==len({v['x']+v['y'] for v in panel})
    assert not (banned & {v['x']+v['y'] for v in panel})
    note('panel n',n,'unique source seeds',n,'D35 unpunctuated overlap 0; max clause use',max(Counter(z for v in panel for z in (v['x'],v['y'])).values()))
    err=0
    for v in panel:
        ids=m.encode('~'+v['text']);lp=m.forward(torch.tensor([ids[:-1]]))[0]
        err=max(err,abs(sum(lp[i,j].item() for i,j in enumerate(ids[1:]))/len(v['text'])-v['lp']))
    assert err<1e-10;note('max abs selected score error vs individual stock forwarding',err)
    frozen('panel.json',json.dumps(panel,ensure_ascii=False,indent=1)+'\n');note('panel.json SHA256',sha('panel.json'))
    frozen('poem.txt',m.generate('~',80,temperature=.85,seed=20261227)+'\n');note('separate ritual poem.txt 20261227 sha256',sha('poem.txt'))
    note('weights after CPU work',sha(W));assert sha(W)==expected
    frozen('prep.txt','\n'.join(log)+'\n')
if __name__=='__main__':main()
