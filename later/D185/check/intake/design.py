"""D185 common design, no reader calls or response files."""
from pathlib import Path
import csv, re, json, hashlib, io, random
from collections import defaultdict

ROOT=Path(__file__).resolve().parent
assert Path.cwd()==ROOT
PARENT=Path('..')
OLD=PARENT/'20261227-burn-D112'
W=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
WSHA='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PR='0ec48ca06373184cb610e6309508c23343580a2071a5d1a0ee996bc075ac9e7f'
CARD=Path('dispatcher/tasks/D185.md')
CSHA='68d2cbc9baeb8d281d49e75573148e647326a1b6aa99860f5b6c89d6592d6804'
F='玉月花';M=F+'舟鈴燈';L=M+'心夢歌'
OBJECT=dict(zip(M+'-','Jade Moon Blossom Boat Bell Lamp None'.split()))
PAIRS=tuple(a+b for a in F for b in F if a!=b)
ADDRESS=set('我你妳她君汝吾喚叫喊問說答愛疼想念名姊妹妹娘姐呀啊嗎呢')
IMAGE={g:set(s) for g,s in zip(F,['白青金珠買賣戴碎手光色帶衣絲似如像清','明夜天照光影星雲輪滿上落空亮清','朵開落枝葉香紅春吹雨梨桃荷樹蝶'])}
FOLDERS={'r':'mint','o':'elm','s':'pine'}
OLD_FOLDERS={'main':{'r':'fern','o':'birch','s':'reed'},'dual':{'r':'ash','o':'larch','s':'willow'}}
S=Path('sessions')
CAL=.15
NMIN=30

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def static(p,s):
    p=Path(p);b=s.encode('utf-8');p.parent.mkdir(exist_ok=True,parents=True)
    if p.exists():assert p.read_bytes()==b,('frozen file mismatch',p)
    else:
        with p.open('xb') as f:f.write(b)

def textjson(x):return json.dumps(x,ensure_ascii=False,indent=1)+'\n'

def tsv(rows,cols=None):
    f=io.StringIO();w=csv.DictWriter(f,fieldnames=cols or list(rows[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows);return f.getvalue()

def table(p):
    with Path(p).open() as f:return list(csv.DictReader(f,delimiter='\t'))

def han(t):return re.sub(r'[^\u3400-\u9fff]','',t)

def bins(rows,shape=False):
    g=defaultdict(list)
    for a in rows:g[a['g'],a['suffix'],a['h'],len(a['x']) if shape else 0].append(a)
    for k,v in sorted(g.items()):yield k,sorted(v,key=lambda x:(x['lp'],x['seed'],x['start']))

def compatible(a,b,cal=CAL):
    return a['g']==b['g'] and a['suffix']==b['suffix'] and a['h']==b['h'] and abs(a['lp']-b['lp'])<=cal

def freepairs(rows,cal=CAL,shape=False):
    """Maximum possible matches if roles completely free. Not a role assignment."""
    out=[]
    for _,v in bins(rows,shape):
        i=0
        while i+1<len(v):
            if compatible(v[i],v[i+1],cal):out.append((v[i],v[i+1]));i+=2
            else:i+=1
    return out

def sheets(panel):
    # Preserve the earlier instructions verbatim; no ballot is read here.
    for i,(t,folder) in enumerate(FOLDERS.items()):
        path=S/folder
        order=list(range(len(panel)));random.Random(18511+i).shuffle(order)
        ro=random.Random(18514);pages=defaultdict(list)
        for j,ix in enumerate(order):
            txt=panel[ix]['text'];focus=''.join(c for c in txt if c in L);assert focus
            menu=list(OBJECT.values());ro.shuffle(menu)
            fields=[f'{j+1:03}',txt]
            if t=='r':fields.append(focus)
            if t=='o':fields.append(' / '.join(menu))
            pages[j//60+1].append('\t'.join(fields))
        prompt=(OLD/OLD_FOLDERS['dual'][t]/'BRIEF.md').read_text().split('\npage1.txt')[0]
        assert prompt.endswith('Preserve the row numbers.')
        listing='\n'.join(f'page{p}.txt -> answers{p}.txt ({len(ls)} rows)' for p,ls in pages.items())
        yield path/'BRIEF.md',prompt+'\n'+listing+'\n'
        for p,ls in pages.items():yield path/f'page{p}.txt','\n'.join(ls)+'\n'

def verify_manifest(folder,path):
    files=[]
    for ln in Path(path).read_text().splitlines():
        h,p=ln.split('  ');f=Path(folder)/p
        assert f.resolve().is_relative_to(Path(folder).resolve()) and sha(f)==h,(f,h);files.append(f)
    assert len(files)==len(set(files));return set(files)
