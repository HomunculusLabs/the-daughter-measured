"""Deterministic display and assignment functions (no model)."""
from pathlib import Path as P
from datetime import datetime
import json,hashlib,re,random

N,START,V=192,111270001,73
WEIGHT=P('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
SHA='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
ARCH=P('../20261225-burn-D34-reread-v/redo_candidates.jsonl')
ARCHSHA='3d5097ad13b8b852dd194b9c6bf2fb61cef4223d08843462fa893f788e447ec7'
SHEETS='abcd'

def now(): return datetime.now().astimezone().isoformat(timespec='milliseconds')
def sha(file): return hashlib.sha256(P(file).read_bytes()).hexdigest()
def textdata(d): return json.dumps(d,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n'
def save(name,content):
    if P(name).exists(): assert P(name).read_bytes()==content.encode(), name
    else:
        with P(name).open('x',encoding='utf8') as out: out.write(content)
def hashes(files): return {str(f):sha(f) for f in files}
def load_json(f): return json.loads(P(f).read_bytes())
def checkhashes(data):
    for f,h in data.items(): assert sha(f)==h, f

def mask(s):
    assert s[0]=='~'
    out=[]
    for c in s[1:]:
        if c not in '~ \n': out.append(c)
        elif out and out[-1] not in '。，？！/': out.append('/')
    m=''.join(out).rstrip('/')
    alt=re.sub(r'([。，？！])/',r'\1',re.sub(r'[~ \n]+','/',s)).strip('/')
    assert m==alt
    return m

def read_candidates():
    allrows=[json.loads(row) for row in P('candidates.jsonl').read_text().splitlines()]
    views={}
    for ix,(seed,ok,on,cut) in enumerate(allrows):
        assert seed==START+ix and min(len(on),len(cut))>=97
        r=[mask(x[:81]) for x in [on,cut]]; v=[mask(x)[:V] for x in (on,cut)]
        assert min(map(len,r))>=40 and [len(x) for x in v]==[V,V]
        for a,b in zip(r,v): assert a.startswith(b) or b.startswith(a)
        assert ok==(r[0][:40]!=r[1][:40])==(v[0][:40]!=v[1][:40])
        if ok: views[seed]={'R':r,'V':v}
    assert allrows[-1][1] and len(views)==N
    return allrows,views

def makekey(views):
    rand=random.Random(1113427); seeds=sorted(views); rand.shuffle(seeds)
    data={k:[] for k in SHEETS}
    for half,group in enumerate(['ab','cd']):
        these=seeds[half*96:(half+1)*96]
        for j in range(2):
            sides=[('A','A'),('A','B'),('B','A'),('B','B')]*12
            rand.shuffle(sides)
            for s,who in zip(these[j*48:(j+1)*48],sides,strict=True):
                for i,k in enumerate(group):
                    data[k].append({'seed':s,'fmt':'RV'[j^i],'cut':who[i]})
    for k,records in data.items():
        a,b=records[:48],records[48:]; rand.shuffle(a); rand.shuffle(b)
        data[k]=[]
        for x in range(0,48,12):
            part=a[x:x+12]+b[x:x+12]; rand.shuffle(part); data[k].extend(part)
    return data

def sides(row,views):
    on,cut=views[row['seed']][row['fmt']]
    return (cut,on) if row['cut']=='A' else (on,cut)

def packets(key,views,k):
    result={}
    for i in range(4):
        texts=[]
        for j in range(24*i,24*(i+1)):
            a,b=sides(key[k][j],views)
            texts.append(f'{j+1:03d}\nA  {a}\nB  {b}\n')
        result[f'page{i+1}.txt']='\n'.join(texts)
    return result
