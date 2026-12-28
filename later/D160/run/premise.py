"""D160 stage A; script via campaign dpy. Other stages import without model load."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path as P
import os, datetime, gzip, json, csv, hashlib, collections
from collections import Counter
assert __debug__ and P.cwd()==P(__file__).resolve().parent
D=P('../20261225-xmas-D68'); C=P('../20261225-burn-D68-reread.cut1'); R=P('../20261225-burn-D68-reread'); E=P('../20261227-burn-D117')
ST=P('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'); FK=P('~/Projects/daughter-furnished/model.safetensors')
COR=[D/(s+'-poems.jsonl.gz') for s in ('stock','fork')]
PINS={ST:'7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90',FK:'87d96e8032d4b12513b4e3afd1cfc7fa24f6a91d6b877406f6c3ca0081c59fff',COR[0]:'d59ff59b572d26a1887a93e00a1ede413eadd02bd00d51e83c6b2273b9541ed4',COR[1]:'6a6d36af1fd78282b4df8b90f032adde0049d2459915f4fe00263852929fc56d',D/'sheet-key.tsv':'bd7a79eb63401424d8c76f2c0a44ac0ce7d8aaa568e1012fd335720077dc25e9',D/'design.json':'4d96adc9dcd0be95b0153c7d9fcc19481e2f033451690a41df688bd1c5b40777',C/'key.json':'a2ca45c616faad4c8a49ed0f1c3d42f35a54a2c7454d3776cf9a9d9e764196eb',R/'key.json':'8fcf393301559f80a7725c3122adc85ddd5e35dd42f14d45a43c2c683a0a8b83',E/'key.json':'483690922cd3d3d8de895ac67f7b44db2d1b0373a7ebaadf5bf6b38b79532f9e'}
CUES='妹姊貓幸髮頭老白戲兮妳她女姐'; SIGNS='~。！？，\n '
A_SHA='a75a466be98fbe72892a5a947972a8ad1c60388781880e6f57129e82fbffa006'
def now():return datetime.datetime.now().astimezone().isoformat()
def sha(f):return hashlib.sha256(P(f).read_bytes()).hexdigest()
def read(f):return json.loads(P(f).read_text(encoding='utf8'))
def js(x):return json.dumps(x,ensure_ascii=False,indent=1,sort_keys=True)+'\n'
def put(path,txt):
    with P(path).open('x',encoding='utf8') as f:f.write(txt)
def pins():
    for f,h in PINS.items():assert sha(f)==h,f
def show(t):return t.replace(' ','␣').replace('\n','⏎')
def mask(ts):return [i for i,(a,b) in enumerate(zip(*ts,strict=True)) if a in CUES or b in CUES]
def views(ts):
    ix=mask(ts)
    return tuple(show(''.join('□' if i in ix and not (keep and c in SIGNS) else c for i,c in enumerate(t))) for t in ts for keep in (0,1))
def stratum(ts):
    ix=mask(ts);return ''.join(str(int(any(t[i] in SIGNS for i in ix))) for t in ts)
def load_data():
    pins(); eligible={}; alphabet=set()
    with gzip.open(COR[0],'rt',encoding='utf8') as a,gzip.open(COR[1],'rt',encoding='utf8') as b:
        for k,(p,q) in enumerate(zip(a,b,strict=True),68000001):
            x,y=json.loads(p),json.loads(q);t,u=x['text'],y['text']
            assert x['label']=='stock (original weights)' and y['label']=='fork (daughter-furnished, D68)' and x['seed']==y['seed']==k
            assert t[0]==u[0]=='~' and len(t)==len(u)==81
            alphabet.update(t);alphabet.update(u)
            if t[1:41]!=u[1:41]:eligible[k]=(t,u)
    assert k==68040000 and len(eligible)==7078 and not set('□⏎␣')&alphabet
    panels=[{int(r['seed']) for r in csv.DictReader((D/'sheet-key.tsv').read_text().splitlines(),delimiter='\t')}]+[{r['seed'] for r in read(path/'key.json')['rows']} for path in [C,R,E]]
    used=set.union(*panels)
    assert used<=eligible.keys() and list(map(len,panels))==[120,720,480,336]
    assert not set.union(*panels[:3])&panels[3]
    return eligible,panels,{k:v for k,v in eligible.items() if k not in used},alphabet
def marks(name):
    out=[]; lines=(C/(name+'.txt')).read_text().splitlines()
    for b in range(1,13):
        for line in (C/f'{name}{b:02}.txt').read_text().splitlines():
            j,g,quote=line.split();assert len(g)==10 and int(j)==len(out)+1 and quote in lines[int(j)-1][4:] and set(g)<=set('012');out.extend(map(int,g))
    assert len(lines)==len(out);return out

def recheck(eligible):
    prep=read(C/'prep-lock.json')
    for name in ['key.json','raw.txt','shield.txt','PREREG.md','prepare.py']:assert prep[name]==sha(C/name)
    locks=[read(C/(stage+'-lock.json')) for stage in ['shield','guess','raw']]
    assert [s['time'] for s in locks]==sorted(s['time'] for s in locks)
    for lock in locks:
        for name,d in lock['hashes'].items():assert sha(C/name)==d
    old=read(C/'key.json')['rows']; s=(C/'shield.txt').read_text().splitlines();r=(C/'raw.txt').read_text().splitlines();ms=marks('shield');mr=marks('raw')
    assert len(s)==len(ms)==len(old)==len({x['seed'] for x in old})==720 and len(r)==len(mr)==480
    assert sorted(z['rawid'] for z in old if 'rawid' in z)==list(range(1,481))
    assert not set(CUES)&set(SIGNS)
    print('Premise D68-reread.cut1 | independent union reconstruction, key, sheets, mark locks PASS')
    print('union cues',CUES,'signs',show(SIGNS),'marks 0 broken 1 almost 2 reads well')
    change=[]
    for a,lab in enumerate(['stock','fork']):
        count=Counter();hid=0;masked=0;g0=[];g1=[]
        for row in old:
            if row['arm']!=lab:continue
            ts=eligible[row['seed']];t=ts[a];n=row['id'];lost=[i for i,(x,y) in enumerate(zip(*ts)) if {x,y}.intersection(CUES)]
            assert lost==row['mask']
            assert s[n-1]==f'{n:03} '+show(''.join('□' if i in lost else c for i,c in enumerate(t)))
            if row['source']=='supplement':assert not lost and 'rawid' not in row;continue
            j=row['rawid'];assert r[j-1]==f'{j:03} '+show(t)
            g0.append(ms[n-1]==2);g1.append(mr[j-1]==2)
            gone=[show(t[i]) for i in lost if t[i] in SIGNS]; count.update(gone);hid+=int(bool(gone));masked+=len(lost)
        assert count.total()==[144,14][a] and len(g0)==240 and sum(g0)==[66,60][a] and sum(g1)==[71,46][a]
        change.append((sum(g1)-sum(g0))/len(g0))
        print(f'cut1 {lab} main n={len(g0)} blanks={masked} erased signs={count.total()} affected poems={hid}/{len(g0)} types={dict(count)} reads well union={sum(g0)}/240 full={sum(g1)}/240')
    print('cut1 shield 720/720 raw 480/480 verified; main only first read vs second full read, NOT randomized by display')
    print(f'cut1 fork minus stock: union={(60-66)/240*100:+.2f} pp full={(46-71)/240*100:+.2f} pp change={(change[1]-change[0])*100:+.2f} pp')

def main():
    assert sha('PREREG.md')==A_SHA
    print('D160 | Daughter EIM-1 | Astra | Stage A',now(),'PREREG stage A',A_SHA,flush=True)
    print('SHA256 pinned inputs, stock and fork read only:')
    for s,v in PINS.items():print(s,v)
    eligible,panels,frame,alphabet=load_data();recheck(eligible)
    print('D68 bare ~ 80 draws T=0.85; early first mismatch within 1..40:',len(eligible),'of 40000')
    print('Previous D68, cut1, filed reread, D117 seeds',list(map(len,panels)),'union',len(set.union(*panels)),'unused',len(frame))
    h=Counter(stratum(t) for t in frame.values());print('Frame signs under boxes stock/fork flags',sorted(h.items()),'either',len(frame)-h['00'],'share',round(1-h['00']/len(frame),6))
    print('non-Han in archives:',repr(''.join(sorted(c for c in alphabet if not '\u4e00'<=c<='\u9fff'))),flush=True)
    sys.path.insert(0,str(P('../../tools').resolve()));from common import load,Daughter
    import torch
    torch.set_grad_enabled(False);s=load(threads=1);f=Daughter.load(str(FK.parent))
    assert torch.get_num_threads()==1 and all(z.device.type=='cpu' for m in (s,f) for z in m.W.values())
    assert s.c==f.c and s.vocab==f.vocab and s.W.keys()==f.W.keys() and [k for k in s.W if not torch.equal(s.W[k],f.W[k])]==['bias']
    edits=read(D/'design.json')['edit']; ids=sorted(e['id'] for e in edits);assert len(ids)==16
    assert (s.W['bias']!=f.W['bias']).nonzero().tolist()==[[r,i] for r in range(128) for i in ids]
    for e in edits:
        i=e['id'];assert s.vocab[i]==e['char'] and (s.W['bias'][:,i]==e['old']).all() and (f.W['bias'][:,i]==e['new']).all() and e['new']>e['old']
    print('CPU threads=1; 16 bias columns raised, no other differences. Old cues intersect actual edits:',len(set(CUES)&{e['char'] for e in edits}))
    samples=list(eligible)[:3]+list(eligible)[-3:]
    for k in samples:
        for a,m in enumerate((s,f)):assert m.generate('~',80,temperature=.85,seed=k)==eligible[k][a]
    print('direct stock/fork replay matches',len(samples)*2,'of',len(samples)*2,'on seed pairs',samples)
    put('poem.txt','Stock, seed 20261227, ~ prompt, T=0.85, 80 draws\n'+s.generate('~',80,temperature=.85,seed=20261227)+'\n')
    pins();print('A PASS hashes unchanged',now())
if __name__=='__main__':main()
