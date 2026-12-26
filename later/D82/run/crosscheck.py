"""dpy crosscheck.py, after dpy analyze.py. Counts saved sampler text, independent stdlib implementation.
Also appends the descriptive checks specified in SUPPLEMENT.md to output.txt. No model calls."""
from pathlib import Path
import gzip,hashlib,statistics as st, math,re,struct,json

def sha(b): return hashlib.sha256(b).hexdigest()
root=Path.home()/'Projects/daughter-eim1/weights/daughter-eim1'
w=(root/'model.safetensors').read_bytes()
assert sha(w)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
n=struct.unpack('<Q',w[:8])[0]; info=json.loads(w[8:8+n])['bias']
assert info['dtype']=='F32' and info['shape']==[128,384]
bias=struct.unpack_from('<384f',w,8+n+info['data_offsets'][0])
vocab=json.loads((root/'config.json').read_text())['vocab']
census={v:round(math.exp(b-min(bias)))-1 for v,b in zip(vocab,bias)}
assert [census[c] for c in '的名字']==[1355,269,266]
text=Path('output.txt').read_text().split('\nADDITIONAL CHECKS')[0]
assert 'PASS: all arithmetic checks' in text
assert sha(Path('PREREG.md').read_bytes()) in text
assert sha(Path('analyze.py').read_bytes()) in text
log=[]
def tell(s): log.append(s)
tell('ADDITIONAL CHECKS — exploratory; 2026-12-25 ET; see SUPPLEMENT.md. Independent stored-text recount.')
tell(f"crosscheck.py {sha(Path(__file__).read_bytes())} weights {sha(w)}")
assert 'at least 61 of 64 direction controls' in Path('PREREG.md').read_text()
for cue in ('的','名'):
    line=next(s for s in text.splitlines() if s.startswith(cue+' ') and 'mean cosine=' in s)
    gain=float(re.search(r' loss=([.0-9-]+)',line)[1]); scores=next(s for s in text.splitlines() if s.startswith('controls seed=8202..8265 '+cue+' '))
    vals=list(map(float,scores.split()[3:])); assert len(vals)==64
    beaten=sum(v<gain for v in vals); assert 'beaten='+str(beaten)+'/64' in line
    tell(f'C matched-control check {cue}: {beaten}/64 vs threshold 61/64; pass={beaten>=61}')
for temp in (.85,1.):
    ps={v:math.exp(b/temp) for v,b in zip(vocab,bias) if v!='＊'}
    den=sum(ps.values()); p={v:ps[v]/den for v in '的名字'}
    tell(f"bias-only iid T={temp} P(名)={p['名']:.7f} P(字)={p['字']:.7f} expected 名字 per 80 (79 opportunities)={79*p['名']*p['字']:.7f}")

def get(where,name):
    path=where/f'corpus-{name}.txt.gz'
    assert sha(path.read_bytes()) in text
    with gzip.open(path,'rt',encoding='utf8') as f: ps=[s.rstrip('\n') for s in f]
    assert all(len(s)==81 and s.startswith('~') and '＊' not in s for s in ps)
    return [s[1:] for s in ps]

def per_d(ps,k,top):
    a=[s.count(k) for s in ps]; b=[s.count('的') for s in ps]
    t=sum(a)/sum(b); z=top/census['的']
    se=st.stdev(x-t*y for x,y in zip(a,b))/math.sqrt(len(ps))/st.mean(b)
    return f'{k}/的 {sum(a)}/{sum(b)} = {t:.5f} [{t-1.96*se:.5f}, {t+1.96*se:.5f}] vs training ceiling {top}/{census["的"]} = {z:.5f}'

def tally(ps,arm):
    line=next(s for s in text.splitlines() if s.startswith(f'{arm} n {len(ps)} raw '))
    for key,word in [('D','的'),('M','名'),('Z','字'),('DM','的名'),('MZ','名字'),('DMZ','的名字'),('我','我的名字'),('你','你的名字')]:
        assert ' '+key+'='+str(sum(s.count(word) for s in ps))+' ' in line+' '
    assert ' WORD='+str(sum('名字' in s for s in ps))+' ' in line
    tell(arm+' '+per_d(ps,'的名',census['名'])+' ; '+per_d(ps,'的名字',min(census['名'],census['字'])))

d19=Path('..')/'20261224-wave3-D19'
for a in ('BASE','OFF','T1','T1-OFF'): tally(get(d19,a),'D19 '+a)
sets={a:get(Path('.'),a) for a in ('stock','entry','finish','off','warm','warmD','warmM')}
for a,ps in sets.items():
    tally(ps,a)
    if a in ('entry','warmD','finish','warmM'):
        c='的' if a in ('entry','warmD') else '名'
        for x,y in zip(sets['stock'],ps):
            if x==y: continue
            j=next(i for i in range(len(x)) if x[i]!=y[i]); assert j>0 and x[j-1]==c
    pair=st.mean(s.count('名字') for s in ps)
    reach=st.mean('名字' in s for s in ps)
    tell(f'{a} pairs per containing poem {pair/reach:.4f}, pairs/poem={pair:.6f}, reach={reach:.6f}')
for a in ('entry','finish','off','warm','warmD','warmM'):
    line=next(s for s in text.splitlines() if s.startswith(a+' paired relative loss '))
    for key,k in [('MZ','名字'),('M','名'),('Z','字'),('D','的'),('DMZ','的名字')]:
        u=sum(s.count(k) for s in sets['stock']); v=sum(s.count(k) for s in sets[a]); r=1-v/u
        assert f' {key} {r:.4f} [' in line
    tell(f"{a} pair rate per 100: {100*st.mean(s.count('名字') for s in sets[a]):.3f}; relative loss % " + ' '.join(f"{k}={100*(1-sum(s.count(k) for s in sets[a])/sum(s.count(k) for s in sets['stock'])):.2f}" for k in ('名字','名','字','的名字')))
tell('CROSSCHECK PASS 7 fresh arms, 4 archive arms, 9 text counts each, matched first-splits and 30 free-arm relative losses; hashes matched.')
if 'ADDITIONAL CHECKS' not in Path('output.txt').read_text():
    with open('output.txt','a',encoding='utf8') as f: print('\n'+'\n'.join(log),file=f)
else: assert '\n'.join(log) in Path('output.txt').read_text()
print('\n'.join(log))
