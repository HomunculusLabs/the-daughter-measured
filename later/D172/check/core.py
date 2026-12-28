"""Verification only; no imports from any worker. All paths except output.txt are read-only."""
from pathlib import Path
import sys,os,hashlib,itertools as it, csv, gzip, json, time, re
from collections import defaultdict, Counter
sys.dont_write_bytecode=True
root=Path.cwd(); base=root.parent; orig=base/'20261227-burn-D172'
assert root.name=='20261227-burn-D172-v'
sys.path.insert(0,str(base.parent/'tools'))
from common import load, torch as t, WDIR
from array import array
W=Path(WDIR)/'model.safetensors'
PIN='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
D81=base/'20261225-burn-D81/stock.jsonl.gz'; D53=base/'20261225-wave7-D53/poems.jsonl.gz'
D100=base/'20261225-burn-D100'; D105=base/'20261227-burn-D105'
origout=(orig/'output.txt').read_text(); rows=origout.splitlines()
brief=(orig/'brief.md').read_text(); index=(orig/'index_line.txt').read_text()
S='我你'; N='不沒別'; C='也還又只真再'; B='都就很曾總更'; M=['',*N,*C,*B]; V='想愛疼忘記見唱來去'
G={'blank':[0],'N':[1,2,3],'C':list(range(4,10)),'B':list(range(10,16)),**{m:[i] for i,m in enumerate(M) if m}}
H='。？！\n~'; P='， '; T='時年歲日夜今昨春夏秋冬夕宵昔季午'; L='名聲歌花夢人心字風影雨衣頭髮水雪娘家手身星燈耳舟酒山雲樹蝶淚窗琴紙眼詩情兒女姊妹姐路草木橋門袖江葉'
K='HPTLO'; pron='我你妳她他君汝吾'; parts='呢吧嗎了呀啊嘛啦'; words='時候 歲月 名字 聲音 眼淚 花兒 月亮'.split(); leaves=''.join(w[0] for w in words)+parts
modes=['stock','off','cool']; edge='~\n。，'; dt=t.float64
labels=['Pverb','entry',*['pre'+k for k in K],*['q'+k for k in [*K,'。','HP','pron','T+月天','L-no名聲','L+月天','名聲','時',*words,'strictT','noun4','particleH','H+particleH']]]
def digest(p):
    with open(p,'rb') as h: return hashlib.file_digest(h,'sha256').hexdigest()
def vis(x):return x.replace(' ','␣').replace('\n','⏎') or '∅'
def cat(a):
    if not a:return 'end'
    return next((k for k,c in zip(K,[H,P,T,L]) if a[0] in c),'O')
def jsonl(p):
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt') as f:
        for j in f: yield json.loads(j)
def origline(prefix,*strings,show=False):
    hit=[(j,r) for j,r in enumerate(rows,1) if r.startswith(prefix)]
    assert len(hit)==1,(prefix,len(hit))
    j,r=hit[0]; assert all(s in r for s in strings),(r,strings)
    if show: print('worker L%d'%j,r)
    return r
def start(script,mode='a'):
    sys.stdout=open('output.txt',mode,buffering=1)
    print('\nD172-v',script,time.strftime('%Y-%m-%d %H:%M:%S %z'),'sha256',digest(script),'core.py',digest('core.py'),'PREREG',digest('PREREG.md'))
    print('weights before',digest(W));assert digest(W)==PIN
    t.set_num_threads(1);print('torch',t.__version__,'cpu threads',t.get_num_threads(),'nice',os.nice(0))
def finish():
    print('weights after',digest(W));assert digest(W)==PIN
    print('PASS',sys.argv[0],time.strftime('%Y-%m-%d %H:%M:%S %z'))
def cells():
    # The TSV must be dense, in the *registered* rather than inferred order, with full precision.
    data=array('d')
    with gzip.open(orig/'cells.tsv.gz','rt') as f:
        r=csv.reader(f,delimiter='\t'); assert next(r)==['mode','X','S','slot','V',*labels]
        for i,(mode,x,s,a,v) in enumerate(it.product(modes,range(384),S,M,V)):
            rr=next(r);assert rr[:5]==[mode,str(x),s,vis(a),v]
            assert len(rr)==5+len(labels)
            data.extend(map(float,rr[5:]))
        assert next(r,None)==None
    z=t.frombuffer(data,dtype=dt).reshape(3,384,2,16,9,len(labels))
    assert t.isfinite(z).all() and z.min()>=0 and z.max()<=1
    for sel in (slice(2,7),slice(7,12)):assert abs(z[...,sel].sum(-1)-1).max()<1e-12
    print('cells.tsv.gz rows',i+1,'columns checked',len(labels),'values',z.numel(),'labels dense; pre and q sums ok')
    return z
