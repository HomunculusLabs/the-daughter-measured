"""Internal numerical cross-checks for D26-repl (not a publication review).
Run dpy check.py when the analyses are done. Import no study modules.
"""
import sys
sys.dont_write_bytecode=True
import hashlib, math, csv, gzip, json, re
from collections import Counter,defaultdict
from pathlib import Path
from copy import copy
import torch
here=Path(__file__).resolve().parent
assert here==Path.cwd()
sys.path.insert(0,str(here.parents[1]))
from tools.common import load,WDIR
from daughter import rms_norm

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clean(c): return {'\n':'⏎',' ':'␣'}.get(c,c)
def readtab(p):
    with open(p,encoding='utf8') as fp: return list(csv.DictReader(fp,delimiter='\t'))
def corpus(p):
    with gzip.open(p,'rt',encoding='utf8') as f: return [json.loads(x) for x in f]
def log(*args):
    print(*args,flush=True)
    print(*args,file=fp,flush=True)

def pins():
    w=digest(Path(WDIR)/'model.safetensors')
    p=digest('PREREG.md')
    assert w=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert p=='629394c3ca9fd8049425a1d47691795b1fc7cf8072e7df114bf3ef24a5829634'
    log('weights',w,'prereg',p)

def diverg(p,q):
    mids={k:p[k]+q[k] for k in p.keys()|q.keys()}
    return .5*sum(v*math.log2(2*v/mids[k]) for a in (p,q) for k,v in a.items())

def pdf(a):
    return Counter({k:v/a.total() for k,v in a.items()})

def stream(words,arm):
    after=defaultdict(Counter); before=defaultdict(Counter); labels=Counter()
    groups=defaultdict(list)
    people=set('你妳我他她吾汝君自人誰兒女童姊姐娘妹')
    for w in words:
        assert w[0]=='~' and len(w)==81 and '＊' not in w
        for i,c in enumerate(w[1:],1):
            f=w[i-1]; before[c][f]+=1
            for direction,neighbor in (('before',f),('after',w[i+1:i+2])):
                if not neighbor: continue
                z=groups[c,direction]
                if not z or z[-1][0]==200:
                    if len(z)==40: continue
                    z.append([0,Counter()])
                z[-1][0]+=1; z[-1][1][neighbor]+=1
            if i==80: continue
            r=w[i+1]; after[c][r]+=1
            if c=='疼':
                if f in '頭手身眼髮': key='ache'
                elif r in people or r=='愛' or (r in '了著過' and w[i+2:i+3] in people): key='cherish'
                elif f=='心' or (f not in people and r in '~。，？！\n 了嗎呢啊呀嘛吧啦麼'): key='ache'
                else: key='unclear'
                labels[key]+=1
    obs=Path('analysis-'+arm+'.txt').read_text()
    assert f"CHERISH / ACHE / UNCLEAR {labels['cherish']} / {labels['ache']} / {labels['unclear']}" in obs
    assert labels.total()==after['疼'].total()
    for c in '疼愛':
        assert f"{c} wrote {before[c].total()} in" in obs
        assert f"你 {after[c]['你']}/{after[c].total()} {after[c]['你']/after[c].total():.1%}" in obs
    nv=readtab(arm+'-neighbors.tsv')
    for c in '疼愛':
        for tag,ct in [('prev_',before),('next_',after)]:
            assert Counter({row['char']:int(row[tag+c]) for row in nv})==Counter({clean(k):v for k,v in ct[c].items()})
    scores=readtab(arm+'-ranks.tsv')
    cs=[c for c in after if c not in '~愛' and after[c].total()>=200]
    assert len(scores)==len(cs)
    for side,key,cts in [('before','prev',before),('after','next',after)]:
        goal=pdf(cts['愛']); js={}
        for c in cs:
            d=[diverg(pdf(ct),goal) for n,ct in groups[c,side] if n==200]
            js[clean(c)]=sum(d)/len(d)
        dist=max(abs(float(row[key+'_js'])-js[row['token']]) for row in scores)
        rank=sorted(js,key=js.get).index('疼')+1
        assert dist<1e-11 and f'{side} JS bits rank {rank} of {len(cs)}' in obs
        log('PASS',arm,side,'JS across',len(cs),'tokens max difference',dist,'rank 疼',rank)
    log('PASS',arm,len(words),'plain-string neighboring and sense counts',labels)

def score_single(m,w,k,chg=None):
    ids=torch.tensor([m.encode(w[:k+1])])
    mm=copy(m)
    if chg is not None:
        mm.embed=m.embed.clone(); mm.embed[m.id['疼']]=chg
    cache={}
    p=mm.forward(ids,cache=cache)[0,-1].exp()
    # An independent vocabulary calculation from the residual stream, no
    # subtracting pointer mass. Use attention patterns and MLP from stock.
    z=mm.embed[ids]
    for layer in (0,1):
        prefix=f'layers.{layer}.'
        h=rms_norm(z); terms=[]
        for head in (0,1):
            name=prefix+f'heads.{head}'
            terms.append((cache[name] @ (h @ mm.W[name+'.v'].T)) @ mm.W[name+'.o'].T)
        z=z+sum(terms)+cache[prefix+'mlp']@mm.W[prefix+'second'].T
    voc=(rms_norm(z[0,-1])@mm.unembed.T + mm.W['bias'][k]).softmax(0)
    return p,voc

def check_sites(m,words,start,arm):
    sites=readtab(arm+'-sites.tsv'); people=m.encode('你妳我他她吾汝君自人誰兒女童姊姐娘妹')
    assert len(set(row['seed'] for row in sites))==len(sites)
    sel=[]
    for i,w in enumerate(words):
        for match in re.finditer('疼',w):
            if 2<=match.start()<80: sel.append((start+i,match.start()))
    rng=torch.Generator().manual_seed(20261224 if arm=='anchor' else 172603)
    sample={}
    for priority,(seed,k) in sorted(zip(torch.rand(len(sel),generator=rng).tolist(),sel)):
        sample.setdefault(seed,k)
    assert [(int(r['seed']),int(r['position'])) for r in sites]==list(sample.items())[:300]
    j=m.id['疼']; base=m.embed[j]; ds=m.W['descriptors']; own=m.W['input.word'][:,j]
    def without(rows):
        # Subtraction from stock instead of constructing the new input anew.
        return base-sum((ds[i,j]-ds[i,m.id['~']])*m.W['input.meaning'][:,i] for i in rows)
    biggest=0.; calls=0
    for row in sites[::23]+[sites[-1]]:
        w=words[int(row['seed'])-start]; k=int(row['position'])
        assert w[k]=='疼'
        def person(x): return float(x[people].sum())
        p=score_single(m,w,k)[0]; calls+=1
        biggest=max(biggest,abs(person(p)-float(row['stock_person'])))
        for key,v in {'OWN':base-own,'LOVE':without([10,11]),'HURT':without([31,45,87])}.items():
            pp=score_single(m,w,k,v)[0]; calls+=1
            biggest=max(biggest,abs(100*person(pp-p)-float(row['pp_'+key])),abs(50*float((pp-p).abs().sum())-float(row['tv_pp_'+key])))
        for x in '頭眼髮身手我你妳心':
            for c in '愛疼':
                prob=score_single(m,w[:k-1]+x+c,k)[0]; calls+=1
                biggest=max(biggest,abs(person(prob)-float(row[x+c])))
    assert biggest<1e-10
    log('PASS',arm,len(sites),'selected sites and',calls,'stock single-prefix comparisons. Max discrepancy',biggest)

def challenge_audit(m,words,start):
    rows=readtab('challenge-sites.tsv')
    bank=m.W['input.word']; pt=m.id['疼']; ignore=m.encode('你妳我他她吾汝君自人誰兒女童姊姐娘妹')
    def pdf2(x,ignore=()):
        return pdf(Counter({i:v for i,v in enumerate(x.tolist()) if i not in ignore}))
    chk={}; by=defaultdict(list)
    for row in rows:
        k=int(row['pos']); num=int(row['seed'])-start
        assert k==1+num%64
        by[row['token']].append(row)
        if num in (0,17,31,51,63,511): chk.setdefault(num,{})[row['token']]=row
    counts=readtab('challenge.tsv')
    assert len(rows)==len(by)*512 and len(counts)==len(by)+1
    assert set(by)=={m.vocab[i] for i,x in enumerate(m.W['descriptors'][79]) if float(x)>0}
    for field in ['person','js_full','js_vocab','js_outside','own_js']:
        for r in counts:
            c=r['token']
            if not r[field] or c=='zero': continue
            assert len(by[c])==512
            assert abs(sum(float(x[field]) for x in by[c])/512-float(r[field]))<1e-11
    biggest=0; calls=0
    for num,obs in chk.items():
        k=1+num%64; text=words[num][:k]
        if '疼' in text: continue # use simple global lookup for donor check
        p,v=score_single(m,text+'愛',k)
        for c,r in obs.items():
            pp,vv=score_single(m,text+c,k); calls+=1
            comp={'person':float(pp[ignore].sum()),'js_full':diverg(pdf2(p),pdf2(pp)),
                'js_vocab':diverg(pdf2(v),pdf2(vv)),'js_outside':diverg(pdf2(v,ignore),pdf2(vv,ignore))}
            if c!='愛':
                donor=bank[:,m.id[c]]
                new=m.W['input.meaning']@m.W['descriptors'][:,pt]+donor/donor.norm()*bank[:,pt].norm()
                alt=score_single(m,text+'疼',k,new)[1]; calls+=1
                comp['own_js']=diverg(pdf2(v),pdf2(alt))
            biggest=max(biggest,max(abs(val-float(r[name])) for name,val in comp.items()))
    assert calls>200 and biggest<1e-10
    log('PASS matched panel',len(rows),'rows aggregated, direct readout subset',calls,'largest difference',biggest)

@torch.inference_mode()
def main():
    pins()
    m=load(threads=1)
    combined=Path('output.txt').read_text()
    assert combined.rstrip().endswith('END fresh analysis') and 'PHASE 1 ANCHOR PASS' in combined
    assert Path('anchor.pass').read_text().strip()==digest('analysis-anchor.txt')
    for p in ('sample.py','analyze.py'):
        assert combined.count(digest(p))>=2
    # Dated correction: preserve provenance of the old version in the anchor;
    # clean replays can also run the corrected version in both arms.
    anch=Path('analysis-anchor.txt').read_text(); fresh=Path('analysis-fresh.txt').read_text()
    assert digest('probe_anchor_v1.py')=='3ec7180f62eb2b18762f5f689f1c9322d1439a0df108432405892155fbfac1f3'
    assert digest('probe_anchor_v1.py') in anch or digest('probe.py') in anch
    assert all(digest(p) in fresh for p in ('probe.py','panel.py','ADDENDUM.md'))
    assert 'descriptor ON 疼 10,11,31,45,79,87' in anch and 'descriptor ON 疼 10,11,31,45,79,87' in fresh
    assert 'descriptor ON 愛 9,10,11,79,80,81,83,86,90,94' in fresh
    for arm,start in [('anchor',26000001),('fresh',1726030001)]:
        f=arm+'.jsonl.gz'; assert digest(f) in combined
        words=corpus(f); assert len(words)==20000
        if arm=='anchor': assert words==corpus('../20261224-wave4-D26/corpus.jsonl.gz')
        for i in [119,1437,2867,6110,10924,17512,19441,19999]:
            assert m.generate('~',n=80,temperature=.85,seed=start+i)==words[i]
        log('PASS',arm,'additional stock poems 8/8')
        stream(words,arm)
        check_sites(m,words,start,arm)
        if arm=='fresh': challenge_audit(m,words,start)
    assert Path('poem.txt').read_text()==m.generate('~',n=80,temperature=.85,seed=20261225)
    log('PASS ritual seed')
    pins()
    log('INTERNAL NUMERICAL CHECKS PASS')

if __name__=='__main__':
    with open('check.txt','w',encoding='utf8') as fp:
        main()
