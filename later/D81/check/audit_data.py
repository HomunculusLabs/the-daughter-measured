"""D81-v: independent model replay, timing/prefix audit and event extraction.
From this run directory only, dpy audit_data.py. No imports from D81 or D51.
"""
import sys
sys.dont_write_bytecode=True
import os, gzip, zlib, json, re, hashlib, random, time, math
from pathlib import Path
from collections import Counter, defaultdict
from itertools import pairwise
here=Path.cwd(); assert here.name=='20261225-burn-D81-v'
runs=here.parent
child=runs/'20261225-burn-D81'; old=runs/'20261225-wave7-D51'; archive=runs/'20261224-wave5-D42'
sys.path.insert(0,str(runs.parent))
log=Path('data.log').open('w',buffering=1)
def say(*a): print(*a,file=log);print(*a,flush=True)
def sha(f):
    with f.open('rb') as r: return hashlib.file_digest(r,'sha256').hexdigest()
try:
    from tools.common import load,WDIR,torch
    wt=Path(WDIR)/'model.safetensors'; prereg=here/'PREREG.md'
    start=[sha(p) for p in (wt,prereg,child/'PREREG.md')]
    say('D81-v start',time.strftime('%F %T %Z'),'stock, verifier PREREG, D81 PREREG',*start)
    assert start==['7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90','58c110e7d89ba75ce226a2f99a16897eed49e5b225552871176bedaef8b538b7','462f5c50472ef12bf68d611745a81499f88eafc4361df7e550f159047a7ca9a6']
    m=load(threads=1)
except Exception as e:
    say('blocked:',e); raise
torch.set_grad_enabled(False); torch.set_default_dtype(torch.float64)
say('Stock CPU',m.embed.device,'threads',torch.get_num_threads(),'nice',os.nice(0),'torch',torch.__version__)
assert str(m.embed.device)=='cpu' and torch.get_num_threads()==1 and os.nice(0)==15
source=(child/'output.txt').read_text()
oldfiles=[(old/'poems-fresh.jsonl.gz',5100001),(archive/'poems-on.jsonl.gz',4200001),(archive/'poems-fresh-on.jsonl.gz',4210001)]
meta=json.loads((child/'sample.json').read_text()); fresh=child/'stock.jsonl.gz'
for f in [child/n for n in ('PREREG.md','TIME-CONTINGENCY.md','prepare.py','analyze.py','power.py','timed.py','recount.py','swap.py','stock.part','poem.txt')]+[fresh,wt]+[f for f,_ in oldfiles]:
    digest=sha(f); assert digest in source
    say('SHA256 confirmed',f.name,digest)
assert source.startswith((child/'prepare.log').read_text()) and 'BLOCKED' not in source
assert sha(child/'prepare.log')==meta['log_sha'] and sha(child/'prepare.py')==meta['prep_sha'] and sha(child/'stock.part')==meta['partial_sha'] and sha(fresh)==meta['sha256']
clock=['PREREG.md','prepare.py','TIME-CONTINGENCY.md','timed.py','analyze.py','prepare.log','stock.part','stock.jsonl.gz','sample.json','output.txt','brief.md']
mt=[(child/x).stat().st_mtime for x in clock];assert mt==sorted(mt)
say('mtime ordering, not proof of blindness:',', '.join(f'{k} {time.strftime("%T",time.localtime(t))}' for k,t in zip(clock,mt)))
assert time.strftime('%H:%M',time.localtime((child/'stock.part').stat().st_mtime))=='19:58'
assert re.findall('progress (\\d+) stock',source)[-1]=='100000'
# Reconstruct from the interrupted compressed stream, checking newline-terminated bytes directly.
z=zlib.decompressobj(16+zlib.MAX_WBITS); parts=z.decompress((child/'stock.part').read_bytes())+z.flush()
complete=parts.count(b'\n'); n=complete-(complete%1000); prefix=gzip.decompress(fresh.read_bytes())
assert prefix.count(b'\n')==n and parts.startswith(prefix) and prefix.endswith(b'\n')
assert n==meta['n'] and complete==meta['complete'] and meta['timed'] and 90000<=n<120000 and meta['first']==81000001
say(f'Clock note matched 19:58 branch; {complete} complete newline records; byte-for-byte retained first {n} ({n:,}), omit {complete-n}. Registered minimum 120000 (120,000) missed; no swap. D51 multiple {n/30000:.2f}.')
del prefix,parts
# The unit marks are in the UNNORMALIZED D15 sheet. Check the forward transform as well as maxima.
abc=[c for c in m.vocab if '\u4e00'<=c<='\u9fff']; idc={c:i for i,c in enumerate(abc)}; k=len(abc)
assert k==376 and set(m.vocab)-set(abc)==set(' ＊~。，？！\n')
rawdesc=m.W['descriptors'][96:]; sv=torch.zeros_like(rawdesc)
labels=[115 if c in '兒而耳二' else 96+int(rawdesc[:19,m.id[c]].argmax()) for c in abc]
fromsheet={}
for ln in (runs/'20261224-wave2-D15/sheet.tsv').read_text().splitlines()[1:]:
    c,_,_,terms=ln.split('\t')
    if c in idc:
        hits=[int(r) for r,x in (t.split(':') for t in terms.split()) if 96<=int(r)<115 and float(x)==1]
        assert len(hits)<=1
        fromsheet[c]=hits[0] if hits else 115
        for item in terms.split():
            r,x=item.split(':');sv[int(r)-96,m.id[c]]=float(x)
    else:sv[-1,m.id[{'⏎':'\n','␣':' '}.get(c,c)]]=1
assert dict(zip(abc,labels))==fromsheet
vec=sv-sv[:,m.encode(''.join(abc)+'~')].mean(1,keepdim=True)
centered=torch.nn.functional.normalize(vec,dim=0)/2
err=float((centered-centered.mean(1,keepdim=True)-rawdesc).abs().max())
say('D15 -> stored sound descriptors max absolute error',err)
assert err<1e-7
row=lambda r: ''.join(c for c,x in zip(abc,labels) if x==r)
assert set(row(115))==set('兒而耳二') and set(row(108))==set('音君心新今金盡雲琴親信尋')
say('Full marks vs D15',len(fromsheet),'agree. row 108:',row(108),'= 音君心新今金盡雲琴親信尋; er:',row(115))
# Whole-string scan of eligible lexemes immediately before delimiters or tilde events. Unfinished tail has no match.
last=re.compile(r'([\u4e00-\u9fff])(?=[ ，]*[。？！~\n])|~')
def scan(s):
    seq=[];st=0
    for match in last.finditer(s):
        c=match[1]
        if c:seq.append((st,idc[c]))
        else:st+=1
    return seq
example=scan('~我， 音。君？音！~心。心。\n音~君 心。君')
assert ''.join(abc[c] for _,c in example)=='音君音心心音心'
trio={idc[c] for c in '音君心'}
valid=set(m.vocab)-{'＊'}
seen_poems=set()
def replay(path,seed,size,indices,cohort):
    hits=0; matched=0; overlap=0
    with gzip.open(path,'rt',encoding='utf8') as file:
        for i,ln in enumerate(file):
            text=json.loads(ln); assert len(text)==81 and text[0]=='~' and valid.issuperset(text)
            if cohort=='old': seen_poems.add(text)
            elif text in seen_poems:overlap+=1
            if i in indices:
                assert m.generate('~',80,temperature=0.85,seed=seed+i)==text,(path,i)
                matched+=1
                if i in {(size-1)*j//15 for j in range(16)}:hits+=1
            yield text
    assert i+1==size and matched==len(indices)
    say('generate() ~ + 80 temp 0.85, pointer on, id 1 masked',path.name,f'seeds {seed}..{seed+size-1}; {matched}/{len(indices)} exact')
    if cohort=='fresh':
        say(f'Original timed spread {hits}/16; extra fresh checks {matched-hits}; verbatim overlap with discovery {overlap}.')
        assert hits==16

def compute(stream,sz,name):
    blocks=sz//100; hx=[[0]*k for _ in range(blocks)]; hy=[[0]*k for _ in range(blocks)]
    byrow=[[0]*20 for _ in range(blocks)]; tri=[[0]*3 for _ in range(blocks)]
    cnt=Counter(); ct=Counter(); allends=Counter(); dyads=Counter(); raw=Counter()
    ctrl=defaultdict(lambda:[[0.,0.,0.] for _ in range(blocks)])
    for p,text in enumerate(stream):
        b=p//100; ls=scan(text); cnt['lines']+=len(ls); allends.update(a for _,a in ls)
        used={}; found=False
        for pos,((s,x),(t,y)) in enumerate(pairwise(ls)):
            if s!=t:continue
            cnt['adjacent']+=1
            if x==y:cnt['identical']+=1;continue
            raw[x,y]+=1; key=min(x,y)*k+max(x,y)
            first=key not in used; r=labels[x]; hit=r==labels[y]
            # Re-evaluate distance controls on exactly qualifying anchors. Extra test: relax only the deduplication.
            if r in (108,110):
                for ctrlname,alts in [('far',[a for j,(h,a) in enumerate(ls) if a!=x and abs(j-pos)>2]),('stanza',[a for j,(h,a) in enumerate(ls) if a!=x and h==s and abs(j-pos)>1])]:
                    if not alts:continue
                    f=sum(labels[a]==r for a in alts)/len(alts)
                    for rule in (['kept','raw'] if first else ['raw']):
                        ar=ctrl[r,ctrlname,rule][b]; ar[0]+=1; ar[1]+=hit; ar[2]+=f
            if not first:continue
            used[key]=(x,y); hx[b][x]+=1; hy[b][y]+=1; dyads[x,y]+=1
            if hit:
                byrow[b][r-96]+=1
                if r==108:
                    found=True; tri[b][int(x in trio)+int(y in trio)]+=1
        cnt['hit_poems']+=found
    assert p+1==sz; N=dyads.total();cnt['N']=N;cnt['poems']=sz
    say(name,'full census',dict(cnt),'raw',raw.total(),'dedup removed',raw.total()-N)
    def matrix(hist):
        out=torch.zeros(k,k)
        u,v=zip(*hist);out[list(u),list(v)]=torch.tensor(list(hist.values()),dtype=torch.float64)
        assert out.diag().sum()==0 and out.sum()==hist.total();return out
    O=matrix(dyads); R=matrix(raw)
    X=torch.tensor(hx,dtype=torch.float64); Y=torch.tensor(hy,dtype=torch.float64)
    assert (X.sum(0)==O.sum(1)).all() and (Y.sum(0)==O.sum(0)).all()
    def expect(o):
        prod=torch.outer(o.sum(1),o.sum(0)); prod.fill_diagonal_(0); return prod*(o.sum()/prod.sum())
    E=expect(O); RE=expect(R)
    ix=[i for i in range(k) if labels[i]==108]
    H=lambda o,g=ix: o[g][:,g].sum().item()
    h=H(O); e=H(E);assert h==sum(q[12] for q in byrow)
    say(f'{name} row 108 {h:.0f} vs {e:.9f} ({e:.6f}, {e:.2f}), tilt {h/e:.9f} ({h/e:.3f}, {h/e:.2f})')
    say('Top 108 line-ends:',[(abc[i],allends[i]) for i in sorted(ix,key=lambda a:-allends[a])]);assert set(sorted(ix,key=lambda a:-allends[a])[:3])==trio
    twin=[idc[c] for c in '君音']; h2=H(O,twin);e2=H(E,twin)
    say(f'君音 {h2:.0f} vs {e2:.3f}, 音君心 internal {H(O,list(trio)):.0f}, others {h-H(O,list(trio)):.0f}')
    x,y=O.sum(1),O.sum(0); alt=sum(float(x[i]*(y[ix].sum()-y[i])/(N-y[i])) for i in ix)
    say(f'Conditional E={alt:.2f} tilt {h/alt:.3f}; repeated included {H(R):.0f} vs {H(RE):.2f}, tilt {H(R)/H(RE):.3f}')
    say(f'Rate {100*h/N:.4f}% vs {100*e/N:.4f}%, excess {(h-e)*1000/sz:.3f} per 1000; hit poems {cnt["hit_poems"]} ({100*cnt["hit_poems"]/sz:.3f}%).')
    rr=[i for i in range(k) if labels[i]==110];say(f'110 {H(O,rr):.0f} vs {H(E,rr):.6f}, tilt {H(O,rr)/H(E,rr):.3f}')
    for (r,dist,rule),tab in ctrl.items():
        a,b0,c=torch.tensor(tab).sum(0).tolist();g=[i for i in range(k) if labels[i]==r]
        denom=(O if rule=='kept' else R)[g].sum().item()
        say(f'{r} {dist} {rule}: {a:.0f}/{denom:.0f}, next {b0:.0f} ({100*b0/a:.3f}%) vs alt {100*c/a:.3f}% ratio {b0/c:.5f} ({b0/c:.3f}, {b0/c:.2f})')
    if name=='D51':
        assert [cnt[k0] for k0 in ['lines','adjacent','identical','N']]==[450711,316418,52375,238701]
        assert (h,round(e,6),H(O,list(trio)),H(O,rr),round(H(E,rr)))==(232,147.494725,127,407,282)
        assert int(x[ix].sum())==7905 and round(h/e,2)==1.57
        _,near,far=torch.tensor(ctrl[108,'far','kept']).sum(0).tolist();assert round(near/far,2)==1.15
        say('D51 gates PASS')
        return
    s=json.loads((child/'summary.json').read_text());assert all(cnt[key]==s[key] for key in cnt)
    assert s['hits']==h and math.isclose(e,s['E'],rel_tol=1e-12) and math.isclose(s['tilt'],h/e,rel_tol=1e-12)
    say('D81 census vs summary.json PASS. Pair count formatted',f'{N:,}')
    torch.save(dict(abc=abc,labels=labels,obs=O,exp=E,X=X,Y=Y,hits=torch.tensor(byrow,dtype=torch.float64),trio=torch.tensor(tri,dtype=torch.float64),ctrl={key:torch.tensor(v) for key,v in ctrl.items()}),'counts.pt')

def discovery():
    for f,s in oldfiles: yield from replay(f,s,10000,{1357*j for j in range(8)},'old')
compute(discovery(),30000,'D51')
assert (child/'poem.txt').read_text()==m.generate('~',80,temperature=.85,seed=20261225)+'\n'
say('D81 ritual 20261225 exact')
idx={(n-1)*j//15 for j in range(16)}; idx.update(random.Random(818181).sample(range(n),16))
compute(replay(fresh,meta['first'],n,idx,'fresh'),n,'D81')
assert [sha(p) for p in (wt,prereg,child/'PREREG.md')]==start
say('D81-v data gates PASS; unchanged',*start,time.strftime('%F %T %Z'))
