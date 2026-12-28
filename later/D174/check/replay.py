"""D174 verification. All paths are read-only except local output.txt. Run with dpy."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import Counter,defaultdict
import hashlib, random, itertools, json, csv, statistics, gzip, os, time, math, copy
from datetime import datetime
import torch
sys.path.insert(0,str(Path('../../tools').resolve()))
from common import load, WDIR
assert Path.cwd().name=='20261227-burn-D174-v'
A=Path('../20261227-burn-D174')
OUT=Path('output.txt')
F=Path(WDIR)/'model.safetensors'
start=time.monotonic()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def log(*args):
    print(*args,flush=True)
    with OUT.open('a') as f:print(*args,file=f)
def tsv(name):
    with (A/name).open() as f:return list(csv.DictReader(f,delimiter='\t'))
def when():return datetime.now().astimezone().isoformat(timespec='seconds')
def validate_sources():
    receipt=(A/'output.txt').read_text()
    saved={p:sha(p) for p in [F,F.with_name('config.json'),Path('PREREG.md'),Path(__file__),*sorted(A.iterdir())]}
    for p,x in saved.items():
        log('pin',p,x)
        if p.name in ('PREREG.md','analyze.py','model.safetensors','config.json') and p!=Path('PREREG.md'):
            for phase in ('before','after'):assert f'{phase} {p.name} sha256 {x}' in receipt
        if p.name in ('poem.txt','blocks.tsv','trials.jsonl.gz','pair_means.tsv','templates.jsonl','intervals.tsv'):
            assert f'artifact {p.name} {x}' in receipt
    assert saved[F]=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert saved[A/'receipts.py'] in receipt
    pre=(A/'PREREG.md').read_bytes().split(b'### 2026-12-27')[0]
    orig=hashlib.sha256(pre.rstrip()+b'\n').hexdigest()
    log('registration stripped to initial text',orig,'matches recorded:',orig in (A/'PREREG.md').read_text())
    for x in ('PREREG.md','analyze.py','output.txt','blocks.tsv','templates.jsonl','trials.jsonl.gz','brief.md'):
        s=(A/x).stat(); log(x,'mtime',datetime.fromtimestamp(s.st_mtime).astimezone().isoformat())
    return saved

def design():
    global counts, han, signs, card, lab, nearest, groups, similarity
    counts=[round(math.exp(x)*(57714/384))-1 for x in W['bias'][0].tolist()]
    assert min(counts)==0 and sum(counts)==57330
    han=[i for i,c in enumerate(m.vocab) if '\u4e00'<=c<='\u9fff' and counts[i]>0]
    signs=m.encode('~。\n？！， ')
    lab=lambda ids:m.decode(ids).replace('\n','⏎').replace(' ','␣')
    card=list(map(tuple,W['descriptors'].t().tolist()))
    classes=defaultdict(list)
    for i,cc in enumerate(card):
        if i!=1: classes[cc].append(i)
    twins=[set(v) for v in classes.values() if len(v)>1]
    assert len(twins)==3 and all(set(ids) in twins for ids in [m.encode('裏裡'),signs[:5],signs[5:]])
    H=set(han)-set(m.encode('裏裡'))
    dot=(W['descriptors'].t()@W['descriptors']).tolist()
    def similarity(i,j):return dot[i][j]/math.sqrt(dot[i][i]*dot[j][j])
    cutoff=statistics.median(similarity(*p) for p in itertools.combinations(han,2))
    E=set()
    for x in H:
        mx=max(similarity(x,y) for y in H-{x})
        E.update(tuple(sorted((x,y))) for y in H-{x} if mx-similarity(x,y)<=1e-12)
    nearest=sorted(E,key=lambda e:(-similarity(*e),e))
    def choose(pair,choices):
        for other in choices:
            if set(pair)&set(other):continue
            possible=[]
            for b in pair:
                a=sum(pair)-b
                for d in other:
                    c=sum(other)-d
                    if max(similarity(a,d),similarity(c,b))>cutoff:continue
                    ratio=max(counts[b]/counts[d],counts[d]/counts[b])
                    if ratio<=1.10:possible.append((ratio,a,b,c,d))
            if possible:return min(possible)[1:]
    remaining=nearest[:]; main=[]
    while remaining and len(main)<36:
        xy=remaining.pop(0); pick=choose(xy,remaining)
        if pick:
            main.append(pick);remaining=[p for p in remaining if not set(p)&set(pick)]
    exact=[choose(tuple(m.encode('裏裡')),nearest)]
    sign=[tuple(signs[int(j)] for j in code) for code in ['0123','0214','0324','0413','1234']]
    groups={'main':main,'exact':exact,'sign':sign,'punct':[tuple(signs[5:]+signs[:2])]}
    allblocks=tsv('blocks.tsv');assert len(allblocks)==sum(map(len,groups.values()))
    assert len({(b['panel'],b['block']) for b in allblocks})==len(allblocks)
    for row in allblocks:
        c=groups[row['panel']][int(row['block'])]
        assert tuple(int(row[x]) for x in 'ABCD')==c and row['AB']+row['CD']==lab(c)
        assert tuple(int(row['n'+x]) for x in 'ABCD')==tuple(counts[i] for i in c)
        a,b,k,d=c
        assert abs(float(row['matchRatioBD'])-max(counts[b]/counts[d],counts[d]/counts[b]))<1e-12
        for tag,u,v in [('AB',a,b),('CD',k,d),('AD',a,d),('CB',k,b)]:assert abs(similarity(u,v)-float(row['cos'+tag]))<1e-12
    near=[e for v in main for e in (v[:2],v[2:])]; far=[(v[i],v[3-i]) for v in main for i in (0,2)]
    assert len({u for e in near for u in e})==len(main)*4 and Counter(sum(near,()))==Counter(sum(far,()))
    log('bias sum',sum(counts),'positive Han',len(han),'full card duplicates',[lab(sorted(s)) for s in twins],'non-twin Han',len(H),'nearest candidates',len(E),'median %.6f'%cutoff)
    log('blocks.tsv exact rerun',len(allblocks),'main',len(main),'distinct cues',len(set(sum(near,()))),'largest change ratio %.6f'%max(max(counts[b]/counts[d],counts[d]/counts[b]) for a,b,c,d in main))
    for name,ls in [('nearest',near),('distant',far)]:
        v=[similarity(*e) for e in ls];log(name,'pairs',len(v),'min mean max',*(f'{x:.6f}' for x in (min(v),statistics.mean(v),max(v))),'same first 96',sum(card[x][:96]==card[y][:96] for x,y in ls),'full rows',len(card[0]))
    log('twin and control',lab(exact[0]),[counts[a] for a in exact[0]])

def templates():
    live=[json.loads(x) for x in (A/'templates.jsonl').read_text().splitlines()];assert len(live)==256
    rng=random.Random(174000);out=[]
    for i in range(256):
        if not i%4:
            orientation=[(False,False),(False,True),(True,False),(True,True)];rng.shuffle(orientation)
        seed=2717400000+i
        seq=m.encode(m.generate('~',n=79,seed=seed,temperature=.85)[1:])
        assert len(seq)==79 and 1 not in seq
        pairs=[(a,b) for a in range(4,69) if seq[a] in han for b in range(a+6,69) if seq[b] in han]
        a,b=rng.choice(pairs); c=a+(-2 if rng.randrange(2)==0 else 2);d=b+(-2 if rng.randrange(2)==0 else 2)
        flip,flip2=orientation[i%4]; cols=([b,a] if flip else [a,b])+([d,c] if flip2 else [c,d])
        assert live[i]==dict(seed=seed,ids=seq,targets=cols) and len({j-k for j in cols for k in [0,1]})==8
        out.append((seq,cols))
    assert m.generate('~',n=80,temperature=.85,seed=20261227)==(A/'poem.txt').read_text()
    log('stock generate exact templates',len(out),'main',64,'seeds',live[0]['seed'],live[-1]['seed'],'unique',len(set(tuple(x) for x,p in out)),'and poem 20261227 exact')
    return out

def layout(i,group_no,block,base,cues):
    seq,cols=base
    r=random.Random(174001+i)
    allowed=[u for u in han if u not in cues];chosen=[]
    for _ in range(3):
        options=[u for u in seq if u in allowed and u not in chosen]
        assert options,'unexpected fallback';chosen.append(r.choice(options))
    y,x,z=chosen; expected=seq[:];changed=0
    for p,tok in zip(cols,(y,y,x,z)):
        expected[p-1:p+1]=[-1,tok]
    for j,t in enumerate(expected):
        if t in cues:
            pool=allowed
            if t in signs:
                pool=[u for u in signs if u not in cues]
                pool=[u for u in pool if card[u]==card[t]] or pool
            expected[j]=r.choices(pool,[counts[u] for u in pool])[0];changed+=1
    rr=random.Random(175000+100*group_no+block)
    for _ in range(i//8+1):flip=rr.randrange(2)
    return expected,cols,changed,bool(flip ^ ((i//4)%2))

def setup():
    global V,word,given,span,resid,cut
    V=m.embed;word=W['input.word'].t();given=W['descriptors'].t()@W['input.meaning'].t()
    assert (V-word-given).abs().max()<1e-12
    U,S,_=torch.linalg.svd(W['descriptors'].t(),full_matrices=False)
    rank=int(torch.linalg.matrix_rank(W['descriptors']))
    log('vocabulary-space descriptor rank',rank,'smallest singular value',float(S.min()))
    U=U[:,:rank];span=(U@U.T)@V;resid=V-span
    cut=copy.copy(m);cut.W={**W,'pointer.k':W['pointer.k'].clone()};cut.W['pointer.k'][:64].zero_()

def norm(z):return torch.nn.functional.rms_norm(z,(128,),eps=1e-6)
def mlp(z,l):
    u=norm(z)@W[f'layers.{l}.first'].T
    return z+u.clamp_min(0)@W[f'layers.{l}.second'].T

def replay(ids,slots):
    # Independent prefix plus 4 incremental one-token continuations. Never place alternatives in one history.
    n=len(ids); ar=torch.arange(n)[:,None]
    prefix=ids[:,:79]; end=ids[:,79:]
    targets=torch.cat([slots,slots-1],dim=1)
    past,cont=V[prefix],V[end]
    for l in [0,1]:
        px,ex=norm(past),norm(cont)
        if l: past=past[ar,targets]
        for h in [0,1]:
            stem=f'layers.{l}.heads.{h}.'
            q,k,v,o=(W[stem+s].T for s in 'qkvo');pos=W['position.'+str(h)]
            # project the two halves of a delayed key from independently chosen inputs
            ka=px@k[:,:64];kb=px@k[:,64:]
            keys=torch.cat((torch.nn.functional.pad(ka[:,:-1],(0,0,1,0)),kb),2)
            values=px@v
            if not l:
                att=(px@q)@keys.mT/math.sqrt(128)+pos[:79,:79]
                att.masked_fill_(torch.ones((79,79),dtype=torch.bool).triu(1),-torch.inf)
            else:
                att=(px[ar,targets]@q)@keys.mT/math.sqrt(128)+pos[targets,:79]
                att.masked_fill_(torch.arange(79)>targets[...,None],-torch.inf)
            probs=att.softmax(2)
            past=past+(probs@values)@o
            if l==0 and h==0:
                # Explicitly erase only the y-1 edge to each y, separately, then insert one hybrid there.
                sub=probs[ar,slots];wprev=probs[ar,slots,slots-1].unsqueeze(2)
                sub[ar,torch.arange(2)[None,:],slots-1]=0
                other=sub@values;vo=(v,o)
            else:
                msg=((probs[ar,slots] if l==0 else probs[:,:2])@values)@o
                if l==0:extra0=msg
                elif h==0:extra1=msg
                else:extra1=extra1+msg
            # only the current continuation attends to its own new key
            qnext=ex@q
            hist=qnext@keys.mT
            selfscore=(qnext[:,:,:64]*ka[:,78:]).sum(-1)+(qnext[:,:,64:]*(ex@k[:,64:])).sum(-1)
            alpha=(torch.cat([hist,selfscore[:,:,None]],-1)/math.sqrt(128)+pos[79,:80]).softmax(-1)
            cont=cont+((alpha[:,:,:79]@values)+alpha[:,:,79:]*(ex@v))@o
        past=mlp(past,l);cont=mlp(cont,l)
    final=norm(past)
    query=norm(cont)@W['pointer.q'].T
    kp=W['pointer.k'].T
    bias=W['position.2'][79,slots][:,None,:]
    def gap(q,k):
        z=(q@k.mT)/math.sqrt(128)+bias
        return z[:,:,0]-z[:,:,1]
    def own(u):return gap(query[:,:,64:],u@kp[:,64:])
    stockkey=torch.cat((final[:,2:]@kp[:,:64],final[:,:2]@kp[:,64:]),2)
    # Histories are adjacent; use opposite-history keys at the SAME physical slot.
    y=V[prefix[ar,slots]]
    out={'stock':gap(query,stockkey),'off':own(final[:,:2]),'opposite':own(final[torch.arange(n)^1,:2]),'bare':own(norm(y))}
    pred=prefix[ar,slots-1]; opposite=pred[:,[1,0]]
    assert torch.equal(opposite,pred[torch.arange(n)^1])
    v,o=vo
    for mode,vec in [('identity',V[pred]),('V',V[opposite]),('W',word[opposite]+given[pred]),('D',word[pred]+given[opposite]),('span',resid[pred]+span[opposite]),('resid',resid[opposite]+span[pred])]:
        head0=(other+wprev*(norm(vec)@v))@o
        z=mlp(mlp(y+head0+extra0,0)+extra1,1)
        out[mode]=own(norm(z))
    err['identity']=max(err['identity'],(out.pop('identity')-out['off']).abs().max().item())
    if torch.equal(W['descriptors'][:,pred[:,0]],W['descriptors'][:,pred[:,1]]):
        err['identity-card']=max(err['identity-card'],(out['D']-out['off']).abs().max().item(),(out['W']-out['V']).abs().max().item())
    assert torch.allclose(out['bare'],(bias[:,:,0]-bias[:,:,1]).expand(-1,4),rtol=0,atol=1e-12)
    return out

def oracle(ids,slots,ans):
    seq=torch.cat([ids[:2,:79].repeat_interleave(4,0),ids[:2,79:].flatten()[:,None]],1)
    for name,model in [('stock',m),('off',cut)]:
        cache={};model.forward(seq,cache=cache)
        selected=cache['copy'][:,79].gather(1,slots[:2].repeat_interleave(4,0))
        diff=(selected[:,0]/selected[:,1]).log()-ans[name][:2].flatten()
        err['oracle-'+name]=max(err['oracle-'+name],diff.abs().max().item())
    return len(seq)

def check_trials(templates):
    global err
    err=defaultdict(float);checked=Counter();extras=defaultdict(list);ys=defaultdict(set)
    plan={(name,bi,far,tr) for name,grp in groups.items() for bi in range(len(grp)) for far in range(2 if name in ('main','exact') else 1) for tr in [0,1]}
    with gzip.open(A/'trials.jsonl.gz','rt') as f:
        for line in f:
            rec=json.loads(line);name,bi,far,tr=(rec[x] for x in ['kind','block','far','trade'])
            plan.remove((name,bi,far,tr))
            n=256 if name=='exact' else 64; group_no=list(groups).index(name)
            cues=groups[name][bi];a,b,c,d=cues
            if far:b,d=d,b
            orient=Counter();repeats=[]
            assert len(rec['cols'])==len(rec['prefix_plus_ABCD'])==n
            for i,s in enumerate(rec['prefix_plus_ABCD']):
                exp,col,changed,flip=layout(i,group_no,bi,templates[i],cues)
                assert col==rec['cols'][i]
                role=[a,b]+([d,c] if flip else [c,d]);role=(role[2:]+role[:2]) if tr else role
                for j,value in zip(col,role):exp[j-1]=value
                assert exp+role==s and all(exp.count(u)==1 for u in cues)
                p,q,u,v=col;assert s[p]==s[q] and len({s[p],s[u],s[v]})==3
                if not far and not tr:
                    extras[name].append(changed);ys[name].add(s[p])
                r1,r2=(c,a) if tr else (a,c)
                orient[i//8,flip,exp.index(r1)==min(p,q)-1,exp.index(r2)==min(u,v)-1]+=1
                repeats.append(exp.count(s[p]))
            assert len(orient)==n and set(orient.values())=={1}
            ix=torch.tensor(rec['prefix_plus_ABCD']); pos=torch.tensor(rec['cols'])[:,:2]
            crossed=ix.clone();crossed[torch.arange(n)[:,None],pos-1]=ix[:,[80,79]]
            ids=torch.stack([ix,crossed],1).flatten(0,1);idx=pos.repeat_interleave(2,0)
            refs={k:torch.tensor(z,dtype=torch.float64).view(2*n,4) for k,z in rec['d'].items()}
            for lo in range(0,2*n,64):
                sl=slice(lo,lo+64);res=replay(ids[sl],idx[sl]);assert res.keys()==refs.keys()
                if not lo:checked['stock+cut']+=oracle(ids,idx,res)
                for k,z in res.items():
                    diff=(refs[k][sl]-z).abs().max().item();assert math.isfinite(diff) and diff<1e-9,(name,bi,far,tr,k,diff)
                    assert torch.equal(z.sign(),refs[k][sl].sign()),(name,k,'discrete mismatch')
                    err[k]=max(err[k],diff);checked['values']+=z.numel()
                if (name,bi,far,tr,lo)==('main',0,0,0,0):
                    z=res['off'][:2,:2];o=res['opposite'][:2,:2]
                    kk=((z-o)[0,0]-(z-o)[0,1]-(z-o)[1,0]+(z-o)[1,1]).item()/8
                    log('first illustration',*(lab(ix[0,j-1:j+1].tolist()) for j in pos[0]),pos[0].tolist(),'occurrences',repeats[0],'d',[[f'{u:+.6f}' for u in h] for h in z.tolist()],'K %.6f'%kk)
            checked['roles']+=1;checked['pages']+=n;checked['endings']+=8*n
            if checked['roles']%40==0:log('completed',checked['roles'],'role arrays',when())
    assert not plan and max(err.values())<1e-9
    for name in groups:log('background',name,'distinct y',len(ys[name]),'other replacements %.6f'%statistics.mean(extras[name]))
    log('replay',dict(checked),'max abs difference',max(err.values()),'tolerance 1e-9','different signs 0')
    log('errors',dict(err))

@torch.inference_mode()
def main():
    global m,W
    OUT.write_text('D174-v independent same-engine verification\n');log('begin',when()); pins=validate_sources()
    try:m=load(threads=1)
    except Exception as e:log('blocked:',repr(e));raise
    W=m.W;log('runtime',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0),m.embed.device,m.embed.dtype)
    assert torch.get_num_threads()==1 and os.nice(0)>=15 and m.embed.device.type=='cpu' and m.embed.dtype==torch.float64
    design();setup();check_trials(templates())
    assert all(sha(p)==h for p,h in pins.items());log('all pins unchanged; weight',sha(F),'PASS full independent replay',when(),'seconds %.2f'%(time.monotonic()-start))
if __name__=='__main__':main()
