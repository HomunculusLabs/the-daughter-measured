"""Replay every simulated world independently. Raw uncompressed counts via torch.bincount,
manual source sort with lexicographic tie keys; rolling order statistics and scalar Q.
No worker imports; seed order follows the worker source, including tie keys drawn last.
"""
import sys
sys.dont_write_bytecode=True
import os, json, csv, re, math, gzip, random, time, warnings
from collections import Counter
from array import array
from bisect import bisect_left, insort
from pathlib import Path
from hashlib import sha256
from statistics import median,quantiles
warnings.filterwarnings('ignore',message='Failed to initialize NumPy')
import torch
torch.set_num_threads(1)
assert torch.get_num_threads()==1 and os.nice(0)>=15
base=Path.cwd().parent
src=base/'20261225-burn-D36-repl';out=(src/'output.txt').read_text();w=Path('~/Projects/daughter-eim1/weights/daughter-eim1')
text=json.loads((w/'config.json').read_text());v=text['vocab'];ix=dict(zip(v,range(len(v))));abc=''.join(ch for ch in v if '\u4e00'<=ch<='\u9fff');idx=list(map(ix.get,abc));n=len(abc)
assert Path('audit.txt').read_text().splitlines()[-1].startswith('PASS anchor')
from safetensors.torch import load_file
bias=load_file(w/'model.safetensors')['bias'][0].double();T=(bias.exp()/float(bias.min().exp())).round().long()-1;length=int(T.sum());assert length==57330
V=Path('worlds.tsv');receipt=src/V
assert sha256(receipt.read_bytes()).hexdigest() in out
with receipt.open() as f: rows=list(csv.DictReader(f,delimiter='\t'))
assert len(rows)==12000
print('World audit —',len(rows),'rows; histogram from flat token buffers; H and Q recomputed in Python. Threads',torch.get_num_threads(),'nice',os.nice(0))

def metrics(counts):
    history=sorted(counts[:8]);z=[-math.inf]*8
    for j in range(8,len(counts)):
        a=len(history);m=(history[(a-1)//2]+history[a//2])/2
        z.append((counts[j]-m)/math.sqrt(max(m,1)))
        if a==15:history.pop(bisect_left(history,counts[j-15]))
        insort(history,counts[j])
    tail=counts[-256:];q=[]
    for j,b in enumerate(tail):
        for a in tail[max(j-3,0):j]:q.append((b-a)*(b-a)/(a+b or 1))
    q.sort();assert len(q)==762
    return sorted(z,reverse=True)[:4],math.fsum(q[:381])/381,z
h4,q0,_=metrics(T[idx].tolist());h0=h4[-1]
print('Observed',h0,q0)
assert f'Observed H={h0:.6f} Q={q0:.6f}' in out

def ratio(a,b):return f'{a}/{b}'
def band(seq):
    q=quantiles(seq,n=40,method='inclusive');return q[0],q[19],q[-1]
def render(t):return '['+', '.join(format(z,'.6f') for z in t)+']'
def tail(seq):return (sum(y>=h0 for y in seq)+1)/(len(seq)+1)
def decision(nested,theme):
    return max(sorted(a)[math.ceil(.95*len(a))-1] for a in [nested,theme])
def hit(seq,c):return sum(y>c for y in seq)
def logged(s):
    assert s in out,s
    print(s,flush=True)

def scrambled(common,tonly,sonly,pieces,train,source):
    A=set(map(pieces.__getitem__,common+tonly));B=list(map(pieces.__getitem__,common+sonly));k=len(B);ok=sum(p in A for p in B)
    packed=list(''.join(B).replace('~',''));rng=random.Random(703699);m=len(packed)
    for attempt in range(100):
        rng.shuffle(packed);string=''.join(packed);splits=[int(i*m//k) for i in range(k+1)]
        newer=['~'+string[a:b] for a,b in zip(splits,splits[1:])];hits=sum(t in A for t in newer)
        if hits==0:break
    assert not hits and Counter(''.join(B))==Counter(''.join(newer))
    sc=Counter(''.join(newer));assert [sc[c] for c in v]==source
    logged(f'source pieces with exact match {ok}/{k} -> {hits}/{k}; same S histogram 384/384, T untouched, fixed tie keys imply same order H Q')

def draw_bank(name,file,seed0):
    data=gzip.decompress(file.read_bytes());digest=sha256(data if name=='fresh' else file.read_bytes()).hexdigest();assert digest in out
    raw=[s.replace('⏎','\n') for s in data.decode().splitlines()]
    assert all(len(s)==81 and s[0]=='~' for s in raw)
    pieces=['~'+s for p in raw for s in p.split('~') if s]
    packed=[array('h',map(ix.get,s)).tobytes() for s in pieces];total=len(pieces);themed={i for i,p in enumerate(pieces) if re.search('[妹姊妳她女姐白髮老頭青絲]',p)}
    logged(f'poems={len(raw)} pieces={len(pieces)} volume={sum(map(len,pieces))} maxpiece={max(map(len,pieces))} theme_pieces={len(themed)}')
    def counts(which):
        if not which:return torch.zeros(len(v),dtype=torch.int64)
        flat=bytearray().join(map(packed.__getitem__,which));return torch.bincount(torch.frombuffer(flat,dtype=torch.int16).long(),minlength=len(v))
    def take(it,cost):
        selected=[];used=0
        while used<cost:
            j=next(it);selected.append(j);used+=len(pieces[j])
        return selected,used
    hs={};qs={};themefrac=[];ok_rows=0
    print('Bank',name,'sha',digest,flush=True)
    grid=[4,6.2,8.5,11.3,16,25];K=400
    conditions=[(how,vol) for vol in grid for how in ['N','R']]+[('D',8.5),('F',8.5),('U',200)]
    for cell,(kind,vol) in enumerate(conditions):
        seed=seed0+cell;g=torch.Generator().manual_seed(seed);spike=random.Random(seed);meta=[]
        drawrows=[r for r in rows if r['bank']==name and int(r['seed'])==seed]
        assert len(drawrows)==K
        ae=0 if kind in 'ND' else round(length*(vol/100)/2)
        be=round(length*(vol/100)) if kind in 'ND' else ae
        for draw,row in enumerate(drawrows):
            assert int(row['draw'])==draw and row['condition']==kind and float(row['target_percent'])==vol
            seq=iter(torch.randperm(total,generator=g).tolist());comm,both=take(seq,length-ae);tonly,own=take(seq,ae);part=0
            if kind=='D':
                targeted=[];other=[]
                for j in seq:
                    if j in themed:
                        targeted.append(j);part+=len(pieces[j])
                        if part>=be/2:break
                    else:other.append(j)
                other.extend(seq);extra,extra_len=take(iter(other),be-part);sonly=targeted+extra;add=part+extra_len
                themefrac.append(sum(len(pieces[i]) for i in sonly if i in themed)/add)
            else:sonly,add=take(seq,be)
            assert len(set(comm+tonly+sonly))==len(comm)+len(tonly)+len(sonly)
            shared=counts(comm);A=(shared+counts(tonly)).tolist();B=(shared+counts(sonly)).tolist()
            assert sum(A)==own+both and sum(B)==add+both
            if kind in 'ND':assert all(q<=p for q,p in zip(A,B)) and both==sum(A)
            if kind=='U':assert not both and not comm
            if kind=='R' and vol==8.5 and draw==0:scrambled(comm,tonly,sonly,pieces,A,B)
            t=[A[i] for i in idx];s=[B[i] for i in idx];pos=[i for i in range(n) if s[i]]
            injections=[]
            if kind=='F':
                candidates=pos[:]
                for target,bump in zip([47,20,16,9],[16,10,6,5]):
                    diffs=[abs(s[i]-target) for i in candidates];d=min(diffs)
                    chosen=spike.choice([i for i,vv in zip(candidates,diffs) if vv==d]);candidates.remove(chosen)
                    injections.append(f'{abc[chosen]}:{s[chosen]}+{bump}');t[chosen]+=bump;own+=bump
            assert ','.join(injections)==row['injected_sourcecount_plus_spike']
            assert [int(row[c]) for c in ['shared','training','source','targeted','nHan']]==[both,both+own,both+add,part,len(pos)]
            assert abs(100*(own+add)/length-float(row['difference_percent']))<1e-11
            meta.append((t,s,pos,100*(own+add)/length,part))
        # Tie keys use the next values of the cell stream once all permutations have been drawn.
        uni=torch.rand(K,n,dtype=torch.float64,generator=g).tolist();h=[];q=[];sizes=[];realized=[];targeted=[]
        for row,key,(t,s,pos,actual,focus) in zip(drawrows,uni,meta):
            ordered=sorted(pos,key=lambda j:(-s[j],key[j]));ranked=[t[j] for j in ordered];lbl=[abc[j] for j in ordered]
            zh,qq,z=metrics(ranked);vals=dict(zip(lbl,z));ident=row['top4']
            assert len(set(ident))==4 and all(abs(vals[c]-u)<1e-12 for c,u in zip(ident,zh)),(ident,zh)
            assert abs(float(row['H'])-zh[-1])<1e-12 and abs(float(row['Q'])-qq)<1e-12
            h.append(zh[-1]);q.append(qq);sizes.append(len(pos));realized.append(actual);targeted.append(focus);ok_rows+=1
        hs[kind,vol]=h;qs[kind,vol]=q
        logged(f'{name} {kind} {vol:g}% seed={seed} actual={median(realized):.3f}% nHan={median(sizes):g} H={render(band(h))} pH={tail(h):.6f} Q={render(band(q))}')
        if kind=='D':
            logged(name+' D targeted characters (length of selected passages) '+render(band(targeted)))
            print('All theme-matching volume (including incidental backfill) as share of added volume:',render(band(themefrac)))
        if kind=='F':print('Injected 16+10+6+5 =',sum((16,10,6,5)),'per F, independently checked every identity and count, H >= observation',ratio(sum(y>=h0 for y in h),K))
    print(name,'independent table matches',ok_rows,'including top 4 with ties allowed')
    a,b=[hs[kind,8.5] for kind in 'ND'];limit=decision(a,b);split=decision(a[:200],b[:200]);fa=[hit(x[200:],split) for x in (a,b)]
    logged(f'{name} control threshold H={limit:.6f} (strict >); split-half first cut={split:.6f} heldout false N={fa[0]}/200 D={fa[1]}/200')
    nh={kind:hit(hs[kind,8.5],limit) for kind in 'NDRF'}
    logged(f'{name} H over cut: '+' '.join(f'{k}={c}/400 ({c/4:.2f}%)' for k,c in nh.items()))
    maxp=max(tail(hs[kind,vol]) for kind,vol in [('N',6.2),('N',8.5),('N',11.3),('D',8.5)]);C=maxp<=.05 and nh['F']>=.8*K;gen=nh['R']>=.8*K
    logged(f'{name} nested p max={maxp:.6f}; C={C} R_power_bar={gen}')
    print('8.5% random two-sided at least observed H:',ratio(sum(y>=h0 for y in hs['R',8.5]),K),'; 16% p =',f"{tail(hs['R',16]):.6f}")
    covered=[vol for vol in grid if band(qs['R',vol])[0]<=q0<=band(qs['R',vol])[-1]];nearest=min(grid,key=lambda u:abs(median(qs['R',u])-q0));above=band(qs['U',200])[0]>q0
    D=above and 6.2<=nearest<=11.3 and 8.5 in covered
    logged(f'{name} Q R nearest={nearest:g}% inside central bands={covered} U above={above} D_gate={D}')
    return C,gen,D
r1=draw_bank('fresh',src/'fresh.txt.gz',703610)
r2=draw_bank('D19',base/'20261224-wave3-D19/corpus-T1-star.txt.gz',703630)
assert r1==r2==(True,True,False)
print('12,000/12,000 simulated histograms rescored; A and B per audit.txt; C passes, R power passes 80% in both, D fails.')
logged('D36-repl A=True B=True C=True general_R_power=True D=False VERDICT PARTIALLY')
print('weights at end',sha256((w/'model.safetensors').read_bytes()).hexdigest())
