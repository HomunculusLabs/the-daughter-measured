"""D121-v: full teacher-forced re-execution. No import of the worker modules.
A saved page passes iff on every prefix the independently computed law and
that step's race select its next character. This is path replay by induction,
not stochastic agreement with new trajectories. All writes local.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import math, time, os, hashlib, json, gzip, csv, itertools, collections
from contextlib import redirect_stdout
import torch as t
sys.path.insert(0,str(Path.cwd().parents[1]/'tools'))
from common import load, WDIR

root=Path('../20261227-burn-D121'); ref=Path('../20261225-burn-D74'); src=Path('../20261225-wave7-D53/poems.jsonl.gz')
fwt=Path(WDIR)/'model.safetensors'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def guard():
    assert sha(fwt)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert sha(root/'PREREG.md')=='041e93c87f2e58a7568a2cd598c79e393528783eb3f4651ff767345eb11a1fcf'
    assert sha(root/'output.txt')=='dd6cb11295393a6d69dfe82f517fea0e7c2e1b7c24516d3bcb2b1b49cce9dba6'
    assert sha(Path('PREREG.md'))=='16aabd9c3df52b8995df172260ed1c2b14c8e6e1617ee312421fbe32eed86077'
    assert t.get_num_threads()==1 and os.nice(0)>=15
    print('weight',sha(fwt),'worker PREREG',sha(root/'PREREG.md'),'audit PREREG',sha(Path('PREREG.md')))
start=time.monotonic()
def log(*args): print('%.1f s'%(time.monotonic()-start),*args,flush=True)
t.set_num_threads(1); t.set_grad_enabled(False); t.set_default_dtype(t.float64)
assert Path.cwd().name=='20261227-burn-D121-v'
guard()
m=load(threads=1); w=m.W
cut=load(threads=1); cut.W['layers.1.heads.0.o'].zero_()
assert m.embed.device.type=='cpu' and w['layers.1.heads.0.o'].abs().max()>0
V,D=m.embed.shape
B,U,A,Y,O=m.encode('~＊愛你。'); assert (B,U)==(0,1)
E=(w['input.word']+w['input.meaning'].mm(w['descriptors'])).t()
OUT=w['output.word']+w['output.meaning'].mm(w['descriptors'])
ARMS='none C R S E EC ER all Pre Post'.split(); n=4096

def chunks(l,k=12):
    for i in range(0,len(l),k): yield l[i:i+k]
def encode(texts):
    x=t.tensor([[m.id[c] for c in s] for s in texts],dtype=t.long); assert (x!=U).all(); return x
def races(seeds,length=80):
    return t.stack([t.empty((length,V)).exponential_(generator=t.Generator().manual_seed(i)) for i in seeds])
def stock(x,model=m):
    a=model.forward(x)/.85; a[...,U]=-t.inf; return a.softmax(-1)
def err(x,y):
    d=float(t.max(t.abs(x-y))); assert d<1e-10,d; return d

def norm(z): return t.rsqrt(z.square().mean(dim=-1,keepdim=True)+1e-6)*z

def scores(v,base,tag,pos):
    # One column for the current token (real or substituted), all other
    # columns strictly in the past. Query rows may include multiple versions.
    b,L,_=base.shape; k=v.size(1)//L
    q=(v@w[tag+'.q'].T)*(D**-.5)
    key=v@w[tag+'.k'].T
    old=key[:,:L] if base.data_ptr()==v.data_ptr() else base@w[tag+'.k'].T
    delayed,now=old.chunk(2,-1)
    delayed=t.nn.functional.pad(delayed[:,:-1],(0,0,1,0))
    previous=t.cat((delayed,now),-1)
    prior=w['position.'+str(pos)][:L,:L]
    prev=(q@previous.transpose(1,2))+prior.masked_fill(t.ones((L,L),dtype=t.bool).triu(),-t.inf).repeat(k,1)
    first,second=q.chunk(2,-1)
    selfscore=(first*delayed.repeat(1,k,1)+second*key[...,D//2:]).sum(-1)+prior.diagonal().repeat(k)
    return t.cat((prev,selfscore.unsqueeze(-1)),-1)

def body(x,dual):
    # natural token stream followed by one independent 愛 substitution per
    # position. Each query uses ONLY natural history and its own current state.
    L=x.shape[1]; z=E[x]
    if dual: z=t.cat([z,E[A].expand_as(z)],dim=1)
    for l in (0,1):
        key=f'layers.{l}'; v=norm(z); heads=[]
        for i in (0,1):
            tag=key+'.heads.'+str(i)
            wt=scores(v,v[:,:L],tag,i).softmax(-1)
            vals=v@w[tag+'.v'].T
            attended=wt[:,:,:L]@vals[:,:L]+wt[:,:,L:]*vals
            heads.append(attended@w[tag+'.o'].T)
        def mlp(y): return y+((norm(y)@w[key+'.first'].T).clamp(min=0)@w[key+'.second'].T)
        if l==1: return norm(mlp(z+heads[1]+heads[0])),norm(mlp(z+heads[1]))
        z=mlp(z+heads[0]+heads[1])

def read(x,z,base=None):
    L=x.size(1); k=z.size(1)//L
    if base is None: base=z[:,:L]
    # Add unnormalized copy weights to vocabulary weights before temperature.
    ptr=scores(z,base,'pointer',2).exp_()
    vocab=(z@OUT+w['bias'][:L].repeat(k,1)).exp_()
    vocab.scatter_add_(2,x.unsqueeze(1).expand(-1,z.size(1),-1),ptr[:,:,:L])
    own=x if k==1 else t.cat([x,t.full_like(x,A)],dim=1)
    vocab.scatter_add_(2,own.unsqueeze(-1),ptr[:,:,L:])
    vocab[:,:,U]=0; vocab.pow_(1/.85)
    return vocab/vocab.sum(-1,keepdim=True)

def terms(x,states,anchor=False):
    L=x.size(1); first=[]; last=[]; worst=0
    for i,z in enumerate(states):
        real,fake=read(x,z).split(L,dim=1)
        if anchor:
            model=(m,cut)[i]; worst=max(worst,err(real,stock(x,model)))
            for j in (1,9,42,63,79):
                u=x[:,:j+1].clone(); u[:,-1]=A
                worst=max(worst,err(fake[:,j],stock(u,model)[:,-1]))
        if x.eq(A).any(): worst=max(worst,err(real[x==A],fake[x==A]))
        first.append(real[:,:-1,A]); last.append(fake[:,1:,Y])
    joint=t.stack([e*c for c in last for e in first],2)
    pre=t.ones_like(x,dtype=t.bool); pre[:,1:]=(((x[:,1:]==Y)&(x[:,:-1]==A)).cumsum(1)==0)
    return t.cat([joint.sum(1),(joint*pre[:,:-1,None]).sum(1)],1),worst

def d74():
    streams=[]; worst=0
    for mode in ('stock','cut'):
        pages=[s.replace('⏎','\n').replace('␣',' ') for s in (ref/(mode+'.txt')).read_text().splitlines()]
        assert len(pages)==2048 and all(len(s)==81 for s in pages)
        rows=[]
        for i,ss in enumerate(chunks(pages)):
            x=encode(ss)[:,:-1]; val,e=terms(x,body(x,True),i==0); rows.append(val[:,:4]); worst=max(worst,e)
        streams.append(t.cat(rows).mean(0).tolist())
    def cell(mask): return streams[mask[0]][mask[1]+2*mask[2]]
    sums=[0.]*3
    for perm in itertools.permutations(range(3)):
        mask=[0]*3
        for j in perm:
            old=cell(mask); mask[j]=1; sums[j]+=(cell(mask)-old)/6
    a=cell([0]*3); b=cell([1]*3); values=[a,b,b-a]+sums
    line=' '.join(f'{v:.5f}' for v in values); print('D74 none all total page entry completion:',line)
    assert line in (root/'output.txt').read_text() and all(f'{v:.5f}' in (ref/'output.txt').read_text() for v in values)
    log('D74 decomposition 6/6; stock/full-cut and forced-愛 checks max abs',worst)

def policy_checks(ss,noise,states,x):
    # No policy numbers or bit operations: map literal suffix and phase to
    # a hidden state, and to the probability of ~, separately, by arm name.
    z0,z1=states; sse=[]; masks=[]; swaps=[]
    for i,s in enumerate(ss):
        name=ARMS[i%10]; end=s.find('愛你'); end=999 if end<0 else end+1
        S=[s[:k+1].endswith('愛你。') for k in range(80)]
        pre=[k<end for k in range(80)]
        if name=='Pre': mask=pre
        elif name=='Post': mask=[not flag for flag in pre]
        elif name in ('all','none'): mask=[name=='all']*80
        else: mask=[(name in ('S','R','ER') if site else name in ('E','EC','ER')) for site in S]
        swaps.append([site and name in ('C','R','EC','ER') for site in S]); masks.append(mask)
    which=t.tensor(masks); sw=t.tensor(swaps)
    z=t.where(which[:,:,None],z1,z0); pr=read(x,z)
    if sw.any():
        active=sw.any(1); ab=sw[active]; other=t.where(which[active,:,None],z0[active],z1[active]); pclose=read(x[active],other,z[active])[ab][:,0]
        current=pr[sw]; current[:,1:]*=((1-pclose)/current[:,1:].sum(1)).unsqueeze(1); current[:,0]=pclose; pr[sw]=current
    assert float(abs(pr.sum(-1)-1).max())<1.e-10
    choices=(pr/noise).argmax(-1); target=encode(ss)[:,1:]
    assert choices.equal(target),('policy replay',t.where(choices!=target))
    return int(sw.sum())

def rollouts():
    with gzip.open(root/'rollouts.jsonl.gz','rt') as f: blocks=[json.loads(row) for row in f]
    assert len(blocks)==n and [r[0] for r in blocks]==list(range(121000001,121004097))
    worst=0; worst_cell=0; sw=0; used=set()
    with open(root/'rolls.tsv') as fr,open('scored.jsonl','w') as out:
        rows=csv.reader(fr,delimiter='\t'); hdr=next(rows)
        assert hdr[6:10]==['u0v0','u1v0','u0v1','u1v1']
        for i,chunk in enumerate(chunks(blocks,4)):
            seeds=[row[0] for row in chunk]; texts=[s for row in chunk for s in row[1:]]
            assert all(len(s)==81 and s[0]=='~' for s in texts)
            unique=list(dict.fromkeys(s[:-1] for s in texts)); used.update(unique)
            inv={s:k for k,s in enumerate(unique)}; indices=t.tensor([inv[s[:-1]] for s in texts]); x=encode(unique)
            z=body(x,True); vals,e=terms(x,z,i==0); worst=max(worst,e)
            natural=[v[indices,:80] for v in z]
            random=races(seeds).repeat_interleave(10,dim=0)
            sw+=policy_checks(texts,random,natural,x[indices])
            tab=vals[indices]; summed=tab[:,:4]@t.tensor([1/3,1/6,1/6,1/3]); test=[]
            for j,text in enumerate(texts):
                rec=next(rows); arm=ARMS[j%10]
                assert rec[:2]==[str(seeds[j//10]),arm]
                total=text.count('愛你'); first=text.find('愛你')
                assert list(map(int,rec[2:6]))==[total,text[:-1].count('愛你。'),text.count('愛你。~'),first+1 if total else -1]
                test.append(list(map(float,rec[6:])))
            worst_cell=max(worst_cell,err(t.tensor(test),t.cat((tab,summed[:,None]),dim=1)))
            for j,seed in enumerate(seeds):
                print(json.dumps([seed,tab[10*j,:4].tolist(),tab[10*j+7,:4].tolist(),summed[j*10:j*10+10].tolist()]),file=out)
            if i in (0,255,511,767,1023): log('B seeds checked',4*(i+1),'max score error',worst_cell,'max law check error',worst)
        assert next(rows,None) is None
    print('B independent path replay + all TSV fields',len(blocks)*len(ARMS),'trajectories,',len(used),'distinct length-80 histories,',sw,'hybrid swaps,',len(blocks)*len(ARMS)*80,'next tokens; mismatches 0')
    for k in (3,2047,4095):
        assert m.generate('~',80,.85,blocks[k][0])==blocks[k][1]
        assert cut.generate('~',80,.85,blocks[k][0])==blocks[k][8]
    log('generate() anchors on 3/3 seeds each, stock and knockout')

def sources():
    with open(root/'sites.tsv') as f: sites=list(csv.DictReader(f,delimiter='\t',quoting=csv.QUOTE_NONE))
    bykey=collections.defaultdict(list); source={}; raw=[]; prefix={}; controls=0; case=0
    with gzip.open(src,'rt') as f:
        for i,line in enumerate(f):
            seed=53000001+i; poem=json.loads(line)
            if i<n:
                raw.append((seed,poem)); start=poem.find('愛你。')
                if start<0: continue
                txt=poem[:start+3]; j=len(txt)-1; age=len(txt.split('~')[-1]); bykey[j,age].append(case); row=sites[case]
                assert [case,j,age,seed]==[int(row[k]) for k in ('pair','t','age','caseSeed')]
                assert txt==json.loads(row['casePrefixJSON']); prefix[case,0]=(seed,txt); case+=1
            else:
                for j,ch in enumerate(poem):
                    if ch!='。': continue
                    txt=poem[:j+1]; key=(j,len(txt.split('~')[-1]))
                    if txt.endswith('愛你。') or not bykey.get(key): continue
                    r=bykey[key].pop(0); row=sites[r]
                    assert seed==int(row['controlSeed']) and txt==json.loads(row['controlPrefixJSON'])
                    prefix[r,1]=(seed,txt); raw.append((seed,poem)); controls+=1; break
                if controls==case: break
    assert case==controls==len(sites) and len(raw)==len(set(seed for seed,_ in raw))==n+case
    earlier=sum(txt[:-3].count('愛你')>0 for (r,a),(_,txt) in prefix.items() if not a)
    final=sum(len(txt)==81 for (r,a),(_,txt) in prefix.items() if not a)
    for block in chunks(raw,16):
        seeds,poems=zip(*block); x=encode(poems); pred=(stock(x[:,:-1])/races(seeds)).argmax(-1)
        assert pred.equal(x[:,1:]),('D53',seeds)
    log('A D53 stock replay',len(raw),'poems, initial',n,'cases',case,'t=80',final,'earlier 愛你',earlier,'matched',controls,'exact clocks and first-unused rule satisfied; last needed',seed)
    return prefix

def local():
    prefix=sources(); groups=collections.defaultdict(list); seen=set()
    with gzip.open(root/'forks.jsonl.gz','rt') as f:
        for row in f:
            entry=json.loads(row); k=(entry[0],entry[1]); seed,txt=prefix[k]
            assert entry[2]==seed and k not in seen; seen.add(k)
            groups[len(txt)].append((entry,txt))
    assert seen==set(prefix); worst=0; nsites=0; nbranches=0
    with open('site_laws.jsonl','w') as out:
        for L,items in sorted(groups.items()):
            for block in chunks(items,4):
                seqs=[s for _,s in block]; x=encode(seqs); z0,z1=body(x,False)
                p=stock(x)[:,-1]; worst=max(worst,err(p,read(x,z0)[:,-1]))
                q=read(x,z1,z0)[:,-1]  # past pointer keys intact; own, query and unembed cut
                temp=z0.clone(); temp[:,-1]=z1[:,-1]; worst=max(worst,err(q,read(x,temp)[:,-1]))
                den=t.stack([p[:,1:],q[:,1:]],dim=1); den/=den.sum(-1,keepdim=True)
                a,b=den.unbind(1); tv=(a-b).abs().sum(1)*.5
                first=t.stack([t.minimum(a,b),(a-b).relu(),(b-a).relu()],dim=1)
                assert (first.sum(-1)>0).all(); first/=first.sum(-1,keepdim=True)
                seeds=[]; tails=[]; given=[]; uu=[]
                for l,(entry,txt) in enumerate(block):
                    pair,kind,seed,r,s,v,u,draw=entry; given.append([r,s,v]); uu+=u
                    assert len(draw)==len(u)==2
                    for j,rep in enumerate(draw):
                        assert len(rep)==4 and all(len(continuation)==32 for continuation in rep)
                        seeds.append(121300000+4*pair+2*kind+j); tails.extend(txt+cont for cont in rep)
                    print(json.dumps([pair,kind,float(p[l,0]),float(q[l,0]),float(tv[l])]),file=out)
                worst=max(worst,err(t.tensor(given),t.stack([p[:,0],q[:,0],tv],1)))
                noise=races(seeds,32); uniforms=t.stack([t.rand(2,generator=t.Generator().manual_seed(s+800000)) for s in seeds]); assert uniforms.equal(t.tensor(uu))
                draw=(first.repeat_interleave(2,0)/noise[:,None,0,1:]).argmax(-1)+1
                target=encode(tails); starts=target[:,L].view(-1,4)
                assert starts[:,0].eq(B).all() and starts[:,1:].equal(draw),('strata',seeds)
                assert (target[:,:L]==x.repeat_interleave(8,0)).all()
                law=stock(target[:,:-1])[:,L:]; pred=(law/noise[:,1:].repeat_interleave(4,0)).argmax(-1)
                assert pred.equal(target[:,L+1:]),('continuation',seeds)
                nsites+=len(block); nbranches+=len(tails)
            if L in (4,21,41,61,81): log('A prefixes replayed',nsites,'max law error',worst)
    log('A prefix & conditional law, races, strata, stock restoration',nsites,'prefixes',nbranches,'branches',nbranches*32,'tokens, mismatches 0; max law error',worst)

def run():
    guard(); print('D121-v',t.__version__,m.embed.dtype,'temperature 0.85 ~ + 80, CPU threads',t.get_num_threads(),'nice',os.nice(0))
    assert m.generate('~',80,.85,20261227)+'\n'==(root/'poem.txt').read_text()
    log('poem.txt stock seed 20261227 reproduced')
    d74(); rollouts(); local(); guard(); log('FULL REPLAY PASS')
if __name__=='__main__':
    with open('replay.log','w',buffering=1) as f,redirect_stdout(f): run()
