"""D126-v independent audit. Run after replay.py via dpy, cwd here. No D126 / D31 imports."""
from pathlib import Path
import sys,os,contextlib,hashlib,csv,re,json,gzip,itertools,math,time
sys.dont_write_bytecode=True
here=Path.cwd(); assert here.name=='20261227-burn-D126-v' and here==Path(__file__).resolve().parent
os.environ['TMPDIR']=str(here)
sys.path.insert(0,str(here.parents[1]))
import torch as t
from tools.common import load,WDIR
import metrics
t.set_grad_enabled(False);t.set_default_dtype(t.float64)
m=load(threads=1);assert t.get_num_threads()==1
W=m.W; wf=Path(WDIR)/'model.safetensors'; sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
source=here.parent/'20261227-burn-D126'; old=here.parent/'20261225-burn-D78'
text=(source/'output.txt').read_text()
target=(8,106,121); br=[m.id[c] for c in '~\n '];st=m.id['。'];ban=m.id['＊']
assert br==[0,6,17] and st==2 and ban==1
E=(W['input.meaning']@W['descriptors']+W['input.word']).T
U=W['output.meaning']@W['descriptors']+W['output.word']
seq=t.arange(80); start=time.monotonic()

def registration_check():
    # Source outcomes vs controls: actually derive D78 reader masks from stock activations.
    with (old/'census.tsv').open() as f: c=list(csv.DictReader(f,delimiter='\t'))
    assert [int(r['neuron']) for r in c]==list(range(128))
    with (old/'by_char.tsv').open() as f: x=[r for r in csv.DictReader(f,delimiter='\t') if r['char']=='。']
    assert [int(r['neuron']) for r in x]==list(range(128))
    cuts=t.tensor([float(r['D21_max']) for r in c])*.10
    poems=[r.split('\t')[-1].replace('⏎','\n').replace('␣',' ') for r in (old/'scored.tsv').read_text().splitlines()]
    assert len(poems)==240
    ids=t.tensor([m.encode(poem[:-1]) for poem in poems]); A=[]
    for b in ids.split(16):
        cache={};m.forward(b,cache);A.append(cache['layers.0.mlp'])
    activ=t.cat(A); fires=activ>cuts; hits=fires[ids==st].sum(0); ns=int((ids==st).sum())
    recalls=hits.double()/ns; shares=hits.double()/fires.sum((0,1)); prior=activ[ids==st].mean(0)
    for j,r in enumerate(x):
        assert int(r['frozen_fires'])==hits[j] and int(r['input_count'])==ns
        for name,v in zip(('frozen_recall','frozen_share','input_mean_act'),(recalls[j],shares[j],prior[j])):
            assert abs(float(r[name])-v.item())<1e-9
    selected=tuple(j for j in range(128) if recalls[j]>=.5 and shares[j]>=.5 and j not in target)
    assert selected==(26,30,68,73,95,102,110)
    assert [j for j in selected if recalls[j]>.90]==[30] and all(recalls[j]>.90 for j in target)
    print('D78 evaluation: all 128 frozen-reader records reconstructed using',len(poems),'scored poems;',ns,'full stops. Matched readers',selected)
    for j in target:
        row=c[j]; print('D78 target n%d'%j,'pooled',row['write'],row['top_write'],'excluded cue',row['cue_A'],'B',row['B_rest_write'],row['B_rest_top'])
        assert row['write']=='single' and row['top_write']=='~' and row['cue_A']=='。' and row['B_rest_write']=='broad'
    assert c[121]['B_rest_top']=='~'
    for j in target+selected: print('D78 recall,share,mean activation n%d: %.5f %.5f %.6f'%(j,recalls[j],shares[j],prior[j]))
    return selected,prior

# Work with bilinear score matrices. Project the query against past/current *states*,
# then shift the scores instead of any keys. Pool normalized states before VO.
QK={}; OV={}
for layer in (0,1,2):
    for k in ([2] if layer==2 else [0,1]):
        name='pointer' if layer==2 else f'layers.{layer}.heads.{k}'
        Q,K=W[name+'.q'],W[name+'.k']; H=Q.size(0)//2
        QK[layer,k]=[(q.T@key)/math.sqrt(Q.size(0)) for q,key in zip(Q.split(H),K.split(H))]
        if layer!=2:OV[layer,k]=(W[name+'.o']@W[name+'.v']).T

def norm(z):return z*t.rsqrt((z*z).mean(-1,keepdim=True)+1e-6)

def scores(z,ref,times,lk):
    # z: one self row per intervention. ref: untouched historical representations.
    past,now=QK[lk]; other=z@now
    score=other@ref.T
    score[t.arange(len(z)),times]=(other*z).sum(-1)
    score[:,1:]+=(z@past)@ref[:-1].T
    score+=W['position.%d'%lk[1]][times,:80]
    score[seq[None,:]>times[:,None]]=-t.inf
    return score

def attention(layer,x,times,ref=None):
    z=norm(x); h=z if ref is None else norm(ref)
    y=x.clone(); rows=t.arange(len(x))
    for k in (0,1):
        a=scores(z,h,times,(layer,k)).softmax(1)
        selfmass=a[rows,times,None]; a[rows,times]=0
        y+=(a@h+selfmass*z)@OV[layer,k]
    return y

def finish(x,times,ref=None):
    y=attention(1,x,times,ref); a=(norm(y)@W['layers.1.first'].T).clamp_min(0)
    return norm(y+a@W['layers.1.second'].T)

def rescale(mass):
    # The common softmax denominator cancels after label-merging, masking and final power normalization.
    mass[:,1]=0; hot=mass.pow(1/.85)
    return hot/hot.sum(1,keepdim=True)

def bank(ids,ts,groups,donors,prior,mask,stats):
    n,g=len(ts),len(groups)+len(donors)
    # Each candidate below is a separate last-row mutation; no other 。 in its prefix is muted.
    y=attention(0,E[ids],seq)
    a=(norm(y)@W['layers.0.first'].T).clamp_min(0); M=W['layers.0.second'].T
    natural=y+a@M; ref=finish(natural,seq)
    cur=a[ts]; silent=t.zeros((n,len(donors)),dtype=t.bool)
    writes=cur[:,None,:]*mask
    # Native mutes set actual ReLU coordinates to zero. For matched directions,
    # rescale the donor activations and add them atop the common trio-off state.
    L=t.linalg.vector_norm(cur[:,list(target)]@M[list(target)],dim=-1)
    j=groups.index(target)
    for k,d in enumerate(donors):
        sub=list(d); coeff=cur[:,sub].clone(); silent[:,k]=(coeff==0).all(1)
        coeff[silent[:,k]]=prior[sub]
        strength=t.linalg.vector_norm(coeff@M[sub],dim=1)
        assert (strength>0).all()
        writes[:,len(groups)+k,sub]+=coeff*(L/strength)[:,None]
    edits=y[ts,None]+writes@M
    displacement=t.linalg.vector_norm(edits[:,:len(groups)]-natural[ts,None],dim=-1)
    restored=t.linalg.vector_norm(edits[:,len(groups):]-edits[:,j,None],dim=-1)
    stats['norm']=max(stats['norm'],(restored-L[:,None]).abs().max().item());stats['silent']+=int(silent.sum())
    stats['lengths'].append(displacement);stats['act'].append(cur)
    times=ts.repeat_interleave(g); f=finish(edits.flatten(0,1),times,natural)
    vocabulary=(f@U+W['bias'][times]).exp()
    slots=scores(f,ref,times,(2,2)).exp()
    copy=t.zeros_like(vocabulary).index_add_(1,ids,slots)
    off=rescale(vocabulary.clone()).view(n,g,-1)
    on=rescale(copy+vocabulary).view(n,g,-1)
    # (intact lexicon, muted pointer), then the reverse, before normalization.
    cross=rescale((vocabulary.view(n,g,-1)[:,[0,j]]+copy.view(n,g,-1)[:,[j,0]]).flatten(0,1)).view(n,2,-1)
    table=t.full((n,g+2,2,3),float('nan'))
    table[:,:g,0]=on[:,:,br];table[:,:g,1]=off[:,:,br];table[:,g:,0]=cross[:,:,br]
    assert t.isfinite(table[:,:g]).all() and (table[:,:g].sum(-1)>0).all()
    return table,on[:,0],cur

def read_bank(f,seeds,positions,hist,names,table,stats):
    arr=[]
    for pos,h in zip(positions,hist):
        for name in names:
            row=next(f).rstrip('\n').split('\t')
            assert len(row)==10 and row[:4]==[str(seeds),str(pos),h,name],row[:4]
            if name.startswith('hybrid:'):
                assert row[7:]==['NA']*3
                arr.append([*map(float,row[4:7]),math.nan,math.nan,math.nan])
            else:arr.append(list(map(float,row[4:])))
    cells=t.tensor(arr).view_as(table); valid=t.isfinite(table)
    assert t.equal(t.isfinite(cells),valid) and ((cells[valid]>0)&(cells[valid]<1)).all()
    stats['cells']+=int(valid.sum()); stats['rows']+=len(arr)
    err=(cells-table).abs(); err[~valid]=0
    stats['worst']=max(stats['worst'],float(err.max()))
    stats['hybrid']=max(stats['hybrid'],float(err[:,-2:].max()))
    assert stats['worst']<1e-9

def full():
    C,prior=registration_check(); triples=list(itertools.combinations(C,3)); panel=[d for d in triples if 30 in d]
    groups=[d for k in range(4) for d in itertools.combinations(target,k)]+[(j,) for j in C]+triples
    donors=panel+[(30,)]
    key=lambda d: '+'.join('n%d'%j for j in d) or 'intact'
    names=[key(g) for g in groups]+['replace:'+key(d) for d in donors]+['hybrid:V','hybrid:P']
    mask=t.ones(len(names)-2,W['layers.0.first'].shape[0])
    for i,d in enumerate(groups+[target]*len(donors)):mask[i,list(d)]=0
    samples=[json.loads(r) for r in (source/'poems.jsonl').read_text().splitlines()]
    assert [s['seed'] for s in samples]==list(range(126270001,126270513))
    corpus=[s['text'] for s in samples];oldcorpus={r.split('\t')[2].replace('⏎','\n').replace('␣',' ') for r in (old/'poems.tsv').read_text().splitlines()}
    assert len(set(corpus))==512 and set(corpus).isdisjoint(oldcorpus)
    assert all(len(x)==81 and x[0]=='~' and ban not in m.encode(x) for x in corpus)
    print('~ then 80 at 0.85; 512 distinct poems seeds 126270001..126270512, no overlap with',len(oldcorpus),'D78 stock draws. Ritual seed 20261227 verified by source replay.')
    stats=dict(lengths=[],act=[],norm=0,silent=0,rows=0,cells=0,worst=0,hybrid=0,stock=0,act0=0)
    banks=[]; owners=[]; histories=[]; prefixes=set(); inputs=t.tensor([m.encode(x[:-1]) for x in corpus])
    with gzip.open(source/'breaks.tsv.gz','rt') as f:
        assert next(f).split()==['seed','pos0','history','condition','on_tilde','on_LF','on_space','off_tilde','off_LF','off_space']
        for p,(ids,x) in enumerate(zip(inputs,corpus)):
            indices=[i for i,c in enumerate(x[:-1]) if c=='。']
            if not indices:continue
            hist=[]
            for pos in indices:
                prefixes.add(x[:pos+1])
                # Positive lookahead handles consecutive full stops; only prior followers inside the prefix.
                followers=set(re.findall('(?<=。).',x[:pos+1],flags=re.DOTALL))
                key=('~' in followers,bool(followers.intersection(' \n')))
                hist.append('first' if not followers else {(True,True):'both',(True,False):'tilde',(False,True):'white',(False,False):'neither'}[key])
            ts=t.tensor(indices);table,pred,acts=bank(ids,ts,groups,donors,prior,mask,stats)
            cache={}; truth=m.forward(ids[None,:],cache)[0,ts];truth[:,1]=-t.inf
            stats['stock']=max(stats['stock'],float((pred-(truth/.85).softmax(1)).abs().max()))
            stats['act0']=max(stats['act0'],float((cache['layers.0.mlp'][0,ts]-acts).abs().max()))
            read_bank(f,samples[p]['seed'],indices,hist,names,table,stats)
            banks.append(table);owners.extend([p]*len(ts));histories.extend(hist)
        assert f.read()==''
    A=t.cat(banks);pids=t.tensor(owners); lengths=t.cat(stats.pop('lengths')); act=t.cat(stats.pop('act'))
    assert max(stats[k] for k in ('stock','act0','norm','worst'))<1e-9 and stats['silent']==0
    print('Stock and saved-table comparisons, worst absolute error except counts:',stats)
    print('Data shape',tuple(A.shape),'ordered conditions, complete header/seed/position/history/name/probability/NA checks. Unique prefix strings',len(prefixes),'of',len(owners),'positions. Tolerance 1e-9.')
    l=lengths.mean(0);panelmean=l[[groups.index(d) for d in panel]].mean()
    s='joint norm target %.6f native-panel %.6f'%(l[groups.index(target)],panelmean);assert s in text;print(s)
    for u in target+C:
        s=f'{(act[:,u]>0).double().mean():.5f} {act[:,u].mean():.6f} {l[groups.index((u,))]:.6f}'
        assert s in text
    metrics.audit(A,pids,histories,names,groups,donors,target,text)

if __name__=='__main__':
    replay=(here/'replay.txt').read_text();assert 'exact replay PASS' in replay and text in replay
    w0=sha(wf); h0=sha(here/'PREREG.md'); assert w0 in text and h0 in replay
    with Path('output.txt').open('w',buffering=1) as out,contextlib.redirect_stdout(out):
        print('Independent D126-v | CPU threads',t.get_num_threads(),'nice',os.nice(0),'weights start',w0,'verification prereg',h0)
        full();metrics.check_numbers(source,text)
        assert sha(wf)==w0 and sha(here/'PREREG.md')==h0
        print('Independent audit PASS. Final weights',sha(wf),'verifier preregistration',sha(here/'PREREG.md'),'seconds',round(time.monotonic()-start,2))
        print('\n--- Exact replay receipt, distinct from independent calculation ---')
        print(replay,end='')
    print('D126-v independent numerical checks PASS; see output.txt')
