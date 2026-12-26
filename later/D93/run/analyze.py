"""D93 preregistered analysis. From run dir: campaign dpy generate.py, then dpy analyze.py.
If sampling is absent, this script also does that step. No packages beyond stock lane torch.
Result files: output.txt (canonical), continuations.jsonl.gz, late-blocks.tsv.gz.
"""
import sys
sys.dont_write_bytecode = True
import collections, gzip, hashlib, itertools, json, math, os, time
from pathlib import Path
import generate as G
from generate import (torch, S, MARK, IMAGES, FRAMES, MODES, ARMS, FIRST, N, LEN, TEMP,
                      BINS, SHA, REG, RITUAL, prompt, sha, WEIGHTS)

F=len(FRAMES)
I=len(IMAGES)
BOOT=4000
REPS=2000
SENS={
    'iconic': ('桃蝶','荷螢','葉霜','雪寒'),
    'drop-flower': ('桃蝶草暖','荷螢','葉黃落霜','雪寒冷'),
    'frost-winter': ('花桃蝶草暖','荷螢','葉黃落','雪寒冷霜')
}
NAMES=tuple(S)
LATE=slice(4,6)
ALL=slice(0,6)
W=None

def seed_of(i,n):
    return FIRST+N*(i//n)+i%n

def say(*args):
    print(*args, file=OUT,flush=True)
    print(*args,flush=True)

def gate(msg,b):
    say('PASS' if b else 'FAIL',msg)
    if not b: raise ValueError(msg)

def read_parts(m):
    info=json.loads(Path('sampling.json').read_text())
    n=int(Path('sample_n.txt').read_text()) if Path('sample_n.txt').exists() else N
    gate(f'balance n={n} per frame; registered goal {N}; budget fallback={n<N}',n in (64,128,256,512) and info['n']>=n)
    say('seed convention: 93000001 + 512*f + j. Frozen n before outcomes. See PREREG.md, progress.log for cutoff. Run label 20261225-burn-D93, runner-astra.')
    gate('registration sha256 start='+info['reg'],G.registration()==info['reg']==REG)
    gate('weights sha256 pre-generation='+info['weights'],info['weights']==info['after']==SHA==sha(WEIGHTS))
    gate('sampler sha256='+info['source'],sha('generate.py')==info['source'])
    say('analysis sha256='+sha(__file__),'daughter.py='+info['model'],'config.json='+info['config'])
    say('CPU, threads='+str(torch.get_num_threads()),'torch='+str(torch.__version__), 'float64')
    rows=info['preflight']; same=sum(r['same'] for r in rows)
    gate(f'{same}/33 stock generate strings exactly reproduced',same==33)
    for arm in MODES:
        vv=[e for e in rows if e['mode']==arm]; err=max(e['maxerr'] for e in vv); k=sum(e['n'] for e in vv)
        gate(f'{arm} trajectories vs full forward, all categorical draws exact, n={k} x {LEN}, max absolute probability error={err:.4g} <1e-9',err<1e-9 and k==(33 if arm=='STOCK' else 32))
    parts=[]
    for j in range(0,n,G.STRIDE):
        file=G.cache_file(j); assert sha(file)==info['parts'][file.name]
        d=torch.load(file,weights_only=True,map_location='cpu')
        assert d['j']==j and d['source']==info['source']
        parts.append(d)
    x=torch.cat([p['paths'] for p in parts],1).long()
    stats=torch.cat([p['stats'] for p in parts],1)
    gate('checked part digests, dimensions, all paths, no id 1, BAN emits no season',
         tuple(x.shape)==(F,n,13,LEN) and tuple(stats.shape)==(F,n,13,10,len(MARK)) and x.min()>=0 and x.max()<384 and
         not (x==1).any() and not torch.isin(x[:,:,4:8],torch.tensor(m.encode(S))).any() and torch.isfinite(stats).all())
    gate('conditional probability totals valid',stats.min()>=0 and (stats[:,:,:,:6].sum(-1)<=torch.tensor([b-a for a,b in BINS])+1e-10).all() and
         (stats[:,:,:,6:]<=stats[:,:,:,LATE].sum(3,keepdim=True)+1e-10).all() and not stats[:,:,4:8,:,-4:].any())
    gate('ritual poem.txt: bare ~, temperature '+str(TEMP)+' seed '+str(RITUAL),
         sha('poem.txt')==info['poem'] and m.generate('~',LEN,temperature=TEMP,seed=RITUAL)+'\n'==Path('poem.txt').read_text())
    say('Study design: D93 on Daughter EIM-1; D23 opening-echo comparison; D37 known 冬→月 not counted.')
    say('frames:',*FRAMES,'; season order',S,'; images',*IMAGES,'; bare ~')
    say(f'{F} frames x {n} blocks = {F*n} paired seeds; {I} seasons x {len(MODES)} arms + 1 bare per block; {F*n*I} per seasonal arm, {F*n} bare, {x.numel()//LEN} poems, {x.numel()} generated steps. temperature {TEMP}; {LEN} steps; late 41–80, {F*n*I*40} steps per seasonal arm.')
    say('seed ranges:', *[f'{seed_of(k*n,n)}..{seed_of(k*n+n-1,n)}' for k in range(F)])
    say('POST-mask post-temperature conditional masses and actual draws on each arm’s own sampled paths. Equal fixed-slot denominators. All rates per 1000 positions. Image lists and prompts are disjoint.')
    return x.reshape(F*n,13,LEN),stats.reshape(F*n,13,10,len(MARK))

def spot_check(m,x,stats):
    # Audit archived, not just pilot, trajectories. Score complete pages independently.
    off=G.reference_off(m); mx=0.; k=0; n=len(x)//F
    for f,frame in enumerate(FRAMES):
        i=f*n+(17*f+11)%n
        s=FIRST+f*N+(17*f+11)%n
        for a,(mode,c) in enumerate(ARMS):
            p=prompt(frame,c); ids=torch.cat([torch.tensor(m.encode(p)),x[i,a,:-1]])[None,:]
            q=G.reference_q(off if mode=='OFF' else m,ids,len(p),mode=='BAN')[0]
            rng=torch.Generator().manual_seed(s)
            seq=[int(torch.multinomial(row,1,generator=rng)) for row in q]
            assert seq==x[i,a].tolist()
            ref=q[40:,m.encode(MARK)].sum(0)
            mx=max(mx,(ref-stats[i,a,LATE].sum(0)).abs().max().item()); k+=1
    gate(f'archived-path independent full-forward replay {k}/{k}, max late expected-count error {mx:.5g}',mx<1e-9)

def save_and_recount(m,x,stats):
    # A public-text representation of each continuation; no training text, no weights.
    draws=torch.empty_like(stats)
    n=len(x)//F; ids=torch.tensor(m.encode(MARK))
    own=torch.tensor(m.encode(''.join(c*len(s) for c,s in zip(S,IMAGES))+S))
    for f,frame in enumerate(FRAMES):
        sl=slice(f*n,(f+1)*n); v=x[sl]
        hit=v[:,:,:,None]==ids
        z=draws[sl]
        for a,(lo,hi) in enumerate(BINS): z[:,:,a]=hit[:,:,lo:hi].sum(2)
        z[:,:,6]=hit.any(2).long()-hit[:,:,:40].any(2).long()
        z[:,:,7]=(hit[:,:,40:] & ((v[:,:,:-1]==0).cumsum(2)[:,:,39:]>0)[:,:,:,None]).sum(2)
        prev=v[:,:,39:79]
        z[:,:,8]=(hit[:,:,40:] & torch.isin(prev,ids[-4:])[:,:,:,None]).sum(2)
        z[:,:,9]=(hit[:,:,40:] & (prev[:,:,:,None]==own)).sum(2)
    with open('continuations.jsonl.gz','wb') as fout,gzip.GzipFile(filename='',fileobj=fout,mode='wb',mtime=0,compresslevel=5) as fp:
        for i,block in enumerate(x.tolist()):
            f=i//n
            for a,(mode,c) in enumerate(ARMS):
                text=m.decode(block[a]); p=prompt(FRAMES[f],c)
                line=dict(seed=seed_of(i,n),frame=f,arm=mode,cue=c,prompt=p,continuation=text)
                fp.write((json.dumps(line,ensure_ascii=False,separators=(',',':'))+'\n').encode())
    # Separate pure string recount on the saved artifact for each arm, all four targets.
    chk=[[[0]*len(MARK) for _ in ARMS] for _ in range(F)]
    with gzip.open('continuations.jsonl.gz','rt',encoding='utf8') as fp:
        for count,line in enumerate(fp,1):
            i,a=divmod(count-1,13); f=i//n
            entry=json.loads(line); mode,c=ARMS[a]; t=entry['continuation']
            assert (entry['seed'],entry['frame'],entry['arm'],entry['cue'],entry['prompt'])==(FIRST+f*N+i%n,f,mode,c,prompt(FRAMES[f],c))
            assert len(t)==80 and '＊' not in t and (mode!='BAN' or set(t).isdisjoint(S))
            for k,token in enumerate(MARK): chk[f][a][k]+=t[40:].count(token)
    want=draws[:,:,LATE].reshape(F,n,13,2,-1).sum((1,3))
    gate(f'saved-text independent late recount across {count} rows x {len(MARK)} symbols, by arm and frame; continuations.jsonl.gz sha256={sha("continuations.jsonl.gz")}',
         count==len(x)*len(ARMS) and (want==torch.tensor(chk)).all())
    with open('late-blocks.tsv.gz','wb') as fout,gzip.GzipFile(filename='',fileobj=fout,mode='wb',mtime=0,compresslevel=5) as fp:
        fp.write(('seed\tframe\tarm\tcue\t'+'\t'.join('expected_'+ch for ch in MARK)+'\n').encode())
        for i,block in enumerate(stats[:,:,LATE].sum(2).tolist()):
            for a,(mode,c) in enumerate(ARMS):
                line=f'{seed_of(i,n)}\t{i//n}\t{mode}\t{c}\t'+'\t'.join(format(z,'.17g') for z in block[a])
                fp.write((line+'\n').encode())
    say('late-blocks.tsv.gz holds expected counts (not per 1000), sha256='+sha('late-blocks.tsv.gz'))
    return draws

def page_probe(m,x):
    # Identical generated baselines after last prompt token. Scores aligned to original 1..80.
    n=len(x)//F; off=G.reference_off(m)
    all_data=[]; off_data=[]; errs=[]
    for f,frame in enumerate(FRAMES):
        tails=x[f*n:f*n+64,12]
        a=[]; b=[]
        for t in range(0,len(tails),8):
            p=torch.tensor([m.encode(prompt(frame,c)) for c in S]*len(tails[t:t+8]))
            ids=torch.cat([p,tails[t:t+8,:-1].repeat_interleave(4,0)],1)
            for ref,out in [(m,a),(off,b)]:
                q=G.reference_q(ref,ids,len(frame))[:,:,m.encode(MARK)]
                z=torch.stack([q[:,l:h].sum(1) for l,h in BINS],1)
                out.append(z.reshape(-1,4,6,len(MARK)))
        all_data.append(torch.cat(a)); off_data.append(torch.cat(b))
    return torch.cat(all_data),torch.cat(off_data)

def weights(n):
    # W[r,b] records how often seed block b occurs in bootstrap replicate r.
    g=torch.Generator().manual_seed(93093)
    mat=torch.empty(BOOT,n*F)
    for l in range(0,BOOT,100):
        idx=torch.randint(n,(100,F,n),generator=g)+n*torch.arange(F)[None,:,None]
        mat[l:l+100].zero_().scatter_add_(1,idx.flatten(1),torch.ones((100,F*n)))
    assert (mat.view(BOOT,F,n).sum(2)==n).all()
    return mat/(n*F)

def matrix(z,lists=IMAGES):
    # z[block,cue,token] -> M[block,cue,target list] in expected counts or hits
    assert z.shape[1]==4
    return torch.stack([z[:,:,[MARK.index(k) for k in s]].sum(-1) for s in lists],2)

def pairs(M):
    d=M.diagonal(dim1=1,dim2=2)
    return d,(M.sum(1)-d)/3

def ci(v):
    q=v.quantile(torch.tensor([.025,.975])).tolist()
    return tuple(q)

def div(a,b): return float(a/b) if b>0 else float('nan')

def compare(label,M,slots,boot=False,detail=False,counts=False):
    d,o=pairs(M)
    vs=torch.cat([d,o],1)*1000/slots
    point=vs.mean(0)
    a,b=point[:4],point[4:]
    A,B=a.mean(),b.mean()
    r=div(A,B); signs=int((a>b).sum())
    line=f'{label:30s} own={A:.6f} other={B:.6f} diff={A-B:+.6f} R={r:.6f} positive={signs}/4'
    if counts:
        line+=f' draws={int(d.sum()):d} vs {round(float(o.sum())*3):d}/3 denom={len(d)*4*slots}'
    lo=hi=float('nan')
    if boot:
        z=W@vs; da=z[:,:4]; db=z[:,4:]; x=da.mean(1); y=db.mean(1)
        lo,hi=ci(x/y); dl,dh=ci(x-y)
        line+=f' CI_R=[{lo:.6f}, {hi:.6f}] CI_diff=[{dl:+.6f}, {dh:+.6f}]'
    say(line.replace('R=nan','R=undefined'))
    if boot and math.isfinite(r):
        say(f'  rounded: {label}  {A:.3f} vs {B:.3f}, Δ {A-B:+.3f} [{dl:+.3f}, {dh:+.3f}], R {r:.3f} [{lo:.3f}, {hi:.3f}]')
    if detail:
        for j,c in enumerate(S):
            q=div(a[j],b[j]); row=f'  {c}  own={a[j]:.6f} other={b[j]:.6f} diff={a[j]-b[j]:+.6f} R={q:.6f}'
            if counts: row+=f' draws={int(d[:,j].sum())} vs {round(float(o[:,j].sum())*3)}/3'
            if boot:
                l,h=ci(da[:,j]/db[:,j]); row+=f' CI_R=[{l:.6f}, {h:.6f}]'
            say(row)
        say(f'  macro mean of target ratios={(a/b).mean():.6f}')
    return dict(r=r,lo=lo,hi=hi,signs=signs,A=float(A),B=float(B))

def shuffle_ctrl(M,label,g):
    # Reassign the four cues within each block, independent permutations across blocks.
    idx=torch.tensor(list(itertools.permutations(range(4))))
    D=M[:,torch.arange(4)[None,:],idx].sum(2) # [blocks,24]
    total=M.sum(); vals=[]
    for t in range(0,REPS,100):
        j=torch.randint(len(idx),(len(M),100),generator=g)
        a=D.gather(1,j).sum(0)
        vals.append(3*a/(total-a))
    ratios=torch.cat(vals); lo,hi=ci(ratios)
    cross=float((ratios>=1.25).double().mean()); power=float((ratios*1.25>hi).double().mean())
    say(f'{label} random reassignments={REPS}, seed stream 93094: null_R=[{lo:.6f}, {hi:.6f}] mean={ratios.mean():.6f} fraction>=1.25={cross:.6f}, scaled-null 1.25 clears upper null={power:.6f}', 'LOW PRECISION' if power<.8 else 'OK')
    return power

def combined(label,data,bare,win,nslots):
    # Same image list and same name counted for bare, unlike an opening where signs are already given.
    z=data[:,:,win].sum(2); base=bare[:,None,win].sum(2).expand(-1,4,-1)
    cols=[]
    for lists in [NAMES,IMAGES]:
        d,o=pairs(matrix(z,lists)); v=matrix(base,lists).mean()
        cols.append([float(q)*1000/nslots for q in (d.mean(),o.mean(),v)])
    for j,ref in [(1,'other'),(2,'bare')]:
        e,r=[c[0]-c[j] for c in cols]; tot=e+r
        frac=f'{e/tot:.6f}' if tot>0.01 else 'NA'
        say(f'{label} vs {ref}: name_gain={e:+.6f} image_gain={r:+.6f} combined={tot:+.6f} name_fraction={frac}; reference_name={cols[0][j]:.6f} reference_image={cols[1][j]:.6f}')

def results(m,x,stats,draws):
    global W
    n=len(x)//F
    W=weights(n)
    say('\nPrimary: 41–80, per 1000. Percentile 95% CI: 4000 paired block resamples inside frames, seed 93093. Magnitude bar 1.25 (25%); breadth >=3/4; lower >1. Both STOCK and BAN required.')
    v={}; echo={}; sens={}
    g=torch.Generator().manual_seed(93094)
    data=stats[:,:12].reshape(len(x),3,4,10,len(MARK))
    obs=draws[:,:12].reshape(len(x),3,4,10,len(MARK))
    for j,arm in enumerate(MODES):
        late=data[:,j,:,LATE].sum(2)
        M=matrix(late)
        v[arm]=compare(arm+' late images',M,40,True,True)
        compare(arm+' sampled late images',matrix(obs[:,j,:,LATE].sum(2)),40,True,True,True)
        if j<2: sens[arm]=shuffle_ctrl(M,arm,g)
        if arm!='BAN':
            echo[arm]=compare(arm+' late season-name echo',matrix(late,NAMES),40,True,True)
            compare(arm+' sampled late echo',matrix(obs[:,j,:,LATE].sum(2),NAMES),40,True,False,True)
    ok=[]; reject=[]
    for arm in ('STOCK','BAN'):
        z=v[arm]; passes=z['r']>=1.25 and z['lo']>1 and z['signs']>=3
        ok.append(passes); reject.append(z['hi']<1.25)
        tag='inverse' if z['hi']<1 else 'positive but below bar' if z['lo']>1 and z['hi']<1.25 else 'positive' if z['lo']>1 else 'includes parity'
        say(f'{arm} late: {tag}; positive test pass={passes}; upper excludes 1.25={reject[-1]}')
    echo_ok=echo['STOCK']['r']>2 and echo['OFF']['r']<echo['STOCK']['r']
    verdict='SUPPORTED' if all(ok) else ('REFUTED' if any(reject) else 'INCONCLUSIVE')
    if not echo_ok and min(sens.values())<.8: verdict='INCONCLUSIVE (controls)'
    say('Echo calibration stock>2 and OFF below stock:',echo_ok)
    say('D93 PREREGISTERED VERDICT:',verdict,'for sustained >=1.25 beyond-echo lift')
    say('\nSecondary diagnostics, not separate discovery tests. Rates per 1000 slots. Changes from names + images:')
    for win,sz,label in [(ALL,80,'1–80'),(LATE,40,'41–80')]:
        combined('STOCK '+label,data[:,0],stats[:,12],win,sz)
    say('\nLate sensitivity to list assignment:')
    for name,lists in SENS.items():
        say(name,*lists)
        for j,arm in enumerate(MODES):
            compare(arm+' '+name,matrix(data[:,j,:,LATE].sum(2),lists),40,True)
    for j,arm in enumerate(MODES):
        say('\n'+arm+' time trace (sampling probabilities)')
        u=data[:,j]; a=obs[:,j]
        for win,size,label in ([(slice(k,k+1),h-l,f'{l+1}–{h}') for k,(l,h) in enumerate(BINS)] + [(slice(0,4),40,'1–40'),(ALL,80,'1–80')]):
            z=u[:,:,win].sum(2)
            compare('images '+label,matrix(z),size,True)
            if arm!='BAN': compare('names '+label,matrix(z,NAMES),size,True)
        say(arm+' late subcounts per 1000 ALL late slots; differences add for disjoint parts')
        for k,label in enumerate(['first-ever','after generated ~','after any season','after own season'],6):
            m1=matrix(u[:,:,k]); m2=matrix(a[:,:,k]); m3=matrix(u[:,:,LATE].sum(2))-m1
            compare('images '+label,m1,40,k<8 or arm!='BAN')
            compare('sampled '+label,m2,40,False,False,True)
            compare('complement: '+label,m3,40,True)
        say(arm+' split by form; fixed-frame descriptions only')
        y=u.reshape(F,n,4,10,len(MARK))
        for rng,label in [(slice(0,4),'open'),(slice(4,8),'closed')]+[(slice(k,k+1),frame) for k,frame in enumerate(FRAMES)]:
            p=y[rng].reshape(-1,4,10,len(MARK))
            compare(label+' 1–8',matrix(p[:,:,:2].sum(2)),8)
            compare(label+' 41–80',matrix(p[:,:,LATE].sum(2)),40)
        say(arm+' individual image markers per 1000, own:other (each comparison for the named target)')
        for c,lst in zip(S,IMAGES):
            k=S.index(c)
            for ch in lst:
                vals=[]
                for win,size,label in [(slice(0,1),1,'1'),(slice(0,2),8,'1–8'),(LATE,40,'41–80')]:
                    f=u[:,:,win,MARK.index(ch)].sum(2).mean(0)*1000/size
                    vals.append(f'{label} {f[k]:.6f}:{(f.sum()-f[k])/3:.6f}')
                say(' ',c,ch,' | '.join(vals))
    say('\nMatched page intervention (not natural samples). 64 bare continuations/frame repeated after each seasonal opening. No BAN; identical tail within a block.')
    W=weights(64)
    pages=page_probe(m,x)
    for nm,z in zip(['stock','vocabulary-only'],pages):
        for win,size,label in [(slice(0,1),1,'1'),(slice(1,2),7,'2–8'),(LATE,40,'41–80')]:
            compare(nm+' images '+label,matrix(z[:,:,win].sum(2)),size,True,label=='41–80')
            compare(nm+' names '+label,matrix(z[:,:,win].sum(2),NAMES),size,True)
        # The first step has no generated history and MUST match ordinary step 1 with that cue.
        arm=0 if nm=='stock' else 2
        gap=(data[:,arm,:,0].reshape(F,n,4,-1)[:,:64]-z[:,:,0].reshape(F,64,4,-1)).abs().max().item()
        gate(f'fixed-page {nm} step 1 matches free writer, error {gap:.5g}',gap<1e-9)
    return verdict

if __name__=='__main__':
    if not Path('sampling.json').exists(): G.make()
    t=time.monotonic()
    with open('output.txt','w',encoding='utf8') as OUT:
        say('D93 — 20261225-burn-D93, 2026-12-25; seasons beyond echo. Preregistered lexical test.')
        m=G.load_checked()
        x,stats=read_parts(m)
        spot_check(m,x,stats)
        draws=save_and_recount(m,x,stats)
        verdict=results(m,x,stats,draws)
        gate('weight sha256 end='+sha(WEIGHTS),sha(WEIGHTS)==SHA)
        gate('registered text sha256 end='+G.registration(),G.registration()==REG)
        say('DONE D93',verdict,'analysis seconds:',round(time.monotonic()-t,2))
