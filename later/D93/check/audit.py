"""Numerical & design audit for D93. Run via dpy from D93-v after replay.py.
No import, execution or modification of producer's code; use fresh causal
rescoring, decoded texts and pre-specified ordering. All tests are verifier
checks of this one fixed study, not additional confirmatory discoveries.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from datetime import datetime
import hashlib, gzip, json, re, itertools
import torch as t

t.set_default_dtype(t.float64); t.set_num_threads(1); t.set_grad_enabled(False)
if t.get_num_interop_threads()!=1: t.set_num_interop_threads(1)
D=Path('../20261225-burn-D93'); W=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
SHA='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
S='春夏秋冬'; IM=('花桃蝶草暖','荷螢','葉黃落霜','雪寒冷'); SY=''.join(IM)+S
IC=('桃蝶','荷螢','葉霜','雪寒'); DROP=('桃蝶草暖',*IM[1:]); FROST=(*IM[:2],'葉黃落','雪寒冷霜')
N=1024; n=128; ARMS=('STOCK','BAN','OFF'); B=4000; P=2000
out=(D/'output.txt').read_text(); line=['']+out.splitlines()
brief=(D/'brief.md').read_text(); index=(D/'index_line.txt').read_text()

def hashof(b): return hashlib.sha256(b).hexdigest()
def sha(path): return hashof(path.read_bytes())
def log(*args):
    s=' '.join(map(str,args)); print(s,flush=True)
    with open('output.txt','a') as f: print(s,file=f)
def need(k,*args):
    for x in args: assert str(x) in line[k],(k,x,line[k])

def records():
    replay=Path('replay.log').read_text(); assert 'END REPLAY PASS' in replay
    screen=Path('screen.txt').read_text() if Path('screen.txt').exists() else ''
    Path('output.txt').write_text(screen+'\n'+replay+'\n'+Path('implementation.md').read_text()+'\n')
    log('D93-v independent audit of 20261225-burn-D93. 2026-12-25. D23 compared by pattern; not its theme lists, denominator or estimand.')
    log('Audit sha256',sha(Path(__file__)))
    assert sha(W)==SHA
    prereg=(D/'PREREG.md').read_bytes(); head=prereg.split(b'\n\n2026-12-25 19:58 EST')[0]+b'\n'
    osum=json.loads((D/'sampling.json').read_text())
    assert hashof(head)==osum['reg'] and osum['reg'] in (D/'generate.py').read_text()
    need(4,hashof(head)); need(415,hashof(head)); log('PASS frozen registration prefix sha256',hashof(head),'in pre-run sampler, sampling.json, and output start/end.')
    primary=out.split('\nEXPLORATORY — flower.py')[0].encode(); check=hashof(primary)
    need(419,check); assert check.encode() in prereg
    log('PASS registered-output prefix sha256',check,'preserved before labeled post-result cross-tab.')
    for f in ['brief.md','index_line.txt','output.txt','PREREG.md','generate.py','analyze.py','flower.py','sample_n.txt','sampling.json','progress.log','part-000.pt','part-064.pt','poem.txt','continuations.jsonl.gz','late-blocks.tsv.gz']:
        path=D/f; hx=sha(path); stamp=datetime.fromtimestamp(path.stat().st_mtime).isoformat()
        if f.endswith('.py') or f.endswith('.gz'): assert hx in out
        log('source',f,stamp,'sha256',hx)
    def mt(name): return (D/name).stat().st_mtime
    assert mt('generate.py')<mt('poem.txt')<mt('analyze.py')<mt('part-000.pt')<mt('part-064.pt')<mt('sample_n.txt')<mt('continuations.jsonl.gz')<mt('flower.py')<mt('output.txt')<mt('brief.md')
    assert 'none' not in index.lower() and 'FAIL' not in out and out.count('D93 PREREGISTERED VERDICT:')==1
    # Timing check uses wall-clock entries, independent of the logged projection.
    lines=(D/'progress.log').read_text().splitlines(); assert 'probabilities and draws OK' in lines[2]
    start=datetime.fromisoformat(lines[2][:19]); cutoff=datetime.fromisoformat('2026-12-25 20:21:30')
    for k,s in zip((64,128),lines[-2:]):
        assert 'prefix '+str(k)+'/512' in s
        done=datetime.fromisoformat(s[:19]); projected=start+2*(done-start)
        log('Budget:',k,'complete',done,'doubling projects',projected,'cutoff',cutoff,'stop',projected>cutoff)
        assert (k==128)==(projected>cutoff)
    assert n==osum['n']==int((D/'sample_n.txt').read_text())
    log('PASS fallback 128 not 512, balanced power of two. Dated annotations are consistent with available logs; no external timestamp of the annotations or proof of what the writer saw.')
    need(1,'20261225-burn-D93','D93'); need(2,'n=128','512'); need(5,SHA); need(9,'33/33'); need(17,*IM,S); need(18,'8 frames','1024 paired seeds','4096 per seasonal arm','13312 poems','0.85','80 steps'); need(21,'104/104')
    need(25,'41–80','1000','95%','4000','93093','1.25 (25%)','>=3/4','lower >1'); need(377,'64 bare')
    need(414,SHA); need(454,SHA)
    assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D93') and all(('\n## '+s+'\n') in brief for s in ('Verified','What it means','Open questions'))
    assert len(index.strip().splitlines())==1 and all('REFUTED' in s for s in (brief,index))
    log('PASS gates, required title/tags/sections and single index line.')

def widths(q): return t.quantile(q,t.tensor([.025,.975]),dim=0)
def population(n):
    # One seed resampled as a unit within each of 8 frame strata. Generate
    # indices in a single tensor; use histogram counts instead of scatter_add.
    ix=t.randint(n,(B,8,n),generator=t.Generator().manual_seed(93093))
    rr=ix+t.arange(B*8).reshape(B,8,1)*n
    hist=t.bincount(rr.flatten(),minlength=B*8*n).reshape(B,8,n)
    assert (hist.sum(-1)==n).all()
    return hist.reshape(B,-1).double()/(8*n)

def block(m,groups=IM):
    # Matrix multiplication tags each hit or probability with its list. Columns
    # of the return value: average matching exposure and average nonmatch exposure.
    tag=t.tensor([[int(c in g) for g in groups] for c in SY],dtype=t.float64)
    z=m@tag; assert z.shape[1:]==(4,4)
    own=t.stack([z[:,j,j] for j in range(4)],dim=1)
    ctl=t.stack([z[:,[u for u in range(4) if u!=j],j].mean(1) for j in range(4)],dim=1)
    return z,t.stack((own,ctl),-1)

def stats(label,m,slots,k,groups=IM,detail=False,sampled=False):
    z,pair=block(m,groups); v=pair.mean(1)*1000/slots
    a,b=v.mean(0); delta=a-b; ratio=a/b; boot=bootN if len(m)==N else bootK
    ra,rb=(boot@v).unbind(1); lo,hi=widths(ra/rb); dl,dh=widths(ra-rb)
    ratios=pair.sum(0)[:,0]/pair.sum(0)[:,1]; breadth=int((ratios>1).sum())
    need(k,f'own={a:.6f}',f'other={b:.6f}',f'diff={delta:+.6f}',f'R={ratio:.6f}',f'positive={breadth}/4',f'CI_R=[{lo:.6f}, {hi:.6f}]',f'CI_diff=[{dl:+.6f}, {dh:+.6f}]')
    rounded=f'{a:.3f} vs {b:.3f}, Δ {delta:+.3f} [{dl:+.3f}, {dh:+.3f}], R {ratio:.3f} [{lo:.3f}, {hi:.3f}]'
    need(k+1,rounded)
    if sampled:
        num=round(float(pair[...,0].sum())); den=round(float(3*pair[...,1].sum()))
        need(k,f'draws={num} vs {den}/3 denom={slots*len(m)*4}')
        log('  raw draws:',num,'vs',str(den)+'/3')
    log('PASS src',k,label,rounded, f'  R={ratio:.6f} [{lo:.6f}, {hi:.6f}]',f'{breadth}/4 positive')
    if detail:
        for j,c in enumerate(S):
            x,y=(pair[:,j]*1000/slots).mean(0); r=ratios[j]
            u,w=(boot@pair[:,j]).unbind(1); l,h=widths(u/w)
            need(k+2+j,c,f'own={x:.6f}',f'other={y:.6f}',f'R={r:.6f}',f'CI_R=[{l:.6f}, {h:.6f}]')
            log('    ',c,f'R={r:.6f} [{l:.6f}, {h:.6f}]')
        need(k+6,f'{ratios.mean():.6f}')
    return dict(r=ratio.item(),lo=lo.item(),hi=hi.item(),pos=breadth,v=v,z=z)

def shuffles(obj,arm,k,g):
    # Directly accumulate probabilities selected by each random cue assignment.
    # Keep the registered random stream, not the producer's permutation code.
    z=obj['z']; perms=t.tensor(list(itertools.permutations(range(4))))
    vals=[]; b=t.arange(len(z))[:,None]
    for i in range(0,P,100):
        pix=perms[t.randint(24,(len(z),100),generator=g)]
        right=sum(z[b,j,pix[:,:,j]] for j in range(4)).sum(0)
        vals.extend((right/((z.sum()-right)/3)).tolist())
    r=t.tensor(vals); l,h=widths(r); fp=(r>=1.25).double().mean(); sensitive=(1.25*r>h).double().mean()
    need(k,arm,'random reassignments=2000','93094',f'null_R=[{l:.6f}, {h:.6f}]',f'mean={r.mean():.6f}',f'fraction>=1.25={fp:.6f}',f'upper null={sensitive:.6f}')
    log('PASS',arm,'2000 within-block cue shuffles',f'null_R=[{l:.6f}, {h:.6f}]',f'{int((r>=1.25).sum())}/2000 >=1.25; {int((r*1.25>h).sum())}/2000 scaled clear upper null')
    assert fp==0 and sensitive==1
    # Independent checks of precision for the practical null, and robustness to
    # removing a whole frame. Not substitutions for the registered bootstrap.
    v=obj['v'].reshape(8,n,2); contrast=v[...,0]-1.25*v[...,1]
    se=(contrast.var(dim=1).sum()/n).sqrt()/8
    fr=v.mean(1); omitted=fr.sum(0)-fr; rr=omitted[:,0]/omitted[:,1]
    log('  Verifier sensitivity (unregistered):',arm,f'own minus 1.25×other per 1000={contrast.mean():+.6f}, stratified seed SE={se:.6f}, z={contrast.mean()/se:+.3f}; leave-one-frame-out R range [{rr.min():.6f}, {rr.max():.6f}].')
    # Compare switching the entire cue key (shared over seeds) with blockwise
    # shuffling: is the choice of the spring marker doing most of the work?
    M=z.sum(0); a=M[t.arange(4),perms].sum(-1); alt=3*a/(M.sum()-a)
    assert abs(float(alt[0])-obj['r'])<1e-10
    log('  Verifier descriptive only: among 24 fixed mappings,',int((alt>=1.25).sum()),'at or above 1.25; range keeping 春→spring',f'{alt[:6].min():.6f}..{alt[:6].max():.6f}; moving it {alt[6:].min():.6f}..{alt[6:].max():.6f}.')

def recount():
    cnt=t.zeros(N,13,len(SY)); first=t.zeros_like(cnt); adj=t.zeros(3,N,4,2); anyflower=t.zeros(3,N,4)
    with gzip.open(D/'continuations.jsonl.gz','rt') as f:
        for j,row in enumerate(f):
            b,a=divmod(j,13); item=json.loads(row); text=item['continuation']; tail=text[40:]; assert len(tail)==40
            cnt[b,a]=t.tensor([tail.count(c) for c in SY]); first[b,a]=t.tensor([int(c in tail and c not in text[:40]) for c in SY])
            if a==12: continue
            h,p=divmod(a,4); assert S[p]==item['cue']
            anyflower[h,b,p]=int('花' in tail)
            for prev,cur,succ in zip(text[39:],text[40:],text[41:]):
                if cur=='花': adj[h,b,int(prev=='春')+2*int(succ=='兒'),int(p!=0)]+=1
    assert j+1==13312 and cnt[:,4:8,-4:].sum()==0
    return cnt,first,adj,anyflower

def flowers(h,arm,late,first,raw,rawfirst,adj,anyflower):
    comp=[]; start=(421,432,443)[h]
    for sel in (('花','','',''),DROP):
        for use,obs in ((first,rawfirst),(late-first,raw-rawfirst)):
            v=block(use,sel)[1].mean(1)*25
            delta=v[:,0]-v[:,1]; d=delta.mean(); l,r=widths(bootN@delta)
            num=block(obs,sel)[1].sum(1); samp=(num[:,0]-num[:,1])*1000/160
            a,b=widths(bootN@samp); hits=f'{round(float(num[:,0].sum()))} vs {round(float(num[:,1].sum()*3))}/3'
            k=start+len(comp); comp.append(delta)
            need(k,arm,f'expected {d:+.6f} [{l:+.6f}, {r:+.6f}]',f'rounded {d:+.3f} [{l:+.3f}, {r:+.3f}]',f'sampled {samp.mean():+.6f} [{a:+.6f}, {b:+.6f}]','draws='+hits)
            log('PASS src',k,arm,'花' if sel[0]=='花' else 'other','first' if len(comp)%2 else 'repeat',f'{d:+.3f} [{l:+.3f}, {r:+.3f}]',hits)
    d=sum(comp); share=comp[1].mean()/d.mean()*100
    need(start+4,f'{d.mean():+.6f}',f'{share:.1f}%'); log('PASS',arm,'returning 花 point contribution to net excess',f'{share:.1f}%')
    for i in range(4):
        x,y=adj[h,:,i].T; excess=x-y/3; avg=excess.sum(); l,u=widths((bootN@excess)*N)
        hits=f'{int(x.sum())} vs {int(y.sum())}/3'
        need(start+6+i,hits,f'{avg:+.3f} [{l:+.3f}, {u:+.3f}]')
        if i==0: log('PASS',arm,'41–79 neither 春 on left nor 兒 on right',hits,f'Δ {avg:+.3f} [{l:+.3f}, {u:+.3f}]')
    # 'More likely to write 花' might mean incidence per poem as well as
    # per-position rate. Ensure that alternate reading is not opposite.
    x=anyflower[h,:,0]; y=anyflower[h,:,1:].mean(-1); l,u=widths(bootN@(x-y))
    log('  Verifier secondary only, any late 花 per continuation:',arm,f'spring {x.mean():.6f} other {y.mean():.6f}, Δ {(x-y).mean():+.6f} [{l:+.6f}, {u:+.6f}]')
    if h==0:
        dx=comp[1]-comp[0]; l,u=widths(bootN@dx)
        log('  Verifier secondary only, repeated minus first 花 excess, expected per 1000',f'{dx.mean():+.6f} [{l:+.6f}, {u:+.6f}]')
        pos=late[:,:,0].mean(0)*25; need(198,f'{pos[0]:.6f}:{pos[1:].mean():.6f}')

def shares(m):
    for late,nslots,k in [(False,80,94),(True,40,96)]:
        z=m[:,:,4:6].sum(2) if late else m[:,:,:6].sum(2)
        for alt in (False,True):
            ds=[]
            for group in (S,IM):
                _,pair=block(z[:,:4],group)
                ref=pair[:,:,1].mean() if not alt else z[:,12,[SY.index(x) for w in group for x in w]].sum(1).mean()/4
                ds.append((pair[:,:,0].mean()-ref)*1000/nslots)
            share=ds[0]/sum(ds)
            need(k+int(alt),f'name_gain={ds[0]:+.6f}',f'image_gain={ds[1]:+.6f}',f'combined={sum(ds):+.6f}',f'name_fraction={share:.6f}')
            log('PASS name gain share', '41–80' if late else '1–80','vs bare' if alt else 'vs others',f'{share:.6f}')

def ledger():
    # Numeric evidence by location: separate table rows, not a global search
    # in which a decimal could match a digest/other arm or a reversed sign.
    proof={2:[16],4:[1],6:[25],10:[18,25],12:[18,25],16:[27],17:[51],18:[66],20:[25,34,58,73],24:[42,80,94,95,16],25:[28,29,30,31,109,111,102],26:[25,27,160,157,232],27:[124,377,387,394],29:[420,422,425,421,426,427],31:[1,2,9,18,21,25,40,64],35:[444,420],39:[18]}
    # The dash in the model ID EIM-1 is a separator, not a minus sign.
    tok=lambda x:re.findall(r'[+\-]?\d+(?:\.\d+)?',x.replace('EIM-1','EIM1'))
    log('\nNumeric ledger: author doc line -> source output lines [numeric tokens, including IDs].')
    for doc,text,cite in [('brief.md',brief,proof),('index_line.txt',index,{1:[1,25,27,42,51,111,425]})]:
        total=0
        for k,l in enumerate(text.splitlines(),1):
            nums=tok(l)
            if not nums: continue
            target=' '.join(line[i] for i in cite[k]); qty=tok(target)
            assert all(y in qty for y in nums),(doc,k,[y for y in nums if y not in qty],target)
            total+=len(nums); log(doc,k,'->',','.join(map(str,cite[k])),':',' '.join(nums))
        assert total==len(re.findall(r'\d+(?:\.\d+)?',text))
        log('PASS',doc,f'{total}/{total}','numeric references covered.')

def run():
    records()
    assert sha(Path('recomputed.pt')) in Path('replay.log').read_text()
    raw=t.load('recomputed.pt',map_location='cpu',weights_only=True)
    assert raw['alphabet']==SY
    m=raw['vals']; fixed=raw['fixed']; assert tuple(m.shape)==(N,13,10,len(SY))
    cnt,first,adj,anyflower=recount(); global bootN,bootK
    bootN=population(n); bootK=population(64)
    log('\nUnits per 1000 positions, central 95%, 4000 paired bootstrap resamples stratified inside 8 frames, torch seed 93093. Literal echo scored separately. Primary 41–80; 25% bar; both STOCK and BAN required.')
    g=t.Generator().manual_seed(93094); main=[]; echo=[]
    for h,arm in enumerate(ARMS):
        cols=slice(4*h,4*h+4); p=m[:,cols]; late=p[:,:,4]+p[:,:,5]; k=(26,50,65)[h]
        obj=stats(arm+' images',late,40,k,detail=True); main.append(obj)
        stats(arm+' draws',cnt[:,cols],40,k+7,detail=True,sampled=True)
        if h!=1:
            k2=41 if h==0 else 79
            echo.append(stats(arm+' names',late,40,k2,S,True))
            stats(arm+' names (draws)',cnt[:,cols],40,k2+7,S,sampled=True)
        if h<2: shuffles(obj,arm,(40,64)[h],g)
        for name,base,group in [('iconic',101,IC),('no 花',108,DROP),('winter frost',115,FROST)]: stats(arm+' '+name,late,40,base+2*h,group)
        stats(arm+' first step',p[:,:,0],1,(123,214,287)[h]); k3=(156,231,320)[h]
        stats(arm+' first use',p[:,:,6],40,k3)
        stats(arm+' repeat use',late-p[:,:,6],40,k3+3)
        flowers(h,arm,late,p[:,:,6],cnt[:,cols],first[:,cols],adj,anyflower)
        for j,slot in enumerate((1,8)):
            a=p[:,0,:j+1,0].sum(1).mean()*1000/slot; b=p[:,1:,:j+1,0].sum(2).mean()*1000/slot
            need((198,271,362)[h],f'{a:.6f}:{b:.6f}')
            log('PASS',arm,'early 花 per 1000 through step',slot,f'{a:.6f}:{b:.6f}')
    shares(m)
    for i,(who,k) in enumerate((('stock',378),('vocabulary-only',396))):
        z=fixed[i].reshape(-1,4,3,len(SY)); assert len(z)==512
        for s,L in enumerate([1,7,40]):
            stats('fixed '+who+' images',z[:,:,s],L,k+4*s,detail=(s==2))
            stats('fixed '+who+' names',z[:,:,s],L,k+4*s+(7 if s==2 else 2),S)
    assert echo[0]['r']>2 and echo[0]['r']>echo[1]['r']
    positive=[o['r']>=1.25 and o['lo']>1 and o['pos']>=3 for o in main[:2]]
    negative=[o['hi']<1.25 for o in main[:2]]
    verdict='SUPPORTED' if all(positive) else ('REFUTED' if any(negative) else 'INCONCLUSIVE')
    need(91,verdict); assert verdict=='REFUTED' and negative==[False,True] and all(o['lo']>1 for o in main[:2])
    log('PASS D93:',verdict,'at 1.25 in both arms jointly. STOCK, BAN support gates',positive,'upper bound below bar',negative)
    ledger(); log('sha256 end',sha(W)); assert sha(W)==SHA
    log('END AUDIT PASS')
if __name__=='__main__': run()
