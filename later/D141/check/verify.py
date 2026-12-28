"""D141-v. Numeric audit, run via dpy in the verifier's directory after replay.py."""
import sys
sys.dont_write_bytecode=True
import csv, gzip, json, re, hashlib, math, itertools, os
from pathlib import Path
import torch as t
t.set_num_threads(1); t.set_num_interop_threads(1); t.set_default_dtype(t.float64); t.set_grad_enabled(False)
assert Path.cwd()==Path(__file__).resolve().parent and os.nice(0)==15
src=Path('../20261227-burn-D141'); old=(src/'output.txt').read_text(); lines=old.splitlines()
record=Path('replay.txt').read_text(); assert 'REPLAY PASS' in record
out=open('output.txt','w',buffering=1); out.write(record)
def log(*args): print(*args,file=out)
def emit(*args): print(*args,flush=True); log(*args)
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
for path in src.iterdir(): assert 'D141 source '+path.name+' '+sha(path) in record
for path in ['replay.py','replay.jsonl.gz','verify.py']: log(path,sha(Path(path)))
# Per-claim log references, not unqualified substring counts. +0.25 is explicitly
# given as +/-0.25 in the decision line, not inferred from an incidental decimal.
refs={1:[1],2:[1],4:[1],8:[65,66,67,139,140,141,509,510,511,545,546,547,583,584,619,620,972],10:[44,45,60,134],
12:[9,15,37,38],14:[19,43],18:[44,45],19:[44,45],20:[44,45],22:[44,46],24:[5,20,22,23,24,25,26,27,28],
28:[934,952],29:[935,953],30:[940,958],31:[941,959],32:[946,964],33:[947,965],
35:[39,44,488,509,510,545,546,562,583,584,619,620,930,967],
37:[2,3,17,18,29,31,32,33,48,68,512,586,970,971],
41:[10,38,47,63,64,137],43:[49,687,688,933,936,951,954,960],45:[9,786,945,948,966],49:[342,786]}
indexrefs={1:[1,68,512,586,931,934,935,940,941,946,947,972]}
for fname,table in [('brief.md',refs),('index_line.txt',indexrefs),('followups.json',{1:[1,46,342,786,860]})]:
    doc=(src/fname).read_text(); tokens=[]
    if fname=='brief.md':
        assert doc.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D141')
        assert re.findall('^## (.*)$',doc,re.M)==['Verified','What it means','Open questions']
    if fname=='index_line.txt': assert len(doc.splitlines())==1
    if fname=='followups.json':
        follow=json.loads(doc); assert 0<len(follow)<=2 and all(set(x)=={'title','goal'} and all(isinstance(y,str) and y for y in x.values()) for x in follow)
    for ln,s in enumerate(doc.splitlines(),1):
        nums=re.findall(r'D\d+|(?<![A-Za-z])[+-]?\d+(?:\.\d+)?(?:/\d+|%)?',s)
        if nums:
            proof=' '.join(lines[q-1] for q in table[ln]); proof=proof.replace('+/-0.25','+0.25 -0.25')
            for num in nums:
                # Permit sentence-ending punctuation after a numeral, not another digit or decimal fraction.
                assert num in old and re.search(r'(?<![\d.])'+re.escape(num)+r'(?!\d|\.\d)',proof),(fname,ln,num,proof)
            log('TRACE',fname,'line',ln,'tokens',*nums,'D141 output lines',*table[ln]); tokens.extend(nums)
    log(fname,len(tokens),'numeric and card references traced (excluding model tag)')
log('Number trace: source line 967 uses +/-0.25, the positive threshold is +0.25. Rows 2/3 and 96-127 checked from weights; D15 output lines 320-323 and D29 line 67 identify the sound sheet.')

# Explicit balanced polynomial interpolation at centered levels ±1/2: the
# pair coefficients are average difference-in-differences and the last is K.
xs=t.tensor(list(itertools.product([-.5,.5],repeat=3)))
a,b,c=xs.T; X=t.stack([t.ones(8),a,b,c,a*b,a*c,b*c,a*b*c],1)
solve=t.linalg.inv(X).T
idx=t.tensor([[0,1],[2,3],[4,5],[6,7]])
def asym(z): return ((z[...,4]+z[...,2])+(z[...,3]+z[...,5]))*.5-z[...,0]-z[...,7]
def decompose(z):
    coeff=z@solve
    keys='mu gainT gainW gainR JTW JTR JWR K'.split()
    d=dict(zip(keys,coeff.unbind(-1))); d['A']=asym(z)
    for col,letter in enumerate('TWR'):
        m=1<<(2-col)
        left=d[letter+'first']=z[...,m]-z[...,0]
        right=d[letter+'last']=z[...,7]-z[...,7^m]
        d['A'+letter]=left-right
    d['JTW0']=d['JTW']-d['K']/2; d['JTW1']=d['JTW']+d['K']/2
    assert (d['A']+d['JTW']+(d['JTR']+d['JWR'])/2).abs().max()<1e-11
    assert (2*d['A']-d['AT']-d['AW']).abs().max()<1e-11
    base=coeff[...,:4]@X[:,:4].T
    odd=base+coeff[...,7,None]*X[:,7]
    assert (coeff@X.T-z).abs().max()<1e-11
    return d,base,odd
# Known counterexamples: head start can move the probability gap even when A=0;
# a pure three-way term has nonzero K but not A. Check the orientation too.
ex=t.stack([2+a+b,2+a+b-1.1*a*b,2+a+b-1.2*a*b*c]); demo=decompose(ex)[0]
assert t.allclose(demo['A'],t.tensor([0.,1.1,0.])) and t.allclose(demo['K'],t.tensor([0.,0.,-1.2]))
log('Analytic additive, negative pair & pure triple check: A',demo['A'].tolist(),'K',demo['K'].tolist(),'on pair probability scale A',asym(2*(ex/.85).sigmoid()-1).tolist())

def show(x): return f'{x:+.5f}'
def join(v): return ' '.join(map(show,v))
def get(prefix):
    sel=[s for s in lines if s.startswith(prefix)]
    assert len(sel)==1,(prefix,len(sel)); return sel[0]
def near_printed(row,expected):
    actual=[float(a) for a in re.findall(r'[+-]\d+\.\d{5}',row)]
    assert len(actual)==len(expected) and max(abs(a-float(x)) for a,x in zip(actual,expected))<=5.000001e-6,(row,actual,expected)
def boot(d,seed):
    n=len(d['A']); draws=t.randint(n,(4000,n),generator=t.Generator().manual_seed(seed))
    # Resample page tensors directly. Same index bank for every summary in the panel.
    matrix=t.stack(list(d.values()),1)
    res=t.cat([matrix[ix].mean(1) for ix in draws.split(100)],0)
    q=t.quantile(res,t.tensor([.025,.975]),dim=0)
    return {key:(v.mean().item(),q[0,j].item(),q[1,j].item()) for j,(key,v) in enumerate(d.items())}
def fmt(u): return f'{u[0]:+.5f} [{u[1]:+.5f}, {u[2]:+.5f}]'
def prob_signed(x): return 2*t.sigmoid(x/.85)-1

def logpower(d,short,maxnull):
    n=len(d['A']); sd=d['A'].std().item(); se=sd/math.sqrt(n); z=(d['A'].mean().item()-.25)/se
    log('precision n',n,'design 95% halfwidth at SD 1',1.96/math.sqrt(n),'rough MDE at 80% vs zero',2.8/math.sqrt(n),'observed SD',sd,'SE',se,'z to +0.25',z,'max |null|',maxnull,'matched actual',short)

cell_file=gzip.open(src/'cells.tsv.gz','rt'); ctl_file=(src/'controls.tsv').open(); cells=csv.reader(cell_file,delimiter='\t'); ctls=csv.reader(ctl_file,delimiter='\t')
assert next(cells)=='panel on seed bg_len bg_sha16 TWR L P你 P我 Ladd Lequal LfixedRMS'.split()
header=next(ctls); assert header[:4]==['panel','on','n','rot']
fields=header[4:]; assert len(fields)==len(set(fields))==20
ncell=nctl=ncis=ncubes=0; maxcell=t.zeros(6); maxctl=0.; maxprob=0.; outcomes={}; anchors=[]; seen={}; notes={}
d91=Path('../20261225-burn-D91/output.txt').read_text().splitlines()
with gzip.open('replay.jsonl.gz','rt') as model:
    for p,line in enumerate(model):
        obj=json.loads(line); group=obj['group']; ks=obj['keys']; n=len(ks)
        data=t.tensor(obj['cells']); means=t.tensor(obj['means']); assert data.shape==(n,2,8,5) and means.shape==(2,63,8)
        if group.startswith('C你'): seen[group[2:]]=data[:,0]
        if group.startswith('C我'): assert t.allclose(data[:,0],seen[group[2:]],rtol=0,atol=1e-11)
        for im,mode in enumerate(['off','on']):
            label=group+' '+mode; seed=141100+(0 if group.startswith('C') else p)
            assert get('PANEL '+label+' ').strip()==f'PANEL {label} n {n} bootstrap seed {seed}'
            native=0 if group[1]=='你' else 7
            L,py,pi,equal,held=data[:,im].unbind(-1); d,fit,odd=decompose(L); assert set(d)==set(fields)
            mass=py+pi; D=py-pi; Dadd=prob_signed(fit)*mass
            pair=D/mass; pairadd=prob_signed(fit); zero=prob_signed(fit-d['mu'][:,None]); Dodd=prob_signed(odd)*mass
            maxprob=max(maxprob,float((.85*t.log(py/pi)-L).abs().max()))
            # Every input identification, condition and numeric field in both tables.
            rows=[]
            for sd,sz,bghash in ks:
                for mask in range(8):
                    rec=next(cells); assert rec[:6]==[group,str(im),str(sd),str(sz),bghash,f'{mask:03b}']
                    rows.append([float(v) for v in rec[6:]]); ncell+=1
            own=t.stack([L,py,pi,fit,equal,held],dim=-1)
            delta=(t.tensor(rows)-own.reshape(-1,6)).abs().amax(0); assert delta.max()<1e-9,(label,delta)
            maxcell=t.maximum(maxcell,delta)
            realshort=L[:64].mean(0); bank=t.cat([realshort[None],means[im]],0); controls=decompose(bank)[0]
            saved=[]
            for slot in range(-1,63):
                record=next(ctls); assert record[:4]==[group,str(im),'64',str(slot)]
                saved.append([float(u) for u in record[4:]]); nctl+=1
            ctlerr=(t.tensor(saved)-t.stack([controls[col] for col in fields],1)).abs().max().item()
            assert ctlerr<1e-9,(label,ctlerr); maxctl=max(maxctl,ctlerr)
            for key in 'A AT AW Tfirst Tlast Wfirst Wlast Rfirst Rlast JTW'.split():
                value=controls[key][0].item(); null=controls[key][1:].abs(); ge=int((null>=abs(value)).sum()); tail=(1+ge)/64
                report=get(f'ROT {label} {key} ')
                phrase=f'n=64 actual={show(value)} |null| median={t.quantile(null,.5):.5f} p95={t.quantile(null,.95):.5f} max={null.max():.5f} ge={ge}/63 tail={tail:.6f}'
                assert phrase in report,(report,phrase)
                if key=='A': short=value; exceed=ge; prob=tail; maxnull=null.max().item()
            bounds=boot(d,seed)
            for key,ci in bounds.items():
                signature=key+'='+fmt(ci)
                assert any(s.startswith(label+' ') and signature in s for s in lines),(label,signature); ncis+=1
            distinct={}
            for j,k in enumerate(ks): distinct.setdefault(k[2],j)
            sub=d['A'][list(distinct.values())].mean(); eq=asym(equal).mean(); fix=asym(held).mean()
            rms=(L-fit).square().mean().sqrt(); rd=(D-Dadd).square().mean().sqrt()
            rmsline=f'{label} RMS(L-Ladd)={rms:.5f} RMS(D-Dadd)={rd:.5f} A>0 pages={int((d["A"]>0).sum())}/{n} SD(A)={d["A"].std():.5f} distinct={len(distinct)} distinctA={show(sub)} equalizedA={show(eq)} heldRMS_A={show(fix)}'
            assert rmsline in old,rmsline
            # Group means: every summary cell printed, including the masked sampler, pure pair,
            # and restoring K. No averaging of odds ratios before taking logs.
            views=dict(D=D,Dadd=Dadd,Dodd=Dodd,pair=pair,pairAdd=pairadd,pairNoMu=zero)
            near_printed(get(label+' probability-scale asymmetry'),[asym(z).mean() for z in views.values()])
            averages=t.stack([L,fit,py,pi,mass,*views.values(),(L>0).double()],dim=-1).mean(0)
            for j in range(8): near_printed(get(f'CELL {label} {j:03b} '),averages[j]); ncubes+=1
            patches=[native,native^4,native^2]; expected=t.tensor([-1 if native==0 else 1,1,1])
            wins={}
            for which,z in views.items():
                triples=z[:,patches]; choice=get(f'CHOICE {label} {which} ')
                wins[which]=bool((triples.mean(0)*expected>0).all()); count=int(((triples*expected)>0).all(1).sum())
                assert f'D91-signs={wins[which]} all-three-pages={count}/{n}' in choice
                compare=triples.mean(0).tolist()
                if which.startswith('pair'): compare+=((1+triples)/2).mean(0).tolist()
                near_printed(choice,compare)
            flips=[]; forward=[]
            for bit,name in [(4,'T'),(2,'W'),(1,'R')]:
                base=D[:,native]; edit=D[:,native^bit]; change=int((base.sign()!=edit.sign()).sum()); flips.append(f'{change}/{n}')
                forward.append(int(((base<0)&(edit>0)).sum()))
                swap=get(f'SWAP {label} {name} ')
                assert f'changed winner {change}/{n} ' in swap
                near_printed(swap,[base.mean(),edit.mean(),d[name+('first' if not native else 'last')].mean()])
                if group[2:]=='愛' and name=='R': assert base.mean()*edit.mean()>0
            if im==1 and group in ['C你愛','C我愛']:
                trio=D[:,patches].mean(0); nums=[show(v) for v in trio]
                anchors.extend(nums)
                assert all(num in d91[ln-1] for ln,num in zip([71 if not native else 70,111,114],nums))
                assert 'mean D '+' '.join(nums) in get('D91 '+group[1:]+' literal')
            bnds=bounds['A']; clear=(n>=64 and bnds[1]>.25 and bounds['AT'][0]>0 and bounds['AW'][0]>0 and short>0 and prob<=.05)
            summary=get('SUMMARY '+label+' ')
            for piece in ['n='+str(n),'A='+fmt(bnds),*(name+'='+show(bounds[name][0]) for name in ['AT','AW','JTW','JTR','JWR','K']),f'RMSE={rms:.5f}',f'tail={prob:.6f}','equal='+show(eq),'fixed='+show(fix),'D_A='+show(asym(D).mean()),'Dadd_A='+show(asym(Dadd).mean()),'clear+='+str(clear),'clear-=False']:
                assert piece in summary,(summary,piece)
            outcomes[label]=clear; notes[label]=wins
            emit(label,'n',n,'A',fmt(bnds),'AT',show(bounds['AT'][0]),'AW',show(bounds['AW'][0]),'A64',show(short),'null ge',f'{exceed}/63','tail',f'{prob:.6f}','passes +0.25 and controls',clear)
            log(rmsline)
            log(label,'TWR first/last/asymmetry',*[name+':'+join([bounds[name+'first'][0],bounds[name+'last'][0],bounds['A'+name][0]]) for name in 'TWR'])
            log(label,'JTW JTR JWR K JTW0 JTW1 mu',join([bounds[x][0] for x in 'JTW JTR JWR K JTW0 JTW1 mu'.split()]))
            log(label,'changed winner T W R',*flips,'我 to 你 among these',*forward,'mean D Dadd pairAdd pairNoMu wins',wins['D'],wins['Dadd'],wins['pairAdd'],wins['pairNoMu'])
            log(label,'D and fitted asymmetry',join([asym(D).mean(),asym(Dadd).mean()]),'stock,T,W mean D',join(D[:,patches].mean(0)),'Dadd',join(Dadd[:,patches].mean(0)))
            log(label,'conditional P(你|pair) additive stock T W',join(((pairadd[:,patches]+1)/2).mean(0)),'without intercept',join(((zero[:,patches]+1)/2).mean(0)))
            if label in ['C你愛 off','N你愛 off','N我愛 off']: logpower(d,short,maxnull)
assert next(cells,None) is None and next(ctls,None) is None and len(outcomes)==24
cell_file.close(); ctl_file.close()
for prefix,suffix,mode in itertools.product('CN',['愛','也愛','疼'],['off','on']):
    pairrows=[notes[prefix+pron+suffix+' '+mode] for pron in '你我']
    verdicts=' '.join(key+'='+str(all(row[key] for row in pairrows)) for key in pairrows[0])
    assert f'D91 all stock and single-cue mean preference signs {prefix} {suffix} {mode} {verdicts}' in old
assert maxprob<1e-9 and len(anchors)==6
emit('D91',str(len(anchors))+'/6 matched',*anchors)
emit('All cell rows',ncell,'fields L P你 P我 Ladd Lequal LfixedRMS max abs deltas',maxcell.tolist(),'log-ratio error',maxprob)
emit('All control rows including real',nctl,'fields each',len(fields),'max abs delta',maxctl)
emit('All panels',len(outcomes),'pointwise 95% intervals 4000 paired page resamples',ncis,'mean-cell rows',ncubes,'checked')
primary=['C你愛 off','N你愛 off','N我愛 off']; result=[outcomes[k] for k in primary]
assert all(result) and 'VERDICT D141 SUPPORTED' in old
emit('Primary 愛 +0.25, AT & AW, correct restricted sign, >=64 pages, matched empirical tails <=0.05:',result,'SUPPORTED')
assert all(ok==('愛' in name) for name,ok in outcomes.items())
log('Extension test only: 也愛 cleared, 疼 did not. Size rule is an interval floor, not a test for no interaction.')
log('Controls: direction benchmark at resolution',1/64,'not a population p-value or an effect-size-matched test. Both C IDs share identical vocabulary outcomes by design.')
assert sha(Path('PREREG.md')) in Path('replay.txt').read_text()
weight=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
assert sha(weight)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
emit('Final SHA256',sha(weight),'ALL CHECKS PASS')
