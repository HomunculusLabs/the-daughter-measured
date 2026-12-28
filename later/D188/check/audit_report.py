"""Check D188 statistics and citations using the verifier's independent per-site measurements."""
import sys
sys.dont_write_bytecode=True
from contextlib import redirect_stdout
import json, math, re, hashlib, collections, itertools
from pathlib import Path
import torch as t
from audit_model import src,here,N,pins,digest,model,names,probcols

t.set_num_threads(1);t.set_default_dtype(t.float64)
log=(src/'output.txt').read_text(); lines=log.splitlines()
main,post=log.split('\nmain-only log sha256 ')
mainhash=hashlib.sha256(main.encode()).hexdigest()
source=(src/'brief.md').read_text()
num=r'D\d+|L\d+H\d+|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?'
triple=r'([+-]\d+\.\d{4}) \[([+-]\d+\.\d{4}), ([+-]\d+\.\d{4})\]'
compared=set(); failures=[]; cit={}; verified=0

def identifier(line):return ' '.join(re.split(triple,line)[0].split())

def verify_row(i,values):
    global verified
    triples=re.findall(triple,lines[i-1])
    assert i not in compared and len(triples)==len(values),(i,len(triples),values.shape)
    compared.add(i)
    for j,(expected,obs) in enumerate(zip(triples,values.tolist())):
        rendered=[f'{x:+.4f}' for x in obs]
        if any(float(x)!=float(y) for x,y in zip(expected,rendered)): failures.append((i,j,expected,rendered))
        verified+=3

def cluster(sel,values):
    # Bin a stop-weighted numerator and denominator for each poem, *including* zero-count poems.
    ids=page[sel]
    den=t.bincount(ids,minlength=N).double()
    M=values[sel]
    sums=t.stack([t.bincount(ids,weights=x.contiguous(),minlength=N) for x in M.T],1)
    z=t.cat([sums.sum(0,keepdim=True)/len(ids), (mult@sums)/(mult@den)[:,None]])
    assert t.isfinite(z).all()
    return z

def percentiles(z):
    # Sorted order statistics with linear interpolation at the same percentiles as torch.quantile.
    r=z[1:].sort(dim=0).values
    def quant(q):
        x=q*(len(r)-1); k=math.floor(x)
        return r[k]*(k+1-x)+r[k+1]*(x-k)
    return t.stack([z[0],quant(.025),quant(.975)],-1)

def groupstats(name,sel):
    group=[(j,x) for j,x in enumerate(lines,1) if (x.startswith(name+' ') or x.startswith('explore '+name+' '))]
    eligible=len(page[sel].unique()); n=int(sel.sum()); counts[name]=n; poems[name]=eligible
    desc=f'{name} stops={n} contributing poems={eligible}, mean t={pos[sel].double().mean():.2f}, mean earlier LF={nLF[sel].double().mean():.3f}'
    assert desc==group[0][1];print(desc)
    metrics={}
    for k in ('Y00','Y01','Y10','Y11','Yadd','I','R','D','X','U','R+Xalone','R+Ualone','Xdelay','Xdirect','Uv','Up'):
        for j,ch in enumerate(probcols):
            if ch=='budget': metrics[k+' copy budget']=d[k][:,:1,j]*100
            else: metrics[k+' '+ch]=d[k][:,:,j]*100
    for k in ('I','R'):
        vals=d[k]*100
        metrics[k+' same-stop loss to dummy']=vals[:,:,0]-vals[:,:,3]
        metrics[k+' same-stop minus uniform']=vals[:,:,0]-vals[:,:,4]
        metrics[k+' LF minus ~ total']=vals[:,:1,0]-vals[:,1:2,0]
        metrics[k+' LF minus 我 total']=vals[:,:1,0]-vals[:,2:3,0]
        metrics[k+' LF + ~ total']=vals[:,:1,0]+vals[:,1:2,0]
        for j,ch in enumerate(('floor_at_g00','aim_at_g00','gate_at_stock_mix','gate_mix_cross','fixed_budget_total','budget_terms_total')):
            metrics[k+' '+ch]=d['budget'+k][:,:,j]*100
    metrics['vocabulary score interaction (ordinary: equal-weight entries)']=d['scoreV']
    for key in ('X','U','Xdelay','Xdirect','Uv','Up'):
        metrics['explore '+key+' total']=metrics[key+' total']
        for j,ch in enumerate(('viaBudget','viaAim','viaFloor','deltaG')):
            metrics['explore '+key+' '+ch]=d['cross'+key][:,:1 if j==3 else 4,j]*100
    for k in ('R','I','R+Xalone'):metrics['explore '+k]=metrics[k+' total']
    for k in ('R+XbudgetOnly','R+XaimOnly'):metrics['explore '+k]=d[k]*100
    # Cross-check all site sign rates and raw (unscaled) score summaries.
    for j,target in enumerate(names):
        signline=next(x for i,x in group if x.startswith(name+' '+target+' site signs:'))
        actual,red=d['I'][sel,j,0],d['I'][sel,j,3]
        freq=[f'{100*z.double().mean():.3f}%' for z in (actual>0,red<0,(actual>0)&(red<0),(actual<0)&(red>0))]
        assert re.findall(r'\d+\.\d+%',signline)==freq
        if target=='LF':print(signline);signs[name]=freq
        sub=sel&(d['count'][:,j]>0)
        if not sub.any():
            assert name+' '+target+' no eligible copy slots' in log;continue
        scorekeys=['scorePtr','scoreX','scoreXdelay','scoreXdirect','scoreUp']
        sn,sl=next((i,x) for i,x in group if x.startswith(name+' '+target+' mean per eligible stop'))
        assert f'n={int(sub.sum())} ' in sl and re.findall('score[a-zA-Z]+',sl)==scorekeys
        ss=percentiles(cluster(sub,t.stack([d[k][:,j] for k in scorekeys],1)))
        verify_row(sn,ss)
        if target=='LF':print(sl);scores[name]=ss
    lookup={}
    for i,x in group:
        if 'mean per eligible stop' in x or not re.search(triple,x):continue
        key=identifier(x).replace(name+' ','',1)
        assert key in metrics and key not in lookup,(key,i)
        lookup[key]=i
    packed=cluster(sel,t.cat([metrics[k] for k in lookup],1)); st=percentiles(packed)
    result={}; start=0
    for k,i in lookup.items():
        end=start+metrics[k].shape[1]; verify_row(i,st[start:end]);result[k]=packed[:,start:end]
        if k in ('Y00 total','Y10 total','Y01 total','Y11 total','I total','I copied','I copiedAfterDot','I redirected','I uniform','I copy budget','I fixed_budget_total','I budget_terms_total','Y00 aim','Y00 floor','I aim','R total','D total','X total','U total','Xdelay total','Xdirect total','Uv total','Up total','R+Xalone total','R+Ualone total','vocabulary score interaction (ordinary: equal-weight entries)','explore R+XbudgetOnly','explore R+XaimOnly') or name=='hasLF' and k.split()[-1] in ('vocabulary','copied') and k.split()[0] in ('I','R','D','X','U'):
            print('matched line',i,lines[i-1])
        start=end
    return result

def vote():
    s=res['hasLF']; z=res['noLF']
    A=s['I total'][:,0]; R=s['I redirected'][:,0]
    tests=[{'negative I before LF':-z['I total'][:,0],'positive I with LF':A},
           {'positive I with LF':A,'negative I after redirect':-R,'paired loss':A-R},
           {'positive I with LF':A,'R-D':s['R total'][:,0]-s['D total'][:,0]},
           {'X':s['X total'][:,0],'X-U':s['X total'][:,0]-s['U total'][:,0]}]
    assert min(poems['hasLF'],poems['noLF'])>=150
    passed=0; print('paired 95% intervals, 2000 whole-poem resamples; 150 poem floor met')
    for k,conditions in enumerate(tests,1):
        marks=[]
        for test,v in conditions.items():
            label='H%d %s'%(k,test); i,ln=next((i,x) for i,x in enumerate(lines,1) if identifier(x)==label)
            calc=percentiles(v); verify_row(i,calc[None]);lo,hi=calc[1:].tolist()
            assert ln.endswith(f'half-width {(hi-lo)/2:.4f} pp');print(ln)
            marks.append(1 if lo>0 else -1 if hi<0 else 0)
            cit[label]=calc
        status={1:'PASS',-1:'MISS (opposite)',0:'MISS (imprecise)'}[min(marks)]
        passed+=int(min(marks)==1); assert f'H{k} {status}' in log; print('independent H%d'%k,status)
    label='SUPPORTED' if passed==4 else 'PARTIALLY SUPPORTED' if passed else 'REFUTED'
    result=f'D188 {label} {passed}/4';assert result in log and f'{label}, {passed}/4' in source and f'{label} {passed}/4' in (src/'index_line.txt').read_text()
    print(result);return passed

def citations(passed,gate):
    # Join manuscripts to verified results by estimand, channel, history and target, in text order.
    def get(k,g='hasLF',j=0,interval=False,level=False):
        z=percentiles(res[g][k][:,j]); fmt='.4f' if level else '+.4f'
        if interval:return [format(x,fmt) for x in z.tolist()]
        return [format(z[0].item(),fmt)]
    def row(g):
        return [str(counts[g])]+sum([get(a+' total',g,level=True) for a in ('Y00','Y10','Y01','Y11')],[])+get('I total',g,interval=True)
    def score(x):return [f'{x:+.4f}']
    C={2:['1'],4:['D188'],12:[str(passed),'4'],16:['L0H0'],20:row('noLF'),21:row('hasLF'),23:[str(counts['all'])]+get('I total','all',interval=True),29:[str(counts['hasLF'])]}
    for j in range(4):C[31+j]=sum([get('I '+ch,j=j) for ch in ('vocabulary','copied','total','uniform')],[])
    C[38]=get('I redirected',interval=True)+get('I same-stop loss to dummy',interval=True)+[x[:-1] for x in signs['hasLF'][2:]]+get('I copiedAfterDot')+[str(counts['bothPairs'])]+get('I total','bothPairs')+get('I total','bothPairs',1)
    for j,a in enumerate(('R','D','X','U')):C[46+j]=sum([get(a+' '+ch) for ch in ('vocabulary','copied','total')],[])
    C[51]=get('R total',interval=True)+get('D total',interval=True)+get('R total','noLF')+get('D total','noLF')
    C[53]=sum([score(scores['hasLF'][j,0]) for j in [0,1,4]],[])+get('vocabulary score interaction (ordinary: equal-weight entries)')
    C[55]=sum([score(q) for q in cit['H4 X-U']],[])+sum([get(a+' total') for a in ('Xdelay','Xdirect','Up','Uv','R+Xalone','R+Ualone')],[])
    C[59]=get('I copy budget','noLF')+get('I copy budget')+get('Y00 aim',level=True)+get('Y00 floor',level=True)+get('I fixed_budget_total','noLF')+get('I fixed_budget_total',interval=True)+get('I budget_terms_total','noLF')+get('I budget_terms_total')
    C[61]=get('R total')+get('explore R+XbudgetOnly',interval=True)+get('explore R+XaimOnly',interval=True)
    anchor=(here/'model-check.txt').read_text().splitlines()
    orig=[next(x for x in anchor if x.startswith('D119 A ') and f' {g} ' in x).split('A/'+g+' I')[1].split()[0] for g in ['noLF','hasLF']]
    C[63]=['D119']+orig+['28580',str(N),'80','0.85','0','79','95','2000',f'{gate:.6e}']
    M={1:['D188',str(passed),'4','L0H0']+get('I total','noLF')+get('I total')+get('I redirected')+sum([get(a+' total') for a in ('R','X','U')],[])+get('I fixed_budget_total')}
    F={4:['D188']+get('Xdelay total')}
    follow=json.loads((src/'followups.json').read_text()); assert len(follow)==1 and set(follow[0])=={'goal','title'}
    assert source.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D188') and re.findall('^## (.+)$',source,re.M)==['Verified','What it means','Open questions']
    assert len((src/'index_line.txt').read_text().splitlines())==1
    for path,expect in [('brief.md',C),('index_line.txt',M),('followups.json',F)]:
        total=0
        for i,x in enumerate((src/path).read_text().splitlines(),1):
            tok=re.findall(num,x); expected=expect.get(i,[])
            assert tok==expected,(path,i,tok,expected)
            assert all(c in log for c in tok),tok
            if tok:print('matched citation',path,i,' '.join(tok))
            total+=len(tok)
        print(path,'matched contextual number/identifier tokens',total)

def extra():
    # Diagnostic only: is the direction the result of one high-leverage poem?
    for label,sel in [('noLF',nLF==0),('hasLF',nLF>0)]:
        ct=t.bincount(page[sel],minlength=N)
        for key,arr in [('I',d['I'][:,0,0]),('redirected',d['I'][:,0,3]),('R-D',d['R'][:,0,0]-d['D'][:,0,0]),('X-U',d['X'][:,0,0]-d['U'][:,0,0])]:
            sums=t.bincount(page[sel],weights=arr[sel],minlength=N)
            loo=100*(sums.sum()-sums)/(ct.sum()-ct)
            print('sensitivity only, leave one poem out',label,key,f'{loo.min():+.4f} to {loo.max():+.4f} pp')
    print('noLF copied LF exact maximum',d['I'][nLF==0,0,2].abs().max().item())
    print('stock conditional LF aim vs fraction of visible labels, hasLF stops %',f"{100*d['Y00'][nLF>0,0,9].mean():.4f}",f'{100*(nLF[nLF>0].double()/(1+pos[nLF>0])).mean():.4f}')

def main_audit():
    global d,page,pos,nLF,mult,res,counts,poems,signs,scores
    print((here/'model-check.txt').read_text())
    meta,d,before=t.load('replay.pt',weights_only=True,map_location='cpu')
    assert pins()==before and mainhash==post.split()[0] and mainhash in (src/'SUPPLEMENT.md').read_text()
    print('D188 main output prefix validated',mainhash)
    gate=max(float(x.split()[-1]) for x in main.splitlines() if x.startswith('gate '));assert gate<1e-9 and f'max check error {gate:.6e}' in main
    print('original reported max main error',f'{gate:.6e}')
    assert (src/'PREREG.md').stat().st_mtime_ns < (src/'analyze.py').stat().st_mtime_ns < (src/'fresh.jsonl').stat().st_mtime_ns < (src/'SUPPLEMENT.md').stat().st_mtime_ns < (src/'cross.py').stat().st_mtime_ns < (src/'output.txt').stat().st_mtime_ns
    assert 'D119 ANCHOR PASS' in log and 'D188 EXPLORATORY PASS' in log
    print('preregistration and supplement order consistent with recorded mtimes, hash pins intact')
    planned=(2.4278-2.0516)*math.sqrt(2048/N)/2
    plan=f'projected 95% half-width {planned:.3f} pp, 80% MDE {planned*2.8/1.96:.2f} pp'; assert plan in main; print(plan)
    page,pos,nLF,pairLF,pairT=meta.T
    g=t.Generator().manual_seed(188027); pick=t.randint(N,(2000,N),generator=g)
    mult=t.bincount((pick+t.arange(len(pick))[:,None]*N).flatten(),minlength=pick.numel()).reshape_as(pick).double()
    counts={};poems={};signs={};scores={}
    res={k:groupstats(k,sel) for k,sel in [('all',nLF>=0),('noLF',nLF==0),('hasLF',nLF>0),('bothPairs',(pairLF>0)&(pairT>0))]}
    passed=vote(); expected={j for j,x in enumerate(lines,1) if re.search(triple,x)}
    assert expected==compared,(expected-compared,compared-expected)
    print('D188 source lines with signed estimates plus intervals',len(compared),'compared numeric fields',verified,'disagreements',len(failures))
    assert not failures,failures[:10]
    citations(passed,gate);extra()
    print('verifier code hashes',digest(here/'audit_model.py'),digest(here/'audit_report.py'))
    assert pins()==before;print('unmodified worker files and model',digest(model))
    print('PASS: full report verification')

if __name__=='__main__':
    with open('output.txt','w',buffering=1) as f, redirect_stdout(f):main_audit()
