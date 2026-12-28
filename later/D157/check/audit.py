"""Independent bootstrap + ledger. dpy audit.py, only after successful dpy analyze.py.
Uses verifier replay.tsv, not the worker's blocks.tsv. Direct indexing, sum/ratio,
R-B recomputed, sorted order statistics (linear interpolation)."""
import sys
sys.dont_write_bytecode=True
import torch, re, csv, hashlib, math, json, os, contextlib
from pathlib import Path

W=Path('../20261227-burn-D157')
work=(W/'output.txt').read_text()
brief=(W/'brief.md').read_text()
index=(W/'index_line.txt').read_text()
follow=(W/'followups.json').read_text()
log=Path('model.log').read_text()
AP=['11','10','01','00']
WIN=['D','C','S','N','Tie']
MTR=WIN+'hurtD hurtC hurtS NLL NLL_D NLL_C NLL_S vocabGap boostC boostD'.split()
N=32
T=4000
seed=390027

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def interval(v):
    a=v[1:].sort().values
    def q(f):
        pos=f*(len(a)-1); n=int(pos); part=pos-n
        return float((1-part)*a[n]+part*a[n+1])
    return float(v[0]),q(.025),q(.975)

def fmt(x,d):
    s=f'{x:.{d}f}'
    return s.lstrip('-') if float(s)==0 else s

def ci_str(ci,p):
    x,l,h=(fmt(x,p) for x in ci);return x+' ['+l+', '+h+']'


def stats():
    with open('replay.tsv') as f: rows=list(csv.DictReader(f,delimiter='\t'))
    assert len(rows)==len(AP)*N
    with (W/'blocks.tsv').open() as f: wr=list(csv.DictReader(f,delimiter='\t'))
    orig=max(abs(float(r['R'+k])-float(r['B'+k])-float(r['X'+k])) for r in wr for k in MTR)
    assert orig<1e-9 and f'{orig:.3g}' in work
    print('Original D157 block sum audit, worst discrepancy',format(orig,'.3g'),'below its own tolerance 1e-9.')
    for source in (rows,wr):
        assert all(float(r['X'+k])==0 for r in source if r['AP']=='00' for k in MTR)
    choose=torch.randint(N,(T,N),generator=torch.Generator().manual_seed(seed))
    print(f'Independent draws via direct indexing: torch seed {seed}, {T:,} x {N} whole blocks of 128 poems paired; pointwise 95% percentile intervals (linear).')
    paths={}; checks=[]; delta=0.
    for ap in AP:
        r=[x for x in rows if x['AP']==ap]
        assert [int(x['block']) for x in r]==list(range(1,N+1))
        cols=list(r[0])[2:]
        data=torch.tensor([[float(x[c]) for c in cols] for x in r],dtype=torch.float64)
        tot=torch.cat([data.sum(0,keepdim=True),data[choose].sum(1)])
        v=dict(zip(cols,tot.T))
        for key in MTR:
            fac=100 if key in WIN else 1
            for arm in 'RB':paths[ap,arm,key]=v[arm+key]*fac/v['n']
            z=paths[ap,'R',key]-paths[ap,'B',key]
            delta=max(delta,abs(z-v['X'+key]*fac/v['n']).max().item())
            paths[ap,'X',key]=z
        for k,i,j in [('M','D','C'),('H','hurtD','hurtC'),('boostGap','boostC','boostD')]:
            for arm in 'RBX':paths[ap,arm,k]=paths[ap,arm,i]-paths[ap,arm,j]
        for arm in 'RB':assert abs(sum(paths[ap,arm,k] for k in WIN)-100).max()<1e-9
        assert (paths[ap,'X','H']-paths[ap,'X','vocabGap']-paths[ap,'X','boostGap']).abs().max()<1e-9
        if ap[1]=='0': assert abs(paths[ap,'X','hurtC']).max()<1e-10
    assert delta<1e-9
    print('Independent AP=00 subtracting separately accumulated winner shares; max residual pp',format(paths['00','X','M'].abs().max().item(),'.4g'),'; paired bit-exact zero in both files.')
    print(f'All resamples: independent R−B vs paired sum max |difference| {delta:.4g}; matched log-loss identity and no-copy census null passed.')
    for (ap,arm,k),v in paths.items():
        if k in MTR[:12] or k in ('M','H') or (arm=='X' and k in MTR[12:]+['boostGap']):
            checks.append((f'{ap} {arm} {k}',v,2 if k in WIN+['M'] else 4))
    for k in ('M','H'):
        d=2 if k=='M' else 4
        x,y,z,w=(paths[ap,'X',k] for ap in AP)
        for lab,u in [('A alone (10−00)',y-w),('P alone (01−00)',z-w),('add A to P (11−01)',x-z),('add P to A (11−10)',x-y),('interaction',(x-y)-(z-w))]:
            checks.append((f'Δ{k} {lab}',u,d))
        for arm in 'RB':
            for q in ['10','01']:
                checks.append((f'{arm} {k} 11−{q}',paths['11',arm,k]-paths[q,arm,k],d))
    for a,b in [('11','10'),('01','00')]:
        for k in MTR[:8]+['M','H']:
            checks.append((f'{a}−{b} X {k}',paths[a,'X',k]-paths[b,'X',k],2 if k in WIN+['M'] else 4))
    print('All estimates recomputed from verifier block sums. SE from fresh evaluation of frozen draws, approximate two-sided 80% MDE=2.80 SE (normal location shift).')
    vals={}; se_checked=0; lines_checked=0
    for label,u,d in checks:
        ci=interval(u); high=ci_str(ci,6); compact=ci_str(ci,d)
        matches=[s.strip() for s in work.splitlines() if re.match(r'^'+re.escape(label)+r'\s+[-0-9]+\.\d{6}\s+\[',s.strip())]
        assert matches,label
        se=u[1:].std(correction=1).item(); stamp=f'SE={se:.5f} MDE={2.80*se:.5f}'
        for s in matches:
            assert high in s and compact in s, (s,high,compact)
            if 'SE=' in s: assert stamp in s,(stamp,s)
            se_checked+=int('SE=' in s);lines_checked+=1
        vals[label]=(ci,compact)
        print(f'{label:24s} {high}   {compact}   {stamp}' if any('SE=' in s for s in matches) else f'{label:24s} {high}   {compact}')
    assert lines_checked==sum(bool(re.match(r'^  .*\d\.\d{6}\s+\[.+\]\s+[-0-9]+\.',s)) for s in work.splitlines())
    print('Independent vs worker output: %d/%d estimate+interval rows, %d SE and MDE pairs agree at printed precision.'%(lines_checked,lines_checked,se_checked))
    for k in ('M','H'):
        calls={}
        for ap in AP:
            _,rl,rh=vals[f'{ap} R {k}'][0]; _,bl,bh=vals[f'{ap} B {k}'][0]
            calls[ap]='YES' if rl>0 and bh<0 else ('NO' if rh<0 or bl>0 else 'UNRESOLVED')
        print('Reversals by strict actual-positive, borrowed-negative pointwise intervals:',k,calls)
        assert calls=={'11':'YES','10':'NO','01':'YES' if k=='M' else 'NO','00':'NO'}
        assert all(vals[f'{ap} X {k}'][0][1]>0 for ap in ('10','01'))
        print('Leave-one-block-out sign stress (exploratory, point signs only),',k)
        for ap in AP:
            rows_a=[r for r in rows if r['AP']==ap]; num=[]
            for arm in 'RB':
                p,q,fac=('D','C',100) if k=='M' else ('hurtD','hurtC',1)
                raw=[fac*(float(r[arm+p])-float(r[arm+q])) for r in rows_a]; n=[float(r['n']) for r in rows_a]
                omit=[(sum(raw)-v)/(sum(n)-ni) for v,ni in zip(raw,n)]
                same=sum(a*vals[f'{ap} {arm} {k}'][0][0]>0 for a in omit)
                num.append(f'{arm} {same}/{N} range {min(omit):.6f} to {max(omit):.6f}')
            print(ap,'; '.join(num))
    return vals


def audit_text(vals):
    assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D157')
    assert re.findall('^## .*',brief,re.M)==['## Verified','## What it means','## Open questions']
    assert len(index.splitlines())==1
    proposed=json.loads(follow)
    assert 0<len(proposed)<=2 and all(set(q)=={'title','goal'} and all(q.values()) for q in proposed)
    tokens=r'-?\d+(?:,\d{3})*(?:\.\d+)?(?:e[-+]?\d+)?'
    for label,body in [('brief.md',brief),('index_line.txt',index),('followups.json',follow)]:
        numbers=re.findall(tokens,body)
        missing=[v for v in numbers if v not in work];assert not missing,missing
        print(label,'all numeric occurrences literally found in D157/output.txt',len(numbers),'of',len(numbers),'; missing',missing)
        print(label,'literal receipt ledger:',*numbers)
    lines=brief.splitlines()
    def c(label): return vals[label][1]
    def pt(label): return c(label).split()[0]
    for name,offset in [('M',20),('H',27)]:
        for i,ap in enumerate(AP):
            cells=[part.strip() for part in lines[offset-1+i].strip('|').split('|')]
            assert cells==[['Both','Vocabulary via attention','Pointer only','Neither'][i],*[c(f'{ap} {a} {name}') for a in 'RBX']]
    print('All brief margin table rows and columns including every endpoint match fresh replay, labels checked.')
    # Narrative ledger in order of appearance. Includes initial source identifiers,
    # every sample/validation count and condition, and all result citations.
    mapping={2:['1'],4:['157'],10:['20261225','39','1','39',pt('11 X M'),'576','576'],
             12:['4,096','80','0.85','247,992','327,680','75.68'],14:['1'],16:['95','4,000','32','128'],
             32:['32','32','5','384','3.55e-15'],
             36:[pt('10 R hurtC'),pt('11 R hurtC'),pt('11 B hurtC')],
             38:[pt('01 R D'),pt('01 R C'),pt('01 R hurtD'),pt('01 R hurtC'),c('01 X hurtD'),c('01 X hurtC')],
             40:[pt('11 X vocabGap'),pt('11 X H'),c('11 X boostGap'),c('ΔH interaction'),c('ΔM interaction')]}
    assert pt('10 R hurtC')==pt('10 B hurtC')
    assert '3.55e-15' in log and '576/576' in log and '75.68%' in log and '32/32' in log
    tables=set(range(20,24))|set(range(27,31))
    for n,line in enumerate(lines,1):
        if n in tables:continue
        expected=re.findall(tokens,' '.join(mapping.get(n,[])))
        assert expected==re.findall(tokens,line),(n,line,expected)
    ix=['157',c('11 X M'),pt('01 B M'),pt('01 R M'),pt('11 B H'),pt('11 R H'),'0']
    assert re.findall(tokens,' '.join(ix))==re.findall(tokens,index)
    assert re.findall(tokens,follow)==['157',pt('ΔM interaction'),pt('ΔH interaction'),'157']
    print('All narrative numbers checked in order and by source/condition; index and follow-up associated with correct winner and loss contrasts.')
    print('Original index:',index.strip());print('Follow-up:',proposed[0]['title'])
    print('No new data inferred. Reported error 3.55e-15 checked for the model readout; archive hashes and chronological order in model log above.')


def main():
    torch.set_num_threads(1); assert os.nice(0)>=15
    assert 'MODEL CHECK COMPLETE' in log and sha(Path('replay.tsv')) in log
    assert sha(Path('analyze.py')) in log and sha(Path('PREREG.md')) in log
    assert all(sha(p) in log for p in W.iterdir())
    print('D157-v same-model verification | archived generated pages, not independent poems')
    print(Path('deviations.md').read_text()); print(log)
    print('audit.py sha256',sha(Path(__file__)))
    v=stats(); audit_text(v)
    print('ALL PROGRAMMATIC CHECKS PASSED')

if __name__=='__main__':
    with open('output.txt','w',buffering=1) as dest, contextlib.redirect_stdout(dest): main()
    print('audit.py: all checks passed')
