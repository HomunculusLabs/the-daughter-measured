"""D113-v amendment. Run via campaign dpy after the independent audit.
Exercise the original Monte Carlo code with its original generator, observe the
actual floating-point decisions, and redo each tail comparison by integer label
counts. Build a corrected output view, retaining original hash evidence and not
rerunning, overwriting or relabeling original model measurements.
"""
import sys
sys.dont_write_bytecode=True
import csv, io, re, hashlib, importlib.util, contextlib, math
from collections import defaultdict
from pathlib import Path
import torch
root=Path('../20261227-burn-D113')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(s):
    with (root/s).open() as h:return list(csv.DictReader(h,delimiter='\t'))

def integer_tail(nums,sizes,k):
    # Row counts small enough for int64 here. Freeze the homogeneous null
    # distribution initially at no successes; update all independent sets.
    n=nums.shape[1];D=math.prod(sizes.tolist());assert D*40 < 2**63
    mat=torch.ones((len(k),1),dtype=torch.int64)
    for h,size in enumerate(sizes):
        out=torch.zeros((len(k),h+2),dtype=torch.int64);a=nums[:,h:h+1]
        out[:,1:]+=mat*a;out[:,:-1]+=mat*(size-a);mat=out
    assert (mat.sum(1)==D).all()
    return (mat*(torch.arange(n+1)[None]>=k[:,None])).sum(1),D

def fix():
    assert sha(root/'analyze.py')=='5e776bd0ea23af682e078cc1abfb973b40608b42aa538a00be5f94db111accba'
    assert sha(root/'output.txt')=='2835a73b1cf7230b208a1a6f335c474304ccb0ed2ca4c9ad0e21411636868df6'
    spec=importlib.util.spec_from_file_location('d113_power',root/'analyze.py');study=importlib.util.module_from_spec(spec);spec.loader.exec_module(study)
    torch.set_num_threads(1)
    raw=(root/'output.txt').read_text();audit=Path('output.txt').read_text()
    assert 'D113-v numerical and artifact checks completed.' in audit
    study_table=table('reference.tsv');pool=defaultdict(list)
    for r in table('matches.tsv'):
        if r['panel']=='primary':pool[int(r['row'])].append(r['control'])
    ks=torch.tensor([len(pool[i]) for i in sorted(pool)],dtype=torch.long);sizes=ks+1
    rng=torch.Generator().manual_seed(113114);right_tail=study.right_tail
    for_details=[];corrections=[];amended=raw;changes=0
    for arm in ('bare','full'):
        ref=next(r for r in study_table if (r['readout'],r['panel'],r['base'],r['margin'])==(arm,'primary','all','0.1'))
        # Run original sensitivity verbatim, capturing only right_tail's inputs.
        batches=[]
        def capture(prob,observed):
            p=right_tail(prob,observed);batches.append((prob,observed,p));return p
        study.right_tail=capture;log=io.StringIO()
        with contextlib.redirect_stdout(log):study.sensitivity(ks,int(ref['alt_n']),arm,rng)
        assert log.getvalue() in raw and len(batches)==3
        for shift,(prob,hits,p_FP) in zip(('+0.00','+0.20','+0.35'),batches):
            numer=(prob*sizes).round().long();assert torch.equal(numer.double()/sizes,prob)
            num,D=integer_tail(numer,sizes,hits.long());assert float((num.double()/D-p_FP).abs().max())<1.e-12
            # Exact p <= 1/40, inclusive, plus the original positive-difference
            # gate on paired rates. Replay random draws to check that gate too.
            for_details.append((arm,shift,numer,hits,p_FP,num,D))
    study.right_tail=right_tail
    rng=torch.Generator().manual_seed(113114)
    for arm,shift,numer,hits,p_FP,num,D in for_details:
        ref=next(r for r in study_table if (r['readout'],r['panel'],r['base'],r['margin'])==(arm,'primary','all','0.1'))
        baseline=(1+int(ref['alt_n']))/(2+int(ks.sum()));n=len(ks);m=len(num)
        focal=(torch.rand(m,n,dtype=torch.float64,generator=rng)<min(baseline+float(shift),1)).long()
        alts=((torch.rand(m,n,4,dtype=torch.float64,generator=rng)<baseline)&(torch.arange(4)<ks[:,None])).sum(-1)
        assert torch.equal(focal+alts,numer) and torch.equal(focal.sum(-1),hits.long())
        passed=(hits*12>(alts*(12//ks)).sum(-1))&(n>=20)
        old=(p_FP<=.025)&passed;new=(40*num<=D)&passed
        bad=(old!=new).nonzero().flatten().tolist()
        assert not any(old[i] or 40*int(num[i])!=D for i in bad)
        assert bad==[int(i) for i in re.findall(r'Boundary '+arm+' '+re.escape(shift)+r' zero-based panel (\d+) ',audit)]
        line=f'  SIMULATED {arm} absolute excess {shift} rejections '
        a,b=int(old.sum()),int(new.sum());oldline=f'{line}{a}/{m} {a/m:.2%}';newline=f'{line}{b}/{m} {b/m:.2%}'
        assert raw.count(oldline)==1 and ('EXACT '+newline.strip()) in audit
        amended=amended.replace(oldline,newline);changes+=int(a!=b)
        corrections.append([arm,shift,m,a,f'{a/m:.2%}',b,f'{b/m:.2%}',len(bad),','.join(map(str,bad))])
        print(arm,shift,'code',a,'inclusive',b,'exact threshold recoveries',bad)
    assert changes==2 and sum(x!=y for x,y in zip(raw.splitlines(),amended.splitlines()))==changes
    with open('corrected_power.tsv','w',newline='') as f:
        out=csv.writer(f,delimiter='\t',lineterminator='\n')
        out.writerow(['readout','excess','trials','original_reject','original_rate','inclusive_reject','inclusive_rate','changed','zero_based_recovered_panels']);out.writerows(corrections)
    header=('D113-v corrected view of D113/output.txt, not the untouched execution log.\n'
            'Only the full +0.20 and +0.35 SIMULATED lines below have been amended.\n'
            'Exact integer label tails implement p <= 0.025; see corrected_power.tsv and correct_power.py in D113-v.\n'
            'Other lines, including hashes, timing and file names, refer to the original run.\n'
            'Original output sha256 '+sha(root/'output.txt')+'\n\n')
    Path('corrected_output.txt').write_text(header+amended)
    print('Amended simulation lines',changes,'; original untouched. Corrected view',sha(Path('corrected_output.txt')))
if __name__=='__main__':
    fix()
