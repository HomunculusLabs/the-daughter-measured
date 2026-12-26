"""Independent D86 accounting. Run from D86-v via campaign dpy. No import from D86."""
import sys, os
sys.dont_write_bytecode=True
from pathlib import Path
here=Path(__file__).resolve().parent
assert Path.cwd()==here and here.name=='20261225-burn-D86-v'
os.environ['TMPDIR']=os.environ['XDG_CACHE_HOME']=str(here)
from datetime import datetime
import hashlib, re, math, csv, gzip, collections
import torch as t
source=here.with_name('20261225-burn-D86')
home=Path('~/Projects/daughter-eim1')
wt=home/'weights/daughter-eim1/model.safetensors'
approved='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
ref=(source/'output.txt').read_text().splitlines()
names='stock F32 F16 T8 G8 H8 T4 T8m G8m H8m'.split()
seed0=86000000
N=4096
M=2048
L=80
fmt=t.float64

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def refline(prefix):
    ls=[s for s in ref if s.startswith(prefix+' ')]
    assert len(ls)==1, (prefix,ls)
    return ls[0]
def loadstats():
    A=collections.defaultdict(list); B=collections.defaultdict(list)
    with gzip.open(source/'poem_stats.tsv.gz','rt') as f:
        for z in csv.DictReader(f,delimiter='\t'):
            name=z['arm']; i=int(z['seed'])-seed0
            assert name in names and i==len(B[name]) and len(z)==13
            b=[int(z[k]) for k in ('distinct_count','愛你','marks','closes','eligible','replay_prefix')]
            assert 1<=b[0]<L and 0<=b[1]<=L//2 and 0<=b[3]<=b[4]<L and b[3]<=b[2]<=L and 0<=b[5]<=L
            if name=='stock': assert b[5]==L
            elif b[5]==L: assert b==B['stock'][i]
            B[name].append(b)
            a=[z[k] for k in ('mean_tv','seq_kl','flips','copy_shift','abs_copy_shift')]
            if i<M and name!='stock':
                a=list(map(float,a)); assert all(map(math.isfinite,a))
                assert 0<=a[0]<=1 and a[1]>=0 and 0<=a[2]<=L and a[2].is_integer() and abs(a[3])<=a[4]+1e-14 and a[4]<=1
                # Pinsker, plus Jensen over time; valid for each poem separately
                assert 2*L*a[0]**2<=a[1]+1e-14
                A[name].append(a)
            else: assert not any(a)
    assert all(len(B[k])==N for k in names) and all(len(A[k])==M for k in names[1:])
    return A,B

def metadata(out):
    print('D86-v original receipt and interval check',datetime.now().astimezone().isoformat(),file=out)
    print('reviewer PREREG.md',sha(here/'PREREG.md'),file=out)
    print('approved weight SHA256 start',sha(wt),file=out)
    assert sha(wt)==approved and sum(approved in s for s in ref)==2
    for p in ['analyze.py','poem_stats.tsv.gz','poem.txt','PREREG.md',home/'daughter.py',wt.with_name('config.json')]:
        p=source/p
        assert any(p.name+' sha256='+sha(p) in s for s in ref)
        print('HASH OK',p.name,sha(p),file=out)
    old=(source/'stopped-range-check.txt').read_text()
    raw=(source/'PREREG.md').read_bytes(); marker=b'## Deviations\n'
    start=hashlib.sha256(raw[:raw.index(marker)+len(marker)]).hexdigest()
    assert start in ref[1] and 'PREREG.md sha256='+start in old
    assert 'torch.isfinite(z).all()' in old and 'AssertionError' in old and 'free generation' not in old
    print('Unmodified register through Deviations:',start,'matches initial stopped run (weight check, no generation).',file=out)
    print('amended PREREG mtime',datetime.fromtimestamp((source/'PREREG.md').stat().st_mtime).astimezone().isoformat(),'vs run',ref[0],file=out)
    assert 'GATE FAIL' not in '\n'.join(ref) and 'integrity gates passed' in ref[-1]
    assert sum('positions=5120' in s and s.endswith('direct_race_mismatches=0') for s in ref)==len(names)
    print('Initial choice gates',ref[53],ref[54],'all arms 5120 choices each.',file=out)
    for n in ['brief.md','index_line.txt']:
        text=(source/n).read_text(); print('FILE',n,sha(source/n),file=out)
        if n=='brief.md':
            assert text.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D86')
            assert re.findall('^## (.+)$',text,re.M)==['Verified','What it means','Open questions']
        else: assert len(text.splitlines())==1
        # A separate numeric/context ledger; identifiers and dates included.
        vals=re.findall(r'-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?:/\d+)?%?',text)
        missing=[v for v in vals if not any(v in s for s in ref)]
        print(n,'literal occurrences',len(vals),'missing',missing,file=out)
        assert not missing
        for i,s in enumerate(text.splitlines(),1):
            if re.search(r'\d',s): print('AUDITED TEXT',n,i,s,file=out)

def habit(x):
    # Input is sum of counts per arm, optionally with leading bootstrap axis
    d,l,m,c,e=x.unbind(-1)
    assert e.min()>0
    return t.stack([d/(N*(L-1)),l/N,m/N,c/e],-1)

def ci(x,seed,rate=False):
    # Direct paired gathers; no multinomial weights or matrix multiplication.
    g=t.Generator().manual_seed(seed); n=x.size(0)
    batches=[]
    for _ in range(2000//16):
        chosen=t.randint(0,n,(16,n),generator=g)
        totals=x.index_select(0,chosen.reshape(-1)).view(16,n,*x.shape[1:]).sum(1)
        if rate:
            v=habit(totals); batches.append(v[:,1:]-v[:,[0]])
        else: batches.append(totals/n)
    dist=t.cat(batches).sort(dim=0).values
    def percentile(frac):
        u=(dist.size(0)-1)*frac; floor=math.floor(u)
        return dist[floor]+(u-floor)*(dist[floor+1]-dist[floor])
    return percentile(.025),percentile(.975)

def combine(states):
    return 'FAIL' if 'FAIL' in states else ('PASS' if all(s=='PASS' for s in states) else 'UNRESOLVED')

def stats(out):
    A,B=loadstats()
    a=t.tensor([A[k] for k in names[1:]],dtype=fmt).transpose(0,1).contiguous()
    b=t.tensor([B[k] for k in names],dtype=fmt).transpose(0,1).contiguous()
    print('rows checked',sum(map(len,B.values())),'A per variant',M,'stock prefixes',M*L,'B per arm',N,'seeds',seed0,seed0+N-1,file=out)
    print('bootstrap 2000 shared 95% pointwise percentile CIs; 860001 A, 860002 B. Eligible ratio is pooled within resample.',file=out)
    rates=habit(b[:,:,:5].sum(0))
    m=t.cat([a[:,:,:2].mean(0),rates[1:]-rates[[0]]],1)
    lo,hi=[t.cat(pair,dim=1) for pair in zip(ci(a[:,:,:2],860001),ci(b[:,:,:5],860002,True))]
    bars=[.010,.020,.015,.10,.20,.015]
    labels='A.mean_TV A.seq_KL B.distinct B.愛你 B.marks B.closure'.split()
    rows={}; outcomes={}; audit=0
    for i,k in enumerate(names):
        replay=int((b[:,i,5]==L).sum()); ratio=f'{replay}/{N}'
        s=f'REPLAY {k} exact={ratio} pct={replay/N:.4%} same_first_20={int((b[:,i,5]>=20).sum())}/{N} mean_common_prefix={b[:,i,5].mean():.4f}'
        assert refline('REPLAY '+k).startswith(s+' ')
        print(s,file=out)
        d,l,tild,c=rates[i].tolist()
        h=f'HABITS {k} distinct={d:.8f} 愛你={l:.8f} marks={tild:.8f} closure={c:.8f} closed={int(b[:,i,3].sum())}/{int(b[:,i,4].sum())}'
        assert refline('HABITS '+k)==h
        print(h,file=out)
        if i==0: continue
        idx=i-1; verdicts=[]
        tail=refline('TAIL '+k)
        assert f'top_flips={int(a[:,idx,2].sum())}/{M*L}' in tail
        assert f'mean_copy_delta={a[:,idx,3].mean():+.10g} mean_abs_copy_delta={a[:,idx,4].mean():.10g}' in tail
        for j,(label,bar) in enumerate(zip(labels,bars)):
            p,low,high=[float(arr[idx,j]) for arr in [m,lo,hi]]
            state='PASS' if max(abs(low),abs(high))<=bar else ('FAIL' if low>bar or high< -bar else 'UNRESOLVED')
            verdicts.append(state)
            obs=refline(label+' '+k)
            v,lb,ub,bnd,st=obs.split()[2:]
            for actual,saved in zip([p,low,high],[v,lb[1:-1],ub[:-1]]):
                assert math.isclose(actual,float(saved),rel_tol=5.1e-9,abs_tol=1e-17), (k,label,actual,saved)
            assert bnd==f'margin={bar:.3f}' and st==state
            print(f'{label} {k} {p:.9g} [{low:.9g}, {high:.9g}] margin={bar:.3f} {state}',file=out); audit+=1
        law,free=combine(verdicts[:2]),combine(verdicts[2:]); calls=combine(verdicts)
        outcome={'PASS':'SURVIVES','FAIL':'FAILS','UNRESOLVED':'UNRESOLVED'}[calls]
        count=f'{verdicts.count("PASS")}/6'; outcomes[k]=(law,free,outcome)
        summary=f'RESULT {k} law={law} habits={free} voice={outcome} passed={count}'
        assert refline('RESULT '+k)==summary
        print(summary,file=out)
        percent=f'{m[idx,0]:.7%}'; kl=f'{m[idx,1]:.9g}'
        assert 'mean_TV_percent='+percent in refline('LAW '+k)
        rows[k]=[percent,kl,ratio,count]
        print('TABLE',k,*rows[k],file=out)
    print('recomputed',audit,'endpoint means and',2*audit,'CI ends; match D86 precision + decisions',file=out)
    seen=set()
    for line in (source/'brief.md').read_text().splitlines():
        if not line.startswith('| '): continue
        cols=[v.strip() for v in line.strip('|').split('|')]
        arm=cols[0].split()[0]
        if arm=='Weight': continue
        assert arm not in seen and cols[1:]==rows[arm],cols
        seen.add(arm)
    assert seen==set(names)-{'stock','T4'}
    assert outcomes['F32'][2]==outcomes['F16'][2]=='SURVIVES' and outcomes['T8'][0]=='FAIL'
    assert outcomes['T4'][:2]==('FAIL','FAIL')
    print('D86 primary SUPPORTED; T4 positive control fails both. All reported table cells match.',file=out)
    for k in ['T8','G8','H8']:
        div=1-m[names.index(k+'m')-1,1]/m[names.index(k)-1,1]
        val=f'{div:.5%}'; assert 'seq_KL_drop='+val in refline('MASK_REPAIR '+k)
        print(k,'mask correction KL reduction',val,file=out)
    print('weights SHA256 end',sha(wt),file=out); assert sha(wt)==approved
    print('RECEIPTS OK',file=out)

if __name__=='__main__':
    t.set_num_threads(1)
    with open('receipts.txt','w',buffering=1) as out:
        metadata(out); stats(out)
    print('RECEIPTS OK',flush=True)
