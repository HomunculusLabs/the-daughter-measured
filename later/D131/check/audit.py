"""Independent statistical, numerical receipt and provenance audit. Run after rerun.py via dpy."""
import sys
sys.dont_write_bytecode=True
import csv, re, json, hashlib, math
from pathlib import Path
from collections import defaultdict,Counter
from contextlib import redirect_stdout
import torch as t

t.set_default_dtype(t.float64);t.set_num_threads(1);t.set_num_interop_threads(1)
D=Path('../20261227-burn-D131'); log=(D/'output.txt').read_text(); lines=log.splitlines()
target='愛疼給';other='月來唱';sx=['native','planted','old','modern','clean']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(name):
    with (D/(name+'.tsv')).open() as f:return list(csv.DictReader(f,delimiter='\t'))
def line(where):
    ix=[i for i,r in enumerate(lines,1) if r.startswith(where)];assert len(ix)==1,(where,ix);return ix[0]

def evidence():
    # Each numerical occurrence has a contextual primary-file match, not merely a
    # hit elsewhere in the log. Line numbers refer to D131, not this audit file.
    print('\nNumeric crosswalk: source file:line -> token@D131/output.txt line')
    ref={2:[1],4:[1],12:[67,68,69,73,74,75,66,80,343],14:[343],16:[347,351,363],17:[516,520,532],18:[685,689,701],19:[852,856,868],
         21:[441,610,778,945,86,95,104,83,1375,1464],25:[343,409,578],29:[14,15],31:[382,397,392,387],32:[551,566,561,556],33:[720,735,730,725],34:[887,902,897,892],
         36:[402,405,398,383,399,384],40:[376,377,714,715,344],44:[439,436,437,438,605,606,607,608,773,774,775,776,940,941,942,943],
         45:[782,949],46:[1611,1609],47:[62,63,64,1558,1569],51:[348,349,360,361],55:[860,868,872]}
    m={'brief.md':ref,'index_line.txt':{1:[1,347,685,343,351,382,520]},'followups.json':{1:[1,868,872,860]}}
    token=re.compile(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?');total=0
    for name,ids in m.items():
        n=0;raw=(D/name).read_text()
        if name=='brief.md':
            assert raw.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D131') and all('\n## '+k+'\n' in raw for k in ('Verified','What it means','Open questions'))
        elif name=='index_line.txt':assert len(raw.splitlines())==1
        else:
            extra=json.loads(raw);assert 0<len(extra)<=2 and all(set(r)=={'title','goal'} and all(r.values()) for r in extra)
        for i,q in enumerate(raw.splitlines(),1):
            mapping=[]
            for a in token.finditer(q):
                z=a.group();n+=1
                context=z
                if q[max(0,a.start()-1):a.start()]=='D':context='D'+z
                if q[max(0,a.start()-1):a.start()] in ('L','H') and z=='0':context='L0H0'
                inds=[j for j in ids[i] if context in lines[j-1]]
                # whole numeral (not a substring of a longer one)
                if context==z:inds=[j for j in inds if re.search(r'(?<![.\d])'+re.escape(z)+r'(?![.\d])',lines[j-1])]
                assert inds,(name,i,z);mapping.append(z+'@'+str(inds[0]))
            if mapping:print(f'{name}:{i}',*mapping)
        print(name,'numeric occurrences',n,'all in context; format OK');total+=n
    print('All numeric occurrences',total)

def provenance():
    print('\nD131 source/inputs, before and after where logged')
    stop=(D/'stop1.log').read_text(); prereg=(D/'PREREG.md').read_bytes().split(b'\n## Run notes')[0];dig=hashlib.sha256(prereg).hexdigest()
    assert dig in stop and 'GATE start protocol sha256 '+dig in log and 'GATE end protocol sha256 '+dig in log
    assert 'RuntimeError:' in stop and '>=p,-t.inf' in stop and 'D83 anchor first eligible 631' in stop and 'P(你) gap' not in stop and '>=p[:,None],-t.inf' in (D/'analyze.py').read_text()
    print('D131 protocol, excluding appended notes',dig,'matches before first D83 mask crash and through both runs. Prior code hash in stop; prior source not separately held.')
    for p in sorted(D.iterdir()):
        s=sha(p)
        if p.name in ('PREREG.md','SUPPLEMENT.md','analyze.py','native.py','poem.txt') or p.suffix=='.tsv':assert s in log
        print('D131',p.name,s,'matches log' if s in log else 'verifier digest')
    tm=lambda name:(D/name).stat().st_mtime_ns
    assert tm('PREREG.md')<tm('analyze.py')<tm('brief.md') and tm('SUPPLEMENT.md')<tm('native.py')<tm('native.tsv')<tm('brief.md')
    print('Order consistent with disclosed mask fix, then primary, then additional spelling cases. Source chronology is local, not independent timestamping. No retroactive vote change visible.')
    assert 'GATES PASS supplement' in log and 'Traceback' not in log and 'REGISTERED direct SUPPORTED across 也 SUPPORTED' in log
    for j in [1558,1569,1586,1611,1622]:print('Original receipt line',j,lines[j-1])

def unit():
    print('\nDiagnostic counterexamples. Synthetic logits only, not model data.')
    # Compute via probabilities to ensure the exact-token penalty cannot leak
    # through changing denominators. Include unequal priors and register effects.
    roles=t.tensor([1.,-1.,-1.,1.,-1.,-1.]); prior=t.tensor([15.,11.,4.,1.,2.,3.]); register=t.tensor([1.,1.,1.,-1.,-1.,-1.])
    for cost,person in [(0,0),(1,0),(0,1),(.2,1)]:
        logp=(prior+register[:,None]*register-cost*t.eye(6)-person*roles[:,None]*roles/4).softmax(1).log()
        def score(a,b,c,d):return float(logp[a,d]-logp[a,c]-logp[b,d]+logp[b,c])
        h=[score(a,a+j,3-a,3-a+k) for a in (0,3) for j in (1,2) for k in (1,2)]
        e=[score(a,a+j,a,a+j) for a in (0,3) for j in (1,2)];r=[score(j,j+1,j,j+1)/2 for j in (1,4)]
        for vals,want in [(h,person),(e,2*cost+person),(r,cost)]:assert max(abs(v-want) for v in vals)<1e-10
        print('test diagonal cost',cost,'role',person,'→ H E R',*(f'{sum(q)/len(q):.5f}' for q in (h,e,r)))

frames=defaultdict(list); summaries=defaultdict(list); stats={};echeck=Counter();worst=defaultdict(float)
def close(name,v,w,tol=5.01e-6):
    dif=abs(float(v)-float(w));assert dif<tol,(name,v,w,dif);echeck[name]+=1;worst[name]=max(worst[name],dif)

def resample(data,seed):
    # Direct resampling by observation, not a weight matrix. Compute each
    # statistic as a mean of stratum means in the same draw, including signs.
    rng=t.Generator().manual_seed(seed);avg=[];boot=[]
    for mat in data:
        n=len(mat); ix=t.randint(n,(2000,n),generator=rng)
        avg.append(mat.mean(0));boot.append(t.cat([mat[idx].mean(1) for idx in ix.split(64)]))
    mu=t.stack(avg).mean(0);draws=t.stack(boot).mean(0);a,b=t.quantile(draws,t.tensor([.025,.975]),dim=0)
    return t.stack([mu,a,b],1),draws

def means_ci():
    print('\nRecompute intervals: 2000 paired poem resamples; 95% percentile; equality to displayed precision. Paired across cues for planted, separate strata for native.')
    seen=set(); saved=rows('frames');fields=list(saved[0])[7:];partition=[]
    for r in saved:
        tag=r['source'],int(r['bridge']),r['cue'];frames[tag].append(r)
        if r['source']=='native':assert r['seed'] not in seen;seen.add(r['seed'])
    total=0
    for (s,b,c),rs in frames.items():
        fs=fields if s=='native' else fields[:-1];total+=len(rs)
        mat=t.tensor([[float(r[k]) for k in fs] for r in rs]);assert t.isfinite(mat).all();stats[s,b,c]=mat
        j=line('STRATUM '+s+' '+'也'*b+c+' ');assert ('n='+str(len(rs))+' ') in lines[j-1]
        raw=dict(a.split('=') for a in lines[j].split()[1:]); assert set(raw)==set(fs)
        for k,x in zip(fs,mat.mean(0)):close('stratum means',x,raw[k])
        names=re.findall(r'(\S+): ([+-]\d+\.\d+) \[([+-]\d+\.\d+), ([+-]\d+\.\d+)\]',lines[j+1]);assert len(names)==(5+int(s=='native'))
        test=mat[:,[fs.index(k[0]) for k in names]];reps,_=resample([test],131000+total)
        for trip,orig in zip(reps,names):
            for a,b0 in zip(trip,orig[1:]):close('stratum CI entries',a,b0)
    print('Strata',len(frames),'page/suffixes',total,'native',len(seen))
    for panel in [s for s in lines if s.startswith('PANEL ')]:
        _,s,_,b,cc,*_=panel.split(); b=int(b);fs=fields if s=='native' else fields[:-1]
        mats=[stats[s,b,c] for c in cc]
        if s!='native':
            assert len({tuple(r['seed'] for r in frames[s,b,c]) for c in cc})==1
            mats=[t.stack(mats).mean(0)]
        estimates,boot=resample(mats,141000+100*sx.index(s)+10*b+int(cc==other))
        mu={k:tuple(map(float,q)) for k,q in zip(fs,estimates)};summaries[s,b,cc]=mu
        j=line(panel); text={q.split()[0]:q.split()[1:] for q in lines[j:j+len(fs)]};assert set(fs)==set(text)
        for k,v in mu.items():
            for a,actual in zip(v,text[k]):close('panel means and interval endpoints',a,actual.strip('[], '))
        print('Panel',s,b,cc,'N',[len(frames[s,b,c]) for c in cc],'seed',141000+100*sx.index(s)+10*b+int(cc==other))
        def abbrev(key):return '%+.5f [%+.5f, %+.5f]'%mu[key]
        for name in ('H','V','E','mix','E_mix','role','own','sound','rest','RV你妳','RV汝君','actual','H_CM-MC','V_CM-MC'):
            if name in mu:print('  ',name,abbrev(name))
        if cc==target and s in sx[:2]:
            print('  additional checks',*(f'{k}={mu[k][0]:+.5f}' for k in ['mass_MC','mass_CM','H_MC','H_CM','roleAlone','fixedGain','role_MC','role_CM','own_MC','own_CM']))
            # Independent precision diagnostic: natural bootstrap error centered at zero.
            # For a known constant signal of 0.50, does moving the center by the sampled
            # error clear 0.25 after also allowing the original lower-tail distance?
            for k in ('H','V'):
                j=fs.index(k);x=boot[:,j]-mu[k][0];safety=mu[k][0]-mu[k][1];limit=.25+safety
                print('  precision',k,'SE %.6f'%float(x.std()),'required point %.6f'%limit,'centered draws clearing 0.25 lower bar at true 0 / 0.50 (fixed width diagnostic only, not joint power)',int((x>limit).sum()),int((x+.5>limit).sum()),'of',len(x))
    print('Checked panels',len(summaries))

def verdicts():
    cmp=defaultdict(list);cell=defaultdict(list);print('\nControl ranks, effects and gate replay')
    for r in rows('cells'):
        s,b,c=r['source'],int(r['bridge']),r['cue'];key=s,b,c
        assert len(set(r['F/S']+r['s/f'].replace('/','')))==4
        cell[key].append((float(r['H']),float(r['V'])))
    for r in rows('benchmarks'):
        s,b,cc,k=r['source'],int(r['bridge']),r['cue'],r['family'];cmp[s,b,cc,k].append((float(r['real']),float(r['control'])))
    B={}
    for (s,b,cc,k),v in cmp.items():
        assert len(v)==39
        metric='V' if k=='NPvalue' else 'H'
        ref=sum(sum(float(z[metric]) for z in frames[s,b,c][:48])/48 for c in cc)/len(cc)
        for real,_ in v:close('benchmark real',real,ref,1e-8)
        score=sum(abs(ref)>abs(n) for _,n in v);mag=t.tensor([abs(x) for _,x in v]); cuts=t.quantile(mag,t.tensor([.5,.95,1.]))
        j=line(f'SHAM {s} {b} {cc} {k} '); recorded=lines[j-1].split();assert f'{score}/39'==recorded[-1]
        close('benchmark log',recorded[8],ref)
        for val,x in zip(recorded[-5:-2],cuts):close('benchmark log',val,x)
        if cc==target:
            print(s,b,k,'48/cue real %+.5f max |control| %.5f'%(ref,cuts[-1]),f'beat {score}/39','controls with point estimate >0.25 (not the full vote)',sum(val>.25 for _,val in v))
            B[s,b,k]=score>=37
    assert len(B)==16
    for (s,b,cc),v in cell.items():
        assert len(v)==24
        if cc==target:
            a=t.tensor(v);print(s,b,'target positives H / V',*(int((a[:,j]>0).sum()) for j in (0,1)),'of',len(v))
            assert (a>0).all()
    for s in sx[:2]:
        for b in range(2):
            panel=s,b,target; d=summaries[panel];point=lambda k:d[k][0];lower=lambda k:d[k][1];upper=lambda k:d[k][2]
            ok=all(len(frames[s,b,c])>=32 for c in target)
            A=all(lower(k)>.25 and point(k+'_MC')>0 and point(k+'_CM')>0 and all(sum(float(q[k]) for q in frames[s,b,c])>0 for c in target) for k in ('H','V')) and point('V')>=point('H')*.5
            spec=all(B[s,b,k] for k in ('NP','NN','PN','NPvalue'))
            tag=point('role')>=point('V')*.5 and point('role')>max(abs(point('own')),abs(point('sound'))) and point('fixedGain')>0
            pairs=('RV你妳','RV汝君');repeat='penalty' if min(map(lower,pairs))>.1 else 'exclude' if max(map(upper,pairs))<.1 else 'mixed'
            print('VOTES',s,b,'supported sample',ok,'A',A,'B',spec,'C',tag,'D',repeat,'role/V %.5f'%(point('role')/point('V')))
            assert ok and A and spec and tag and repeat==('exclude' if b else 'mixed') and upper('H_CM-MC')<0 and upper('V_CM-MC')<0
            assert all(point(k)>summaries[s,b,other][k][0]>0 for k in ('H','V'))
            assert all(sum(float(q[k]) for q in frames[s,b,c])>0 for k in ('H','V') for c in other)
    print('Reproduced: SUPPORTED both directly and across 也; role source passes; modern/classical prediction opposite; D mixed direct, both upper bounds under 0.1 in both bridged panels.')
    n=rows('native');assert len(n)==615 and all(min(float(r['fullV']),float(r['roleOnly']))>0 for r in n)
    assert len({r['seed'] for r in n})==len(n); assert sum(r['bridge']=='1' and r['original']=='汝' for r in n)==7
    print('Post-hoc native sample 615/615 each positive, 7 汝 across 也; descriptive only.')
    for k,v in echeck.items():print('Verified',k,v,'max abs error vs stored rounding %.10g'%worst[k])

def main():
    replay=Path('replay.txt').read_text();assert 'Independent replay PASS.' in replay and sha(Path('rerun.py')) in replay and sha(Path('PREREG.md')) in replay
    print(replay.rstrip());print('Audit script',sha(Path('audit.py')))
    provenance();evidence();unit();means_ci();verdicts()
    print('D131-v numerical, application-of-rules and artifact audit PASS')
if __name__=='__main__':
    with open('output.txt','w',buffering=1) as f,redirect_stdout(f):main()
    print('Audit complete')
