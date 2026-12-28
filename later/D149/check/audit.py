"""Independent D149-v ledger. Run via dpy after replay.py. Only output.txt here is written."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib,math,contextlib,collections,re,json
import torch as t
t.set_num_threads(1); t.set_default_dtype(t.float64)
src=Path('../20261227-burn-D149')
read=lambda name:(src/name).read_text()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
log=read('output.txt'); lines=log.splitlines(); first=read('first-attempt.txt'); prereg=read('PREREG.md'); brief=read('brief.md')

def provenance():
    print('D149-v: pre-analysis registration',sha(Path('PREREG.md')))
    print('Original source manifest, read-only')
    for f in sorted(src.iterdir()):
        print(f.name,sha(f))
        if f.name in ['PREREG.md','first-attempt.txt','analyze.py','SUPPLEMENT.md','supplement.py','endings.py'] or f.suffix=='.jsonl': assert sha(f) in log
    h=hashlib.sha256(prereg.split('\n## Run note')[0].encode()).hexdigest()
    assert h in first and h in prereg and h in log
    assert 'TypeError: must be real number, not list' in first
    assert all(sha(src/name) in first for name in ('prefixes.jsonl','tails-period.jsonl'))
    table=first[first.index('PANEL A。'):first.index('Traceback')]
    assert table in log
    print('Pre-note preregistration',h,'matches initial + resumed receipts. Original period panels exact across resume:',len(table.splitlines()),'lines')
    assert (src/'prefixes.jsonl').stat().st_mtime < (src/'SUPPLEMENT.md').stat().st_mtime < (src/'tails-period.jsonl').stat().st_mtime
    print('SUPPLEMENT timestamp after prefix output, before completion of period tails. No independent timestamp for earliest registration or proof of what was seen. The post hoc analyses are not votes.')
    assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D149')
    assert all(('\n## '+key+'\n') in brief for key in ['Verified','What it means','Open questions'])
    assert len(read('index_line.txt').splitlines())==1
    jobs=json.loads(read('followups.json')); assert 0<=len(jobs)<=2 and all(set(z)=={'title','goal'} for z in jobs)
    for name in ['brief.md','index_line.txt','followups.json']:
        print('Numeral crosswalk',name,'(source lines => original log lines, not a substitute for recomputation)')
        total=0
        for i,line in enumerate(read(name).splitlines(),1):
            words=re.findall(r'[+-]?\d+(?:\.\d+)?%?',line); total+=len(words)
            mapping=[]
            for w in words:
                hits=[k for k,s in enumerate(lines,1) if w in s]
                assert hits,(name,i,w)
                mapping.append(w+':'+','.join(map(str,hits[:5])))
            if mapping: print(i,' '.join(mapping))
            for interval in re.findall(r'[+-]\d+\.\d+ \[[+-]\d+\.\d+, [+-]\d+\.\d+\]',line): assert interval in log
        print(name,'literal receipts',total,'missing 0')
    print('Original eligibility: T=0.85; both >=0.002, max/min <=20; each period >=0.01. Tighter 0.005 and 10. No earlier 嗎呀呢誰？. Checked in replay.py. Cap 16 tokens; 3 pairs per prefix per arm. Sparse equivalence floor 20. Family 95% normal intervals z=2.74; pointwise 95% z=1.96.')
    for l in lines:
        if l.startswith('r='):
            _,n,v,x,y,z,a,c=[float(s.split('=')[-1]) for s in l.split()[:-1]]
            sigma=100*math.sqrt(v/n); assert all(abs(i-j)<.000501 for i,j in zip((x,y,z,a),(sigma,sigma*1.96,sigma*2.8,sigma*3.58)))
    print('Planning check: illustrative independent variance 0.05 at 12288 pairs, approx MDE80 vs zero',f'{358*math.sqrt(.05/12288):.3f}','pp; not power to distinguish an effect exactly on the 1 pp boundary. Achieved page-level estimates below.')

ends='。？！~，\n'
features=['M','O','呢','誰','complete','mark？','Y','M_unrepeated','M_follow_c','M_not_c','you_to_I','remaining']
A='MM MY YM YY MF YF MZ YZ MH MD YH YD MMk MYk YMk YYk'.split()

def records(n): return [json.loads(x) for x in read(n+'.jsonl').splitlines()]

def parse(row,tail,sign):
    assert 0<len(tail)<=16 and '＊' not in tail
    # The final character must be the first delimiter following any Han. A 16-token
    # partial counts as a miss even if the last observed character itself was 嗎.
    pos=next((i for i,s in enumerate(tail) if s not in ends+' '),len(tail))
    stop=next((i for i in range(pos,len(tail)) if tail[i] in ends),None)
    if stop is None:
        assert len(tail)==16; return [0]*len(features)
    assert stop==len(tail)-1
    s=tail[:stop].rstrip(' '); c=s[-1]; prev=(sign+s)[-2]; cue=row['page'][-1]
    w=s[pos:].replace(' ',''); orig=re.split('[。？！~，\n]',row['page'])[-1].replace(' ','')
    mm=c=='嗎'; same=cue==prev; y2i=cue in '你妳' and prev=='我'
    return [mm,c in '呢誰',c=='呢',c=='誰',1,tail[stop]=='？',c=='呀',mm and w[:-1]!=orig,mm and same,mm and not same,mm and y2i,mm and not (y2i or same)]

def tally(rows,sign):
    k=16 if sign=='。' else 6
    data=[]; example=None
    for r in rows:
        assert len(r['tails'])==3 and all(len(rep)==k for rep in r['tails'])
        data.append([[parse(r,tail,sign) for tail in rep] for rep in r['tails']])
        if r['group']=='A' and r['stream']==195 and sign=='。':
            example=(r['page'],*r['tails'][1][:2]); assert example[0].endswith('你來了') and example[1:]==('你唱了嗎。','你唱了呀。') and all(s in log for s in example)
            print('Illustration, A stream 195 race 1:',example)
    y=t.tensor(data,dtype=t.int16).sum(1).double()
    assert (y[:,:,0]==y[:,:,8]+y[:,:,9]).all() and (y[:,:,9]==y[:,:,10]+y[:,:,11]).all() and (y[:,:,1]==y[:,:,2]+y[:,:,3]).all()
    print('Reparsed',sign,'prefixes',len(rows),'continuations',len(rows)*3*k,'per arm',len(rows)*3,'order',A[:k]); return y

def contrasts(y):
    # y: integer endpoint counts per prefix. Work in count space, explicitly compare
    # potential outcomes. Match margin equals half the H-D contrast averaged over reads.
    d={n:y[:,i,:] for i,n in enumerate(A[:y.size(1)])}
    v={'T':d['MM']-d['YY'],'F':d['MF']-d['YF']}
    for p in 'MY':
        v['C_read'+p]=d[p+'M']-d[p+'Y']; v['I_return'+p]=d['M'+p]-d['Y'+p]
    v['interaction']=v['I_returnM']-v['I_returnY']
    v['C']=(v['C_readM']+v['C_readY'])/2; v['I']=v['T']-v['C']
    assert (v['I']==(v['I_returnM']+v['I_returnY'])/2).all()
    if y.size(1)>6:
        v['Z']=d['MZ']-d['YZ']; v['match_margin']=(d['MH']-d['MD']+d['YH']-d['YD'])/4
        v['G']=v['C']/2+v['match_margin']; v['miss']=v['C']-v['G']
        sub=contrasts(y[:,[12,13,14,15,4,5]])
        v['Ccut']=sub['C']*3/100; v['Icut']=sub['I']*3/100; v['cut_margin']=v['C']/2-v['Ccut']
    return {k:x*100/3 for k,x in v.items()}

def stats(x,groups,weights=None):
    if weights is None: weights=[1]*len(groups)
    wt=sum(weights); m=0.; s=0.
    for a,g in zip(weights,groups):
        q=x[g]; a/=wt
        m+=a*float(q.sum())/len(q)
        # Page-level sandwich with unbiased sample variance within each stratum
        s+=a*a*float((q-q.mean()).square().sum())/(len(q)*(len(q)-1))
    return m, math.sqrt(s)

def disp(m,s,z=1.96): return f'{m:+.3f} [{m-z*s:+.3f}, {m+z*s:+.3f}]'

def panels(tag,gs,y,v):
    print('panel',tag,'strata',list(map(len,gs)),'n =',sum(map(len,gs)),'draws per arm',3*sum(map(len,gs)))
    part=[l for l in lines if l.startswith(tag+' ')]
    nrates=nstats=0
    for s in part:
        bits=s.split(); j=features.index(bits[1]); kind=bits[2]
        if '%(' in s:
            ns=y[t.cat(gs),:,j].sum(0).long().tolist()
            rates=[stats(y[:,a,j],gs)[0]*100/3 for a in range(len(ns))]
            test=' '.join(f'{r:.3f}%({n})' for r,n in zip(rates,ns)); assert test in s,(s,test)
            nrates+=len(ns)
            if j in [0,1,5]: print(tag,features[j],test)
        elif 'pp point95' in s:
            mu,se=stats(v[kind][:,j],gs); test=disp(mu,se)+f' SE={se:.3f} MDE80={2.8*se:.3f}'
            # compare rounded fields, not sign of machine epsilon
            for observed,expected in zip(re.findall('[+-]?\\d+\\.\\d+',s),re.findall('[+-]?\\d+\\.\\d+',test),strict=True):
                assert abs(float(observed)-float(expected))<.00001,(test,s)
            nstats+=1
            if j in [0,1,5,9] and kind in ['T','C','F','I','I_returnM','I_returnY','Z','G','miss','Ccut','interaction','match_margin','cut_margin']:
                print(tag,features[j],kind,test)
        elif kind=='fractions':
            base=stats(v['C'][:,0],gs)[0]
            for a in ['G','Ccut']:
                frac=stats(v[a][:,0],gs)[0]/base; test=f'{frac:.4f} ({frac*100:.2f}%)'; assert test in s
                print(tag,a,'share of C:',test)
        else: raise ValueError(s)
    assert nstats>0 and nrates>0;print('matched rates and counts',nrates,'paired estimates, intervals, SE and MDE80',nstats)

def family(v,gs):
    cases=[('C',0),('I',0),('I',1),('C',1),('F',0),('F',1),('match_margin',0),('cut_margin',0)]
    names=[]; gen=t.Generator().manual_seed(1492799); null=t.zeros((2048,len(cases)))
    mat=t.stack([v[x][:,j] for x,j in cases],1)
    for a in gs:
        flip=t.randint(2,(len(a),2048),dtype=t.int8,generator=gen)*2-1
        null+=flip.double().T@mat[a]/(2*len(a))
    for i,(var,j) in enumerate(cases):
        key=var+'_'+features[j]; vals=mat[:,i]; mean,se=stats(vals,gs); lo=mean-2.74*se; hi=mean+2.74*se; nz=int((vals.abs()>1e-9).sum())
        if 'margin' in var: flag='pass' if lo>0 else 'miss'
        elif lo>1: flag='positive'
        elif hi< -1: flag='negative'
        elif nz>=20 and min(lo+1,1-hi)>0: flag='small'
        else: flag='undecided'
        term=f'{key} pp family95 {disp(mean,se,2.74)} SE={se:.3f} MDE80={3.58*se:.3f} nonzero_pages {nz} {flag}'
        print(term); assert term in log,term
        q=null[:,i].quantile(t.tensor([.025,.975])).tolist(); s=f'null sign flip central95 pp {key} {q[0]:.3f} {q[1]:.3f}'
        assert s in log,s; print(s)
    print('Family normal-approximation nominal tail sum',8*math.erfc(2.74/math.sqrt(2)),'(not an exact coverage guarantee).')

def extra(v,rows,gs):
    # Verify all published A-N differences and the post hoc endpoint decomposition.
    for j in [0,1]:
        for k in ['T','I','C','F','Z','G','miss','Ccut']:
            (a,b),(c,d)=[stats(v[k][:,j],[g]) for g in gs]
            gap=a-c
            if abs(gap)<1e-12:
                # Check equality using integer quarter-events (not signed floating-point zero).
                q=v[k][:,j]*12/100
                assert (q-q.round()).abs().max()<1e-12 and len(gs[0])==len(gs[1])
                z=[int(q[g].round().sum().item()) for g in gs]; assert z[0]==z[1]
                print('Exact A/N equality',features[j],k,'quarter-events',z,'double subtraction',gap)
                gap=0.
            s=f'difference A minus N {features[j]} {k} pp point95 {disp(gap,math.hypot(b,d))}'
            assert s in log,s
    for tag,j in [('all',0),('same',8),('different',9),('you_to_I',10),('remaining',11)]:
        p=v['C'][:,j]; q=v['Ccut'][:,j]
        term=' '.join((tag,'C',disp(*stats(p,gs)),'Ccut',disp(*stats(q,gs)),'lost',disp(*stats(p-q,gs))))
        print('post hoc',term); assert term in log
    t0=v['T'][:,0]; c0=v['C'][:,0]; r=c0.mean()/t0.mean(); sigma=stats(100*(c0-r*t0)/t0.mean(),gs)[1]
    ss=f'{100*r:.2f}% [{100*r-1.96*sigma:.2f}%, {100*r+1.96*sigma:.2f}%]'; assert ss in log; print('C/T delta interval',ss)
    # Point estimates for the question-mark followup are means of two distinct simple effects.
    print('Punctuation: read change with fixed label M',disp(*stats(v['I_returnM'][:,5],gs)),'fixed Y',disp(*stats(v['I_returnY'][:,5],gs)),'average',disp(*stats(v['I'][:,5],gs)),'off',disp(*stats(v['F'][:,5],gs)))
    counts=collections.defaultdict(list)
    for i,r in enumerate(rows): counts[r['group'],r['page'][-1]].append(i)
    two=[sum((counts['A',c] for c in '你妳'),[]),[i for i,r in enumerate(rows) if r['group']=='A' and r['page'][-1] not in '你妳']]
    cells=sorted({c for g,c in list(counts) if min(len(counts['A',c]),len(counts['N',c]))>=10})
    sets=[[counts[g,c] for c in cells] for g in 'AN']; weights=[min(len(a),len(b)) for a,b in zip(*sets)]
    print('A last 你/妳 n',len(two[0]),'A last other n',len(two[1])); print('common cues',len(cells),cells,'minimum weights',weights,'coverage',[sum(map(len,a)) for a in sets])
    for f in [0,1]:
        for action in ['C','I','F','G']:
            x=v[action][:,f]
            for title,p,q in [('Cue standardized',[stats(x,g,weights) for g in sets],'A {} N {} A minus N {}'),('A strata',[stats(x,[g]) for g in two],'你/妳 {} other {} difference {}')]:
                (u,s),(w,r)=p
                term=f'{title} {features[f]} {action} pp point95 '+q.format(disp(u,s),disp(w,r),disp(u-w,math.hypot(s,r)))
                assert term in log,term; print(term)

def seal():
    # Literal plus conditional provenance checkpoints. Verify pre-run manifest is unchanged.
    hashes='''e1cf46fb04368d1758be6e9e3c94a53b337e40ea9f142809d4288631dc4634b7 PREREG.md
 d6a15c13fb057ff2f0647d70146efe974f06e9251518f53b78e58456e9ffacb5 SUPPLEMENT.md
 f8688e12996f67490fa9ccd10b3c85a2b0a75978aeac0d97d6f38efe102fb29e analyze.py
 17540f6f0f5cfd90f6585b5c1e8d4cca6d3f0528f7a48b9d89d348983762eebd brief.md
 c63e02c18c5d9e98d43d29e2ab8319bcfac49cffdcb29cce2e42159a8d366139 check_files.py
 a3e6023a18c5a4c77a85fb3b228765bca30e8dd9ccc72ace185e06c94821fb70 endings.py
 0dcac8652b63b1f51d9d2e0ad1c718c584a3a8be8608adaad2985daf8666c0a1 first-attempt.txt
 4d40a18755b95b94e0931cde2fd6f3ae526a4744a8fa32c3b010fa93e66b9817 followups.json
 ba4a60cd43b78b30362d5955a7cfda36ab2e05d1cffe49973e975e59d0024971 index_line.txt
 3797d3b6c25d7c8004651f52a1693cc89e3ad274f54ad71962e043b5c3a7921e output.txt
 42e2dec31da13cbd552aa5a7874c2f155dafbd170fc93de12c6b35a2516c93ee poem.txt
 fe77e8aa68ebc5099fd33a31771a3ac5ea396828d5d1c1cc6f84365840ede599 power.py
 dc3c0ffee691b6afc80bf8466f05616edf91efd673d6e6462f3fd088a935588c prefixes.jsonl
 28f03d4b5eb93ddd7a726fafc137540978456b1cc35850724f9e29567144565a supplement.py
 615f989d2e9b0985398c20a525e37ddf7395dd40329b2f99ec9dbba48a604fc6 tails-period.jsonl
 803ba27256ad77de80869db3d86b56dcf317801fa20418a6c795714746cbb5b0 tails-question.jsonl'''
    assert {s.split()[1]:s.split()[0] for s in hashes.splitlines()}=={p.name:sha(p) for p in src.iterdir()}
    print('D149 directory unchanged:',len(hashes.splitlines()),'files')

def publication():
    # Final filing check against both sets of receipts BEFORE writing these check lines.
    verification=Path('output.txt').read_text()
    text=Path('brief.md').read_text(); idx=Path('corrected_index_line.txt').read_text()
    assert text.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D149')
    assert re.findall('^## (.+)$',text,re.M)==['Verified','What it means','Open questions','Verification']
    assert len(idx.splitlines())==1 and '+0.614 points (9.45% of the label effect)' in idx
    fs=json.loads(Path('followups.json').read_text()); old=json.loads(read('followups.json'))
    assert len(fs)==len(old)==2 and fs[0]==old[0] and fs[1]['title']==old[1]['title']
    assert set(fs[1])=={'title','goal'} and 'averaged over the two fixed particle return labels' in fs[1]['goal']
    assert '你唱了嗎。' in text and '你唱了呀。' in text
    for fname in ['brief.md','corrected_index_line.txt','followups.json']:
        x=Path(fname).read_text(); nums=re.findall(r'[+-]?\d+(?:\.\d+)?%?',x)
        for where,report in [('source',log),('verifier',verification)]:
            missing=[a for a in nums if a not in report]; assert not missing,(fname,where,missing)
            for interval in re.findall(r'[+-]\d+\.\d+ \[[+-]\d+\.\d+, [+-]\d+\.\d+\]',x): assert interval in report,(where,interval)
        print('Corrected',fname,'numeric tokens',len(nums),'missing 0 in both outputs; hash',sha(Path(fname)))
    print('FIX for units, wording and scope only. Original JSONL and poem byte identities retained. No end-point or decision changes.')

def run():
    seal(); provenance()
    for name,sign in [('tails-period','。'),('tails-question','？')]:
        rr=records(name); y=tally(rr,sign); v=contrasts(y); gs=[t.tensor([i for i,r in enumerate(rr) if r['group']==g]) for g in 'AN']
        for label,ix in zip('AN',gs): panels(label+sign,[ix],y,v)
        panels('pool'+sign,gs,y,v)
        if sign=='。':
            tighter=t.tensor([min(r['probs'][:2])>=.005 and max(r['probs'][:2])<=10*min(r['probs'][:2]) for r in rr]); panels('tighter',[g[tighter[g]] for g in gs],y,v)
            family(v,gs); extra(v,rr,gs)
    model=Path('model.txt').read_text(); assert 'verification complete' in model
    print('Stock model receipts:'); print(model)
    totals=re.findall(r'ALL TRAJECTORIES PASS .*?continuations (\d+) stock histories \d+ draws (\d+)',model); assert len(totals)==2
    print('Full replay totals: continuations',sum(int(a) for a,b in totals),'draws',sum(int(b) for a,b in totals),'mismatches 0')
    for name in ['brief.md','index_line.txt','followups.json']:
        numerals=re.findall(r'[+-]?\d+(?:\.\d+)?',read(name)); assert all(v in log for v in numerals)
    publication()
    print('ALL NUMERICAL CHECKS PASS')

if __name__=='__main__':
    with open('output.txt','w',buffering=1) as out,contextlib.redirect_stdout(out): run()
    print('output.txt: full audit passed')
