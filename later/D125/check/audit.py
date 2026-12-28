"""D125-v pass two: compare independent summaries, bootstrap, and locate claims.
Run using the same absolute dpy after replay.py. No imports from D125."""
import sys,os
sys.dont_write_bytecode=True
from pathlib import Path
os.environ['TMPDIR']=str(Path.cwd())
from hashlib import sha256
import contextlib,re,gzip,csv,json,math,statistics
import torch as t
t.set_num_threads(1)
P=Path('../20261227-burn-D125');model=Path('~/Projects/daughter-eim1')
wt=model/'weights/daughter-eim1/model.safetensors'
log=(P/'output.txt').read_text();lines=['']+log.splitlines()
sha=lambda p:sha256(Path(p).read_bytes()).hexdigest()
N,T,R=1024,80,3000
M=N*T;d=t.float64
arms=[h+'_'+s for s in ['on','off'] for h in ('keep','L0','L1','both')]
replay=Path('replay.txt').read_text()

def files():
    assert 'REPLAY PASS' in replay and sha('PREREG.md') in replay
    print(replay,end='')
    print('\nArtifact chain: registration, code, source receipts and data')
    for f in sorted(P.iterdir()):
        digest=sha(f); print(f.name,digest)
        if f.name in ['PREREG.md','writer.py','analyze.py','pages.jsonl.gz','by_seed.tsv.gz','SUPPLEMENT.md','explore.py','residual.py']:assert digest in log
    assert sha(P/'PREREG.md') in Path('PREREG.md').read_text() and sha(wt) in Path('PREREG.md').read_text()
    assert sha(model/'daughter.py') in log and sha(wt) in log and sha(wt) in replay
    assert (P/'generation.txt').read_text() in log and sha(P/'PREREG.md') in (P/'generation.txt').read_text()
    for marker in ['[EXPLORATORY APPENDIX]','[RESIDUAL]']:
        before,after=log.split('\n'+marker);digest=sha256(before.encode()).hexdigest();print('prefix before',marker,digest);assert digest in after
        if 'APPENDIX' in marker:assert digest in (P/'SUPPLEMENT.md').read_text()
    mod=lambda name:(P/name).stat().st_mtime
    assert mod('PREREG.md')<mod('writer.py')<mod('pages.jsonl.gz')<mod('by_seed.tsv.gz')<mod('SUPPLEMENT.md')<mod('explore.py')<mod('residual.py')<mod('output.txt')<mod('brief.md')
    from datetime import datetime
    for name in ['PREREG.md','writer.py','pages.jsonl.gz','by_seed.tsv.gz','SUPPLEMENT.md','explore.py','residual.py','output.txt','brief.md']:
        print('D125 mtime',name,datetime.fromtimestamp(mod(name)).astimezone().isoformat())
    print('Timestamps consistent with prereg before writing and supplements after primary analysis; not independently timestamped.')
    cfg=json.loads((model/'weights/daughter-eim1/config.json').read_text());v=cfg['vocab'];assert len(set(v))==len(v)==384 and all(len(ch)==1 for ch in v)
    print('Text uniquely encodes IDs; follow-up vocabulary', {ch:v.index(ch) for ch in '年輕歲'})
    prior=Path('../20261225-burn-D77/output.txt').read_text()
    for item in ['2048','7700000..7702047','0.039539','0.110889','+0.071350','+0.065020','+0.077594']:assert item in prior
    print('D77 2048 pairs seeds 7700000..7702047 disjoint, from 0.039539 to 0.110889; Δ +0.071350 [+0.065020, +0.077594]')
    print('Projected half-width',(.077594-.065020)*math.sqrt(2048/N)/2,'expected endpoints',N*T*.039539)
    for row in ('D125 PARTIALLY SUPPORTED 2/4','8192 poems','1024','80','temp=0.85','3000 resamples','95%','271250000..271251023','2..6','mask=1','position.0','0.20 D_on'):
        assert row in log
    print('D125 design and D77 planning inputs checked. Bootstrap: paired 95% over 3000 whole-seed samples, seed 1252712.')

numci=re.compile(r'([+-]\d+\.\d{6}) \[([+-]\d+\.\d{6}), ([+-]\d+\.\d{6})\]')
ci_seen=set();pt_seen=set();npoints=0

def pts(i,vs,ints=False):
    global npoints
    expect=[str(int(float(v))) if ints else f'{float(v):.6f}' for v in vs];npoints+=len(expect)
    tokens=lines[i].replace('Hboth[Rkeep,Rboth]','').split()
    assert tokens[-len(expect):]==expect,(i,lines[i],expect)
    assert i not in pt_seen;pt_seen.add(i); print('receipt',i,lines[i])

def bound(x,q):
    # Independently use linear interpolation on sorted resample statistics.
    y=x[1:].sort().values;at=q*(len(y)-1);lo=int(at)
    return float(y[lo]+(at-lo)*(y[lo+1]-y[lo]))

def ci(x):
    assert len(x)==R+1 and x.isfinite().all()
    return tuple(f'{v:+.6f}' for v in (float(x[0]),bound(x,.025),bound(x,.975)))

def check(i,*qs):
    old=numci.findall(lines[i]);new=[ci(v) for v in qs]
    assert old==new and i not in ci_seen,(i,old,new)
    ci_seen.add(i);print('receipt',i,lines[i])

def sample():
    with gzip.open('rebuilt.tsv.gz','rt') as f:
        reader=csv.reader(f,delimiter='\t');keys=next(reader);data=t.tensor([list(map(float,z)) for z in reader],dtype=d)
    assert data.shape==(N,len(keys))
    # Same pseudorandom sample of whole seeds, independently convert to multiplicities.
    g=t.Generator().manual_seed(1252712)
    counts=t.stack([t.ones(N,dtype=d)]+[t.bincount(t.randint(0,N,(N,),generator=g),minlength=N).double() for _ in range(R)])
    assert (counts.sum(dim=1)==N).all()
    S=dict(zip(keys,(counts@data).T));raw=dict(zip(keys,data.T))
    # deterministic leave-one-seed-out margins (indices are full-sample then omitted seed)
    leave={k:t.cat([x.sum().view(1),x.sum()-x]) for k,x in raw.items()}
    return S,raw,leave

def calc(S):
    table={}
    for a in arms:
        g={k.split('.')[1]:v for k,v in S.items() if k.startswith(a+'.')}
        r={k:q/M for k,q in g.items()}
        r.update(any=g['any']/N,starts=g['S']/N,length=g['total']/g['S'],qS=g['S']/g['So'],qE=g['E']/g['Eo'])
        table[a]=r
    return table

def free(S):
    print('\nExact free count and rate checks (rebuilt from strings)')
    table=calc(S);cols='total S E any starts length So qS Eo qE adj triple han'.split()
    for j,a in enumerate(arms):
        pts(45+j,[S[a+'.'+f][0] for f in 'total S E So Eo any end80 multiS bothSE'.split()],True)
        pts(55+j,[table[a][k][0] for k in cols])
    def inc(k,s,h='both'):return table[h+'_'+s][k]-table['keep_'+s][k]
    for start,s in [(64,'on'),(81,'off')]:
        for i,k in enumerate(cols):
            v,w,x=(inc(k,s,h) for h in ('both','L0','L1'));check(i+start,v,w,x,v-w-x)
        n=inc('S',s);length=inc('length',s)
        a=table['keep_'+s];b=table['both_'+s]
        x=(a['length']*n+b['length']*n)/2
        check(start+13,x,inc('total',s)-x)
        check(start+14,inc('total',s)-2*n);check(start+15,1-n/inc('total',s))
    for j,k in enumerate(cols):check(98+j,inc(k,'on')-inc(k,'off'))
    ratio=inc('total','off')/inc('total','on');check(111,ratio);check(112,1-ratio)
    for i,s in enumerate(['on','off']):check(113+i,inc('total',s,'L0')-inc('total',s,'L1'))

def fixed(S):
    print('\nPaired target-set tests (raw V by subtraction, C from slot IDs; align, gate, route, expected change)')
    fields='V C align raw floor g r on off'.split()
    for a,start in [('keep_on',117),('both_on',157),('keep_off',189),('both_off',221)]:
        heads=('keep','L0','L1','both') if a=='keep_on' else ('keep','both')
        for k in 'SE':
            denom=S[a+'.'+k+'o'];ncon=S[a+'.'+k+'contrib']
            assert lines[start]==f'history={a} {k} n={int(denom[0])} seeds represented={int(ncon[0])}'
            print('receipt',start,lines[start]); j=start+2
            D={}
            for h in heads:
                D[h]={f:S[f'f.{a}.{h}.{k}.{f}']/denom for f in fields};pts(j,[D[h][f][0] for f in fields]);j+=1
            j+=1
            diff={f:D['both'][f]-D['keep'][f] for f in fields}
            for f in fields:check(j,diff[f]);j+=1
            check(j,diff['C']-diff['V'],diff['on']-diff['off']);j+=1
            check(j,S[f'f.{a}.split.{k}.gate']/denom,S[f'f.{a}.split.{k}.route']/denom,diff['C']-diff['align']);j+=1
            if a=='keep_on':
                for h in ('L0','L1'):
                    check(j,*[D[h][f]-D['keep'][f] for f in ['V','C','on','off']]);j+=1
            start=j
    i=255
    for s in ['on','off']:
        for variable in ['total','S','E']:
            def four(a,h):
                return sum(S[f'f.{a}_{s}.{h}.{k}.{s}'] for k in ('SE' if variable=='total' else variable))/M
            A,B,C,D=[four(a,h) for a in ('keep','both') for h in ('keep','both')]
            pts(i,[z[0] for z in [A,B,C,D]])
            tot=D-A;hist=(C-A+D-B)/2
            check(i+1,tot,tot-hist,hist);check(i+2,S['keep_'+s+'.'+variable]/M-A,S['both_'+s+'.'+variable]/M-D);i+=3

def blocks(S):
    print('\nForced completion (computed on paths, not sampled)')
    n=S['blocks.count'];print('eligible after 40 symbols',int(n[0]));assert f'eligible={int(n[0])}' in lines[39]
    flds='begin2 whole2 begin3 whole3'.split()
    val=lambda h,f:S['blocks.'+h+'.'+f]/n
    for j,h in enumerate(arms):pts(276+j,[val(h,f)[0] for f in flds])
    for j,s in enumerate(['on','off']):
        for k,f in enumerate(flds):check(284+j*4+k,val('both_'+s,f)-val('keep_'+s,f))

def margins(S):
    on,off=[S['both_'+s+'.total']-S['keep_'+s+'.total'] for s in ('on','off')]
    sc=S['both_on.S']-S['keep_on.S']
    m=len(on);den=(N-(0 if m==R+1 else (t.arange(m)>0).double()))*T
    def ext(k):return (S['f.keep_on.both.E.'+k]-S['f.keep_on.keep.E.'+k])/S['keep_on.Eo']
    return [(on/den)-.040,(.20*on-off.abs())/den,(on-2*sc)/den,ext('on'),ext('C'),ext('C')-ext('V')]

def decision(S,raw,loo):
    print('\nPointwise original gates, no retuning:')
    calls=[]
    for label,i,x,other in zip(['A','B','C','D-draw','D-C','D-C-V'],[294,296,298,300,301,302],margins(S),margins(loo)):
        check(i,x);q=bound(x,.025);calls.append(q>0)
        print(label,'resamples above zero',int((x[1:]>0).sum()),'of',R,'leave-one-seed-out range',f'{other[1:].min():+.6f}',f'{other[1:].max():+.6f}')
    votes=calls[:3]+[all(calls[3:])];print('A B C D',votes)
    assert votes==[True,False,True,False]
    for k,ok in zip('ABCD',votes):assert k+(' PASS' if ok else ' MISS') in log
    print(f'D125 PARTIALLY SUPPORTED {sum(votes)}/{len(votes)}')
    print('Sensitivity, verifier only. No new primary tests or formal prospective power claims.')
    # Indicative resolution using observed paired-cluster noise around each point, not independent evidence.
    for lab,x in zip(('A','B','C','D-draw','D-C','D-C-V'),margins(S)):
        print(lab,'pointwise 95% half-width',f'{(bound(x,.975)-bound(x,.025))/2:.6f}','bootstrap SD',f'{x[1:].std():.6f}')
    # paired random signs across seeds, preserving within-page dependence and across-arm correlation
    signs=2*t.randint(0,2,(R,N),generator=t.Generator().manual_seed(271250)).double()-1
    aa=raw['both_on.total']-raw['keep_on.total'];bb=raw['both_off.total']-raw['keep_off.total']
    cc=aa-2*(raw['both_on.S']-raw['keep_on.S'])
    for k,x in [('Δon',aa),('Δoff',bb),('interaction',aa-bb),('C',cc)]:
        noise=(signs@x)/M
        print('Sign-swap sanity (not a discovery p-value)',k,'abs >= observed',int((noise.abs()>=(x.sum()/M).abs()).sum()),'of',R,'abs max',f'{noise.abs().max():.6f}')
    print('D can detect a positive effect on a different opportunity set: reverse stock-page direction on edited pages; starts also go positive on stock pages.')
    for a,k in [('keep_on','S'),('both_on','E')]:
        f=lambda metric:(S[f'f.{a}.both.{k}.{metric}']-S[f'f.{a}.keep.{k}.{metric}'])/S[f'{a}.{k}o']
        print('D contrast check',a,k,'lower ends',*(f'{bound(x,.025):+.6f}' for x in [f('on'),f('C'),f('C')-f('V')]))

def explore(S):
    print('\nExploratory only; no replacement tests')
    for arm,si,ri in [('keep_on',314,361),('both_on',317,362),('keep_off',318,363),('both_off',321,364)]:
        total,year,flat=(S[arm+'.'+k][0] for k in ('total','year','flat'));p=int(lines[ri].split()[-1])
        assert int(total)==int(lines[si].split()[1]);assert int((RAW[arm+'.year']>0).sum())==p
        pts(ri,[total,year,flat,total-year,total-flat,p],True)
    def inc(s,k):return S['both_'+s+'.'+k]-S['keep_'+s+'.'+k]
    def ids(s):
        v,y,h=[inc(s,k) for k in ['total','year','flat']];return (v,y,h,v-y,v-h)
    for i,(on,off) in enumerate(zip(ids('on'),ids('off'))):check(365+i,on/M,off/M,off/on)
    for s,i in [('on',324),('off',334)]:
        q,y,h=ids(s)[:3];r=inc(s,'year_poem')
        assert lines[i].split()[1]=='"年年"' and int(y[0])==int(lines[i].split()[4]);assert int(q[0])==int(lines[i-2].split()[3])
        print('Year-ending Δ',s,int(y[0]),'of',int(q[0])); check(370+(s=='off'),r/N,y/q,h/q)
    for k in ['first','later','all']:
        line=next(z for z in replay.splitlines() if z.startswith(k+' shared groups'));original=next(z for z in lines if z.startswith(k+' shared groups'))
        v=line.split(); assert v[3]==original.split()[3] and v[5]==original.split()[9]
        assert ' '.join(v[-2:]) in next(z for z in lines if z.startswith(k+' matched keep_on'))
        print('Matched groups: '+line)

# Receipt map by paragraph. Identifiers and metadata are included, not used as
# evidence for experimental numbers. Only true source lines, not substring
# matches anywhere in an unrelated paragraph, count for substantive numbers.
def ledger():
    brief=(P/'brief.md').read_text();idx=(P/'index_line.txt').read_text();goal=(P/'followups.json').read_text()
    assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D125')
    assert re.findall('^## (.*)$',brief,re.M)==['Verified','What it means','Open questions'] and len(idx.splitlines())==1
    follow=json.loads(goal);assert 1<=len(follow)<=2 and all(set(q)=={'title','goal'} for q in follow)
    refs={2:[1],4:[1],10:[304],12:[6,7,41],14:[43],18:[55,59],19:[56,60,6],20:[57,61,6],21:[58,62],23:[64,81,98,111,296,6],25:[324,334,322,332,363,364,369],33:[117,124,125,131,132],34:[137,144,145,151,152],36:[126,139,142,151,173,175,176,178,179,185],38:[39,276,279],42:[79,55,58,77],44:[256,354,355],50:[311]}
    rx=r'[+-]?\d+\.\d+|\d+/\d+|\d+%|\d+'
    print('\nReceipt ledger: D125 original file:line -> D125 output.txt lines : tokens')
    for fn,text in [('brief.md',brief),('index_line.txt',idx),('followups.json',goal)]:
        allnums=[]
        for n,line in enumerate(text.splitlines(),1):
            nums=re.findall(rx,line)
            if not nums:continue
            if fn=='brief.md':src=refs[n]
            elif fn=='index_line.txt':src=[304,6,55,58,59,62,131,151,334,332]
            else:src=[1,6,7,363,364]
            for val in nums:assert any(val in lines[z] for z in src),(fn,n,val)
            print(fn,n,'->',','.join(map(str,src)),':',' '.join(nums));allnums+=nums
        print(fn,'numeric tokens',len(allnums),'distinct',len(set(allnums)),'missing',len([n for n in allnums if n not in log]))
    # Independent column/order check for table cells, including similarly labeled gains.
    for j in range(4):
        vals=[]
        for z in [55+j,59+j]:
            r=lines[z].split();vals+=r[2:4]+[r[1]]
        assert vals==[v.strip() for v in brief.splitlines()[17+j].split('|')[2:-1]]
    for j,base in enumerate([117,137]):
        vals=[lines[base].split('n=')[1].split()[0]]+[lines[base+s].split()[1] for s in [7,8,14,15]]
        assert vals==[v.strip() for v in brief.splitlines()[32+j].split('|')[2:-1]]
    print('Metadata, ordering, both tables, single-line index and follow-up format passed.')

if __name__=='__main__':
    with open('output.txt','w',buffering=1) as out,contextlib.redirect_stdout(out):
        files();S,RAW,leave=sample()
        # Year incidence is a property of poems, not a count of endpoints.
        g=t.Generator().manual_seed(1252712);sel=t.randint(N,(R,N),generator=g)
        for arm in arms:
            year=(RAW[arm+'.year']>0).double(); S[arm+'.year_poem']=t.cat((year.sum()[None],year[sel].sum(dim=1)))
        free(S);fixed(S);blocks(S);decision(S,RAW,leave);explore(S);ledger()
        target={i for i,l in enumerate(lines) if numci.search(l)};assert ci_seen==target,sorted(target-ci_seen)
        print('All',sum(len(numci.findall(lines[z])) for z in target),'paired intervals across',len(target),'lines +',npoints,'table entries matched at printed precision.')
        print('D125-v weight after',sha(wt),'verifier prereg',sha('PREREG.md'));print('D125-v RECEIPTS PASS')
