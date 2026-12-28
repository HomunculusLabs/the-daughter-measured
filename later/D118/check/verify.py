"""Fresh-instance audit of D118. Run in this directory with campaign dpy verify.py."""
import sys
sys.dont_write_bytecode=True
import re,csv,json,gzip,hashlib,itertools,traceback,contextlib
from pathlib import Path
from engine import Engine,P,labels,N,seq,groups,file,t,peak

source=Path('../20261227-burn-D118')
def txt(p):return (source/p).read_text(encoding='utf8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest_text(s):return hashlib.sha256(s.encode('utf8')).hexdigest()
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
prev=[g[i-1] for g in groups for i in range(len(g))]
log=txt('output.txt'); a72=Path('../20261225-burn-D72/output.txt').read_text()
lines=log.splitlines();body=txt('brief.md'); prereg=txt('PREREG.md')
rows=[list(map(str.strip,s.split('|')[1:-1])) for s in body.splitlines() if s.startswith('|')]
sections={arm:log.split('====== '+arm+' ======')[1].split(' unweighted edit lengths')[0] for arm in ('CUT','PUT')}
art=list(csv.DictReader(txt('matrix.tsv').splitlines(),delimiter='\t'))
mat={(row['arm'],row['edit_ending'],row['test_pair']):row for row in art}
metrics=list(art[0])[3:]
num=r'[+\-]?\d+(?:\.\d+)?(?:/\d+)?%?'

def signed(x):return f'{float(x):+.4f}'
def pct(x):return f'{float(x):.4f}%'
def three(x):return f'{float(x):.3f}'
def interval(x):
    lo,hi=t.quantile(x,t.tensor([.025,.975]));return '['+signed(lo)+', '+signed(hi)+']'
def rowfmt(xs):return ' '.join(map(signed,xs))
def msg(s,where=log,verbose=False):
    assert s in where.splitlines(),s
    if verbose: print(s)
def verifyfiles():
    print('D118-v verification run; no D118 code imported. All comparisons with original data are strict at printed precision.')
    print('weights pre',sha(file));assert sha(file)==expected and log.count(expected)==4
    print('verifier files',[(s,sha(Path(s))) for s in ['PREREG.md','SUPPLEMENT.md','engine.py','verify.py']])
    print('original run: basenames, digests, mtimes (ns)')
    for f in sorted(source.iterdir()):print(f.name,sha(f),f.stat().st_mtime_ns)
    stamp=lambda name:(source/name).stat().st_mtime_ns
    assert stamp('PREREG.md')<stamp('analyze.py')<stamp('stems.jsonl')<stamp('poem.txt')<stamp('POSTHOC.md')<stamp('diagnose.py')<stamp('matrix.tsv')<stamp('output.txt')<stamp('brief.md')
    for f in ['PREREG.md','analyze.py','stems.jsonl','POSTHOC.md','diagnose.py','matrix.tsv']:assert sha(source/f) in log
    primary=log.split('\n=== POSTHOC')[0]; assert digest_text(primary) in txt('POSTHOC.md')
    print('Timing consistent; primary checksum recorded in POSTHOC.md:',digest_text(primary),'; no cryptographic chronology claim.')
    assert body.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D118') and re.findall('^## (.*)$',body,re.M)==['Verified','What it means','Open questions']
    assert len(txt('index_line.txt').splitlines())==1
    qs=json.loads(txt('followups.json'));assert len(qs)<=2 and all(set(q)=={'title','goal'} for q in qs)
    print('Numeric token audit against original output.txt; per-line inventory follows (source labels, not estimates from verifier).')
    for f in ('brief.md','index_line.txt','followups.json'):
        tokens=re.findall(num,txt(f)); bad=[v for v in tokens if v not in log];print(f,len(tokens),'tokens; missing',bad);assert not bad
        for line,s in enumerate(txt(f).splitlines(),1):
            vs=re.findall(num,s)
            if vs:print(f,line,*vs)
    assert len(art)==len(mat)==2*N*N and len(metrics)==15
    assert set(mat)==set(itertools.product(['CUT','PUT'],labels,P))
    for arm,sec in sections.items():
        rr=sec.splitlines();seen=[]
        for i,line in enumerate(rr):
            if not line.startswith('matrix '):continue
            var=line.split()[1];typ=line.split('rows=direction ')[1].split(',')[0]
            assert line.endswith(' '.join(P))
            col={'odds':'word_logodds','pre':'direct','y':'target_logit','p':'vocab_pp','pw':'word_pp'}.get(var,var)
            if typ!='p':col={'u':'unique_word_logodds','raw':'raw_axis_word_logodds'}[typ]
            assert ('×100 ' if var in ['p','pw'] else '×1 ') in line
            seen.append(col)
            for h,y in enumerate(labels):
                yy,*vs=rr[i+1+h].split(); assert yy==y and vs==[mat[arm,y,p][col] for p in P]
        assert seen==metrics
    print('matrix.tsv vs output.txt all',len(art),'rows,',len(metrics),'metrics,',len(art)*len(metrics),'cells exactly match including labels/signs/units.')
    assert len(rows)==N+6

def generate(e):
    pages=[]
    for i,s in enumerate(txt('stems.jsonl').splitlines()):
        seed=11827000+i; p=e.m.generate('~',23,temperature=.85,seed=seed)
        assert json.loads(s)=={'seed':seed,'prefix':p,'set':'calibration' if i<32 else 'test'}
        assert len(p)==24 and '＊' not in p
        pages.append(p)
    assert len(set(pages))==len(pages)==160
    ritual=e.m.generate('~',80,temperature=.85,seed=20261227)
    assert ritual==txt('poem.txt')
    print(f'Regenerated {len(pages)}/{len(pages)} distinct 24-token stems at 0.85: 32 calibration, 128 test, seeds 11827000..{seed}.')
    print('poem.txt 20261227 exact',digest_text(ritual))
    archive=Path('../20261224-wave5-D42/poems-fresh-on.jsonl.gz');assert sha(archive) in log and sha(archive) in a72
    with gzip.open(archive,'rt') as f:original=[json.loads(s)[:24] for s in itertools.islice(f,2048,2080)]
    assert not set(original)&set(pages)
    for k in (0,1):
        zz,_=e.scan(e.ids(original,'一',k),e.de-e.yi)
        prob=100*zz.softmax(1)[:,e.Y[k]].mean()
        assert f'V={prob:.6f}%' in log and f'V={prob:.3f}%' in next(s for s in a72.splitlines() if s.startswith(f'一{P[k][0]}→{P[k][1]} '))
        print('D72 unconstrained second-layer one-back value swap',P[k],f'{prob:.6f}%',f'displayed {prob:.3f}%')
    print('word counts',len(e.words),'reference',len(e.ref),'panels',' '.join(P))
    fd=e.fit(pages[:32]);print('Shared axis: analytic derivative vs finite difference max abs error',fd)
    for k in seq:
        others=' '.join(P[j] for j in groups[0] if j!=k)
        msg('fit '+P[k]+' from '+others+' cos(grad-axis,read-axis) '+signed(e.shared[k]@e.byread[k]))
    print('Held-out shared orientation identical across new candidates; calibration fit cosines agree.')
    return pages[32:]

def cross_and_account(arm,k,res):
    for i,y in enumerate(labels):
        rec=mat[arm,y,P[k]]; r=res['p',i]
        for col in metrics:
            if col=='unique_word_logodds':v=res['u',i]['word_logodds'][k]
            elif col=='raw_axis_word_logodds':v=res['raw',i]['word_logodds'][k]
            else:v=r[col][k]
            assert rec[col]==signed(v),(arm,y,P[k],col,rec[col],v)
        if k<2 and i<2:
            assert rows[i+2][0]==y and rows[i+2][1+k+2*(arm=='PUT')]==signed(r['word_logodds'][k])
    for key,name in [('whole','full'),(('p',k),'p'),(('G',k),'G')]:
        r=res[key];cols='target_logit direct m0 v1 m1 scale margin competition word_logodds clamp increment'.split()
        line=P[k]+' '+rowfmt(r[col][k] for col in cols)+' '+interval(bootstrap(r['inc']))
        msg(line,'\n'.join(sections[arm].split('edit '+name+' pair rawY')[1].splitlines()[1:1+N]),arm=='CUT' and k<2)

def bootstrap(x):return x[engine.boot].mean(1)
def hit(arm,k,j,res):
    def val(key):return res[key]['word_logodds'][j].item()
    full=val('whole');own=val(('p',j));G=val(('G',j));gm=val(('match',j))
    other=max((i for i in seq if i!=j),key=lambda h:abs(val(('p',h))))
    off=val(('p',other)); null=t.stack([res['random',j,r]['q'][:,j] for r in range(63)])
    rand=null.mean(1).abs();beats=lambda z:int((rand<abs(z)).sum())
    eligible=full>=.50
    ownwin=eligible and own>=.25 and own>=full*.20 and own>abs(off) and beats(own)>=60
    common=eligible and G>=full/2 and gm>0 and beats(gm)>=60
    if j==k:
        record=[full,own,abs(off)]; extra=[G,gm,val(('R',k)),val(('u',k)),val(('raw',k)),val('span_core'),val('span'),own/full,G/full]
        line=' '.join([P[k],rowfmt(record),labels[other],signed(t.quantile(rand,.95)),str(beats(own)),str(beats(gm)),rowfmt(extra),str(int(eligible)),str(int(ownwin)),str(int(common))]);msg(line,sections[arm],arm=='CUT')
        if arm=='CUT':
            assert rows[k+6]==[P[k],signed(full),signed(own),labels[other]+' '+signed(off),signed(G)]
            if j<2:
                print('Exploratory null ranks',P[j],'own and shared-matched |mean|:',f'{beats(own)}/63',f'{beats(gm)}/63','mean |effect|:',*[f"{int((null.abs().mean(1)<res[t,j]['q'][:,j].abs().mean()).sum())}/63" for t in ('p','match')])
    else:
        line=' '.join([P[k][0]+labels[j],rowfmt([full,own,abs(off)]),str(beats(own)),str(int(ownwin))]);msg(line,sections[arm],True)
    return eligible,ownwin,common,beats(own)

def summary(arm,k,b,r,pw,p):
    sg=-1 if arm=='CUT' else 1; line=[P[k],f'{float(b.a.mean()):.4f}']; h=r['whole'];own=r['p',k]
    for initial,col in [(p[k],'vocab_pp'),(pw[k],'word_pp')]:
        line.extend([pct(initial),pct(initial+sg*h[col][k]),pct(initial+sg*own[col][k])])
    for rec in (h,own):
        for data in (rec['q'][:,k],rec['wp']):line.extend([signed(data.mean()),interval(bootstrap(data))])
    msg(' '.join(line),sections[arm],True)
    for key in ('whole',('G',k)):
        msg(P[k][0]+' '+rowfmt(r[key]['word_logodds']),sections[arm])

def anchor(arm,k,r,beat):
    h=r['whole']; full=h['q'][:,k];x=r['p',k]['q'][:,k]; y=r['p',1-k]['q'][:,k]; m=r['match',k]['q'][:,k]
    bx=bootstrap(x); by=bootstrap(y).abs(); gap=bx-by
    line=' '.join([P[k],'own',signed(x.mean()),'cross',signed(y.mean()),'gap',signed(x.mean()-y.mean().abs()),interval(gap),'ratio',three(x.mean()/y.mean().abs()),'own-Gm',signed((x-m).mean()),interval(bootstrap(x-m))]);msg(line,sections[arm],True)
    good=lambda a:bool(t.quantile(a,.025)>0)
    whole=bool(full.mean()>=1 and h['wp'].mean()>=10 and good(bootstrap(full)) and good(bootstrap(h['wp'])))
    if arm=='CUT':
        sep=bool(x.mean()>=.25 and full.mean()>0 and x.mean()>=.2*full.mean() and x.mean()>=2*y.mean().abs() and beat>=60 and good(bx) and good(gap))
        print('Additional paired 95% sensitivity, 2000 resamples',P[k],'own minus 2× absolute cross',signed(x.mean()-2*y.mean().abs()),interval(bx-2*by),'ratio',interval(bx/by))
        for tag,name in [('p','projection'),('short','matched')]:
            for key,mode in [('word_logodds','liveRMS'),('nofinal','fixedRMS')]:
                a,b=(r[tag,j][key][k] for j in (k,1-k))
                msg(' '.join([P[k],name,mode,'own',signed(a),'cross',signed(b),'ratio',three(a/abs(b))]),log,True)
    else:sep=bool(x.mean()>y.mean().abs())
    msg(f'{arm} {P[k]} whole {whole} separation {sep}',log,True)
    return whole,sep

def remcheck(k,r):
    rem=r['rem']; rand=t.tensor([r['rp',i]['word_logodds'][k] for i in range(63)]).abs()
    fields='word_logodds clamp m0 v1 m1 scale margin competition'.split()
    values=[r['whole']['word_logodds'][k],r['span']['word_logodds'][k]]+[rem[col][k] for col in fields]+[t.quantile(rand,.95)]
    beats=int((rand<abs(values[2])).sum());msg(P[k]+' '+rowfmt(values)+f' {beats}/63',log,True)

def specificity(raw,dr):
    status=[]
    for name in ('full','p'):
        a=t.stack(raw[name]); direct=t.stack(dr[name]);msg(name+' direct row (identical for all starters) '+rowfmt(direct[0]));assert peak(direct-direct[0])<1e-10
        for j in seq:msg(P[j][0]+' '+rowfmt(a[j]))
        for panel,g in zip(['core','held'],groups):
            indices=list(g); x=a[indices][:,indices];d=direct[indices][:,indices];scale=d.abs().mean();n=len(g); diag=t.eye(n,dtype=t.bool)
            def diff(X):return X[diag].mean()-X[~diag].mean()
            assert abs(diff(d))<1e-10
            perms=t.tensor(list(itertools.permutations(range(n)))); ii=t.arange(n)
            def test(A):
                gaps=(n*A[ii,perms].sum(-1)-A.sum())/(n*(n-1)); ge=int((gaps>=diff(A)-1e-11).sum());prob=ge/len(gaps);ratio=diff(A)/scale
                return ratio,ge,prob,bool(prob<=.05 and ratio>=.10)
            ratio,ge,prob,passed=test(x)
            s=f'{name} {panel} diag {signed(x[diag].mean())} wrong {signed(x[~diag].mean())} gap {signed(diff(x))} mean|direct| {signed(scale)} ratio {signed(ratio)} p {ge}/{len(perms)} = {prob:.6f} direct gap '
            assert any(y.startswith(s) and y.endswith('pass '+str(passed)) for y in lines);print(s,f'{float(diff(d)):.3e}', 'pass',passed)
            if name=='full':
                status.append(passed)
                detect=next((v/100 for v in range(1,101) if test(x+diag*scale*(v/100))[-1]),None)
                print('Exploratory sensitivity:',panel,'diagonal lift in units of direct scale to first clear both bars on observed background (0.01 grid)',detect,'not prospective power')
    return status

def decisions():
    raw={'full':[],'p':[]};dr={'full':[],'p':[]}; checks=[]; counts={}
    for arm,src in [('CUT','的'),('PUT','一')]:
        print('\n',arm,': stock/postedit, accounting, largest competitor, shared, rotation and diagnostic receipts')
        for k in seq:
            b=engine.tape(testpages,src,k,gate=True)
            edits=engine.edits(arm,k,prev[k]);r,pw,p=engine.evaluate(b,arm,edits)
            summary(arm,k,b,r,pw,p);cross_and_account(arm,k,r)
            eligible,own,common,beat=hit(arm,k,k,r)
            if k<2:checks.append(anchor(arm,k,r,beat))
            if arm=='CUT':
                counts['match',k]=(eligible,own,common)
                counts['rotation',prev[k]]=hit(arm,k,prev[k],r)[:3]
                remcheck(k,r)
                for name in ('full','p'):
                    for target,metric in [(raw,'mlp_raw'),(dr,'direct_raw')]:
                        target[name].append(t.stack([r['p',j][metric][j] for j in seq]) if name=='p' else r['whole'][metric])
        print(arm,'verified all rounded cross-effects, full/own probability and bootstrap rows, paired comparisons, accounting, fitted gradients and random controls.')
    print('Independent original-weights replay: matrix.tsv',len(art)*len(metrics),'of',len(art)*len(metrics),'numeric cells exact at printed precision.')
    rates=[]
    for name,g in zip(['core','held'],groups):
        for how in ['match','rotation']:
            c=[sum(counts[how,j][i] for j in g) for i in range(3)]
            if how=='match':rates.append(c)
            names=lambda i:','.join(P[j] for j in g if counts[how,j][i]) or 'none'
            msg(f'{name} {how} eligible {c[0]}/{len(g)} own {c[1]}/{len(g)} common {c[2]}/{len(g)} own hits {names(1)} common hits {names(2)}',log,True)
    mlp=specificity(raw,dr)
    whole,sep=map(all,zip(*checks));transfer=(rates[0][1]>=3 and rates[1][1]<3);broad=(rates[0][2]>=4 and rates[1][2]>=3)
    msg(f'Whole anchors {whole} separate levers {sep} transfer prediction {transfer} broad common support {broad} MLP match core/held {mlp[0]} {mlp[1]}',log,True)
    print('Gate maximum absolute discrepancies:',engine.errors)
    print('Powers/design thresholds: paired 95% 2000 resamples over 128 stems. Whole E >= 1 nat, >= 10 pp, bounds above 0. CUT separation >= 2×, own >= 0.25 and >= 20%, >= 60/63. Transfer bet >= 3/5 and < 3/6; eligible full >= 0.50, shared >= 50%, >= 4/5 and >= 3/6. MLP >= 0.10 and p <= 0.05.')
    print('weights post',sha(file));assert sha(file)==expected
    print('All automated checks complete. Interpretive review separate.')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8',buffering=1) as out,contextlib.redirect_stdout(out):
        try:
            verifyfiles();engine=Engine();testpages=generate(engine);decisions()
        except Exception:
            traceback.print_exc(file=out);raise
    print('Verifier checks complete; see output.txt')
