"""D82-v: independent string recount, paired direct-index resampling, receipt and gate audit. Run with dpy."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib, gzip, re, json, math, struct, warnings
from collections import Counter
warnings.filterwarnings('ignore',message='Failed to initialize NumPy')
import torch as t
t.set_num_threads(1); t.set_default_dtype(t.float64); t.set_grad_enabled(False)
R=Path('../20261225-burn-D82'); old=R/'initial'; A=Path('../20261224-wave3-D19')
wt=Path.home()/'Projects/daughter-eim1/weights/daughter-eim1'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
log=open('text.txt','w',encoding='utf8',buffering=1)
def emit(*x):print(*x,file=log)
text=(R/'output.txt').read_text(); lines=['']+text.splitlines(); prior=(old/'output.txt').read_text().splitlines()
assert sha(R/'output.txt')=='e9926986c01487e8fb74b565c115e4f38a71a568b6a45da80ca176181508da19'
emit('D82-v 2026-12-25 — textual audit; verification PREREG.md',sha('PREREG.md'),'script',sha(__file__))
for f in ['brief.md','index_line.txt','output.txt','PREREG.md','analyze.py','initial/PREREG.md','initial/analyze.py','initial/output.txt','crosscheck.py','readout.py','retabulate.py']:
    digest=sha(R/f); emit(f,digest)
    if f not in ('brief.md','index_line.txt','output.txt'):assert digest in text
assert lines[2].count(sha(old/'PREREG.md'))==1 and sha(old/'PREREG.md') in lines[234]
assert (R/'PREREG.md').read_bytes().startswith((old/'PREREG.md').read_bytes())
assert sha(old/'analyze.py') in lines[2]
changes=[i for i,(x,y) in enumerate(zip(prior[:235],lines[1:236]),1) if x!=y]
assert changes==[195,198,203,208,213,218,223] and all(' census ratio ' in lines[i] for i in changes)
assert lines[243:275]==prior[235:]
emit('Prereg matches archived start/end digests; append-only. Original main output changes only at',changes,'; supplemental recount unchanged; output rows added, separate.')
# Pointers to precisely the worker lines supporting each numerical assertion. Not a global substring search.
coverage={'brief.md':{2:[1],4:[1],8:[231],10:[1,4,5,7,8,9,43],12:[43,44],13:[44,45,46,49],14:[1,4,250,254],16:[110,131,132,134,139,141],18:[1,34],20:[59,105,160,246,268],21:[110,153,163,165,166,269],23:[4,44,176,177,178,184,190,226,227],25:[43,59,110,171,172,210,255,261],29:[59,63,64,66,77,78,79,85,87],31:[276,279,280,282,283,287,290],33:[33]},'index_line.txt':{1:[1,9,44,49,105,131,153,210,231,269,272,273]}}
for f,citations in coverage.items():
    count=0; distinct=set()
    for n,line in enumerate((R/f).read_text().splitlines(),1):
        atoms=re.findall(r'D\d+|\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:/\d+)?',line)
        if not atoms: continue
        sources=citations[n]; count+=len(atoms); distinct.update(atoms)
        missing=[a for a in atoms if all(a not in lines[j] for j in sources)]
        assert not missing,(f,n,missing)
        emit(f+':'+str(n),'-> worker output.txt',','.join(map(str,sources)),'literals',' '.join(atoms))
    emit(f,'all numerical receipts',count,'occurrences',len(distinct),'unique, missing=0')
assert len((R/'index_line.txt').read_text().splitlines())==1
assert (R/'brief.md').read_text().startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
assert all('## '+x in (R/'brief.md').read_text() for x in ('Verified','What it means','Open questions'))
# Safetensors reader independent of daughter.py and the study code.
blob=(wt/'model.safetensors').read_bytes(); digest=hashlib.sha256(blob).hexdigest(); assert digest in lines[3] and digest in lines[233]
emit('stock weight sha256',digest)
h=int.from_bytes(blob[:8],byteorder='little'); entry=json.loads(blob[8:8+h])['bias']; assert entry['dtype']=='F32' and entry['shape']==[128,384]
x,y=entry['data_offsets']; mat=blob[8+h+x:8+h+y]; rows=list(struct.iter_unpack('<384f',mat));assert len(set(rows))==1
voc=json.loads((wt/'config.json').read_text())['vocab']; assert voc[1]=='＊'
bl=rows[0]; freq={c:round(math.exp(v-min(bl))-1) for c,v in zip(voc,bl)}
total=sum(n for c,n in freq.items() if c!='＊'); refs={c:(freq[c]/total)*80 for c in '的名字'}
C=min(refs['名'],refs['字']); assert f'{C:.6f}' in lines[9]
emit('decoded training unigrams',sum(freq.values()),'＊',freq['＊'],'denominator',total,*(f'{c}={freq[c]}' for c in refs),f'C={C:.6f} per 80')
assert str(total) in lines[5] and all('count='+str(freq[c]) in lines[k] for c,k in zip(refs,(6,7,8)))

def corpus(arm,root):
    p=root/f'corpus-{arm}.txt.gz'; assert sha(p) in text
    with gzip.open(p,'rt',encoding='utf8') as stream: ps=[s.removesuffix('\n').replace('⏎','\n') for s in stream]
    assert len(ps)==(4000 if root==R else 5000)
    assert all(len(v)==81 and v[0]=='~' and '＊' not in v and set(v)<=universe for v in ps)
    return [s[1:] for s in ps]

universe=set(voc)
def counts(arm,root):
    ps=corpus(arm,root); n=len(ps); label=arm if root==R else 'D19 '+arm
    # Count strings within each poem (none of these patterns self-overlaps).
    words=['的','名','字','的名','名字','的名字','我的名字','你的名字']
    d={k:t.tensor([s.count(k) for s in ps]).double() for k in words}; d['reach']=d['名字'].gt(0).double()
    # Opportunities: exclude the last two positions as a 的 start, and
    # the final position as a 名 start. The residual unpaired count keeps those.
    d['d']=t.tensor([s[:-2].count('的') for s in ps]).double(); d['dm']=t.tensor([s[:-1].count('的名') for s in ps]).double(); d['m']=t.tensor([s[:-1].count('名') for s in ps]).double()
    d['other']=d['名字']-d['的名字']; d['unpairedZ']=d['字']-d['名字'];d['unpairedM']=d['名']-d['名字']
    names={'D':'的','M':'名','Z':'字','DM':'的名','MZ':'名字','DMZ':'的名字','我':'我的名字','你':'你的名字','WORD':'reach'}
    l=next(s for s in lines if s.startswith(label+' n '+str(n)+' raw ')); check=dict(re.findall(r'(\S+?)=(\d+)',l))
    assert len(check)==len(d) and all(int(v)==int(d[names.get(k,k)].sum()) for k,v in check.items())
    a={k:float(v.mean()) for k,v in d.items()}; u={c:a[c]/refs[c] for c in refs}
    ratio=next(s for s in lines if s.startswith(label+' ratios ')); per=next(s for s in lines if s.startswith(label+' 名字='))
    for c,v in u.items():assert f'{c}={v:.4f}' in ratio
    assert f"名字/C={a['名字']/C:.4f}" in ratio
    assert f"reach={100*a['reach']:.2f}%" in ratio
    assert all(f'{x:.6f}' in per for x in (a['名字'],a['d'],a['dm']/a['d'],a['的名字']/a['dm'],a['的名字'],a['other']))
    emit(label,n,'text counts match',len(check),'fields;',ratio, f"mean pairs {a['名字']:.6f} per containing poem {a['名字']/a['reach']:.4f}, reach {a['reach']:.6f}; 的 route {a['的名字']:.6f} share {a['的名字']/a['名字']:.4f} entry {a['dm']/a['d']:.6f} finish {a['的名字']/a['dm']:.6f} 我+你 share {(a['我的名字']+a['你的名字'])/a['名字']:.4f}")
    if root==R:assert f"{label} pairs per containing poem {a['名字']/a['reach']:.4f}, pairs/poem={a['名字']:.6f}, reach={a['reach']:.6f}" in text
    den=d['的']; num=d['的名字']; f=float(num.sum()/den.sum()); se=math.sqrt(float((num-f*den).square().sum())/(n*(n-1)))/a['的']
    msg=f"的名字/的 {int(num.sum())}/{int(den.sum())} = {f:.5f} [{f-1.96*se:.5f}, {f+1.96*se:.5f}] vs training ceiling {min(freq['名'],freq['字'])}/{freq['的']} = {min(freq['名'],freq['字'])/freq['的']:.5f}"
    assert msg in next(l for l in lines if l.startswith(label+' 的名/的 '))
    emit(label,msg)
    if root==A and arm!='T1-OFF':
        archive=(A/'output.txt').read_text().splitlines()
        for c,j in [('字',22),('名',23)]:
            token={'BASE':'ratio  ','T1':'at 1.0  ','OFF':'pointer off  '}[arm]
            assert token+f'{u[c]:.2f}' in archive[j-1]
        assert f"{a['名字']*100:.1f} (" in archive[361] and f"{a['reach']*100:.1f}%" in archive[361]
        emit('D19 published anchors',arm,f"名={u['名']:.2f} 字={u['字']:.2f} pairs per 100={a['名字']*100:.1f} reach={a['reach']*100:.1f}%")
    return d,ps
for arm in ('BASE','OFF','T1','T1-OFF'):counts(arm,A)
# Seed-level paired bootstrap, resample the individual poems directly (no frequency matrix).
idx=t.randint(4000,(2000,4000),generator=t.Generator().manual_seed(1982))
probs=t.tensor([.025,.975]); boot={}
def ci(v):return v[1:].quantile(probs).tolist()
def show(v,k=4):
    a,b=ci(v);return f'{v[0]:.{k}f} [{a:.{k}f}, {b:.{k}f}]'
def res(v):return t.cat([v.mean().reshape(1),v[idx].mean(1)])
emit('paired seed bootstrap: 4000 fresh, 2000 draws seed 1982; 95% percentile')
for arm in ('stock','entry','finish','off','warm','warmD','warmM'):
    d,ps=counts(arm,R)
    if arm=='stock':stock=ps
    else:
        changes=Counter()
        for x,y in zip(stock,ps):
            if x==y:continue
            j=next(i for i in range(80) if x[i]!=y[i]); changes[x[j],y[j]]+=1
            if arm in ('entry','finish','warmD','warmM'):
                assert j>0 and x[j-1]==('的' if arm in ('entry','warmD') else '名')
        assert f'{arm} first split {sum(changes.values())}' in text
        emit(arm,'first divergences',sum(changes.values()),'字 to 。',changes['字','。'],'first split eligibility OK')
        if arm=='finish':assert str(changes['字','。']) in lines[163]
    d=boot[arm]={k:res(d[k]) for k in ('的','名','字','名字','的名字')}
    msg=arm+' census ratio '+' '.join(c+' '+show(d[c]/refs[c]) for c in refs)
    assert msg in text; emit('retabulation',msg)
    if arm=='stock':s=d; continue
    loss={k:1-d[k]/s[k] for k in d}
    msg=arm+' paired relative loss '+' '.join(k+' '+show(loss[c]) for k,c in zip(('MZ','M','Z','D','DMZ'),('名字','名','字','的','的名字')))
    assert msg in text; emit(msg)
    msg='relative loss % '+' '.join(f'{c}={100*loss[c][0]:.2f}' for c in ('名字','名','字','的名字'))
    assert msg in next(l for l in lines if l.startswith(arm+' pair rate per 100:')); emit(arm,msg)

pairs=s['名字']; route=s['的名字']; stockFrac=route/pairs
Aok=bool(stockFrac[0]>=.60 and ci(route)[0]>C)
assert show(route,6) in lines[49]; emit('A',Aok,'via 的',show(route,6),'share',show(stockFrac),'C %.6f'%C)
# Robustness of 'most of the extra': worst case assigns the full training ceiling to the 的 route and NONE elsewhere.
worst=(route-C)/(pairs-C); assert bool((pairs>C).all());emit('Verification-only minimum 的-route share of net excess for ANY training allocation',show(worst))
cfree=True
for a in ('entry','finish'):
    v=boot[a]; pairloss=1-v['名字']/pairs; zloss=1-v['字']/s['字'];mloss=1-v['名']/s['名']
    ok=bool(pairloss[0]>=.25 and ci(pairloss)[0]>0 and zloss[0]>=.15 and (mloss[0]>=.15 if a=='entry' else abs(mloss[0])<.15))
    emit('C free',a,ok); cfree &= ok

delta=pairs-boot['warm']['名字']; e=pairs-boot['warmD']['名字']; f=pairs-boot['warmM']['名字']; off=(boot['off']['名字']-C)/(pairs-C)
DOK=bool(delta[0]>0 and (e/delta)[0]>=.25 and ci(e-f)[0]>0 and off[0]>=.75)
for a,k in [(delta,5),(e/delta,4),(f/delta,4),(e-f,5),(off,4)]:assert show(a,k) in lines[226]
assert show(delta/(pairs-C)) in lines[227]
emit('D',DOK,'full',show(delta,5),'warmD',show(e/delta),'warmM',show(f/delta),'difference',show(e-f,5),'off keeps',show(off),'removed over C',show(delta/(pairs-C)))
assert Aok and cfree and DOK
assert 'PASS independent model checks' in Path('model.txt').read_text()
assert 'B False C fixed False individual fixed C entry/finish [False, True]' in Path('model.txt').read_text()
assert 'A=True B=False Cfixed=False C=False D=True' in lines[231]
emit('D82 PARTIALLY SUPPORTED 2/4: A=True B=False Cfixed=False Cfree=True C=False D=True')
assert sha(wt/'model.safetensors')==digest
emit('PASS all numerical text and interval checks. Weights unchanged',digest)
# The reported numerical error describes the worker's arithmetic, not the fused
# bilinear math above. Replay that specific diagnostic using the reviewed code
# at its recorded digest, non-main/IO buffer mode, rooted in our own directory.
# No free generation routine or script entry point is invoked in this check.
script=R/'analyze.py'
assert sha(script)=='00c8a2580fcb03e360d84ab57bd824071572e5b374f2f31a07e0ddbcb5f54c15'
worker={'__name__':'gate_check','__file__':str(Path(__file__).resolve())}
exec(compile(script.read_bytes(),str(script),'exec'),worker)
assert worker['HERE']==Path.cwd()
worker['gates'](worker['readids'](A/'corpus-BASE.txt.gz'))
gate=worker['out'].getvalue().splitlines()[-1]
assert gate==lines[33]; emit('Exact replay of original gate, worker code (independent checks separate):',gate)
assert sha(wt/'model.safetensors')==digest
assert sha(R/'output.txt')=='e9926986c01487e8fb74b565c115e4f38a71a568b6a45da80ca176181508da19'
log.close()
Path('output.txt').write_text(Path('model.txt').read_text()+'\n'+Path('text.txt').read_text())
print('PASS independent recount, registered thresholds, intervals, numeric coverage, revised lines and original gate')
