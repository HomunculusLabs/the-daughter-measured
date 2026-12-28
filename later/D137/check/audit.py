"""D137-v arithmetic, adversarial checks and line provenance after certify.py. No model calls."""
import sys
sys.dont_write_bytecode=True
import json,re,csv,hashlib,itertools,datetime,io
from pathlib import Path
from collections import Counter,defaultdict
from statistics import fmean
base=Path.cwd();run=base.with_name('20261227-burn-D137'); old=base.with_name('20261225-burn-D88')
assert base.name=='20261227-burn-D137-v'
result=base/'output.txt'; boundary='\n=== D137-v independent computations and citation audit ===\n'
primary=result.read_text().split(boundary)[0]; assert 'MODEL CERTIFICATION PASS' in primary
buf=io.StringIO()
def log(*a):print(*a,file=buf)
def file(n):return (run/n).read_text()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for p in run.iterdir():assert 'SOURCE '+p.name+' '+sha(p) in primary
assert sha(base/'certify.py') in primary and sha(base/'PREREG.md') in primary
log('audit.py sha256',sha(Path(__file__)))
src=file('output.txt').splitlines()
def line(number):return src[number-1]
def trace(text):
    k=[i+1 for i,s in enumerate(src) if s.startswith(text)];assert len(k)==1,(text,k)
    return line(k[0])
def show(s):return s.replace(' ','␠').replace('\n','⏎')
D=defaultdict(dict);E={}
for z in map(json.loads,file('paths.jsonl').splitlines()):D[z['condition']][z['x']]=z
for z in map(json.loads,file('edges.jsonl').splitlines()):E[z['rule'],z['state']]=z['out']
V=list(D['bare']); T=D['tilde']; count=len(V); standard=set(V)-set('~＊\n 。，？！'); balanced=standard-set('風酒來了我的名字')
assert len(standard)==376 and len(balanced)==368
Y={name:{x for x,a in v.items() if x in a['motif']} for name,v in D.items()}; U=Y['tilde']; O=U&standard

def pair(a,b,desc):
    s=Y[a];t=Y[b];keep=len(s&t); lost=len(s-t);gained=len(t-s);d=lost-gained
    npage=sum(D[a][x]['page'][2:]!=D[b][x]['page'][2:] for x in V)
    nmotif=sum(D[a][x]['motif']!=D[b][x]['motif'] for x in V)
    expected=f'PAIR {desc} base {len(s)} other {len(t)} kept {keep} lost {lost} gained {gained} net_cost {d} page_suffix_after_AX_diff {npage} motif_diff {nmotif} ordinary_cost {len(s&standard)-len(t&standard)}'
    assert expected in src,expected
    log('PAIR',desc,'survived',len(t),'shared',keep,'lost',lost,'gained',gained,'net cost',d,'changed pages',npage,'changed motifs',nmotif)
    return d

def frac(x,n):return f'{x}/{n} ({100*x/n:.2f}%)'
for name,g in D.items():
    t=Y[name]; n=len(t); paths=list(g.values());m=len(set(z['motif'] for z in paths))
    null=fmean(len(set(z['motif'])) for z in paths); length=max(129+64*(z['skip']+z['blocks']) for z in paths)
    expect=f'CENSUS {name} Y {frac(n,count)} bounds {n}..{n} ordinary {frac(len(t&standard),len(standard))} motifs {m} relabel_expected_count {null:.6f} max_proof_total {length}'
    assert expect in src,expect
    log('CENSUS',name,frac(n,count),'ordinary',frac(len(t&standard),len(standard)),'distinct',m,'balanced',frac(len(t&balanced),len(balanced)),f'shuffle expected count {null:.6f}')
log('D88 anchors raw/marked',len(Y['bare']),len(U),'against independent input tables and prior output')
for name in ['bare','tilde']:assert f'contains_opening {len(Y[name])}/{count} ' in (old/'output.txt').read_text()
for name in ['tilde','lf','stop','comma','wind','wine']:
    if name!='tilde':pair('tilde',name,'tilde vs '+name)
    pair(name,name+'_all',name+' vs remove slot 1 through eviction')
    for x,r in D[name].items():
        b=D[name+'_all'][x]['page'];j=next((i-1 for i,(u,v) in enumerate(zip(r['page'],b)) if u!=v),None)
        assert j==next(iter(r['orig_key_flips_t']),None)
    for group,labels in [('all',set(V)),('Y',Y[name]),('Y_ordinary_unequal',(Y[name]&standard)-{D[name][V[0]]['page'][0]})]:
        g=[r for x,r in D[name].items() if x in labels]; hits=[r for r in g if r['first_draw']]; piv=[r for r in hits if r['first_pivot']]; mark=D[name][V[0]]['page'][0]
        def by(rows):return json.dumps(Counter(show(r['predecessor']) for r in rows),ensure_ascii=False,separators=(',',':'))
        expected=f'TRACE {name} {group} n {len(g)} firstX {len(hits)} predecessors {by(hits)} any_A_before_firstX {sum(r["prior_cue"] for r in hits)} firstX_after_generated_A {sum(r["first_draw"]>1 and r["predecessor"]==mark for r in hits)} never_A_before_slide {sum(not r["cue_first_draw"] for r in g)} never_A_entire_output {sum(not r["ever_cue"] for r in g)} A_in_cycle {sum(mark in r["motif"] for r in g)} first_draw_le3 {sum(r["first_draw"]<=3 for r in hits)}'
        assert expected in src,expected
        expected=f'FIRST {name} {group} pivots {frac(len(piv),len(hits))} pivots_no_prior_A {sum(not r["prior_cue"] for r in piv)} pivots_by_predecessor {by(piv)} pointer_top {sum(r["pointer_top"] for r in hits)} '+ ' '.join(f'{field}={fmean(r[field] for r in hits):.6f}' for field in ('mass','copy_share','pX','vocab','othercopy'))
        assert expected in src,expected
    masses=' '.join(f'{fmean(r[f"intact_sum{j}"] for r in D[name].values()):.6f}' for j in range(3))
    assert trace('CONTROL '+name+' ').endswith(masses)
    log(name,'slot 0 1 2 totals per intact prompt draws 2..127:',masses)

cost={}
for arm in ('left','target','right','on_tilde','off_tilde','on_stop','late','ban','keywind'):
    cost[arm]=pair('tilde','tilde_'+arm,'tilde vs '+arm)
for a,b in [('tilde','wind'),('wind','tilde')]:
    name=b+'_first3_'+a;pair(a,name,a+' vs '+name);pair(b,name,b+' vs '+name)
    early={x for x in V if x in D[a][x]['page'][2:5]}; k=sum(D[a][x]['page'][2:5]==D[b][x]['page'][2:5] for x in V)
    expect=f'TIME {name} first 3 chars contain X {frac(len(early),count)} of which Y after swap {len(Y[name]&early)} prefix first3 agree {k}'
    assert expect in src,expect;log(expect)

# Re-check necessity using the full generated strings up to and including proof, not ever_cue or a sample end.
def full(name,x):
    r=D[name][x];s=r['page'];seen=set()
    while s[-65:] not in seen:
        state=s[-65:];seen.add(state);s+=E[r['rule'],state]
    return s[len(r['prompt']):]
never={x for x in O if '~' not in full('tilde',x)}
assert all('~' not in full('tilde_ban',x) for x in V)
assert set(trace('BYPASS ordinary never ~ list ').split()[-1])==never
assert not (never&Y['tilde_all'])
first={x:T[x]['page'].index(x,2) for x in U}; at=lambda x:T[x]['page'][first[x]-1]
# Cutting from the first choice proves the first-return hinge by first divergence.
piv={x for x in U if T[x]['page'][:first[x]+1]!=D['tilde_all'][x]['page'][:first[x]+1]}
assert piv=={x for x in U if T[x]['first_pivot']}
no_a={x for x in piv if '~' not in T[x]['page'][2:first[x]]}
by_mark={x for x in U if first[x]>2 and at(x)=='~'}
log('FIRST RETURN pivotal',f'{len(piv)}/{len(U)}','raw slot 1 %.6f X total %.6f'%(fmean(T[x]['mass'] for x in U),fmean(T[x]['pX'] for x in U)))
log('Crossover after generated ~',len(by_mark),'hinged',len(by_mark&piv),'generated 。 ordinary, hinged with no previous ~',len({x for x in no_a&O if first[x]>2 and at(x)=='。'}))
log('Never ~',f'{len(never)}/{len(O)}','kept from outset cut',len(never&Y['tilde_all']),'non-~ cut draw 2+ kept',len(never&Y['tilde_off_tilde']),'ban kept',len(never&Y['tilde_ban']))
for early in (True,False):
    sub={x for x in U if (x in T[x]['page'][2:5])==early};n=len(sub-Y['tilde_late']);text=f'LATE X already in first 3 {early} Y count {len(sub)} lost with late cut {n} of {len(sub)}'
    assert text in src;log(text)

def gridcode(x):return ''.join(str(int(x in Y['tilde_'+a])) for a in ('on_tilde','off_tilde','target'))
combo=Counter(gridcode(x) for x in U);assert dict(combo)==json.loads(trace('JOINT all ').split(' ',3)[3])
log('POST HOC Y on_tilde/off_tilde/target codes',dict(combo))
selected={x for x in no_a&O if first[x]>2 and at(x)=='。'};reverse=by_mark&piv
assert reverse<=standard
for arm,subset in [('on_stop',selected),('off_tilde',selected),('on_tilde',reverse)]:
    nm='tilde_'+arm;surv=set();immediate=set();switched=set();flipped=set()
    for x in subset:
        i=first[x];a=T[x]['page']; b=D[nm][x]['page'];c=D['tilde_target'][x]['page']
        assert a[:i]==b[:i]==c[:i] and a[i]==x!=b[i]==c[i]==T[x]['winner_without']
        if b[i+1]==x:immediate.add(x)
        if b[i]=='~':switched.add(x)
        if b[i+1]==x and c[i+1]!=x:
            flipped.add(x)
            if x in Y[nm]-Y['tilde_target']:surv.add(x)
    if arm!='on_tilde':assert switched==immediate==flipped==surv==set(trace('RELAY openers ').split()[-1])
    else:assert not immediate
    log('RELAY',arm,'n',len(subset),'alternatives ~',len(switched),'X next',len(immediate),'union flips',len(flipped),'kept and union lost',len(surv),'all survivors',len(subset&Y[nm]),'joint',dict(Counter(map(gridcode,subset))))
records=json.loads(trace('ROUTE RECORDS ').split(' ',2)[2]);assert len(records)==len({r['x'] for r in records})==len(selected)
for r in records:
    x=r['x'];assert x in selected; t=first[x];assert r['prefix']==T[x]['page'][:t]
    for a,b in [('intact','tilde'),('cut','tilde_off_tilde'),('union','tilde_target')]:assert r[a]==D[b][x]['page'][t:t+4]
    assert r['Y']==int(x in Y['tilde_off_tilde']) and r['union_Y']==int(x in Y['tilde_target'])
for name,beginning,readable in [('tilde','~春來了。春來了。','春來了。'),('tilde_on_stop','~春來了。~春來了。','春來了。'),('tilde_target','~春來了。~我也來。','我也來。')]:
    r=D[name]['春'];s=r['page'];unit=r['motif'];assert s.startswith(beginning) and readable in unit*2 and len(unit)==len(readable) and beginning in file('brief.md')
    assert f'SPRING {name} initial {s[:16]} primitive {unit} Y {r["y"]}' in src
    log('SPRING verbatim',beginning,'valid cyclic rotation',readable,'canonical',unit)

# Reaggregate both complete grids and all forced continuations; forced next X is not eventual Y.
rows=list(csv.DictReader(io.StringIO(file('probes.tsv')),delimiter='\t'))
S={(r['bridge'],r['A'],r['C']):r for r in rows if r['sample']=='balanced'}; cues='~⏎。，風酒'; names=['tilde','lf','stop','comma','wind','wine'];tests=[]
for bridge in ['來了','我的名字']:
    mat={(a,c):float(S[bridge,a,c]['mass']) for a in cues for c in cues}
    same=fmean(mat[c,c] for c in cues); other=fmean(mat[a,c] for a in cues for c in cues if c!=a)
    pos=sum(mat[c,c]>fmean(mat[a,c] for a in cues if a!=c) for c in cues); best=sum(mat[c,c]==max(mat[a,c] for a in cues) for c in cues)
    tests.append(pos>=4 and same-other>=0.05)
    test=f'TEST D {bridge} balanced_n {len(balanced)} diagonal {same:.6f} off_diagonal {other:.6f} difference {same-other:.6f} positive_columns {pos}/6 bar 0.05 and 4/6 pass {tests[-1]}'
    assert test in src;log(test,'best',best,'of',len(cues))
    for a,c in itertools.product(cues,repeat=2):
        r=S[bridge,a,c]; expected=f'PROBE {bridge} A {a} C {c} balanced n {len(balanced)} '+ ' '.join(f'{k}={float(r[k]):.6f}' for k in ('mass','share','pX'))+f' wins {r["wins"]} pivotal {r["pivots"]}'
        assert expected in src,expected
        if bridge=='來了' and (a==c or '~' in (a,c)):
            name='forced_'+names[cues.index(a)]+'_'+names[cues.index(c)]
            win={x for x in balanced if D[name][x]['page'][5]==x};assert int(r['wins'])==len(win)
            expected=f'FORCED {bridge} A {a} C {c} Y {frac(len(Y[name]),len(V))} balanced_Y {frac(len(Y[name]&balanced),len(balanced))} balanced_nextX {len(win)} of_these_Y {len(win&Y[name])}'
            assert expected in src,expected;log(expected)

# Literal preregistered decisions.
gap=(len(U)-fmean([len(Y['wind']),len(Y['wine'])]))*100/count
excess=cost['target']-max(cost['left'],cost['right']); checks=[gap>=10,cost['target']>=60 and excess>=30,len(never)>=1 and len(no_a)*3>=len(U) and cost['off_tilde']>=30,all(tests)]
log('TEST A mean lexical contrast %.2f pp vs 10'%gap,'B cost',cost['target'],'vs 60 excess',excess,'vs 30; C never',len(never),'vs 1 no prior pivotal',f'{len(no_a)}/{len(U)}','vs 1/3 non-~ cost',cost['off_tilde'],'vs 30')
assert f'gap_pp {gap:.2f} bar 10 pp pass {checks[0]}' in trace('TEST A ')
assert f'net cost {cost["target"]} excess over worse control {excess} bars 60 and 30 pass {checks[1]}' in trace('TEST B ')
assert f'~ {frac(len(never),len(O))} first X pivotal without earlier generated ~ {frac(len(no_a),len(U))} non-~ cut net cost {cost["off_tilde"]} bars 1 case, 1/3 and 30 pass {checks[2]}' in trace('TEST C ')
score=sum(checks); verdict='REFUTED' if not score else ('SUPPORTED' if score==4 else 'PARTIALLY SUPPORTED')
resulttext=f'D137 registered verdict {verdict} {score}/{len(checks)} '+' '.join(f'{letter}={status}' for letter,status in zip('ABCD',checks))
assert resulttext in src;log(resulttext)

# An occurrence-specific crosswalk; tuples require *all* cited lines, not just one.
mapping={2:[1],4:[1],8:[276],10:[118],20:[274,274,38,38],26:[9],27:[10,86],28:[40,88],29:[48,90],30:[56,92],31:[64,94],32:[72,96],34:[85,85],36:[14,14,14],38:[118,101,99,103,104,104,118,118,118,118,37,37],40:[113,285,111,(235,239),232,236],42:[15,15,119,121,115,116],44:[119,119,283,108,119,106],46:[287,291,283,291,(292,293)],48:[306]*5,50:[(175,224),(175,224),175,224,(175,224),241,253,255,243]}
num=re.compile(r'\d+(?:\.\d+)?(?:/\d+)?'); combined=0
for fn,anchors in [('brief.md',mapping),('index_line.txt',{1:[1,276,10,86,119,287,291]}),('followups.json',{1:[1,291,291]})]:
    text=file(fn);n=0
    for j,s in enumerate(text.splitlines(),1):
        values=num.findall(s)
        if not values:continue
        context=anchors[j]; receipts=[]
        for val,ref in zip(values,context,strict=True):
            hits=ref if isinstance(ref,tuple) else (ref,)
            for i in hits:
                tokens=num.findall(line(i))
                assert val in tokens or any(v.startswith(val+'/') for v in tokens),(fn,j,val,i)
            receipts.append(val+'@'+','.join(map(str,hits)));n+=1
        log('LEDGER',fn+':'+str(j),*receipts)
    assert len(num.findall(text))==n;log('CITED numeric occurrences',fn,f'{n}/{n}');combined+=n
assert file('brief.md').startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D137')
assert re.findall(r'^## (.*)$',file('brief.md'),re.M)==['Verified','What it means','Open questions'] and len(file('index_line.txt').splitlines())==1
fup=json.loads(file('followups.json'));assert len(fup)<=2 and all(r.keys()=={'title','goal'} and r['title'] and r['goal'] for r in fup)
log('Citations total',combined,'followups',len(fup),'headers PASS')
for n in ['PREREG.md','analyze.py','output.txt','paths.jsonl','EXPLORATORY.md','routes.py','brief.md']:
    log('source mtime',n,datetime.datetime.fromtimestamp((run/n).stat().st_mtime).astimezone().isoformat())
assert (run/'PREREG.md').stat().st_mtime<(run/'analyze.py').stat().st_mtime<(run/'output.txt').stat().st_mtime<(run/'brief.md').stat().st_mtime
log('GATE source replay:',line(275))
log('Normalized margin from certify.py uses the actual edited softmax; source verifier instead subtracts the deleted path without rescaling. Common positive denominators cannot alter greedy rank.')
log('CONTROL: a full finite census, not independent sampled trials. Neither neighbor meets the target-loss bar despite changed pages; lexical prompts are not representative of every possible prefix.')
log('CONTROL: the non-~ net cost is not the count of direct pivots. The relay estimate selects intact survivors with pivotal direct returns. It is not a sampled-writing rate.')
log('CONTROL: the diagonal-minus-rest test is on raw mass, not conditional copy share or survival. Both positive directions pass, neither size does. No change to A-D from exploratory analyses.')
log('All source hashes unchanged across audit. RECONSTRUCTION AND RECEIPT CHECKS PASS')
result.write_text(primary+boundary+buf.getvalue());print(buf.getvalue().split(resulttext)[-1])
