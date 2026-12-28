"""Read-only D112-v verification from raw answer pages. No D112 imports. Run after source.py via dpy."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean,median
from math import comb, fsum, expm1, log as ln
from random import Random
from datetime import datetime
import hashlib, csv, json, re
R=Path('../20261227-burn-D112')
text=lambda f:(R/f).read_text()
sha=lambda f:hashlib.sha256((R/f).read_bytes()).hexdigest()
def tsv(f):
    with (R/f).open() as stream:return list(csv.DictReader(stream,delimiter='\t'))
orig=text('output.txt'); pre=text('primary.txt'); supplement=text('supplement.txt')
trace=[]
def log(*xs):
    line=' '.join(map(str,xs));trace.append(line);print(line,flush=True)
def check(*strings,doc=orig):
    for item in strings:assert item in doc,item
assert pre+'\n'+supplement==orig and pre.startswith(text('prep.txt')) and text('dual-prep.txt') in supplement
log('D112-v raw sheet and statistics audit, no imports from D112. D112 original hashes')
for f in ('PREREG.md','ADDENDUM.md','panel.json','dual.json','prep.py','duals.py','sheets.py','seal.py','analyze.py','contrasts.py','primary.txt','supplement.py','items.tsv','dual-items.tsv','dual-controls.tsv','matches.tsv','dual-matches.tsv','poem.txt'):
    check(sha(f));log(f,sha(f))
check(sha('primary.txt'),sha('matches.tsv'),doc=text('ADDENDUM.md'))
for f in ('brief.md','index_line.txt','output.txt','followups.json'):log(f,sha(f))
assert text('brief.md').startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
assert re.findall('^## (.+)$',text('brief.md'),re.M)==['Verified','What it means','Open questions'] and len(text('index_line.txt').splitlines())==1
follow=json.loads(text('followups.json'));assert len(follow)<=2 and all(set(a)=={'title','goal'} and all(map(bool,a.values())) for a in follow)
log('Followups schema/count',len(follow),[v['title'] for v in follow])
for f in ['brief.md','index_line.txt','followups.json']:
    nums=re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?%?',text(f));check(*nums)
    log(f,'number-token greps',f'{len(nums)}/{len(nums)}',' '.join(nums))
    for q in re.findall('「(.*?)」',text(f)):check(q)
roles=['fern','birch','reed'];diag=['ash','larch','willow']
listed=set(); manifest=['sheets.sha256','dual.sha256']+[u+'.lock' for u in roles+diag]
mtime=lambda f:(R/f).stat().st_mtime_ns
for f in manifest:
    check(sha(f))
    for row in text(f).splitlines():
        h,p=row.split();assert p not in listed and p.split('/')[0] in roles+diag and '..' not in p and not (R/p).is_symlink();listed.add(p)
        assert sha(p)==h and mtime(p)<=mtime(f)
assert listed=={str(p.relative_to(R)) for u in roles+diag for p in (R/u).iterdir()}
log('Manifest digests and complete reader folder inventories:',len(manifest),'seals',len(listed),'files checked')
for stage in (['PREREG.md','prep.py','panel.json','sheets.sha256',['fern.lock','birch.lock'],'reed.lock','matches.tsv','ADDENDUM.md','primary.txt','dual.json','dual.sha256',['ash.lock','larch.lock'],'willow.lock','dual-items.tsv','output.txt','brief.md'],):
    stamp=0
    for event in stage:
        names=[event] if isinstance(event,str) else event
        assert min(map(mtime,names))>stamp;stamp=max(map(mtime,names));log(datetime.fromtimestamp(stamp/1e9).astimezone().isoformat(),*names)
log('ADDENDUM pins primary SHA before primary.txt copy; output.txt was later concatenated, not a second primary decision.')
objects=dict(zip('玉月花舟鈴燈-','Jade Moon Blossom Boat Bell Lamp None'.split()));motifs=set(objects)-{'-'}
base=json.loads(text('panel.json'));dual=json.loads(text('dual.json'))
for u,v in zip(roles,diag):assert text(u+'/BRIEF.md').split('page1.txt')[0]==text(v+'/BRIEF.md').split('page1.txt')[0]

def readpanel(samples,names,start,manifest):
    # Verify page contents, order by seed, response alignment. Join by actual inscription, not ID.
    ans=defaultdict(dict); orderhist=Counter();locations=Counter()
    for task,name in enumerate(names):
        order=[a['text'] for a in samples];Random(start+task).shuffle(order);mrng=Random(start+3)
        assert len(order)==len(set(order));ns=0
        for page in range(1,1+(len(order)+59)//60):
            fn=f'{name}/page{page}.txt';a=f'{name}/answers{page}.txt'
            assert mtime(manifest)<mtime(a)<mtime(name+'.lock')
            questions=text(fn).splitlines();answers=text(a).splitlines()
            assert len(questions)==len(answers)==min(len(order)-ns,60)
            for q,u in zip(questions,answers):
                ident,t,*tail=q.split('\t');serial,align,response=u.split();assert t==order[ns]
                ns+=1;assert serial==ident==f'{ns:03d}' and task not in ans[t]
                if task==0:
                    focus=''.join(z for z in t if z in motifs or z in '歌心夢')
                    assert tail==[focus] and focus==align and len(focus)==len(response)>0 and set(response)<=set('NPAO')
                else:
                    assert align==t[:2]
                    if task==1:
                        menu=list(objects.values());mrng.shuffle(menu);assert tail==[' / '.join(menu)] and response in menu
                        orderhist[tuple(menu)]+=1;locations[menu.index(response)+1]+=1;ans[t]['location']=menu.index(response)+1
                    else:assert tail==[] and response in ('0','1','2')
                ans[t][task]=(serial,align,response)
        log(name,ns,'raw rows verified','shuffle seed',start+task)
    log('menu seed',start+3,'distinct orders',len(orderhist),'observed choice positions',sorted(locations.items()))
    if names==roles:check(f'unique menu orders {len(orderhist)} positions of selector incl negative None {sorted(locations.items())}')
    assert len(ans)==len(samples)
    return ans

def same_fields(a,b):
    assert set(a)==set(b),(set(a)^set(b))
    for k,v in a.items():assert str(v)==b[k],(k,v,b[k])

def reconstruct(samples,group,start,lock,tables):
    ans=readpanel(samples,group,start,lock);out=[]
    assert len(samples)==len(tables)
    for meta,table in zip(samples,tables,strict=True):
        t=meta['text'];row=ans[t]
        (r,focus,codes),(o,_,choice),(s,_,grade)=[row[i] for i in range(3)]
        g=''.join(z for z in t if z in motifs) or '-';assert meta['g']==g
        labels=''.join(f for c,f in zip(focus,codes) if c in motifs)
        sf=int(g+'兒' in t);isready=int(grade=='2');hit=int(choice==objects.get(g))
        if group==roles:
            expected=dict(meta,role_serial=r,obj_serial=o,read_serial=s,role_string=focus,codes=codes,role=labels or '-',suffix=sf,chosen=choice,target=objects[g],position=row['location'],hit=hit,none=int(choice=='None'),other=int(not hit and choice!='None'),grade=grade,ready=isready,sense=int(grade!='0'))
            same_fields(expected,table);out.append(expected)
        else:
            expected={k:meta[k] for k in ('id','seed','start','end','text','arm')}
            expected.update(glyph=g,roles=labels,selected=choice,grade=grade,ready=isready,r=r,o=o,s=s,align=focus,codes=codes)
            if len(g)==2:
                assert t.count('兒')==1 and g[0]!=g[1]
                j=g.index(t[t.index('兒')-1]);assert j==meta['idx']
                chosen=next((i for i,c in enumerate(g) if objects[c]==choice),None)
                winner=labels[chosen] if chosen is not None else 'none' if choice=='None' else 'other'
                expected.update(lp=meta['lp'],h=meta['h'],suffix_pos=j+1,srole=labels[j],brole=labels[1-j],suffix_hit=int(j==chosen),bare_hit=int(1-j==chosen),first=int(chosen==0),winner=winner)
            else:expected.update(hit=hit)
            same_fields(expected,table);out.append(dict(expected,role=labels,g=g))
    return out
A=reconstruct(base,roles,11211,'sheets.sha256',tsv('items.tsv'))
B=reconstruct(dual,diag,11221,'dual.sha256',tsv('dual-items.tsv')+tsv('dual-controls.tsv'))
assert {a['text'] for a in A if a['arm']!='main'}=={a['text'] for a in B if a['arm']!='dual'}
log('All columns of both item and control ledgers matched, including fresh controls re-judged, not copied.')

def rate(a,b):return f'{a}/{b}'
def prop(rows,k):return rate(sum(v[k] for v in rows),len(rows))
def controls(panel,label):
    pos=[v for v in panel if v['arm']=='pos'];neg=[v for v in panel if v['arm']=='neg'];literal=[v for v in pos if v['role']=='P']
    motifs=len({v['g'] for v in literal});log(label,'positive',prop(pos,'hit'),'P-confirmed',len(literal),'P hits',prop(literal,'hit'),'motifs',motifs,'unrelated -> None',prop(neg,'hit'))
    log('positive role cross-tab',sorted(Counter((v['g'],v['role']) for v in pos).items()))
    check('P-confirmed hits '+prop(literal,'hit') if label=='primary' else 'physical hits '+prop(literal,'hit'),'no-match '+prop(neg,'hit'))
    return len(literal)>=20 and motifs>=2 and len(neg)>=20 and mean(v['hit'] for v in literal)>=.75 and mean(v['hit'] for v in neg)>=.70
ok=controls(A,'primary');assert ok and controls(B,'diagnostic')
spelling=sum(next((objects[z] for z in a['text'] if z in motifs),'None')==a['chosen'] for a in A)
log('glyph-only matches all object choices',rate(spelling,len(A)));assert spelling==len(A);check('including controls '+rate(spelling,len(A)))
M=[v for v in A if v['arm']=='main'];V=[v for v in B if v['arm']=='dual'];byid={a['id']:a for a in M};dualids={a['id']:a for a in V}
for g in ['ALL','玉','月','花']:
    rows=[a for a in M if g=='ALL' or a['g']==g];count=Counter(a['role'] for a in rows);n=len(rows)
    tab=' '.join(str(count[c]) for c in 'NPAO');line=f'coverage {g} n {n} N P A O {tab} ambiguous {count["A"]}/{n} ({100*count["A"]/n:.1f}%)';check(line)
    fmt='strict '+prop(rows,'strict');log(line,fmt,'grades',sorted(Counter(a['grade'] for a in rows).items()));check(fmt)
    for flag,name in [(1,'X兒'),(0,'bare')]:
        cut=[a for a in rows if a['suffix']==flag];c=Counter(a['role'] for a in cut)
        seq=' '.join(str(c[k]) for k in 'NPAO');line=f'{g} {name} n {len(cut)} N P A O {seq}'
        log(line,'hit',prop(cut,'hit'));check(line)
    for role in 'NPA':
        cut=[a for a in rows if a['role']==role];log(g,role,'hit',prop(cut,'hit'),'ready',prop(cut,'ready'));check(f'{g} {role} hit {prop(cut,"hit")}')

# Rectangular minimum-cost assignment via residual shortest augmenting paths, not ordered DP.
# Use exact integer-scaled binary costs. Optionally disallow one edge to detect ties.
def optimize(d,ban=None):
    left={a for a,b in d};right={b for a,b in d};assert not left&right
    edges={e:w for e,w in d.items() if e!=ban};selected=set()
    while True:
        avail=left-{a for a,b in selected};targets=right-{b for a,b in selected}
        dist={a:0 for a in avail};pred={}
        arcs=[(b,a,-w) if (a,b) in selected else (a,b,w) for (a,b),w in edges.items()]
        for _ in range(len(left)+len(right)):
            changed=False
            for a,b,w in arcs:
                if a in dist and (b not in dist or dist[a]+w<dist[b]):
                    dist[b]=dist[a]+w;pred[b]=a;changed=True
            if not changed:break
        end=min((dist[j],j) for j in targets if j in dist) if targets.intersection(dist) else None
        if end is None:break
        j=end[1]
        while j not in avail:
            i=pred[j];e=(i,j) if i in left else (j,i);selected.symmetric_difference_update([e]);j=i
    assert len({a for a,b in selected})==len(selected)==len({b for a,b in selected})
    return selected,(-len(selected),sum(edges[e] for e in selected))

def pairs(design):
    isdual=design=='dual';extra={'shape-fixed':['l','r'],'suffix-fixed':['suffix'],'dual':['suffix_pos']}.get(design,[])
    groups=defaultdict(lambda:defaultdict(list));limit=.075 if design=='tight' else .15
    for a in V if isdual else M:
        if isdual and a['brole']!='P':continue
        k=a['srole'] if isdual else a['role']
        if k in ('N','P'):groups[tuple(a[t] for t in ['g','h']+extra)][k].append(a)
    ids=dualids if isdual else byid;rows=[];cost=0;ties=0;swap=0
    order=lambda i:(ids[i]['lp'],i)
    for key,bin in sorted(groups.items()):
        d={}
        for x in bin['N']:
            for y in bin['P']:
                diff=abs(x['lp']-y['lp'])
                if diff<=limit:
                    val=diff*2**60;assert val.is_integer();d[x['id'],y['id']]=int(val)
        chosen,obj=optimize(d);cost+=obj[1]
        for e in chosen:
            other,alt=optimize(d,e)
            if alt==obj:
                ties+=1;swap+=int({i for edge in other for i in edge}!={i for edge in chosen for i in edge})
            else:assert alt>obj
        # Sort within a bin for the preregistered monotone assignment. Check no change of optimum.
        links=list(zip(sorted((i for i,j in chosen),key=order),sorted((j for i,j in chosen),key=order)))
        assert sum(d[e] for e in links)==obj[1]
        rows.extend((ids[i],ids[j]) for i,j in links)
    archived=tsv('dual-matches.tsv') if isdual else [r for r in tsv('matches.tsv') if r['design']==design]
    assert len(rows)==len(archived) and len({x['seed'] for row in rows for x in row})==2*len(rows)
    log(design,'optimal cardinality',len(rows),'min cost',f'{cost/2**60:.10f}','edges replaceable at equal cost',ties,'of which change items on re-solve',swap)
    for j,((x,y),p) in enumerate(zip(rows,archived),1):
        rec=dict(N=x['id'],P=y['id'],N_text=x['text'],P_text=y['text'],h=x['h'],gap=y['lp']-x['lp'])
        if isdual:rec.update(ordered=x['g'],position=x['suffix_pos'],N_hit=x['suffix_hit'],P_hit=y['suffix_hit'])
        else:
            rec.update(design=design,pair=j,g=x['g'])
            for tag,item in [('N',x),('P',y)]:
                for k,field in zip(['seed','ready','choice','er'],['seed','ready','chosen','suffix']):rec[tag+'_'+k]=item[field]
        same_fields(rec,p)
    return rows
plans={name:pairs(name) for name in ('primary','tight','suffix-fixed','shape-fixed','dual')}
assert len(tsv('matches.tsv'))==sum(len(v) for k,v in plans.items() if k!='dual')
clear=[a for a in M if a['role'] in ('N','P')];ret=2*len(plans['primary']);log('coverage clear, all',rate(ret,len(clear)),rate(ret,len(M)))
check('matched of N/P '+rate(ret,len(clear)),'matched overall '+rate(ret,len(M)))

# Probability of loss rule by conditioning on number of discordants then binomial directions.
def binom(n,k,p):return comb(n,k)*p**k*(1-p)**(n-k)
def exactp(a,b):return min(1,fsum(binom(a+b,k,.5) for k in range(min(a,b)+1))*2)
def powrule(n,up,down):
    terms=[]
    for d in range(n+1):
        r=up/(up+down)
        win=sum(binom(d,k,r) for k in range(d+1) if 5*(2*k-d)>=n and exactp(k,d-k)<.05)
        terms.append(binom(n,d,up+down)*win)
    return fsum(terms)
for n in sorted({30,60,len(plans['primary'])}):
    line=f'power at {n} P-only .50 N-only .10 {powrule(n,.5,.1):.5f} false positive .30/.30 {powrule(n,.3,.3):.5f}'
    if n in (30,60):check(line)
    log(line,'at .30/.10',f'{powrule(n,.30,.10):.5f}')

# Independent exact bootstrap distribution by integer convolution; compare MC using frozen RNG sequence.
def intervals(ps):
    groups=defaultdict(list);n=len(ps)
    for a,b in ps:
        assert b['hit']==a['hit']==1
        groups[a['g']].append(a['ready']-b['ready'])
    dist=Counter({0:1});draws=[];rng=Random(11227)
    for bucket in groups.values():
        c=Counter(bucket)
        for _ in bucket:
            next_dist=Counter()
            for l,m in dist.items():
                for h,q in c.items():next_dist[l+h]+=m*q
            dist=next_dist
    def limits(counts):
        def quant(i):
            acc=0
            for x in sorted(counts):
                acc+=counts[x]
                if 40*acc>=i*counts.total():return x*100/n
        return (quant(1),quant(39))
    cells=[groups[k] for k in sorted(groups)]
    for _ in range(20000):
        draws.append(sum(v[int(rng.random()*len(v))] for v in cells for _ in range(len(v))))
    return limits(Counter(draws)),limits(dist)
log('Bootstrap 20000 seeded resamples within glyph (11227); 95% nearest-rank limits; cross-check full bootstrap law.')
def contrast(group,ps):
    n=len(ps);nms,imgs=zip(*ps);score=[b['lp']-a['lp'] for a,b in ps];absd=list(map(abs,score))
    block=pre.split('--- '+group+' pairs ')[1].split('---')[0];assert block.startswith(str(n)+'\n')
    log(group,'pairs',n,'N hit',prop(nms,'hit'),'P hit',prop(imgs,'hit'),'N ready',prop(nms,'ready'),'P ready',prop(imgs,'ready'))
    check(f"P-N mean / abs mean median max {mean(score):+.5f} {mean(absd):.5f} {median(absd):.5f} {max(absd):.5f}",doc=block)
    for k,rows in [('N',nms),('P',imgs)]:
        row=f"{k} target {prop(rows,'hit')}";s=next(l for l in block.splitlines() if l.startswith(row))
        for tag,field in [('no match','none'),('other','other'),('ready','ready'),('>=1','sense'),('suffix','suffix'),('strict','strict')]:check(tag+' '+prop(rows,field),doc=s)
    log('  abs gap mean, max',f'{mean(absd):.5f}',f'{max(absd):.5f}','caliper',.075 if group=='tight' else .15)
    for key in ('hit','ready'):
        c=Counter((a[key],b[key]) for a,b in ps);both,ponly,nonly,neither=[c[k] for k in [(1,1),(0,1),(1,0),(0,0)]]
        line=f'{key} both P-only N-only neither {both} {ponly} {nonly} {neither}'
        if key=='hit':
            p=exactp(ponly,nonly);line+=f' exact p {p:g}';assert ponly==nonly==0
        check(line,doc=block);log(' ',line)
    bothready=[(a,b) for a,b in ps if a['ready'] and b['ready']]
    check(f'both-ready n {len(bothready)} hit N {len(bothready)}/{len(bothready)}',doc=block)
    ci,dist=intervals(ps);delta=(nonly-ponly)*100/n
    line=f'Recovery P-N pp +0.0 [+0.0, +0.0] ready N-P pp {delta:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}]';check(line,doc=block);log(' ',line,'exact bootstrap limits [%.1f, %.1f]'%dist)
    if group in ('POOLED','玉'):
        upper=-100*expm1(ln(.05)/n);check(f'of {n} one-sided 95% exact upper for any discordance {upper:.2f}%')
        minimum=30 if group=='POOLED' else 15
        assert n>=minimum and ok and p==1
        log(' ',group,'controls and coverage pass; loss >=20 points with p<0.05 false. Upper empirical bound 0 <20: REFUTED. Ready N >=50% and lower >-15:',2*sum(a['ready'] for a in nms)>=n and ci[0]>-15,'iid common-risk one-sided upper any discordance',f'{upper:.2f}%')
        check(group+' controls True required pairs '+str(minimum)+' loss condition False retention condition True verdict REFUTED')
ps=plans['primary'];contrast('POOLED',ps)
for g in '玉月花':contrast(g,[pair for pair in ps if pair[0]['g']==g])
for key in ['tight','suffix-fixed','shape-fixed']:contrast(key,plans[key])
for r in 'NPA':
    v=min((v for v in M if v['g']=='玉' and v['role']==r),key=lambda v:v['seed'])
    line='earliest jade 玉 %s seed %s id %s %s grade %s choice %s'%(r,v['seed'],v['id'],v['text'],v['grade'],v['chosen']);check(line);log(line)
    if r=='N':check(v['text'],doc=text('brief.md'));assert v['chosen']=='Jade' and v['ready'] and v in [a for a,b in ps]
# Blind diagnostic. Entire V has one suffix and one bare by construction; role of the suffix is empirical.
ct=Counter(v['roles'] for v in V);log('dual role counts',sorted(ct.items()));check('Dual roles by clause order '+str(sorted(ct.items())))
amb=sum('A' in v['roles'] for v in V);mixed=[v for v in V if set(v['roles'])=={'P','N'}];pp=[v for v in V if v['roles']=='PP']
log('dual ambiguity',rate(amb,len(V)),'clear N+P',rate(len(mixed),len(V)),'PP',rate(len(pp),len(V)))
check('ambiguity any '+rate(amb,len(V)),'mixed coverage '+rate(len(mixed),len(V)),'P/P '+rate(len(pp),len(V)))
for name,cut in [('ALL',V),('P/P',pp),('N/P',mixed)]:
    log('dual',name,'first',prop(cut,'first'),'suffix',prop(cut,'suffix_hit'),'bare',prop(cut,'bare_hit'),'ready',prop(cut,'ready'))
    check('first '+prop(cut,'first'),'suffix '+prop(cut,'suffix_hit'),'bare '+prop(cut,'bare_hit'),doc=next(l for l in supplement.splitlines() if l.startswith('Dual choices '+name+' ')))
assert all(v['srole']=='N' and v['brole']=='P' for v in mixed)
log('mixed has name suffixed and image bare',len(mixed),'of',len(mixed))
subsets={'ALL':mixed}
for ch in '玉月花':subsets['name='+ch]=[v for v in mixed if v['glyph'][v['roles'].index('N')]==ch]
for o in ('NP','PN'):subsets['order='+o]=[v for v in mixed if v['roles']==o]
for z in [0,1]:subsets['ready='+str(z)]=[v for v in mixed if v['ready']==z]
for k,cut in subsets.items():
    n=len(cut);wins=Counter(v['winner'] for v in cut);line='mixed '+k+' n '+str(n)+' image '+rate(wins['P'],n);check(line)
    log(line,'name',rate(wins['N'],n),'other/none',n-wins['P']-wins['N'])
log('secondary fixed spelling comparison matching ordered motifs, ending position, length, 0.15 caliper',len(plans['dual']),'pair(s)')
check('length; caliper 0.15; pairs '+str(len(plans['dual'])))
for a,b in plans['dual']:log('  ordered',a['g'],'IDs',a['id'],b['id'],'gap',f"{b['lp']-a['lp']:.5f}",'suffix hits',a['suffix_hit'],b['suffix_hit'],'ready',a['ready'],b['ready'])
for t in re.findall('「(.*?)」',text('brief.md')):
    v,=[a for a in A+V if a['text']==t];log('quote',t,'seed',v['seed'],v['role'],v.get('chosen',v.get('selected')),'grade',v['grade'])
    if v['arm']=='dual':assert v in mixed and v['ready'] and v['winner']=='P' and v['selected']=='Blossom' and v['roles']=='NP'
check('Post hoc illustration',doc=supplement)
assert sha('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
log('PASS numeric, timing-order, ledger, hash, and procedural checks. Session invocation and nonaccess are not provable by local files.')
Path('output.txt').write_text(Path('source.txt').read_text()+'\n'+'\n'.join(trace)+'\n')
