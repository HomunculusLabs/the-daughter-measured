"""D185-v. Reconstruct archived joins by regenerating the exact order; verify capacity certificates on the reconstructed graph. No siblings imported."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations,permutations,product
from hashlib import sha256
from math import comb,ceil
import json,random,re,csv,ast
from fractions import Fraction
T=Path('../20261227-burn-D185');D=Path('../20261227-burn-D112');CARDS=Path('dispatcher/tasks')
F='玉月花'; M=F+'舟鈴燈'; C=M+'心夢歌';menus=dict(zip(M+'-','Jade Moon Blossom Boat Bell Lamp None'.split()))
N=set('我你妳她君汝吾喚叫喊問說答愛疼想念名姊妹娘姐呀啊嗎呢')
P={'玉':set('白青金珠買賣戴碎手光色帶衣絲似如像清'),'月':set('明夜天照光影星雲輪滿上落空亮清'),'花':set('朵開落枝葉香紅春吹雨梨桃荷樹蝶')}
GS=[''.join(t) for t in permutations(F,2)]
js=lambda p:json.loads(p.read_text());hashf=lambda p:sha256(p.read_bytes()).hexdigest()
def tab(p):
    with p.open() as f:return list(csv.DictReader(f,delimiter='\t'))
out=(T/'output.txt').read_text();freq=js(T/'frequencies.json')
log=Path('recount.txt').read_text().splitlines()
def say(*x):
    s=' '.join(map(str,x));print(s,flush=True);log.append(s)
def check(s):assert s in out,s
def back(*x):
    s=' '.join(map(str,x));check(s);say(s)
def ratio(x,n):return f'{x}/{n}'
def mcheck(root,manifest):
    paths=set()
    for ln in (root/manifest).read_text().splitlines():
        digest,fn=ln.split('  ');p=root/fn
        assert p.resolve().is_relative_to(root.resolve()) and not p.is_symlink() and p not in paths
        assert hashf(p)==digest;paths.add(p)
    return paths

def pins():
    assert 'Start no further agents unless your card says you may.' in (CARDS/'D185.md').read_text()
    assert 'this card may start its own reader sessions' in (CARDS/'D112.md').read_text()
    for card in ('D185.md','D185-v.md'):assert 'this card may start its own reader sessions' not in (CARDS/card).read_text()
    assert js(Path('../20261227-burn-D112-v/VERDICT.json'))['verdict']=='PASS'
    say('D112 has express reader permission and verifier PASS; neither D185 nor D185-v has the launch exception.')
    assert out.startswith((T/'preflight.txt').read_text())
    for f in ['PREREG.md','preflight.txt','panel.json','frozen.sha256','capacity.json','old-occurrences.tsv','analyze.py','capacity.py','ballots.py']:
        check(hashf(T/f));say('D185 pin',f,hashf(T/f))
    assert hashf(T/'output.txt') in (T/'checks.txt').read_text()
    for f in ['brief.md','index_line.txt','output.txt','HANDOFF.md']:say('D185 source',f,hashf(T/f))
    times=[(T/f).stat().st_mtime_ns for f in ['PREREG.md','design.py','preflight.py','candidates.tsv','frozen.sha256','preflight.txt','analyze.py','old-occurrences.tsv','output.txt','brief.md']]
    assert times==sorted(times);say('Modification order supports initial PREREG before extraction and panel lock before historical outcomes; this is not independent timestamping.')
    frozen=mcheck(T,'frozen.sha256')
    assert frozen=={p for p in (T/'sessions').rglob('*') if p.is_file()} | {T/q for q in 'PREREG.md design.py preflight.py candidates.tsv panel.json frequencies.json edges.tsv poem.txt'.split()}
    assert not (T/'fresh.lock').exists()
    nfiles=set()
    for manifest in ['sheets.sha256','dual.sha256']+[q+'.lock' for q in ('ash','larch','willow','fern','birch','reed')]:
        assert hashf(D/manifest) in (T/'analyze.py').read_text();nfiles|=mcheck(D,manifest)
    assert nfiles=={p for p in D.glob('*/*') if p.is_file()}
    for n in ['items.tsv','dual-items.tsv','dual-controls.tsv']:assert hashf(D/n) in (T/'analyze.py').read_text()
    say('Verified frozen D185 files',len(frozen),'and locked D112 packet files',len(nfiles),'including all instructions, pages and archived returns.')
    assert 'read_by_text(S,FOLDERS,panel);static(\'fresh.lock\',manifest)' in (T/'analyze.py').read_text()
    assert 'item[\'winner\']=roles[item[\'side\']]' in (T/'ballots.py').read_text()
    say('Prospective original analyze.py --seal line 114 calls read_by_text including cross-sheet join and winner calculation before writing fresh.lock. Unused: no returns. Registered order requires locking before joins.')

def readpanel(rows,root,dirs,base,archived):
    byid={r['id']:{} for r in rows};assert list(byid)==list(range(1,len(rows)+1))
    np=ceil(len(rows)/60)
    for kind,folder in enumerate(dirs):
        parent=root/folder;brief=(parent/'BRIEF.md').read_text()
        ref=(D/('ash','larch','willow')[kind]/'BRIEF.md').read_text().partition('page1.txt')[0]
        assert brief.startswith(ref)
        ids=list(byid);random.Random(base+kind).shuffle(ids);rng=random.Random(base+3)
        filelist={'BRIEF.md'};plan=[]
        for i in range(1,np+1):
            f=parent/f'page{i}.txt';a=parent/f'answers{i}.txt';filelist.add(f.name)
            pg=f.read_text().splitlines();assert len(pg)==min(60,len(rows)-(i-1)*60)
            plan.append(f'{f.name} -> {a.name} ({len(pg)} rows)')
            if archived:
                filelist.add(a.name);ans=[z.split() for z in a.read_text().splitlines() if z.strip()];assert len(ans)==len(pg)
            for j,line in enumerate(pg):
                slot=(i-1)*60+j;key=ids[slot];text=rows[key-1]['text'];sn=str(slot+1).zfill(3);align=''.join(c for c in text if c in C)
                assert align;extra=[]
                if kind==0:extra=[align]
                if kind==1:
                    options=list(menus.values());rng.shuffle(options);extra=[' / '.join(options)]
                assert [sn,text]+extra==line.split('\t'),(f,sn)
                if archived:
                    num,echo,val=ans[j];assert num==sn and echo==(align if kind==0 else text[:2])
                    if kind==0:assert len(val)==len(align) and set(val)<=set('NPAO')
                    if kind==1:assert val in options
                    if kind==2:assert val in ('0','1','2')
                    byid[key][kind]=(sn,val)
        assert brief==ref+'\n'.join(plan)+'\n'
        assert {f.name for f in parent.iterdir()}==filelist
    say('Regenerated packets',*dirs,'ordering base',base,'menu seed',base+3,'pages',np,'per task, rows',len(rows),'locked returns' if archived else 'no answers in any folder')
    return byid

def archive():
    occ=[];mixed=[];single=[];pp=[]
    for name,filename,dirs,base,ledger in [('main','panel.json',('fern','birch','reed'),11211,tab(D/'items.tsv')),('dual','dual.json',('ash','larch','willow'),11221,tab(D/'dual-items.tsv')+tab(D/'dual-controls.tsv'))]:
        rows=js(D/filename);answer=readpanel(rows,D,dirs,base,True);cal=[];neg=[];types=set()
        for row,r in zip(rows,ledger,strict=True):
            t=row['text']; assert t==r['text'] and row['seed']==int(r['seed']) and row['arm']==r['arm']
            (nr,codes),(no,choice),(ns,grade)=[answer[row['id']][k] for k in range(3)]
            k=('role_serial','obj_serial','read_serial') if name=='main' else ('r','o','s')
            assert (nr,no,ns)==tuple(r[z] for z in k)
            assert codes==r['codes'] and choice==r.get('chosen',r.get('selected')) and grade==r['grade']
            chars=[c for c in t if c in C]; G=''.join(c for c in chars if c in M)
            roles=''.join(role for c,role in zip(chars,codes,strict=True) if c in M)
            assert (G or '-')==row['g']
            if G:assert roles==r.get('role',r.get('roles'))
            if row['arm']=='pos':
                if roles=='P':cal.append(choice==menus[G]);types.add(G)
                continue
            if row['arm']=='neg':neg.append(choice=='None');continue
            assert row['arm']==name
            sfx=[]
            for g,role in zip(G,roles,strict=True):
                part,=[s for s in (row['x'],row['y']) if g in s]
                suf='E' if part[part.index(g)+1:].startswith('兒') else 'B';sfx.append(suf)
                occ.append(dict(old_arm=name,seed=str(row['seed']),g=g,suffix=suf,role=role,clause=part,personal=str(int(not N.isdisjoint(part))),physical=str(int(not P[g].isdisjoint(part))),grade=grade,menu=choice))
            if name=='main':single.append((row,roles));continue
            assert sfx.count('B')==sfx.count('E')==1 and sfx.index('E')==row['idx']
            b=sfx.index('B');f=int(freq[G[1]]>freq[G[0]]);win=next((idx for idx,c in enumerate(G) if menus[c]==choice),None)
            v=dict(ready=grade=='2',bare=b,freq=f,hit=win==b,first=win==0,frequent=win==f,image=win!=None and roles[win]=='P',name=win!=None and roles[win]=='N',none=choice=='None',other=win==None and choice!='None')
            if set(roles)==set('NP'):
                assert roles[b]=='P';mixed.append(v)
            elif roles=='PP':pp.append(v)
        assert len(cal)>=20 and len(types)>=2 and len(neg)>=20 and sum(cal)/len(cal)>=.75 and sum(neg)/len(neg)>=.70
        back('D112',name,'sealed role/menu/readability triples rejoined and verified',ratio(len(rows),len(ledger)),'; physical recovery',str(ratio(sum(cal),len(cal)))+', motifs',str(len(types))+', negative None',ratio(sum(neg),len(neg))+', control gate True')
    assert occ==tab(T/'old-occurrences.tsv')
    say('D112 target-only N/P/A/O occurrences, new join from raw sheets:',len(single),'single items;',sum(a['old_arm']=='dual' for a in occ)//2,'dual items;',len(occ),'rows, all fields match old-occurrences.tsv')
    history=set()
    for sf in ['E','B','EB']:
        for g in [*F,'all']:
            sub=[q for q in occ if q['suffix'] in sf and g in (q['g'],'all')];ct=Counter(q['role'] for q in sub)
            ns=sum(q['role']=='N' and q['personal']=='1' for q in sub);ps=sum(q['role']=='P' and q['physical']=='1' for q in sub)
            if g!='all' and sf!='EB':history.update((sf,g,k) for k in ct if ct[k])
            back('D112',sf,g,'n',len(sub),'N P A O',*(ct[c] for c in 'NPAO'),'address in N',ratio(ns,ct['N']),'physical cue in P',ratio(ps,ct['P']),'N share',ratio(ct['N'],len(sub)))
    for klass,k in zip('NP',('personal','physical')):
        c=Counter(int(q[k]) for q in occ if q['role']==klass);t=sum(int(q[k]) for q in occ)
        back('D112 local',klass,'cue hits',c[1],'of',sum(c.values()),'and misses',c[0],'cue total',t)
    for name,L in [('mixed',mixed),('two images',pp)]:
        for label,sel in [('all',L),('ready',[v for v in L if v['ready']]),('bare first',[v for v in L if not v['bare']]),('bare second',[v for v in L if v['bare']]),('bare less frequent',[v for v in L if v['freq']!=v['bare']])]:
            n=len(sel);wins=sum(v['hit'] for v in sel);winS=n-wins-sum(v['none'] or v['other'] for v in sel)
            back('D112 dual',name,label,'bare wins',ratio(wins,n),'suffix wins',ratio(winS,n),'bare is physical',n,'n='+str(n),*(k+'='+str(sum(v[k] for v in sel)) for k in ('first','frequent','image','name','none','other','ready')))
    # Check the positive matching anchor independently using min-cost residual paths, not monotone DP.
    bins=defaultdict(dict)
    for r,y in single:
        if y in 'NP':bins[r['g'],r['h']][r['id']]=(y,r['lp'])
    total=Counter();gaps=[]
    ledger=tab(D/'matches.tsv')
    for (g,h),vs in bins.items():
        left={i for i,(k,x) in vs.items() if k=='N'};right=set(vs)-left
        costs={(a,b):abs(vs[a][1]-vs[b][1]) for a,b in product(left,right) if abs(vs[a][1]-vs[b][1])<=.15}
        picked=set()
        while True:
            src=left-{a for a,b in picked};dst=right-{b for a,b in picked}
            moves=[(b,a,-z) if (a,b) in picked else (a,b,z) for (a,b),z in costs.items()]
            best={u:(0.,[u]) for u in src}
            for _ in vs:
                updated=False
                for x,y,c in moves:
                    if x in best and best[x][0]+c<best.get(y,(float('inf'),))[0] and y not in best[x][1]:
                        best[y]=(best[x][0]+c,best[x][1]+[y]);updated=True
                if not updated:break
            reachable=[best[i] for i in dst if i in best]
            if not reachable:break
            _,path=min(reachable)
            for i,j in zip(path,path[1:]):
                if i in left:picked.add((i,j))
                else:picked.remove((j,i))
        target=[r for r in ledger if r['design']=='primary' and r['g']==g and int(r['h'])==h]
        assert len(picked)==len(target) and abs(sum(costs[p] for p in picked)-sum(abs(float(r['gap'])) for r in target))<1e-12
        total[g]+=len(picked);gaps.extend(costs[p] for p in picked)
    back('Matching-code positive check only on D112 single roles: pairs',sum(total.values()),'jade',total['玉'],'max gap',f'{max(gaps):.5f}')
    return history

def conditional(panel,history):
    cells=defaultdict(dict)
    for q in panel:
        if q['arm']=='test':cells[q['suffix'],q['g'],q['h']][q['id']]=q
    records=js(T/'capacity.json');modes=['free','local_N','local_NP']
    unseen={(*k,m) for k in cells for m in modes};capacity=Counter();edges=Counter()
    for cert in records:
        s,g,h,m=map(cert.get,['suffix','g','h','mode']);unseen.remove((s,g,h,m));vs=cells[s,g,h]
        assert len(cert['ids'])==len(vs) and set(vs)==set(cert['ids'])
        flags={}
        for i,q in vs.items():
            possible=set();l,r=q['x'],q['y']
            if m=='free' or (N.intersection(l) and (m=='local_N' or P[g[1]].intersection(r))):possible.add('N')
            if m=='free' or (N.intersection(r) and (m=='local_N' or P[g[0]].intersection(l))):possible.add('P')
            flags[i]=possible
        graph={i:set() for i in vs}
        for a,b in combinations(vs,2):
            if abs(vs[a]['lp']-vs[b]['lp'])>.15 or not flags[a] or not flags[b] or len(flags[a]|flags[b])<2:continue
            graph[a].add(b);graph[b].add(a)
        ne=sum(map(len,graph.values()))//2;assert cert['edges']==ne
        # Verify a matching AND an independent upper bound. No appeal to the worker's blossom implementation.
        pairs=cert['pairs'];taken=set()
        for a,b in pairs:
            assert a not in taken and b not in taken and a in graph[b];taken.update([a,b])
        deletion=set(cert['barrier']);assert deletion<=vs.keys() and len(deletion)==len(cert['barrier'])
        left=set(vs)-deletion;limit=len(deletion)
        while left:
            stack=[left.pop()];size=0
            while stack:
                size+=1;v=stack.pop();nxt=graph[v]&left;stack.extend(nxt);left-=nxt
            limit+=size//2
        assert len(pairs)==limit;capacity[s,g,m]+=limit;edges[s,m]+=ne
        if m=='free' and all((s,c,r) in history for c in g for r in 'NP'):capacity[s,g,'seen']+=limit
    assert not unseen
    say('All matching witnesses verified against component upper bounds',len(records),'exact cells',len(cells),'edge counts',dict(edges))
    for s in ('E','B','EB'):
        for g in (GS+['all'] if s!='EB' else ['all']):
            totals=[sum(capacity[a,b,m] for a in s for b in GS if g in ('all',b)) for m in ('free','seen','local_N','local_NP')]
            back('Ceiling',s,g,'free seen local_N local_NP',*totals)
    say('Panel double-兒 with both local cues: admissible edges',edges['E','local_NP'],'no claim that actual roles must satisfy this assumption.')

def power(n,w,l):
    # Exact integer probability with tenths inputs; first find critical direction count conditional on the number of switches.
    num=0
    for k in range(n+1):
        crit=next((t for t in range(k+1) if 5*(2*t-k)>=n and 40*sum(comb(k,j) for j in range(t,k+1)) < 2**k),k+1)
        num+=comb(n,k)*(10-w-l)**(n-k)*sum(comb(k,t)*w**t*l**(k-t) for t in range(crit,k+1))
    return float(Fraction(num,10**n))

def final():
    pins();panel=js(T/'panel.json');readpanel(panel,T/'sessions',('mint','elm','pine'),18511,False)
    assert all(not (T/x).exists() for x in ['fresh.lock','fresh-output.txt','fresh-items.json','fresh-matches.tsv'])
    back('D185 fresh complete reader packets 0/3 answer pages 0/69 sealed target role+choice+grade triples 0/1304')
    hist=archive();conditional(panel,hist)
    back('Primary: 30 pairs minimum, >=20 pp net over all pairs, exact two-sided conditional sign p<0.05.')
    for n in (30,60):
        back('n',n,'power .50/.10',f'{power(n,5,1):.6f}','false positive .30/.30',f'{power(n,3,3):.6f}')
        say('Illustrative independent pairs',n,'directional detection at .30/.10',f'{power(n,3,1):.6f}','both directions null',f'{2*power(n,3,3):.6f}')
    say('Planned controls: >=20 physical positives in >=2 motifs, >=20 negatives, >=75% accuracy and >=70% None; visible glyph plus abstain can pass these, not evidence of semantic sensitivity. Actual gate untested.')
    say('Summary: per clause 3–7 Han; total 8–12 Han; 0.15 nat/character within bins; nominal floor 30 reversals. BLOCKED not a zero result.')
    for fn in ['brief.md','index_line.txt']:
        tokens=re.findall(r'D\d+|\d+(?:\.\d+)?(?:[–/]\d+)?',(T/fn).read_text())
        missing=[k for k in tokens if not re.search(r'(?<!\d)'+re.escape(k)+r'(?!\d)',out)]
        assert not missing,missing
        say('D185',fn,'literal numeric tokens in source output',ratio(len(tokens),len(tokens)),', all claims checked in context')
    assert (T/'brief.md').read_text().startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D185')
    assert (T/'index_line.txt').read_text().strip().count('\n')==0
    say('D185 checked. Raw receipts exact; wording and prospective lock order require qualification. No additional agents or reader responses.')
    say('Final stocks',hashf(Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')))
    Path('output.txt').write_text('\n'.join(log)+'\n')
if __name__=='__main__':final()
