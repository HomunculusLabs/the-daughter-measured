"""Replay exact randomization; assemble data from respondent files, then check ledger."""
from origins import root, raw, receipt, j, tables, digest, arm
from collections import Counter,defaultdict
from datetime import datetime
import random, re

names=('grade','guess')

def allocations(pop,views,flags):
    k=j(root/'key.json');assert int((root/'nonce.txt').read_text())==k['nonce']
    rand=random.Random(k['nonce'])
    subs=[rand.sample(s,200) for s in pop];assert subs==k['chosen']
    allkeys=set(subs[0]+subs[1]);assert len(allkeys)==400
    receipt(f'{len(allkeys)} distinct seeds; prior overlap 0 1 view per seed per reader; each role all 4 views per seed')
    receipt('sample stock/fork changed flags '+str(sorted(Counter(''.join(map(str,flags[key])) for key in allkeys).items())))
    for a,word in enumerate(arm):
        ub=sum(views[key][2*a].count('□') for key in allkeys);pb=sum(views[key][2*a+1].count('□') for key in allkeys)
        fixed=Counter(y for key in allkeys for x,y in zip(*views[key][2*a:2*a+2]) if x!=y)
        assert ub-pb==fixed.total()
        receipt(f'{word} coverage sample U blanks {ub} P blanks {pb} signs restored {ub-pb} on {sum(flags[key][a] for key in allkeys)}/{len(allkeys)} manuscripts {sorted(fixed.items())}')
    obs={};durations=[];sessions=set();directories=set()
    locks={f:datetime.fromisoformat(j(root/f)['time']) for f in ['draw.json','grade.lock','released.json','guess.lock']}
    assert locks['grade.lock']<locks['released.json']
    for role in names:
        launch,seal=('draw.json','grade.lock') if role=='grade' else ('released.json','guess.lock')
        schedule=(root/(role+'.order')).read_text().splitlines()
        assert schedule==[p['name'] for p in k['people'][role]]==[f'b{rand.getrandbits(56):014x}' for _ in range(4)]
        sources=j(root/launch)['files'];results=j(root/seal)['files']
        # Independently generate a matrix of quartets for all readers from the nonce.
        runs=[[[] for _ in range(10)] for __ in schedule];quartets={}
        for h,sub in enumerate(subs):
            order=list(sub);rand.shuffle(order)
            for q in range(50):
                ids=order[4*q:4*q+4];quartets[h,q]=set(ids)
                rp=rand.sample(range(4),4);cp=rand.sample(range(4),4);rename=rand.sample(range(4),4)
                for who in range(4):
                    rot=cp[who];mapping=rename[rot:]+rename[:rot]
                    runs[who][q//5].extend([[v,h,q,mapping[r]] for r,v in zip(rp,ids)])
        ok=0;bad=[];reads=defaultdict(set);arms_seen=Counter();briefs=set()
        for who,(ID,blocks) in enumerate(zip(schedule,runs),1):
            folder=root/ID;prefix=root/'logs'/ID;directories.add(ID)
            rand.shuffle(blocks)
            for b in blocks:rand.shuffle(b)
            replay=[t for b in blocks for t in b]
            assert replay==k['people'][role][who-1]['book']
            assert {i for i,h,q,c in replay}==allkeys and len(replay)==400
            assert {p.name for p in folder.iterdir()}=={'BRIEF.md','answers1.txt','answers2.txt','book1.txt','book2.txt'} and not folder.is_symlink()
            assert set([ID+'/BRIEF.md',ID+'/book1.txt',ID+'/book2.txt'])<=sources.keys()
            assert set([ID+'/answers1.txt',ID+'/answers2.txt'])<=results.keys()
            briefs.add(digest(folder/'BRIEF.md'))
            if role=='guess':assert (folder/'BRIEF.md').stat().st_mtime_ns >= (root/'grade.lock').stat().st_mtime_ns
            log=prefix.with_suffix('.log').read_text();session=re.search(r'^Session: (.+)$',log,re.M).group(1)
            assert f'session_id: {session}' in log and session not in sessions;sessions.add(session)
            begin=datetime.fromisoformat(prefix.with_suffix('.start').read_text().strip());e,rc=prefix.with_suffix('.end').read_text().split();end=datetime.fromisoformat(e)
            assert locks[launch]<begin<end<locks[seal] and rc=='0';durations.append((begin,end))
            onexit={p:d for d,p in (s.split() for s in prefix.with_suffix('.sha').read_text().splitlines())}
            assert set(onexit)=={ID+'/answers1.txt',ID+'/answers2.txt'}
            for part in [1,2]:
                bn=folder/f'book{part}.txt';an=folder/f'answers{part}.txt'
                assert digest(an)==onexit[ID+'/'+an.name]
                assert begin.timestamp()<=an.stat().st_mtime<=end.timestamp() and bn.stat().st_mtime<=begin.timestamp()
                if part==2:assert an.stat().st_mtime>=(folder/'answers1.txt').stat().st_mtime
            for b in blocks:
                assert len(b)==40 and Counter((h,c) for _,h,_,c in b)=={(h,c):5 for h in range(2) for c in range(4)}
                assert len({q//5 for _,h,q,c in b})==1
            def chunks(f):return [(folder/f'{f}{p}.txt').read_text().splitlines() for p in (1,2)]
            papers,answers=chunks('book'),chunks('answers');assert all(len(p)==200 for p in papers+answers)
            cnt=Counter();n_ok=0;displayed=set()
            for ix,(stim,resp,t) in enumerate(zip(sum(papers,[]),sum(answers,[]),replay,strict=True),1):
                seed,h,q,c=t;assert max(flags[seed])==h and seed in quartets[h,q]
                shown=views[seed][c];assert stim==f'{ix:03d} {shown}' and shown not in displayed
                displayed.add(shown);idx,r,w=resp.split();assert idx==f'{ix:03d}' and r in list('012' if role=='grade' else 'SF')
                valid=int(2<=len(w)<=5 and w in shown);ok+=valid;n_ok+=valid;cnt[r]+=1
                if not valid:bad.append((role,who,ix,w))
                assert (role,seed,c) not in obs;reads[h,q,seed].add(who);arms_seen[h,q,who,c]+=1
                obs[role,seed,c]=(q,who,ix,r,w,valid)
            receipt(f'{role} {who}: {ID} IDs 400/400, exact witnesses {n_ok}/400, responses {sorted(cnt.items())}')
        assert len(briefs)==1 and len(reads)==400 and all(s=={1,2,3,4} for s in reads.values())
        assert len(arms_seen)==1600 and set(arms_seen.values())=={1}
        receipt(f'{role} total 1600/1600 exact witnesses {ok}/1600 errors {len(bad)}')
        for err in bad:assert str(err)[:-1] in raw
        print('witness mismatches',bad)
    assert len(sessions)==len(durations)==len(directories)==8
    assert directories=={f.name for f in root.iterdir() if f.is_dir() and f.name.startswith('b')}
    peak=max(sum(l<=start<r for l,r in durations) for start,end in durations);assert peak<=2
    print('Distinct logged reader sessions',len(sessions),'simultaneous peak',peak,'ordered start/end receipts and SHA locks OK')
    receipt('10 presentation blocks of 40 per reader; each block 5 per arm × display × H cell. PASS')
    print('Draw exactly replayed; condition mapping, block order and text contents checked.')
    # Compare all columns of every archived row against our reconstruction; never use those rows to score.
    ledger=tables(root,'ledger.tsv');assert len(ledger)==len(obs)//2==1600
    header='seed H stock_change fork_change arm display visible grade_q grade_reader grade_id grade grade_cue grade_ok guess_q guess_reader guess_id guess guess_cue guess_ok correct box_rule_correct'.split()
    assert list(ledger[0])==header
    for t,(seed,c) in zip(ledger,((s,i) for s in sorted(allkeys) for i in range(4)),strict=True):
        g=obs['grade',seed,c];u=obs['guess',seed,c];expected='SF'[c//2];shown=views[seed][c]
        vals=[seed,max(flags[seed]),*flags[seed],arm[c//2],'UP'[c%2],shown,*g,*u,int(expected==u[3]),int(('F' if '□' in shown else 'S')==expected)]
        assert list(t.values())==list(map(str,vals))
    print('Ledger exact across all',len(ledger),'rows and',len(header),'fields from',len(obs),'responses.')
    return obs,subs
