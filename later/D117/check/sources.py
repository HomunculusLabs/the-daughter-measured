"""D117-v: reconstruct independently using source corpora, prior sheets, draw nonce,
actual packets and ballots. The ledger and D117 key are cross-checks, not data inputs.
"""
import csv,datetime,hashlib,gzip,io,itertools as it,json,random,re
from pathlib import Path as P
from collections import Counter,defaultdict,namedtuple

ROOT=P('../20261227-burn-D117')
D=P('../20261225-xmas-D68');R=P('../20261225-burn-D68-reread');C=P('../20261225-burn-D68-reread.cut1')
Report=(ROOT/'output.txt').read_text()
Ballot=namedtuple('Ballot','slot rid task group seed arm panel block pos score cue hit')

def js(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def lines(f):return f.read_text().splitlines()
def tsv(f):return list(csv.DictReader(io.StringIO(f.read_text()),delimiter='\t'))
def tm(f):return f.stat().st_mtime_ns
def fmt(x):return x.translate(str.maketrans({'\n':'⏎',' ':'␣'}))
def dt(t):return datetime.datetime.fromisoformat(t.split()[0])
def attest(s):assert s in Report,s

def commitments():
    print('D117-v same-model source check | 2026-12-27 | verifier PREREG.md',sha(P('PREREG.md')))
    draw=js(ROOT/'draw.json');locked=js(ROOT/'locked.json');anchor=js(ROOT/'anchor.json')
    pre=(ROOT/'PREREG.md').read_bytes();initial=pre.partition(b'\n2026-12-27, before constructing packets:')[0]
    assert hashlib.sha256(initial).hexdigest().encode() in pre and sha(ROOT/'POWER.txt').encode() in pre
    assert sha(ROOT/'draw.json')==locked['draw']
    for desc,table in [('local draw',draw['files']),('source',draw['pins']),('model',anchor['inputs']),('grade',locked['marks'])]:
        assert all(sha(ROOT/path)==digest for path,digest in table.items()),desc
        print(desc,'hash pins match',len(table))
    for f in ['PREREG.md','POWER.txt','key.json','prepare.py','readers.sh','draw.json','locked.json','anchor.json','analyze.py','poem.txt','registered_output.txt','ledger.tsv']:
        attest(sha(ROOT/f))
    assert max(tm(ROOT/k) for k in draw['files'])<=tm(ROOT/'draw.json')<tm(ROOT/'locked.json')
    assert tm(ROOT/'POWER.txt')<=tm(ROOT/'PREREG.md')<tm(ROOT/'key.json')
    print('Parent PREREG.md initial portion',hashlib.sha256(initial).hexdigest(),'final',sha(ROOT/'PREREG.md'))
    print('Power receipt and dated annotation predate key; initial portion hash consistent, no independent pre-power timestamp. Draw',draw['time'],'lock',locked['time'])
    note=(ROOT/'NOTES.md').read_text(); old=(ROOT/'registered_output.txt').read_text();code=re.search(r'analyze.py sha256 (\w+)',old)[1]
    assert sha(ROOT/'registered_output.txt') in note and code in note
    assert Report.startswith(old.replace(code,sha(ROOT/'analyze.py')))
    assert tm(ROOT/'registered_output.txt')<tm(ROOT/'NOTES.md')<tm(ROOT/'output.txt')<tm(ROOT/'brief.md')
    print('Frozen output SHA',sha(ROOT/'registered_output.txt'),'unchanged prefix except program digest; exploratory section explicitly post hoc.')
    print('Parent output SHA',sha(ROOT/'output.txt'),'brief',sha(ROOT/'brief.md'),'index',sha(ROOT/'index_line.txt'))
    return draw,locked


def corpus():
    full={};armnames={'S':'stock (original weights)','F':'fork (daughter-furnished, D68)'}
    srcpins=js(R/'construction.json'); priorpins=js(C/'prep-lock.json')
    for arm,name in armnames.items():
        f=D/(name.split()[0]+'-poems.jsonl.gz');assert sha(f) in srcpins['corpus'];attest(sha(f))
        with gzip.open(f,'rt') as fp:
            for seed,row in enumerate(map(json.loads,fp),68000001):
                assert row['seed']==seed and row['label']==name
                t=row['text'];assert t[0]=='~' and len(t)==81 and not set(t)&set('⏎␣□')
                full[seed,arm]=fmt(t)
            assert seed==68040000
        print(arm,'D68 corpus verified',sha(f))
    # Use first mismatch coordinates, not the parent's slice criterion.
    eligible=[]
    for seed in range(68000001,68040001):
        i=next((i for i,(s,f) in enumerate(zip(full[seed,'S'],full[seed,'F'])) if s!=f),None)
        if i and i<=40: eligible.append(seed)
    old=tsv(D/'sheet-key.tsv');o=lines(D/'sheet.txt');seen=[set(),set(),set()];assert len(o)==3*len(old)
    for j,r in enumerate(old):
        k=int(r['seed']);a=r['label'][0].upper();assert r['label']==armnames[a]
        assert o[3*j:3*j+3]==['#'+r['number'],full[k,a],''];seen[0].add(k)
    assert len(old)==2*len(seen[0]) and len({(r['seed'],r['label']) for r in old})==len(old)
    assert sha(R/'key.json')==srcpins['key'] and sha(R/'sheet.txt')==srcpins['sheet']
    for f in ['key.json','shield.txt','raw.txt']:assert sha(C/f)==priorpins[f]
    for j in [R,C]:
        ids=[]; rows=js(j/'key.json')['rows']; idx=1 if j==R else 2
        book=lines(j/('sheet.txt' if idx==1 else 'shield.txt')); assert len(book)==len(rows)
        if idx==2: raw=lines(C/'raw.txt')
        for n,r in enumerate(rows,1):
            seed=r['seed'];a=r['arm'][0].upper();t=full[seed,a];seen[idx].add(seed)
            assert n==r.get('id',r.get('n'))
            if idx==2:
                mask={q for q,chars in enumerate(zip(full[seed,'F'],full[seed,'S'])) if set(chars)&set('妹姊貓幸髮頭老白戲兮妳她女姐')}
                assert set(r['mask'])==mask
                if 'rawid' in r:
                    z=r['rawid'];assert raw[z-1]==f'{z:03} {t}';ids.append(z)
                else: assert r['source']=='supplement'
                t=''.join('□' if q in mask else c for q,c in enumerate(t))
            assert book[n-1]==f'{n:03} {t}'
        assert len(seen[idx])==len(book)
        if idx==2:assert sorted(ids)==list(range(1,len(raw)+1))
    used=set().union(*seen);assert used<=set(eligible)
    avail=sorted(set(eligible)-used)
    print('D68 68000001..68040000 early first mismatch by draw 40 inclusive:',len(eligible),'of',len(full)//2)
    print('Prior seed panel counts (all actual sheets including cut1 supplement rejoined)',list(map(len,seen)),'union',len(used),'eligible unused',len(avail))
    assert seen[0]==set(eligible[:120]) and seen[1]==set(eligible[:480])
    return full,avail,used,dict(early=len(eligible),available=len(avail),excluded=len(used),previous_sizes=list(map(len,seen)))


def reconstruct():
    full,avail,used,counts=corpus()
    key=js(ROOT/'key.json');r=random.Random(key['nonce'])
    seeds=r.sample(avail,336); assert not used.intersection(seeds)
    def scramble(seq):
        # Re-implement Fisher-Yates with the same random stream as the committed draw.
        a=list(seq)
        for j in reversed(range(1,len(a))):
            i=r.randrange(j+1);a[i],a[j]=a[j],a[i]
        return a
    data=[]
    for b in range(14):
        for i,arm in enumerate(scramble('FS'*12)):
            k=seeds[b*24+i]; data.append({'seed':k,'arm':arm,'text':full[k,arm],'block':b,'panel':'AB'[b>=10]})
    assert data==key['rows'] and len({x['text'] for x in data})==len(set(seeds))==336
    assert not {x['text'] for x in data}&{full[k,g] for k in used for g in 'FS'}
    print('Draw replay: unique unused seeds',len(seeds),'identical prior full readings 0; no twins. One arm per seed, A 240 B 96. All 14 blocks of 24 have 12 F and 12 S.')
    tab=tsv(D/'place-vs-read.tsv');changes=[(e['char'],e['read']) for e in js(D/'design.json')['edit']]
    assert dict(changes)=={x['character']:int(x['read']) for x in tab if x['role_in_D68']=='EDITED'}
    pool={x['character']:int(x['read']) for x in tab if x['role_in_D68']=='in line (control)' and len(x['character'])==1 and 0x4e00<=ord(x['character'])<=0x9fff}
    counts['control']=len(pool);assert counts==key['info']
    lists={};matches=[]
    for g in 'RVL':
        chosen=[];diffs=[]
        for c,freq in changes:
            order=sorted((abs(num-freq),r.random(),letter) for letter,num in pool.items())
            err,_,letter=order[0];diffs.append(err);chosen.append(letter)
            matches.append([g,c,freq,letter,pool.pop(letter)])
        lists[g]=''.join(scramble(chosen));print('Placebo',g,lists[g],'absolute count mismatches',diffs)
        attest(g+' '+lists[g]+' '+' '.join(f'{c}({n}):{d}({m})' for typ,c,n,d,m in matches if typ==g))
    lists['true']=''.join(scramble(dict(changes)));assert lists==key['lists'] and matches==key['matches']
    assert len(set(''.join(lists.values())))==64
    print('Confirmed 3 disjoint lists of 16 unedited Han controls, nearest available D68 count with random tie break. Approximate only; rare zeros lack matches.')
    ids=[];orders={}
    for i in range(8):
        ids.append('r'+format(r.getrandbits(48),'012x'))
        for task,blocks in [('A',range(10)),('B',range(10,14))][:2 if i<6 else 1]:
            orders[i,task]=[q for b in scramble(blocks) for q in scramble(range(24*b,24*b+24))]
    grp=scramble('RVLRVL');supp={}
    for g in 'RVL':
        actual,decoy=scramble(i for i,v in enumerate(grp) if v==g)
        supp[actual]='true';supp[decoy]=g
    grp+=scramble(['generic','informed'])
    assert ids==lines(ROOT/'grade.order')+lines(ROOT/'guess.order') and len(set(ids))==8
    assert len(set(map(tuple,orders.values())))==len(orders)
    for i,party in enumerate(key['people']):
        expected=dict(slot=i+1,id=ids[i],condition=grp[i],A=orders[i,'A'])
        if i<6:expected.update(list=supp[i],B=orders[i,'B'])
        assert party==expected
    assert len(key['people'])==8
    print('Every order, group, proposed list and ID recovered from nonce. Order counts: A 8, B 6; by launch slot',grp,'B',[(i+1,supp[i]) for i in range(6)])
    return data,ids,orders,grp,supp,lists


def read_all():
    draw,lock=commitments(); data,ids,orders,grp,supp,lists=reconstruct()
    lg=ROOT/'logs'; marks=[];sessions=set();transitions=[];initial={};nexts=set();allfiles=set();bad=[]
    required='agent-cli chat --oneshot --ignore-user-config -t file -m gpt-6.3-astra --provider openai-codex --reasoning high --in "$folder" -q "Read BRIEF.md and carry it out completely." < /dev/null'
    assert required in (ROOT/'readers.sh').read_text()
    for i,rid in enumerate(ids):
        directory=ROOT/rid; g=grp[i]; grader=i<6
        def log(which):return lg/(rid+'.'+which)
        sessions.add(re.search('^Session: (\\S+)',log('log').read_text(),re.M)[1])
        start,end=[dt(log(x).read_text()) for x in ('start','end')]
        assert dt(draw['time'])<start<end and log('end').read_text().split()[-1]=='0'
        transitions.extend([(start,1),(end,-1)])
        tasks={'A':'marks.txt','B':'extra.txt'} if grader else {'G':'guesses.txt'}
        expected={'BRIEF.md','poems.txt',*tasks.values()}|({'NEXT.md'} if grader else set())
        assert {x.name for x in directory.iterdir()}==expected and all(x.is_file() and not x.is_symlink() for x in directory.iterdir())
        prompt=(directory/'BRIEF.md').read_text();assert initial.setdefault(g,prompt)==prompt
        assert max(tm(directory/'BRIEF.md'),tm(directory/'poems.txt'))<=tm(log('start'))
        if grader:
            assert start<dt(log('seal').read_text())<end<dt(lock['time'])
            # Compare filesystem clocks for release and hash order; ISO times also checked separately.
            seq=[log('start'),directory/'marks.txt',log('a.sha'),log('seal'),directory/'NEXT.md',directory/'extra.txt',log('end'),log('b.sha'),ROOT/'locked.json']
            nxt=directory/'NEXT.md';assert nxt.read_bytes()==(ROOT/'waiting'/(rid+'.md')).read_bytes()
            header,content=nxt.read_text().split('\n\n'); prop=' '.join(lists[supp[i]])
            assert header.count(prop)==1;nexts.add(header.replace(prop,'[LIST]'))
        else:
            assert start>dt(lock['time'])
            seq=[ROOT/'locked.json',directory/'BRIEF.md',directory/'poems.txt',ROOT/'guess.order',log('start'),directory/'guesses.txt',log('end'),log('g.sha')]
        assert list(map(tm,seq))==sorted(map(tm,seq)),(rid,list(map(tm,seq)))
        for tag,file in tasks.items():
            path=directory/file; rel=f'{rid}/{file}';digest=sha(path)
            assert log(tag.lower()+'.sha').read_text().split()==[digest,rel];attest(f'{rel} {digest}')
            if grader: assert lock['marks'][rel]==digest;allfiles.add(rel)
            panel='B' if tag=='B' else 'A';group=supp[i] if panel=='B' else g
            book=content.splitlines() if panel=='B' else lines(directory/'poems.txt')
            actual=lines(path);assert len(book)==len(orders[i,panel])==len(actual)
            for n,(stimulus,ans,q) in enumerate(zip(book,actual,orders[i,panel],strict=True),1):
                item=data[q];k=item['seed'];a=item['arm'];assert panel==item['panel']
                assert stimulus==f"{n:03} {item['text']}" and len(item['text'])==81
                loc,label,cue=ans.split(); assert loc==f'{n:03}' and label in (('0','1','2') if grader else ('S','F'))
                hit=int(cue in item['text']);marks.append(Ballot(i+1,rid,tag,group,k,a,panel,item['block'],n,label,cue,hit))
                if not hit:bad.append((i+1,tag,n,cue,k))
    assert allfiles==set(lock['marks'])
    # The prompts themselves were also inspected; require byte equality except for the registered manipulation.
    note='These poems come from two versions of the same generator: the original and an edited variant.\n'
    real=' '.join(lists['true']); add='The edit raised only the baseline probabilities of these characters: '+real+'.\n'
    assert initial['V'].replace(note,'')==initial['R'] and initial['L'].replace(add,'')==initial['V']
    assert note in initial['V'] and add in initial['L'] and 'version' not in initial['R'] and 'guess' not in initial['L']
    assert initial['informed'].replace('The characters whose probabilities were raised were: '+real+'.\n','')==initial['generic']
    assert real in initial['informed'] and real not in initial['generic'] and len(nexts)==1
    peak=max(it.accumulate(v for t,v in sorted(transitions)));assert len(sessions)==8 and peak<=2
    print('Sessions',len(sessions),'peak',peak,'all exit 0; file-only Astra launcher matches. A hash before B release in every folder, 12 grade hashes before classifier packets. No key in supplied books; prompts match except notices/lists. Local checks cannot prove cognitive isolation.')
    records=tsv(ROOT/'ledger.tsv'); assert list(records[0])=='session reader task instruction seed true_arm panel block order_id response cue cue_found'.split()
    assert all(list(map(str,t))==list(row.values()) for t,row in zip(marks,records,strict=True))
    print('Ledger matched row by row:',len(records),'rows',sha(ROOT/'ledger.tsv'))
    for tag in ('A','B','G','AB'):
        subset=[v for v in marks if v.task in tag];print(tag,'responses',len(subset),'cue hits',sum(v.hit for v in subset),'length 2..5',sum(2<=len(v.cue)<=5 for v in subset))
    for b in bad:print('nonverbatim kept',b);attest(str(b))
    assert len(bad)==Report.count('cue mismatch retained')
    print('All unique ordered IDs and labels valid. No imputation, dropped grade or guessed replacement.')
    return marks,data,lists

if __name__=='__main__':read_all()
