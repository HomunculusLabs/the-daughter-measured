"""Rebuild ledgers and responses in memory; no writes. Only the two local audit modules used."""
from pathlib import Path
import json,csv,hashlib,datetime,re,os,random,itertools,string
from collections import Counter
from rebuild import M,delta,cols,mask,skeleton,diff,short,fit,margin
D=Path('../20261227-burn-D183');H=Path('../20261227-burn-D111');A=Path('../20261224-wave4-D34')
W=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
WH='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
lines=lambda p:p.read_text().splitlines()
jsonl=lambda p:[json.loads(s) for s in lines(p)]
tsv=lambda p:list(csv.DictReader(lines(p),delimiter='\t'))
original=(D/'output.txt').read_text()

def seals(show):
    assert WH==sha(W) and sha(Path('PREREG.md')) in Path('replay.txt').read_text()
    assert sha(D/'PREREG.md')=='eeee85192a79c2d441174950b28686727435c7fdfb439bf2e51b8d5c79bfd91d'
    dt=datetime.datetime.fromisoformat
    chain={};pids=set();timestamps=[];n=0
    for k in ['freeze.lock','generation.lock','answers.lock']+[f'cpu{i}/reader.lock' for i in '123']:
        b=read(D/k); chain[k]=b
        for f,x in b['files'].items():
            p=(D/f).resolve()
            assert D.resolve() in p.parents or (A.resolve() in p.parents and p.name in ['corpus-ON.txt.gz','corpus-CUT.txt.gz'])
            assert sha(p)==x and p.stat().st_mtime_ns<=(D/k).stat().st_mtime_ns,(f,k)
            n+=1
        if k.startswith('cpu'):
            assert dt(chain['generation.lock']['at'])<dt(b['start'])<dt(b['end'])<dt(chain['answers.lock']['at'])
            pids.add(b['pid']); timestamps.extend([b['start'],b['end']]);assert str(b['pid']) in original
        else:assert sha(D/k) in original
        show(k,'confirmed references',len(b['files']),b.get('at',b.get('end')),sha(D/k))
    assert len(pids)==3 and timestamps==sorted(timestamps)
    assert set(chain['freeze.lock']['files']) >= {'PREREG.md','features.py','reader.py','generate.py','design.py','calibration.json','power.py','calibrate.py'}
    assert set(chain['generation.lock']['files']) >= {'freeze.lock','key.json','candidates.jsonl','entropy.txt'} | {f'cpu{i}/sheet.jsonl' for i in '123'} | {f'eye{i}/page{j}.txt' for i in 'abc' for j in range(1,9)}
    assert set(chain['answers.lock']['files']) >= {'generation.lock'} | {f'cpu{i}/reader.lock' for i in '123'} | {f'eyea/r{j}.txt' for j in range(1,9)}
    files=['PREREG.md','features.py','calibration.json','freeze.lock','candidates.jsonl','generation.lock',*[f'cpu{i}/reader.lock' for i in '123'],*[f'eyea/r{i}.txt' for i in range(1,9)],'answers.lock','joined.tsv','registered/output.txt','output.txt']
    times=[(D/f).stat().st_mtime_ns for f in files];assert times==sorted(times)
    show('D183 lock chain',n,'file references match; mtime order',*files)
    for k in ['registered/output.txt','registered/analyze.py','analyze.py','appendix.py','joined.tsv','poem.txt','PREREG.md','candidates.jsonl','features.py','calibration.json']:
        assert sha(D/k) in original,k
    reg=(D/'registered/output.txt').read_text();assert original.startswith(reg+'\nPOST HOC |')
    assert (D/'registered/analyze.py').read_bytes().split(b"        print('analysis sha256'")[0]==(D/'analyze.py').read_bytes().split(b'        from appendix import')[0]
    show('Registered bytes prefix intact',sha(D/'registered/output.txt'),'D183/output.txt',sha(D/'output.txt'))
    assert len(lines(D/'index_line.txt'))==1
    for t in ('brief.md','index_line.txt','followups.json'):
        q=(D/t).read_text(); literals=re.findall(r'(?<![0-9])[+-]?\d+(?:\.\d+)?(?:/\d+)?%?',q)
        missing=[x for x in literals if x not in original]
        # Followup is a proposed design and can use novel numbers.
        show(t,'numeric literals',len(literals),'missing in output',missing,'sha256',sha(D/t))
        if t!='followups.json':assert not missing
    assert len(read(D/'followups.json'))<=2
    for k in ('What it means','Verified','Open questions'):assert '\n## '+k+'\n' in (D/'brief.md').read_text()
    assert (D/'brief.md').read_text().startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D183')
    assert all(not list((D/f'eye{c}').glob('r*.txt')) for c in 'bc')
    show('Complementary sheets present; no recorded responses. Timestamps and content locks cannot prove subjective blindness or page-opening order.')

def prior(lex,w,show):
    assert sha(H/'joined.tsv') in original
    raw={s:(mask(on)[:73],mask(cut)[:73]) for s,inc,on,cut in jsonl(H/'candidates.jsonl') if inc}
    ix=read(H/'key.json');g=read(H/'guesses.lock')['hash']
    by_seed={int(r['seed']):r for r in tsv(H/'joined.tsv') if r['fmt']=='V'}
    old=[];seen=set()
    for who in 'abcd':
        f=H/('i'+who)
        assert 's (fresh starts/topic shifts)' in (f/'BRIEF.md').read_text()
        for p in range(1,5):
            a=f/f'answer{p}.txt'; assert sha(a)==g[str(a.relative_to(H))]
            page=(f/f'page{p}.txt').read_text().strip().split('\n\n');assert len(page)==24
            for entry,call in zip(page,lines(a),strict=True):
                n,l,r=entry.splitlines();num,pick,code=call.split(); assert num==n
                key=ix[who][int(n)-1];s,c=key['seed'],key['cut']
                if key['fmt']!='V':continue
                assert s not in seen; seen.add(s)
                on,cut=raw[s]; d=diff(on,cut); assert d<40
                v=by_seed[s]
                assert v['sheet']==who and int(v['num'])==int(n)
                assert (v['guess'],v['cut_side'],v['basis'],v['ontext'],v['cuttext'])==(pick,c,code,on,cut)
                assert [l[3:],r[3:]]==([cut,on] if c=='A' else [on,cut])
                vec=delta(cut,on,d,lex);ms={k:margin(vec,k,w) for k in 'SEF'};ms['B']=short(cut)-short(on)
                old.append((pick==c,code=='s',ms,c))
    assert seen==set(raw)==set(by_seed) and len(seen)==192
    nh=sum(r[0] for r in old); codes=sum(r[1] for r in old)
    show(f'D111 V original informed responses: {nh}/{len(old)} correct; {codes} s = fresh starts/topic shifts; locked answer files checked.')
    assert (nh,codes)==(112,166)
    for k in 'BSEF':
        acc=[ms[k]>0 or (ms[k]==0 and c=='A') for ok,code,ms,c in old];ag=[hit==o[0] for hit,o in zip(acc,old)]
        msg=f'D111 {k} correct {sum(acc)}/192';msg2=f'agreement with old guesses {sum(ag)}/192';nt=[a for a,o in zip(ag,old) if o[2][k]];msg3=f'non-tie agreement {sum(nt)}/{len(nt)}'
        show(msg,msg2,msg3);assert all(m in original for m in (msg,msg2,msg3))
    return set(seen)

def ledger(old,train,show):
    data=jsonl(D/'candidates.jsonl');views={};info={};extended=[]
    for i,(s,inc,on,cut) in enumerate(data,183270001):
        assert s==i and type(inc)==bool and s not in old and not 3400001<=s<=3403000
        assert len(on)==len(cut) and on[0]==cut[0]=='~'
        ext=any(len(mask(t[:97]))<73 for t in (on,cut))
        if ext:extended.append(s)
        assert len(on)==(129 if ext else 97)
        pre,post=mask(on[:81]),mask(cut[:81]); assert min(len(pre),len(post))>=40
        a,b=mask(on)[:73],mask(cut)[:73];j=diff(a,b)
        assert len(a)==len(b)==73 and (pre[:40],post[:40])==(a[:40],b[:40])
        assert inc==(pre[:40]!=post[:40])==(j is not None and j<40)
        if not inc: continue
        views[s]=(a,b,j); p=diff(on,cut); assert p>0
        split={'~':'cut_tilde'}.get(cut[p],'on_tilde' if on[p]=='~' else 'neither')
        def lag(x,y,sign):return sum(x[h]==y[h+1] and (x[h] in M)==sign for h in range(j,len(x)-1))
        info[s]=dict(seed=s,d=j+1,raw_split=split,prior_stop=int(on[p-1]=='。'),same_S=int(skeleton(a)==skeleton(b)),hidden_d=int(skeleton(a)[j]==skeleton(b)[j]),short_on=short(a),short_cut=short(b),lag_sign=lag(b,a,True)-lag(a,b,True),lag_word=lag(b,a,False)-lag(a,b,False))
    assert len(views)==1152 and data[-1][1] and len(extended)==2
    newtexts={x for a,b,_ in views.values() for x in (a,b)}
    show('D183 ledger',data[0][0],'through',data[-1][0],'consecutive;',len(data),'candidates;',len(views),'retained;',len(data)-len(views),'excluded; 96 draws extended to 128 only where needed:',extended)
    show('D34 early criteria 80 draws first 40; first 73 visible glyphs, fresh unique pairs',len(set(views.values())),'exact training-page overlaps',len(train & newtexts))
    return views,info,data

def papers(views,show):
    # Recover side, format and order before reading the sealed key. Reproduce the RNG calls and also
    # check masks and canonical equality classes separately, without using the randomization procedure.
    g=random.Random(int((D/'entropy.txt').read_text(),16));ordered=list(views);g.shuffle(ordered)
    answer={j:[] for j in '123abc'};alpha=string.ascii_letters+string.digits+''.join(chr(k) for k in range(1040,1296) if chr(k).isalpha())
    def canonical(t):
        codes={};return [c if c in M else codes.setdefault(c,len(codes)) for c in t]
    for people,S in [('123',ordered),('abc',ordered[:192])]:
        for b in range(0,len(S),192):
            cells=[(fmt,side) for fmt in itertools.permutations('SEF') for side in itertools.product('AB',repeat=3)]*4
            g.shuffle(cells); assert len(set(cells))==48 and set(Counter(cells).values())=={4}
            for (fs,cs),s in zip(cells,S[b:b+192],strict=True):
                a,z,j=views[s];tokens=sorted(set(a+z).difference(M));symbols=list(alpha[:len(tokens)]);g.shuffle(symbols)
                enc=str.maketrans(''.join(tokens),''.join(symbols))
                for k,fmt,side in zip(people,fs,cs,strict=True):
                    x,y=(a,z) if side=='B' else (z,a)
                    if fmt=='E': x,y=x.translate(enc),y.translate(enc)
                    if fmt=='S': x,y=skeleton(x),skeleton(y)
                    answer[k].append((s,side,fmt,j,x,y))
    for a in answer.values():g.shuffle(a)
    key=read(D/'key.json');assert list(key)==list(answer)
    for k,rows in answer.items():
        assert [[s,c,f] for s,c,f,*_ in rows]==key[k]
        assert len(set(r[0] for r in rows))==len(rows)
        if k in '123':
            page=jsonl(D/f'cpu{k}/sheet.jsonl')
        else:
            page=[]
            for i in range(1,9):
                lines0=lines(D/f'eye{k}/page{i}.txt');assert len(lines0)==72
                for line,a,b in zip(lines0[::3],lines0[1::3],lines0[2::3]):
                    n,f,d=line.split();assert a.startswith('A ') and b.startswith('B ') and d.startswith('d=')
                    page.append([int(n),f,int(d[2:]),a[2:],b[2:]])
        for num,((s,c,f,j,x,y),actual) in enumerate(zip(rows,page,strict=True),1):
            assert [num,f,j+1,x,y]==actual and len(x)==len(y)==73
            a,b,d=views[s];assert j==d
            if c=='A':a,b=b,a
            assert skeleton(a+b)==skeleton(x+y)
            if f=='S':assert x+y==skeleton(a+b)
            elif f=='E':
                assert canonical(a+b)==canonical(x+y) and diff(x,y)==j and all(m in M or m in alpha for m in x+y)
            else:assert (x,y)==(a,b)
        rc=Counter((side,fmt) for s,side,fmt,*_ in rows);assert len(rc)==6 and set(rc.values())=={len(rows)//6}
        show('sheet',k,len(rows),'distinct seeds;',len(rows)//3,'per view;',len(rows)//6,'per CUT side and view; order, labels, mark preservation, symbol classes and d exact')
    show('All 3 statistical and 3 assigned eye schedules verified (only eyea answered), 6 orders x 8 side triples x 4 within each 192-seed block.')
    return answer

def reconstruct(views,derived,sched,lex,weights,show):
    hits={k:[] for k in cols};vs={};N=len(views);maxerr=0
    for s,(on,cut,j) in views.items():
        vec=delta(cut,on,j,lex);vs[s]=vec
        for k in cols:
            m=margin(vec,k,weights); hits[k].append(.5 if m==0 else int(m>0))
        derived[s]['X_margin']=margin(vec,'X',weights)
        derived[s]['B_margin']=short(cut)-short(on)
    for k in '123':
        calls=lines(D/f'cpu{k}/responses.txt')
        for n,((s,c,f,j,x,y),r) in enumerate(zip(sched[k],calls,strict=True),1):
            idx,pick,v=r.split();assert int(idx)==n
            orientation=1 if c=='A' else -1; actual=float(v)
            vec=delta(x,y,j,lex,f)
            assert vec==[orientation*v for v in vs[s][:len(vec)]] and vec==[-v for v in delta(y,x,j,lex,f)]
            if f=='E':
                alt=str.maketrans({c:chr(0xE000+i) for i,c in enumerate(sorted(set(x+y)-set(M)))})
                assert delta(x.translate(alt),y.translate(alt),j,lex,f)==vec
            m=margin(vec,f,weights);maxerr=max(maxerr,abs(m-actual))
            assert abs(m-actual)<1e-10 and (m==0)==(actual==0) and pick==('A' if m>=0 else 'B')
            assert f+'_pick' not in derived[s]
            derived[s].update({f+'_'+field:z for field,z in zip(('session','row','side','pick','hit','margin'),(k,n,c,pick,int(pick==c),orientation*m))})
            if f=='S':
                for name in ('B','X'):
                    u=derived[s][name+'_margin'];derived[s][name+'_hit']=int(u>0 or u==0 and c=='A')
    show('Recreated statistical calls in displayed orientation',f'{3*N}/{3*N}','with independent code; antisymmetry, S and E invariances, exact ties; max absolute margin error',maxerr)
    choices=''
    for i in range(1,9):
        ans=(D/f'eyea/r{i}.txt').read_text().split();assert len(ans)==4 and all(re.fullmatch('[AB]{6}',p) for p in ans)
        choices+=''.join(ans)
    for n,((s,c,f,j,x,y),g) in enumerate(zip(sched['a'],choices,strict=True),1):
        q=short(x)-short(y)
        derived[s].update(eye_row=n,eye_side=c,eye_fmt=f,eye_pick=g,eye_hit=int(g==c),eye_B=int((q>=0)==(c=='A')),eye_B_non_tie=int(q!=0))
    count=0
    for u,r in zip(tsv(D/'joined.tsv'),derived.values(),strict=True):
        record={k:v for k,v in u.items() if v!=''};assert record.keys()==r.keys()
        for k,v in r.items():
            if k.endswith('_margin'): assert abs(float(u[k])-float(v))<1e-10
            else: assert str(v)==u[k],(r['seed'],k,u[k],v)
            count+=1
    show('joined.tsv all',len(derived),'rows and',count,'populated fields independently checked (plus blanks); margins tolerance 1e-10.')
    return list(derived.values()),hits

def illustrative(rows,data,views,show):
    for r in rows:
        if 'eye_hit' in r or r['raw_split']!='cut_tilde':continue
        s=r['seed'];a,b,j=views[s]
        u=j
        while u+6<=len(a)-1:
            m=u
            while m+1<len(a) and b[m]==a[m+1]:m+=1
            if m-u>=6 and set(b[u:m]).intersection(M):
                on,cut=data[s-183270001][2:];p=diff(on,cut)
                desc=f'same visible string {b[u:m]} CUT positions {u+1}–{m} versus ON {u+2}–{m+1}'
                split=f"First illustrative non-worker seed {s} d {j+1} first raw split at {p+1} ON / CUT {on[p]!r} {cut[p]!r}"
                assert desc in original and split in original and s==183270004 and on[p]=='歌' and cut[p]=='~'
                show(split);show(desc);return
            u=m+1
    raise AssertionError('missing illustration')

def material(show):
    seals(show);lex,weights,train=fit(A,read(D/'calibration.json'),show)
    old=prior(lex,weights,show);views,info,data=ledger(old,train,show)
    sched=papers(views,show);rows,hits=reconstruct(views,info,sched,lex,weights,show)
    illustrative(rows,data,views,show);return rows,hits
