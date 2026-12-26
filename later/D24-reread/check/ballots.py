"""Fresh join: regenerate -> archived text + tag -> blinded text -> raw judgements.
Study key, ledger and prior unblindings are comparisons only. No imports from either worker.
"""
from pathlib import Path
import csv, hashlib, json, re, datetime, io, copy
from collections import Counter
from dataclasses import dataclass

here=Path.cwd()
assert __debug__ and here==Path(__file__).resolve().parent and here.name=='20261225-burn-D24-reread-v'
old=here.parent/'20261224-wave3-D24'
r=here.parent/'20261225-burn-D24-reread'
weights=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
sha=lambda b:hashlib.sha256(b).hexdigest()
hashfile=lambda f:sha(f.read_bytes())
read=lambda f:f.read_text(encoding='utf-8')
raw=lambda s:read(r/s)
clock=lambda f:(r/f).stat().st_mtime_ns
iso=lambda ns:datetime.datetime.fromtimestamp(ns/1e9).astimezone().isoformat(timespec='milliseconds')
original=read(old/'output.txt')
target=raw('output.txt')
blocks=range(1,13)


def integrity():
    print('D24-reread-v | own PREREG.md',hashfile(here/'PREREG.md'))
    assert hashfile(here/'PREREG.md')=='d3d854c388d9e6d68385a295a0fc46b9058aa2963a90c4e1a466fe003b02559b'
    print(read(here/'model-check.txt'),end='')
    assert hashfile(here/'provenance.json') in read(here/'model-check.txt')
    assert hashfile(weights) in read(here/'model-check.txt')
    for f in ['PREREG.md','brief.md','index_line.txt','output.txt','analyze.py','readout.py','prepared.json','seal-s.json','seal-p.json','key.json','ledger.tsv','singles.txt','pairs.txt','poem.txt','notes.txt']:
        d=hashfile(r/f)
        print('Target',f,d)
        if f not in ['brief.md','index_line.txt','output.txt','ledger.tsv','notes.txt']: assert d in target
    for f in ['sheet1.txt','ratings1.txt','guess1.txt','analyze.py','output.txt']:
        d=hashfile(old/f)
        print('Original D24',f,d)
        if f!='output.txt': assert d in read(old/'PREREG.md')
        if f not in ['output.txt','analyze.py']: assert d in original and d in target
    assert read(here/'poem.txt')==raw('poem.txt') and raw('poem.txt') in target
    assert 'up to three odd lines' in read(old/'PREREG.md')
    assert 'A stray odd spot is forgiven' in read(old/'PREREG.md') and 'a stray oddity OK' in raw('PREREG.md')
    assert '75/120' in raw('PREREG.md') and 'Wilson 95%' in raw('PREREG.md')
    assert raw('prepared.json') in target
    c=json.loads(raw('prepared.json'))
    for key,file in {'archive':old/'sheet1.txt','weight_start':weights,'key_commit':r/'key.json','script':r/'analyze.py','prereg':r/'PREREG.md','singles':r/'singles.txt','pairs':r/'pairs.txt'}.items():
        assert c[key]==hashfile(file)
    s=json.loads(raw('seal-s.json')); p=json.loads(raw('seal-p.json'))
    assert p['previous']==hashfile(r/'seal-s.json') and p['prepared']==s['prepared']==hashfile(r/'prepared.json')
    names=[f's{b:02}.txt' for b in blocks]
    votes=[f'{kind}{b:02}.txt' for b in blocks for kind in 'pg']
    assert {f:hashfile(r/f) for f in names}==s['files']
    assert {f:hashfile(r/f) for f in votes}==p['files']
    assert {f.name for f in r.glob('[spg][0-9]*.txt')}==set(names+votes)
    for obj,file in [(c,'prepared.json'),(s,'seal-s.json'),(p,'seal-p.json')]:
        assert obj['time'] in target
        assert abs(datetime.datetime.fromisoformat(obj['time']).timestamp()-clock(file)/1e9)<2
    chain=['PREREG.md','analyze.py','key.json','singles.txt','pairs.txt','prepared.json']
    chain+=['s01.txt','seal-s.json']+votes+['seal-p.json','readout.py','ledger.tsv','poem.txt','output.txt']
    assert all(clock(a)<=clock(b) for a,b in zip(chain,chain[1:]))
    assert all(clock('prepared.json')<clock(x)<clock('seal-s.json') for x in names+['notes.txt'])
    assert all(clock(a)<clock(b) for a,b in zip(votes,votes[1:]))
    print('Commit chain OK | prereg -> prepare -> all 12 singleton files -> seal-s -> choice/guess alternation for 12 blocks -> seal-p -> readout -> ledger -> ritual -> output.')
    print('Prepare and seals:',c['time'],s['time'],p['time'])
    print('mtime chain:')
    for f in chain:
        print(f,iso(clock(f)))
    print('pairs.txt / study key observed atime (corroboration only, NOT proof of access history):',*(iso((r/f).stat().st_atime_ns) for f in ('pairs.txt','key.json')))
    print('Pre-seal disclosure:',raw('notes.txt').strip())
    assert '295 1 我說過嗎' in raw('s10.txt')
    print('Design check: system randomness, only numeric id plus text (and A/B for paired); fresh order and sides are tested against text below. Reader access and unsealed draft history are not independently provable.')


def repeat(text):
    parts=set(); chunk=''
    for ch in text:
        if ch in '~⏎。，？！' or ch.isspace():
            if len(chunk)>=2:
                if chunk in parts: return '1'
                parts.add(chunk)
            chunk=''
        else: chunk+=ch
    return '0'

@dataclass
class Poem:
    seed:int; arm:str; oid:int; oside:int; tag:str; text:str
    omark:int; ochosen:bool; oguess:bool; oreason:str
    sid:int=0; grade:int=-1; pid:int=0; side:str=''; chosen:bool=False; guess:bool=False
    why:str=''; strength:str=''; cue:str=''


def load_archive():
    prov=json.loads(read(here/'provenance.json'))
    sheet=read(old/'sheet1.txt').splitlines()
    ratings=read(old/'ratings1.txt').splitlines(); guesses=read(old/'guess1.txt').splitlines()
    assert len(ratings)==len(guesses)==180 and len(sheet)==720
    by_text={}; ids=set(); tags=set()
    for i,(rating,guess) in enumerate(zip(ratings,guesses,strict=True)):
        name,l1,l2,empty=sheet[4*i:4*i+4]
        idx,winner,g1,g2,why=rating.split(); j,g=guess.split()
        assert name==f'#{i+1}' and idx==str(i+1)==j and not empty
        assert why in ['s','h','r'] and g1 in '012' and g2 in '012'
        pair=[]
        for oside,(l,mark) in enumerate([(l1,g1),(l2,g2)]):
            tag,t=l.split('  ',1)
            assert len(t)==81 and t.startswith('~') and t not in by_text and tag not in tags
            tags.add(tag)
            seed,arm,idx2,si=prov[sha(t.encode())]
            assert i+1==idx2 and oside==si
            info=Poem(seed,arm,i+1,oside,tag,t,int(mark),winner==tag,g==tag,why)
            pair.append(info);by_text[t]=info
        alt='ON' if seed<=240120 else 'HOT'; cat='matched' if alt=='ON' else 'heat'
        assert {x.arm for x in pair}=={'OFF',alt} and pair[0].seed==seed not in ids
        ids.add(seed)
        assert sum(x.ochosen for x in pair)==sum(x.oguess for x in pair)==1
        picked=next(x for x in pair if x.ochosen)
        assert picked.omark==max(x.omark for x in pair)
        right='right' if next(x for x in pair if x.oguess).arm=='OFF' else 'wrong'
        rec=f'#{i+1} {cat} seed {seed}  preferred: {picked.arm}  reason: {why}  guess: {right}\n'
        rec+=''.join(f'  {x.arm:<3} {x.omark}  {x.text}\n' for x in pair)
        assert rec in original and rec in first_unblinding,(seed,rec)
    assert len(by_text)==len(prov)==360 and ids==set(range(240001,240181))
    print('D24 raw sheet x votes x original & first unblind reports: 180/180 exact tags joined; unique texts 360, no old ties, all records exact including space/⏎.')
    return by_text

first_unblinding=read(old/'output-first-unblinding.txt')


def add_new(by_text):
    singles=raw('singles.txt').splitlines(); pairs=raw('pairs.txt').splitlines()
    assert len(singles)==len(pairs)==360
    single_cues=[]; pair_cues=[]; grouped=[]
    for b in blocks:
        marks=raw(f's{b:02}.txt').splitlines()
        assert len(marks)==30
        for line in marks:
            i=len(single_cues)+1
            idx,v,cue=line.split(); assert idx==f'{i:03d}' and v in ('0','1','2')
            shown=singles[i-1]; assert shown.startswith(idx+' ')
            o=by_text[shown[4:]]; assert not o.sid and len(cue)>=2 and cue in o.text
            o.sid=i; o.grade=int(v);single_cues.append(cue)
    for b in blocks:
        choices=raw(f'p{b:02}.txt').splitlines(); guesses=''.join(raw(f'g{b:02}.txt').split())
        assert len(choices)==len(guesses)==15
        for ballot,g in zip(choices,guesses,strict=True):
            i=len(pair_cues)+1
            idx,winner,why,strength,cue=ballot.split()
            assert idx==f'{i:03}' and winner in ('A','B') and g in ('A','B')
            assert why in ('s','h','r') and strength in ('l','c') and len(cue)>=2
            duo=[]
            for pos,k in enumerate('AB'):
                shown=pairs[2*(i-1)+pos]
                assert shown.startswith(f'{idx} {k} ')
                o=by_text[shown[6:]]; assert not o.pid
                o.pid=i; o.side=k; o.chosen=(winner==k);o.guess=(g==k);o.why=why;o.strength=strength;o.cue=cue
                duo.append(o)
            assert duo[0].seed==duo[1].seed and {o.sid<=180 for o in duo}=={False,True}
            assert any(cue in o.text for o in duo)
            pair_cues.append(cue); grouped.append(duo)
    assert all(o.pid>0 and o.sid>0 and o.grade>=0 for o in by_text.values())
    assert len(grouped)==180 and len({a.seed for a,b in grouped})==180
    print('Masked display compliance and 360/360 exact full texts in EACH view, 180/180 same-seed, opposite halves, unique pairs. 360 grades / 180 choices / 180 separate guesses. All 15 choices per block before guesses (local mtimes).')
    print('Valid literal cues: singleton',len(single_cues),'paired',len(pair_cues),'distinct',len(set(single_cues)),len(set(pair_cues)))
    return grouped


def make_key(grouped):
    return [dict(pair=a.pid,old=a.oid,seed=a.seed,alt=next(t.arm for t in (a,b) if t.arm!='OFF'),src_sides=[a.oside,b.oside],arms=[a.arm,b.arm],sids=[a.sid,b.sid]) for a,b in grouped]


def check_key(grouped,mapping):
    expected=make_key(grouped)
    assert expected==mapping


def rejected(fun,*args):
    try: fun(*args)
    except AssertionError: return True
    return False


def build_ledger(grouped):
    table=[]
    for a,b in grouped:
        x,y=(a,b) if a.arm=='OFF' else (b,a)
        picked=a if a.chosen else b
        table.append([f'{a.pid:03}',a.seed,a.oid,y.arm,a.sid,b.sid,a.arm,picked.side,'OFF' if x.ochosen else y.arm,picked.arm,
                      f'{x.omark}{y.omark}',f'{x.grade}{y.grade}',a.oreason,a.why,a.strength,int(x.oguess),int(x.guess),repeat(x.text)+repeat(y.text),a.cue])
    fields='id seed orig other sidA sidB armA pick oc nc ograde ngrade oreason reason strength oguess nguess repeat cue'.split()
    contents=''.join('\t'.join(map(str,line))+'\n' for line in [fields]+table)
    assert contents==raw('ledger.tsv') and contents in target
    print('Independently rebuilt ledger matches 180/180 rows, all fields; also exact in target output. SHA256',sha(contents.encode()))


def run():
    integrity()
    xx=load_archive()
    grouped=add_new(xx)
    actual=json.loads(raw('key.json'))
    check_key(grouped,actual)
    for field in ['arms','src_sides','sids']:
        err=copy.deepcopy(actual);err[0][field].reverse()
        assert rejected(check_key,grouped,err)
    err=copy.deepcopy(actual);err[0]['seed']=err[1]['seed'];assert rejected(check_key,grouped,err)
    assert rejected(check_key,grouped,actual[:-1])
    assert repeat('~甲乙，甲乙')=='0' and repeat('~甲乙⏎甲乙。')=='1' and repeat('~甲，甲，乙乙乙乙。')=='0'
    print('Key matches every independent assignment. Rejected deliberate in-memory corruptions: reversed arms, reversed source sides, swapped singleton IDs, duplicated seed, missing pair. Repeat rule controls: complete, unfinished, one-character/stutter OK.')
    print('Pair-side order reversed relative to archive:',sum(a.oside for a,b in grouped),'/ 180; fresh pair IDs matching archive:',sum(a.pid==a.oid for a,b in grouped))
    build_ledger(grouped)
    for seed,quote,winner in [(240016,'一天，一聲。萬月，一弦','ON'),(240053,'唱我呀，唱我呀，唱我呀','OFF')]:
        t=next(x for x in xx.values() if x.seed==seed and x.arm=='ON')
        assert quote in t.text and quote in raw('brief.md') and quote in target
        assert t.ochosen==t.chosen==(winner=='ON')
        print('Quoted seed',seed,'both chose',winner,'; ON contains',quote,'| old ID',t.oid,'paired ID',t.pid)
    return [((a,b) if a.arm=='OFF' else (b,a)) for a,b in grouped]
