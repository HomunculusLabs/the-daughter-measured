"""Independent evidence join. Keys and tsv play no part in assigning names or arms."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from datetime import datetime
from itertools import groupby
from collections import Counter
import hashlib,re,csv,json,os
OLD=Path('../20261224-wave4-D34')
NEW=Path('../20261225-burn-D34-reread')
W=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
HASH='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
def sha(file): return hashlib.sha256(Path(file).read_bytes()).hexdigest()
def jsonfile(file): return json.loads((NEW/file).read_text())

def checks():
    print('D34-reread-v independent verification',datetime.now().astimezone().isoformat())
    print('Plan',sha('PREREG.md'))
    assert sha('PREREG.md')=='6d259c07f408d9a57e55f00c831fb810c0775895fef6c94d0002759978f71954'
    assert sha(W)==HASH
    replay=Path('redo_model.log').read_text(); assert 'REFERENCE PASS' in replay and sha('redo_candidates.jsonl') in replay
    print(replay)
    summary=(NEW/'output.txt').read_text(); anchor=(OLD/'output.txt').read_text()
    assert sha(NEW/'output.txt')=='bbdff59b0ea14be17654cc138822d7997d51440981fa853924506a1d91a1c200'
    assert sha(NEW/'brief.md')=='28074c35f9e36a224645d01dca11f8ef442cce2900e99a135c1026c482857bf2'
    assert sha(NEW/'index_line.txt')=='8df850d2601b60533a5739b56cb2d1ab07bd04219c8eccc5a9d22349a5a29545'
    assert sha(NEW/'PREREG.md')=='c1469aa0c82a625762c0acc1f0dc916e33fd1ecebd17b8147662ca1dcfb3da86'
    print('Target',NEW.name,'source',OLD.name)
    for name in ['brief.md','index_line.txt','output.txt','PREREG.md','analyze.py','blind.py','cues.py','NOTES.md','book.txt','key.json','guesses.txt','make.lock','grades.lock','guesses.lock','comparison.tsv','poem.txt','output-first.txt']:
        print('input hash',name,sha(NEW/name))
        if name not in ('brief.md','index_line.txt','output.txt','NOTES.md','output-first.txt'): assert sha(NEW/name) in summary
    a,b,c=map(jsonfile,('make.lock','grades.lock','guesses.lock'))
    assert a['weights']==HASH and a['prereg']==sha(NEW/'PREREG.md') and a['blind_code']==sha(NEW/'blind.py')
    assert a['book_sha256']==sha(NEW/'book.txt') and a['key_sha256']==sha(NEW/'key.json')
    assert a['pairs']==b['pairs']==c['guesses']==180 and b['marks']==360
    assert b['previous']==sha(NEW/'make.lock') and c['previous']==sha(NEW/'grades.lock')
    assert c['guesses_sha256']==sha(NEW/'guesses.txt')
    blocks=[f'read{i:03d}.txt' for i in range(1,181,20)]
    assert set(blocks)==set(b['files'])=={p.name for p in NEW.glob('read*.txt')}
    assert all(sha(NEW/f)==b['files'][f] for f in blocks)
    assert set(a['inputs'])=={'analyze.py','output.txt'}|{f'{f}{s}.txt' for f in ('ratings','sheet','guess') for s in (1,2)}
    for file,h in a['inputs'].items():
        assert sha(OLD/file)==h and h in summary
        if file!='output.txt': assert f'{file} `{h}`' in (OLD/'PREREG.md').read_text()
    for file in ['make.lock','grades.lock','guesses.lock']:
        timestamp=jsonfile(file)['time']; t=(NEW/file).stat().st_mtime
        print('lock timestamp',file,timestamp)
        assert abs(datetime.fromisoformat(timestamp).timestamp()-t)<1.1 and timestamp in summary
    seq=['PREREG.md','blind.py','key.json','book.txt','make.lock',*blocks,'grades.lock','cues.py','guesses.txt','guesses.lock','poem.txt','output-first.txt','analyze.py','comparison.tsv','output.txt','index_line.txt','brief.md']
    stamp=[(NEW/f).stat().st_mtime_ns for f in seq]; assert stamp==sorted(stamp)
    print('PASS increasing mtimes:', ' -> '.join(seq))
    print('PASS lock digests, including all original inputs, 9 grade blocks and forced guesses. This is consistent with the reported blind order, NOT a log of reads or independent time-stamping.')
    initial=(NEW/'output-first.txt').read_text(); notes=(NEW/'NOTES.md').read_text()
    assert sha(NEW/'output-first.txt') in notes and sha(NEW/'comparison.tsv') in notes
    assert initial[initial.index('SOURCE '):initial.index('Deviations:')].strip()==summary[summary.index('SOURCE '):summary.index('EXPLORATORY ONLY:')].strip()
    assert 'EXPLORATORY ONLY:' not in initial and '#112' in notes
    print('PASS first and revised outputs agree byte-for-byte on sources, rows reported, registered analysis and verdict; length check added later. #112 mnemonic correction disclosed; pre-edit file unavailable.')
    assert summary.count(HASH)==2 and anchor.count(HASH)>=2 and 'weights sha256 after the follow-up: unchanged' in anchor
    assert 'P3 passes (reads well, CUT minus ON, stays above -0.15: True; preference not wholly below 0.5: True): True' in anchor
    for arm in ['ON','CUT']:
        assert f'writer, {arm}: 40 of 40 poems identical to stock generate()' in anchor and f'3000 {arm} poems: max abs log-prob difference 1.776e-15 (limit 1e-6)' in anchor
    assert all(k in anchor for k in ['4. anchors','(D16: 3425 17.8 33.5)','(D22: 0.508 959 0.217 9668)'])
    print('D34 gate lines present, including anchors, SHA, writer and forward. Reference rerun covers the reading sheets, not other D34 questions.')
    return blocks,summary,anchor


def display(sh,raw):
    if sh==2: return raw.replace('\n','⏎')
    chunks=[]
    for isdelim,chars in groupby(raw,key=lambda ch:ch in ' ~\n'):
        if not isdelim: chunks.append(''.join(chars))
    return ''.join(c+('/' if c[-1] not in '。，？！' and i!=len(chunks)-1 else '') for i,c in enumerate(chunks))

def build():
    blocks,summary,anchor=checks()
    ref={}; rawpairs={}; tried=Counter(); length=[]; total=0
    for line in Path('redo_candidates.jsonl').read_text().splitlines():
        sh,seed,use,*raw=json.loads(line); tried[sh]+=1
        assert seed==3400000+10000*sh+tried[sh] and len(raw)==2 and all(len(x)==81 and x.startswith('~') for x in raw)
        texts=[display(sh,x) for x in raw]; total+=2
        pref=len(os.path.commonprefix(texts)); assert use==(pref<40)
        if use:
            length.append(pref+1); rawpairs[seed]=raw
            for i,text in enumerate(texts):
                assert text not in ref
                ref[text]=(seed,sh,i)
    assert len(ref)==360 and len(rawpairs)==180
    print(f'Candidates {sum(tried.values())} pairs / {total} poems. Trials {dict(tried)}. Accepted unique seeds {len(rawpairs)}, distinct displayed texts {len(ref)}. First displayed difference range {min(length)}..{max(length)}.')
    # Join by regenerated text alone. No original unblind, reread key or tsv drives attribution.
    def connect(texts):
        data=[ref[x] for x in texts]; assert len({(s,h) for s,h,a in data})==1
        arms=[a for s,h,a in data]; assert sorted(arms)==[0,1]
        return data[0][0],data[0][1],arms
    def rating(arms,tags,marks,choice,why,guess):
        assert len(set(tags))==2 and choice in tags and guess in tags and why in ('s','r','h')
        order=[arms.index(a) for a in range(2)]
        m=[int(marks[k]) for k in order]; pick=arms[tags.index(choice)]; guessed=arms[tags.index(guess)]
        assert m[pick]==max(m) and min(m)>=0 and max(m)<=2
        return [*m,pick,why,guessed,arms[0]] # ON,CUT,arm chosen,reason,arm guessed CUT,first arm
    named=['ON','CUT']; byseed={}
    for sh,n in [(1,120),(2,60)]:
        def rawmap(stem):
            parsed=[line.split() for line in (OLD/f'{stem}{sh}.txt').read_text().splitlines() if line.strip()]
            assert sorted(int(row[0]) for row in parsed)==list(range(1,n+1))
            return {int(no):d for no,*d in parsed}
        oldmarks=rawmap('ratings');oldguesses=rawmap('guess')
        entries=(OLD/f'sheet{sh}.txt').read_text().rstrip('\n').split('\n\n'); assert len(entries)==n
        for j,entry in enumerate(entries,1):
            header,x,y=entry.split('\n'); assert header==f'#{j}'
            tags=[x[:2],y[:2]]; assert x[2:4]==y[2:4]=='  '
            texts=[x[4:],y[4:]]; seed,k,arms=connect(texts)
            assert k==sh and seed not in byseed
            choice,m1,m2,reason=oldmarks[j]; old=rating(arms,tags,[m1,m2],choice,reason,oldguesses[j][0])
            byseed[seed]={'seed':seed,'sh':sh,'num':j,'o':old,'text':[texts[arms.index(a)] for a in range(2)]}
            # Match the original printed rows including whitespace, first side and guesses.
            check=f'#{j} seed {seed}  preferred: {named[old[2]]}  reason: {reason}  guess: '+('right' if old[4] else 'wrong')
            for a,mark,t in zip(arms,[m1,m2],texts): check+=f'\n  {named[a]:<3} {mark}  {t}'
            assert anchor.count(check+'\n')==1
    assert len(byseed)==180
    guesses=[]
    for row in (NEW/'guesses.txt').read_text().splitlines():
        ix,*rest=row.split(); assert int(ix)==len(guesses)+1 and len(''.join(rest))==20
        guesses.extend(''.join(rest))
    assert len(guesses)==180
    lines=(NEW/'book.txt').read_text().splitlines(); assert len(lines)==360
    new=[]; regenerated=[]; joined=[]; cue_ok=[]; flags=[]; ordinal=0
    for file in blocks:
        linescore=(NEW/file).read_text().splitlines(); assert len(linescore)==20
        for row in linescore:
            i,m1,m2,pref,why,note=row.split(maxsplit=5); ordinal+=1
            assert i==f'{ordinal:03}' and note.strip()
            a,b=lines[2*ordinal-2:2*ordinal]; assert a[:6]==i+' A ' and b[:6]=='    B '
            texts=[a[6:],b[6:]]; seed,sh,arms=connect(texts)
            rec=byseed[seed]; assert 'a' not in rec and sh==(1 if ordinal<=120 else 2)==rec['sh']
            fresh=rating(arms,'AB',[m1,m2],pref,why,guesses[ordinal-1]); rec.update(a=fresh,id=ordinal,note=note)
            regenerated.append(dict(id=ordinal,number=rec['num'],sheet=sh,seed=seed,A=named[arms[0]],B=named[arms[1]]))
            new.append(rec)
            def export(r): return [str(r[0]),str(r[1]),named[r[2]],r[3],named[r[4]],named[r[5]]]
            joined.append([str(ordinal),str(sh),str(rec['num']),str(seed),*export(rec['o']),*export(fresh),note])
            # Comment cues need not be continuous quotations. Check for some local anchor.
            snippets=re.findall('[一-鿿]{2,}',note)
            if any(word in text for word in snippets for text in texts): cue_ok.append(ordinal)
            else: flags.append(ordinal)
            if ordinal==112: assert '愛你這麼後' in note and '愛你這麼後' in a+b
    assert len(new)==180 and len(set(r['seed'] for r in new))==180
    assert regenerated==jsonfile('key.json')
    tab=list(csv.reader((NEW/'comparison.tsv').open(),delimiter='\t'))
    assert tab[0]==['id','sheet','number','seed']+[f'{w}_{k}' for w in ('Opus','Astra') for k in ('ON','CUT','choice','reason','guess','first')]+['note']
    assert joined==tab[1:]
    print('PASS unblind by regenerated text only: 360/360 exact. All 180 original pair IDs, orders, arms, guesses, marks, reasons; all fresh 180 IDs, 360 marks, decisions and forced guesses; no ties or invalid preferences. Entire key.json and comparison.tsv match this independent join.')
    print('Comment check: at least one contiguous 2+ Han cue in the associated display',len(cue_ok),'of',len(new),'; remaining IDs (may be paraphrases)',flags)
    assert len({r['note'] for r in new})==180
    print('Original raw corpora for other seeds are not the source of the reading sheets. Seed reconstruction includes discarded candidates.')
    return new,summary,anchor

if __name__=='__main__': build()
