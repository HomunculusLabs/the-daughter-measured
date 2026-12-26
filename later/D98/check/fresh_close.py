"""Append the new verification after the byte-preserved historical run; never touches the study."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import re, json, io, hashlib, time
from collections import Counter
from fresh_natural import rows,sha,root,txt,archive
from contextlib import redirect_stdout
numbers=lambda s: re.findall(r'[+-]?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?',s)
weight=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')
H=lambda b:hashlib.sha256(b).hexdigest()
history='22d9d1dd174c8e697c5027e0bd94972eb0477245e27f27c37e968cc75a54b7f5'
separator='\n=== D98-v SESSION B | superseding filing check ===\n'
inputs=('fresh_natural','fresh_pairs','fresh_routes','fresh_scope')
files=[Path(k+'.txt') for k in inputs]; natural,pairs,routes,scope=[p.read_text() for p in files]
sources={i:r for i,r in enumerate(txt.splitlines(),1)}
sources.update({f'V{i}':r for i,r in enumerate(scope.splitlines(),1)})
sources['Bbar']=(root/'PREREG.md').read_text().splitlines()[20]
sources['D98-v']=str(Path.cwd().name)
# Each numeric occurrence (including duplicate values, signs, tags and IDs) has its own source locator.
common={2:[1],4:[1],8:[569,569],10:[1,9,9,9,1],12:[17,45,45,45,45,568,568],16:[20,68,68,25],17:[22,81,81,29],18:[24,94,94,27],
20:[47,47,48,48,48,165,165,33],21:[57,57,144,144],22:[1,112,112,112,129,187,187,187,116,116],24:[308,568,309,309],
28:[310]*5,29:[312]*5,30:[316]*5,31:[319]*5,33:[326,333,335,468,470,472,361,363],35:[405,407,407,407,407,407,421],
37:[12,210,221],39:[192,192,192,231,214,214,215,229,229,229,229,215,214,214],40:[216,216,216,261,216,233],41:[266,285,287,287,288,288,287,288],43:[577]*9+[578]*2,45:[582,582,583],47:[10,10,11]}
idx={1:[1,569,569,48,48,308,312,310,214,214,215,577]}
new={k:v for k,v in common.items() if k<37}
new.update({8:common[8]+[312,310],20:common[20][:5]+[49]*3+common[20][5:],22:common[22][:4]+[112,112,'Bbar']+common[22][4:],37:[12],39:[210,221],40:common[39],41:common[40],42:common[41],44:common[43],46:common[45],48:common[47]+[1],60:['V13','V14','V16','V21','V21','D98-v','D98-v'],63:[1]})

def trace(path,refs):
    body=path.read_text(); print('file',path,'sha256',sha(path));n=0
    if path.name.endswith('.md'):
        assert body.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D98')
        assert all(('\n## '+h+'\n') in body for h in ('Verified','What it means','Open questions'))
    else: assert len(body.splitlines())==1
    for pos,line in enumerate(body.splitlines(),1):
        z=numbers(line)
        if not z:continue
        keys=refs[pos]; assert len(keys)==len(z),(pos,keys,z)
        for num,src in zip(z,keys):
            row=sources[src].replace('EIM-1','EIM1')
            vals=numbers(row)
            if num not in vals:
                assert f'attenuation=+{num}%' in row,(pos,num,src,row)
            assert num in (txt if isinstance(src,int) else row)
        print(f'  L{pos}', ' '.join(f'{v}@{j}' for v,j in zip(z,keys)));n+=len(z)
    print(path.name,'numeric occurrences',n,'unmatched',0);assert n==len(numbers(body))
    return n

def scope_recount():
    # Independent delimiter split, retaining only jointly observed complete lines.
    def first(t):
        p=re.split('([~\n，。？！])',t.replace(' ',''))
        return next(((w,s) for w,s in zip(p[::2],p[1::2]) if w),None)
    z=Counter()
    for record in rows('U'):
        a=first(record['q']);b=first(record['d'])
        if a and b:z[a[0]!=b[0],a[1]!=b[1]]+=1
    count=sum(z.values());wc=sum(v for (w,s),v in z.items() if w);sc=sum(v for (w,s),v in z.items() if s)
    changed=count-z[False,False]; po=z[False,True]
    print('jointly complete',count,'words changed',wc,'boundary changed',sc,'either',changed,'only boundary',po,'breakdown',z)
    assert (count,wc,sc,changed,po)==(4087,754,630,1104,350)
    assert wc>sc and 2*po<changed

def ensure():
    # Preserve the original receipt time when validating an already-recorded run.
    saved=was.split(separator.encode(),1)
    stamptext=saved[1].decode().splitlines()[0].split(' D98-v run ')[0].removeprefix('Verifier session B ') if len(saved)>1 else time.ctime()
    print('Verifier session B',stamptext,'D98-v run',Path.cwd().name)
    original=Path('PREREG.md').read_bytes();pre=original.split(b'\n## 2026-12-25 EST')[0]
    print('historical protocol prefix',len(pre),H(pre),'new prereg including append',H(original))
    assert H(pre)=='c83cc51f012142c70274d69d5f916af376ee736652a56b2fe14f8e40e47bb4b1'
    assert H(original)=='b54200c7d59ccbab5f271e58dab9e46689797b0e270b8f1ec0d5e874fedfca44'
    assert sha(weight)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90' and txt.count(sha(weight))==4
    assert sha(root/'output.txt')=='8208a6664050a70aa6face09538172a95c1338ef1f26614cb5e1ab1e9b758b8a'
    print('D98 output',sha(root/'output.txt'),'historical verifier output prefix',history)
    for p in ('PREREG.md','analyze.py','natural.py','circuit.py','EXPLORATORY.md','extra.py'):
        digest=sha(root/p);assert digest in txt;print('D98 original',p,digest)
    for p in ('crosscheck.py','crosscheck.txt','pairs-U.jsonl','pairs-S.jsonl','verify.txt','poem.txt'):
        print('D98 artifact',p,sha(root/p))
    assert sha(root/'pairs-U.jsonl') in (root/'extra.py').read_text()
    assert H(txt.split('\nD98 EXPLORATORY sign-slot experiment')[0].encode()) in (root/'EXPLORATORY.md').read_text()
    assert 'ALL CROSSCHECKS PASS' in (root/'crosscheck.txt').read_text() and repr((root/'poem.txt').read_text()) in txt
    assert sha(archive) in txt and sha(archive) in natural
    stamp=lambda q:q.stat().st_mtime_ns
    assert stamp(root/'PREREG.md')<min(stamp(root/p) for p in ('natural.py','circuit.py','analyze.py','pairs-U.jsonl'))
    assert stamp(root/'pairs-U.jsonl')<stamp(root/'EXPLORATORY.md')<stamp(root/'extra.py')<stamp(root/'output.txt')<stamp(root/'brief.md')
    print('Preregistration order and post hoc separation consistent with local hashes/timestamps; not a third-party timing proof.')
    for k in inputs:
        code=Path(k+'.py'); log=Path(k+'.txt');print('verifier session B',k,sha(code),sha(log))
        assert stamp(Path('PREREG.md'))<stamp(code)<stamp(log)
    assert 'rederived A True B False adequate coverage True natural PASS' in natural
    assert 'C False upper<3 True' in pairs and 'Crossed replay PASS' in pairs and 'fresh pairs PASS' in pairs
    assert 'D False' in routes and 'fresh routes PASS' in routes and 'scope checks complete' in scope
    assert sha(Path('B_SCOPE.md')) in scope
    assert all(x.count(sha(weight))>=2 for x in [pairs,routes,scope])
    allarms=re.findall(r' arms (\d+) draws (\d+) hybrid departures',pairs)
    print('verified saved arms',sum(int(a) for a,b in allarms),'verified token winners',sum(int(b) for a,b in allarms)); assert len(allarms)==2
    print('original numeric tokens followed by @source output row; Bbar means study prereg; V refers to fresh_scope.txt.')
    assert trace(root/'brief.md',common)==137 and trace(root/'index_line.txt',idx)==12
    print('updated filing files:')
    trace(Path('brief.md'),new);trace(Path('corrected_index_line.txt'),idx)
    assert '\n## Verification\n' in Path('brief.md').read_text()
    scope_recount()
    print(sources[569]);print('weights FINAL',sha(weight))
    for file in files:print('\n---',file,'---\n'+file.read_text())
    print('session B checksums and presentation checks complete')

if __name__=='__main__':
    out=Path('output.txt'); was=out.read_bytes(); prefix=was.split(separator.encode())[0];assert H(prefix)==history
    s=io.StringIO()
    with redirect_stdout(s): ensure()
    receipt=s.getvalue();verdict=json.loads(Path('VERDICT.json').read_text())
    assert set(verdict)=={'verdict','notes'} and verdict['verdict']=='FIX' and verdict['notes'].strip()
    for path in ('brief.md','corrected_index_line.txt','VERDICT.json'):
        absent=set(numbers(Path(path).read_text()))-set(numbers(receipt))
        assert not absent,(path,absent)
    receipt+='VERDICT.json schema and receipts PASS '+sha(Path('VERDICT.json'))+'\nFINAL FILING DECISION '+verdict['verdict']+' '+verdict['notes']+'\n'
    payload=prefix+separator.encode()+receipt.encode()
    if was!=payload:
        assert was==prefix,'already recorded; do not overwrite'
        with out.open('ab') as fh:fh.write(payload[len(prefix):])
    assert out.read_bytes()==payload
    print('Source and corrected numeric traces, power receipts, independent replays and verifier scope recount PASS')
    print(receipt.splitlines()[-1]);print('output',len(payload),'bytes',H(payload))
