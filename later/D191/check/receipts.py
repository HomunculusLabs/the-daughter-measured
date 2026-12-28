"""Separate source/brief ledger and roundoff check. No D191 main, file writes or chdir.
Only this verifier script uses D191 classes, to test its exact check ceilings;
all substantive computations were independently performed in analyze.py first.
"""
import sys
sys.dont_write_bytecode=True
import re, json, io, csv, hashlib, types
from pathlib import Path
from contextlib import redirect_stdout
sys.path.insert(0,str(Path.cwd().parents[1]/'tools'))
from common import load, WDIR, torch
run=Path('../20261227-burn-D191')
raw=(run/'output.txt').read_text(); lines=['']+raw.splitlines()
ours=Path('output.txt').read_text(); assert 'All independent numerical checks passed' in ours

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def inputs(): return {p:sha(p) for p in [Path(WDIR)/'model.safetensors',*run.iterdir()] if p.is_file()}

def ledger():
    # Map statements to the precise source lines that contain the measurements, not broad substring matches.
    maps={
      'brief.md':{2:[1],4:[1],8:[290],10:[303,304,193],16:[21],22:[30,168,190],23:[32,170,191],24:[34,172,192],25:[36,174,193],26:[23,161,194],28:[23,161,10,300,24,162],30:[163,164,167],34:[192,176],40:[199],41:[206],43:[208,201],47:[12,13,15,46],48:[149,150,160],49:[68,214,69,215,72,218,73,219,90,135],50:[78,224,295,299,287,10,222,221],51:[258,278]},
      'index_line.txt':{1:[290,21,23,161,150,174,168]},
      'followups.json':{4:[1,201,21],8:[1,167]}}
    pat=r'D\d+|L\d+H\d+|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:/\d+)?%?'
    for name,scope in maps.items():
        total=0
        for j,line in enumerate((run/name).read_text().splitlines(),1):
            tokens=re.findall(pat,line)
            if not tokens: continue
            total+=len(tokens); numbered=scope[j]; proof=[]
            for tok in tokens:
                matches=[i for i in numbered if re.search('(?<![0-9])'+re.escape(tok)+'(?![0-9])',lines[i])]
                assert matches,(name,j,tok,numbered)
                proof.append(tok+'@'+','.join(map(str,matches)))
            print(f'{name}:{j}',*proof)
        print(name,'numeric occurrences incl. identifiers:',total,'all mapped to source output')
    b=(run/'brief.md').read_text(); ix=(run/'index_line.txt').read_text(); f=json.loads((run/'followups.json').read_text())
    assert b.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D191') and re.findall('^## (.*)$',b,re.M)==['Verified','What it means','Open questions']
    assert len(ix.splitlines())==1 and len(f)<=2 and all(set(r)=={'goal','title'} for r in f)
    assert re.search(r'`(~[^`]+)` \(seed',b)[1] in lines[303]
    print('Format, one-line index, selected illustration, followup structure and premises: PASS')


def source_checks():
    # Load definitions via exec with __file__ pointing into verifier directory so HERE is private.
    # Do not call the writer, run(), matched(), fixed(), report() or main(). The audited tables
    # supply input strings and metadata only. Verify the provenance pin before loading.
    path=run/'analyze.py'; assert sha(path)=='559d8e251184af3df2f137732d697dab4b0e3b2afcd614990163da57987d6711'
    src=types.ModuleType('d191_checks'); src.__file__=str(Path.cwd()/'checks_only.py')
    exec(compile(path.read_text(),str(path),'exec'),src.__dict__)
    src.m=load(threads=1); src.m0=load(threads=1); src.W=src.m.W; src.DOT=src.m.id['。']
    src.m0.W[src.H+'.o']=torch.zeros_like(src.m0.W[src.H+'.o'])
    for name in ['short','long','matched']:
        with (run/(name+'.tsv')).open() as f:
            frames=[src.Frame(int(r['group']),int(r['source']),r['origin'],r['A'],r['B'],r['C']) for r in csv.DictReader(f,delimiter='\t')]
        for i in range(0,len(frames),16):
            ob=src.Batch(frames[i:i+16]); ob.checks(); ob.primary()
    for label,v in src.ERR.items():
        text=f'CHECK PASS {label} max_abs={v:.4e} batches {src.COUNTS[label]}'
        assert text in raw,(label,text)
    print('Additional source-code roundoff check:',len(src.ERR),'API, sham and primary check maxima reproduced at printed precision; stock/zero prefixes',src.COUNTS['crossed_rows'])
    print('Original arithmetic order: pre_first_sham_displacement_s2',format(src.ERR['pre_first_sham_displacement_s2'],'.4e'),'maximum over replayed gates',format(max(src.ERR.values()),'.4e'))
    assert src.COUNTS['crossed_rows']==6144
    assert max(src.ERR.values())==src.ERR['two_slot_log_odds'] and f'{max(src.ERR.values()):.4e}' in lines[278]
    assert max(float(s.split('max_abs=')[1].split()[0]) for s in lines if s.startswith('CHECK PASS '))==float(lines[278].split()[-1])

log=io.StringIO(); before=inputs()
assert all(h in ours for h in before.values())
with redirect_stdout(log):
    print('\nD191-v claim ledger (number@line in original D191/output.txt)')
    ledger(); source_checks()
    assert inputs()==before
    print('Source and receipt checks passed; D191 files and model unchanged sha256',sha(Path(WDIR)/'model.safetensors'))
with Path('output.txt').open('a') as f: f.write(log.getvalue())
print(log.getvalue())
