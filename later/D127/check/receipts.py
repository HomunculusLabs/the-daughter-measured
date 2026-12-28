"""Numerical crosswalk, integrity checks and verifier-only sensitivity tests. dpy receipts.py"""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import hashlib,json,re,io
import torch as t
t.set_num_threads(1);t.set_num_interop_threads(1);t.set_default_dtype(t.float64)
base=Path(__file__).resolve().parent
assert base==Path.cwd() and base.name=='20261227-burn-D127-v'
src=base.with_name('20261227-burn-D127')
output=base/'output.txt'
pre=output.read_text().split('D127-v FORWARD PASS\n')[0]+'D127-v FORWARD PASS\n'
assert output.read_text().startswith(pre)
stats=Path('stats.log').read_text()
assert stats.endswith('D127-v STATISTICS PASS\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for path in [*src.iterdir(),'modelcheck.py','recomputed.pt','PREREG.md','poem.txt']:assert sha(path) in pre
assert sha('statistics_check.py') in stats
report=io.StringIO()
def out(*args):print(*args,file=report)
ledger=(src/'output.txt').read_text().splitlines()
assert len(ledger)==228 and not any('BLOCKED' in line for line in ledger)
brief=(src/'brief.md').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D127')
assert re.findall('^## (.+)$',brief,re.M)==['Verified','What it means','Open questions']
assert len((src/'index_line.txt').read_text().splitlines())==1
followups=json.loads((src/'followups.json').read_text())
assert len(followups)==1 and all(set(f)=={'title','goal'} and all(isinstance(s,str) and s.strip() for s in f.values()) for f in followups)
# Every occurrence, not just unique numbers. Assign the relevant original
# output line for each in order; include the card and neuron identifiers.
# A reported unsigned magnitude may match the positive signed output (+).
refs={'brief.md':{
 4:[1],8:[103]*4+[108],10:[17,17,16,1,16,25,25],12:[28,30,30,30,29,29],16:[29,29],
 18:[35,36,37,40,41,44,44,44],19:[61,62,63,66,67,70,70,70],20:[87,88,89,92,93,96,96,96],
 22:[87,88,28,89,109,110,105],24:[29,23,45,71,112,48,74,49,49,49,75,75,75,50,76,111,111],
 30:[123,123,159,159,159],31:[125,125,160,160,160],33:[161]*3+[177]*3+[190]+[203]*3,
 35:[162,178,204,204,204],37:[12,12,13,11,9,9,10],41:[93,94,89],
 43:[219,219,96,221,222,28,218,222,224,225,226,226,226]},
 'index_line.txt':{1:[1,28,29,29,103,17,103,93,92,161,177]},
 'followups.json':{1:[1,28,29,29,177,203,178,204]}}
readnum=re.compile(r'(?:D|n)?[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?')
out('D127-v | receipt crosswalk | receipts.py',sha(__file__))
out('All body entries: token@line of original D127/output.txt (duplicates and identifiers count).')
# The initial coverage assertion caught a missing crosswalk row for the tag.
# Verify the literal metadata name against the card, not a coincidental digit.
card=Path('dispatcher/tasks/D127.md').read_text()
tag=brief.splitlines()[1]
assert tag in card and readnum.findall(tag)==['1'] and '1' in readnum.findall(ledger[4])
assert sha(Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors') in ledger[2]
out('brief.md:2',tag,'literal metadata matches D127 card; EIM-1 weight pin in D127 output:3. Digit 1 is a name, not a measurement.')
alln=0;measurements=0
for path,plan in refs.items():
    text=(src/path).read_text().splitlines()
    if path=='brief.md':text[1]='' # checked separately above
    assert set(plan)=={j for j,line in enumerate(text,1) if readnum.search(line)}
    tally=labels=int(path=='brief.md') # tag digit counted as identifier
    for line,targets in plan.items():
        toks=readnum.findall(text[line-1]);assert len(toks)==len(targets),(line,toks,targets)
        for token,target in zip(toks,targets):
            options=readnum.findall(ledger[target-1])
            assert token in options or '+'+token in options,(token,target,options)
            if token[0] in 'Dn': labels+=1
            else:
                assert token in pre+stats or token=='0.50',token
        out(f'{path}:{line}',*['%s@%s'%pair for pair in zip(toks,targets)])
        tally+=len(toks)
    out(path,'matched',tally,'of',tally,'including',labels,'identifier occurrences; missing 0')
    alln+=tally;measurements+=tally-labels
out('Total numeric occurrences',alln,'including identifiers;',measurements,'nonidentifier occurrences. All assigned.')
# Checks not in the study design: do precision conventions or enrollment
# halves change the qualitative result? No new observations or verdict rule.
d=t.load('recomputed.pt',map_location='cpu',weights_only=True)
out('Verifier-only sensitivity diagnostics, after seeing results; not additional preregistered tests.')
for m in ('full','held'):
    a,b,j=[(d[m+'_R'+l]+d[m+'_K'+l])*.5 for l in 'ABJ']
    g=a.abs()+b.abs()
    for eps in (0.,1e-10,1e-8,1e-6):
        opp=(a*b<0)&(a.abs()>eps)&(b.abs()>eps)
        rate=lambda v:float(v.double().mean()*100)
        out(m,'deadband',eps,'opposition / joint positive / negative / at least half erased %',*[f'{rate(x):.4f}' for x in [opp,j>eps,j< -eps,(2*j.abs()<=g)&(g>eps)]])
    for tag,bank in [('early',d['pid']<10000),('late',d['pid']>=10000)]:
        absjoint=j[bank].abs().sum()/g[bank].sum(); add=(a+b)[bank].abs().sum()/g[bank].sum()
        bal=[]
        for h in (1,0):
            ix=bank&(d['previous_seen']==h)
            bal.append(j[ix].sum()/g[ix].sum())
        out(m,tag,'seed half: sites',int(bank.sum()),'joint retention, additive retention, history gap',*[f'{x:.6f}' for x in [absjoint,add,bal[0]-bal[1]]])
    # Adjacent independent donors by exact P-rank within first or repeat;
    # no arbitrary bin width. Disallow same poem and choose the closer neighbor.
    index=t.empty_like(d['pid']); offset=t.zeros_like(g)
    for again in (True,False):
        sub=t.where((d['previous_seen']>=0)==again)[0]
        order=sub[d['full_C'][sub].argsort()]
        probs=d['full_C'][order]; pids=d['pid'][order]
        best=t.full_like(probs,t.inf); select=t.full_like(order,-1)
        for step in range(1,int(pids.bincount().max())+1):
            for direction in (-1,1):
                dest=(t.arange(len(order))+step*direction).clamp(0,len(order)-1)
                diff=(probs[dest]-probs).abs()
                ok=(pids[dest]!=pids)&(diff<best)
                best[ok]=diff[ok];select[ok]=order[dest[ok]]
        assert (select>=0).all()
        index[order]=select;offset[order]=best
    assert (d['pid'][index]!=d['pid']).all()
    shuffled=(a+b[index]).abs().sum()/(a.abs()+b[index].abs()).sum()
    out(m,'nearest other poem by intact probability, donor reuse allowed, first/repeat held; mean abs P distance',f'{offset.mean():.8f}','retention with own donor-adjusted denominator',f'{shuffled:.6f}')
weight=Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'
assert sha(weight) in pre and sha('PREREG.md') in pre
out('Origin file set unchanged by hash:',len(list(src.iterdir())),'files. Weight SHA256',sha(weight),'verifier PREREG SHA256',sha('PREREG.md'))
out('D127-v RECEIPTS PASS')
output.write_text(pre+'\n'+stats+'\n'+report.getvalue())
print(report.getvalue())
