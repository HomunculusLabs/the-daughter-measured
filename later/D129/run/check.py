"""Mechanical artifact, registered-output and numeric receipt checks; not a reviewer or additional inference."""
import sys
sys.dont_write_bytecode=True
import re, json, gzip, hashlib, math
from pathlib import Path

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    output=Path('output.txt').read_text(); receipts=[]
    for name in ('PREREG.md','brief.md','analyze.py','output.txt','index_line.txt','poem.txt'):
        assert Path(name).stat().st_size>0
    brief=Path('brief.md').read_text()
    assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D129')
    assert [s for s in brief.splitlines() if s.startswith('## ')]==['## Verified','## What it means','## Open questions']
    assert len(Path('index_line.txt').read_text().splitlines())==1
    goals=json.loads(Path('followups.json').read_text()); assert len(goals)<=2 and all(set(q)=={'title','goal'} for q in goals)
    for name in ('brief.md','index_line.txt','followups.json'):
        nums=re.findall(r'[+-]?[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?(?:e[-+]?[0-9]+)?%?',Path(name).read_text())
        missing=[n for n in nums if n not in output]; assert not missing,(name,missing)
        receipts.append(f'{name}: {len(nums)}/{len(nums)} numeric occurrences found in output.txt')
    locks=json.loads(Path('measure.lock').read_text())
    assert all(sha(p)==v for p,v in locks.items())
    assert all(sha(p) in output for p in ['PREREG.md','analyze.py','display.py','measures.json.gz','stock.jsonl.gz','~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'])
    assert 'D129 COMPLETE' in output and 'DECISIONS reciprocal gain: SUPPORTED | line-end enhancement: NOT ESTABLISHED' in output
    receipts.append('Registration, measurement manifest, weights and final statistics hashes matched.')
    with gzip.open('measures.json.gz','rt') as f: r=json.load(f)
    with gzip.open('stock.jsonl.gz','rt') as f: text=[json.loads(x) for x in f]
    slots=r['slots']; n=r['n']; pages=r['data']; groups=['音君心新今金盡雲琴親信尋','夢聲生風等曾更疼成能燈冷逢']
    for index,x in enumerate(slots):
        s=text[x['poem']]; p=s[:x['slot']]; cue=s[x['cue']]; way=x['way']
        cross,same,a,b=[r['vocabulary'][k] for k in x['donors']]
        assert cue!=same and cue in groups[way] and same in groups[way] and cross in groups[1-way] and not {a,b}.intersection(''.join(groups))
        assert x['slot'] in x['han'] and x['slot']>x['cue'] and '~' not in p[x['cue']:]
        for col,k in enumerate((1-way,way)):
            candidates=set(groups[k])-{cue,same,cross}
            eligible=[len(candidates),len(candidates-set(p)),len(candidates.intersection(p))]
            assert eligible==[row[col] for row in r['counts'][index]]
    assert len({x['poem'] for x in slots[:n]})==n
    pair_poems=set()
    for e,i,prev in r['matches']:
        x,y=slots[e],slots[i]
        for z in x,y:
            assert z['poem'] not in pair_poems; pair_poems.add(z['poem'])
        assert e<n<=i and x['slot']==x['han'][-1] and y['slot']!=y['han'][-1]
        def key(t):
            s=text[t['poem']]; a=t['cue']; b=t['slot']
            return b-a,s[a:t['han'][0]],t['han'].index(b),t['donors']
        assert key(x)==key(y)
    receipts.append('Candidate identities, eligibility counts, prefix boundaries and disjoint match keys agree with saved corpus.')
    def g(index,sub,base=0):
        row=pages[index][0][sub]; dc,oc=row[1]; ds,os=row[base]
        if min(dc,oc,ds,os)==0: return None
        return math.log((dc/oc)/(ds/os))
    def avg(seq): return math.fsum(seq)/len(seq)
    for sub in range(3):
        for base in (0,2,3):
            directions=[]; delta=[]
            for w in (0,1):
                x=[g(i,sub,base) for i in range(n) if slots[i]['way']==w]
                val=avg([z for z in x if z is not None]); directions.append(val)
                assert f'{math.exp(val):.7f}' in output
                contrasts=[g(e,sub,base)-g(i,sub,base) for e,i,_ in r['matches'] if slots[e]['way']==w and g(e,sub,base)!=None and g(i,sub,base)!=None]
                delta.append(avg(contrasts))
            for z in [avg(directions),*delta,avg(delta)]: assert f'{math.exp(z):.7f}' in output
    receipts.append('Paired cross/stock, cross/same, cross/unrelated gains for all/unseen/seen and matched premiums recomputed from saved probabilities using scalar math.')
    msg='\n'.join(receipts)+'\nAll mechanical checks passed.\n'
    print(msg,end=''); Path('checks.txt').write_text(msg)

if __name__=='__main__': main()
