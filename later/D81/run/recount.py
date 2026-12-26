"""Independent from-scratch check on the sealed corpus: no analysis/model imports.
Separately tokenizes stanzas, matches neighbouring line ends, and sums all non-diagonal cells explicitly.
"""
import re, json, gzip, sys, math
from collections import Counter
from pathlib import Path

TARGET=set('信盡音新心今金雲親君琴尋')
TRIAD=set('君音心')
SPLIT=re.compile('[。？！\n]')
PUNCT=str.maketrans('','',' ，')

def check(src):
    left,right,hist=Counter(),Counter(),Counter()
    ident=tot=complete=idx=0
    with gzip.open(src,'rt',encoding='utf8') as f:
        for idx,line in enumerate(f,1):
            poem=json.loads(line)
            assert len(poem)==81 and poem.startswith('~') and '＊' not in poem
            # Internal tildes function as a hard terminator for the previous stanza.
            stanzas=poem.translate(PUNCT).split('~')[1:]
            used=set()
            for j,st in enumerate(stanzas):
                terms=SPLIT.split(st)
                if j==len(stanzas)-1: terms.pop()
                chars=[q[-1] for q in terms if q]
                complete+=len(chars)
                for a,b in zip(chars,chars[1:]):
                    tot+=1
                    if a==b:
                        ident+=1; continue
                    key=frozenset([a,b])
                    if key in used: continue
                    used.add(key); left[a]+=1; right[b]+=1
                    if key<=TARGET: hist[key]+=1
    n=sum(left.values())
    den=sum(x*y for a,x in left.items() for b,y in right.items() if a!=b)
    def measure(k):
        h=sum(v for chars,v in hist.items() if len(chars & TRIAD)==k)
        prod=sum(left[a]*right[b] for a in TARGET for b in TARGET if a!=b and len({a,b}&TRIAD)==k)
        return [h,n*prod/den]
    parts=[measure(k) for k in range(3)]
    return dict(poems=idx,lines=complete,adjacent=tot,identical=ident,N=n,hits=sum(hist.values()),E=sum(x[1] for x in parts),parts=parts)

if __name__=='__main__':
    result=check(Path('stock.jsonl.gz'))
    print(json.dumps(result,indent=2))
    ref=json.loads(Path('summary.json').read_text())
    assert all(result[k]==ref[k] for k in ('poems','lines','adjacent','identical','N','hits'))
    assert math.isclose(result['E'],ref['E'],rel_tol=1e-12)
    print('PASS: standalone census agrees with main result.')
