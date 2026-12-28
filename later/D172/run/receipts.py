"""Mechanical artifact, number and quote checks; run last via dpy receipts.py."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib,json,re
from collections import Counter

def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def check():
    out=Path('output.txt').read_text(); lines=out.splitlines()
    assert 'PASS pinned inputs and weights unchanged; complete' in out and lines[-1].startswith('PASS end addendum')
    assert sha('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors')=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    for path in ['PREREG.md','analyze.py','audit.py','addendum.py','cells.tsv.gz','audit.tsv','after.tsv','panel.jsonl','poem.txt','elicited.jsonl']:
        h=sha(path); assert h in out,(path,h)
        print(path,'matches',h)
    brief=Path('brief.md').read_text(); ix=Path('index_line.txt').read_text()
    assert len(ix.splitlines())==1 and brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D172')
    assert re.findall('^## (.+)$',brief,re.M)==['Verified','What it means','Open questions']
    assert len(json.loads(Path('followups.json').read_text()))<=2
    assert brief.count('`')%2==0
    for s in brief.split('`')[1::2]:
        if re.search('[一-鿿]',s): assert s in out,s
    for key,text in [('brief',brief),('index',ix)]:
        hits={}; missing=[]
        values=re.findall(r'D\d+|[+-]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?:/\d+)?%?',text)
        for token in dict.fromkeys(values):
            n=next((j for j,row in enumerate(lines,1) if token in row),None)
            if n is None: missing.append(token)
            else: hits[token]=n
        print(key,'number occurrences',len(values),'unique',len(set(values)),'missing',missing)
        print(' '.join(f'{k}:L{n}' for k,n in hits.items()))
        assert not missing
        assert 'PARTIALLY SUPPORTED' in text and '1/4' in text and '1/4 PARTIALLY SUPPORTED' in out
    for row in brief.splitlines():
        if not row.startswith('|') or '%' not in row: continue
        name,e,stop,time,noun,q=[s.strip() for s in row.strip('|').split('|')]; k={'Blank':'blank','Trio':'N'}.get(name,name)
        r=next(x for x in lines if x.startswith(f'arm stock 想 {k} ')).split('|')
        u=next(x for x in lines if x.startswith(f'extra stock 想 {k} j ')).split()
        assert [e,stop,time,noun,q]==[r[0].split()[5],r[1].split()[0],u[13],r[1].split()[3],r[2].split()[0]],name
        print('table matches stock arm',k)
    print('PASS files, numbers, quotes and table cells')
if __name__=='__main__': check()
