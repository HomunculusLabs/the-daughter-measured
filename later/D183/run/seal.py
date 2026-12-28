"""Validate records before any aggregation. Answers in eyea/r[1-8].txt = contiguous A/B grouped by spaces."""
import sys
sys.dont_write_bytecode=True
from design import *

def direct():
    votes=[]
    for j in range(1,9):
        labels=P(f'eyea/r{j}.txt').read_text().split()
        assert len(labels)==4 and all(re.fullmatch('[AB]{6}',s) for s in labels),j
        votes.extend(''.join(labels))
    assert len(votes)==192
    return votes

def parse(k):
    rows=[]
    for j,t in enumerate(P(f'cpu{k}/responses.txt').read_text().splitlines(),1):
        i,y,s=t.split(); assert int(i)==j and y==('A' if float(s)>=0 else 'B')
        rows.append((y,float(s)))
    assert len(rows)==N
    return rows

if __name__=='__main__':
    assert check('freeze.lock')<check('generation.lock')
    fs=['generation.lock','seal.py']
    for k in '123':
        f=f'cpu{k}/reader.lock'; r=read(f)
        for file,h in r['files'].items(): assert sha(file)==h
        print('statistical',k,len(parse(k)),r['start'],r['end']); fs.append(f)
    print('single informed direct worker',len(direct()))
    seal('answers.lock',fs+[f'eyea/r{j}.txt' for j in range(1,9)])
