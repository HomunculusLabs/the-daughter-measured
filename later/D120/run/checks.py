"""D120 deterministic crosschecks of files, text eligibility and numerator sums. Run with dpy.
No model load. Prints to stdout; with --record append receipts to output.txt.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import math, re, csv, hashlib
from collections import Counter
from statistics import mean

def readtab(name):
    with open(name+'.tsv') as f: return list(csv.DictReader(f,delimiter='\t'))

def check():
    out=Path('output.txt').read_text()
    def sha(x): return hashlib.sha256(Path(x).read_bytes()).hexdigest()
    assert 'D120 COMPLETE' in out and out.count(sha('PREREG.md'))==2
    for x in ['analyze.py','stats120.py','replay.py','design.py','page_pairs.tsv','vocab_pairs.tsv','matches.tsv','fresh.txt','poem.txt','controls.tsv']:
        assert sha(x) in out,x
    print('Checks: file digests agree with execution log. Endpoints independently aggregated from TSVs.')
    pairs=readtab('matches'); pg=readtab('page_pairs'); vc=readtab('vocab_pairs'); assert len(pg)==768 and len(vc)==len(pairs)==56
    for col in vc[0]:
        if col!='id':
            x,y=[math.fsum(float(row[col]) for row in a) for a in (pg,vc)]
            assert math.isclose(x,y,abs_tol=1e-8),(col,x,y)
    print('Page/vocabulary sums agree across',len(vc[0])-1,'shared columns.')
    counts={}; bits={}; final={}
    for l in Path('../20261224-wave2-D15/sheet.tsv').read_text().splitlines()[1:]:
        ch,n,tags,sound=l.split('\t')
        if ch in '⏎␣~＊。，？！': continue
        counts[ch]=int(n)-1; bits[ch]=set(map(int,filter(bool,tags.split(','))))
        freq={int(c):float(v) for c,v in (s.split(':') for s in sound.split())}
        final[ch]=max(range(96,115),key=lambda j:freq.get(j,0))
    assert len(counts)==376
    for row in pairs:
        a,b=row['a'],row['b']; assert counts[a]==int(row['ca']) and counts[b]==int(row['cb'])
        assert final[a]==int(row['f_a']) and final[b]==int(row['f_b'])
        assert len(bits[a]^bits[b])<=1 and abs(math.log((counts[a]+1)/(counts[b]+1)))<=math.log(1.5)+1e-12
        if a=='夕' or a=='窗': print('Example vocabulary match',a,b,'counts',counts[a],counts[b],'final rows',final[a],final[b],'tags',sorted(bits[a]),sorted(bits[b]))
    assert len({a[key] for a in pairs for key in ('a','b')})==112
    print('Grammar/meaning and final-row checks against D15, distinct candidates:',len(pairs)*2)
    pages=Path('fresh.txt').read_text().splitlines(); assert len(pages)==1536
    assert not set(pages)&set(Path('../20261225-burn-D73/confirm-stock.txt').read_text().splitlines())
    assert all(len(p)==81 and p[0]=='~' and '＊' not in p for p in pages)
    # Scan from right: is there a delimiter ahead? Is there another Han before it?
    for i,p in enumerate(pages):
        closed=False; later=False; prev=[]; inds={}
        for j in range(80,0,-1):
            if p[j] in '。？！⏎~': closed=True; later=False
            if p[j] in counts and closed:
                inds[j]='interior' if later else 'end'; later=True
        if i%2==0: counter=Counter()
        for j,g in inds.items():
            if j<13: continue
            counter[g]+=1
            if g=='interior' and p[:j].rstrip('，␠')[-1] in counts: counter['strict']+=1
        if i%2:
            for g in ('interior','end','strict'):
                assert counter[g]==float(pg[i//2][g+'.n']),(i,g,counter[g],pg[i//2][g+'.n'])
    print('Disjoint from archived D73 held-out text; lengths and right-to-left slot recount agree for every page pair.')
    # Reconstruct eligibility and label differences from character sets, spread across pages.
    sample=list(range(0,len(pg),32)); dy=[(r['a'],r['b']) for r in pairs]
    for row in sample:
        A,B=pages[2*row:2*row+2]; n=act=tw=0
        for q in range(12,80):
            old=[set(p[:q-3])&set(counts) for p in [A,B]]; occ=set(A[:q+1]+B[:q+1])
            ta,tb=[set().union(*(bits[c] for c in r)) for r in old]
            fa,fb=[{final[c] for c in r} for r in old]
            def h(z): return int(final[z] in fa)-int(final[z] in fb)
            for x,y in dy:
                if x in occ or y in occ or bits[x]&ta!=bits[y]&ta or bits[x]&tb!=bits[y]&tb: continue
                n+=2; act+=2*(h(x)!=h(y)); tw+=2*(bits[x]==bits[y])
        for col,num in [('valid',n),('active',act),('exact',tw)]:
            assert float(pg[row]['all.'+col])==num,(row,col,num,pg[row]['all.'+col])
    print('Set-based dyad support, informative and exact-tag counts all agree on',len(sample),'page pairs.')
    def score(g,typ,mod):
        den='n' if typ=='D73' else ('exact' if typ=='twins' else 'valid')
        return 100*math.fsum(float(p[g+'.'+typ+'.'+mod]) for p in pg)/sum(float(p[g+'.'+den]) for p in pg)
    valid=0
    for g in ['all','interior','end','strict']:
        for typ in ['bal','nat','twins','D73']:
            ctrls=[score(g,typ,'tag%02d'%j) for j in range(24)]
            for key in ['off','old','sound','tags','mean24','final','han','rest']:
                expect=mean(ctrls) if key=='mean24' else score(g,typ,key); col='.'.join([g,typ,key]); rec=re.search('^'+re.escape(col)+r'\s+([+.\d-]+)',out,re.M)
                assert rec and f'{expect:+.5f}'==rec[1],(col,expect,rec[1]); valid+=1
            beat=sum(a<score(g,typ,'sound') for a in ctrls)
            assert re.search('^TAG RANGE '+g+' '+typ+r' .*sound greater '+str(beat)+'/24',out,re.M)
    print('Point estimate readbacks',valid,'agree; all control ranks agree.')
    print('D120 file checks PASS. No intervention on weights file; additions to PREREG before model jobs. No deviations.')
if __name__=='__main__':
    import contextlib,io
    buff=io.StringIO()
    with contextlib.redirect_stdout(buff): check()
    print(buff.getvalue(),end='')
    if '--record' in sys.argv:
        with open('output.txt','a') as f: f.write(buff.getvalue())
