"""Post hoc wording audit for D98. Read-only source import for its exact implementation-specific gate only."""
import sys
sys.dont_write_bytecode=True
from fresh_pairs import root,sha,weight,expected,calibrate,txt,gzip,json,archive,split,rows,Counter,interval,Path
from contextlib import redirect_stdout
import io

def parts(r,arm):
    line=next(split(r[arm]),None)
    if line is None: return None,None,None,False,False
    w,s,*_=line
    return w,w[-1],s,w[-1] in '嗎呢誰',s=='？'

def quantify():
    print('Scope check post hoc',sha(Path('B_SCOPE.md')))
    for l,r in [('q','d'),('q','minusq'),('d','minusd')]:
        full=[(parts(d,l),parts(d,r)) for d in rows('U') if r in d]
        for subset,ab in [('all',full),('both complete',[(a,b) for a,b in full if a[0] and b[0]])]:
            n=len(ab);print('coupled comparison',l,r,subset,n)
            changed=[]
            for k,label in enumerate(['text','last','sign','lexical','？']):
                aa,bb=zip(*[(a[k],b[k]) for a,b in ab]); x=Counter(aa);y=Counter(bb)
                tv=sum((x-y).values())/n
                z=[int(u!=v) for u,v in zip(aa,bb)]; changed.append(z)
                print(label,'different',sum(z),'paired discordance percent',interval(z)[0], 'empirical marginal TV (not bias corrected)', f'{tv:.5f}' if k!=0 else 'omit (sparsity)')
                if k in (3,4):print('gains',sum(a and not b for a,b in zip(aa,bb)),'losses',sum(b and not a for a,b in zip(aa,bb)))
            a,b,c,d,e=changed; anydiff=sum(x or y for x,y in zip(a,c));punconly=anydiff-sum(a)
            print('words or delimiter changed',anydiff,'only punctuation',punconly, f'{100*punconly/anydiff:.3f}%','only words',anydiff-sum(c),'both',sum(x and y for x,y in zip(a,c)))
            print('discordance pp: words minus sign',interval([x-y for x,y in zip(a,c)])[0],'last minus sign',interval([x-y for x,y in zip(b,c)])[0])
            print('delta next ？ minus delta next lexical Q pp',interval([int(a[4])-int(b[4])-int(a[3])+int(b[3]) for a,b in ab])[0])

def reference_gate():
    m=calibrate();sys.path.insert(0,str(root.resolve()))
    import circuit
    assert Path(circuit.__file__).resolve()==(root/'circuit.py').resolve() and sha(root/'circuit.py') in txt
    with gzip.open(archive,'rt') as f: beginnings=[json.loads(next(f)) for _ in range(122)]
    z=io.StringIO()
    with redirect_stdout(z):circuit.Tail(m).check(beginnings)
    print(z.getvalue()); assert z.getvalue().strip() in txt
    assert sha(weight)==expected
    print('reader gate exactly replayed; weights END',sha(weight))

if __name__=='__main__':
    with open('fresh_scope.txt','w',buffering=1) as f:
        sys.stdout=f;quantify();reference_gate();print('scope checks complete')
