"""Post hoc arithmetic from rounded output, not another experiment. dpy contrasts.py"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from decimal import Decimal as D
from hashlib import sha256
import re, csv, math

p=Path('output.txt')
bar='===== POST HOC ARITHMETIC'
raw=p.read_bytes()
s=raw.decode('utf8')
primary=s.partition('\n'+bar)[0]
assert primary.endswith('hashes unchanged.\n') and 'ALL NUMERICAL GATES PASS' in primary
rows=primary.splitlines()
append=[]
def emit(*fields): append.append(' '.join(map(str,fields)))
def one(begin):
    found=[row for row in rows if row.startswith(begin)]
    assert len(found)==1,(begin,found)
    return found[0]
def nums(begin):
    return [D(x) for x in re.findall(r'[+-]?\d+(?:\.\d+)?',one(begin)[len(begin):])]
def n(tag): return int(one(tag+' periods ').split()[2])
def data(tag,arm):
    row=one(tag+' '+arm+' ').split()
    # label, arm, P, B, [lo, hi], raw B, opening, all, g*all, opening diff, [lo, hi]
    return [D(row[2].rstrip('%')),D(row[3]),*map(D,row[6:10])]

def main():
    emit(bar,'(rounded primary means; descriptive only) =====')
    emit('Registered output before addendum sha256',sha256(primary.encode()).hexdigest())
    emit('Reproduction: dpy analyze.py then dpy contrasts.py. POSTHOC.md sha256',sha256(Path('POSTHOC.md').read_bytes()).hexdigest())
    groups=['prompt','Y','X']
    assert sum(n(k) for k in groups)==n('E')
    for arm in ['stock','U','P','R','tilt']:
        for i,ref in enumerate(data('E',arm)):
            mean=sum(n(k)*data(k,arm)[i] for k in groups)/n('E')
            tol=D('0.0001') if i<3 else D('0.00001')
            assert abs(mean-ref)<=tol,(arm,i,mean,ref)
    emit('E split recomposes all arms within displayed precision.')
    for key in ['matched','strict']:
        with open(key+'-cells.tsv') as f: cells=list(csv.DictReader(f,delimiter='\t'))
        assert len({(r['t'],r['K']) for r in cells})==len(cells)
        assert min(min(int(r['nY']),int(r['nO'])) for r in cells)>=4
        def harmonic(r): return 1/(1/int(r['nY'])+1/int(r['nO']))
        normal=sum(map(harmonic,cells))
        assert sum(int(r['nY']) for r in cells)==n(key+'-Y')
        assert sum(int(r['nO']) for r in cells)==n(key+'-O')
        for r in cells: assert math.isclose(float(r['weight']),harmonic(r)/normal,rel_tol=1e-12)
        for var in ['t','K']:
            mean=sum(float(r['weight'])*float(r[var]) for r in cells)
            for suffix in ['Y','O']:
                fields=one(key+'-'+suffix+' periods ').split()
                assert abs(float(fields[fields.index(var)+1])-mean)<.000051,(key,var,mean)
        emit(key,'cells verified',len(cells),'both counts >=4, identical harmonic weights, overlap means match.')
    A,B='C-main','C-prior'
    small=n(A)-n(B)
    assert small==int(one('C swap inventory').split()[-1])
    emit('POSTHOC complement: no other earlier 。~ within C-main; periods',small)
    for arm in ['stock','swap','prompt','Han']:
        def point(k):
            prefix=k+' '+arm+' '
            values=[line.split()[2] for line in rows if line.startswith(prefix) and line.split()[2][0] in '+-']
            assert len(values)==1
            return D(values[0])
        avg=(n(A)*point(A)-n(B)*point(B))/small
        err=(n(A)+n(B))*D('.000005')/small
        assert err<D('.00004')
        emit('no-prior',arm,'B pp approx',f'{avg:+.3f}','(including display rounding error <0.001 pp)')
        if arm!='stock':
            def counts(k): return [int(i) for i in one(k+' '+arm+' individual positives lost ').split()[5].split('/')]
            num,den=[a-b for a,b in zip(counts(A),counts(B))]
            emit('no-prior',arm,'positives lost',f'{num}/{den}',f'{100*num/den:.3f}%')
    for tag in ['matched','strict']:
        def accounting(group):
            p,b,rawb,op,anymark,credit=data(tag+'-'+group,'stock')
            return [100*credit,100*credit-rawb,rawb,b-rawb,b]
        a=accounting('Y'); b=accounting('O'); delta=[x-y for x,y in zip(a,b)]
        emit('POSTHOC',tag,'stock: incoming - displaced = raw B; add mask+temperature change for B (pp)')
        for g,vals in [('Y',a),('O',b),('Y-O',delta)]:
            emit(tag,g,'accounting approx',*['%+.4f'%v for v in vals])
        assert abs(nums(tag+' Y-O stock B pp ')[0]-delta[-1])<=D('0.00015')
    # Incoming gap rounding <=2*100*.000005; displaced adds <=2*.00005.
    emit('Component means and differences use printed means; rounding uncertainty <0.002 pp per displayed component.')
    emit('END ARITHMETIC; no model access, no new tests or verdict change.')
    target=primary+'\n'+'\n'.join(append)+'\n'
    if s==primary:
        with p.open('a',encoding='utf8') as f: f.write(target[len(primary):])
    assert p.read_text()==target
    print('\n'.join(append))
if __name__=='__main__': main()
