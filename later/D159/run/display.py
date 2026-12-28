"""Post-stats formatting for the brief; no model sampling or new search."""
import sys
sys.dont_write_bytecode=True
import ast, re, math
from analyze import Path,sha,Tee,guards

def main():
    out=Path('output.txt').read_text()
    assert 'stats complete' in out
    print('D159 display only: rounded from logged summary, source SHA256',sha('display.py'))
    for label in ['arm 7 貓 full','貓 top-200 PRIMARY','arm 8 貓 top-200','arm 5 幸 full','arm 6 幸 top-200']:
        line=next(s for s in out.splitlines() if s.startswith(label) and ' mean ' in s)
        p,lo,hi=map(float,re.search(r'mean (\S+) SE \S+ 95% \[([^,]+), ([^\]]+)\]',line).groups())
        digs=1 if p<1.e-7 else 0
        formatted=[f'{z*1.e9:,.{digs}f}' for z in (p,lo,hi)]
        print(label,'P',f'{p:.3g}','per billion',formatted[0],f'[{formatted[1]}, {formatted[2]}]')
    for label,d in [('貓 PRIMARY',4),('幸',2)]:
        line=next(s for s in out.splitlines() if s.startswith(label+' ratio'))
        a,b,c=map(float,re.search(r'percent ([^%]+)% \[([^,]+), ([^\]]+)\]',line).groups())
        print(label,'retained',f'{a:.{d}f}% [{b:.{d}f}%, {c:.{d}f}%]')
    for label in ['月 full weighted','月 top-200 weighted']:
        line=next(s for s in out.splitlines() if s.startswith(label))
        a,b,c=(float(re.search(arg+r' (\S+)',line).group(1)) for arg in ['weighted','direct','unweighted'])
        print(label,'estimate',f'{a:.2%}','direct',f'{b:.2%}','omit survival',f'{c:.2%}')
    for line in out.splitlines():
        if line.startswith('integrated, subtract fixed constant'):
            print('largest share excluding exact constant',f"{float(re.search('max share ([^%]+)%',line).group(1)):.1f}%")
        if line.startswith('  cat draws 1..20 '): print('first 20 draws share',f'{float(line.split()[4][:-1]):.1f}%')
        if line.startswith('  fixed early '): print('exact part alone',f'{float(line.split()[2]):.3g}')
    for row in Path('incidental-8.tsv').read_text().splitlines()[1:]:
        i,br,s,anc,cat,k,ranks=row.split('\t')
        if br=='False': print('verified alternative: sampled stem + hypothetical last 貓',ast.literal_eval(s),'ranks',ranks,'k',k)
    print('outside stats: display only; counts per billion are rescaled estimates, not a billion draws.')
    guards('DISPLAY END')

if __name__=='__main__':
    saved=sys.stdout
    with open('output.txt','a',buffering=1) as stream:
        sys.stdout=Tee(stream)
        try: main()
        finally: sys.stdout=saved
