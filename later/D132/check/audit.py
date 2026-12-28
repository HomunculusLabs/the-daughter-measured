"""D132-v: independently resummarize double-checked ledgers and bind printed claims to their sources."""
import sys
sys.dont_write_bytecode=True
from inputs import *
lines=['']+txt('output.txt').splitlines()
article=['']+txt('brief.md').splitlines()

def numeric(line):return re.findall(r'L\d+[nH]\d+|D\d+|SHA256|[+-]?\d+(?:\.\d+)?(?:e-?\d+)?',line,re.I)

def link(doc,fragment,ref):
    if doc=='brief.md:2':
        assert fragment=='tags: [daughter-eim1, brief, runner-astra]' and 'EIM-1' in lines[1]
        print(doc,'=> model identifier daughter-eim1 is the campaign tag for EIM-1 (output line 1)')
        return 1
    numbers=numeric(fragment);evidence=[tok.lower() for i in ref for tok in numeric(lines[i])]
    if not numbers:return 0
    for n in numbers:
        if n in ('27.9429','62.8451') and doc=='brief.md:44':
            assert f'Nword +27.9429' in lines[298] and f'Tword +62.8451' in lines[298]
        else:assert n.lower() in evidence,(doc,n,ref)
    print(doc,'=> output lines',','.join(map(str,ref)),'claims:',*numbers)
    return len(numbers)

def crosswalk():
    print('=== Exact receipt crosswalk in D132/output.txt (includes IDs) ===')
    refs={2:[1],4:[1],10:[44],12:[6,9],16:[55],17:[58],18:[61],19:[64],20:[67],22:[44,46,48,58,61],26:[8,15,42,44],28:[46,71,73,76,77],29:[48,140,141,148],30:[152,153,154,198,201],34:[46,108,109,110],36:[48,113,114,145,147],38:[1,165,167,172,177,178,179,180,181,185,186,187],42:[190,192,196,210,216,222,228],44:[233,239,240,246,295,298,301,304,305,306],48:[1,13,18,19,21,22,23,24,28,248,260,261,262,308]}
    total=sum(link('brief.md:'+str(i),s,refs.get(i,[])) for i,s in enumerate(article))
    print('brief numeric/id tokens linked',total)
    link('index_line.txt',txt('index_line.txt'),[1,46,48,55,61,67,108,140,141,148]);link('followups.json',txt('followups.json'),[1,304,305,306])
    assert 'PARTIALLY SUPPORTED' in txt('index_line.txt') and 'PARTIALLY SUPPORTED' in article[10]
    assert 'uncondY -' in lines[305] and 'uncondY +' in lines[306]
    for key in [13,18,19,21,22,23,24,28,260,262,298,301,304,305,306]:print('D132 source',key,lines[key])
    print('The printed floating-point gate maxima are D132 implementation receipts, not claimed as this verifier’s maxima.')

def resample(tag,seed):
    rows=readrows(tag);cols=list(rows[0])[1:];n=len(rows)
    x=t.tensor([[float(r[key]) for key in cols] for r in rows])
    # Generate a whole resample at once, map via multiplicities; bootstrap column 0 is not a sample.
    gen=rng(seed);blocks=[]
    for _ in range(2000):blocks.append(t.bincount(t.randint(n,(n,),generator=gen),minlength=n))
    bs=t.vstack((x.mean(0),t.stack(blocks).double().div_(n)@x)).T
    print(tag,'seed',seed,'paired pages',n,'diagnostics',len(cols))
    return dict(zip(cols,bs)),dict(zip(cols,x.T))

def stat(x,a=.05):
    # Linear interpolation of sorted resample mean order statistics.
    b=x[1:].sort().values
    def quant(p):
        q=(len(b)-1)*p;j=int(q)
        return float(b[j]+(b[j+1]-b[j])*(q-j))
    return float(x[0]),quant(a/2),quant(1-a/2)

def fmt(x,a=.05):return '%+.4f [%+.4f, %+.4f]'%stat(x,a)
verified=[]
def verify(i,*parts,show=False):
    for part in parts:assert part in lines[i],(i,part,lines[i])
    verified.append(i)
    if show:print('recalculated =>',i,*parts)

def summaries():
    print('=== Recompute page statistics, including every quantitative contrast in the brief ===')
    bs,raw=resample('primary',13203)
    assert stat(bs['0:matched.I'])[1]>5 and stat(bs['0:matched.Y'])[1]>0
    verify(45,'True','I '+fmt(bs['0:matched.I']),'Y '+fmt(bs['0:matched.Y']),show=True)
    for j,ix,answer in [(1,46,'SUPPORTED'),(5,48,'REFUTED')]:
        name=f'{j}:matched.Y';x=bs[name];s=raw[name]
        dev=float(s.std());sem=dev/(len(s)**.5);mid,low,high=stat(x,.025)
        assert ('SUPPORTED' if low>1 else 'REFUTED' if high<1 else 'UNRESOLVED')==answer
        verify(ix,'97.5%',fmt(x,.025),'SD %.4f SE %.4f approx80_shift %.4f'%(dev,sem,sem*(2.24+.84)),answer,show=True)
        verify(ix+1,fmt(x-x[0]+2,.025),'SUPPORTED')
        print(f'  97.5% half-width target approx {2.24*sem:.4f}; attained SE, gap from +1.00 (SE units): {sem:.4f}, {(mid-1)/sem:+.3f}')
    literal=bs['1:literal.Y']-bs['1:matched.Y']/2
    verify(50,'SUPPORTED',fmt(literal),show=True); assert stat(literal)[1]>0
    for i in [*range(53,68),*range(71,103),*range(105,136)]:
        token,which=lines[i].split()[:2]; k=int(token[2:]);key=str(k)+':'+which
        if which=='weight':
            verify(i,'T '+fmt(bs[f'{k}:meanWeightT']),'N '+fmt(bs[f'{k}:meanWeightN']),'TV '+fmt(bs[f'{k}:historyTVproxy']))
            continue
        measures=['Y','I','P']+(['IvsP','rawI','rawP','word','InonP','InoNames'] if i<68 else [])
        verify(i,*[suffix+' '+fmt(bs[key+'.'+suffix]) for suffix in measures],show=i in (55,58,61,64,67,71,73,76,77,108,109,110,113,114))
    for i in range(137,150):
        name=lines[i].split()[1];avg=t.stack([bs[str(k)+':'+name] for k in (2,3,4)]).mean(0)
        assert (avg-bs['5:'+name]).abs().max()<1e-8
        verify(i,name+' '+fmt(avg),show=True)
    for i in range(152,164):
        key=lines[i].split()[0][2:]+':'+lines[i].split()[1];weight=bs[key+'.p']
        verify(i,key.split(':')[1]+' weight '+fmt(weight),*[metric+' '+fmt(bs[key+'.'+metric]/weight) for metric in 'YIP'],show=i<=155)
    patch,_=resample('patch',13204)
    for i in range(167,182):
        k,name=lines[i].split()[:2];key=k[2:]+':'+name
        values=[]
        for metric in ['Y','I']:
            loss,resc=[patch[key+'.'+what+'.'+metric] for what in ['loss','rescue']]
            values.append(name+' '+metric+' score '+fmt((loss+resc)/2)+' loss %+.4f rescue %+.4f'%(loss[0],resc[0]) if metric=='Y' else metric+' score '+fmt((loss+resc)/2)+' loss %+.4f rescue %+.4f'%(loss[0],resc[0]))
        verify(i,*values,show=i in [167,172,*range(177,182)])
    for i in range(182,188):
        k,name=lines[i].split()[:2];a,b=[patch[k[2:]+':'+name+'.'+h+'.activation'] for h in 'TN']
        verify(i,'%s ReLU means T %.6f N %.6f difference '%(name,a[0],b[0])+fmt(a-b),show=i>=185)
    for label,seed,first,last in [('four',13205,191,232),('naturalT',13206,234,239),('naturalN',13207,241,246)]:
        stats,_=resample(label,seed)
        for i in range(first,last+1):
            k,name=lines[i].split()[:2];dist=k[2:]
            if dist=='2-4':
                values=[name+' Y '+fmt(sum(stats[f'{j}:{name}.Y'] for j in (2,3,4))/3)]
            else:values=[field+' '+fmt(stats[dist+':'+name+'.'+field]) for field in ['Y','I','P','IvsP']]
            verify(i,k,name,*values,show=i in (192,196,198,201,210,216,222,228,239,246))
    print('registered summary lines rechecked',len(set(verified)))

def run():
    print('D132-v independent same-engine check, 2026-12-27 EST')
    first=Path('input-log.txt').read_text();second=Path('rerun-log.txt').read_text();assert 'INPUT CHECK COMPLETE' in first and 'MODEL CHECK COMPLETE' in second
    for path in RUN.iterdir():assert digest(path) in first
    print(first,second,sep='')
    ledgers=re.findall(r'independent check (\w+) ledger values (\d+) max difference ([0-9.e+-]+)',second)
    assert len(ledgers)==5
    print('totals',len(ledgers),'metric ledgers;',sum(int(x[1]) for x in ledgers),'numeric fields besides seeds; max abs error',max(float(x[2]) for x in ledgers))
    print('histories',sizes['main']*12,'replayed draws',sizes['main']*12*4,'sign sources',2**3)
    crosswalk();summaries();weightcheck()
    print('D132 PARTIALLY SUPPORTED: survival SUPPORTED, sustained REFUTED at +1.00, literal bet SUPPORTED.')
    print('AUDIT COMPLETE')
if __name__=='__main__':
    import contextlib,io
    f=io.StringIO()
    with contextlib.redirect_stdout(f):run()
    Path('output.txt').write_text(f.getvalue())
    print(f.getvalue().split('=== Exact receipt')[1])
