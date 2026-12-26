"""D99-v. Independent implementation solely from PREREG.md and stock API."""
import sys
sys.dont_write_bytecode = True
import hashlib, itertools, math, statistics, functools, os
from pathlib import Path
from collections import defaultdict, Counter
HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
OTHER = HERE.with_name('20261225-burn-D99')
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
import common
import torch
pin = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
origreg = 'e6f8faa3479dc566fde65c1d60ff3a0a6d02da729fa91293a456d8d24c1c4970'

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def guard(phase):
    w = sha(Path(common.WDIR)/'model.safetensors')
    reg = sha(OTHER/'PREREG.md')
    print(phase, 'weights sha256', w, 'PREREG D99', reg, 'PREREG D99-v', sha('PREREG.md'))
    assert w == pin and reg == origreg

def placement():
    for s,r in zip('我你她他','你我你我'):
        for k,(vo,t) in enumerate(zip('寄信 買花 留酒 帶水 念詩 寫字 唱曲 點燈'.split(), ['', '', '', '', '聽','看','聽','看']),1):
            for name,c,w in [('VO','會',vo),('BA','把',vo[::-1])]:
                tail = '給'+r+t+'。'
                yield name,k,s,'~'+s+c+w+tail,'~'+s+c+w[::-1]+tail
        for k,(v,o) in enumerate(verbs,1):
            yield 'LE',k,s,f'~{s}{v}了{o}。',f'~{s}了{v}{o}。'
            yield 'MA',k,s,f'~{s}{v}{o}嗎？',f'~{s}{v}嗎{o}？'
        for k,n in enumerate('手很冷 心很暖 燈很亮 花開了 信來了 衣很舊 詩很美 夢很長'.split(),1):
            yield 'DE',k,s,f'~{s}的{n}。',f'~{s}{n[0]}的{n[1:]}。'
    for k,mn in enumerate('朵花 杯酒 盞燈 滴水 雙手 句詩 片葉 頁紙'.split(),1):
        for q in '一兩三四':
            yield 'NUM',k,q,f'~還有{q}{mn}。',f'~還有{mn[0]}{q}{mn[1]}。'
verbs = '聽歌 寫詩 看花 念字 開門 買酒 穿衣 點燈'.split()
units = '朵紅花杯紅酒 輪明月盞明燈 滴清淚輪清月 雙小手朵小花 片白雲杯白酒 句好話杯好酒 片秋葉輪秋月 盞新燈句新詩'.split()
def interactions():
    for k,(v,o) in enumerate('寄信 買花 留酒 帶水 念詩 寫字 唱曲 點燈'.split(),1):
        for s in '我你她他':
            yield 'ORDER-2',k,s,(f'~{s}會{v}{o}',f'~{s}會{o}{v}',f'~{s}把{o}{v}',f'~{s}把{v}{o}')
    for k,vo in enumerate(verbs,1):
        for s in '你妳她他':
            yield 'PARTICLE-Q',k,s,(f'~誰在{vo}呢',f'~誰在{vo}嗎',f'~{s}在{vo}嗎',f'~{s}在{vo}呢')
    for k,(m,a,n,b,c,d) in enumerate(units,1):
        assert c == a
        for p in ['~一','~還有一','~這一','~那一']:
            for nm,mid in [('MEASURE-GAP',a),('MEASURE-NEAR','')]:
                yield nm,k,p,(p+m+mid+n,p+m+mid+d,p+b+mid+d,p+b+mid+n)

tol = 1e-9
def win(x): return 1. if x>tol else 0. if x< -tol else .5
avg = statistics.mean
med = statistics.median
summ = math.fsum
opts = ('stock','last1','last2','vocab','uni')
flip = list(itertools.product((-1,1),repeat=8))
def exact(means):
    assert len(means)==8
    score = summ(means)
    return sum(summ(i*j for i,j in zip(bits,means))>=score-tol for bits in flip)

def testbar(m): return (sum(i>tol for i in m)>=7 and med(m)>=.10 and exact(m)/len(flip)<=.05/3)
def abar(p): return avg(p)>=.75 and sum(i>.5 for i in p)>=7

def placement_null(p):
    assert len(p)==8
    return sum(abar([v if s>0 else 1.-v for s,v in zip(signs,p)]) for signs in flip)
def interaction_null(m):
    return sum(testbar([s*v for s,v in zip(signs,m)]) for signs in flip)

def domains(data):
    return [data['VO'] and data['BA'],sum(data[i] for i in ['LE','MA','DE'])>=2,data['NUM']]

def macro(data):
    return avg([avg([data['VO'],data['BA']]),avg([data[i] for i in ['LE','MA','DE']]),data['NUM']])

def model_setup():
    global m, unigram
    guard('start')
    m = common.load(threads=1)
    assert m.embed.device.type == 'cpu' and m.embed.dtype == torch.float64 and torch.get_num_threads()==1
    print('model',m.c,'CPU threads',torch.get_num_threads(),'nice',os.nice(0),'dtype',m.embed.dtype)
    unigram = m.W['bias'][0].log_softmax(0)
    assert m.W['bias'].eq(m.W['bias'][0]).all()
    return m
errnorm = []
@functools.lru_cache(None)
def call(prefix):
    ids = m.encode(prefix)
    assert 1 not in ids and m.decode(ids)==prefix
    c = {}
    lp = m.forward(torch.tensor([ids]), c)[0,-1]
    z = c['copy'][0,-1].sum().item()
    errnorm.append(abs(1-lp.exp().sum().item()))
    assert 0<=z<1
    return lp,math.log1p(-z)

@functools.lru_cache(None)
def score(text,mode):
    context,x = text[:-1],text[-1]
    assert context[0]=='~' and x not in context
    ci = m.id[x]
    assert ci!=1
    if mode=='uni': return unigram[ci].item()
    if mode=='last1': context='~'+context[1:][-1:]
    elif mode=='last2': context='~'+context[1:][-2:]
    else: assert mode in ('stock','vocab')
    lp,share=call(context)
    return lp[ci].item()-(share if mode=='vocab' else 0.)

def series(text,mode): return [score(text[:j],mode) for j in range(2,len(text)+1)]

def makeA():
    result={}
    err=[]
    for name,k,s,good,bad in placement():
        assert len(good)==len(bad) and Counter(good)==Counter(bad)
        assert len(set(good))==len(good)
        i,j=[l for l,(a,b) in enumerate(zip(good,bad)) if a!=b]
        assert j==i+1 and good[i:j+1]==bad[i:j+1][::-1]
        d = {'strings':(good,bad),'swap':i}
        for mode in opts:
            u,v = series(good,mode),series(bad,mode)
            dv = [x-y for x,y in zip(u,v)]
            d[mode]=summ(dv)
            d[mode+'_scores']=(summ(u),summ(v))
            if mode=='stock':
                d.update(first=dv[i-1],second=dv[j-1],tail=summ(dv[j:]),nopunct=summ(dv[:-1]),through=summ(dv[:j]),diff=dv)
                ids=torch.tensor([m.encode(good),m.encode(bad)])
                lps=m.forward(ids[:,:-1]).gather(-1,ids[:,1:,None]).squeeze(-1)
                err.append((lps-torch.tensor([u,v],dtype=torch.float64)).abs().max().item())
        assert abs(d['uni'])<=tol
        result[name,k,s]=d
    print('A unique placement pairs',len(result),len(set(r['strings'] for r in result.values())), 'stock batched two-arm vs unbatched prefix max error',max(err))
    assert len(result)==192 and max(err)<1e-11
    return result

def makeB(A):
    result={}
    for name,k,s,four in interactions():
        d={'strings':four}
        a,b,c,e=four
        assert a[-1]==e[-1] and b[-1]==c[-1]
        for mode in opts:
            vals=[score(t,mode) for t in four]
            d[mode+'_scores']=tuple(vals)
            d[mode+'_arms']=(vals[0]-vals[1],vals[2]-vals[3])
            d[mode]=summ(d[mode+'_arms'])
        assert abs(d['uni'])<=tol
        if name!='MEASURE-NEAR': assert abs(d['last1'])<=tol
        if name=='PARTICLE-Q': assert abs(d['last2'])<=tol
        if name=='ORDER-2':
            assert abs(d['stock']-A['VO',k,s]['second']-A['BA',k,s]['second'])<=tol
            for x in ('first','second','tail'):
                d[x]=A['VO',k,s][x]+A['BA',k,s][x]
        else: assert abs(d['vocab']-d['stock'])<=tol
        result[name,k,s]=d
    print('B interaction quartets',len(result),'normalization max error',max(errnorm),'independent prefixes',call.cache_info())
    assert len(result)==128 and max(errnorm)<1e-12
    return result

def group(table,name): return [[v for (n,b,_),v in table.items() if n==name and b==k] for k in range(1,9)]
def means(table,name,mode,f=lambda v:v): return [avg(f(d[mode]) for d in block) for block in group(table,name)]
def fmt(items): return ' '.join(f'{i:+.6f}' for i in items)

def describe(A,B):
    print('A: credits out of 32 (ties half), accuracy, majority blocks out of 8, means, references /256, 50% random orientation; matched both requires two strict wins')
    for mode in (*opts,'through','nopunct'):
        row,ok={},{}
        for name in ('VO','BA','LE','MA','DE','NUM'):
            probs = means(A,name,mode,win)
            mns = means(A,name,mode)
            row[name],ok[name] = avg(probs),abar(probs)
            print(f'{mode:7} {name:4} {32*row[name]:g}/32 {row[name]:.6f} {sum(v>.5 for v in probs)}/8 {avg(mns):+.6f} bar={ok[name]} refA={placement_null(probs)}/256 meanflip={exact(mns)}/256 blocks={fmt(probs)}')
        both = [min(d[mode],A['BA',k,s][mode])>tol for (n,k,s),d in A.items() if n=='VO']
        dom=domains(ok)
        print(f'  {mode} matched both {sum(both):g}/32, macro {macro(row):.6f}, all {32*sum(row.values()):g}/192, domains {dom} {sum(dom)}/3')
    print('B: block means, signflip, interaction bars. 2^8=256, 0.05/3, 0.10 nats, 7/8 positive')
    for name in ('ORDER-2','PARTICLE-Q','MEASURE-GAP','MEASURE-NEAR'):
        for mode in (*opts,*(('first','second','tail') if name=='ORDER-2' else ())):
            mns = means(B,name,mode)
            loo=[avg(mns[:i]+mns[i+1:]) for i in range(8)]
            both=''
            if mode in opts:
                pairs=[d[mode+'_arms'] for (n,k,s),d in B.items() if n==name]
                both=f'both={sum(a>tol and b>tol for a,b in pairs)}/32 mean arms={avg(a for a,b in pairs):+.6f},{avg(b for a,b in pairs):+.6f}'
            print(f'{name} {mode} blocks {fmt(mns)} mean={avg(mns):+.6f} median={med(mns):+.6f} positive={sum(v>tol for v in mns)}/8 p={exact(mns)}/256={exact(mns)/256:.6f} bar={testbar(mns)} nullPass={interaction_null(mns)}/256 LOO={min(loo):+.6f}..{max(loo):+.6f}',both)
        if 'MEASURE' in name:
            for mchar in sorted(set(''.join(u[0]+u[3] for u in units))):
                left=[v for v,u in zip(means(B,name,'stock'),units) if mchar not in (u[0],u[3])]
                print('drop',mchar,len(left),f'mean={avg(left):+.6f} median={med(left):+.6f}',sum(v>tol for v in left))
    for p in [.5,.7,.8,.9]:
        prob=summ(math.prod(p if i==1 else 1-p for i in bits) for bits in flip if bits.count(1)>=7)
        print(f'Pr(>=7/8) independent p={p:.1f} -> {prob:.8f}')
    for c in (-1.,1.,0.):
        print('direction test',c,'A',abar([win(c)]*8),'B',testbar([c]*8),'B p',exact([c]*8),'/256')
        assert abar([win(c)]*8)==testbar([c]*8)==(c==1)
    print('A aligned and reversed, B aligned and reversed, unigram null passed')

def run():
    with torch.inference_mode():
        model_setup()
        A=makeA()
        B=makeB(A)
        describe(A,B)
        text=m.generate('~',n=80,temperature=.85,seed=20261225)
        print('ritual ~ 80 0.85 seed 20261225',repr(text),'matches D99 file stripped:',text.strip()==(OTHER/'poem.txt').read_text().strip())
        guard('end')
        return A,B

if __name__=='__main__': run()
