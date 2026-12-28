"""D26-repl. Execute with campaign dpy from this directory, in this order:
   sample.py anchor  -> analyze.py anchor -> sample.py fresh -> analyze.py fresh.
The two sample commands regenerate every token. Only the independent generator
checks identity against the D26 archive. The tests here consume our corpora.
"""
import sys
sys.dont_write_bytecode=True
import json, gzip, traceback, math, csv
from pathlib import Path
import sample as run
import torch as t
from probe import (PERSON, PRON, BODY, CLOSE, LOVE, HURT, marks, glyph,
                   percentile, js, probes, challenge, proportions)

T, A = '疼', '愛'
P = run.HERE

def load_text(arm, m):
    path=P/(arm+'.jsonl.gz')
    receipt=(P/f'sample-{arm}.txt').read_text(encoding='utf8')
    assert receipt.rstrip().endswith('sample gate PASS '+arm)
    assert f'{path.name} sha256 {run.sha(path)}' in receipt and run.sha('sample.py') in receipt
    with gzip.open(path,'rt',encoding='utf8') as f:
        poems=[json.loads(row) for row in f]
    assert len(poems)==run.N and all(len(x)==81 and x.startswith('~') for x in poems)
    data=t.tensor([[m.id[c] for c in poem] for poem in poems])
    assert not data.eq(1).any()
    return data

def flag(m, letters):
    assert all(c in m.id for c in letters)
    return t.tensor([c in letters for c in m.vocab]+[False])

def neighbors(m, data, first=False):
    # Lists indexed by symbol, storing occurrences in row-major (seed,time) order.
    v=len(m.vocab)
    tok=data[:,1:].flatten()
    n=tok.bincount(minlength=v)
    perm=tok.argsort(stable=True).split(n.tolist())
    l=data[:,:-1].flatten()
    r=t.nn.functional.pad(data[:,2:],(0,1),value=v).flatten()
    rr=t.nn.functional.pad(data[:,3:],(0,2),value=v).flatten()
    person=flag(m,PERSON)
    objectlike=person[r] | r.eq(m.id['愛']) | (flag(m,'了著過')[r] & person[rr])
    hard=flag(m,BODY.replace('心',''))[l]
    cherish=objectlike & ~hard
    aches=hard | ((l.eq(m.id['心']) | (flag(m,CLOSE)[r] & ~person[l])) & ~cherish)
    out={}
    for i,ix in enumerate(perm):
        if not ix.numel(): continue
        if first:
            pid=ix//run.STEPS
            ix=ix[t.cat([t.ones(1,dtype=t.bool),pid[1:]!=pid[:-1]])]
        ii=ix[r[ix]!=v]
        out[m.vocab[i]]=(l[ix],r[ii],ix,ii,cherish[ii],aches[ii])
    return out

def ranked(m, rows, block, label, log):
    v=len(m.vocab)
    valid=[c for c,x in rows.items() if c not in '~愛' and x[1].numel()>=block]
    if T not in valid:
        log(label,'too few nonfinal 疼 to rank',len(rows[T][1]),'block',block)
        return (0,0,0)
    scores={}
    for idx,side in enumerate(['before','after']):
        prob=rows[A][idx].bincount(minlength=v).double()
        prob/=prob.sum()
        d={}
        for c in valid+[A]:
            x=rows[c][idx]
            size=min(40,len(x)//block)
            samples=x[:size*block].reshape(size,block)
            y=t.zeros((size,v),dtype=t.float64)
            y.scatter_add_(1,samples,t.ones_like(samples,dtype=y.dtype))
            d[c]=js(y/block,prob).mean().item()
        order=sorted(valid,key=d.__getitem__)
        log(label,side,'JS bits rank',order.index(T)+1,'of',len(order),f'疼={d[T]:.6f} ({d[T]:.3f}) 愛-self={d[A]:.6f}',
            'leaders', ' '.join(f'{glyph(c)}:{d[c]:.5f}' for c in order[:14]))
        scores[side]={c:(i,d[c]) for i,c in enumerate(order,1)}
    n=len(valid)
    pr=flag(m,PRON); bd=flag(m,BODY); per=flag(m,PERSON)
    both=[]; any_t1=[]; joint=[]; passed2=0; proxy=[]
    with open(label+'-ranks.tsv','w',encoding='utf8') as fout:
        tab=csv.writer(fout,delimiter='\t',lineterminator='\n')
        tab.writerow('token prev_n next_n prev_js prev_rank next_js next_rank pron_before body_before person_after cherish ache unclear T1 T2 T3'.split())
        for c in sorted(valid,key=lambda c:scores['after'][c]):
            left,right,_,__,ok,no=rows[c]
            before,db=scores['before'][c]; after,da=scores['after'][c]
            a,b,z,u,w=[int(q.sum()) for q in (pr[left],bd[left],per[right],ok,no)]
            t1=3*u>=2*len(right); t2=a>=3*max(b,.5); t3=max(before,after)<=n*.05
            if t2: passed2+=1
            if t1: any_t1.append(glyph(c))
            if t3: both.append(glyph(c))
            if t1 and t2 and t3: joint.append(glyph(c))
            if 3*z>=2*len(right) and t2 and t3: proxy.append(glyph(c))
            tab.writerow([glyph(c),len(left),len(right),db,before,da,after,a,b,z,u,w,len(right)-u-w,int(t1),int(t2),int(t3)])
    log(label,'excluding 愛: T1',len(any_t1),''.join(any_t1),'T2',passed2,'T3',len(both),''.join(both),'all T',len(joint),''.join(joint),'immediate-PERSON analogue',len(proxy),''.join(proxy))
    return scores['after'][T][0],scores['before'][T][0],n

def census(m,rows,c):
    left,right,ix,ii,ok,no=rows[c]
    return dict(writes=len(left), poems=int((ix//80).unique().numel()), followers=len(right),
                cherish=int(ok.sum()), ache=int(no.sum()), unclear=len(right)-int(ok.sum())-int(no.sum()),
                pron=int(flag(m,PRON)[left].sum()),body=int(flag(m,BODY)[left].sum()),heart=int(left.eq(m.id['心']).sum()),
                you=int(right.eq(m.id['你']).sum()), me=int(right.eq(m.id['我']).sum()),person=int(flag(m,PERSON)[right].sum()))

def profile(m,rows,c,label,log,verbose):
    u=census(m,rows,c)
    a,b=u['writes'],u['followers']
    y=u['you']/b
    log(label,c,'wrote',a,'in',u['poems'],'poems; with next',b,'final',a-b)
    log('  CHERISH / ACHE / UNCLEAR', u['cherish'],'/',u['ache'],'/',u['unclear'],
        ' '.join(f'{name} {u[name]/b:.1%}' for name in ('cherish','ache','unclear')))
    log('  PREV',f"PRON {u['pron']}/{a} {u['pron']/a:.1%} BODY {u['body']}/{a} {u['body']/a:.1%} other {(a-u['pron']-u['body'])/a:.1%}",
        'ratio',f"{u['pron']/max(u['body'],.5):.2f}")
    log('  NEXT',f"你 {u['you']}/{b} {y:.1%} PERSON {u['person']}/{b} {u['person']/b:.1%} 我 {u['me']}/{b} {u['me']/b:.1%}")
    if verbose:
        left,right,ix,ii,_,__=rows[c]
        for title,x in [('before',left),('after',right)]:
            counts=x.bincount(minlength=len(m.vocab)).tolist()
            top=sorted(range(len(counts)),key=lambda i:-counts[i])
            log(' ',title,' '.join(f'{glyph(m.vocab[j])}:{counts[j]}({counts[j]/len(x):.1%})' for j in top[:10]))
            if title=='before': log('  predecessor counts',' '.join(f'{ch}:{counts[m.id[ch]]}' for ch in PRON+BODY))
        pairs=t.stack((left[(ix%80)!=79],right),dim=1)
        log('  triples',' '.join(f'{p}{c}{q}:{int(((pairs[:,0]==m.id[p]) & (pairs[:,1]==m.id[q])).sum())}' for p in PRON for q in PRON))
    return u

def poem_intervals(m,rows,arm,log):
    # Draw poem indices once per replicate; use the same weights for 疼 and 愛.
    # Using counts per poem is algebraically identical to concatenating the draws.
    n=run.N
    def pieces(c):
        l,r,i,j,ok,no=rows[c]
        return [((ids//80).bincount(minlength=n)).double() for ids in (
            i, i[flag(m,PRON)[l]],i[flag(m,BODY)[l]],j,j[ok],j[no],j[r==m.id['你']],j[r==m.id['我']],j[flag(m,PERSON)[r]])]
    cols=t.stack(pieces(T)+pieces(A),dim=1)
    g=t.Generator().manual_seed(202612250 if arm=='anchor' else 17260301)
    out=[]
    for _ in range(40):
        draw=t.randint(n,(50,n),generator=g)
        weights=t.zeros_like(draw,dtype=t.float64)
        weights.scatter_add_(1,draw,t.ones_like(weights))
        out.append(weights@cols)
    def diffs(mat):
        a,b=mat.split(9,dim=1)
        ta,pa,ba,da,ca,aa,ya,ma,ha=a.T
        tb,pb,bb,db,cb,ab,yb,mb,hb=b.T
        return t.stack([100*ca/da,100*aa/da,100*pa/ta,100*ba/ta,100*ya/da,100*yb/db,
                        100*(ya/da-yb/db),(ya/da)/(yb/db),100*ha/da,(ma/da)/(mb/db),100*(aa/da-ab/db)],dim=1)
    obs=diffs(cols.sum(dim=0,keepdim=True))[0]
    boot=diffs(t.cat(out))
    names=('CHERISH %','ACHE %','PRON before %','BODY before %','你 after 疼 %','你 after 愛 %','你 difference pp','你 ratio','PERSON after 疼 %','我 ratio','ACHE minus 愛 pp')
    log('paired whole-poem bootstrap 2000 draws; 95% intervals:')
    for i,k in enumerate(names):
        lo,hi=percentile(boot[:,i]); log(' ',k,f'{float(obs[i]):.3f} [{lo:.3f}, {hi:.3f}]')
    lo,hi=percentile(boot[:,6],.90)
    log('你 difference pp',f'{float(obs[6]):+.2f} 90% CI [{lo:+.2f}, {hi:+.2f}]', 'margin (-10,+10)')
    return lo>-10 and hi<10

def corpus(m,data,arm,log):
    rows=neighbors(m,data)
    log('T1 T2 S1 — PRON',PRON,'BODY',BODY,'PERSON',PERSON)
    x,y=[profile(m,rows,c,arm,log,True) for c in (T,A)]
    ratio=(x['you']/x['followers'])/(y['you']/y['followers'])
    log('P(你|疼)/P(你|愛)',f'{ratio:.3f}')
    log('base-rate controls: generated predecessor distribution PRON',f'{flag(m,PRON)[data[:,:-1]].double().mean():.3%}',
        'BODY',f'{flag(m,BODY)[data[:,:-1]].double().mean():.3%}')
    for c in '給叫喚等教問':
        r=census(m,rows,c); k=r['followers']
        log('proxy control',c,'N',k,f"CHERISH {r['cherish']/k:.1%} ACHE {r['ache']/k:.1%} PERSON {r['person']/k:.1%}")
    with open(arm+'-neighbors.tsv','w',encoding='utf8') as fp:
        fp.write('char\tprev_疼\tnext_疼\tprev_愛\tnext_愛\n')
        parts=[z.bincount(minlength=len(m.vocab)).tolist() for c in (T,A) for z in rows[c][:2]]
        for idx,ch in enumerate(m.vocab):
            print(glyph(ch),*(z[idx] for z in parts),sep='\t',file=fp)
    ypass=poem_intervals(m,rows,arm,log)
    ranks=ranked(m,rows,200,arm,log)
    t1=x['cherish']*3>=2*x['followers']; t2=x['pron']>=3*max(.5,x['body']); t3=(ranks[2]>0 and max(ranks[:2])<=.05*ranks[2])
    tests=[t1,t2,t3,ypass]
    log('T1 (2/3) T2 (3x) T3 (5%) equivalence',tests)
    first=neighbors(m,data,first=True)
    for c in (T,A): profile(m,first,c,arm+'-first',log,False)
    ranked(m,first,100,arm+'-first',log)
    d=marks(m,T)
    for c in '疼愛親': log('descriptor ON',c,','.join(str(i) for i in marks(m,c)))
    if arm=='anchor':
        need={
            'writes':(x['writes'],y['writes']),'followers':(x['followers'],y['followers']),
            'sense':tuple(x[k] for k in ('cherish','ache','unclear')),
            'pct':tuple(f"{x[k]/x['followers']:.1%}" for k in ('cherish','ache','unclear')),
            'prev':(f"{x['pron']/x['writes']:.1%}",f"{x['body']/x['writes']:.1%}",x['body'],x['heart']),
            'you':tuple(f"{z['you']/z['followers']:.1%}" for z in (x,y))+(f'{ratio:.3f}',),
            'person':tuple(f"{z['person']/z['followers']:.1%}" for z in (x,y)),
            'rank':ranks,'tags':d}
        want={'writes':(471,43840),'followers':(469,43266),'sense':(414,32,23),'pct':('88.3%','6.8%','4.9%'),
              'prev':('39.9%','0.2%',1,1),'you':('69.9%','68.5%','1.021'),'person':('87.8%','77.2%'),
              'rank':(1,5,269),'tags':[10,11,31,45,79,87]}
        verify(need,want,log)
    return tests,x

def verify(observed,target,log):
    for name,value in target.items():
        log('anchor',name,'observed',observed[name],'target',value,'PASS' if observed[name]==value else 'FAIL')
    assert observed==target,'D26 point estimate did not reproduce'

def main(arm,log):
    log('D26-repl | original runs/20261224-wave4-D26 | replication runs/20261225-burn-D26-repl')
    run.pins('analysis-start',log)
    log('phase',1 if arm=='anchor' else 2,arm, 'analyze.py SHA256',run.sha('analyze.py'),'probe.py SHA256',run.sha('probe.py'))
    if arm=='fresh':
        assert (P/'anchor.pass').read_text().strip()==run.sha('analysis-anchor.txt')
    m=run.load_cpu()
    data=load_text(arm,m)
    tests,x=corpus(m,data,arm,log)
    outcomes,s4_no_switch,mech=probes(m,data,arm,log)
    if arm=='anchor':
        verify(outcomes,{'S4':('0.92','0.79'),'S9':('80.3%','-11.7','+0.4','-22.8')},log)
        log('PHASE 1 ANCHOR PASS: exact corpus and all registered point estimates')
    else:
        challenge(m,data,log)
        log('registered fresh gates: T1, T2, T3, 你 equivalence, no S4 switch, S9',tests+[s4_no_switch,mech])
        bad=x['followers']<200 or x['cherish']<=x['ache']
        result='FAILED' if bad else ('REPLICATED' if all(tests+[s4_no_switch,mech]) else 'PARTIALLY')
        log('D26-repl behavioral verdict:',result)
        poem=m.generate('~',80,temperature=.85,seed=20261225)
        (P/'poem.txt').write_text(poem,encoding='utf8')
        log('poem.txt seed 20261225 sha256',run.sha('poem.txt'))
    run.pins('analysis-end',log)
    log('END',arm,'analysis')

def assemble(arm):
    blocks=[]
    for name in (['anchor'] if arm=='anchor' else ['anchor','fresh']):
        for stage in ('sample','analysis'):
            src=P/f'{stage}-{name}.txt'
            if src.exists(): blocks.append(src.read_text(encoding='utf8'))
    (P/'output.txt').write_text('\n'.join(blocks),encoding='utf8')

if __name__=='__main__':
    arm=sys.argv[1]
    assert arm in run.START
    target=f'analysis-{arm}.txt'
    if arm=='anchor': (P/'anchor.pass').unlink(missing_ok=True)
    try:
        with t.inference_mode(),open(target,'w',encoding='utf8',buffering=1) as fp:
            def report(*args):
                print(*args,file=fp)
                print(*args,flush=True)
            try:
                main(arm,report)
            except Exception:
                report('ANALYSIS INCOMPLETE or gate failed:',traceback.format_exc())
                run.pins('analysis-interrupted',report)
                raise
        if arm=='anchor': (P/'anchor.pass').write_text(run.sha(target)+'\n')
    finally:
        assemble(arm)
