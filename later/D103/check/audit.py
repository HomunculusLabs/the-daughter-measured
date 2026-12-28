"""D103-v: from independently recomputed blocks, replay all signed contrasts,
intervals and gate decisions. Compare to pinned receipt, not just substring hits.
Run dpy audit.py after replay.py and analyze.py, from this verifier directory.
"""
import sys
sys.dont_write_bytecode=True
import csv,json,math,os,contextlib,re
from datetime import datetime
from pathlib import Path
import torch as t
from replay import pins,sha,RUN,ROOT

t.set_num_threads(1); t.set_num_interop_threads(1); t.set_default_dtype(t.float64)
assert os.nice(0)>=15
original=(RUN/'output.txt').read_text()
lines=['']+original.splitlines()
data=json.loads((ROOT/'independent.json').read_text())
blocks=data['rows']; nblock=len(blocks); assert nblock==48
chars=data['chars']; counts=data['counts']; width=len(counts)
source=lambda f:(RUN/f).read_text()
num=r'-?\d+(?:\.\d+)?(?:e[+-]?\d+)?'
used=set(); dlog={}

def compare(line,*expect):
    # Preserve order and signs, ignore fields in column labels such as cos2.
    tokens=re.findall(num,lines[line]); i=0
    for item in expect:
        x=str(item)
        assert x in tokens[i:],(line,x,expect,tokens)
        i=tokens.index(x,i)+1
    used.add(line)
    print('O:%03d'%line,lines[line])

def vec(key,arr=blocks):
    return t.tensor([r[key] if r[key] is not None else math.nan for r in arr])
idx=t.randint(high=nblock,size=(10000,nblock),generator=t.Generator().manual_seed(1032720001))

def interval(x,y=None):
    # Index the paired vectors themselves, rather than using a weight matrix.
    values=x[idx].mean(1); mid=x.mean()
    if y is not None:
        den=y[idx].mean(1); assert den.min()>0
        values/=den; mid/=y.mean()
    assert t.isfinite(values).all()
    lo,hi=t.quantile(values,t.tensor([0.025,0.975])).tolist()
    return (mid.item(),lo,hi)

def f(x,d=6): return f'{float(x):.{d}f}'
def ci(x,d=6,y=None):return [f(v,d) for v in interval(x,y)]

def record(key,x,y=None):
    dlog[key]=interval(x,y)

def audit_inputs():
    print('D103-v independent verification; O: numbers refer to lines in the adjacent D103/output.txt.')
    pins(); print('src',RUN)
    assert sha(RUN/'output.txt')=='aebdc969bfc30024ac1f45f57b4084fe9ca2f0a0dadeb0a58bb55ce45e631fa6'
    for name in ['brief.md','index_line.txt','followups.json','output.txt','receipts.py','sample.txt']:
        print('Study file',name,sha(RUN/name))
    for name in ['replay.py','analyze.py','audit.py','independent.json']:
        print('Verification file',name,sha(ROOT/name))
    # Concurrent file timestamps are only consistent with chronology, not a proof of intent.
    order=['PREREG.md','sample.py','fresh.jsonl','sample.txt','analyze.py','blocks.tsv','tokens.tsv','POSTHOC.md','explain.py','patch_terms.tsv','output.txt','brief.md']
    times=[(RUN/name).stat().st_mtime_ns for name in order]
    assert times==sorted(times)
    print('Study time sequence (mtime):')
    for k,v in zip(order,times):print(k,datetime.fromtimestamp(v/1e9).astimezone().isoformat())
    for receipt,sentinel in [('replay.txt','REPLAY PASS'),('grid.txt','INDEPENDENT GRID PASS')]:
        receipt_text=(ROOT/receipt).read_text(); assert receipt_text.rstrip().endswith(sentinel)
        print('\n'+receipt);print(receipt_text)
    print('Fresh generation and protocol receipts:')
    assert vec('first_seed').tolist()==list(range(1032719001,1032719481,10))
    nr=sum(counts); nd=int(vec('stops').sum()); keep=int(vec('disjoint_kept').sum())
    assert nd==counts[chars.index('。')]
    compare(13,1032719001,1032719480,480,80,'0.85')
    compare(40,95,len(idx),1032720001); compare(41,1032720000,32)
    compare(42,nblock,10,81,nr,810,9,nblock*9,9*nr);compare(43,int(vec('incidental_count').sum()),9*nr)
    compare(44,nd,nr,f(100*nd/nr,4),keep,f(100*keep/nd,4),f(100*vec('overlap').sum()/nd,4))
    compare(237,nblock*10,10*9*5,0,1,8,40,80,9)
    h=float(re.search(r'literal hybrid block 0 max error (\S+)',(ROOT/'grid.txt').read_text())[1]);compare(225,f'{h:.4e}')
    compare(238,f(vec('changed_peak').min()))
    assert all(float(lines[i].split()[-1])<1e-8 for i in range(217,237))
    print('Literal gate: first-block stock checks match study at display precision. Extra last-block cases belong to verifier only.')
    assert (RUN/'PREREG.md').read_text().rstrip().endswith('None at registration. Append dated changes only.')
    assert '###' not in source('brief.md') and source('brief.md').startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
    assert re.findall('^## (.+)$',source('brief.md'),re.M)==['Verified','What it means','Open questions']
    assert len(source('index_line.txt').splitlines())==1
    follow=json.loads(source('followups.json')); assert len(follow)==1 and set(follow[0])=={'title','goal'}
    print('Follow-up only, not counted as a result:',follow[0]['title'])
    old=RUN.with_name('20261225-burn-D07-repl')
    assert json.loads(old.with_name(old.name+'-v').joinpath('VERDICT.json').read_text())['verdict']=='PASS'
    assert not old.with_name(old.name+'-v').joinpath('brief.md').exists()
    print('Predecessor (D07-repl) control, not part of verifier data:')
    for line in (old/'output.txt').read_text().splitlines():
        if 'natural minus rotated' in line: print(line)

def audit_stats():
    print('\nIndependent estimates and percentile intervals agree at these study output lines:')
    gaps=[]; directions=[]; lengths=[]
    for level,offset in [('pre_',0),('post_',48)]:
        get=lambda k:vec(level+k)
        n=get('N_PR'); m=get('M_PR'); q=get('N_Q')-get('M_Q'); g=100*(m/n-1)
        gaps.append(g); record(level+'gap',g); record(level+'q',q)
        compare(49+offset,*ci(n));compare(50+offset,*ci(m));compare(51+offset,*ci(-g,5));compare(52+offset,*ci(g))
        compare(53+offset,*ci(m-n));compare(54+offset,int((m>n).sum()),nblock)
        for j,var in enumerate('Q DD DO OO diagD diagO DDoff OOoff'.split()):
            a,b=get('N_'+var),get('M_'+var); share=100*(a-b)
            compare(56+offset+j,f(a.mean(),9),f(b.mean(),9),*ci(a-b,9),*ci(share,4,q))
            record(level+var,share,q)
        for j,var in enumerate('energy eD wDD rawcos rawcos2 ctrcos ctrcos2 normD normO'.split()):
            a,b=get('N_'+var),get('M_'+var)
            compare(65+offset+j,f(a.mean(),8),f(b.mean(),8),*ci(a-b,8));record(level+var,a-b)
        for j,var in enumerate(['ddEnergy','ddAngle','absNormGap']):compare(74+offset+j,*ci(get(var),9+int(j==2)))
        for group,base in [('all',78),('dot',86)]:
            a,b,p=(get(group+z) for z in ('Dir','Rad','Both'))
            # Differences from each of two paths M->direction->both and M->radius->both.
            d1,d2,r1,r2=[x*100/n for x in [m-a,b-p,m-b,a-p]]
            ds=(d1+d2)/2; rs=(r1+r2)/2; both=100*(m-p)/n
            assert t.allclose(ds+rs,both,atol=1e-11,rtol=0)
            compare(base+offset,*[f(x.mean(),7) for x in [a,b,p]])
            for j,v in enumerate([d1,d2,r1,r2,ds,rs,both]):compare(base+offset+1+j,*ci(v,8),*ci(100*v,5,g))
            if group=='all':
                directions.append(ds);lengths.append(rs); record(level+'direction',ds);record(level+'length',rs)
            else:
                record(level+'Ddir',d1);record(level+'recovered',100*both,g)
                compare(94+offset,*ci(100*(m-p),6,m-n))
    a,b,p=[get(k) for k in ['unitN','unitM','unitPatch']]
    compare(144,*[f(x.mean(),8) for x in [a,b,p]])
    compare(145,*ci(100*(b/a-1))); compare(146,*ci(100*(b-p)/a,6,(b-a)/a))
    for j,k in enumerate(['dotBoth','random','trimD','trimO']):
        v=get(k);compare(149+j,*ci(v),*ci(10000*(m-v)/n,5,g),*ci(100*(m-v),5,m-n))
    for i,(test,control) in enumerate([('dotBoth','random'),('trimD','trimO')]):
        delta=get(control)-get(test); v=10000*delta/n; record('contrast_'+control,v,g)
        compare(153+i*3,*ci(v,5,g));compare(154+i*3,*ci(delta));compare(155+i*3,int((delta>0).sum()),nblock)
    masks=t.tensor(data['masks'])
    for i,key in enumerate(['random','trimD','trimO']):
        assert t.allclose(masks[:,i].mean(1),get(key),atol=1e-10,rtol=0)
        r=10000*((m[:,None]-masks[:,i])/n[:,None]).mean(0)/g.mean()
        compare(159+i,32,f(r.min(),5),f(r.max(),5))
    for i,arr in enumerate([gaps,directions,lengths]):compare(164+i,*ci(arr[1]-arr[0]))
    print('Verifier sensitivity (not original hypotheses):')
    for k,y,v in [('DD share',get('N_DD')-get('M_DD'),q),('recovery',(m-get('dotBoth'))/n,g/100)]:
        loo=100*(y.sum()-y)/(v.sum()-v)
        # Direct paired excess over threshold, avoids a ratio for testing majority.
        differences=y-.5*v
        print(k,'leave-one-block-out percent range',f(loo.min()),f(loo.max()),'paired numerator minus half denominator (own units) 95% CI',ci(differences,9))
        assert loo.max()<50 and interval(differences)[2]<0
    rad=lengths[1]-lengths[0]; diff=gaps[1]-gaps[0]
    print('Matched-order-average decomposition: percent widening due to length-term difference',ci(100*rad,4,diff),'(depends on symmetric allocation)')
    assert interval(100*rad,diff)[1]>50
    assert 'all gates PASS' in original
    gt=lambda key,b=0: dlog[key][1]>b
    assert gt('post_gap') and gt('pre_gap') and interval(diff)[1]>0
    tests=[gt('post_rawcos') and gt('post_ctrcos2') and gt('post_Ddir'),
           gt('post_q') and gt('post_DD',50),
           gt('post_recovered',50) and gt('contrast_random') and gt('contrast_trimO')]
    excluded=[dlog[k][2]<50 for k in ['post_DD','post_recovered']]
    assert gt('post_rawcos') and gt('post_ctrcos2') and dlog['post_Ddir'][2]<0
    assert gt('post_q') and dlog['contrast_random'][2]<0 and dlog['contrast_trimO'][2]<0
    assert not any(tests) and all(excluded) and gt('pre_direction') and dlog['pre_length'][2]<0
    print('Prerequisite passed. A (alignment and repair), B (DD majority), C (repair majority + both controls):',tests,'majorities excluded',excluded,'pre-length offset separately supported.')
    for i in (210,211,212,213,214,244):compare(i)
    assert lines[244]==f'D103 REFUTED {sum(tests)}/{len(tests)}'
    print('Posthoc: M vs P only. No change to the primary decision.')
    post=lambda k:vec(k,data['extras'])
    for j,k in enumerate('PR Q DD DO OO eD weight cos2'.split()):
        x,y=post('M_'+k),post('P_'+k);compare(255+j,f(x.mean(),9),f(y.mean(),9),*ci(y-x,9))
    for j,k in enumerate(['weightPart','cosinePart']):compare(263+j,*ci(post(k),9))
    assert post('cosinePart').mean()<post('weightPart').mean()<0

def audit_tokens():
    print('\nAll character records; independently attribute ordered row-pair sums to first endpoints.')
    with (RUN/'tokens.tsv').open() as f0: table=list(csv.DictReader(f0,delimiter='\t'))
    assert len(table)==2*sum(v>0 for v in counts)
    errors=[]; offset=0
    for j,depth in enumerate(['pre','post']):
        n,m=data['credit'][j]; delta=[x-y for x,y in zip(n,m)]
        order=sorted((k for k in range(width) if counts[k]),key=lambda k:-delta[k]);total=sum(delta)
        get=lambda x:vec(depth+'_'+x)
        assert abs(total-float((get('N_Q')-get('M_Q')).mean()))<1e-12
        for place,k in enumerate(order):
            row=table[offset]; offset+=1
            assert (row['depth'],int(row['id']),json.loads(row['token']),int(row['count']))==(depth,k,chars[k],counts[k])
            share=100*delta[k]/total
            for col,x in [('N_Q',n[k]),('M_Q',m[k]),('N-M_Q',delta[k]),('share_pct',share),('mean_N-M_Q_per_row_x1e6',delta[k]*nblock*1e6/counts[k])]:
                errors.append(abs(float(row[col])-x));assert errors[-1]<1e-8,(col,k,x,row)
            extras=['dcos','dcentered_cos2','PR_recovery_pct','angular_blocks']
            if k in data['top']:
                change=lambda var:get('N_'+var+'_'+str(k))-get('M_'+var+'_'+str(k))
                dc=change('cos');dc2=change('cc2');a=get('N_PR');b=get('M_PR');h=get('fix_'+str(k))
                recovery=100*((b-h)/a).sum()/((b-a)/a).sum()
                expected=[f(dc.nanmean()),f(dc2.nanmean()),f(recovery,4),str(int(dc.isfinite().sum()))]
            else:expected=['']*4
            assert [row[c] for c in extras]==expected,(row,expected)
            if depth=='post' and place<4:compare(190+place,k,counts[k],f(delta[k],9),f(share,4),f(delta[k]*nblock*1e6/counts[k],5),*[v for v in expected if v])
        print(depth,'ordered types',len(order),'top four',' '.join(chars[i] for i in order[:4]),'total shares',f(sum(100*x/total for x in delta),5))
    assert ''.join(chars[k] for k in order[:4])=='~了的字'
    print('tokens.tsv',len(table),'rows matched; max absolute unrounded field error',max(errors),'; rounded common-token statistics and missing cells exact.')

def citations():
    print('\nClaim → pinned D103 receipt crosswalk. Sign on a decrease given as a magnitude in prose is checked on its signed line. Metadata digits counted.')
    brief={2:[1],4:[1],8:[244],10:[13,40,42,44],16:[49,50,51],17:[97,98,99],19:[212],23:[149],24:[150],25:[151],26:[152],28:[41,44,153,156],34:[57,105],35:[58,106],36:[59,107],37:[56,104],39:[116,119,135],41:[83,84,131,132,145],43:[225,237],49:[256,257,258,259],51:[190,191,192,193]}
    index={1:[244,97,98,149,150,105,107]}; follow={4:[1,190]}
    for path,links in [('brief.md',brief),('index_line.txt',index),('followups.json',follow)]:
        groups={i:re.findall(num,s) for i,s in enumerate(source(path).splitlines(),1) if re.search(num,s)}
        assert groups.keys()==links.keys(),(path,groups.keys()^links.keys())
        for i,values in groups.items():
            assert set(links[i])<=(used|{1})
            for v in values:
                assert any(v in lines[a] for a in links[i]),(i,v,links[i])
            print(path,i,'->',links[i],':',' '.join(values))
        print(path,'all numeric tokens',sum(len(v) for v in groups.values()),'missing 0')
    print('Matched study lines with displayed independent numbers or checked protocol/decision:',len(used))
    print('Evidence notes: no use of token/rotation independence for CIs; control masks are balanced by column on each shift, not by identity, direction, or size of row movement. The ordinary random comparison allows overlap; the trimmed one does not. The precision resolves the majority bars, not equivalence to zero for random masks. D103 explicitly separates the posthoc mechanism accounting and exploratory token ranking from registered votes. PR interpretation is a statement about effective spread of this sampled cloud, not a literal rank, a network trajectory under repair, or predictive quality.')
    print('Order and hashes consistent with registration; no undisclosed change to threshold, sample, preprocessing, CI unit, patch definition, or endpoint identified. No corrected brief or artifact needed.')
    pins(); print('D103-v verification PASS')

if __name__=='__main__':
    with (ROOT/'output.txt').open('w',buffering=1) as out,contextlib.redirect_stdout(out),t.inference_mode():
        audit_inputs();audit_stats();audit_tokens();citations()
