"""Post-reconstruction: calculate means and paired whole-page bootstrap from the verified artifact.
Map each numerical token in prose, index, follow-up to relevant lines of author log. CPU dpy.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib, re, math, csv, json, io
from contextlib import redirect_stdout
import torch as t
from collections import defaultdict
from datetime import datetime
here=Path.cwd();src=here.with_name('20261227-burn-D187');assert here.name=='20261227-burn-D187-v'
ver=(here/'output.txt').read_text(); assert 'D187-v recomputation PASS' in ver
out=(src/'output.txt').read_text(); lines=['']+out.splitlines()
t.set_num_threads(1); t.set_default_dtype(t.float64)
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def numeric():
    b=(src/'brief.md').read_text(); ix=(src/'index_line.txt').read_text(); f=(src/'followups.json').read_text()
    assert b.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D187')
    assert all(b.count('\n## '+k+'\n')==1 for k in ['Verified','What it means','Open questions'])
    assert len(ix.splitlines())==1 and 'PARTIALLY SUPPORTED 1/3' in ix and 'PARTIALLY SUPPORTED, 1/3' in b
    follow=json.loads(f);assert 1<=len(follow)<=2 and all(set(y)=={'title','goal'} and all(type(u)==str and u.strip() for u in y.values()) for y in follow)
    print('Source structure OK; followups.json proposals',len(follow))
    # Explicit claim-to-receipt crosswalk in addition to table recreation. ID digit in eim1 is a frontmatter tag, not a network measurement.
    links={2:[2],4:[474],10:[474],14:[23,13],16:[2],18:[13,24],26:[30,87],27:[31,88],28:[32,89],29:[33,90],30:[34,91],31:[35,92],33:[62,51],35:[7,5],39:[336,337],40:[374,375],41:[426,427],42:[464,465],44:[470,52,53,54],52:[305,306,307],53:[343,344,345],54:[395,396,397],55:[433,434,435],57:[470,318,356,299],59:[316,317,310],63:[23,422,460,27,165,217,2],65:[328,318,287,288,470],67:[520,530,532,522,524],69:[3,508]}
    idx={1:[474,23,336,374,338,376,287,288]};pr={1:[474,305,343,2]}
    pattern=r'D\d+|L\dH\d|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:/\d+)?'
    totals=[]
    for name,doc,refs in [('brief.md',b,links),('index_line.txt',ix,idx),('followups.json',f,pr)]:
        seen=[];numbers=[];ids=[]
        for i,line in enumerate(doc.splitlines(),1):
            tokens=re.findall(pattern,line)
            if not tokens:continue
            assert i in refs,(i,tokens)
            seen.append(i);context=' '.join(lines[j] for j in refs[i])
            if i==2 and name=='brief.md':assert tokens==['1'] and 'eim1' in line
            for token in tokens:
                if (name,i,token)==('brief.md',44,'+1.00'):
                    assert 'common lower bound >1.00 pp' in lines[470] and 'lower limit >1.00 pp' in (src/'PREREG.md').read_text()
                    print('Positive threshold +1.00 is written >1.00 pp in source log line 470 and PREREG. The initial literal-sign crosswalk stopped here; the value and inequality agree.')
                    token='1.00'
                assert token in context,(name,i,token,context)
                if token.startswith(('L','D')) or (i==2 and name=='brief.md'):ids.append(token)
                else:
                    assert re.search(r'(?<![.\d])'+re.escape(token)+r'(?![\d.]\d|\d)',context),(name,i,token,context)
                    numbers.append(token)
            print(f'{name}:{i} -> D187/output.txt:'+','.join(map(str,refs[i])),' '.join(tokens))
        assert set(seen)==set(refs)
        print(name,'numeric occurrences',len(numbers),'identifiers/tag occurrences',len(ids),'missing 0');totals.append(len(numbers)+len(ids))
    print('Numerical and identifier crosswalk complete:',sum(totals),'occurrences. All in their source contexts, eim1 is a tag.')
    gates=[float(x.split('max err=')[1]) for x in lines if x.startswith('gate ')]
    assert max(gates)<1e-9 and 'All numerical gates max %.6e'%max(gates) in out
    print('D187 gate maximum %.6e across %d listed gates; 1e-9 bar'% (max(gates),len(gates)))
    print('Chronology (mtime; local)')
    times=[]
    for key in ['PREREG.md','analyze.py','calibration.jsonl','main.jsonl','sites.tsv','SUPPLEMENT.md','size_control.py','output.txt','brief.md']:
        dt=(src/key).stat().st_mtime;print(key,datetime.fromtimestamp(dt).astimezone().isoformat());times.append(dt)
    assert sorted(times)==times
    assert 'D187 PASS gates, inputs unchanged, DONE' in out and 'size control PASS, original inputs unchanged' in out
    assert out.index('D187 PARTIALLY SUPPORTED 1/3')<out.index('POST-RESULT SIZE CONTROL')

compared=0
def match(ln,values):
    global compared
    actual=[float(s) for s in re.findall(r'[+-]?\d+\.\d+',lines[ln])]
    # Exclude strings outside mean, CI, precision columns by construction of line number.
    assert len(actual)==len(values),(ln,actual,values)
    for a,b in zip(actual,values):
        assert abs(float(b)-a)<=5.00001e-6,(ln,a,b,lines[ln])
        compared+=1

def quantiles(x):
    # Sorted, linearly interpolated paired percentiles, excluding original mean.
    y=x[1:].sort(dim=0).values
    def item(q):
        pos=(len(y)-1)*q; a=int(pos);return y[a]+(pos-a)*(y[a+1]-y[a])
    return t.stack([x[0],item(.005),item(.995)])
def triple(x):return '%+.5f [%+.5f, %+.5f]'%tuple(quantiles(x))
def boot(pg,v):
    # pg is poem index for each stop; all poems (even if ineligible) can be drawn.
    weights=[];means=[];cl=t.bincount(pg,minlength=2048).double()
    data=t.stack([t.bincount(pg,weights=col.contiguous(),minlength=2048) for col in v.T],1)
    res=(W@data)/(W@cl)[:,None]
    return t.cat([v.mean(0,keepdim=True),res])
def checks():
    global W
    with (src/'sites.tsv').open() as f:
        rows=csv.reader(f,delimiter='\t');head=next(rows);records=list(rows)
    pg=t.tensor([int(row[0])-187270001 for row in records])
    k=t.tensor([int(row[1])-int(row[2]) for row in records]); long=k>=2
    mark=t.tensor(['DNT'.index(row[3]) for row in records]);strict=t.tensor([row[4]=='1' for row in records]);a=t.tensor([list(map(float,row[7:])) for row in records])
    cols=dict(zip(head[7:],a.T,strict=True)); assert len(records)==6145
    print('D187 coverage main',len(pg),'from',len(pg.unique()),'of 2048; shared',int(long.sum()),'from',len(pg[long].unique()),'; strictly earlier',int(strict.sum()))
    assert len(pg.unique())==647>=300 and int(long.sum())==5602 and len(pg[long].unique())==643>=150 and strict.sum()==5595
    assert pg.min()>=0 and pg.max()<2048
    meanatt=a[long,:4].mean(0);match(27,meanatt)
    print('Shared a1 beta1 a2 beta2',' '.join('%.5f'%v for v in meanatt))
    gen=t.Generator().manual_seed(18732)
    draws=t.randint(2048,(3000,2048),generator=gen)
    W=t.stack([t.bincount(row,minlength=2048) for row in draws]).double();assert (W.sum(1)==2048).all()
    print('Paired 99% percentile bootstrap 3000 whole-poem resamples, 2048 per resample, seed=18732; 80% approximate detectable shift 3.42 SE, nominal two-sided 1%.')
    print('Original calibration coefficient e=0.60003048, fixed throughout. ON/OFF probabilities raw; main readouts LF%, ~%, B%, L=ln(LF/~), Q%.')
    # Line start numbers: levels, factorial, contrasts, paired estimates, primary tests; verify the appropriate cell not just the string.
    plan={'ON':[(30,47,58,72),(144,161,167,181)],'OFF':[(87,104,115,129),(196,213,219,233)]}
    decisions=[];id_sign=[];special=[]; stats={}
    for mode in ['ON','OFF']:
        def y(key,pos=1):
            head=str(pos)+key+'.'+mode+'.'; n=cols[head+'LF']; t_=cols[head+'T']
            x=t.stack([100*n,100*t_,100*(n+t_),(n/t_).log(),100*n/(n+t_)],-1)
            return x if pos==1 else x[long]
        for pos in (1,2):
            start,fac,pa,pe=plan[mode][pos-1]
            base=y('aA',pos);a0=y('eA',pos)-base;p0=y('aP',pos)-base;joint=y('eP',pos)-base
            if pos==1:
                n=cols['allZ.'+mode+'.LF'];t_=cols['allZ.'+mode+'.T'];scale=t.stack([100*n,100*t_,100*(n+t_),(n/t_).log(),100*n/(n+t_)],-1)-base
            else: scale=y('swap',2)-base
            parts=[a0,p0,joint,joint-a0-p0,scale];keys=['coefficient','pool','both','interaction','allZ' if pos==1 else 'swap']
            for r,x in enumerate(parts):
                match(fac+r,x.mean(0))
                if pos==1:
                    bs=boot(pg,x[:,[3,2]])
                    match(fac+5+r,quantiles(bs).T.flatten())
                    print(mode,'first',keys[r],'L',triple(bs[:,0]),'B',triple(bs[:,1]))
                elif r==4:print(mode,'swap B %+.5f'%x[:,2].mean())
            for bidx,co in enumerate(('a','e')):
                def get(code):return y(co+code,pos)
                orig,d,n,s,p,z,u,v=map(get,'ADNTPZUV'); nt=get('NT');tn=get('TN')
                print(mode,'pos',pos,'coefficient',co,'levels B',' '.join(code+'=%.5f'%val[:,2].mean() for code,val in zip('ADNTPZUV',[orig,d,n,s,p,z,u,v])))
                for r,val in enumerate([orig,d,n,s,p,z,u,v]): match(start+bidx*8+r,val.mean(0))
                q=(n+tn-nt-s)/2;voc=n-s-q
                items={'N-T':n-s,'D-N':d-n,'D-T':d-s,'A-P':orig-p,'Z-A':z-orig,'Z-P':z-p,'Z-D':z-d,'Z-N':z-n,'Z-T':z-s,'W-P':(u+v)/2-p,'U-V':u-v,'vocabulary':voc,'query':q}
                for r,x in enumerate(items.values()):match((pa if co=='a' else pe)+r,x.mean(0))
                stats[pos,co]=items
        for co,firstrow in zip(['a','e'],[305,395] if mode=='ON' else [343,433]):
            items=stats[1,co];matrix=t.cat(list(items.values()),1)
            estimates=boot(pg,matrix).reshape(3001,-1,5)
            results=dict(zip(items,estimates.unbind(1)))
            print('CONTRASTS',mode,co,'L (nats), B (pp); individual changes in pp')
            for r,(key,x) in enumerate(results.items()):
                match(firstrow+r,quantiles(x[:,[3,2,4]]).T.flatten())
                print(key,'L',triple(x[:,3]),'B',triple(x[:,2]),'LF %+.5f ~ %+.5f'%tuple(x[0,:2]))
            for r,key in enumerate(['N-T','D-N','D-T','Z-P','Z-A','U-V','A-P']):
                x=items[key];L=x[:,3];B=x[:,2]; mult=math.exp(float(L.mean()))
                row=firstrow+13+2*r
                match(row,[mult,L.abs().mean(),(L<0).double().mean(),B.abs().mean(),(B>0).double().mean()])
                assert 'factor=%.6f'%mult in lines[row]
                match(row+1,quantiles(results[key][:,:2]).T.flatten())
                if key in ('N-T','U-V'):print(key,'geometric odds %.6f mean |L|=%.5f'%(mult,L.abs().mean()))
            for r,key in enumerate(['N-T','Z-P','U-V']):
                sub=boot(pg[long],t.stack([x[:,col] for col in (3,2) for x in [items[key][long],stats[2,co][key]]],1))
                match(firstrow+27+r,quantiles(sub).T.flatten())
                if r==0:
                    pos=sub[:,0].abs()-sub[:,1].abs();print('shared N-T L first',triple(sub[:,0]),'second',triple(sub[:,1]))
            C=results['Z-P'][:,2]; U=results['W-P'][:,2]; L=results['N-T'][:,3]
            for r,(key,x) in enumerate(zip(['Z-P B','W-P B','N-T L','abs mean position L gap'],[C,U,L,pos])):
                low,high=quantiles(x)[1:];diff=(high-low)/2;se=x[1:].std();mde=3.42*se
                match(firstrow+31+r,[x[0],low,high,diff,se,mde]);print(key,triple(x),'halfwidth %.5f SE %.5f MDE80 %.5f'%(diff,se,mde))
                if r==0: assert mde<1
                if r==2: assert mde<.05
            good=(quantiles(C)[1]>1 and quantiles(U)[1]>0 and all(results['Z-'+c][0,2]>0 for c in 'DNT'))
            decisions.append(bool(good));obs,low,high=quantiles(L)
            cuts=[('all',pg>=0),('actualD',mark==0),('actualN',mark==1),('actualT',mark==2),('len1',k==1),('len2',k==2),('len3-5',(k>=3)&(k<=5)),('len6+',k>5),('before',strict),('notBefore',~strict),('firstHalf',pg<1024),('secondHalf',pg>=1024)]
            for r,(group,mask) in enumerate(cuts):
                row=(291 if co=='a' else 381)+r; xyz=lines[row].split('|');label=xyz[0].split();assert [int(label[1]),int(label[2])]==[int(mask.sum()),len(pg[mask].unique())]
                data=[items[nm][mask,col].mean() for nm,col in [('N-T',3),('D-N',3),('D-T',3),('N-T',2),('Z-P',2),('Z-A',2),('A-P',3),('A-P',2)]]
                claimed=t.tensor([float(x) for x in xyz[1 if mode=='ON' else 2].split()]);assert (claimed-t.stack(data)).abs().max()<.00000501
                print('stratum',group,int(mask.sum()),'N-T L %+.5f Z-P B %+.5f'%(data[0],data[4]))
            halves=[items['N-T'][sel,3].mean() for _,sel in cuts[-2:]]
            identity=1 if low>.05 and min(halves)>0 else -1 if high<-.05 and max(halves)<0 else 0
            print('identity direction test',identity,'small by ±0.05 band',bool(low>-.05 and high<.05),'zero excluded',bool(low>0 or high<0))
            assert low>-.05 and high<.05 and (low>0 or high<0)
            id_sign.append(identity)
            if co=='e':
                hits=int(re.search(r'^'+mode+r' .*?matched pairs >= (\d+)/39',ver,re.M).group(1));print('equal-c match count',hits,'of 39; limit 1/39, position gap positive',bool(quantiles(pos)[1]>0))
                special.append(quantiles(pos)[1]>0 and hits<=1)
    ok=all(decisions);ident=all(id_sign) and len(set(id_sign))==1;sel=ident and all(special)
    print('D187 decision common, identity, special',ok,ident,sel)
    assert [ok,ident,sel]==[True,False,False]
    print('D187 PARTIALLY SUPPORTED 1/3. Common lower bound >1.00 pp and W-P positive (each individual reduction positive). No pooled LF-vs-~ identity beyond ±0.05 nat. Selectivity fails. No scored deviations affecting result.')
    print('Compared numerical summary cells:',compared,'(excludes separate strata, matched directions, supplement, hashes, corpus, coverage and crosswalk checks).')

def main():
    before=json.loads(ver.splitlines()[0].split('START ')[1]);assert sha(here/'PREREG.md')==before[str(here/'PREREG.md')]
    print('\nAudit: D187-v prereg',sha(here/'PREREG.md'),'audit.py',sha(here/'audit.py'))
    numeric();checks()
    for fn,h in before.items():assert sha(src/fn)==h,fn
    print('Inputs unchanged including D187 source directory, both preregs and original weights. All checks PASS.')
if __name__=='__main__':
    buf=io.StringIO()
    with redirect_stdout(buf):main()
    assert 'Audit: D187-v prereg' not in ver
    with (here/'output.txt').open('a') as f:f.write(buf.getvalue())
    print('\n'.join(buf.getvalue().splitlines()[-5:]))
