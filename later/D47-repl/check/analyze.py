"""No replication-study imports. Rebuild sufficient statistics with regex and explicit matched pairs."""
import sys
sys.dont_write_bytecode=True
from stock import R,O,D,IMG,PPL,boots,fmt,gate,corpus,sha
from pathlib import Path
import random,torch,json,os,itertools,math,re,collections
trial=(R/'output.txt').read_text()
old=(O/'output.txt').read_text()

def attest():
    gate()
    assert IMG in old and IMG in (R/'PREREG.md').read_text() and len(set(IMG))==51 and PPL in old
    assert not set(IMG)&set(PPL)
    get=lambda k:json.loads((R/k).read_text())
    a=get('anchored.json');b=get('generated.json');c=get('replayed.json')
    assert trial.startswith('\n'.join(a['lines']+['']+b['lines'])+'\n')
    assert a['lines'][:len(c['lines'])]==c['lines']
    assert '\n'.join(a['lines'])+'\n'==(R/'anchor.log').read_text()
    assert '\n'.join(b['lines'])+'\n'==(R/'generation.log').read_text()
    for table in [a['code'],b['code'],json.loads(re.search('Code sha256 (.*)',trial)[1])]:
        for k,v in table.items(): assert sha(R/k)==v,k
    for k,v in c['reg']['sources'].items():assert sha(R.parent/k)==v
    for arm,v in b['hashes'].items():assert sha(R/('fresh-'+arm+'.jsonl.gz'))==v
    assert sha(R/'poem.txt') in trial
    assert (R/'PREREG.md').stat().st_mtime_ns<min(p.stat().st_mtime_ns for p in R.glob('*.py'))
    assert (R/'anchored.json').stat().st_mtime_ns < min(p.stat().st_mtime_ns for p in R.glob('fresh-*.gz'))
    print('Manifest chain, generation and anchor logs, original/fresh data hashes, script hashes, timestamp order and original marker sets PASS')
    print('Cohorts D42 4200001..4220000; D47 4700001..4710000; NEW 374700001..374712000; cut1 plan 847310001..847322000. No overlap.')
    for p in (R/'brief.md',R/'index_line.txt'):
        print(p,sha(p));ctr=0
        for i,s in enumerate(p.read_text().splitlines(),1):
            vals=re.findall(r'\d+(?:\.\d+)?',s);ctr+=len(vals)
            if vals: print('source',i,'numbers',' '.join(vals))
            assert all(x in trial for x in vals+re.findall(r'\d+/\d+',s))
        print('all numeric tokens + literal fractions matched',ctr)
    assert '2/3' in trial and 'both openings >=1.8' in trial and '4/1 >=1.4' in trial
    assert '95%' in trial and 'both image changes lower bound >7 pp' in trial
    print('Thresholds: whole 95% intervals, openings >=1.8, all rises >0, drift >=1.4, inside >=60%, across <50%, retention >=2/3, L1 within [0.90,1.10], sign deltas >7 pp.')

def parse(page,shuffle=None):
    # Preserve empty-stanza delimiters while determining the ending; ignore spaces, not their positions.
    groups=[]; shut=[]; cursor=1
    parts=page[1:].split('~')
    for r,chunk in enumerate(parts):
        closed=r+1<len(parts)
        block=[]
        for match in re.finditer(r'[^。，？！\n]+',chunk):
            raw=match[0]; clean=raw.replace(' ','')
            if clean:
                pos=cursor+match.start()+len(raw)-len(raw.lstrip(' '))
                block.append([pos,clean,closed or match.end()<len(chunk)])
        cursor+=len(chunk)+1
        if block: groups.append(block);shut.append(closed)
    if shuffle is not None:
        slots=[slot for g in groups for slot in g if slot[2]]
        contents=[s[1] for s in slots];shuffle.shuffle(contents)
        for slot,c in zip(slots,contents):slot[1]=c
    return groups,shut

def inc(row,k,s):
    row[k]+=len(s);row[k+1]+=sum(c in IMG for c in s);row[k+2]+=sum(c in PPL for c in s)

def pairrow(v):
    # Sum all exposed/unexposed pairs directly, separately count which has the outcome.
    n=len(v)
    if n<2:return [0]*13
    plus=[y for p,y in v if p]; minus=[y for p,y in v if not p]
    mixed=bool(plus and minus); w=x=y=pos=neg=0
    for i,j in itertools.product(plus,minus):
        w+=1;x+=i;y+=j;pos+=i>j;neg+=j>i
    return [1,n,mixed,sum(plus),len(plus)*(sum(plus)+sum(minus))/n,w/n,x/n,y/n,pos/n,neg/n,x/w if mixed else 0,y/w if mixed else 0,n*mixed]

def row(page,exact=False,rand=None):
    groups,closed=parse(page,rand)
    flat=[(s,j,pos,txt,done) for s,g in enumerate(groups) for j,(pos,txt,done) in enumerate(g)]
    prob=sum(t[3][0] in IMG for t in flat)/max(1,len(flat))
    coarse=[0]*48; fine=[0]*320 if exact else []
    dr=[0]*12; rst=[0]*9; arc=[0]*6; order=[0]*4
    eligible=[]; later=[]; everyone=[]; long=resets=0; prev=None; ends=[]
    for s,j,pos,txt,done in flat:
        b=(pos-1)//10; hit=txt[0] in IMG; side=int(j!=0)
        idx=24*side+b;coarse[idx]+=1;coarse[idx+8]+=hit;coarse[idx+16]+=prob
        if exact and s>0:
            idx=160*side+pos-1;fine[idx]+=1;fine[idx+80]+=hit
        if not done: continue
        cat=(bool(set(txt).intersection(IMG)),bool(set(txt).intersection(PPL)))
        if prev is not None:
            ps,pair=prev
            if pair!=(pair[1],pair[0]) and pair==(cat[1],cat[0]):order[2*int(s!=ps)+int(pair[1])]+=1
        prev=(s,cat)
    for r,g in enumerate(groups):
        v=[txt for _,txt,done in g if done]
        if closed[r]:ends.append(''.join(v))
        if len(v)>=4:
            long+=1
            for ii,seq in enumerate(v[:4]):inc(dr,3*ii,seq)
        if len(v)>=2:
            pair=(v[0][0] in IMG,any(c in PPL for c in v[1]));everyone.append(pair)
            if not any(c in PPL for c in v[0]):
                eligible.append(pair)
                if r:later.append(pair)
            if r+1<len(groups) and groups[r+1][0][2]:
                resets+=1
                for ii,txt in enumerate((v[0],v[-1],groups[r+1][0][1])):inc(rst,3*ii,txt)
    if len(ends)>1: inc(arc,0,ends[0]);inc(arc,3,ends[-1])
    layout=(len(eligible),sum(x for x,y in eligible),sum(y for x,y in eligible))
    return ([len(groups),len(flat),sum(t[4] for t in flat),long,resets,len(ends)>1]+order+coarse+dr+rst+arc+pairrow(eligible)+pairrow(later)+pairrow(everyone)+fine,layout)

def measures(pages,W,label,arm,rand=None):
    fresh=label=='NEW'; rows=[]; layouts=collections.Counter()
    for text in pages:
        vals,nmk=row(text,fresh,rand);rows.append(vals)
        if nmk[0]>=2:layouts[nmk]+=1
    X=torch.tensor(rows,dtype=D);del rows
    if rand is not None:Q=X.sum(0,keepdim=True)
    else:Q=W@X
    counts,pairs,bins,tr,rr,arc,exp,lat,incall,F=Q.split([6,4,48,12,9,6,13,13,13,320 if fresh else 0],dim=1)
    first,hit,h0,after,hit2,h1=bins.split(8,dim=1)
    mass=first/first.sum(1,keepdim=True)
    pct=lambda a,b:(mass*a/b.clamp_min(1)).sum(1)
    f=pct(hit,first);l=pct(hit2,after);nf=pct(h0,first);nl=pct(h1,after)
    stats={'first':f,'later':l,'raw':f/l,'null':nf/nl,'adjusted':(f*nl)/(l*nf),'open_size':(f-nf)-(l-nl)}
    for j in range(4):
        for k,key in [(1,'I'),(2,'P')]:stats[key+str(j+1)]=tr[:,3*j+k]/tr[:,3*j]
    for j in range(1,4):stats['rise'+str(j)]=stats[f'P{j+1}']-stats[f'P{j}']
    stats['drift']=stats['P4']/stats['P1'];stats['drift_size']=stats['P4']-stats['P1']
    stats['inside']=pairs[:,0]/pairs[:,:2].sum(1);stats['across']=pairs[:,2]/pairs[:,2:].sum(1);stats['order_size']=stats['inside']-.5
    for j,term in [(1,'image'),(2,'person')]:
        a,z,b=(rr[:,idx+j]/rr[:,idx] for idx in [0,3,6]);stats[term+'_reset']=(b-z)/(a-z)
        a,b=arc[:,j]/arc[:,0],arc[:,3+j]/arc[:,3];stats[term+'_first']=a;stats[term+'_final']=b;stats[term+'_change']=b-a
    for u,z in [('L1',exp),('laterL1',lat)]:
        stats[u]=z[:,3]/z[:,4];stats[u+'_exposed']=z[:,6]/z[:,5];stats[u+'_other']=z[:,7]/z[:,5]
        stats[u+'_diff']=stats[u+'_exposed']-stats[u+'_other'];stats[u+'_rr']=stats[u+'_exposed']/stats[u+'_other'];stats[u+'_or']=z[:,8]/z[:,9]
    if fresh:
        a,b,c,d=F.split(80,dim=1); ok=(a>0)&(c>0); support=a*ok
        stats['exactN']=support.sum(1);stats['exactF']=(ok*b).sum(1)/stats['exactN'];stats['exactL']=(support*d/c.clamp_min(1)).sum(1)/stats['exactN'];stats['exactRR']=stats['exactF']/stats['exactL']
    if rand is not None:
        print('Post-reading placebo (47047) fresh-ON complete clauses shuffled over slots within poem:',{k:round(float(stats[k][0]),6) for k in ('raw','adjusted','drift','inside','across','L1','L1_rr')});return
    block=trial.split(f'{label} {arm} | ')[1].split('\nlaterL1_diff ')[0]+'\nlaterL1_diff '+trial.split(f'{label} {arm} | ')[1].split('\nlaterL1_diff ')[1].split('\n')[0]
    for vals in (counts[0,:5],pairs[0]):
        token=' '.join(map(str,vals.long().tolist()));assert token in block,token
    assert f'>=2 closed poems: {int(counts[0,5])}' in block
    print(label,arm,'stanzas, clauses, completed, long, resets, closed poems; pairs',counts[0].long().tolist(),pairs[0].long().tolist())
    for tag,z in [('L1',exp),('laterL1',lat)]:
        p,n,m,o,e,w,x,y,pos,neg,_,_,mn=z[0].tolist()
        token=f'{tag} n>=2 stanzas={n:.0f} poems={p:.0f} both={o:.0f} expected={e:.5f} mixed poems={m:.0f} mixed stanzas={mn:.0f} weight={w:.5f} concordant={pos:.5f} discordant={neg:.5f}'
        assert token in block,token; print(token)
    for k,v in stats.items():
        token=k+' '+fmt(v,5);assert token in block,token
        if fresh:print(token)
    if fresh:
        print('Post-reading weighting sensitivity: equal weight across mixed poems RR',fmt(exp[:,10]/exp[:,11],5),'allowing person in first (overlap, NOT registered RR)',fmt(incall[:,6]/incall[:,7],5))
        if arm=='on':
            y=exp[0,7];e=exp[0,4];res=(stats['L1']-1)-(stats['L1_rr']-1)*exp[:,7]/exp[:,4]
            assert abs(res).max()<1e-11 and f'{100*y/e:.2f}%' in trial
            print('L1-1=(RR-1)*Y/E over observed and resampled totals; Y/E',f'{100*y/e:.2f}%','PASS')
    print(label,arm,len(stats),'point and interval rows verified at 5 decimal places',flush=True)
    return stats,layouts

def study(label):
    new=label=='NEW';pages=corpus(label,'on');n=len(pages);assert n=={'NEW':12000,'D47':10000,'D42':20000}[label]
    B=2000 if new else 1000;seed=374712501 if new else 20261224
    print(label,n,'pairs',B,'draws seed',seed,flush=True)
    W=boots(n,B,seed)
    on,groups=measures(pages,W,label,'on');off,_=measures(corpus(label,'off'),W,label,'off')
    if new:measures(pages,None,'SHUFFLE','on',random.Random(47047))
    for key in ['open','drift','order']:
        v=off[key+'_size']/on[key+'_size'];on[key+'_kept']=v
        token=key+'_kept '+fmt(v,5);print(token);assert token in trial
    lo=lambda k:float(torch.quantile(on[k][1:],.025));hi=lambda k:float(torch.quantile(on[k][1:],.975))
    tests=[min(lo('raw'),lo('adjusted'))>=1.8,min(lo('rise'+str(j)) for j in (1,2,3))>0 and lo('drift')>=1.4,lo('inside')>=.6 and hi('across')<.5,min(lo(k+'_kept') for k in ['open','drift','order'])>=2/3]
    print(label,'bars 4/4',tests);assert all(tests)
    assert lo('L1')>=.9 and hi('L1')<=1.1
    if new:
        assert lo('exactRR')>1 and lo('L1_rr')<.90 and hi('L1_rr')<1
        for k in 'first later P1 P2 P3 P4 inside across image_first image_final person_first person_final exactF exactL L1_exposed L1_other L1_diff raw adjusted drift image_reset person_reset exactRR L1 L1_rr L1_or laterL1_rr open_kept drift_kept order_kept'.split():
            pct=k in 'first later P1 P2 P3 P4 inside across image_first image_final person_first person_final exactF exactL L1_exposed L1_other L1_diff'.split()
            unit=' pp' if k=='L1_diff' else ' %' if pct else ''
            token=k.replace('_kept',' kept')+unit+': '+(fmt(on[k],2,100) if pct else fmt(on[k],3));print(token);assert token in trial
        for k in ['L1_rr','exactRR']:
            token='OFF '+k+': '+fmt(off[k],3);print(token);assert token in trial
        calibration(groups)
    else:
        # Compare ordered fields directly with the older Opus output, not anchor.py's transcriptions.
        title='FRESH' if label=='D47' else 'REUSED'
        b=old.split(title+', with the pointer\n')[1].split(title+', without the pointer')[0]
        b+='\n'+old.split(title+', kept without the pointer: ')[1].split('\n')[0]
        b+='\n'+old.split('L1 —')[1].split(title+' ON:')[1].split('lift inside the poem')[1].split('\n')[0]
        for k in 'first later raw null adjusted drift inside across open_kept drift_kept order_kept L1'.split():
            token=fmt(on[k],1,100).replace(' [','% [') if k in ('first','later','inside','across') else fmt(on[k],2)
            print(title,k,token);assert token in b,token;b=b.split(token,1)[1]
        print(label,'24/24 selected endpoints match original directly')

def calibration(groups):
    # Generate conditional tables by successive probability ratios rather than binomial coefficients.
    # Aggregate first and second moments by stratum; sandwich log standard errors from the sums.
    g=torch.Generator().manual_seed(374712599);B=1000;N=sum(groups.values())
    e=sum(m*k/n*c for (n,m,k),c in groups.items());var=sum(m*k*(n-k)*(n-m)/(n*n*(n-1))*c for (n,m,k),c in groups.items())
    print('Independent fixed-margin calibration N',N,'E,V',e,var)
    for theta in (1.,1.5,2.):
        sums=torch.zeros((2,5,B),dtype=D);expect=torch.zeros(2,2,dtype=D)
        for (n,m,k),count in sorted(groups.items()):
            bottom=max(0,m+k-n);top=min(m,k);prob=[1.]
            for j in range(bottom,top):prob.append(prob[-1]*theta*(m-j)*(k-j)/((j+1)*(n-m-k+j+1)))
            avg=sum((bottom+j)*p for j,p in enumerate(prob))/sum(prob)
            if top!=bottom:
                u=torch.rand(B,count,dtype=D,generator=g)
                z=torch.full_like(u,float(bottom))
                for q in list(itertools.accumulate(prob))[:-1]:z+=(u>q/sum(prob)).double()
                s=z.sum(1);ss=z.square().sum(1)
            else:s=count*bottom;ss=count*bottom**2
            for i,(a,b,c,d) in enumerate([(1.,0.,0.,m*k/n),((n-m)/n,0.,-m/n,k*m/n)]):
                expect[i,0]+=count*(a*avg+b);expect[i,1]+=count*(c*avg+d)
                for out,term in zip(sums[i],[a*s+b*count,c*s+d*count,a*a*ss+2*a*b*s+b*b*count,c*c*ss+2*c*d*s+d*d*count,a*c*ss+(b*c+a*d)*s+b*d*count]):out+=term
        score=(sums[0,0]-e)/math.sqrt(var)
        token=f'theta={theta:.1f} score detections={int((score>1.645).sum())}/1000, mean z={score.mean():.4f}';print(token);assert token in trial
        for i,name in enumerate(('D47 lift','Overlap RR')):
            x,y,x2,y2,xy=sums[i];r=x/y
            se=((x2/x.square()+y2/y.square()-2*xy/(x*y))*N/(N-1)).sqrt();low=r.log()-1.96*se;high=r.log()+1.96*se
            equiv=((low>=math.log(.9))&(high<=math.log(1.1))).sum().item();large=(low>math.log(1.1)).sum().item()
            token=f'{name} ratio-of-expectations={expect[i,0]/expect[i,1]:.5f} simulated-mean={r.mean():.5f} equivalence={equiv}/1000 high={large}/1000 above-one={int((low>0).sum())}/1000'
            print(token);assert token in trial.split(f'theta={theta:.1f} score')[1].split('theta=')[0],token
    print('Power check PASS')

def main():
    torch.set_num_threads(1);assert os.nice(0)>=15
    attest()
    g,c=parse('~  月 雨。你？ 風， 君！~花\n我你。~春');assert g[0][0]==[3,'月雨',True] and g[-1][0]==[22,'春',False] and c==[True,True,False]
    assert row('~月。我。~花。君。~春')[0][:10]==[3,5,4,0,1,1,2,0,0,1]
    for name in ('NEW','D47','D42'):study(name)
    gate();print('Statistics audit PASS')
if __name__=='__main__':
    with Path('stats.log').open('w',buffering=1) as fh:
        sys.stdout=fh;main()
