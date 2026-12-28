"""Rebuild all main estimates and adjudicate the preregistered decision tree on our own measurements."""
import sys
sys.dont_write_bytecode=True
import contextlib,re
from decimal import Decimal
from collections import Counter
from audit import Path, tr, P, rng, LABELS, MODES, HEADS, N, digest, WEIGHT, WANTED, maxabs

log=(P/'output.txt').read_text().splitlines()
record=Path('output.txt').read_text().split('=== INFERENCE ===')[0]
assert record.endswith('MODEL AUDIT PASS\n') and digest(Path('measurements.pt')) in record
D=tr.load('measurements.pt',weights_only=True,map_location='cpu')
values,poem,t,mine,clean=D['values'],D['poem'],D['t'],D['mine'],D['clean']
base=values['base']; diff=base[:,1]-base[:,0]; allrows=tr.ones_like(mine); eligible=t>=6
first=tr.cat([tr.ones(1,dtype=tr.bool),poem[1:]!=poem[:-1]])
mask={'my-source':mine,'your-source':~mine,'pooled':allrows,'first':first,'no_prior_名':clean,'long':eligible}
B=2000
# Reindex poems as site multiplicities; one common set of draws for all endpoints.
picks=tr.randint(0,N,(B,N),generator=rng(13027))
mult=tr.stack([tr.bincount(sel,minlength=N) for sel in picks]); del picks
resample=tr.cat((tr.ones(1,len(t)),mult[:,poem].double()))
weight={k:(resample*v)/(resample@v.double())[:,None] for k,v in mask.items()}
del resample,mult

def boot(x,grp='pooled'):
    return (weight[grp]@x.flatten(start_dim=1)).reshape(B+1,*x.shape[1:]) if x.ndim>1 else weight[grp]@x

def lim(x):
    # Sort / interpolate without torch.quantile, which the original uses.
    order=x[1:].sort(dim=0).values
    def edge(p):
        a=(B-1)*p; j=int(a);return order[j]+(a-j)*(order[j+1]-order[j])
    return tr.stack((x[0],edge(.005),edge(.995)),-1)

seen=Counter();worst=0.
def compare(values,strings,kind,tol=5.0001e-7):
    global worst
    if isinstance(values,tr.Tensor): values=values.flatten().tolist()
    assert len(values)==len(strings),(kind,len(values),strings)
    for a,b in zip(values,strings):
        dx=abs(float(a)-float(b)); assert dx<=tol,(kind,a,b,dx)
        worst=max(worst,dx);seen[kind]+=1

def raw(line):return log[line-1]
def line(prefix):
    a=[s for s in log[:218] if s.startswith(prefix)];assert len(a)==1,prefix;return a[0]
def floats(s):return re.findall('[+-]?\\d+\\.\\d+',s)

def rowcheck(s,a,k='bootstraps'):
    cols=re.findall(r'(\S+?)=([+-]\d+\.\d+) \[([+-]\d+\.\d+),([+-]\d+\.\d+)\]',s); assert cols,s
    for name,*v in cols: compare(lim(a[:,LABELS.index(name)]),v,k)

def pct(x):return f'{100*float(x):.3f}%'
def pp(x,roundtrip=True):
    v=Decimal(f'{float(x):.6f}') if roundtrip else Decimal(str(float(x)))
    return f'{100*v:+.3f}'

def main():
    print('=== INFERENCE ===')
    print('Whole-poem draw: B',B,'seed 13027, repeated sites travel together, includes poems with no sites. Intervals 99%, direct vs displayed rounding recorded below.')
    assert len(t)==2944 and int(first.sum())==1069 and min(int(tr.unique(poem[mask[s]]).numel()) for s in ('my-source','your-source'))>=300
    groups={}; tests={}; vals={}; merits={}
    document=(P/'brief.md').read_text(); numbers=floats(document); expected=[]; exact=[]
    def add(value,kind='pp'):
        if kind=='pp':
            expected.append(pp(value)); exact.append(pp(value,False))
        elif kind=='pct':
            expected.append(pct(value)[:-1]);exact.append(expected[-1])
        elif kind=='fac':
            expected.append(pp(value,False));exact.append(expected[-1])
        else:
            expected.append(str(value));exact.append(expected[-1])
    add('0.85','text')
    for grp in ('my-source','your-source','pooled','first','no_prior_名'):
        gm=boot(base,grp); groups[grp]=gm;gd=gm[:,1]-gm[:,0];tests[grp]=gd
        for ix,pr in enumerate('你我'):
            s=line(grp+' | '+pr+'的 |'); cells=s.split(' | ')
            assert list(map(int,cells[2:4]))==[int(mask[grp].sum()),len(poem[mask[grp]].unique())]
            compare(gm[0,ix,:17],floats(cells[-1]),'endpoints')
        rowcheck(line(grp+' paired 我−你'),gd);rowcheck(line(grp+' alternatives'),gd)
        compare((diff[mask[grp],:4]>0).double().mean(0),floats(line(grp+' positive site shares')),'site shares')
        if grp in ('my-source','your-source','pooled'):
            for u in gm[0,:,0]:add(u,'pct')
            for x in lim(gd[:,0]): add(x)
        print(grp, '你的 → 我的 P(名)',*(pct(u) for u in gm[0,:,0]), 'N',*(pp(x) for x in lim(gd[:,0])),'S',*(pp(x) for x in lim(gd[:,3])))
    full=tests['pooled']; pooled=groups['pooled']
    paths=[groups['my-source'][:,1]-groups['your-source'][:,0],(tests['my-source']+tests['your-source'])/2,groups['my-source'].mean(1)-groups['your-source'].mean(1)]
    assert maxabs(paths[0]-paths[1]-paths[2])<1e-10
    for prefix,a in zip(('unmatched native','equal-source within-page','context difference'),paths):rowcheck(line(prefix),a);add(a[0,0])
    add(tests['no_prior_名'][0,0])
    print('unmatched = equal-source pronoun + histories',*(pp(x[0,0]) for x in paths),'no prior 名',pp(tests['no_prior_名'][0,0]))
    for c in [1,3]:
        for x in pooled[0,:,c]:add(x,'pct')
    for x in lim(full[:,3]):add(x)
    add(full[0,6])
    for s in ['pooled paired other probabilities','pooled paired individual log ratios']:rowcheck(line(s),full)
    ratios=full[0,13:17]; assert (ratios>0).all() and ratios.argmax()==1 and ratios.argmin()==3 and full[0,12]>0
    for v in [ratios.max(),ratios.min()]:add(f'{v:+.6f}','raw')
    print('pooled O',*(pct(x) for x in pooled[0,:,1]),'S',*(pct(x) for x in pooled[0,:,3]),'wider S',pp(full[0,6]),'log ratios 歌聲心月',*(f'{v:+.6f}' for v in ratios),'P(月) shift',pp(full[0,12]))
    # Shapley closed form: 1/3 each for switching first/last, 1/6 for each middle case.
    a,b=base[:,0,1:4],base[:,1,1:4]
    pieces=[]
    for i in range(3):
        j,k=[v for v in range(3) if v!=i]
        pieces.append((b[:,i]-a[:,i])*(2*a[:,j]*a[:,k]+a[:,j]*b[:,k]+a[:,k]*b[:,j]+2*b[:,j]*b[:,k])/6)
    fac=tr.stack(pieces,-1);assert maxabs(fac.sum(1)-diff[:,0])<1e-12
    fb=boot(fac); fv=tr.cat((fb,fb.sum(-1,keepdim=True)),1)
    compare(lim(fv),floats(line('pooled N difference by factor')),'Shapley')
    print('Shapley pp O G S total',*(pp(x,False) for x in fv[0]))
    for x in fv[0]:add(x,'fac')
    compare((lim(full[:,:4])[:,2]-lim(full[:,:4])[:,1])/2,floats(line('bootstrap 99% half-widths')),'precision')
    # Separate computation of the random-sign scale diagnostic, centered whole poem residuals.
    signs=tr.randint(0,2,(B,N),generator=rng(13029)).double()*2-1
    signed=signs[:,poem]*diff[:,3]; pooled_null=signed.mean(1)
    checks=[]
    for shift in [0.,.04]:
        enough=pooled_null+shift>=.02; alone=int(enough.sum())
        for sel in [mine,~mine]:
            X=signed[:,sel];mu=X.mean(1); centered=X-mu[:,None];clustered=tr.zeros((B,N)).index_add_(1,poem[sel],centered)
            se=clustered.std(dim=1)*N**.5/int(sel.sum()); enough&=mu+shift>2.575829304*se
        checks.append((alone,int(enough.sum())))
    assert checks==[(0,0),(B,B)]
    assert f'bar alone {checks[0][0]} shift +0.04 {checks[1][0]}' in raw(59) and f'null passes {checks[0][1]} shift passes {checks[1][1]}' in raw(60)
    print('poem sign flips seed 13029, null vs +0.04, (pooled, plus source-normal checks)',checks, 'of',B,'scale only. Actual half widths NOGS',*((lim(full[:,:4])[:,2]-lim(full[:,:4])[:,1])/2).tolist())
    offset=66
    for h in HEADS:
        for mode in MODES:
            if mode=='cut': continue
            key=h+'.'+mode
            # Orient the two gain measures explicitly. Base and patched in 你, 我 order.
            arm=values[key]; mirror=tr.stack((arm[:,0]-base[:,0],base[:,1]-arm[:,1]),1)
            contribution=mirror.mean(1); av=boot(contribution,'long' if mode.endswith('6') else 'pooled');vals[key]=av
            s=raw(offset);offset+=1;assert s.startswith(h+' '+mode+' N=');rowcheck(s,av,'intervention')
            if mode in ('V','K','VKU'):
                mirrors=boot(mirror);merits[key]=mirrors
                for v in [mirrors[:,0],mirrors[:,1],boot(contribution,'my-source'),boot(contribution,'your-source'),av]+([boot(contribution,'long')] if mode!='VKU' else []):
                    rowcheck(raw(offset),v,'mirror/source/sensitivity');offset+=1
                compare(av[0,13:17],floats(raw(offset)),'patch log ratios');offset+=1
        tab=[vals[h+'.V'][0,i] for i in [1,0,3]]+[vals[h+'.'+z][0,3] for z in ('K','V2')]
        print(h,'V:O N S, K:S, V2:S',*(pp(x) for x in tab));
        for x in tab:add(x)
    assert offset==186 and f'n= {int(eligible.sum())}' in raw(65)
    for c in merits['L1H0.V'][0,:,3]:add(c,'fac')
    for x in lim(vals['L1H0.V'][:,3]):add(x)
    for c in ['U','VKU']:add(vals['L1H0.'+c][0,3])
    print('L1H0 V S inserted 我 gain then 你 loss',*(pp(x,False) for x in merits['L1H0.V'][0,:,3]), 'U',pp(vals['L1H0.U'][0,3]),'VKU',pp(vals['L1H0.VKU'][0,3]))
    print('Exploratory strict punctuation only 。？！ and comma, not whitespace or ~, L1H0 V insert 我, loss inserting 你, and mirrored pp')
    for x in [*merits['L1H0.V'][:,:,17].T,vals['L1H0.V'][:,17]]:print(*(pp(v,False) for v in lim(x)))
    passes={};wins={}
    for key,dirsite in D['null'].items():
        h,mode=key.split('.'); z=vals[key][:,3];sgn=1 if z[0]>0 else -1
        aligned=sgn*z
        ref=dirsite.mean(0).abs();wins[key]=int((ref<aligned[0]).sum())
        earlier=aligned-vals[key+'2'][:,3].abs();alt=aligned-vals[h[:3]+'1.'+mode][:,3].abs()
        above=bool((lim(merits[key][:,:,3]*sgn)[:,1]>0).all())
        ok=above and aligned[0]>=.015 and lim(earlier)[1]>0 and lim(alt)[1]>0 and wins[key]>=61
        passes[key]=sgn if ok else 0
        s=line(f'{h} {mode} S ');assert f'beat {wins[key]}/64' in s and s.endswith({-1:'OPPOSITION',0:'NO PASS',1:'POSITIVE'}[passes[key]])
        compare(tr.cat((lim(z),ref.sort().values[[31,63]],lim(alt),lim(earlier))),floats(s),'direction/control')
        print(key,*(pp(x) for x in lim(z)),f'beat {wins[key]}/64','signed call',passes[key],'99% lower vs other head, earlier slot:',pp(lim(alt)[1]),pp(lim(earlier)[1]))
    assert wins['L1H0.V']==64 and wins['L1H0.K']==59 and wins['L0H0.V']==2
    shared={};left={}
    for h in HEADS+['all']:
        cut=values[h+'.cut' if h!='all' else 'allcut']
        shared[h]=boot((base-cut).mean(1));left[h]=boot(cut[:,1]-cut[:,0]);rowcheck(line(h+' intact−cut'),shared[h]);rowcheck(line(h+' remaining paired gap'),left[h])
        if h in ['L0H0','L1H0']:
            brake=bool(lim(shared[h][:,1])[1]>.01 and maxabs(lim(shared[h][:,3])[1:])<.01 and not any(passes[h+'.'+m] for m in 'VK'))
            assert line(h+' opening-only brake').endswith(str(brake))
            print(h,'opening-only',brake,'mean intact-cut S O, remaining text S',pp(shared[h][0,3]),pp(shared[h][0,1]),pp(left[h][0,3]))
    add(shared['L0H0'][0,3]);add(pp(-shared['L0H0'][0,1])[1:],'unsigned');add(left['L0H0'][0,3]);add(left['L1H0'][0,3]);add('8.88178','gate');add('6.21725','gate')
    assert numbers==expected,[(i,x,y) for i,(x,y) in enumerate(zip(numbers,expected)) if x!=y]
    print('brief semantics, all decimals match with supplied unit conversion:',len(numbers),'direct single-rounding alternatives:',[(a,b) for a,b in zip(expected,exact) if a!=b])
    idx_expect=[pct(pooled[0,0,0])[:-1],pct(pooled[0,1,0])[:-1],*(pp(x) for x in [full[0,3],vals['L1H0.V'][0,3],vals['L1H0.K'][0,3],vals['L0H0.V'][0,3]])]
    assert floats((P/'index_line.txt').read_text())==idx_expect and floats((P/'followups.json').read_text())==[pp(vals['L1H0.V'][0,3])]
    print('index',*idx_expect,'and followup decimal checked')
    v=vals['L0H0.V'][:,3]; k=vals['L0H0.K'][:,3];compare(tr.cat((lim(v-.5*full[:,3]),lim(v-k.abs()))),floats(raw(207)),'C contrasts'); compare([v[0]/full[0,3]],floats(raw(208)),'C ratio')
    def paired(i,minimum):return bool(full[0,i]>=minimum and min(lim(tests[z][:,i])[1] for z in ['my-source','your-source'])>0)
    A=paired(0,.03);Btest=paired(3,.02);C=bool(Btest and passes['L0H0.V']==1 and v[0]>=full[0,3]/2 and v[0]>k[0].abs())
    Dtest=all(maxabs(lim(vals['L1H0.'+j][:,3])[1:])<.01 for j in ['V','K','VKU'])
    calls=[A,Btest,C,Dtest]; assert [raw(i) for i in range(211,215)]==[j+(' PASS' if yes else ' FAIL') for j,yes in zip('ABCD',calls)]
    assert calls==[True,True,False,False] and 'PARTIALLY SUPPORTED 2/4' in raw(215)
    print('Raw checks',sum(seen.values()),dict(seen),'max abs discrepancy to 6 places',worst)
    print('A B C D',calls,'PARTIALLY SUPPORTED 2/4; all reported decision calls reproduced.')
    assert digest(WEIGHT)==WANTED and digest(Path('PREREG.md'))=='df254099e787d5e3807c49d9bf75047d7437e964c71004b3c6f2db34e17951ba'
    print('weights and verifier registration final',digest(WEIGHT),digest(Path('PREREG.md')))
    print('STATISTICAL AUDIT PASS')

if __name__=='__main__':
    with open('inference.txt','w',buffering=1) as dest,contextlib.redirect_stdout(dest):main()
    Path('output.txt').write_text(record+Path('inference.txt').read_text())
    print('statistical audit complete')
