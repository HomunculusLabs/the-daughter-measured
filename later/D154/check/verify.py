"""D154-v: reconstruct tables, sample-level evidence, decisions and numeric receipts.
Run after rerun.py via the same dpy. No model needed here.
"""
import sys, re, csv, json, contextlib, math
sys.dont_write_bytecode=True
from rerun import here,src,cut,labels,th,targets,cards,verbs,guard,fmt,sha
th.set_num_threads(1)
source=(src/'output.txt').read_text()
L=source.splitlines()
SAMP=512
R=2000
DRAWS=th.randint(0,SAMP,size=(R,SAMP),generator=th.Generator().manual_seed(1541227))
WT=th.stack([th.bincount(a,minlength=SAMP) for a in DRAWS]).to(fmt)/SAMP
assert (WT.sum(1)==1.).all()

def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f,delimiter='\t'))

def testgrid(name, rows, keys, truth):
    # keys are labels, truth is exhaustive keyed dictionary of remaining values
    n=num=cat=0; err=0.; seen=set()
    for row in rows:
        k=tuple(row.pop(x) for x in keys)
        assert k not in seen and k in truth,k
        seen.add(k); n+=1
        entry=truth[k]; assert row.keys()==entry.keys(),(k,row.keys(),entry.keys())
        for col,val in entry.items():
            if isinstance(val,(str,int)):
                cat+=1
                assert str(val)==row[col],(k,col,val,row[col])
            else:
                num+=1; diff=abs(float(val)-float(row[col])); err=max(err,diff)
                assert diff<1e-9,(name,k,col,val,row[col],diff)
    assert seen==truth.keys()
    print(name,'all rows',f'{n}/{len(truth)}','exact integer/special cells',cat,'float cells',num,'max error',err)

def read_stats(kind):
    o=th.load(here/('tmp-'+kind+'.pt'),map_location='cpu',weights_only=True)
    p=o['pool']; mu={k:t.mean(0) for k,t in o['scores'].items()}
    rr={}
    for c in (['intact','疼'] if kind=='anchor' else ['intact']+list(cards)):
        b=th.stack([mu[c,d] for d in p])
        for i,d in enumerate(p):rr[c,d]=(b<b[i]).sum(0)+1
    return o,mu,rr

def check_anchor():
    o,mu,rr=read_stats('anchor'); p=o['pool']; truth={}
    for name,f in [('full',0),('nonPERSON',1)]:
        for i,t in enumerate(targets):
            for d in p:
                truth[name,t,d]=dict(scale=o['scale'][d], intact_bits=mu['intact',d][i,f],donor_bits=mu['疼',d][i,f],zero_bits=mu['疼','0'][i,f],intact_rank=int(rr['intact',d][i,f]),donor_rank=int(rr['疼',d][i,f]))
    testgrid('20261225-burn-D26-repl.cut1/donors.tsv',read(cut/'donors.tsv'),['outcomes','target','donor'],truth)
    r=rr['疼','疼'][:,1].tolist()
    win=min(p,key=lambda d:float(mu['疼',d][0,1]))
    print('anchor: both ranks 564/564 rows; N intact',int(rr['intact','疼'][0,1]),'vs 愛, N donors',r,'愛 winner',win)
    assert win=='等' and int(rr['intact','疼'][0,1])==1 and r==[13,1,1,1,1,1]

def check_grid(o,mu,rr):
    p=o['pool']; truth={}; extras={}
    for (c,d),x in mu.items():
        for i,t in enumerate(targets):
            dat=dict(scale=1. if c=='intact' else o['scale'].get(d,0.))
            dat.update(zip(('P_N','P_close_given_N','P_K','P_star_given_K'),o['summaries'][c,d]))
            dat.update(zip(labels,x[i]))
            for f in (0,1,5):dat['rank_'+labels[f]]=int(rr[c,d][i,f]) if d in p else '-'
            truth[c,d,t]=dat
            if c in ('intact','疼'):
                extras[c,d,t]=dict(zip(['K_noStar','N_noSigns'],o['sens'][c,d][i]))
    testgrid('cross.tsv',read(src/'cross.tsv'),['card','donor','target'],truth)
    testgrid('sensitivity.tsv',read(src/'sensitivity.tsv'),['treatment','candidate','target'],extras)
    print('targets',targets)
    for f in (0,1,5):
        print('P1',labels[f],'intact',rr['intact','疼'][:,f].tolist(),'donor',rr['疼','疼'][:,f].tolist(),'vs 愛',str(int(rr['疼','疼'][0,f]))+'/47','ordinary first',str(int((rr['疼','疼'][1:,f]==1).sum()))+'/5')
        for c,d in [('intact','疼'),('intact','等'),('疼','疼'),('疼','等'),('疼','0')]:
            print(labels[f],c,d,'vs 愛',format(mu[c,d][0,f],'.6f'),'rank',str(int(rr[c,d][0,f]))+'/47' if d in p else 'unranked')
    for i,lab in enumerate(('K_noStar','N_noSigns')):
        own=o['sens']['疼','疼'][:,i]
        r=1+th.stack([o['sens']['疼',d][:,i]<own for d in p]).sum(0)
        print(lab,'疼 donor ranks',r.tolist())
        if not i:
            assert (r==rr['疼','疼'][:,5]).all()
            b=th.stack([o['sens']['疼',d][:,i] for d in p])
            changed=sum(int(((1+(b<b[j]).sum(0))!=rr['疼',d][:,5]).sum()) for j,d in enumerate(p))
            print('K_noStar: changes to ranks of all donors, not just 疼:',f'{changed}/{b.numel()}','native 疼 ranks: unchanged on all',len(targets),'targets')
    for f in (1,5):
        own=o['scores']['疼','疼'][o['strict'],:,f].mean(0)
        r=1+th.stack([o['scores']['疼',d][o['strict'],:,f].mean(0)<own for d in p]).sum(0)
        intact=th.stack([o['scores']['intact',d][o['strict'],0,f].mean() for d in p])
        ir=1+int((intact<intact[p.index('疼')]).sum())
        print('strict',int(o['strict'].sum()),labels[f],'疼 donor ranks',r.tolist(),'intact vs 愛',ir)
        assert ir==1 and (r==rr['疼','疼'][:,f]).all()

def check_content(o):
    p=o['pool']; truth={}; vals={}
    for short,field in [('P','probs'),('JS','terms')]:
        z=o[field]
        for d,label in [('疼','native'),('0','zero'),('等','等')]: vals[short+'_'+label]=z['疼',d]
        vals[short+'_others']=th.stack([z['疼',d] for d in p if d!='疼']).mean(0)
    for i,t in enumerate(targets):
        for j,s in enumerate(o['symbols']):
            truth[t,s]={k:(m[i,j] if k.startswith('JS') else m[j]) for k,m in vals.items()}
            truth[t,s]['P_target']=o['probs']['intact',t][j]
    testgrid('content.tsv',read(src/'content.tsv'),['target','symbol'],truth)
    for s in '的著':
        row=truth['愛',s]; av=sum(truth[t,s]['P_target'] for t in verbs)/len(verbs)
        print('K',s,'愛',f"{row['P_target']:.2%}",'疼',f"{row['P_native']:.2%}",'等',f"{row['P_等']:.2%}",'ordinary mean',f'{av:.2%}')
    for key in ['JS_native','JS_等','JS_others']:
        x=vals[key]
        if key!='JS_native': x=x-vals['JS_native']
        print('K leading absolute terms for 愛:',key,'vs native' if key!='JS_native' else '',*[o['symbols'][i]+f'{float(x[0,i]):+.6f}' for i in x[0].abs().argsort(descending=True)[:6]])

def ci(x):
    samples=WT.mv(x)
    lo,hi=th.quantile(samples,th.tensor([.025,.975],dtype=fmt)).tolist()
    return float(x.mean()),lo,hi

def fmtci(z):
    return '%+.6f [%+.6f, %+.6f]'%z

def resampled_rank(o,c,f):
    data=th.stack([o['scores'][c,d][:,:,f] for d in o['pool']],-1)
    v=(WT@data.flatten(1)).reshape(R,len(targets),len(o['pool']))
    return 1+(v<v[:,:,o['pool'].index('疼')].unsqueeze(-1)).sum(2)

def check_ranks(o,mu,rr):
    print('P1, paired prefix bootstrap: 2000 draws 1541227, 95% pointwise')
    n=resampled_rank(o,'疼',1); k=resampled_rank(o,'疼',5); ir=resampled_rank(o,'intact',1)[:,0]
    ok=(n[:,0]>=5)&(n[:,1:]==1).all(1)&(ir==1)
    exact=ok&(n[:,0]==13)
    print('registered pattern',f'{int(ok.sum())}/2000','exact first row including rank 13',f'{int(exact.sum())}/2000')
    # Separately index the resampled pages and sort all candidates, rather than using multiplicity weights.
    p=o['pool']; j=p.index('疼'); x=th.stack([o['scores']['疼',d][:,0,1] for d in p],1)
    direct=th.cat([x[draw].mean(1) for draw in DRAWS.split(32)])
    vals,ids=direct.sort(1); direct_rank=ids.argsort(1)[:,j]+1
    assert th.equal(direct_rank,n[:,0]) and (vals.diff(dim=1)>0).all()
    print('independent sort: exact row',f'{int((direct_rank==13).sum())}/{R}','other ranks at resamples (zero-based)',[(int(i),int(direct_rank[i])) for i in th.where(direct_rank!=13)[0]])
    print('P1 cut: intact first, donor rank >=5 vs 愛, first for every ordinary target. Minimum observed rank:',int(n[:,0].min()))
    for lab,r in [('N',n),('K',k)]:
        print(lab,'疼 vs 愛 rank distribution',dict(zip(*[a.tolist() for a in r[:,0].unique(return_counts=True)])),'all 5 ordinary wins',int((r[:,1:]==1).all(1).sum()))
    assert ok.all()
    for f in (0,1,5):
        for i,t in enumerate(targets):
            comp=min((d for d in o['pool'] if d!='疼'),key=lambda d:mu['疼',d][i,f])
            entry=next(x for x in L if x.startswith(labels[f]+' '+t+' intact '))
            print('best other paired minus 疼',labels[f],t,comp,end=' ')
            for d in (comp,'0'):
                delta=o['scores']['疼',d][:,i,f]-o['scores']['疼','疼'][:,i,f]
                s=fmtci(ci(delta))
                assert s in entry,(s,entry)
                if d!='0':print(s)
    for f in (1,5):
        cells=[(c,t) for c in targets for t in verbs if t!=c]
        wins=[]; yes=zero=top=0
        for c,t in cells:
            i=targets.index(t); pos=int(rr[c,'疼'][i,f]); v=mu[c,'疼'][i,f]
            if pos==1:wins.append(c+':'+t)
            top+=int(pos<=4)
            yes+=int(th.stack([mu[c,d][i,f] for d in o['pool'] if d!='疼']).mean()>v)
            zero+=int(mu[c,'0'][i,f]>v)
        print(labels[f],'beat mean',str(yes)+'/25','beat zero',str(zero)+'/25','top decile',str(top)+'/25','first',str(len(wins))+'/25',*wins)
        assert ('wins outside 疼 (card:target) '+' '.join(wins)) in source
        print('K/N rank of 疼 on matching home cards for ordinary targets',labels[f],[int(rr[c,'疼'][targets.index(c),f]) for c in verbs])
    assert int(rr['intact','疼'][0,1])==1 and int(rr['疼','疼'][0,1])>=5 and (rr['疼','疼'][1:,1]==1).all()
    print('P1 REPLICATED')

def effects(o,rivals):
    # Pair by page and give every included card-target cell equal weight (a balanced grid).
    gain={}
    for c in cards:
        gap=th.stack([o['scores'][c,d] for d in rivals]).mean(0)-o['scores'][c,'疼']
        for i,t in enumerate(targets):gain[c,t]=gap[:,i]
    def avg(items):return th.stack(list(items)).mean(0)
    al=gain['疼','愛']; on=avg(gain['疼',t] for t in verbs)
    off=avg(gain[c,t] for c in targets for t in verbs if c!=t)
    do=avg(gain[c,t]-gain[c,'愛'] for c in verbs for t in verbs if c!=t)
    return {'A_love':al,'A_on':on,'A_off':off,'A_interaction':on-off,'2off-on':off*2-on,'D_on':on-al,'D_other':do,'D_interaction':on-al-do}

def check_effects(o,rr):
    rivals=o['pool'].replace('疼',''); print('norm-matched rivals',len(rivals))
    e=effects(o,rivals); truth={}
    for i in range(SAMP):
        row={'strict':int(o['strict'][i])}
        for key,mat in e.items():row.update({key+'_'+lab:mat[i,f] for f,lab in enumerate(labels)})
        truth[(str(i),)]=row
    testgrid('paired-effects.tsv',read(src/'paired-effects.tsv'),['fresh_index'],truth)
    for key,mat in e.items():
        for j in range(1,6):
            v=key+' '+labels[j]+' '+fmtci(ci(mat[:,j]))
            assert v in L,v
            if j in [1,5] or key=='D_on':print(v)
    d=e['D_on']; cl=d[:,2]+d[:,3]; majority=2*cl-d[:,1]
    lost=int(((rr['疼','疼'][1:,1]<=4)&(rr['疼','疼'][1:,5]>4)).sum())
    print('D_on shares: closure including class mass',f'{cl.mean()/d[:,1].mean():.2%}','within remainder',f'{d[:,4].mean()/d[:,1].mean():.2%}')
    print('closure majority margin',fmtci(ci(majority)),'lost top decile',f'{lost}/5','needed 3/5')
    assert fmtci(ci(majority)) in source and ci(d[:,1])[1]>0 and ci(majority)[2]<=0 and lost<3
    print('P2 REFUTED')
    for label,z in [('closure majority',majority),('retention threshold N',e['2off-on'][:,1]),('specificity interaction N',e['D_interaction'][:,1])]:
        # Resolution diagnostic only; the preregistered paired bootstrap decides every test.
        se=float(z.std())/math.sqrt(len(z))
        print('paired prefix precision',label,'SE bits %.7f'%se,'mean/SE %.3f'%(float(z.mean())/se))
    for j in [1,5]:
        half=ci(e['2off-on'][:,j]); on=ci(e['A_on'][:,j]); off=ci(e['A_off'][:,j])
        call='TRANSFERABLE' if off[1]>0 and half[1]>0 else 'CARD-CONCENTRATED' if on[1]>0 and half[2]<0 else 'UNRESOLVED'
        v=f'P3 {labels[j]} {call} off/on {off[0]/on[0]:.2%}'
        assert v in source
        print(v,'half margin',fmtci(half))
    reduced=effects(o,''.join(x for x in rivals if x not in verbs))
    for label,data in [('exclude ordinary donors',reduced),('strict',{k:v[o['strict']] for k,v in e.items()})]:
        for j in [1,5]:
            s=' '.join('%+.6f'%float(v[:,j].mean()) for v in data.values())
            assert any(line.startswith(label) and line.endswith(s) for line in L),s
            print(label,labels[j],s)
    for name in ['等','0']:
        for key,mat in effects(o,name).items():
            if key in ('A_on','A_off','A_love','D_on','D_other'):
                assert 'N CI '+fmtci(ci(mat[:,1]))+' K CI '+fmtci(ci(mat[:,5])) in source
    print('Control checks: leave-target-donors-out, strict, fixed cut1 rival and zero exact to printed precision.')

def audit_documents():
    print('SOURCE PINS / ARTIFACTS')
    for path in sorted(src.iterdir()):
        tag=sha(path)
        print(path.name,tag)
        if path.name not in {'index_line.txt','brief.md','followups.json','receipts.py','output.txt'}: assert tag in source
    assert (src/'PREREG.md').stat().st_mtime < (src/'analyze.py').stat().st_mtime < (src/'anchor-prefixes.jsonl').stat().st_mtime < (src/'fresh-prefixes.jsonl').stat().st_mtime < (src/'brief.md').stat().st_mtime
    assert 'pre sha256 PREREG.md '+sha(src/'PREREG.md') in source and 'post sha256 PREREG.md '+sha(src/'PREREG.md') in source
    assert 'ANCHOR PASS' in source and source.index('ANCHOR PASS')<source.index('Phase 2:')
    print('mtime order PREREG < analysis < anchor < fresh < brief; anchor gate before phase 2')
    for fname in ['brief.md','index_line.txt','followups.json']:
        contents=(src/fname).read_text()
        if fname=='brief.md':
            assert contents.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
            assert all('\n## '+title+'\n' in contents for title in ['Verified','What it means','Open questions'])
        if fname=='index_line.txt':assert len(contents.splitlines())==1
        if fname=='followups.json':
            q=json.loads(contents);assert len(q)<=2 and all(set(v)=={'title','goal'} for v in q)
            print('followups items',len(q),'shape ok')
        count=0
        for i,line in enumerate(contents.splitlines(),1):
            tokens=re.findall(r'[+-]?\d+(?:\.\d+)?(?:/\d+)?(?:e-\d+)?%?',line)
            if tokens:
                print(fname,'line',i,'numbers:',*tokens)
                for v in tokens:assert v in source,(v,line)
                count+=len(tokens)
        print(fname,'numeric tokens',count,'missing 0')
    print('Source output line crosswalk: design 5-14,28-42; anchor 21-34; ranks/strict/unknown 56-77,115-135; paired estimates and tests 137-204; crossed grid and retention 205-235,298-299; character examples 259-260,286-297; author numeric gate 41 and hashes 1-4,268-279.')

@th.inference_mode()
def verify():
    print((here/'measurement.txt').read_text(),end='')
    audit_documents();check_anchor()
    o,mu,rr=read_stats('fresh')
    check_grid(o,mu,rr);check_content(o);check_ranks(o,mu,rr);check_effects(o,rr)
    guard('verified')
    print('D154-v all numerical assertions passed, no deviations from audit PREREG.')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8',buffering=1) as log,contextlib.redirect_stdout(log): verify()
    print('D154-v replay checks complete. See output.txt')
