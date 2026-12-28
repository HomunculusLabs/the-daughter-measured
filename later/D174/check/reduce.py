"""Re-derive every D174 statistic from the independently validated raw P-Q contrasts. Via dpy."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import gzip,json,csv,math,hashlib,os,re,statistics,itertools
from collections import Counter,defaultdict
import torch
from replay import A, OUT, tsv, sha, F, when
assert 'PASS full independent replay' in OUT.read_text()
torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
assert torch.get_num_threads()==1 and os.nice(0)>=15
original=(A/'output.txt').read_text();text=original.splitlines()
config=json.loads(F.with_name('config.json').read_text());letters=config['vocab']
prereghash=sha(Path('PREREG.md')); src_hash=sha(Path(__file__))
loglines=[]
def log(*s):
    line=' '.join(map(str,s));loglines.append(line);print(line,flush=True)
log('D174-v reduction',when(),src_hash,'PREREG',prereghash)
log('D174 controlled D104 crossover. Stock, cut, fixed queries, L0H0 local swaps. Full 128 rows, subset first 96 rows.')

def scalar(score,i,a):
    # use scalars, pulling query and key histories separately
    def two(k,h):return tuple(score[k][i][h][a:a+2])
    def margin(z):return (z[0]-z[1])/2
    def win(z,h):return int(z[h]>0>z[1-h])
    def T(k):return (margin(two(k,0))-margin(two(k,1)))/2
    def wins(k):return [win(two(k,h),h) for h in [0,1]]
    grid={(q,j):two(('off' if q==j else 'opposite'),q) for q in (0,1) for j in (0,1)}
    k=sum(margin(grid[q,0])-margin(grid[q,1]) for q in [0,1])/4
    r=sum(margin(grid[0,j])-margin(grid[1,j]) for j in [0,1])/4
    assert abs(T('off')-k-r)<1e-10 and T('bare')==0 and sum(wins('bare'))==0
    vals={'T':T('off'),'K':k,'R':r,'M0':margin(grid[0,0]),'M1':-margin(grid[1,1]),
          'stockT':T('stock'),'stockWin':sum(wins('stock'))/2,'stockBoth':min(wins('stock')),
          'win':sum(wins('off'))/2,'fixedWin':sum(win(z,j) for (q,j),z in grid.items())/4,
          'both':min(wins('off')),'bare':T('bare'),'bareWin':sum(wins('bare'))/2}
    for s in 'VDW':
        vals['transfer'+s]=(T('off')-T(s))/2
        vals['winAfter'+s]=sum(wins(s))/2
    for u,v in [('W','D'),('resid','span')]:
        for s,t in [(u,v),(v,u)]:vals['phi'+s]=((T('off')-T(s))+(T(t)-T('V')))/4
        assert abs(vals['phi'+u]+vals['phi'+v]-vals['transferV'])<1e-10
    return vals

records={}; ys={}; anchor=None
with gzip.open(A/'trials.jsonl.gz','rt') as inp:
    for ln in inp:
        row=json.loads(ln); pn,f,bi,tr=[row[s] for s in ['kind','far','block','trade']]
        key=(pn,f,bi*2+tr); assert key not in records
        counts=[];page=[]
        for i,(ids,cols) in enumerate(zip(row['prefix_plus_ABCD'],row['cols'],strict=True)):
            p,q,x,z=cols; token=ids[p]; others=[j for j,c in enumerate(ids[:-4]) if c==token]
            assert p in others and q in others and len(others)>=2
            counts.append(len(others))
            real,decoy=(scalar(row['d'],i,a) for a in (0,2));page.append((real,decoy))
            if anchor is None:
                anchor=real
                log('First illustration',letters[ids[p-1]]+letters[token],letters[ids[q-1]]+letters[token], 'positions zero-based',p,q,'among',len(others),others,'ordinals',others.index(p)+1,others.index(q)+1)
                log('First off margins M0 %+0.6f M1 %+0.6f T %+0.6f K %.6f'%(real['M0'],real['M1'],real['T'],real['K']))
                log('First page (newlines escaped)',json.dumps(''.join(letters[j] for j in ids[:-4]),ensure_ascii=False))
        ys[key]=counts; records[key]=page

blocks={(r['panel'],int(r['block'])):r for r in tsv('blocks.tsv')}
paired=tsv('pair_means.tsv'); keys=list(paired[0])[11:]; assert len(keys)==4*len(anchor)
idx={k:i for i,k in enumerate(keys)}
xvals={};stats_by_pair={}; err=[];edges={};same=[]
for row in paired:
    pn,f,i=row['panel'],int(row['far']),int(row['pair']);key=(pn,f,i)
    assert key not in xvals
    block=blocks[pn,i//2]
    e=('AB','CD','AD','CB')[2*f+(i%2)]
    assert row['chars']==''.join({'\n':'⏎',' ':'␣'}.get(letters[int(block[k])],letters[int(block[k])]) for k in e)
    assert [row[v] for v in ['cue1','cue2','count1','count2','cos']]==[block[e[0]],block[e[1]],block['n'+e[0]],block['n'+e[1]],block['cos'+e]]
    assert int(row['sameCard'])==int((pn=='exact' and i==f==0) or pn in ('punct','sign'))
    if pn=='main' and f==0 and row['sameTags']=='1':same.append(i)
    edges[key]=row['chars']
    vals=[]
    for (real,other),(_,sh) in zip(records[key],records[pn,f,i^1],strict=True):
        fields={}
        for k,v in real.items():fields.update({k:v,k+'.sham':sh[k],k+'.gap':v-sh[k],k+'.pageSham':other[k]})
        assert fields.keys()==idx.keys();vals.append([fields[k] for k in keys])
    t=torch.tensor(vals);xvals[key]=t
    err.extend(abs(x-float(row[k])) for k,x in zip(keys,t.mean(0).tolist(),strict=True))
assert len(xvals)==len(records) and max(err)<1e-10
log('pair_means.tsv rows',len(xvals),'mean fields',len(err),'worst absolute error',max(err))

def group(p,f=0,stop=None):return torch.stack([xvals[p,f,i] for i in range(stop or sum(k[:2]==(p,f) for k in xvals))])
near=group('main');far=group('main',1);tw=group('exact',0,1);twf=group('exact',1,1)
five=group('sign');cs=group('punct',0,1)
panels={'near':near,'far':far,'far-minus-near':far-near,'twin-裏裡':tw,'twinFar-裏曾':twf,'twinDiff-0':twf-tw,'five':five,'commaSpace':cs,'allSigns':torch.cat([five,cs])}
for t in [near,far,five]:
    for k in anchor:
        err=(t[:,:,idx[k+'.pageSham']]-t[:,:,idx[k+'.sham']]).mean(0).abs().max().item();assert err<1e-12
log('same-page sham and traded-cue sham agree after pooling both roles on each complete page')
for name,t in [('near',near),('far',far)]:
    printmeans=t[:,:,idx['K.gap']].mean(1)
    log(name,'K.gap positive pair means',int((printmeans>0).sum()),'of',len(t))
log('same tags',len(same),'nearest K.gap %.6f'%near[same,:,idx['K.gap']].mean())
log('Diagnostic: number of y tokens among all earlier positions (not a selection condition)')
for pn,f,n in [('main',0,72),('main',1,72),('exact',0,1),('sign',0,10),('punct',0,1)]:
    multiplicity=torch.tensor([ys[pn,f,i] for i in range(n)])
    log(pn,f,'exactly two',int((multiplicity==2).sum()),'additional copies',int((multiplicity>2).sum()),'of',multiplicity.numel(),'min/max',int(multiplicity.min()),int(multiplicity.max()))
    if pn=='main' and not f:
        log('near y multiplicity histogram',dict(sorted(Counter(multiplicity.flatten().tolist()).items())))
        for sel in [multiplicity==2,multiplicity>2]:
            if sel.any():log('diagnostic stratum n',int(sel.sum()),'templates touched',int(sel.any(0).sum()),'K.gap %.6f win.gap %.6f'%(near[sel][:,idx['K.gap']].mean(),near[sel][:,idx['win.gap']].mean()))

votes=['stockT','stockT.gap','stockWin.gap','K','K.gap','win.gap','fixedWin.gap']
leaveouts=[]
for c in '~。⏎？！':
    leave=five[[c not in edges['sign',0,i] for i in range(10)]];assert len(leave)==6
    pts={k:float(leave[:,:,idx[k]].mean()) for k in votes};leaveouts.append(pts)
    summary=' '.join('%s %.6f'%(k,x) for k,x in pts.items());assert 'five excluding focal pairs with '+c+' '+summary in original
    log('five excluding focal pairs with',c,summary)

# Product multinomial bootstrap. Bincount the sampled indices separately per axis.
B=4096
def probs(n,seed):
    g=torch.Generator().manual_seed(seed)
    draws=torch.randint(0,n,(B,n),generator=g)
    tags=(draws+torch.arange(B)[:,None]*n).reshape(-1)
    return torch.bincount(tags,minlength=B*n).view(B,n).double()/n

def dist(x,pm,cm):
    # x is cluster x page x metric; weight page axis first and then collapse clusters.
    t=x.transpose(0,1).flatten(1)
    return torch.cat([torch.bmm(c[:,None,:],(p@t).view(len(c),len(x),-1))[:,0] for p,c in zip(pm.split(128),cm.split(128))])

def summary(batch):
    # independent linear interpolation of marginal percentiles
    order=batch.sort(0).values
    def one(q):
        k,r=divmod((len(order)-1)*q,1);k=int(k)
        return order[k]*(1-r)+order[k+1]*r
    se=batch.std(0)
    return torch.stack([one(.025),one(.975),se,se*2.802],1)

rows=tsv('intervals.tsv'); expected={(r['panel'],r['resample'],r['metric']):r for r in rows};assert len(expected)==len(rows)
errs=[];est={};primary={};points={}
log('Marginal 95% intervals, 4096 draws, MDE80 approximation 2.802 x bootstrap SE; power is not joint')
for name,t in panels.items():
    n,pg,m=t.shape
    point=t.mean((0,1));points[name]=point
    pm=probs(pg,1740300); methods={'page':summary(pm@t.mean(0))}
    if n>1:
        for label,v in [('pair',t)]+([('block',(t[::2]+t[1::2])/2)] if name in ('near','far','far-minus-near') else []):
            cm=probs(len(v),1740301 if label=='pair' else 1740302)
            methods[label]=summary(cm@v.mean(1));methods[label+'Xpage']=summary(dist(v,pm,cm))
    primary[name]=('blockXpage' if 'blockXpage' in methods else 'page')
    for method,stats in methods.items():
        est[name,method]=stats
        for k,ind in idx.items():
            ref=expected.pop((name,method,k)); assert (n,pg)==(int(ref['pairs']),int(ref['pages']))
            errs.extend(abs(a-float(ref[col])) for a,col in zip([point[ind].item()]+stats[ind].tolist(),['mean','lower','upper','se','mde80'],strict=True))
assert not expected and max(errs)<1e-9
log('intervals.tsv rows',len(rows),'fields',len(errs),'max error mean/percentiles/SE/MDE80',max(errs))

def ci(name,k,method=None):return est[name,method or primary[name]][idx[k]].tolist()
def mean(name,k):return float(points[name][idx[k]])
def fmt(name,k,method=None):
    lo,hi,_,md=ci(name,k,method);return (f'{mean(name,k):.6f} [{lo:.6f}, {hi:.6f}]')

def eligible(name,k):return ci(name,k)[0]>0 and (name!='five' or all(x[k]>0 for x in leaveouts))
for name,t in panels.items():
    log(name,'pairs',len(t),'pages',t.shape[1],'primary',primary[name])
    for k in ['stockT','stockWin','K','win','fixedWin','both','transferV','phiW','phiD','phiresid','bare','bareWin']:
        match=f'{name} {k} '+ ' '.join(fmt(name,k+u) for u in ('','.sham','.gap'))
        if k in ('bare','bareWin') and 'Diff' in name or (k in ('bare','bareWin') and name=='far-minus-near'):continue
        assert match in original,match
        if k not in ['bare','bareWin']:log(match,'MDE80 gap %.6f'%ci(name,k+'.gap')[3])
    for mth in ['page','pair','pairXpage','block','blockXpage']:
        if (name,mth) in est:log(name,'K.gap',mth,fmt(name,'K.gap',mth))
    if name in ('far-minus-near','twinDiff-0'):continue
    for k,factor in [('stockWin',2),('win',2),('fixedWin',4),('both',1)]:
        den=len(t)*t.shape[1]*factor
        rates=[mean(name,k+u) for u in ('','.sham','.pageSham')]
        lo,hi=ci(name,k+'.gap')[:2]
        seq=f'{name} {k} real/own-sham/page-sham counts '+' '.join(str(round(r*den)) for r in rates)+f' of {den} rates '+' '.join(f'{r*100:.3f}%' for r in rates)+' gap vs own %+.3f pp [%+.3f, %+.3f]'%(100*mean(name,k+'.gap'),100*lo,100*hi)
        assert seq in original,seq
        log(seq)
    gates=[eligible(name,k) for k in votes]
    pos=all(gates[:3]);core=all(gates[3:5]);w=all(gates[5:]);assert pos
    verdict=('SUPPORTED' if w else 'PARTIALLY SUPPORTED') if core else ('REFUTED direction' if ci(name,'K')[1]<0 else 'NO CLEAR EVIDENCE for key')
    assert any(line.startswith(name+' stock score True stock win True') and line.endswith('verdict '+verdict) for line in text)
    log(name,'stock T/T-gap/win-gap, K/K-gap, strict/fixed',gates,'verdict',verdict)
assert len(near)//2>=20
for n,k in [('far-minus-near','K.gap'),('near','phiW.gap'),('far-minus-near','phiD.gap')]:
    assert eligible(n,k);log('secondary prediction lower >0',n,k,fmt(n,k))

# Sensitivity only: redraw sets of 8 consecutive page layouts so each alignment retains the full factorial.
log('Sensitivity only: fresh product draws, keep consecutive 8-page label-balance groups intact; not new gates.')
for name,t in panels.items():
    if name=='twinDiff-0':continue
    z=t[:,:,[idx[k] for k in votes]].reshape(len(t),-1,8,len(votes)).mean(2)
    if primary[name]=='page':z=z.mean(0,keepdim=True)
    else:z=(z[::2]+z[1::2])*.5
    sd=summary(dist(z,probs(z.shape[1],1745820),probs(len(z),1745821)))
    log(name,'groups',z.shape[1],*[f'{k} [{lo:.6f}, {hi:.6f}]' for k,(lo,hi,_,__) in zip(votes,sd.tolist())])

# Line-specific numeric crosswalk to the original output. Include identifiers and signed percentages.
num=re.compile(r'(?<![\d.])[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?%?(?!\d|\.\d)')
maplines={2:[1],4:[1],12:[1],14:[24],16:[34,58,57],17:[70,94,93],18:[158,182,181],19:[194,218,217],20:[256,280,279],21:[292,316,315],23:[9,10,11,12,15,120,121],25:[34,52,24,123,59,60,102],27:[13,16,158,152],29:[248,256,243,292,320,328,346,17,19],31:[7],35:[42,43,39],36:[78,79,75],38:[107,44,163,261],40:[7,21,357]}
for fname in ['brief.md','index_line.txt','followups.json']:
    source=(A/fname).read_text();cnt=0
    if fname=='brief.md':
        assert source.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D174') and all('\n## '+s+'\n' in source for s in ['Verified','What it means','Open questions'])
    elif fname=='index_line.txt':assert len(source.splitlines())==1
    else:assert 1<=len(json.loads(source))<=2 and all(set(x)=={'title','goal'} for x in json.loads(source))
    for ln,s in enumerate(source.splitlines(),1):
        toks=num.findall(s)
        if not toks:continue
        refs=maplines[ln] if fname=='brief.md' else ([1,7,11,34,58,42,43,158,256,280] if fname=='index_line.txt' else [1,7,256,261])
        ref='\n'.join(text[j-1] for j in refs)
        absent=[v for v in toks if v not in ref];assert not absent,(fname,ln,absent,refs)
        cnt+=len(toks)
        log(fname,'line',ln,'D174 output lines',','.join(map(str,refs)),':',' '.join(toks))
    log(fname,'numeric tokens verified',cnt,'missing 0')
assert sha(F) in original and sha(Path('PREREG.md'))==prereghash and sha(Path(__file__))==src_hash
log('PASS full reduction, gates, crosswalk; weight SHA256',sha(F),when())
with OUT.open('a') as fp:print('\n'.join(loglines),file=fp)
