"""D115 paired inference and matching summaries from analyze.py's aggregate panel.
Run via campaign dpy after analyze.py. Does not load a model or touch any weights.
"""
import sys
sys.dont_write_bytecode=True
import hashlib,math,io,os,gzip,json
from pathlib import Path
import torch

torch.set_num_threads(1)
assert Path.cwd()==Path(__file__).resolve().parent and os.nice(0)>=15
sha=lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
logs=Path('output.txt').read_text(encoding='utf8'); assert logs.splitlines()[-1].startswith('COMPUTE PASS')
assert 'panel.pt sha256 '+sha('panel.pt') in logs
panel=torch.load('panel.pt',weights_only=True,map_location='cpu')
assert panel['plan']==sha('PREREG.md') and panel['code']==sha('analyze.py')
N,T=panel['N'],panel['T']; keys=panel['order']; data=panel['data']
B=3000; SEED=11527; F64=torch.float64
buf=io.StringIO()
def log(*s): print(*s,file=buf)
def eq(a,b):
    diff=(a-b).abs().max().item()
    assert diff<1e-8, diff

def fmt(x,sig=False): return f'{float(x):+.4f}' if sig else f'{float(x):.4f}'
def ci(v):
    assert v.shape==(B+1,) and v.isfinite().all()
    l,h=torch.quantile(v[1:],v.new_tensor([.025,.975])).tolist()
    return [float(v[0]),l,h]
def msg(t,sig=True): return f'{fmt(t[0],sig)} [{fmt(t[1],sig)}, {fmt(t[2],sig)}]'
def interval(v,sig=True): return msg(ci(v),sig)
def line(title,obj,names,sig=False):
    log(title,' '.join(f'{k}={fmt(obj[k].flatten()[0],sig)}' for k in names))
def interline(title,obj,names,sig=True):
    log(title,' '.join(f'{k}={interval(obj[k],sig)}' for k in names))

def sub(a,b): return {k:a[k]-b[k] for k in a}
def plus(a,b): return {k:a[k]+b[k] for k in a}
def times(a,x): return {k:t*x for k,t in a.items()}

def fields(a,r,normalize=True):
    # Scalars for matches, vectors for original sample followed by resamples.
    z=dict(zip(keys,a.unbind(-1)))
    if normalize: z={k:x/z['mass'] for k,x in z.items()}
    y={k:z[k+str(r)]*100 for k in ['wD','wC','wS','none','tie','close']}
    y.update({k:z[k+str(r)] for k in ['hD','hC','hS','mD','mC','mS','wonH']})
    for prefix in ('w','h'):
        for i,j in ('DC','DS','CS'): y[prefix+i+j]=y[prefix+i]-y[prefix+j]
    y['lostH']=y['hD']-y['wonH']
    if normalize:
        y['winCost']=y['wonH']*100/y['wD']; y['elseCost']=y['lostH']*100/(100-y['wD'])
    return y

def moves(a,normalize=True):
    z=dict(zip(keys,a.unbind(-1)))
    if normalize: z={k:x/z['mass'] for k,x in z.items()}
    y={k:100*z[k] for k in ('CD','DC','SD','DS','gain','loss','phiD','phiC','phiS')}
    y['other']=y['gain']-y['loss']-(y['CD']-y['DC'])-(y['SD']-y['DS'])
    for k in ('Cnum','Cnorm'): y[k]=z[k]
    delta=sub(fields(a,1,normalize),fields(a,0,normalize))
    for k in ('wD','wC','wS','hD','hC','hS','mD','mC','mS'): y['d'+k]=delta[k]
    eq(y['phiD']+y['phiC']+y['phiS'],y['dwD']); eq(y['gain']-y['loss'],y['dwD'])
    eq(y['Cnum']+y['Cnorm'],y['dhC'])
    return y

wins='wD wC wS none tie'.split(); hurts='hD hC hS'.split(); margins='mD mC mS'.split()
pairs='hDC hDS hCS wDC wDS wCS'.split()
core=wins+hurts+margins
extra='close wonH lostH winCost elseCost'.split()
tr='dwD dwC dwS dhD dhC dhS Cnum Cnorm phiD phiC phiS CD DC SD DS gain loss other'.split()

def estimates():
    gen=torch.Generator().manual_seed(SEED)
    idx=torch.randint(N,(B,N),generator=gen); idx+=torch.arange(B)[:,None]*N
    f=torch.bincount(idx.flatten(),minlength=B*N).reshape(B,N).double()
    f=torch.cat((torch.ones(1,N,dtype=F64),f),0)/N
    estimates={}
    config=json.loads(Path('~/Projects/daughter-eim1/weights/daughter-eim1/config.json').read_text())
    vocab=config['vocab']
    for (g,h),sets in data.items():
        pages=panel['ids'][g,h]
        payload=gzip.decompress(Path(f'pages-g{g}-h{h}.jsonl.gz').read_bytes())
        assert hashlib.sha256(payload).hexdigest() in logs
        rows=list(map(json.loads,payload.decode().splitlines())); assert len(rows)==N
        for i,row in enumerate(pages.tolist()):
            assert rows[i]==[panel['first']+i,''.join(vocab[j] for j in row)]
        for kind,mat in sets.items():
            est=f@mat; estimates[g,h,kind]=est
            eq(mat.mean(0),est[0])
            if kind in ('cold','warm','emit'): eq(est[:,0],1.)
        eq(estimates[g,h,'repeat']+estimates[g,h,'first'],estimates[g,h,'cold'])
    log('pages decoded and paired',4*N,'seed rows; draws',4*N*T,'both reader partitions; prompt included; original and bootstrap mean checks PASS')
    return estimates

def route(z):
    _,lo,hi=ci(z)
    return 'material' if lo>3 else 'negligible' if lo>=-3 and hi<=3 else 'negative-material' if hi< -3 else 'uncertain'

def order(a):
    hist={}; interactions={}; diagonal={}
    log('\nCELLS: w=winner % incl nobody/ties, wDC etc = win gaps pp; h=mean raw hurt nats; hDC etc=pairwise hurt gaps; m=mean signed lead vs max(0,other hurts).')
    log('close = all-candidate % D wins by <=0.10 nat; wonH & lostH sum to hD, winCost & elseCost are conditional hD. warm/cold q from intact copy-on regardless of G,R. emit is empirical generated target.')
    for g in (1,0):
        for r in (1,0):
            gr=f'G{g}R{r}'
            for h in (0,1):
                for q in ('warm','cold','emit'):
                    y=a[g,r,h,q]; line(gr+f' h={h} q='+q,y,core+pairs+extra)
                    if q=='cold': interline('cold q CI '+gr+f' h={h}',y,['wD']+hurts,False)
            ww,wc,cw,cc=[a[g,r,h,k] for h in (0,1) for k in ('warm','cold')]
            ew,ec=[a[g,r,h,'emit'] for h in (0,1)]
            de=sub(ec,ew); diagonal[g,r]=de
            log('EMPIRICAL',gr,'cold minus warm actual characters (G fixes writer, R fixes reader)')
            interline('emit shift',de,['wD','wC','wS']+hurts+margins+extra)
            if g:
                for h,y,z in ((0,ew,ww),(1,ec,cc)):
                    interline(f'emit less q-diagonal h={h}',sub(y,z),['wD']+hurts)
            A=sub(wc,ww); B=sub(cc,wc); C=sub(cw,ww); D=sub(cc,cw); total=sub(cc,ww)
            inter=sub(B,C); hist[g,r]=B; interactions[g,r]=inter
            log('COOLING',gr,'choice-first: choice on warm histories, H at cold q | reverse: H at warm q, choice on cold histories')
            for k in ['wD','wC','wS']+hurts+margins:
                eq(total[k],A[k]+B[k]); eq(total[k],C[k]+D[k]); eq(inter[k],D[k]-A[k])
                log(gr,k,'choiceW',interval(A[k]),'Hcold',interval(B[k]),'| Hwarm',interval(C[k]),'choiceC',interval(D[k]),'| tempInteraction',interval(inter[k]),'total',interval(total[k]))
            interline(gr+' HISTORY only at cold q',B,core+pairs+extra)
    return hist,diagonal,interactions

def factorial(hist):
    log('\nFACTORIAL: cold q Hgr in pp or nats. A=G effect with R1; B=R effect with G1. A0,B0 other switch absent. I=A-A0=B-B0.')
    A=sub(hist[1,1],hist[0,1]); B=sub(hist[1,1],hist[1,0])
    A0=sub(hist[1,0],hist[0,0]); B0=sub(hist[0,1],hist[0,0]); I=sub(A,A0)
    As=plus(A0,times(I,.5)); Bs=plus(B0,times(I,.5))
    for k in ['wD','wC','wS','hD','hC','hS','mD','mC','mS','hDC','hDS','hCS','wDC','wDS','wCS']:
        eq(I[k],B[k]-B0[k]); eq(As[k]+Bs[k],hist[1,1][k]-hist[0,0][k])
        log('FACTOR',k,*(f'H{g}{r} '+interval(hist[g,r][k]) for g,r in [(1,1),(1,0),(0,1),(0,0)]))
        log('ROUTES',k,*(name+' '+interval(v[k]) for name,v in [('A',A),('B',B),('A0',A0),('B0',B0),('I',I),('symmetricWriter',As),('symmetricReader',Bs)]))
    for lab,v in [('A',A),('B',B),('A0',A0),('B0',B0)]: log(lab,route(v['wD']))
    log('precision normal MDE pp (1.96 + 0.84) * planned SD 20 / sqrt(N)',fmt((1.96+.84)*20/math.sqrt(N)))
    def by_seed(g,r): return 100*(data[g,1]['cold'][:,keys.index('wD'+str(r))]-data[g,0]['cold'][:,keys.index('wD'+str(r))])
    x=by_seed(1,1); a=x-by_seed(0,1); b=x-by_seed(1,0)
    for name,v,ref in [('H11',x,hist[1,1]),('A',a,A),('B',b,B),('I',a-by_seed(1,0)+by_seed(0,0),I)]:
        eq(v.mean(),ref['wD'][0]); log('paired dispersion',name,'seed SD pp',fmt(v.std()),'SE pp',fmt(v.std()/math.sqrt(N)),'bootstrap SE pp',fmt(ref['wD'][1:].std()))
    return A,B

def split(u,hist):
    log('\nSTATUS: expectation under intact cold q; unconditional fields are contributions to the whole mean, not conditional rates.')
    for g in (1,0):
        for h in (0,1):
            log('G',g,'h',h,'repeat mass %',interval(100*u[g,h,'repeat'][:,0],False),'first mass %',interval(100*u[g,h,'first'][:,0],False))
            for status in ('repeat','first'):
                v=u[g,h,status]
                for r in (1,0):
                    label=f'G{g}R{r} h={h} {status}'
                    line(label+' conditional',fields(v,r),core+pairs+extra)
                    line(label+' contribution',fields(v,r,False),['wD','wC','wS']+hurts+margins)
                line(f'G{g} h={h} {status} R1-R0 conditional',moves(v),tr,True)
        for r in (1,0):
            for k in ['wD','wC','wS']+hurts+margins:
                parts={}; mix=0
                for s in ('repeat','first'):
                    v,w=u[g,0,s],u[g,1,s]; x,y=fields(v,r)[k],fields(w,r)[k]
                    parts[s]=(y-x)*(v[:,0]+w[:,0])/2
                    mix=mix+(w[:,0]-v[:,0])*(x+y)/2
                eq(mix+parts['repeat']+parts['first'],hist[g,r][k])
                log(f'MIDPOINT G{g}R{r}',k,'mix',interval(mix),'within-repeat',interval(parts['repeat']),'within-first',interval(parts['first']))
        log(f'READER G{g} all pages R-on minus R-off; CD is gross C→D, DC is reverse; other=net from nobody/ties; phi switches one hurt at a time, averaged over orders.')
        for h in (0,1): interline(f'G{g} h={h} R1-R0',moves(u[g,h,'cold']),tr)
        change=sub(moves(u[g,1,'cold']),moves(u[g,0,'cold']))
        interline(f'G{g} READER effect on H',change,tr)
        cont={}
        for s in ('repeat','first'):
            cont[s]=sub(moves(u[g,1,s],False),moves(u[g,0,s],False))
            interline(f'G{g} READER H contribution {s}',cont[s],tr)
        for k in tr: eq(change[k],cont['repeat'][k]+cont['first'][k])
        if g==1: stock=change
    return stock

def matching():
    log('\nMATCH exact step x target, cold q. Joint: common minimum across h and status at each G. Half checks rematch independently.')
    log('ess5 adds per-cell Kish >=5. new/rep each match across histories within one status. Common mass in % of a draw, before renormalizing. Finite-panel summaries, no population CI.')
    checks=[]
    for g in (1,0):
        for (label,mode),(overlap,n,cells) in panel['matched'][g].items():
            name=f'G{g} {label} {mode}'
            log('MATCH',name,'minimum overlap %',fmt(overlap*100),'positive strata',n)
            if not cells:
                if mode=='joint' and g: checks.append(False)
                continue
            for h in (0,1):
                for s,status in enumerate(('first','repeat')):
                    if (h,s) not in cells: continue
                    tab=cells[h,s]; lab=f'{name} h={h} {status}'
                    for r in (1,0):
                        if label=='pool': line(lab+f' R{r}',fields(tab,r),core+pairs+extra)
                    line(lab+' R1-R0',moves(tab),tr,True)
                if mode in ('joint','ess5'):
                    diff=sub(moves(cells[h,1]),moves(cells[h,0]))
                    line(f'MATCHED repeat-first reader {name} h={h}',diff,tr,True)
                    if g and h and mode=='joint': checks.append(bool(overlap>=.01 and diff['dhC']<0 and diff['dwD']>0))
            if label=='pool':
                for s,status in enumerate(('first','repeat')):
                    if (0,s) not in cells: continue
                    for r in (1,0):
                        z=sub(fields(cells[1,s],r),fields(cells[0,s],r))
                        line(f'MATCHED H {name} R{r} {status}',z,core+pairs,True)
                    line(f'MATCHED reader H {name} {status}',sub(moves(cells[1,s]),moves(cells[0,s])),tr,True)
    assert len(checks)==3
    return checks

def main():
    log('\nSTATISTICS D115 report.py sha256',sha(__file__),'paired seed percentile 95% CIs',B,'bootstrap draws seed',SEED)
    log('D dictionary, C census, S self; h=0 warm 0.85, h=1 cold 0.50. G=1 pointer generates history, R=1 pointer scores, 0=off.')
    u=estimates(); a={(g,r,h,q):fields(v,r) for (g,h,q),v in u.items() for r in (0,1)}
    hist,diag,temp=order(a); A,Bx=factorial(hist)
    change=split(u,hist); eq(Bx['wD'],change['dwD']); eq(Bx['hC'],change['dhC'])
    matches=matching()
    h=ci(hist[1,1]['wD']); cost=ci(diag[1,1]['hD']); tempint=ci(temp[1,1]['wD']); b=ci(Bx['hC'])
    phi=ci(change['phiC']-Bx['wD']/2)
    p1=h[1]>12 and cost[1]>-.06 and cost[2]<.06
    p2=route(A['wD'])=='material' and route(Bx['wD'])=='material'
    p3=b[2]<-.10 and phi[1]>0 and route(Bx['wD'])=='material' and all(matches)
    p4=tempint[1]>0
    log('\nDECISIONS. Intervals marginal; each prediction conjunctive. No result from conditional matching treated as a randomized repeat intervention.')
    log('P1 H11 lower >12 pp',msg(h),'emitted D hurt change inside +/-0.06 nat',msg(cost),p1)
    log('P2 lower >3 pp each: A',interval(A['wD']),route(A['wD']),'B',interval(Bx['wD']),route(Bx['wD']),p2)
    log('P3 B on C hurt upper < -0.10',msg(b),'phiC - B/2 lower >0',msg(phi),'match overlap >=0.01 and both signs pooled/halfA/halfB',matches,p3)
    log('P4 G1R1 temperature interaction lower >0',msg(tempint),p4)
    n=sum([p1,p2,p3,p4]); verdict='SUPPORTED' if n==4 else ('PARTIALLY SUPPORTED' if n else 'REFUTED')
    log('ACCOUNTING PASS: seed projection, paired arms, both temperature paths, reader and writer split, C log terms, phi, turns, statuses, midpoint decomposition, complete page roundtrip.')
    log('VERDICT D115',verdict,f'{n}/4')
    assert sha('PREREG.md')==panel['plan'] and sha('analyze.py')==panel['code']
    with open('output.txt','a',encoding='utf8') as out: out.write(buf.getvalue())
    print('\n'.join(buf.getvalue().splitlines()[-7:]))

if __name__=='__main__': main()
