"""D147-v. No analysis/reader/sampling import. Full, uncached stock forwards.
Run using dispatcher/dpy replay.py
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import os,hashlib,math,json,csv,gzip,contextlib,warnings,traceback,time
from collections import Counter,defaultdict
warnings.filterwarnings('ignore',message='Failed to initialize NumPy')
HERE=Path.cwd()
assert HERE==Path(__file__).resolve().parent and HERE.name=='20261227-burn-D147-v'
sys.path.insert(0,str(HERE.parents[1]))
from tools.common import load,Daughter,WDIR
import torch as t
t.set_num_threads(1); t.set_default_dtype(t.float64); t.set_grad_enabled(False)
folder=HERE.with_name('20261227-burn-D147')
old=HERE.with_name('20261225-burn-D97')
wfile=Path(WDIR)/'model.safetensors'
weight='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
start=147270001; reserve=1024; batch=32; cues='一兩三每幾的'; donors='次片句遍個'; modes=['ON','OFF']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
rng=lambda n:t.Generator().manual_seed(n)
def absmax(x):return float(x.abs().max())
def p(x):return f'{100*float(x):.2f}%'
def fmt(x):return f'{float(x):+.5f}'
def dec(x):return f'{float(x):.5f}'
def display(x):return x.replace(' ','␣').replace('\n','⏎')
def bank(text):return text.rstrip('\n').replace('⏎','\r').split('\n') # preserve pre-existing blanks at poem ends
def readbank(text,n):
    rows=[s.replace('\r','\n') for s in bank(text)]
    assert len(rows)==n and all(len(s)==81 and s.startswith('~') and not set(s)-good for s in rows)
    return rows

def first(texts,d,skip=0):
    out=[]
    for i,s in enumerate(texts):
        if i<skip:continue
        before,found,after=s.partition(d)
        if found and after and '貓' not in before:out.append((i,before,after[0]))
    return out

def random_prefix(texts,seed,block):
    lengths=t.randint(1,81,(len(texts),),generator=rng(seed)).tolist()
    return [(i,s[:n],'') for i,(s,n) in enumerate(zip(texts,lengths)) if not set(s[:n]).intersection(block)]

def panels(texts):
    f={}
    for d in donors:
        alluses=first(texts,d,reserve)
        f[d]=alluses if d=='次' else alluses[:256]
        print('first, eligible retained repeats 一',d,len(alluses),len(f[d]),sum(y==d for _,s,y in f[d]),sum(s.endswith('一') for _,s,y in f[d]))
    rr=texts[:reserve];forbid=set(donors+'貓'); pick=rng(14712)
    shared={'random':random_prefix(rr,14711,forbid)}; pool=[]
    for i,s in enumerate(rr):
        places=[j for j in range(80) if s[j]=='一' and not forbid.intersection(s[:j+1])]
        if places:pool.append((i,s[:places[t.randint(len(places),(1,),generator=pick).item()]]))
    for cue in cues: shared[cue]=[(i,stem+cue,'') for i,stem in pool[:256]]
    print('random eligible',len(shared['random']),'eligible 一',len(pool),'matched',len(shared['一']), 'same-seed overlap random/一 (not pooled)',len({r[0] for r in shared['random']}&{r[0] for r in shared['一']}))
    return f,shared

class Capture(Daughter):
    # No change to stock algorithm. OFF obtained from vocabulary logits before
    # pointer mixing; check independently against setting pointer prior to -inf.
    def _scores(self,x,name,index):
        if name=='pointer': self.final=x
        return super()._scores(x,name,index)

def fork(d,arm,delta=None):
    w=m.W.copy(); i=m.id[d]
    if arm not in ['real','cat','ownOnly']:
        w['descriptors']=X.clone();w['descriptors'][:,c]=X[:,i]
    if delta is not None:
        w['input.word']=I.clone();w['input.word'][:,c]=I[:,c]+delta
    alt=Capture(w,conf)
    if arm.startswith('remove'):
        # Direct input-only descriptor toggle, not implemented as an edit to own vector.
        j=int(arm[6:8]);v=X[:,i].clone();v[j]=X[j,X[j]<=.3].mean()
        alt.embed[c]=w['input.word'][:,c]+w['input.meaning']@v
    assert t.equal(alt.W['bias'],m.W['bias']) and t.equal(alt.W['output.word'],m.W['output.word'])
    return alt

def variants(d,extended):
    v=I[:,m.id[d]]; arms={'real':fork(d,'real'),'cat':fork(d,'cat'),'card':fork(d,'card'),'add':fork(d,'add',v),'swap':fork(d,'swap',v-I[:,c])}
    assert absmax(arms['swap'].embed[c]-m.embed[m.id[d]])<1e-13
    e=arms['card'].embed[c];a=arms['add'].embed[c];assert absmax(a-e-v)<1e-13
    if not extended:return arms
    def put(k,x=None):arms[k]=fork(d,k,x)
    put('scale',e*(a.norm()/e.norm()-1));put('half',v/2);put('ownOnly',v)
    for j in donors:
        if j!=d:
            other=I[:,m.id[j]];put('b'+j,t.nn.functional.normalize(other,dim=0)*v.norm())
    if d=='次':
        for tag in ('58','59'):
            put('remove'+tag);put('remove'+tag+'add',v)
        axis=t.nn.functional.normalize(arms['remove58'].embed[c]-e,dim=0)
        put('parallel58',v.dot(axis)*axis);put('orthogonal58',v-v.dot(axis)*axis)
        # Split with the orthogonal projection matrix rather than the source formula.
        P=t.outer(e,e)/e.square().sum();U=t.eye(len(e))-P
        noise=t.randn(39,len(e),generator=rng(14713))
        for j,r in enumerate(noise):put(f'r{j:02}',P@v+(U@v).norm()*t.nn.functional.normalize(U@r,dim=0))
    err=[]
    for k,z in arms.items():
        if len(k)==2 and k.startswith('b') or k.startswith('r') and k[1:].isdigit():err.append(abs(float((z.embed[c]-e).norm()-v.norm())))
        if k=='scale' or k.startswith('r') and k[1:].isdigit():err.append(abs(float(z.embed[c].norm()-a.norm())))
    print('norm check',d,'lengths card/add/own',*(f'{float(x.norm()):.7f}' for x in (e,a,v)), 'matched constraints',len(err),'worst',max(err));assert max(err)<1e-12
    return arms

def sample(lp):
    x=lp/.85;x[...,1]=-t.inf
    return t.log_softmax(x,dim=-1)

def stock(z,ids,take=None):
    l=z.forward(ids)
    h=z.final;del z.final
    if take is not None:
        l=l[take];h=h[take];b=z.W['bias'][take[1]]
    else:b=z.W['bias'][:ids.shape[1]]
    return t.stack((sample(l),sample(h@z.unembed.T+b)),-2)

def checks(texts):
    test=t.tensor([m.encode(s[:24]+'貓') for s in texts[:6]])
    for key,z in [('cat',fork('次','cat')),('add',fork('次','add',I[:,m.id['次']]))]:
        lp=stock(z,test);w=z.W.copy();w['position.2']=t.full_like(w['position.2'],-t.inf)
        mute=Daughter(w,conf);error=absmax(lp[...,1,:].exp()-sample(mute.forward(test)).exp())
        print('OFF vs pointer prior -inf',key,'max probability error',error);assert error<1e-12
    v=t.tensor([m.encode('~我貓')]);prob=[float(sample(z.forward(v))[0,-1,m.id['你']].exp()) for z in (m,fork('愛','card'))]
    print('D97 ~我貓 → 你 cat / 愛',*(f'{a:.10f}' for a in prob));assert [f'{a:.10f}' for a in prob]==['0.0828567257','0.8287595655']
    arms=variants('次',False)
    for name,z in arms.items():
        lp=stock(z,t.tensor([m.encode('~一'+('次' if name=='real' else '貓'))]))[0,-1]
        for mode,x in zip(modes,lp):
            leader=m.vocab[int(x.argmax())]+':'+p(x.max().exp()); print('probe ~一次',mode,name,leader)
            assert any('PROBE ~一次 '+mode+' '+name+' ' in line and 'raw leaders '+leader+' ' in line for line in report.splitlines())

def normalization(texts,d):
    # Brute-force each output edit in a separate full stock forward; the mask
    # is applied to the actual history, not to a replacement path.
    total=t.zeros(2,2);n=0;zs=[fork(d,k) for k in ('cat','card')]; di=m.id[d]
    for lo in range(0,len(texts),batch):
        ids=t.tensor([m.encode(s[:80]) for s in texts[lo:lo+batch]])
        allowed=((ids!=di)&(ids!=c)).long().cumprod(1).bool();n+=int(allowed.sum())
        for j,z in enumerate(zs):total[j]+=stock(z,ids)[...,c][allowed].exp().sum(0)
    res=(total[1]/total[0]).log();print('normalization',d,n,*(f'{a:.7f}' for a in res))
    return res

def evaluate(data,d,arms):
    # Group by length, right-pad only in the future. Every intervention uses
    # its own fresh stock forward; no prefix cache, no approximate scoring.
    n=len(data);di=m.id[d];real='real';cat='cat';actual=bool(data[0][2])
    lengths=t.tensor([len(s) for i,s,y in data]); ids=t.nn.utils.rnn.pad_sequence([t.tensor(m.encode(s+d)) for i,s,y in data],batch_first=True)
    assert t.equal(ids[t.arange(n),lengths],t.full((n,),di)) and not (ids==c).any()
    prior={};raw={};ks={};dist={};count59={};max_swap=0
    keep=t.ones(len(m.vocab),dtype=t.bool);keep[[1,c,di]]=False
    ys=t.tensor([m.id[y] for _,_,y in data]) if actual else None
    for key,z in arms.items():
        after=t.empty(n,2,len(m.vocab));before=t.empty(n,2)
        for order in lengths.argsort().split(batch):
            last=lengths[order];index=t.arange(len(last));idx=ids[order,:int(last.max())+1].clone()
            if key!=real:idx[index,last]=c
            # Select the last prompt token for placement and the next input for scoring.
            had=actual and key in ('cat','card')
            pick=(index[:,None],t.stack((last-1,last),1)) if had else (index,last)
            lp=stock(z,idx,pick)
            if had:before[order]=lp[:,0,:,c];lp=lp[:,1]
            after[order]=lp
        if actual:
            if key in ('cat','card'):prior[key]=before
            targets=ys if key==real else ys.masked_fill(ys==di,c)
            raw[key]=after[t.arange(n),:,targets]
        # Condition in log space, KL via PyTorch kl_div(log_target=True).
        cond=after[...,keep].log_softmax(-1)
        if key=='real':truth=cond.clone()
        ks[key]=t.nn.functional.kl_div(cond,truth,reduction='none',log_target=True).sum(-1)
        if key=='swap':max_swap=absmax(ks[key]);assert max_swap<1e-10
        if d=='次' and actual:
            if key in ('real','cat','card','add','parallel58','orthogonal58'): dist[key]=cond.exp()
            count59[key]=cond[...,X[59,keep]>.3].exp().sum(-1)
    scores={'catKL':ks['cat'],'cardKL':ks['card'],'addKL':ks['add'],'G':ks['card']-ks['cat'],'D':ks['card']-ks['add']}
    if actual:
        scores['placement']=prior['card']-prior['cat']
        for a,b in [('card','cat'),('add','card'),('add','cat'),('add','real'),('add','swap')]:scores[a+'-'+b]=raw[a]-raw[b]
    return scores,(ks,raw,dist,count59,keep,max_swap)

def oldcheck():
    history=old.with_name('20261225-wave7-D52')/'corpus.txt.gz';fresh=old.with_name(old.name+'-v')/'fresh.txt'
    expected=(fresh.parent/'output.txt').read_text();assert sha(history) in expected and sha(fresh) in expected
    print('D97 reference hashes',sha(history),sha(fresh))
    rows=list(csv.DictReader((old/'donors.tsv').open(),delimiter='\t'))
    worsened=[a['donor'] for a in rows if float(a['R_full'])>float(a['R_stock'])];assert worsened==['次']
    r=next(a for a in rows if a['donor']=='次');print('D97 exception:',worsened,'of',len(rows))
    orig=readbank(fresh.read_text(),1024);h=first(readbank(gzip.open(history,'rt').read(),4000),'次');q=random_prefix(orig,20261225+97,set('次貓'))
    z=variants('次',False);u,_=evaluate(q,'次',z);v,_=evaluate(h,'次',z);norm=normalization(orig,'次')
    facts=[f"{u[k][:,0].mean():.7f}" for k in ('catKL','cardKL')]+[str(len(h)), f"{v['placement'][:,0].mean()-norm[0]:+.7f}",f"{v['card-cat'][:,0].mean():+.7f}"]
    print('D97 R_stock R_full H_n H_place H_next',*facts);assert facts==[r[k] for k in ('R_stock','R_full','H_n','H_place','H_next')]

def compare(key,rows,score):
    # Remove each key as matched: omissions, extras and duplicates fail.
    b,d=key; nm=0;err=0.
    for j,mode in enumerate(modes):
        expect=[]
        for i,s,y in rows:
            entry=slots.pop((b,d,mode,i+start))
            assert (int(entry['t']),entry['prev'],entry['next'])==(len(s),display(s[-1]),display(y))
            assert {k for k in fields if entry[k]}==set(score)
            expect.append([float(entry[k]) for k in score])
        val=t.stack(list(score.values()),dim=-1)[:,j];nm+=val.numel()
        err=max(err,absmax(t.tensor(expect)-val));assert err<5.01e-11,(b,d,mode,err)
    print('ledger',b,d,len(rows),'numeric cells',nm,'worst vs 10-decimal TSV',f'{err:.3e}')
    return nm,err

def main():
    global m,conf,c,X,I,good,slots,fields,report
    tic=time.monotonic();initial=sha('PREREG.md');print('D147-v before',sha(wfile),'own registration',initial)
    assert sha(wfile)==weight and initial=='872350a4bb873853420732c19217ac83a8173217601b8435b654d07f55f1cf8d'
    report=(folder/'output.txt').read_text();m=load(threads=1);conf={'config':m.c,'vocab':m.vocab};good=set(m.vocab)-{'＊'};c=m.id['貓'];X=m.W['descriptors'];I=m.W['input.word']
    assert t.get_num_threads()==1 and os.nice(0)>=15 and I.dtype==t.float64 and I.device.type=='cpu'
    print('CPU float64 threads',t.get_num_threads(),'nice',os.nice(0),'torch',t.__version__)
    census=(m.W['bias'][0].softmax(0)*57714).round().long()-1
    print('census',int(census.sum()),[(d,int(census[m.id[d]])) for d in donors+'貓'])
    assert t.equal(m.W['bias'],m.W['bias'][0].expand_as(m.W['bias'])) and int(census.sum())==57330 and int(census[c])==0
    print('descriptors',X.shape[0]);assert X.shape[0]==128
    for j in (58,59):print('row',j,m.decode((X[j]>.3).nonzero().flatten().tolist()))
    both=m.decode(((X[58]>.3)&(X[59]>.3)).nonzero().flatten().tolist());print('both',both);assert both=='次'
    texts=readbank((folder/'fresh.txt').read_text(),11264);assert sha(folder/'fresh.txt') in report
    print('stock bank T 0.85 draws 80',len(texts),'reserve',reserve,'actual poems',len(texts)-reserve, 'range',start,start+len(texts)-1)
    f,s=panels(texts);prev=Counter(x[-1] for i,x,y in f['次']);foll=Counter(y for i,x,y in f['次'])
    print('actual 次',len(f['次']),'一',prev['一'],'other',len(f['次'])-prev['一'],'。',foll['。'],'年',foll['年'])
    cases=[0,37,133,len(texts)//2,len(texts)-73,len(texts)-1]+[f['次'][j][0] for j in (0,len(f['次'])//2,-1)]
    for i in cases:assert texts[i]==m.generate('~',80,.85,start+i)
    assert m.generate('~',80,.85,20261227)+'\n'==(folder/'poem.txt').read_text()
    print('stock.generate 6/6 originals and 3/3 other first-次 seeds', [start+i for i in cases],'ritual 20261227 exact')
    checks(texts);oldcheck()
    with (folder/'slots.tsv').open() as stream:
        reader=csv.DictReader(stream,delimiter='\t');fields=reader.fieldnames[7:];slots={}
        for entry in reader:
            k=(entry['bank'],entry['donor'],entry['mode'],int(entry['seed']));assert k not in slots;slots[k]=entry
    num=len(slots);metrics={};armdata=None;cnt=0;err=0;swap=0
    for d in donors:
        norm=normalization(texts[:reserve],d)
        assert ('placement calibration '+d+' eligible ') in report
        assert ('ln(mass_card/mass_cat) ON %.7f OFF %.7f'%tuple(norm)) in report
        for label,rows in [('first',f[d]),*s.items()]:
            basic,detail=evaluate(rows,d,variants(d,label=='first' and d=='次'))
            if label=='first':basic['placement']-=norm
            if label=='first' and d=='次':armdata=detail
            swap=max(swap,detail[-1]);metrics[label,d]=basic;count,worst=compare((label,d),rows,basic);cnt+=count;err=max(err,worst)
        print('finished donor',d,'elapsed',round(time.monotonic()-tic,2),file=sys.stderr)
    assert not slots;print('slots.tsv checked every row',num,'every numeric score',cnt,'max delta',err,'swap conditional KL max abs',swap)
    from tests147 import examine
    examine(metrics,armdata,f['次'],m,report)
    check=load(threads=1);assert all(t.equal(v,check.W[k]) for k,v in m.W.items()) and t.equal(m.embed,check.embed) and t.equal(m.unembed,check.unembed)
    assert sha(wfile)==weight and sha('PREREG.md')==initial
    print('D147-v after',sha(wfile), 'unchanged tensors and prereg',initial)
    print('elapsed seconds',round(time.monotonic()-tic,2),'replay complete')

if __name__=='__main__':
    with open('replay.log','w',buffering=1) as out,contextlib.redirect_stdout(out):
        try:main()
        except BaseException:
            traceback.print_exc(file=out);print('stopped; weights',sha(wfile));raise
