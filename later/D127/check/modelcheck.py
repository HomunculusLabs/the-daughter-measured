"""D127-v: independent truncated-prefix implementation. Launch with dpy modelcheck.py."""
import sys
sys.dont_write_bytecode = True
import csv,gzip,hashlib,json,os,time,datetime,traceback
from pathlib import Path
here=Path(__file__).resolve().parent
assert here==Path.cwd() and here.name=='20261227-burn-D127-v'
sys.path.insert(0,str(here.parents[1]))
origin=here.with_name('20261227-burn-D127')
prior=here.with_name('20261225-burn-D79')
archive=here.with_name('20261225-burn-D26-repl')
report=open('output.txt','w',encoding='utf-8',buffering=1)
def log(*xs):
    print(*xs,file=report);print(*xs,flush=True)
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
files=sorted(x for x in origin.iterdir() if x.is_file())
whash='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
reg='2699a7ec3c8687f81091cb128eb6f40ab98366ef44a1d840a5ed5bcf9f2c0b2f'
weight=Path.home()/'Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'
source=(origin/'output.txt').read_text()
assert sha(origin/'output.txt')=='1d210d7b135fdb799a02b0e620ddb108b483b507c7eb1cb98392ccac08dbe272'
assert sha('PREREG.md')==reg and sha(weight)==whash
log('D127-v | verifier model run |',datetime.datetime.now().astimezone().isoformat())
log('start weights sha256',whash,'verifier PREREG sha256',reg,'modelcheck.py',sha('modelcheck.py'))
startpins={p:sha(p) for p in files}
for p,h in startpins.items():
    log('D127',p.name,h,'mtime',datetime.datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat())
    if p.name in ('PREREG.md','analyze.py','ADDENDUM.md','locality.py','events.tsv.gz','poem.txt'):
        assert h in source
assert sha(origin/'PREREG.md')=='6aad78788599c5377e77760a7cf3cb8394fde2809d9b25814ad0a6e858d55ff3'
assert sha(origin/'analyze.py')=='3ef1ff1f87b6297503eaf1e4bbc94e0c676f9d74ccd1bcbcfbb67860d25e6e1c'
assert sha(origin/'ADDENDUM.md')=='abcc3534ec0a96ce1ab5959de7edf046eb5251b19798cdf42e7a7d59b1f166d3'
assert (origin/'PREREG.md').stat().st_mtime < (origin/'analyze.py').stat().st_mtime < (origin/'events.tsv.gz').stat().st_mtime < (origin/'ADDENDUM.md').stat().st_mtime < (origin/'locality.py').stat().st_mtime < (origin/'brief.md').stat().st_mtime
log('Pin and chronology consistency PASS, not proof of outside chronology.')
try:
    import torch as t
    from tools.common import load
    t.set_num_interop_threads(1)
    model=load(threads=1)
except Exception:
    log('blocked: load',traceback.format_exc());raise
w=model.W
assert model.embed.dtype==t.float64 and model.embed.device.type=='cpu' and t.get_num_threads()==1
assert model.id['＊']==1 and len(model.vocab)==384
log('runtime',t.__version__,model.embed.device,model.embed.dtype,'threads',t.get_num_threads(),'nice',os.nice(0))
log('sampled 聽→見, id',model.id['聽'],model.id['見'],'＊ masked after merge, T=0.85')
log('D79 calibration source PASS:',json.loads((prior.with_name(prior.name+'-v')/'VERDICT.json').read_text())['verdict'])
prior_log=(prior/'output.txt').read_text()
fresh_log=(archive/'output.txt').read_text()
for path in [weight.parent.parent.parent/'daughter.py',weight.parent/'config.json',archive/'sample.py']:
    assert sha(path) in fresh_log
    log(path.name,sha(path),'in D26-repl generation log')
for z in ('26000001..26020000','32000001..32016000','26100001..26110000'): assert z in prior_log
log('D79 ranges 26000001..26020000, 32000001..32016000, 26100001..26110000; D32 followup 32016001..32020800. Disjoint from 1726030001..1726050000.')
assert '1726030001..1726050000' in fresh_log

# Build embedded vectors without relying on the stock layer or attention readers.
emb=(w['input.word']+w['input.meaning']@w['descriptors']).T
head=w['output.word']+w['output.meaning']@w['descriptors']
sqrt_d=emb.size(1)**.5
JI=model.id['見']
MODES=('full','held','locked','off')

def unit(x): return t.nn.functional.rms_norm(x,(128,),eps=1e-6)

def through_attention(x,l):
    z=unit(x)
    h=x.clone()
    n=x.size(1)
    for j in range(2):
        label=f'layers.{l}.heads.{j}.'
        q=z@w[label+'q'].T
        k=z@w[label+'k'].T
        # shift the SCORE contribution, not the keys or character labels
        lag=q[:,:,:64]@k[:,:,:64].transpose(1,2)
        dots=q[:,:,64:]@k[:,:,64:].transpose(1,2)
        dots[:,:,1:] += lag[:,:,:-1]
        logits=dots/sqrt_d+w['position.'+str(j)][:n,:n]
        logits.masked_fill_(t.ones((n,n),dtype=t.bool).triu(1),-t.inf)
        # average normalized inputs before applying value and output projections
        h += (logits.softmax(2)@z)@w[label+'v'].T@w[label+'o'].T
    a=(unit(h)@w[f'layers.{l}.first'].T).clamp(min=0)
    return h,a

def final(h,a):
    return unit(h+a@w['layers.1.second'].T)

def read(ids,z,background,clean):
    # Each row has exactly its own prefix, not future tokens. The rightmost
    # key's delayed half comes from the appropriate frozen *previous state*.
    n=ids.size(1)
    current=z[:,-1]
    v=(current@head+w['bias'][n-1]).exp()
    q=current@w['pointer.q'].T
    # Move the projection over to the query; address prior and live halves
    # of copy slots separately. A new query can read all old positions.
    delay=q[:,:64]@w['pointer.k'][:64]
    live=q[:,64:]@w['pointer.k'][64:]
    same=(live*current).sum(1,keepdim=True)
    def decode(mass):
        mass[:,1]=0
        hot=mass.pow(1/0.85)
        return hot/hot.sum(1,keepdim=True)
    def with_past(fixed):
        past=fixed[:,:-1]
        score=t.cat([t.bmm(past,live.unsqueeze(2))[:,:,0],same],1)
        score[:,1:] += t.bmm(past,delay.unsqueeze(2))[:,:,0]
        ptr=(score/sqrt_d+w['position.2'][n-1,:n]).exp()
        # Unnormalised total is enough: the shared denominator cancels.
        return decode(v.scatter_add(1,ids,ptr))
    return dict(full=with_past(z),held=with_past(background),locked=with_past(clean),off=decode(v))

def compute(ids,stock=False):
    h,a=through_attention(emb[ids],0)
    absent=a.clone(); absent[:,:,25]=0
    states={}
    for name,y in [('C',a),('D',absent)]:
        p,b=through_attention(h+y@w['layers.0.second'].T,1)
        states[name]=(p,b,final(p,b))
    row={'n25':a[:,-1,25]}
    if stock:
        lp=model.forward(ids)[:,-1].clone();lp[:,1]=-t.inf
        ref=(lp/.85).softmax(1)
    for host,donor,way,sign in [('C','D','K',-1),('D','C','R',1)]:
        h1,a1,f=states[host]
        base=read(ids,f,f,states['C'][2])
        if stock and host=='C':
            err=(ref-base['full']).abs().max().item()
            assert err<1e-9
        for j in (97,101): row[host+f'_n{j}']=a1[:,-1,j]
        for m in MODES: row[m+'_'+host]=base[m][:,JI]
        for key,indices in [('A',[97]),('B',[101]),('J',[97,101])]:
            swapped=a1.clone()
            swapped[:,:,indices]=states[donor][1][:,:,indices]
            patched=read(ids,final(h1,swapped),f,states['C'][2])
            for m in MODES: row[m+'_'+way+key]=sign*(patched[m][:,JI]-base[m][:,JI])
    return row,(err if stock else 0.)

def replay(name,anchor):
    seed,path=(26000001,here.with_name('20261224-wave4-D26')/'corpus.jsonl.gz') if anchor else (1726030001,archive/'fresh.jsonl.gz')
    digest=sha(path)
    assert digest in source and digest in (prior_log if anchor else fresh_log)
    with gzip.open(path,'rt',encoding='utf-8') as f: lines=[json.loads(x) for x in f]
    assert len(lines)==20000 and all(x[0]=='~' and len(x)==81 and '＊' not in x for x in lines)
    pages=t.tensor([[model.id[ch] for ch in x] for x in lines],dtype=t.long)
    probes=[0,257,5000,7351,10000,15000,16418,19999]
    for ix in probes: assert model.generate('~',80,temperature=.85,seed=seed+ix)==lines[ix]
    log(name,path.name,digest,'seeds',seed,'..',seed+len(lines)-1,'~ + 80. Stock generation exact',len(probes),'/',len(probes),'offsets',probes)
    events=[]; n=0; pids=[]
    for i,x in enumerate(lines):
        if '聽' not in x[:-1]: continue
        n+=1; pids.append(i)
        for j,c in enumerate(x[:-1]):
            if c!='聽': continue
            prev=x.rfind('聽',0,j)
            events.append((i,seed+i,j,prev,-1 if prev<0 else int(x[prev+1]=='見'),int(x[j+1]=='見')))
        if anchor and n==400: break
    values=dict(zip(('pid','seed','pos','previous_pos','previous_seen','wrote'),t.tensor(events).T))
    lengths=values['pos']+1
    log(name,'poems',n,'sites',len(events),'first',int((values['previous_seen']==-1).sum()),'repeat',int((values['previous_seen']>=0).sum()),'yes',int((values['previous_seen']==1).sum()),'other',int((values['previous_seen']==0).sum()))
    worst=0.; tested=0
    for length in lengths.unique().tolist():
        for subset in (lengths==length).nonzero().flatten().split(80):
            ids=pages[values['pid'][subset],:length]
            assert (ids[:,-1]==model.id['聽']).all()
            test=anchor or length in (2,19,41,65,80)
            part,error=compute(ids,test)
            worst=max(error,worst);tested+=len(ids) if test else 0
            for key,v in part.items():
                if key not in values: values[key]=t.full((len(events),),t.nan,dtype=t.float64)
                values[key][subset]=v
        if not anchor and length%20==0: print('last prefix length',length,flush=True)
    assert all(bool(v.isfinite().all()) for v in values.values())
    log(name,'stock intact full distribution checks',tested,'worst',f'{worst:.4g}')
    if anchor:
        assert len(events)==851
        T=(values['full_C']-values['full_D']).mean()
        for j,code in [(97,'A'),(101,'B')]:
            r,k=[values['full_'+u+code].mean().item() for u in 'RK']
            strings=[f'{r:+.8f}',f'{k:+.8f}',f'{50*(r+k)/T:+.3f}']
            log(f'D79 calibration n{j} restore cut H/T %',*strings)
            for ledger in (prior_log,source): assert any(f'n{j} ' in line and all(s in line for s in strings) for line in ledger.splitlines())
        # Only for the quoted error statistic: replay the worker's own
        # stock/subclass reader test in memory, scoped to verifier cwd. It is
        # never used to calculate our effects. Source and hash reviewed above.
        import io
        original={'__name__':'reader_gate_only','__file__':str(here/'in_memory_gate.py')}
        exec(compile((origin/'analyze.py').read_text(),'<pinned_reader_gate>','exec'),original)
        capture=io.StringIO()
        original.update(m=model,W=w,report=capture,TING=model.id['聽'],JIAN=JI)
        trunc=pages[pids[:40],:-1]
        last=int((trunc==model.id['聽']).nonzero()[:,1].max())
        original['measure_batch'](trunc[:,:last+1],check=True)
        quoted=capture.getvalue().strip()
        log('Pinned D127 reader gate replay only:',quoted)
        assert quoted in source
    else:
        with gzip.open(origin/'events.tsv.gz','rt') as f:
            rows=csv.reader(f,delimiter='\t');fields=next(rows)
            data=t.tensor([list(map(float,r)) for r in rows],dtype=t.float64)
        assert len(fields)==len(values) and set(fields)==set(values) and len(events)==len(data)
        dif={key:(values[key]-col).abs().max().item() for key,col in zip(fields,data.T)}
        meta=('pid','seed','pos','previous_pos','previous_seen','wrote')
        assert all(dif[key]==0 for key in meta) and max(dif.values())<1.e-9
        log('events.tsv.gz | all',len(data),'rows x',len(fields),'fields =',data.numel(),'values; metadata exact; overall max absolute discrepancy',max(dif.values()))
        for m in MODES:
            log(m,'max discrepancy',*[f'{key}={dif[key]:.3g}' for key in fields if key.startswith(m+'_')])
        # Check literal zeros, not just the registered tolerance.
        delta=(values['C_n101']-values['D_n101']).abs()
        same=delta<=1.e-10
        log('n101 unchanged max absolute activation change',float(delta[same].max()),'changed minimum',float(delta[~same].min()),'exact zero count',int((delta==0).sum()))
        for q in ('R','K'): assert values['held_'+q+'B'][same].abs().max()<1e-10
        t.save(values,'recomputed.pt')
        log('Own recomputation only, recomputed.pt sha256',sha('recomputed.pt'))

if __name__=='__main__':
    try:
        with t.inference_mode():
            replay('anchor',True)
            replay('independent',False)
            ritual=model.generate('~',80,temperature=.85,seed=20261227)+'\n'
            assert ritual==(origin/'poem.txt').read_text()
            Path('poem.txt').write_text(ritual)
            log('stock poem seed 20261227 byte match',sha('poem.txt'))
        assert sha(weight)==whash and sha('PREREG.md')==reg
        assert all(sha(p)==h for p,h in startpins.items())
        log('end weights',sha(weight),'end verification registration',sha('PREREG.md'))
        log('D127-v FORWARD PASS')
    except Exception:
        log('FORWARD INTERRUPTION',traceback.format_exc());raise
