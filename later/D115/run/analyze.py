"""D115. From the run directory: campaign dpy analyze.py, then dpy report.py.
One model job; no model dependencies outside common.py and the released reader.
"""
import sys
sys.dont_write_bytecode = True
import hashlib, os, math, time, traceback, json, gzip
from datetime import datetime
from pathlib import Path
from collections import defaultdict
import torch
import torch.nn.functional as F
HERE = Path(__file__).resolve().parent
assert HERE == Path.cwd()
sys.path.insert(0, str(HERE.parents[1]/'tools'))
from common import Daughter, load, WDIR
from daughter import rms_norm

WEIGHTS=Path(WDIR)/'model.safetensors'
TARGET='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PLAN='1eed62a4910feb0f67071c3e7826ec8daf278a188c9200a164b104ab8b25ca03'
FIRST,N,T,V=115390001,1024,80,384
WB,SB=64,16
TEMPS=(.85,.50)
TOL=1e-9
F64=torch.float64
start=time.monotonic()
out=open('output.txt','w',encoding='utf-8',buffering=1)

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def log(*args): print(*args,file=out,flush=True); print(*args,flush=True)
def stamp(): return datetime.now().astimezone().isoformat(timespec='seconds')
def elapsed(): return f'{time.monotonic()-start:.1f}s'
def gate(condition,text):
    if not condition: raise RuntimeError(text)
def fingerprint(when):
    w,p,a=map(sha,[WEIGHTS,'PREREG.md',__file__]); log(when,stamp(),'sha256 weights',w,'prereg',p,'analyze',a)
    gate(w==TARGET and p==PLAN,'integrity'); return a

class VocabOnly(Daughter):
    # All pointer logits masked BEFORE joint normalization, not set to zero.
    def _scores(self,x,name,index):
        s=super()._scores(x,name,index)
        return torch.full_like(s,-torch.inf) if name=='pointer' else s

def make(m):
    args={'config':m.c,'vocab':m.vocab}
    models={'base':m}
    for name,keys in [('D',('descriptors',)),('C',('bias',)),('S',('input.word','output.word'))]:
        w={k:t.clone() for k,t in m.W.items()}
        for key in keys: w[key].zero_()
        obj=Daughter(w,args)
        gate({k for k in w if not torch.equal(obj.W[k],m.W[k])}==set(keys),'wrong edit')
        gate(all(v.data_ptr()!=m.W[k].data_ptr() for k,v in obj.W.items()),'alias')
        gate(all(not obj.W[k].count_nonzero() for k in keys),'incomplete cut')
        models[name]=obj; log('isolated memory cut',name,*keys)
    return models,{k:VocabOnly(a.W,args) for k,a in models.items()}

# Cache the delayed half-key in the following slot, as in the D39-repl writer.
# Use separate Q, K and V projections. No pointer scores computed for G=0.
def write(m,gen,temp,first):
    W=m.W; d=m.c['width']; half=d//2
    ids=torch.zeros(WB,T+1,dtype=torch.long)
    logs=torch.empty(WB,T,V,dtype=F64)
    rng=[torch.Generator().manual_seed(s) for s in range(first,first+WB)]
    K={}; values={}
    def read(u,key,pos,t):
        if t==0:
            K[key]=torch.zeros(WB,T+1,d,dtype=F64)
            if pos!=2: values[key]=torch.empty(WB,T,d,dtype=F64)
        k=F.linear(u,W[key+'.k']); q=F.linear(u,W[key+'.q'])
        K[key][:,t,half:]=k[:,half:]; K[key][:,t+1,:half]=k[:,:half]
        att=torch.bmm(q.unsqueeze(1),K[key][:,:t+1].transpose(1,2)).squeeze(1)/math.sqrt(d)
        att=att+W['position.'+str(pos)][t,:t+1]
        if pos==2: return att
        v=values[key]; v[:,t]=F.linear(u,W[key+'.v'])
        return F.linear(torch.bmm(att.softmax(-1)[:,None,:],v[:,:t+1]).squeeze(1),W[key+'.o'])
    for t in range(T):
        x=m.embed[ids[:,t]]
        for l in range(2):
            n=f'layers.{l}.'; u=rms_norm(x)
            x=x+(read(u,n+'heads.0',0,t)+read(u,n+'heads.1',1,t))
            x=x+F.linear(F.linear(rms_norm(x),W[n+'first']).relu(),W[n+'second'])
        u=rms_norm(x); logits=F.linear(u,m.unembed,W['bias'][t])
        if gen:
            both=torch.cat((logits,read(u,'pointer',2,t)),1).softmax(-1)
            p=both[:,:V].clone(); p.scatter_add_(1,ids[:,:t+1],both[:,V:])
        else: p=logits.softmax(-1)
        logs[:,t]=p.log(); p[:,1]=0
        q=(p.log()/temp).softmax(1)
        ids[:,t+1]=torch.cat([torch.multinomial(v,1,generator=g) for v,g in zip(q.unbind(),rng)])
    gate(not (ids==1).any() and not ids[:,0].any(),'bad sample')
    return ids,logs

# A single causal pass yields both readers. Use unnormalized mass per target and
# an explicit denominator; validate against unmodified forward and VocabOnly.
def read_pair(m,x):
    W=m.W; z=m.embed[x]
    for l in range(2):
        n=f'layers.{l}.'; u=rms_norm(z); add=0
        for j in range(2):
            key=n+'heads.'+str(j)
            att=m._scores(u,key,j).softmax(-1)
            add=add+F.linear(att@F.linear(u,W[key+'.v']),W[key+'.o'])
        z=z+add
        z=z+F.linear(F.linear(rms_norm(z),W[n+'first']).relu(),W[n+'second'])
    u=rms_norm(z); logits=F.linear(u,m.unembed)+W['bias'][:T]
    page=m._scores(u,'pointer',2).exp()
    copy=torch.zeros_like(logits).scatter_add_(2,x[:,None,:].expand(-1,T,-1),page)
    extra=(copy/logits.exp()).log1p() # target log numerator increase
    penalty=(page.sum(-1,keepdim=True)/logits.exp().sum(-1,keepdim=True)).log1p()
    vo=logits.log_softmax(-1)
    return vo,vo+extra-penalty,extra,penalty,page

def reader_gates(models,refs,x):
    mx=0.
    for name,m in models.items():
        pair=read_pair(m,x)
        errors=[]
        for r,ref in enumerate((refs[name],m)):
            errors.append(float((pair[r]-ref.forward(x)).abs().max()))
        mx=max(mx,*errors)
        log('raw forward check',name,'R0 R1 max |log diff|',*(f'{v:.3g}' for v in errors))
    gate(mx<TOL,'reader check failed')

def win(d,c,s): return (d>0)&(d-torch.maximum(c,s)>TOL)
def outcomes(a,b,c,r):
    ds=(a,b,c); result={}
    for i,k in enumerate('DCS'):
        rest=torch.maximum(ds[(i+1)%3],ds[(i+2)%3]); own=ds[i]
        margin=own-rest.clamp_min(0)
        w=(own>0)&(own-rest>TOL)
        result['w'+k+str(r)]=w
        result['h'+k+str(r)]=own
        result['m'+k+str(r)]=margin
        if not i:
            result['close'+str(r)]=w&(margin<=.10)
            result['wonH'+str(r)]=own*w
    d,k,s=(result['w'+v+str(r)] for v in 'DCS')
    none=(a<=0)&(b<=0)&(c<=0); tie=~(d|k|s|none)
    result['none'+str(r)]=none; result['tie'+str(r)]=tie
    return result

def features(models,x,gen,writer,errs):
    f0,f1,base_num,base_den,p=read_pair(models['base'],x)
    def check(name,arr): errs[name]=max(errs[name],float(arr.abs().max()))
    check('writer_log',writer-(f1 if gen else f0))
    check('mass',f1.exp().sum(-1)-1); check('mass',f0.exp().sum(-1)-1)
    seen=torch.zeros_like(f0,dtype=torch.int32).scatter_(2,x.unsqueeze(-1),1).cumsum(1,dtype=torch.int32)>0
    gate(torch.equal(base_num>0,seen),'copy support != earlier occurrence')
    z={}; off=[]; on=[]
    for k in 'DCS':
        l0,l1,num,den,page=read_pair(models[k],x)
        check('mass',l1.exp().sum(-1)-1); check('mass',l0.exp().sum(-1)-1)
        off.append(f0-l0); on.append(f1-l1)
        if k=='C':
            gate(torch.equal(p,page),'bias cut changed raw pointer')
            z['Cnum']=base_num-num; z['Cnorm']=(den-base_den).expand_as(f0)
            check('C_split',on[-1]-off[-1]-z['Cnum']-z['Cnorm'])
            check('Cnum_first',z['Cnum']*(~seen))
    for r,d in enumerate((off,on)): z.update(outcomes(*d,r))
    for k in 'CS':
        z[k+'D']=z['w'+k+'0']&z['wD1']; z['D'+k]=z['wD0']&z['w'+k+'1']
    z['gain']=(~z['wD0'])&z['wD1']; z['loss']=z['wD0']&(~z['wD1'])
    # phi allocation of D-win change for each of the eight hybrid decisions.
    f=[win(*[(on if mask&(1<<i) else off)[i] for i in range(3)]).double() for mask in range(8)]
    gate(torch.equal(f[0].bool(),z['wD0']) and torch.equal(f[7].bool(),z['wD1']),'win bug')
    for i,k in enumerate('DCS'):
        j=1<<i
        z['phi'+k]=sum((f[b+j]-f[b])*(1/3 if b==0 or b==7-j else 1/6) for b in range(8) if not (b&j))
    check('phi',z['phiD']+z['phiC']+z['phiS']-f[7]+f[0])
    f1[...,1]=-torch.inf
    q=[(f1/t).softmax(-1) for t in TEMPS]
    for a in q:
        check('q_mass',a.sum(-1)-1); gate(not a[...,1].count_nonzero(),'mask failed')
    return z,q,seen

# Seed table rows are unconditional per-step averages, even for the filtered
# columns. Divide filtered rows by their own mass only after pooling seeds.
def reduce_block(z,q,seen,y,half_bins,order):
    weights={'warm':q[0],'first':q[1]*(~seen),'repeat':q[1]*seen}
    arr={}
    for typ,w in weights.items():
        vals=[w.sum((1,2))/T]
        if typ!='warm':
            slot=half_bins[int(typ=='repeat')]
            slot[0].add_(w.sum(0)); slot[-1].add_(w.square().sum(0))
        for j,key in enumerate(order[1:],1):
            d=w*z[key]; vals.append(d.sum((1,2))/T)
            if typ!='warm': slot[j].add_(d.sum(0))
        arr[typ]=torch.stack(vals,1)
    arr['cold']=arr['first']+arr['repeat']
    vals=[torch.ones(len(y),dtype=F64)]
    for key in order[1:]: vals.append(z[key].gather(2,y.unsqueeze(2)).double().mean((1,2)))
    arr['emit']=torch.stack(vals,1)
    step0=torch.stack([(q[1][:,0]*z['wD'+str(r)][:,0]).sum(1) for r in (0,1)],1)
    return arr,step0

def collect(g,h,models,refs,order):
    m=models['base']; temp=TEMPS[h]
    log('\nwriter G',g,'history',f'{temp:.2f}',stamp(),elapsed())
    errs=defaultdict(float); tables=defaultdict(list); pages=[]; prompts=[]; bins=None
    for k in range(0,N,WB):
        ids,lp=write(m,g,temp,FIRST+k); pages.append(ids)
        if k==0:
            official=m if g else refs['base']
            for i in (0,1):
                gate(official.generate('~',T,temp,FIRST+i)==m.decode(ids[i].tolist()),'generate mismatch')
            log('stock or masked-slot generate exact 2/2')
            reader_gates(models,refs,ids[:3,:-1])
        for pos in range(0,WB,SB):
            block=ids[pos:pos+SB]
            z,q,seen=features(models,block[:,:-1],g,lp[pos:pos+SB],errs)
            if not order: order.extend(['mass',*z.keys()])
            gate(list(z)==order[1:],'column order')
            if bins is None: bins=torch.zeros((2,2,len(order)+1,T,V),dtype=F64)
            res,p=reduce_block(z,q,seen,block[:,1:],bins[2*k//N],order); prompts.append(p)
            for key,d in res.items(): tables[key].append(d)
            del z,q,seen
        if (k+WB)%256==0: log('G',g,'h',h,'scored',k+WB,'of',N,elapsed())
    for name,err in errs.items():
        log('all pages max err',name,f'{err:.5g}')
        gate(math.isfinite(err) and err<(1e-9 if name=='writer_log' else 1e-11),'failed '+name)
    ids=torch.cat(pages); linefile=Path(f'pages-g{g}-h{h}.jsonl.gz')
    payload=''.join(json.dumps([FIRST+j,m.decode(row)],ensure_ascii=False)+'\n' for j,row in enumerate(ids.tolist())).encode()
    linefile.write_bytes(gzip.compress(payload,mtime=0)); log(linefile.name,'uncompressed sha256',hashlib.sha256(payload).hexdigest())
    data={key:torch.cat(v) for key,v in tables.items()}
    for kind,mat in data.items():
        gate(torch.isfinite(mat).all(),'nonfinite')
        for r in '01':
            cols=[order.index(f+r) for f in ('wD','wC','wS','none','tie')]
            gate((mat[:,cols].sum(1)-mat[:,0]).abs().max()<1e-11,'partition')
    for i,status in enumerate(('first','repeat')):
        gate(torch.allclose(bins[:,i,:-1].sum((0,2,3))/(N*T),data[status].mean(0),rtol=0,atol=1e-11),'bin reconstruction')
    return data,bins,torch.cat(prompts),ids

def match(binbank):
    # Each element is [status, column, step, target], with sum(q^2) last.
    out={}
    for label,ii in [('pool',[0,1]),('halfA',[0]),('halfB',[1])]:
        n=N*len(ii)//2
        tab={(h,u):a[ii,u].sum(0) for h,a in enumerate(binbank) for u in (0,1)}
        for mode in (['joint','ess5','rep','new'] if label=='pool' else ['joint']):
            keys=[k for k in tab if (mode!='rep' or k[1]==1) and (mode!='new' or k[1]==0)]
            mass=torch.stack([tab[k][0] for k in keys]); common=mass.amin(0)
            if mode=='ess5':
                ss=torch.stack([tab[k][-1] for k in keys]); common[~(mass.square()>=5*ss).all(0)]=0
            total=common.sum(); active=common>0
            if not total>0:
                out[label,mode]=(0.,0,{}); continue
            cells={}
            for k in keys:
                a=tab[k]; w=torch.where(active,common/a[0].clamp_min(1e-300),0)/total
                cells[k]=(w*a[:-1]).sum((1,2))
                gate(abs(float(cells[k][0])-1)<1e-10 and torch.isfinite(cells[k]).all(),'match normalization')
            out[label,mode]=(float(total/(n*T)),int(active.sum()),cells)
    return out

@torch.inference_mode()
def main():
    log('D115 — G writer R reader; h=0 warm 0.85 h=1 cold 0.50; q always intact copy-on; first seed',FIRST,'last',FIRST+N-1,'N',N,'length',T,'per arm',N*T,'total draws',4*N*T)
    code=fingerprint('start')
    log('source sha256',sha(Path(WDIR).parents[1]/'daughter.py'),'config',sha(Path(WDIR)/'config.json'))
    ref=HERE.parent/'20261225-burn-D39-repl'/'output.txt'
    gate(sha(ref)=='32a0fd0a97f80d50021ee4d622b653dc9fcc429344f01b95a962aa34b843f59f','prior receipt changed')
    for line in ref.read_text().splitlines():
        if line.startswith(('history pp','mean hurt D +1.038','mean hurt D +1.040')): log('PRIOR not new | D39-repl',line)
    m=load(threads=1)
    log('torch',torch.__version__,'threads',torch.get_num_threads(),'nice',os.nice(0),'device',m.embed.device,'dtype',m.embed.dtype)
    gate(m.embed.device.type=='cpu' and m.embed.dtype==F64 and torch.get_num_threads()==1 and os.nice(0)>=15,'job settings')
    gate(len(m.vocab)==V and m.id['~']==0 and m.id['＊']==1 and m.c['period']>=T,'model config')
    models,refs=make(m); data={}; matched={}; order=[]; first=[]; ids={}
    for g in (1,0):
        bins=[]
        for h in (0,1):
            data[g,h],b,p,ids[g,h]=collect(g,h,models,refs,order); first.append(p); bins.append(b)
        matched[g]=match(bins); del bins,b
    step=torch.cat(first); err=float((step-step[0]).abs().max())
    log('identical prompt expected D step 1 R0 R1',step[0].tolist(),'max discrepancy',f'{err:.6g}')
    gate(err<1e-11,'negative control first step')
    torch.save(dict(data=data,matched=matched,order=order,ids=ids,first=FIRST,N=N,T=T,plan=PLAN,code=code),'panel.pt')
    log('panel.pt sha256',sha('panel.pt'),'seed-row fields',','.join(order))
    poem=m.generate('~',T,.85,20261227); Path('poem.txt').write_text(poem+'\n',encoding='utf8')
    log('separate stock seed 20261227 T=0.85',json.dumps(poem,ensure_ascii=False))
    copy=load(threads=1); gate(all(torch.equal(v,copy.W[k]) for k,v in m.W.items()),'mutated stock')
    log('unchanged vs reloaded stock tensors',len(m.W)); gate(fingerprint('end')==code,'source changed')
    log('COMPUTE PASS',elapsed())

if __name__=='__main__':
    try: main()
    except BaseException:
        traceback.print_exc(file=out); log('INTERRUPTED',stamp(),'weights',sha(WEIGHTS),'prereg',sha('PREREG.md')); raise
