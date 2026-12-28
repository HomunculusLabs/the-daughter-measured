"""D192-v independent forward, balanced contests, and explicit state swaps.
Run with the task dpy from this directory. No imports from other runs.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib, time, csv, itertools, json, math, gzip
from collections import Counter
import torch
from torch.nn.functional import linear, pad
sys.path.insert(0,str(Path.cwd().parents[1]/'tools'))
from common import load, WDIR

torch.set_default_dtype(torch.float64)
torch.set_grad_enabled(False)
start=time.monotonic()
here=Path.cwd()
parent=here.parent/'20261227-burn-D192'
assert here.name=='20261227-burn-D192-v'
log=open('replay.log','w')
def say(*x):
    print(*x,file=log,flush=True); print(*x,flush=True)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
weightfile=Path(WDIR)/'model.safetensors'
initial=sha(weightfile)
assert initial=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
say('D192-v independent replay initial',initial,'prereg',sha('PREREG.md'),'code',sha(__file__))
reference=load(threads=1)
ablated=load(threads=1)
ablated.W['layers.1.heads.1.o'].zero_()
assert torch.get_num_threads()==1 and reference.W['layers.1.heads.1.o'].any()
W=reference.W
assert all(z.device.type=='cpu' and z.dtype==torch.float64 for z in W.values())
say('CPU threads',torch.get_num_threads(),'torch',torch.__version__,'dtype',torch.get_default_dtype())
T=42
scale=128**(-.5)
slots=torch.tensor([28,35]); cuepos=slots-1
bad=torch.ones(T,T,dtype=torch.bool).triu(1)
prior=[W[f'position.{i}'][:T,:T].masked_fill(bad,-torch.inf) for i in range(3)]
D=prior[2][-1,slots]
orient=torch.tensor([1.,1.,-1.,-1.])
counts=Counter(); errors=Counter()

def close(label,a,b):
    err=float(torch.max(torch.abs(a-b)))
    assert err<1e-10,(label,err)
    errors[label]=max(errors[label],err)

def rms(x): return x*torch.rsqrt(1.e-6+torch.mean(x*x,dim=-1,keepdim=True))

def ff(z,l):
    hidden=torch.relu(linear(rms(z),W[f'layers.{l}.first']))
    return z+linear(hidden,W[f'layers.{l}.second'])

# Layer 0 has no contextual inputs. Precompute two token-to-token score
# tables and the complete OV write per token, independently per head.
emb=(W['descriptors'].T @ W['input.meaning'].T) + W['input.word'].T
out=W['output.word'] + W['output.meaning'] @ W['descriptors']
lookup=[]; projections=[]
for head in [0,1]:
    q,k,v,o=[W[f'layers.0.heads.{head}.{z}'] for z in 'qkvo']
    e=rms(emb)
    q1,q2=linear(e,q).chunk(2,-1); k1,k2=linear(e,k).chunk(2,-1)
    lookup.append((scale*(q1 @ k1.T),scale*(q2 @ k2.T),linear(linear(e,v),o)))
    projections.append(torch.cat([W[f'layers.1.heads.{head}.{z}'] for z in 'qkv']))

def states(ids):
    a=emb[ids]
    for h,(prev,now,ov) in enumerate(lookup):
        i=ids[:,:,None]; j=ids[:,None,:]
        sim=prior[h]+now[i,j]+pad(prev[i,j[:,:,:-1]],(1,0))
        a=a+torch.bmm(sim.softmax(-1),ov[ids])
    s=ff(a,0); norm=rms(s)
    variants=[]
    for h,proj in enumerate(projections):
        q,k,v=linear(norm,proj).chunk(3,-1)
        cur=torch.bmm(q[:,:,64:],k[:,:,64:].transpose(1,2))
        old=torch.bmm(q[:,:,:64],k[:,:-1,:64].transpose(1,2))
        att=(prior[h]+scale*(cur+pad(old,(1,0)))).softmax(-1)
        s=s+linear(torch.bmm(att,v), W[f'layers.1.heads.{h}.o'])
        variants.append(rms(ff(s,1)))
    # result: batch x stock/off x time x width
    return torch.stack(variants[::-1],dim=1)

def read(texts,do_ref):
    assert all(len(x)==T for x in texts)
    ids=torch.tensor([[reference.id[c] for c in x] for x in texts])
    assert not (ids==1).any()
    y=states(ids)
    q=linear(y[:,:,-1],W['pointer.q'])*scale
    k=linear(y,W['pointer.k'])
    delayed=pad((q[:,:,None,:64]*k[:,:,:-1,:64]).sum(-1),(1,0))
    current=(q[:,:,None,64:]*k[:,:,:,64:]).sum(-1)
    ptr=prior[2][-1]+delayed+current
    vocab=y[:,:,-1] @ out + W['bias'][T-1]
    joint=torch.cat([ptr,vocab],dim=-1).softmax(-1)
    copies=joint[:,:,:T]
    if do_ref:
        for arm,net in enumerate((reference,ablated)):
            cache={}; ground=net.forward(ids,cache)[:,-1]
            cp=cache['copy'][:,-1]
            close('copy',copies[:,arm],cp)
            close('forward',joint[:,arm,T:].scatter_add(1,ids,copies[:,arm]).log(),ground)
            close('censor',cache['copy'].triu(1),0)
        counts['ref_per_version']+=len(ids)
    p=copies[:,:,slots]
    logratio=torch.log(p[:,:,0]/p[:,:,1])
    share=p[:,:,0]/p.sum(-1)
    def gap(x):return x[:,:,slots[0]]-x[:,:,slots[1]]
    close('log ratio',logratio,gap(ptr))
    close('conditional',share,(ptr[:,:,slots].softmax(-1))[:,:,0])
    counts['all_per_version']+=len(ids)
    wins=(logratio.sign()+1)/2
    vals=torch.stack((logratio,gap(delayed),gap(current),share,p.sum(-1)/copies.sum(-1),p.sum(-1),wins),-1)
    # Stop and its sign are adjacent in the saved states, in chronological order.
    return vals,y[:,:,[27,28,34,35,41],:]

def reader(pages,ncheck):
    packed=[]
    for lo in range(0,len(pages),64):
        packed.append(read(pages[lo:lo+64],lo<ncheck))
    return [torch.cat(x) for x in zip(*packed)]

def tab(f):
    with f.open() as fp:return list(csv.DictReader(fp, delimiter='\t'))

versions=['stock','noL1H1']

def bridge():
    rows=tab(here.parent/'20261227-burn-D122'/'lexicon.tsv')
    pages=[]
    for row in rows:
        c,d=row['C'],row['D']; assert c[-1]!=d[-1]
        for f,z in [(c,d),(d,c)]:
            for s1,s2 in ('~\n','\n~'):
                a=f[:-1]+z[-1]; b=z[:-1]+f[-1]
                for u,v in [(f,z),(z,f),(a,b),(b,a)]:
                    pages.append('~'+row['pad']+row['inactive1']+row['inactive2']+u+'。'+s1+v+'。'+s2+f+'。')
    ref=reader(pages,len(pages))[0].reshape(-1,4,2,7).mean(0)
    for v,version in enumerate(versions):
        for label,j in [('share',3),('g',0)]:
            m=ref[:,v,j].tolist(); full=m[0]-m[1]; split=m[2]-m[3]
            msg=f'bridge {version} {label} full={full:+.5f} split={split:+.5f} stem={(full+split)/2:+.5f} last={(full-split)/2:+.5f}'
            say(msg); assert msg in (parent/'output.txt').read_text()
    say('D122 all',len(pages),'bridge pages passed')

# Templates use actual ordered word pairs; no indexing based on overlap class or XOR.
orders=['older.NS','older.SN','newer.NS','newer.SN']
roots=['abcde','ABCDE']
core=[s[:4]+e[-1] for s in roots for e in roots]

def design(mode):
    cells={k:[] for k in ['all','last','stem','none']}
    for test,final in itertools.product(core,core):
        common=set(test)&set(final)
        name={0:'none',1:'last',4:'stem',5:'all'}[len(common)]
        cells[name].append((test,final))
    assert all(len(v)==len(core) for v in cells.values())
    extra={}
    for base in roots:
        edits={'reverse4':base[3::-1]+base[4:]}
        if mode=='dot':
            for n in (2,3): edits[f'reverse{n}']=base[:n][::-1]+base[n:]
            for i in range(5): edits[f'site{5-i}']=base[:i]+base[i].swapcase()+base[i+1:]
        for key,alt in edits.items():
            if key.startswith('reverse'): assert sorted(base)==sorted(alt) and base[-1]==alt[-1]
            else: assert sum(x!=y for x,y in zip(base,alt))==1
            extra.setdefault(key+'_aligned',[]).extend([(base,base),(alt,alt)])
            extra.setdefault(key+'_crossed',[]).extend([(base,alt),(alt,base)])
    req={**cells,**extra}
    keys=sorted(set(itertools.chain.from_iterable(req.values())))
    ix={key:idx for idx,key in enumerate(keys)}
    return keys,ix,{k:[ix[p] for p in ps] for k,ps in req.items()}

def make(frames,mode,keys):
    result=[]
    for r in frames:
        fdict=str.maketrans('abcdeABCDE',r['A']+r['B'])
        cue='。' if mode=='dot' else r['hanCue']
        signs=r['hanFollowers'] if mode=='hanWords' else '\n~'
        start='~'+r['pad']
        for order in orders:
            tfirst=order.startswith('older'); marks=signs if order.endswith('NS') else signs[::-1]
            for t,f in keys:
                tword=t.translate(fdict); final=f.translate(fdict)
                p,q=(tword,r['C']) if tfirst else (r['C'],tword)
                page=f'{start}{p}{cue}{marks[0]}{q}{cue}{marks[1]}{final}{cue}'
                assert [j+1 for j,ch in enumerate(page[:-1]) if ch==cue]==slots.tolist()
                assert page[-1]==cue and page[28:36:7]==marks
                assert page[22:27]==p and page[29:34]==q
                result.append(page)
    assert len(set(result))==len(result)
    return result

# Explicitly reproject hybrids. Gain is the finite difference on the two-slot logit
# contrast after replacing only designated residual states (no other positions).
def patch(states_,ix):
    # n x order x pair x version x chronological-state x width
    n=len(states_)
    states_[:,2:]=states_[:,2:,:,:, [2,3,0,1,4],:]
    def other(w): return w[:4].swapcase()+w[-1]
    def get(abc):return states_[:,:,[ix[a] for a in abc]]
    high=get([(w,w) for w in core]); low=get([(other(w),w) for w in core])
    qhigh=get([(w,other(w)) for w in core]); qlow=get([(other(w),other(w)) for w in core])
    close('history unaffected by final',qhigh[...,:4,:],high[...,:4,:]); close('foil prior',high[:,2:,...,2:4,:],low[:,2:,...,2:4,:])
    def value(x):
        # Pair assembled after splitting two positions of every key into halves.
        delayed=linear(x[...,0:4:2,:],W['pointer.k'][:64])
        local=linear(x[...,1:4:2,:],W['pointer.k'][64:])
        key=torch.cat([delayed,local],-1)
        query=linear(x[...,4,:],W['pointer.q'])
        return ((key[...,0,:]-key[...,1,:])*query).sum(-1)*scale+orient[None,:,None,None]*float(D[0]-D[1])
    def swap(src,dest,indices):
        new=src.clone(); new[...,indices,:]=dest[...,indices,:]; return new
    a=value(low); b=value(high)
    close('restore',b,value(swap(low,high,list(range(5))))); close('identity',a,value(swap(low,low,[0,4])))
    s={'recovered':b-a,'remain_base':b-a}
    for label,subset in [('T',[0]),('C',[2]),('cues',[0,2]),('signs',[1,3]),('Qhistory',[4])]:
        before=value(swap(low,high,subset))-a
        after=b-value(swap(high,low,subset))
        s['fromMinus_'+label]=before; s['toPlus_'+label]=after; s['sym_'+label]=(before+after)/2
    diff=s['recovered']; s['majority']=s['sym_cues']-diff/2
    close('sum patch',s['sym_cues']+s['sym_signs']+s['sym_Qhistory'],diff)
    for label,do_key,donplus,donminus in [('otherCues',True,high,low),('otherFinalQ',False,qhigh,qlow),('both',True,qhigh,qlow),('sameFinalOtherHistoryQ',False,low,high)]:
        yp=swap(high,low,[0,2]) if do_key else high
        ym=swap(low,high,[0,2]) if do_key else low
        s['remain_'+label]=value(swap(yp,donplus,[4]))-value(swap(ym,donminus,[4]))
    m={'patch_'+k:v.mean((1,2)) for k,v in s.items()}
    close('double swap sign',m['patch_remain_otherCues'],-m['patch_remain_both'])
    close('final swap sign',m['patch_remain_otherFinalQ'],-m['patch_recovered'])
    return m

def summarize(values,hidden,ix,groups):
    # Convert all earlier-slot statistics to the designated contest side T.
    for k in [0,1,2]:values[:,2:,:,:,k].neg_()
    for k in [3,6]:values[:,2:,:,:,k]=1-values[:,2:,:,:,k]
    per={k:values[:,:,ids].mean(2) for k,ids in groups.items()}
    per.update(B=per['all']-per['last'],L=per['last']-per['none'],E=per['stem']-per['none'],
               lastMinusStem=per['last']-per['stem'],allMinusNone=per['all']-per['none'])
    per['interaction']=per['B']-per['E']
    ret=patch(hidden,ix)
    for nm,x in per.items():
        v=x.mean(1); ret[nm]=v[:,:,0]
        if nm in ('all','last','stem','none','B','L','allMinusNone'):
            for i,suffix in enumerate(['delay','follow','share','cover','joint','wins'],1):ret[nm+'_'+suffix]=v[:,:,i]
        if nm in ['B','L','E','allMinusNone']:
            for i,order in enumerate(orders): ret[nm+'_'+order]=x[:,i,:,0]
        if nm.endswith('_aligned'):
            tag=nm.removesuffix('_aligned')
            ret[tag]=ret[nm]-per[tag+'_crossed'].mean(1)[:,:,0]
    ret['B_minus_reverse4']=ret['B']-ret['reverse4']
    close('reprojection vs copy',ret['B'],ret['patch_recovered'])
    two={ver+'.'+k:x[:,v] for v,ver in enumerate(versions) for k,x in ret.items()}
    two['noL1H1.B_stock_minus_off']=ret['B'][:,0]-ret['B'][:,1]
    return two

def main():
    bridge()
    frames=tab(parent/'frames.tsv'); assert len(frames)==320
    for mode in ('dot','hanSigns','hanWords'):
        keys,ix,groups=design(mode); np=len(keys)
        measurements=[]
        for i in range(0,len(frames),8):
            fr=frames[i:i+8]; pages=make(fr,mode,keys)
            val,hidden=reader(pages,len(pages) if i==0 else 0)
            out=summarize(val.view(len(fr),4,np,2,7),hidden.view(len(fr),4,np,2,5,128),ix,groups)
            measurements.extend(dict(zip(out,row)) for row in torch.stack(list(out.values()),1).tolist())
            if i==0 or (i+len(fr))%80==0:say(mode,'frames',i+len(fr),'elapsed',round(time.monotonic()-start,2))
        target=Path(mode+'.jsonl.gz')
        with gzip.open(target,'wt') as f:
            for row in measurements: print(json.dumps(row,sort_keys=True),file=f)
        say(mode,'prefixes',len(frames)*len(orders)*np,'stats/frame',len(out),'B',f"{math.fsum(row['stock.B'] for row in measurements)/len(frames):+.6f}",'saved digest',sha(target))
    say('pages',dict(counts),'max differences',dict(errors))
    assert counts['ref_per_version']==7360 and counts['all_per_version']==134656
    ritual=reference.generate('~',80,temperature=.85,seed=20261227)
    assert (parent/'poem.txt').read_text()==ritual+'\n'
    say('Stock poem.txt seed 20261227 exact match')
    assert sha(weightfile)==initial
    say('Replay complete',round(time.monotonic()-start,2),'s; weight digest unchanged',initial)

if __name__=='__main__':
    with torch.inference_mode():main()
