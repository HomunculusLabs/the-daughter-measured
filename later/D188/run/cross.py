"""D188 post-result diagnostic. Run dpy analyze.py, then dpy cross.py here."""
import sys
sys.dont_write_bytecode=True
import csv, io, gzip, json
from contextlib import redirect_stdout
from pathlib import Path
import analyze as a
from analyze import torch, check, V, T, SEED, N, TAGS, sha, soft, line, fmt

LOG=Path('output.txt'); DATA=Path('fresh.jsonl'); RESULTS=Path('sites.tsv.gz')
KEYS=['X','U','Xdelay','Xdirect','Uv','Up']

def load_report():
    # Recover the saved values against which to check this script before appending anything.
    prev=LOG.read_text(encoding='utf8')
    assert 'D188 ANCHOR PASS' not in prev and 'D119 ANCHOR PASS' in prev
    assert prev.endswith('PASS gates, source, PREREG and weights unchanged. DONE\n') and 'D188 EXPLORATORY' not in prev
    for value in a.hashes().values():assert prev.count(value)>=2
    for f in [DATA,RESULTS]:assert sha(f) in prev
    return sha(LOG)

def before_after(ids,r,visible):
    slots=a.labels[ids].double()
    def summarize(raw):
        p=soft(raw,visible);g=p[:,V:].sum(1,keepdim=True)
        c=(p[:,None,V:]@slots).squeeze(1);v=p[:,:V]@a.lab
        return v+c,g,v/(1-g),c/g
    def odds(s):
        return torch.logsumexp(s[:,V:].masked_fill(~visible,-torch.inf),1,keepdim=True)-torch.logsumexp(s[:,:V],1,keepdim=True)
    def offset(s,d):return torch.cat((s[:,:V],s[:,V:]+d*visible),1)
    A,part=a.score_parts(r,visible)
    Z={};original={arm:summarize(s)[0] for arm,s in r.scores.items()}
    # All coalition endpoints are raw logits/scores, including the position terms.
    def coalition(mask):
        if mask not in Z:
            z=A
            for bit,w in part.items():
                if bit&mask:z=z+w
            Z[mask]=(z,odds(z),*summarize(z))
        return Z[mask]
    delta=original[a.BASE]-original[a.CURR]-original[a.PAST]
    out={'R':coalition(0)[2]+delta,'I':original[a.BOTH]+delta}
    check('joint endpoint',coalition(15)[2]-original[a.BOTH])
    def step(start,end):
        b,ob,yb,gb,fb,cb=coalition(start);d,od,yd,gd,fd,cd=coalition(end)
        gap=od-ob
        budget,g1,f1,c1=summarize(offset(b,gap))
        cond,g0,f0,c0=summarize(offset(d,-gap))
        check('shifted budgets',torch.stack((g1-gd,g0-gb)))
        check('same f,c',torch.stack((f1-fb,c1-cb,f0-fd,c0-cd)))
        check('crossed mixtures',torch.stack((budget-((1-gd)*fb+gd*cb),cond-((1-gb)*fd+gb*cd))))
        grand=yd-yb;gmid=(gb+gd)/2
        via_g=((budget-yb)+(yd-cond))/2
        via_c=gmid*(cd-cb);via_f=(1-gmid)*(fd-fb)
        check('cross identity',grand-via_g-via_c-via_f)
        if start==0 and end==3:
            out['R+Xalone']=yd+delta
            out['R+XbudgetOnly']=budget+delta
            out['R+XaimOnly']=cond+delta
            check('X leaves conditional vocabulary unchanged',fd-fb)
        return torch.stack((grand,via_g,via_c,via_f,(gd-gb).expand_as(grand)),2)
    for key,one,two,i,j,o in [('X','Xdelay','Xdirect',1,2,12),('U','Uv','Up',4,8,3)]:
        out[key]=sum(step(b,b+i+j) for b in (0,o))/2
        out[one]=sum(step(b,b+i)+step(b+j,b+j+i) for b in (0,o))/4
        out[two]=sum(step(b,b+j)+step(b+i,b+i+j) for b in (0,o))/4
        # The individual via-g/aim/f components depend on the path: only totals and delta g must sum across levels.
        check('nested totals', (out[key]-out[one]-out[two])[:,:,[0,4]])
    check('X and U total',out['I']-out['R']-out['X'][:,:,0]-out['U'][:,:,0])
    return out

def run():
    a.FILES.extend([Path('SUPPLEMENT.md'),Path('cross.py'),DATA,RESULTS])
    pre=a.hashes();assert pre['model.safetensors']==a.PIN
    print('D188 EXPLORATORY after main results, no new tests or pages. Start sha256',pre)
    m=a.m=a.load(threads=1);a.W=m.W
    a.newline,a.tilde,a.dot=m.encode('\n~。')
    a.labels=torch.tensor([[ch=='\n',ch=='~',ch=='我',ch not in '~，。？！\n ＊'] for ch in m.vocab]);a.lab=a.labels.double()
    data=list(map(json.loads,DATA.read_text(encoding='utf8').splitlines()))
    assert [d['seed'] for d in data]==list(range(SEED,SEED+N))
    pages=torch.tensor([m.encode(x['text'][:T]) for x in data])
    meta=[];chunks=[]
    for i,group in enumerate(pages.split(32)):
        r=a.run_arms(group);page,t=r.ix
        vis=torch.arange(T)[None,:]<=t[:,None];ids=group[page]
        lf=((ids==a.newline)&vis).sum(1)
        meta.append(torch.stack((page+32*i,t,lf),1));chunks.append(before_after(ids,r,vis))
    meta=torch.cat(meta);page,t,nlf=meta.T
    vals={k:torch.cat([d[k] for d in chunks]) for k in chunks[0]}
    keys=KEYS+['R','I','R+Xalone']
    saved=[]
    with gzip.open(RESULTS,'rt',encoding='utf8') as f:
        reader=csv.DictReader(f,delimiter='\t')
        for b,t,n in meta.tolist():
            for label in TAGS:
                row=next(reader)
                assert (int(row['seed']),int(row['t']),int(row['nLF']),row['target'])==(SEED+b,t,n,label)
                saved.append([float(row[k+'_total']) for k in keys])
        assert next(reader,None) is None
    obs=torch.tensor(saved).reshape(len(meta),len(TAGS),len(keys))
    now=torch.stack([vals[k][:,:,0] if k in KEYS else vals[k] for k in keys],2)
    check('site comparison against main results',obs-now)
    print('post-result, paired pp [95%], order LF | ~ | 我 | ordinary; same 2000 whole-poem resamples, seed 188027.')
    print('R+XbudgetOnly preserves the additive-joint relative copy odds, uses the X-restored budget. R+XaimOnly does the reverse. Both are interactions, not credits.')
    print('Each marginal credit uses both orders of the budget vs conditional change. Component splits along different paths need not match; totals must.')
    bw=a.boot()
    for name,sel in [('noLF',nlf==0),('hasLF',nlf>0)]:
        print('explore',name,'n',int(sel.sum()))
        for k,v in vals.items():
            x=a.paired(v*100,sel,page,bw)
            if k in KEYS:
                for j,part in enumerate(('total','viaBudget','viaAim','viaFloor')):print('explore',name,k,part,line(x[:,:,j]))
                print('explore',name,k,'deltaG',fmt(x[:,0,4]))
            else:print('explore',name,k,line(x))
    for key,val in a.CHECK.items():print('explore gate',key,'%.6e'%val)
    print('explore max check error %.6e'%max(a.CHECK.values()))
    post=a.hashes();assert pre==post
    print('explore end sha256',post)
    a.stamp('D188 EXPLORATORY PASS; weights, protocol, scripts, source and data unchanged. No change to verdict.')

if __name__=='__main__':
    prefix=load_report();buffer=io.StringIO()
    with redirect_stdout(buffer):run()
    assert sha(LOG)==prefix
    with LOG.open('a',encoding='utf8') as log:
        print('\nmain-only log sha256',prefix,file=log)
        log.write(buffer.getvalue())
