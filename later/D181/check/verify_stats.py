"""Run after replay.py with campaign dpy; no original executable source used."""
import sys
sys.dont_write_bytecode=True
import re, gzip, json, math, hashlib, csv
from pathlib import Path
import torch as t
from collections import Counter, defaultdict
here=Path(__file__).resolve().parent
assert Path.cwd()==here
src=here.with_name('20261227-burn-D181')
sys.path.insert(0,str(here.parents[1]/'tools'))
from common import WDIR, load, Daughter
hashf=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
original=(src/'output.txt').read_text().splitlines()
lines=['']+original
ours=(here/'output.txt').read_text()
assert 'Independent replay PASS; verified aggregate sha256 '+hashf(here/'checked.pt') in ours
assert hashf(here/'PREREG.md') in ours
for item in src.iterdir(): assert item.name+' '+hashf(item) in ours
weight=Path(WDIR)/'model.safetensors'
expected='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
assert hashf(weight)==expected
m=load(threads=1)
assert t.get_num_threads()==1
A='off native bag pos lock cue'.split(); H=['warm','cold','H']
K='mass hD hC hS mD mC mS wD wC wS none tie CD DC CtoNativeD nativeCtoD target norm R frac copied gate hit'.split()
records=[]
def log(*args):
    s=' '.join(map(str,args)); records.append(s); print(s,flush=True)
log('D181-v stats and receipts',hashf(here/'verify_stats.py'),'before weights',hashf(weight))

@t.inference_mode()
def diagnostic():
    # Separate reproduction of the original log-mass vs production diagnostic,
    # on exactly the pages that contributed to the reported machine-scale max.
    class Tap(Daughter):
        def _scores(self,x,name,index):
            y=super()._scores(x,name,index)
            if name!='pointer': return y
            self.last=x
            self.p=y
            return self.override if self.override is not None else y
    L=80
    causal=t.ones(L,L,dtype=t.bool).tril(); pos=m.W['position.2'][:L,:L].masked_fill(~causal,-t.inf)
    errs=defaultdict(float)
    for tag in ['warm','cold']:
        rows=gzip.decompress((src/(tag+'.jsonl.gz')).read_bytes()).splitlines()[:8]
        x=t.tensor([m.encode(json.loads(s)[1][:-1]) for s in rows])
        mask=causal.expand(len(x),L,L); labels=x[:,None,:].expand_as(mask)
        hit=t.zeros_like(mask)
        for i in range(L): hit[:,i,1:i+1]=x[:,:i]==x[:,i:i+1]
        for name,cuts in {'base':[],'D':['descriptors'],'C':['bias'],'S':['input.word','output.word']}.items():
            wt={k:(t.zeros_like(w) if k in cuts else w.clone()) for k,w in m.W.items()}
            mod=Tap(wt,{'config':m.c,'vocab':m.vocab}); mod.override=None
            cache={}; lp=mod.forward(x,cache)
            if name=='base':
                intact=cache['copy']
                assert t.equal(lp,m.forward(x))
            a=mod.p.clone(); lsum=a.logsumexp(-1,True)
            v=(mod.last@mod.unembed.T+wt['bias'][:L]).exp(); vsum=v.sum(-1,True)
            r=a.exp(); total=r.sum(-1,True)
            if name=='base': intact_cond=r/total
            c=t.zeros_like(a); c_logits=t.full_like(a,-t.inf)
            for subset in (hit,mask&~hit):
                n=subset.sum(-1,True).double().clamp(min=1)
                c+=subset*((r*subset).sum(-1,True)/n)
                c_logits=t.where(subset,a.masked_fill(~subset,-t.inf).logsumexp(-1,True)-n.log(),c_logits)
            for arm in A:
                if arm=='native': ref=lp; slots=r
                else:
                    if arm=='off': mod.override=t.full_like(a,-t.inf); slots=t.zeros_like(r)
                    if arm=='bag': mod.override=lsum+t.zeros_like(a).masked_fill(~mask,-t.inf).log_softmax(-1); slots=total*(mask.double()/mask.sum(-1,True))
                    if arm=='pos': mod.override=lsum+pos.log_softmax(-1); slots=total*pos.softmax(-1)
                    if arm=='cue': mod.override=c_logits; slots=c
                    if arm=='lock': mod.override=lsum+intact.log().log_softmax(-1); slots=total*intact_cond
                    ref=mod.forward(x)
                direct=(v+t.zeros_like(v).scatter_add_(2,labels,slots)).log()-(vsum+slots.sum(-1,True)).log()
                key='reference_'+arm+'_'+name
                errs[key]=max(errs[key],float((direct-ref).abs().max()))
    for key,val in errs.items(): assert f'CHECK max error {key} {val:.8g}' in original,(key,val)
    mx=f'{max(errs.values()):.8g}'
    assert lines[563].endswith(' '+mx) and len(errs)==24
    log('Sample raw log comparison vs stock with pointer-logit overrides:',len(errs),'reader × arm diagnostics matched; max',mx,'(original 2/2 generate checks per temperature included in replay)')
diagnostic()

data=t.load(here/'checked.pt',weights_only=True,map_location='cpu')
boot=3000
def resample(pair,seed):
    # Index the paired units directly. Never independently resample arms or conditions.
    n=pair.shape[1]
    rows=t.randint(0,n,(boot,n),generator=t.Generator().manual_seed(seed))
    parts=[pair.mean(1,keepdim=True)]
    for sub in rows.split(16): parts.append(pair[:,sub].mean(2))
    return t.cat(parts,1)
def metrics(z):
    # [history, unit-or-bootstrap, arm, field] => strings mapping to 3 x units x arms
    z=t.cat((z,z[1:]-z[:1]))
    r={k:z[...,j]*(100 if 7<=j<=15 else 1) for j,k in enumerate(K)}
    r['hDC']=r['hD']-r['hC']; r['hDS']=r['hD']-r['hS']; r['wDC']=r['wD']-r['wC']
    for k in ['wD','wC','wS','hD','hS','mD','mC','mS']: r['d'+k]=r[k]-r[k][:,:,:1]
    r['dC']=-r['R']
    return r

def contrasts(r):
    e=r['R'][2].T; nat=e[1]; bag=e[2]; pos=e[3]; cue=e[5]
    c={'E_native':nat,'E_bag':bag,'E_pos':pos,'E_cue':cue,'native_minus_0.10':nat-.10,'native_minus_bag':nat-bag,'native_minus_pos':nat-pos,
       'half_native_minus_bag':.5*nat-bag,'half_native_minus_pos':.5*nat-pos,'cue_minus_bag':cue-bag,'native_minus_cue':nat-cue,'cue_minus_midpoint':cue-.5*(nat+bag)}
    for j,arm in enumerate(A[2:],2):
        for metric,z in r.items():
            for i,temp in enumerate(H):
                c[temp+'_'+metric+'_native_minus_'+arm]=z[i,:,1]-z[i,:,j]
    return c

def summary(z):
    if len(z)==1: return [float(z[0])]
    assert len(z)==boot+1
    return [float(z[0])]+[float(t.quantile(z[1:],p)) for p in [.025,.975]]

def ci(z):
    x,l,h=summary(z)
    return f'{x:+.4f} [{l:+.4f}, {h:+.4f}]'

def same(given,computed,digits=4):
    # Numeric, so -0 and +0 agree. No tolerance other than rounding the fresh value.
    assert float(given)==float(f'{float(computed):.{digits}f}'),(nline,tag,given,float(computed))
    checked[typ]+=1

stats={k:metrics(v[:,None]) for k,v in data['matched'].items()}
for name,base in [('repeat',data['repeat']),('first',data['full']-data['repeat'])]:
    avg=base.mean(1,keepdim=True); stats[name]=metrics(avg/avg[...,0:1])
for key,seed in [('full',18127),('block',18128)]: stats[key]=metrics(resample(data[key],seed))
comp={k:contrasts(r) for k,r in stats.items()}
individual={k:contrasts(metrics(data[k])) for k in ('full','block')}
checked=Counter(); tables=set(); ci_count=0
for nline,line in enumerate(original,1):
    if not line: continue
    toks=line.split(); typ=toks[0]; tag=line[:55]
    if (typ in stats and toks[1] in A) or typ=='vs_off':
        row=toks[1:] if typ=='vs_off' else toks
        panel,arm,part=row[:3]
        if typ!='vs_off': tables.add((panel,arm,part))
        for item in row[3:]:
            metric,val=item.split('='); same(val,stats[panel][metric][H.index(part),0,A.index(arm)])
    elif typ in ('CI','CONTRAST'):
        panel=toks[1]; nhit=0
        for k,x,l,h in re.findall(r'([a-zA-Z_0-9.]+)=([+-][0-9.]+)(?: \[([+-][0-9.]+), ([+-][0-9.]+)\])?',line):
            if typ=='CI':
                temp,metric=('H',k) if toks[3]=='H' else k.split('_')
                sample=stats[panel][metric][H.index(temp),:,A.index(toks[2])]
            else: sample=comp[panel][k]
            nums=summary(sample); nhit+=1
            assert (len(nums)==3)==bool(l)
            for given,computed in zip([x,l,h],nums): same(given,computed)
            if l: ci_count+=1
        assert nhit==line.count('=')
    elif typ=='KEY':
        for key,vals in re.findall(r'([a-zA-Z]+)\(warm,cold,H\)=([-.0-9,]+)',line):
            for i,v in enumerate(vals.split(',')): same(v,stats[toks[1]][key][i,0,A.index(toks[2])])
    elif typ=='precision':
        x=individual[toks[1]][toks[2]]
        same(toks[3].split('=')[1],x.std()); same(toks[4].split('=')[1],x.std()/math.sqrt(x.numel()))
    elif typ=='NATIVE':
        ii=H.index(toks[5]);
        for seg in toks[6:]:
            k,f=seg.split('='); same(f,comp[k][H[ii]+'_R_native_minus_bag'][0])
    elif line.startswith('E retention %'):
        e=stats[toks[3]]['R'][2,0]; assert e[1]>.10
        for pair in toks[4:]:
            name,x=pair.split('='); same(x,100*e[A.index(name)]/e[1],2)
    elif line.startswith('E retention withheld'): assert comp[toks[-1]]['E_native'][0]<=.10
    elif line.startswith('cue share of native-bag'):
        s=comp[toks[-2]]; assert s['native_minus_bag'][0]>.05
        same(toks[-1],100*s['cue_minus_bag'][0]/s['native_minus_bag'][0],2)
    elif line.startswith('MATCH ') and toks[1] in data['strata']:
        frac,n=data['strata'][toks[1]]; assert int(toks[5])==n
        same(toks[6].split('=')[1],frac,6); same(toks[7].split('=')[1],100*frac)
    elif typ=='Repeat':
        for j,x in enumerate(data['repeat'][:,:,0,0].mean(1)): same(toks[5+j],x,6); same(toks[8+j],100*x)
    elif typ=='block': same(toks[5],data['block_overlap'][int(toks[1])-1],6)
    elif typ=='BLOCK':
        ov=data['block_overlap']
        for s,x in zip(toks[-3:],(sum(ov)/len(ov),min(ov),max(ov))): same(s,x,6)
    elif typ=='Design':
        for j,sd in enumerate((.6,20.)): same(toks[-4+2*j],(1.96+.84)*sd/math.sqrt(data['full'].shape[1]))
assert len(tables)==len(stats)*len(A)*len(H)
log('Checked',len(tables),'panel x allocation x temperature/contrast rows;',ci_count,'paired percentile intervals; all table and contrast receipts at printed precision. Compared',sum(checked.values()),'numeric fields.')
log('Whole paired seeds: 1024, internally matched blocks: 16 of 64 pairs; paired 95% intervals,',boot,'replicates. Design MDE and realized precision reproduce:')
for n in range(43,60): log('output',n,lines[n])
for panel in ('full','pool','block','halfA','halfB','ess5','han','first'):
    s=stats[panel]
    for j,arm in enumerate(A):
        words=['R','CD','hD','hC','hS','mD','mC','mS','frac','target','norm','CtoNativeD','nativeCtoD'] if panel in ('full','pool') else ['R','CD']
        log('Rebuilt',panel,arm,'warm,cold,H',*(k+'='+','.join(f'{v:+.4f}' for v in s[k][:,0,j]) for k in words))
    c=comp[panel]
    log('Rebuilt contrasts',panel,*(k+'='+(ci(c[k]) if c[k].numel()>1 else f'{c[k][0]:+.4f}') for k in ('native_minus_bag','cue_minus_bag','native_minus_cue','cue_minus_midpoint','cold_CD_native_minus_lock')))
log('Contribution to pooled E(native)-E(bag):',*(k+f'={comp[k]["native_minus_bag"][0]:+.4f}' for k in ['hit','miss','pool']))
log('Full-panel point retention',*(arm+f'={100*comp["full"]["E_"+arm][0]/comp["full"]["E_native"][0]:.2f}%' for arm in ('bag','pos')))
log('Full H(dC)',ci(stats['full']['dC'][2,:,1]),'H(target)',ci(stats['full']['target'][2,:,1]),'H(norm)',ci(stats['full']['norm'][2,:,1]))
# Compute votes anew from unrounded paired effects. No interval on descriptive pooled matching.
match=['pool','halfA','halfB']
g=comp['full']; dc=summary(-g['E_native']); target=stats['full']['target'][2,0,1]
v1=abs(dc[0]+.3899)<=.08 and abs(target.item()+.5008)<=.08 and dc[2]<-.20
v2=all(stats[k]['R'][:2,0,2].min().item()>.1 for k in match)
v3=all(summary(g[k])[1]>0 and all(comp[part][k][0].item()>0 for part in match) for k in ('native_minus_0.10','half_native_minus_bag','half_native_minus_pos'))
v4=all(comp[k]['native_minus_bag'][0].item()>.05 and comp[k]['cue_minus_midpoint'][0].item()>0 for k in match)
v5=all(comp[k]['cold_CD_native_minus_lock'][0].item()>3 for k in match)
votes=[v1,v2,v3,v4,v5]
assert summary(g['native_minus_0.10'])[1]>0 and all(summary(g['half_native_minus_'+ctrl])[2]<0 for ctrl in ('bag','pos'))
assert all(0<comp[k]['E_native'][0]<.10 for k in match)
assert all(comp[k]['E_cue'][0]>comp[k]['E_native'][0] for k in match)
label='SUPPORTED' if all(votes) else 'PARTIALLY SUPPORTED' if any(votes) else 'REFUTED'
line='VERDICT '+label+f' {sum(votes)}/{len(votes)} '+' '.join(f'P{i}={v}' for i,v in enumerate(votes,1))
assert line==lines[510]; log('Rebuilt',line)
log('P3: full native half minus bag',ci(g['half_native_minus_bag']),'vs position',ci(g['half_native_minus_pos']),'; matched native below 0.10 on pooled and both halves.')
# Signed token mapping: manually assigned evidence for every line/column, not just a search of unrelated rows.
byline={2:[2],4:[2],8:[510,510,137,148,154],10:[2]*4,
        16:[76]*3+[3,3,76,76,523,43,43],26:[137,137,113,121,111,111,111],28:[59,59,14,14],
        38:[154,154],49:[508,17,405,405,431,431,43,43,256,256,256],51:[9,11,563],
        57:[152,146,148,178,178,185,193,177,505,506,507],59:[487,487],61:[505]}
for i in range(5): byline[20+i]=[488+i]*5; byline[32+i]=[493+i]*5
for i in range(6): byline[42+i]=[142+i*6]*6
mapping={'brief.md':byline,'index_line.txt':{1:[2,510,510,137,489,488,154,148,505]},'followups.json':{4:[2,497,493,2]}}
numre=re.compile(r'[+-]?\d+(?:\.\d+)?(?:e[-+]?\d+)?')
with open('numeric_map.tsv','w',encoding='utf-8') as fh:
    print('original_file','line','column','mention','D181_output_line','source_context',sep='\t',file=fh)
    for fn,links in mapping.items():
        content=(src/fn).read_text().splitlines()
        if fn=='brief.md':
            assert content[1]=='tags: [daughter-eim1, brief, runner-astra]'
            assert [s[3:] for s in content if s.startswith('## ')]==['Verified','What it means','Open questions']
        elif fn=='index_line.txt': assert len(content)==1
        else:
            j=json.loads('\n'.join(content)); assert len(j)<=2 and all(set(el)=={'title','goal'} for el in j)
        n=0
        for i,row in enumerate(content,1):
            tokens=list(numre.finditer(row)); ids=links.get(i,[])
            assert len(tokens)==len(ids),(fn,i,row,tokens,ids)
            if tokens: log('Checked mentions',fn,i,' '.join(tok.group() for tok in tokens),'from original output line(s)',','.join(str(k) for k in dict.fromkeys(ids)))
            for tok,j in zip(tokens,ids):
                s=tok.group(); hit=re.search(r'(?<![\d.])'+re.escape(s)+r'(?!\d|\.\d)',lines[j]); assert hit,(fn,i,s,j,lines[j])
                r=lines[j]; print(fn,i,tok.start()+1,s,j,r[max(0,hit.start()-32):hit.end()+32],sep='\t',file=fh); n+=1
        log('Verified numeric mentions',fn,n,'missing 0')
assert hashf(weight)==expected
for item in src.iterdir(): assert item.name+' '+hashf(item) in ours
log('Final weight SHA256',hashf(weight),'all original file hashes unchanged; statistical and numerical checks PASS')
with open('output.txt','a',encoding='utf8') as out: out.write('\n'.join(records)+'\n')
