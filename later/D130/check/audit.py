"""Run with campaign dpy audit.py, then dpy statistics_audit.py. D130-v, same-engine verification.
Only the final `author_gates` function calls any author code, to test exact float diagnostics.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib, re, csv, json, gzip, runpy, contextlib, math, warnings
from collections import defaultdict
warnings.filterwarnings('ignore',message='Failed to initialize NumPy')
sys.path.insert(0,str(Path.cwd().parents[1]))
from tools.common import load, WDIR
import torch as tr
import torch.nn.functional as F
tr.set_default_dtype(tr.float64)
P=Path('../20261227-burn-D130')
WEIGHT=Path(WDIR)/'model.safetensors'
WANTED='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
FIRST=1302712001
N=1536
SEED=13028
T=.85
LABELS=['N','O','G','S','N|open','logOdds','wideS','N_T1','S_T1',*'歌聲心月',*['log名/'+x for x in '歌聲心月'],'punct']
PRIMARY='名歌聲心月'
MODES='V K U VK VKU head cut V2 K2 V6 K6'.split()
HEADS=[f'L{l}H{i}' for l in range(2) for i in range(2)]
ARMS=['base','allcut']+[f'{h}.{k}' for h in HEADS for k in MODES]
# Interleaved [你的,我的]; all comparisons in the direction 我的 minus 你的.

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def rng(n): return tr.Generator().manual_seed(n)
def maxabs(a): return a.abs().max().item()
def review():
    log=(P/'output.txt').read_text(); ini=(P/'initial/output.txt').read_text()
    print('D130-v | audit | 2026-12-27 | primary source ../20261227-burn-D130 | verifier prereg',digest(Path('PREREG.md')))
    print('weights start',digest(WEIGHT)); assert digest(WEIGHT)==WANTED
    for f in ['PREREG.md','analyze.py','sites.tsv.gz','directions.tsv','pages.txt','poem.txt','output.txt','brief.md','index_line.txt','followups.json','readout.py','RUN.md','receipts.py']:
        sig=digest(P/f); print('upstream sha256',f,sig)
        if f in ['PREREG.md','analyze.py','sites.tsv.gz','directions.tsv','pages.txt','poem.txt']: assert sig in log
    for f in ['PREREG.md','analyze.py']:
        assert digest(P/'initial'/f) in ini
    for f in [WEIGHT,P/'PREREG.md']: assert log.count(digest(f))==2
    assert digest(P/'pages.txt') in ini and 'paired reader' not in ini
    assert (P/'PREREG.md').read_bytes().startswith((P/'initial/PREREG.md').read_bytes())
    old=(P/'initial/analyze.py').read_text(); assert old.replace('wide=p[...,wide]','wide_sum=p[...,wide]').replace('M/wide,','M/wide_sum,')==(P/'analyze.py').read_text()
    print('registration exact prefix',digest(P/'initial/PREREG.md'),'only extension execution note; initial script differs only in wide local rename; initial pages digest and group counts match')
    assert ini.splitlines()[5:]==log.splitlines()[5:11]
    print('D82 prior comparator seeds 82026001..82030000; D130 seeds 1302712001..1302713536; disjoint')
    assert '82026001..82030000' in (P.parent/'20261225-burn-D82/PREREG.md').read_text()
    assert json.loads((P.parent/'20261225-burn-D82-v/VERDICT.json').read_text())['verdict']=='PASS'
    doc=(P/'brief.md').read_text(); idx=(P/'index_line.txt').read_text()
    assert doc.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D130') and re.findall('^## (.*)$',doc,re.M)==['Verified','What it means','Open questions']
    assert len(idx.splitlines())==1
    follow=json.loads((P/'followups.json').read_text()); assert len(follow)==1 and set(follow[0])=={'title','goal'}
    for f in ['brief.md','index_line.txt','followups.json']:
        vals=re.findall(r'D\d+|L\dH\d|H0|[+-]?\d+(?:/\d+|(?:\.\d+)?(?:e[+-]?\d+)?%?)?',(P/f).read_text())
        missing=[s for s in vals if s not in log]; print(f,'numeral/id occurrences',len(vals),'missing',missing, 'in order:',*vals);assert not missing
    print('frontmatter, sections, index length and followup schema OK')
    return log

def replay(m):
    pages=[s.replace('⏎','\n') for s in (P/'pages.txt').read_text().splitlines()]
    assert len(pages)==N and all(len(p)==81 and p[0]=='~' and '＊' not in p and set(p)<=set(m.vocab) for p in pages)
    ids=tr.tensor([m.encode(s) for s in pages]); diff=0
    # Stock forward is causal. Replay each seed's RNG against all conditional laws at once.
    for j in range(0,N,32):
        lp=m.forward(ids[j:j+32,:-1]);lp[...,1]=-tr.inf
        for u,draw in enumerate((lp/T).softmax(-1),start=j):
            g=rng(FIRST+u); replayed=tr.cat([tr.multinomial(p,1,generator=g) for p in draw])
            diff+=int((replayed!=ids[u,1:]).sum())
    print('stock teacher-forced replay (pointer on):',diff,'draw mismatches out of',ids[:,1:].numel(),'on',len(pages),'poems of',ids.size(1)-1,'draws at T=0.85');assert diff==0
    assert all(m.generate('~',80,T,FIRST+i)==pages[i] for i in [0,N//2,N-1])
    assert m.generate('~',80,T,20261227)==(P/'poem.txt').read_text()
    print('stock generator independent full string 3/3; ritual poem exact seed 20261227')
    sites=[]
    for j,p in enumerate(pages):
        for mat in re.finditer('[我你]的(?=.)',p,re.S):
            ix=mat.end()-1;sites.append((j,ix,p[ix-1],p[:ix+1]))
    for src in ['我','你','']:
        subset=[(j,p[:-2]) for j,t,x,p in sites if not src or x==src];print(src or 'both','sites',len(subset),'poems',len(set(j for j,_ in subset)),'stems',len(set(s for _,s in subset)))
    return ids, sites

def rms(x): return x*tr.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)

def measure(z, m):
    z=z.clone();z[:,1]=-tr.inf
    p=(z/T).softmax(-1); q=z.softmax(-1)
    panel=m.encode(PRIMARY); ext=m.encode(PRIMARY+'年花夢人風影')
    # Define open by Han, independent of the author's sign complement implementation.
    ix=[i for i,c in enumerate(m.vocab) if '\u4e00'<=c<='\u9fff']
    assert {m.vocab[i] for i in range(len(m.vocab)) if i not in ix}==set('。，！？\n ~＊')
    o=p[:,ix].sum(-1); panelp=p[:,panel]; n=panelp[:,0]
    s=(z[:,panel]/T).softmax(1)[:,0]; g=panelp.sum(1)/o
    return tr.stack([n,o,g,s,n/o,tr.log(n/panelp[:,1:].sum(1)),(z[:,ext]/T).softmax(1)[:,0],q[:,panel[0]],z[:,panel].softmax(1)[:,0],*panelp[:,1:].T,*tr.log(n/panelp[:,1:].T),p[:,m.encode('。？！ ，'.replace(' ',''))].sum(-1)],1)

def twin(x): return x.reshape(-1,2,*x.shape[1:]).flip(1).reshape_as(x)

class Recompute:
    # History excludes 的. The previous raw key is stored AT the pronoun, not shifted.
    # No dot-product delta method: edit raw channels, then shift and score anew.
    def __init__(self, model, paired):
        self.w=model.W;self.t=paired.size(1)-1;self.m=model;self.paired=paired
        self.K={};self.V={};self.start=model.embed[paired[:,-1:]]
        hist=model.embed[paired[:,:-1]]; x=self.start; self.bases=[x]; self.writes={}
        for l in range(2):
            norm=rms(hist); writes=[]; after=x
            for h in range(2):
                tag=f'layers.{l}.heads.{h}.'; w=self.w
                q,k,v=[F.linear(norm,w[tag+suffix]) for suffix in 'qkv'];self.K[l,h]=k;self.V[l,h]=v
                # Compute ordinary prefix, split score into predecessor and current terms.
                s=(F.pad(q[:,:,:64]@k[:,:-1,:64].transpose(1,2),(1,0))+q[:,:,64:]@k[:,:,64:].transpose(1,2))/math.sqrt(128)
                s+=w[f'position.{h}'][:self.t,:self.t];s.masked_fill_(tr.triu(tr.ones(self.t,self.t,dtype=tr.bool),1),-tr.inf)
                writes.append(F.linear(s.softmax(2)@v,w[tag+'o']))
                self.writes[l,h]=self.attend(x,l,h);after=after+self.writes[l,h]
            hist=self.feed(hist+sum(writes),l); x=self.feed(after,l);self.bases.append(x)
        self.orig=self.decode(x).squeeze(1)
    def feed(self,x,l):
        return x+F.linear(tr.relu(F.linear(rms(x),self.w[f'layers.{l}.first'])),self.w[f'layers.{l}.second'])
    def decode(self,x,only=False):
        ix=self.m.encode(PRIMARY) if only else slice(None)
        return F.linear(rms(x),self.m.unembed[ix],self.w['bias'][self.t,ix])
    def attend(self,x,l,h,mode='',dirs=None):
        if mode=='cut':return tr.zeros_like(x)
        if mode=='head':return twin(self.writes[l,h])
        k,v=self.K[l,h],self.V[l,h]; tag=f'layers.{l}.heads.{h}.'
        j=-int(mode[-1]) if mode and mode[-1].isdigit() else -1
        if j < -self.t: return self.writes[l,h]
        u=rms(x); q,sk,sv=[F.linear(u,self.w[tag+r]) for r in 'qkv']
        if dirs is None:
            if 'V' in mode:
                v=v.clone(); v[:,j]+=twin(v[:,-1])-v[:,-1]
            for c,sl in [('K',slice(0,64)),('U',slice(64,128))]:
                if c in mode:
                    k=k.clone();k[:,j,sl]+=twin(k[:,-1,sl])-k[:,-1,sl]
        else:
            z=v[:,-1] if mode=='V' else k[:,-1,:64]
            sign=tr.tensor([1.,-1.]).repeat(len(z)//2)
            synthetic=z[:,None]+(sign*tr.linalg.vector_norm(z-twin(z),dim=-1))[:,None,None]*dirs
            q=q.expand(-1,dirs.size(0),-1)
        # All history slots, then self. The shifted half of the last raw key goes into self only.
        ks=F.pad(k[:,:-1,:64],(0,0,1,0)); ko=k[:,:,64:]
        a=(q[:,:,:64]@ks.transpose(1,2))+(q[:,:,64:]@ko.transpose(1,2))
        from_pron=synthetic if dirs is not None and mode=='K' else k[:,-1:,:64]
        self_score=(q[:,:,:64]*from_pron).sum(-1)+(q[:,:,64:]*sk[:,:,64:]).sum(-1)
        values=tr.cat((a,self_score[:,:,None]),-1)/math.sqrt(128)+self.w[f'position.{h}'][self.t,:self.t+1]
        prob=values.softmax(-1)
        last_val=synthetic if dirs is not None and mode=='V' else v[:,-1:]
        msg=prob[:,:,:-2]@v[:,:-1]+prob[:,:,-2:-1]*last_val+prob[:,:,-1:]*sv
        return F.linear(msg,self.w[tag+'o'])
    def run(self,which,h,mode,dirs=None):
        x=self.start
        for l in range(2):
            if which>l: x=self.bases[1];continue
            z=x
            for i in range(2):
                if which<0 or (which==l and i==h): z=z+self.attend(x,l,i,mode,dirs)
                elif which==l: z=z+self.writes[l,i]
                else: z=z+self.attend(x,l,i)
            x=self.feed(z,l)
        if dirs is not None: return (self.decode(x,True)/T).softmax(-1)[...,0]
        return self.decode(x).squeeze(1)

def score(m,sites):
    store={key:tr.empty(len(sites),2,len(LABELS)) for key in ARMS};g=rng(SEED)
    dirs={f'L{l}H0.{c}':F.normalize(tr.randn(64,n,generator=g),dim=1) for l in range(2) for c,n in [('V',128),('K',64)]}
    stress={k:tr.empty(len(sites),64) for k in dirs}
    errs=defaultdict(float); bylen=defaultdict(list)
    for r,(_,t,_,_) in enumerate(sites):bylen[t].append(r)
    def check(k,x):errs[k]=max(errs[k],maxabs(x))
    for t,inds in sorted(bylen.items()):
        for start in range(0,len(inds),48):
            ix=inds[start:start+48]; raw=tr.tensor([m.encode(sites[r][3][:-2]+pron+'的') for r in ix for pron in '你我'])
            calc=Recompute(m,raw); cache={}; stock=m.forward(raw,cache).exp()[:,-1]; copy=cache['copy'][:,-1]
            stock.scatter_add_(1,raw,-copy); stock/=stock.sum(1,keepdim=True)
            check('uncopied stock endpoint',calc.orig.softmax(-1)-stock)
            base=measure(calc.orig,m);store['base'][ix]=base.view(len(ix),2,-1)
            check('full VKU vs donor logits',calc.run(-1,0,'VKU')-twin(calc.orig))
            allcut=calc.run(-1,0,'cut'); check('allcut logit null',allcut-twin(allcut));store['allcut'][ix]=measure(allcut,m).view(len(ix),2,-1)
            for l in range(2):
                for h in range(2):
                    for mode in MODES:
                        key=f'L{l}H{h}.{mode}'; z=calc.run(l,h,mode)
                        store[key][ix]=measure(z,m).view(len(ix),2,-1)
                        if key in dirs:
                            delta=calc.run(l,h,mode,dirs[key])-base[:,3:4]
                            stress[key][ix]=(delta[::2]-delta[1::2])/2
    for k,v in store.items():
        check('N=OGS',v[...,0]-v[...,1:4].prod(-1));assert tr.isfinite(v).all()
    print('own computation maximum errors',dict(errs)); assert max(errs.values())<1e-10
    return store,stress

def compare(sites,store,stress):
    # Every header is rebuilt from the card; blanks expected ONLY at excluded lag-6 sites.
    names=['seed','t','native','prefix']
    values=[]; blank=[]; short=tr.tensor([t<6 for _,t,_,_ in sites]); no=tr.zeros_like(short)
    for key in ARMS:
        for j,pron in enumerate('你我'):
            for i,c in enumerate(LABELS[:17 if key=='base' else 4]):
                names.append(f'{key}:{pron}:{c}');values.append(store[key][:,j,i]);blank.append(short if key.endswith('6') else no)
    with gzip.open(P/'sites.tsv.gz','rt') as f:
        reader=csv.reader(f,delimiter='\t');head=next(reader);assert len(head)==len(names) and set(head)==set(names) and head[:4]==names[:4]
        order=[names.index(c)-4 for c in head[4:]]; rows=[]
        for (j,t,src,p),row in zip(sites,reader,strict=True):
            assert row[:4]==[str(FIRST+j),str(t),src,p.replace('\n','⏎')]
            rows.append([float(s) if s else math.nan for s in row[4:]])
    seen=tr.tensor(rows);expected=tr.stack(values,1)[:,order]; holes=tr.stack(blank,1)[:,order]
    assert tr.equal(tr.isnan(seen),holes); err=maxabs((seen-expected)[~holes]); assert err<1e-10
    print('sites.tsv.gz shapes',tuple(seen.size()),'source/prefix IDs exact, numeric cells',int((~holes).sum()),'correct blank cells',int(holes.sum()),'worst absolute discrepancy',err)
    with open(P/'directions.tsv') as f:
        reader=csv.reader(f,delimiter='\t');assert next(reader)==['head','channel','random_draw','mean_S_transfer']; data={}
        for h,c,j,v in reader:
            key=(h+'.'+c,int(j));assert key not in data;data[key]=float(v)
    mk={(k,j):float(v) for k,d in stress.items() for j,v in enumerate(d.mean(0))};assert mk.keys()==data.keys()
    err=max(abs(mk[k]-data[k]) for k in mk); assert err<1e-10
    print('directions.tsv all',len(mk),'same-length random direction outputs match, max error',err)

def author_gates(m,ids,sites,log):
    # In addition to the independent rerun, verify the two implementation-specific roundoff records
    # using author's functions, without invoking its main or writing ANYTHING in its directory.
    api=runpy.run_path(str(P/'analyze.py')); obj=api['Paired'];gl=obj.run.__globals__
    gl.update(m=m,W=m.W,panel=m.encode(PRIMARY),wide=m.encode(PRIMARY+'年花夢人風影'),signs=m.encode('~。，？！\n '))
    times=tr.tensor([t for _,t,_,_ in sites]); pick={int(f(times)) for f in [tr.min,tr.max,tr.median]}
    error=0.;rec=0.;checked=0
    for t in sorted(set(times.tolist())):
        ii=tr.tensor([j for j,s,_,_ in sites if s==t]);
        for sub in ii.split(48):
            a=ids[sub,:t+1].clone();b=a.clone();a[:,-2]=m.id['我'];b[:,-2]=m.id['你']
            if t in pick:
                x,y=api['direct_gate'](tr.cat((a[:2],b[:2])));error=max(error,x);checked+=y;pick.remove(t)
            pair=obj(tr.cat((a,b))); rec=max(rec,maxabs(pair.run(-1,0,'VKU')-api['flip'](pair.z.squeeze(1))))
    print('exact original gates rerun:',checked,'direct_edits',f'{error:.6g}','all_VKU_endpoint',f'{rec:.6g}')
    assert f'direct_edits {error:.6g}' in log and f'all_VKU_endpoint {rec:.6g}' in log and f'on {checked} recipient/head/case rows' in log

@tr.inference_mode()
def main():
    log=review();m=load(threads=1);assert tr.get_num_threads()==1 and m.embed.dtype==tr.float64 and m.embed.device.type=='cpu'
    print('torch',tr.__version__,m.embed.dtype,'CPU threads',tr.get_num_threads())
    ids,sites=replay(m); store,stress=score(m,sites); compare(sites,store,stress)
    # Local measurements only, no weights. Index in increasing seed/position, treatment order 你 then 我.
    tr.save(dict(values=store,null=stress,poem=tr.tensor([j for j,*_ in sites]),t=tr.tensor([t for _,t,_,_ in sites]),mine=tr.tensor([s=='我' for _,_,s,_ in sites]),clean=tr.tensor(['名' not in p for *_,p in sites])), 'measurements.pt')
    print('own result digest',digest(Path('measurements.pt')))
    author_gates(m,ids,sites,log)
    print('weights end',digest(WEIGHT));assert digest(WEIGHT)==WANTED
    print('MODEL AUDIT PASS')
if __name__=='__main__':
    with open('output.txt','w',buffering=1) as out,contextlib.redirect_stdout(out): main()
    print('model audit complete')
