"""D123-v. Run from this folder with campaign dpy. No D123 code imported or invoked."""
import sys
sys.dont_write_bytecode=True
import os, time, re, json, random, gzip, hashlib, math, unicodedata, warnings, itertools, collections
from pathlib import Path
warnings.filterwarnings('ignore',message='Failed to initialize NumPy')
ROOT=Path.cwd()
assert ROOT.name=='20261227-burn-D123-v' and ROOT==Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]))
from tools.common import load, WDIR, torch as t
D=ROOT.parent/'20261227-burn-D123'
P=ROOT.parent/'20261225-wave7-D53/poems.jsonl.gz'
A=ROOT.parent/'20261225-burn-D75-v/bare.json'
WT=Path(WDIR)/'model.safetensors'
CFG=Path(WDIR)/'config.json'
LOG=(D/'output.txt').read_text()
D75=(ROOT.parent/'20261225-burn-D75/output.txt').read_text()
start=time.monotonic()
def note(*parts):
    print(*parts,flush=True,file=out)
def step(*parts):
    print(*parts,'elapsed %.1f'%(time.monotonic()-start),flush=True);note(*parts)
def digest(path):
    with path.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def pin():
    return {path:digest(path) for path in [WT,CFG,A,P,ROOT/'PREREG.md',ROOT/'analyze.py',ROOT/'adjudicate.py',ROOT/'SUPPLEMENT.md',*sorted(D.iterdir())]}
def check_pins():
    h=pin()
    for p,v in h.items():
        note(p.parent.name,p.name,v)
        if p in [WT,CFG,A,P] or (p.parent==D and p.name in ('PREREG.md','SUPPLEMENT.md','analyze.py','supplement.py','pairs.jsonl.gz')):
            assert LOG.count(v)>=2, p
    assert h[WT]=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert h[ROOT/'PREREG.md']=='6036c479afbda858501f55e2135a114a564fb23b57344e9b84fb1db802fc72ba'
    assert 'FAIL' not in LOG and 'D123 SUPPLEMENT COMPLETE' in LOG
    for nm in ('PREREG.md','analyze.py','pairs.jsonl.gz','SUPPLEMENT.md','supplement.py','output.txt','brief.md'):
        note('mtime_ns',nm,(D/nm).stat().st_mtime_ns)
    assert all((D/a).stat().st_mtime_ns<(D/b).stat().st_mtime_ns for a,b in itertools.pairwise(('PREREG.md','analyze.py','pairs.jsonl.gz','SUPPLEMENT.md','supplement.py','output.txt','brief.md')))
    return h

def han(z): return unicodedata.name(z,'').startswith('CJK UNIFIED IDEOGRAPH-')
def strip(s): return ''.join(filter(han,s))
base=53000001
bins=['2-4','5-7','8-9','10-11','12-20','comma','multistop']
grid=(*range(2,13),14,16)
short='natural_2-4';long='natural_12-20'
ends=(short,long,'Q3','Q16','M3')
extra=ends[:4]

def material():
    # Enumerate every possible closing stop in the window, independently of how earlier slots were parsed.
    with gzip.open(P,'rt') as f: pages=list(map(json.loads,f))
    bare=json.loads(A.read_text())
    assert len(pages)==290000 and len(bare)==2048
    assert all(len(s)==81 and s[0]=='~' for s in itertools.chain(pages,bare))
    assert set(''.join(pages)) <= set(model.vocab)-{'＊'}
    for seq,first,ids in [(pages,base,[1,77,2047,4801,77514,237751]),(bare,7500001,[11,251,1023])]:
        for i in ids:assert seq[i]==model.generate('~',80,temperature=.85,seed=first+i)
        note('stock replay temperature 0.85 prompt ~ draws 80 archive rows',len(seq),'seeds',[first+i for i in ids],'all exact')
    poem=model.generate('~',80,temperature=.85,seed=20261227)
    assert poem==(D/'poem.txt').read_text() and poem.replace('\n','⏎').replace(' ','␣') in LOG
    note('poem.txt exact stock 20261227',poem.replace('\n','⏎'))
    first={}  # key -> seed, prefix, position of X
    for k in (3,5,8,16):
        first['anchor'+str(k)]=[(7500001+i,'~'+w[:8]+'。~'+w[8:8+k]+'。',10) for i,w in enumerate(map(strip,bare[:1024]))]
    options=[[] for _ in bins]
    ht=set(model.vocab[i] for i in lex); hm=ht|{'。'}; hc=ht|{'，',' '}
    assert len(ht)==376
    tab={n:idx for idx,b in enumerate(bins[:5]) for n in range(int(b.split('-')[0]),int(b.split('-')[1])+1)}
    pat=re.compile('(?<=。)[~\n]')
    for i in range(2048,len(pages)):
        s=pages[i]; found=set()
        for match in pat.finditer(s):
            j=match.start(); seq=s[j+1:j+22]
            if not seq or seq[0] not in ht:continue
            for close in re.finditer('。',seq):
                k=close.start()
                if k<2 or seq[k-1] not in ht:continue
                subset=set(seq[:k])
                if subset<=ht:idx=tab[k]
                elif k<12:continue
                elif subset<=hc:idx=5
                elif subset<=hm:idx=6
                else:continue
                if idx not in found:
                    options[idx].append((i,j,k)); found.add(idx)
    sel=random.Random(123027)
    for bucket,eligible in zip(bins,options):
        choose=sorted(sel.sample(eligible,min(640,len(eligible))))
        assert len(set(i for i,j,k in choose))==len(choose)
        first['natural_'+bucket]=rows=[(base+i,pages[i][:j+k+2],j) for i,j,k in choose]
        tn=sum(s[j]=='~' for seed,s,j in rows)
        msg=f'eligibility {bucket} poems {len(eligible)} selected {len(rows)} origin_T {tn} origin_N {len(rows)-tn}'
        assert msg in LOG,msg
        note(msg)
    first['moveX']=[];first['truncate']=[]
    for seed,s,j in first[long]:
        lead=s[:j-1]; cue=s[j-1:j+1]; suffix=s[j+1:]
        first['truncate'].append((seed,lead+cue+suffix[-4:],j))
        first['moveX'].append((seed,lead+suffix[:-4]+cue+suffix[-4:],len(s)-5))
    reserve=[]
    for a in range(0,2048,2):
        ribbon=strip(pages[a+1])[:24]
        if len(ribbon)==24:reserve.append((base+a,pages[a][:8+len(reserve)%33],ribbon))
        if len(reserve)==512:break
    assert len({s+i for s,_,_ in reserve for i in (0,1)})==1024
    note('reserve 2048; disjoint pairs',len(reserve),'Han ribbon length 24. Q keeps all; M keeps first 8 then k from end. History 8..40. Grid',grid)
    for k in grid:
        for mode in 'QM':
            rows=[]
            for seed,h,r in reserve:
                left=h+(r[0:24-k] if mode=='Q' else r[0:8]); text=left+'。~'+r[-k:]+'。'
                rows.append((seed,text,len(left)+1))
            first[mode+str(k)]=rows
    assert first.pop('M16')==first['Q16']
    return first

# Independent bilinear implementation. Order [all newline contexts; all tilde contexts].
# L0 scores computed from vocab-by-vocab tables. Predecessor and current logits
# are computed separately, and shifted in score space. Pool first; then apply OV.
def scale(x): return (1.e-6+x.square().sum(-1)/x.size(-1)).rsqrt().unsqueeze(-1)
def unit(x): return x*scale(x)
def FF(x,l):
    a=t.nn.functional.linear(unit(x),w['layers.%d.first'%l]).clamp_min(0)
    return t.nn.functional.linear(a,w['layers.%d.second'%l])
def build():
    global model,w,lex,inp,vec,normed,nt,vo,qk,look
    t.set_default_dtype(t.float64);t.set_grad_enabled(False)
    model=load(threads=1);w=model.W
    assert t.get_num_threads()==1 and os.nice(0)>=15 and model.embed.device.type=='cpu' and model.embed.dtype==t.float64
    note('model CPU threads',t.get_num_threads(),'nice',os.nice(0),'dtype',model.embed.dtype)
    lex=[i for i,c in enumerate(model.vocab) if han(c)]; nt=model.encode('\n~')
    assert len(lex)==376 and all(model.vocab[i] in '。？！~\n ，＊' for i in range(len(model.vocab)) if i not in lex)
    note('lexical reference: 376 Han, token order for rows and output columns N T',nt)
    def matrix(side):return w[side+'.word'].T + w['descriptors'].T @ w[side+'.meaning'].T
    inp=matrix('input');vec=matrix('output');normed=unit(inp)
    vo={};qk={};look={}
    for l,h in itertools.product((0,1),repeat=2):
        name=f'layers.{l}.heads.{h}.'
        vo[l,h]=(w[name+'o'] @ w[name+'v']).T
        for half in [0,1]:
            sl=slice(64*half,64*(1+half))
            qk[l,h,half]=mat=w[name+'q'][sl].T @ w[name+'k'][sl] / math.sqrt(inp.size(-1))
            if l==0:look[h,half]=normed@mat@normed.T
    # Check that the distance cell is actually invariant along the diagonal used by the original clamp.
    for d in [4,17]: assert w['position.0'].diagonal(-d).unique().numel()==1

def delta(x):
    a,b=x.chunk(2);return a-b
def equalize(a):
    u,v=a.chunk(2);return t.cat([(u+v)*.5]*2,dim=0)
def splitlogits(x):return unit(x)@vec.T+w['bias'][0]
def ratio(x):
    z=unit(x)@vec[nt].T+w['bias'][0,nt]
    return z[:,0]-z[:,1]
def heads(y):
    # Compute L1 final query with unshifted hidden-state operands and two bilinear maps.
    batch,L,_=y.shape; a=y[:,-1:]; out=[]
    for i in [0,1]:
        prev=(a@qk[1,i,0]@y.transpose(1,2))[:,0,:-1]
        same=(a@qk[1,i,1]@y.transpose(1,2))[:,0]
        score=t.nn.functional.pad(prev,(1,0))+same+w[f'position.{i}'][L-1,:L]
        out.append((score.softmax(1)[:,None]@y)[:,0]@vo[1,i])
    return out

def reference(ids,j,cut):
    # Check against unmodified stock returned probabilities, removing the mass scattered by the pointer.
    fun=model._scores
    def change(x,name,i):
        ans=fun(x,name,i)
        if name=='layers.0.heads.0':ans[t.arange(len(j)),-1,j]=-t.inf
        return ans
    try:
        if cut:model._scores=change
        cache={}; stock=model.forward(ids,cache)[:,-1].exp()
    finally:model._scores=fun
    mass=cache['copy'][:,-1]; prob=stock.scatter_add(1,ids,-mass)/(1-mass.sum(1,True))
    return prob

worst=collections.defaultdict(float)
def record(k,v):
    d=float(v.abs().max());assert d<1e-9,(k,d)
    worst[k]=max(worst[k],d)

def run(block,full=False,stock=False,anc=False):
    n=len(block); L=len(block[0][1]); b=t.arange(n*2)
    ids=t.tensor([model.encode(s) for _,s,j in block]).repeat(2,1)
    j=t.tensor([j for _,s,j in block]*2);assert (ids[b,j-1]==model.id['。']).all() and (ids[:,-1]==model.id['。']).all() and not (ids==1).any()
    ids[b,j]=t.tensor(nt).repeat_interleave(n)
    assert (ids[:n]!=ids[n:]).sum()==n
    tok=normed[ids]; result={};bonus={}; att=[];z0=[]
    future=t.ones((L,L),dtype=t.bool).triu(1)
    for i in [0,1]:
        cur=look[i,1][ids[:,:,None],ids[:,None,:]]
        prev=look[i,0][ids[:,:,None],ids[:,None,:-1]]
        raw=cur+t.nn.functional.pad(prev,(1,0))+w[f'position.{i}'][:L,:L]
        prob=raw.masked_fill(future,-t.inf).softmax(-1)
        att.append(prob[:,-1]); z0.append((prob@tok)@vo[0,i])
    a=att[0]; result['Bweight_N'],result['Bweight_T']=a[b,j].chunk(2)
    before=inp[ids]+z0[0]+z0[1]; layer0=FF(before,0)
    hist=before[:,:-1];past=layer0[:,:-1]
    for mode in (['1'] if anc else (['1','0','ctrl','near','far'] if full else ['1','0'])):
        if mode=='1': hb=z0[0][:,-1];now=before[:,-1]; ff=layer0[:,-1]
        else:
            # Set a selected attention weight to zero or multiply by exp(change), then recondition.
            a2=a.clone()
            if mode=='0':a2[b,j]=0
            elif mode=='ctrl':a2[b,j-1]=0
            else:
                d={'near':4,'far':17}[mode]; pos=w['position.0']
                a2[b,j]*=t.exp(pos[d,0]-pos[L-1,j])
            hb=((a2/a2.sum(1,True))[:,None]@tok)[:,0]@vo[0,0]
            now=inp[ids[:,-1]]+z0[1][:,-1]+hb;ff=FF(now,0)
        factorial=mode in ('1','0')
        for tie in (['none','past','current','all'] if full and factorial else ['none']):
            early=hist+(equalize(past) if tie in ('all','past') else past)
            last0=now+(equalize(ff) if tie in ('all','current') else ff)
            l10,l11=heads(unit(t.cat((early,last0[:,None]),1)))
            base1=last0+l10
            for enabled in ([True,False] if factorial and tie in ('none','all') else [True]):
                cond=mode+str(int(enabled)); pre=base1+l11 if enabled else base1
                m1=FF(pre,1); final=pre+m1; diff=delta(ratio(final))
                if tie=='none':
                    result['G'+cond]=diff
                    if not factorial:continue
                    # Compute from normalized probabilities, including sum of Han entries, not a logit difference.
                    probs=splitlogits(final).softmax(1); lp=probs[:,nt].log()
                    ref=probs[:,lex].sum(1,True).log(); rr=lp-ref
                    result['RN'+cond],result['RT'+cond]=delta(rr).unbind(1)
                    record('decomposition',diff-delta(rr[:,0]-rr[:,1]))
                    if enabled:
                        result['F'+mode+'_atN'],result['F'+mode+'_atT']=(lp[:,0]-lp[:,1]).chunk(2)
                        for idx,arm in enumerate('NT'):
                            for col,sign in enumerate('NT'):
                                bonus['link'+mode+arm+sign]=rr.chunk(2)[idx][:,col]
                                bonus['prob'+mode+arm+sign]=probs.chunk(2)[idx][:,nt[col]]
                                if mode=='1':result['P'+sign+'_at'+arm]=bonus['prob'+mode+arm+sign]
                        if stock:record('stock' if mode=='1' else 'stock cut',reference(ids,j,mode=='0')-probs)
                    if cond=='11':
                        result['RgN'],result['RgT']=delta(lp-probs[:,lex].log().mean(1,True)).unbind(1)
                        c=scale(final);dirn=vec[nt[0]]-vec[nt[1]]
                        for name,term in zip(('L0H0','L0H1','M0','L1H0','L1H1','M1'),(hb,z0[1][:,-1],ff,l10,l11,m1)):
                            result['pr_'+name]=delta(term*equalize(c))@dirn
                        result['pr_norm']=delta(equalize(final)*c)@dirn
                        record('projected',sum(v for k,v in result.items() if k.startswith('pr_'))-diff)
                if full and factorial:
                    if tie in ('none','all'):
                        prefix='M'+cond+'_'+str(int(tie=='none'))
                        result[prefix+'1']=diff; result[prefix+'0']=delta(ratio(pre+equalize(m1)))
                    else:result[tie+cond]=diff
                    if cond=='11' and tie in ('none','past'):
                        # Keep recipient residual fixed, then score each of the two donors on both recipients.
                        donated=[]
                        for donor in l11.chunk(2):
                            x=base1+donor.repeat(2,1)
                            donated.append(t.stack([ratio(x+FF(x,1)),ratio(x+m1)],1))
                        effects=donated[0]-donated[1]
                        result['paste_'+tie+'_live'],result['paste_'+tie+'_freeze']=equalize(effects)[:n].unbind(1)
    if not anc:
        def factor(p):return result[p+'11']+result[p+'00']-result[p+'10']-result[p+'01']
        result['I']=factor('G');result['H']=result['G11']-result['G10'];result['B']=result['G11']-result['G01']
        for k in ['H','B']:result[k+'avg']=result[k]-.5*result['I']
        result['B_T']=result['F0_atT']-result['F1_atT'];result['B_N']=result['F1_atN']-result['F0_atN']
        if full:
            result['ctrlB']=result['G11']-result['Gctrl1']
            for bh in ['11','00','10','01']:result['mint'+bh]=factor('M'+bh+'_')
            result['m0int']=result['G11']-result['current11']-result['past11']+result['M11_01']
    return {k:v.tolist() for k,v in result.items()},{k:v.tolist() for k,v in bonus.items()}

def replay(panels):
    data={}; aux={}; used=0
    for key,rows in panels.items():
        ag=key.startswith('anchor'); outputs={};extraout={}; seen=set()
        buckets=collections.defaultdict(list)
        for i,(seed,s,j) in enumerate(rows):
            assert seed not in seen and s[j] in '~\n' and len(s)<=128 and len(s)-j-2>=2
            seen.add(seed);buckets[len(s)].append(i)
        for L,ids in sorted(buckets.items()):
            for startidx in range(0,len(ids),32):
                part=ids[startidx:startidx+32]
                ref=startidx==0 and (ag or (key in ends and L in (min(buckets),max(buckets))))
                got,exp=run([rows[i] for i in part],full=key in ends,stock=ref,anc=ag)
                if ref:used+=len(part)
                for store,d in [(outputs,got),(extraout,exp)]:
                    for field,values in d.items():
                        if field not in store:store[field]=[None]*len(rows)
                        for i,v in zip(part,values):store[field][i]=v
        z={k:t.tensor(v) for k,v in outputs.items()}
        if ag:
            for tag,word,prefix in [('11','stock','G'),('10','off','H-off')]:
                value=f'{z["G"+tag].mean():+.5f}';k=key[6:]
                assert f'k={k} {word} Gvoc={value}' in D75 and f'{prefix}={value}' in LOG
                note('D75 k='+k,word,'n',len(rows),'G='+value,'PASS')
        else:
            data[key]=z;aux[key]={k:t.tensor(v) for k,v in extraout.items()}
            if key in ends or key in ['Q12','M12','moveX']:step('replayed',key,len(rows),'G%+.5f'%z['G11'].mean())
    note('paired contexts checked via stock (pointer subtracted)',used,'max residuals',dict(worst))
    return data,aux

def check_export(panels,data):
    # Open measurements for the first time after independent reconstruction.
    records=collections.defaultdict(list)
    with gzip.open(D/'pairs.jsonl.gz','rt') as f:
        for row in map(json.loads,f):records[row['panel']].append(row)
    assert set(data)==set(records)
    total=cells=patch_n=main_n=0;maxerr=mainerr=patcherr=0.
    meta={'panel','seed','j','end','k','origin','prior'}
    for key,tab in data.items():
        r=records[key];sources=panels[key];assert len(r)==len(sources)
        first=set();total+=len(r)
        for ix,(row,(seed,s,j)) in enumerate(zip(r,sources)):
            assert set(row)==meta|set(tab),(key,meta|set(tab)-set(row),set(row)-set(tab)-meta)
            prior='。~' in s[:j-1] or '。\n' in s[:j-1]
            assert (row['seed'],row['j'],row['end'],row['k'],row['origin'],row['prior'])==(seed,j,len(s)-1,len(s)-j-2,s[j] if key.startswith('natural') else '-',int(prior)),(key,row['seed'],seed,j)
            if key in extra and len(s) not in first:first.add(len(s));patch_n+=1
        if key in extra:main_n+=len(r)
        inds=[];lengths=set()
        for i,row in enumerate(r):
            if row['end'] not in lengths:inds.append(i);lengths.add(row['end'])
        for k,tensor in tab.items():
            dif=(tensor-t.tensor([row[k] for row in r])).abs();mx=float(dif.max());cells+=len(r)
            assert mx<5.01e-11,(key,k,mx)
            maxerr=max(maxerr,mx)
            if key in extra:
                if k in ('G11','G01','RN11','RN01','RT11','RT01'):mainerr=max(mainerr,mx)
                if k.startswith(('M11_','paste_')) or k in ['past11','current11']:patcherr=max(patcherr,float(dif[inds].max()))
    step('pairs.jsonl.gz all metadata and numeric fields PASS; panels',len(records),'rows',total,'numeric cells',cells,'max abs',f'{maxerr:.4e}')
    note('supplement cross-check vs our arithmetic: G,R',main_n,f'{mainerr:.3e}','MLP tie and transplant',patch_n,f'{patcherr:.3e}')
    assert f'paired pages {main_n} worst absolute error {mainerr:.3e}' in LOG and f'paired pages {patch_n} worst absolute error {patcherr:.3e}' in LOG

def main():
    snapshot=check_pins(); build();assert (w['bias']==w['bias'][0]).all()
    step('D123-v read-only replay, registration fixed; source hashes and chronology PASS')
    panels=material();step('eligibility reconstructed')
    data,aux=replay(panels);check_export(panels,data)
    from adjudicate import evaluate,ci,txt
    evaluate(panels,data,aux,note,LOG,D)
    # Unscored check from SUPPLEMENT.md after scored analyses. Replace history only, not the donor ribbon.
    slim=[]
    for seed,s,j in panels['Q16']:
        z='~'+s[j-9:]; assert z[9:11]=='。~' and len(z)==28
        slim.append((seed,z,10))
    stripped=t.tensor([x for i in range(0,len(slim),32) for x in run(slim[i:i+32],anc=True)[0]['G11']])
    q=data['Q16']['G11']; note('Post hoc, same',len(slim),'donors k=16 stripped',txt(ci(stripped,True)),'Q16',txt(ci(q,True)),'paired stripped minus Q16',txt(ci(stripped-q,True)))
    assert snapshot==pin()
    step('D123-v END hashes unchanged',snapshot[WT], 'original registration',snapshot[D/'PREREG.md'])
if __name__=='__main__':
    with open('output.txt','w') as out:main()
