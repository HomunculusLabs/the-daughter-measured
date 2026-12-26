"""D66-repl-v. Independent fit/scan, CPU only via dpy, from this folder.
Only direct inputs to estimation: stock weights & config. Results compared to files after computation.
"""
import sys
sys.dont_write_bytecode=True
import warnings
warnings.filterwarnings('ignore',message='Failed to initialize NumPy')
from pathlib import Path
from hashlib import sha256
from collections import Counter
from contextlib import redirect_stdout
from time import monotonic
import math, csv, re, unicodedata, json
here=Path(__file__).resolve().parent
assert here==Path.cwd() and here.name=='20261225-burn-D66-repl-v'
root=here.parent
old=root/'20261225-xmas-D66'
rep=root/'20261225-burn-D66-repl'
stock=Path('~/Projects/daughter-eim1/weights/daughter-eim1')
weights=stock/'model.safetensors'
config=stock/'config.json'
reg=rep/'PREREG.md'
whash='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
reghash='a47d5348c11d6f6093d5f27003a53b499dc60c6bd43d8cb6985da300d97ba5b7'
myreg='61968b2892fdc379989f548091305298bf5fa84a7c73445b05bd2baf6d3e6316'
sys.path.insert(0,str(root.parent))
import torch
from tools.common import load
D=torch.float64
torch.set_num_threads(1)

def digest(p): return sha256(p.read_bytes()).hexdigest()
def getrows(p):
    with p.open(encoding='utf-8',newline='') as f: return list(csv.reader(f,delimiter='\t'))[1:]
def check_integrity(label):
    text=(rep/'output.txt').read_text()
    for p,h in [(weights,whash),(config,'36905e2a909714a867c95c0b68c1d2563d7e7048c81532bddb2acd359bc80092'),(reg,reghash),(here/'PREREG.md',myreg)]:
        assert digest(p)==h
        if p.parent!=here:
            for tag in ('START','END'): assert f'{tag} sha256 {p.name} {h} match=True' in text
        print(label,p,h)
    prefix=reg.read_bytes().partition(b'\n## Dated correction')[0]
    v1=sha256(prefix).hexdigest()
    assert v1 in reg.read_text() and text.count(v1)==2
    print(label,'D66-repl v1 prefix',v1,'both receipts verified')
    checks=(rep/'verify.txt').read_text()
    for name in ('brief.md','index_line.txt','output.txt','scan.tsv','rederived.tsv','followups.json'):
        assert f'{name} sha256 {digest(rep/name)}' in checks
    for name in ('independent.py','analyze.py','anchor.py','poem.txt'):
        assert digest(rep/name) in text
    assert digest(old/'alphabet.tsv') in text
    times=[(rep/p).stat().st_mtime_ns for p in ('PREREG.md','independent.py','anchor.py','analyze.py','rederived.tsv','scan.tsv','output.txt','brief.md','verify.txt')]
    assert times==sorted(times)
    print('Target file hashes agree with receipts, prereg predates code and retained results by mtimes. Not proof of blindness.')

def data():
    m=load(threads=1)
    assert torch.get_num_threads()==1
    lex=list(m.vocab)
    assert lex==list(json.loads(config.read_text())['vocab']) and len(set(lex))==len(lex)==384
    bias=m.W['bias']
    assert bias.device.type=='cpu' and bias.size()==(128,384) and not (bias-bias[0]).any()
    counts=torch.exp(bias[0]-bias[0].amin()).round().to(torch.long)-1
    t=counts.tolist()
    tag=m.W['descriptors'][:96]
    # Use row average as a separator rather than importing the D15 file or tag code.
    g=[set(a.nonzero().flatten().tolist()) for a in (tag>tag.mean(dim=1,keepdim=True))]
    han=[i for i,c in enumerate(lex) if unicodedata.name(c,'').startswith('CJK UNIFIED IDEOGRAPH')]
    assert sum(t)==57330 and lex[0]=='~' and t[0]==1689 and [lex[i] for i,x in enumerate(t) if x==0]==['貓','幸'] and len(han)==376
    return m,lex,t,g,han

def fit(t,scale):
    # Model a path with pair compatibility K[a,b] = 1 if the earlier height a >= b.
    # Dense transition matvecs; normalize after each message. Cavity includes site prior once.
    heights=list(map(float,range(1,101)))
    while heights[-1]<20000: heights.append(heights[-1]*1.01)
    h=torch.tensor(heights,dtype=D)
    n=len(t)-2
    K=torch.ones((len(h),len(h)),dtype=D).tril()
    y=torch.tensor(t[2:],dtype=D).unsqueeze(1)
    dx=(y-h).abs()
    sigma=((.0575*h+.0522**2*h**2)*scale).sqrt()
    z1=(.5-dx)/sigma
    z2=(-.5-dx)/sigma
    main=(1-.123-.014)*(torch.special.ndtr(z1)-torch.special.ndtr(z2))
    low=.123*(y<h).to(D)/h
    high=.014*((y>h)&(y<=2*h)).to(D)/h
    prior=h.clamp(max=100.).reciprocal()
    density=(main+low+high)*prior
    def sweep(begin,step,op):
        msg=torch.ones_like(density)
        for k in range(begin,begin+(n-1)*step,step):
            tmp=op.mv(density[k]*msg[k]); msg[k+step]=tmp/tmp.sum()
        return msg
    sides=sweep(0,1,K.T)*sweep(n-1,-1,K)
    marg=sides*density
    probs=torch.stack([((sides*prior)*piece).sum(1)/marg.sum(1) for piece in [low,high]],1)
    def q(w):
        cum=w.cumsum(1); cum=cum/cum[:,-1:]
        return h[torch.stack([(cum<qt).sum(1) for qt in [.5,.05,.95]],1)]
    return torch.column_stack([q(marg),q(sides*prior)]),probs

def labels(quant,p):
    names=['NONE','NONE']
    for q,row in zip(quant.tolist(),p.tolist()):
        sel=int(row[1]>row[0]); channel=('DEFICIT','EXCESS')[sel]
        if q[5]/q[4]>1.5: label='WIDE'
        elif row[sel]<.5: label='in line'
        elif row[sel]<.9: label=channel.lower()+'?'
        else: label=channel+(' solid' if row[sel+2]>=.9 else ' likely')
        names.append(label)
    return names

def join(lex,a):return ''.join(lex[i] for i in sorted(a))
def cuts(pool):
    b=[round(j*len(pool)/8) for j in range(9)]
    return [pool[a:z] for a,z in zip(b,b[1:])]

def compare(lex,t,g,han,Q,pr,labs):
    orig=getrows(old/'alphabet.tsv'); published=getrows(rep/'rederived.tsv')
    prior=getrows(root/'20261224-wave2-D15'/'sheet.tsv')
    assert len(orig)==len(published)==len(prior)==len(lex)
    for i,ch in enumerate(lex):
        shown={'\n':'⏎',' ':'␣'}.get(ch,ch)
        rnames=','.join(str(j) for j,row in enumerate(g) if i in row)
        assert [shown,str(t[i]+1),rnames]==prior[i][:3],(i,ch,rnames,prior[i])
        fix=[str(i+1),shown,str(t[i])]
        end=[labs[i],rnames]
        digits=['']*10 if i<2 else [f'{a:.4g}' for a in Q[i-2].tolist()]+[f'{a:.4f}' for a in pr[i-2].tolist()]
        assert (fix+digits+end)==orig[i][:14]+orig[i][15:],(i,ch,orig[i],digits,end)
        assert fix==published[i][:3] and end==published[i][-2:]
        if i>=2:assert list(map(float,published[i][3:9]))==Q[i-2].tolist()
    published_p=torch.tensor([list(map(float,row[9:13])) for row in published[2:]],dtype=D)
    err=float((published_p-pr).abs().max())
    assert err<1e-11
    print('D66 vs own fit: 384/384 match except untested phrase annotation; D15 count+1 & descriptors match.')
    print(f'Own fit vs replication: labels and all 6 quantiles agree 382/382; {pr.numel()} probabilities worst abs diff {err:.5g}')
    print('Census raw F32 read via stock model:',sum(t),'~',t[0],len(han),'Han; totals',dict(Counter(labs)))
    down={i for i,x in enumerate(labs) if x.startswith('DEFICIT')}; up={i for i,x in enumerate(labs) if x.startswith('EXCESS')}
    judged=[i for i in han if labs[i]!='WIDE']
    assert (down|up)<=set(judged)
    delta={i:float(Q[i-2,3])-t[i] for i in down|up}
    first=down&g[7]; second=down&g[88]
    mass=lambda ids:math.fsum(delta[i] for i in ids)
    print('Deficits',len(down),join(lex,down),'solid',labs.count('DEFICIT solid'),'excess',len(up),join(lex,up))
    print('Doubtful',sum(c.endswith('?') for c in labs),'wide',labs.count('WIDE'),'hand-set',labs.count('NONE'))
    print(f'Losses={mass(down):.8f} -> {mass(down):.1f}, gains={-mass(up):.1f}; 唱={delta[lex.index("唱")]:.1f}')
    print(f'Row 7 {join(lex,g[7])}: {join(lex,first)} {len(first)}/{len(g[7])} vs {len(down-first)}/{len(judged)-len(g[7])} judged Han outside; not {join(lex,g[7]-first)}')
    print('Row 88',join(lex,g[88]),'calls',join(lex,second),'unshared',join(lex,second-first))
    print('row 7 loss of solidity on doubling variance',join(lex,[i for i in first if labs[i].endswith('likely')]))
    totalread=sum(t[i] for i in first)
    print(f'Focal T={totalread} vs omitted S={totalread+mass(first):.1f} differential {mass(first):.1f}/{mass(down):.1f} = {mass(first)/mass(down):.2%}')
    for i in sorted(g[7]):
        print(lex[i],f'T={t[i]} place={Q[i-2,3]:.4f} deficit P={pr[i-2,0]:.8f}, doubled={pr[i-2,2]:.8f}',labs[i])
    return judged,down,up

def stream_scan(g,blocks,values,rng,draws,oldmode):
    # Permutations gathered on a single long random stream, not the target's per-stratum generator loop.
    # Batching, dtype and key order replicate each generator's consumption exactly.
    ids=sum(blocks,[]); n=len(ids)
    mat=torch.tensor([[int(i in tag) for i in ids] for tag in g],dtype=D)
    sizes=mat.sum(dim=1); row_ids=(sizes>=3).nonzero().flatten(); mat=mat[row_ids]
    a=values[[i-2 for i in ids]]
    obs=mat@a
    h=torch.zeros_like(obs,dtype=torch.int64); raw=h.clone()
    eps=1e-12*(sizes[row_ids].unsqueeze(1) if oldmode else 1)
    B=draws if oldmode else 2048
    for start in range(0,draws,B):
        m=min(B,draws-start)
        flat=torch.rand(m*n,dtype=torch.float32 if oldmode else D,generator=rng)
        ix=torch.empty((m,n),dtype=torch.long)
        j=0
        for block in blocks:
            l=len(block)
            piece=flat[j*m:(j+l)*m].view(m,l)
            if oldmode: ix[:,j:j+l]=torch.argsort(piece,dim=-1)+j
            else:
                key,order=torch.sort(piece,dim=-1)
                assert (key.diff(dim=1)>0).all()
                ix[:,j:j+l]=order+j
            j+=l
        for ch in range(a.shape[1]):
            result=torch.mm(a[:,ch].index_select(0,ix.flatten()).view(m,n),mat.T)-obs[:,ch]
            h[:,ch]+=(result>=(-eps[:,ch] if oldmode else -eps)).sum(0)
            raw[:,ch]+=(result>=0).sum(0)
    res=[]
    for ch in range(a.size(1)):
        r={int(k):(int(ct),float(s/sizes[k]),int(ct-strict)) for k,ct,s,strict in zip(row_ids.tolist(),h[:,ch],obs[:,ch],raw[:,ch])}
        res.append(r)
    return res

def checkscans(g,lex,judged,down,up,pr):
    blocks=cuts(judged)
    peeled=[[i for i in b if i not in g[7]] for b in blocks]
    print('eligible eighths',list(map(len,blocks)),'after removing all row 7 without rebucketing',list(map(len,peeled)))
    oldtext=(old/'output.txt').read_text().splitlines()
    print('D66 source lines 438-466 (selected):')
    for line in (438,439,440,455,456,466,670,671): print(line,oldtext[line-1])
    seed=20261225*1000+10
    s=torch.Generator().manual_seed(seed)
    def skip(calls,eq):
        # Old phrase stage consumes a rank in each occupied block, plus gap re-ranking only for >=3 word pairs.
        count=sum(len(b) for b in blocks if calls.intersection(b))+(len(calls) if eq else 0)
        torch.rand(count*20000,dtype=torch.float32,generator=s)
    print('Anchor stream',seed)
    skip(down,True)
    d=stream_scan(g,blocks,pr[:,0:1],s,20000,True)[0]
    p=stream_scan(g,peeled,pr[:,0:1],s,20000,True)[0]
    skip(up,False)
    e=stream_scan(g,blocks,pr[:,1:2],s,20000,True)[0]
    for label,scan,start,end in [('deficit',d,439,454),('peeled',p,456,465),('excess',e,467,478)]:
        passes=sorted(k for k,(ct,_,_) in scan.items() if (1+ct)/20001<.05/96)
        print('Anchor',label,'eligible',len(scan),'passes',passes)
        for pos in range(start,end+1):
            r,u,v=re.search(r'row\s+(\d+).*?mean P (\S+)\s+p (\S+)',oldtext[pos-1]).groups()
            hits,mean,_=scan[int(r)]
            printed=f'{float(torch.tensor(1+hits,dtype=torch.float32)/20001):.5f}'
            assert u==f'{mean:.3f}' and v==printed,(pos,scan[int(r)],u,v,printed)
            if pos<=start+2: print(f'  row {r} {hits}/20000 p={printed}')
        assert passes==([7,88] if label=='deficit' else [])
    print('Old rows at publication precision all match. v1 [7] fails; v2 [7,88] then [] succeeds.',flush=True)
    print('Fresh simulations 400000 per stage, seeds 6602501, 6602502, plus-one')
    new=stream_scan(g,blocks,pr[:,:2],torch.Generator().manual_seed(6602501),400000,False)
    new.extend(stream_scan(g,peeled,pr[:,:1],torch.Generator().manual_seed(6602502),400000,False))
    published=getrows(rep/'scan.tsv')
    assert len(published)==len(g)==96
    for j,(label,scan) in enumerate(zip(('deficit','excess','peeled'),new)):
        for k,row in enumerate(published):
            assert int(row[0])==k and row[1]==join(lex,g[k]&set(judged)) and row[2]==join(lex,g[k]&set(judged)-g[7])
            expect=row[3+j]
            if k not in scan: assert not expect; continue
            assert (scan[k][0]+1)/400001==float(expect),(label,k,scan[k],expect)
        ranked=sorted(scan,key=lambda k:scan[k][0])
        print(label,len(scan),'match; 0.05/96 passes',[k for k in ranked if (scan[k][0]+1)/400001<.05/96],'0.05/192 passes',[k for k in ranked if (scan[k][0]+1)/400001<.05/192])
        for k in ranked:
            if k in (7,88,30) or k in ranked[:3]:
                hits,mean,diff=scan[k]
                print(f'  row {k} mean={mean:.7f} hits={hits}/400000 plus-one p={(1+hits)/400001:.9f} from tolerance vs naive >= {diff}')
    print('All eligible MC rows and exclusions match scan.tsv')

def main():
    start=monotonic()
    print('D66-repl-v audit of runs/20261225-burn-D66-repl vs runs/20261225-xmas-D66')
    check_integrity('START')
    m,v,t,g,han=data()
    generated=m.generate('~',80,temperature=.85,seed=20261225)+'\n'
    assert generated==(rep/'poem.txt').read_text()
    (here/'poem.txt').write_text(generated)
    print('Stock ritual replay seed 20261225 matches. No inferential use.')
    Q,base=fit(t,1.); _,double=fit(t,2.); pr=torch.column_stack((base,double)); labs=labels(Q,pr)
    judged,down,up=compare(v,t,g,han,Q,pr,labs)
    checkscans(g,v,judged,down,up,pr)
    check_integrity('END')
    print('INDEPENDENT CORE OK',f'{monotonic()-start:.2f}s')

if __name__=='__main__':
    with open('core.txt','w',encoding='utf8',buffering=1) as log, redirect_stdout(log): main()
    print('Independent core OK: core.txt')
