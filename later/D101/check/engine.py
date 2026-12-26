"""D101-v. Local read-only sources. Independent last-state reader + live stock check."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from hashlib import sha256
import math
import torch
from torch.nn.functional import linear
from collections import defaultdict

HOME=Path(__file__).resolve().parent
assert HOME==Path.cwd()
UP=HOME.parent/'20261225-burn-D101'
sys.path.insert(0,str(HOME.parents[1]/'tools'))
from common import WDIR, load
HASH='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PR='38858f6630422f14c5f67f7fe515375b8a27d1a16ef78e051b2d5cfacfce8c09'
UP_PR='d5226de4763f821db37e92e92ecf509fc3987fb315a11c34c55b47dd33556fac'
T=.85
NUM='一二兩三四七十百千萬'
DIG='一二兩三四七'
COUNTERS='個朵盞滴輪片杯句雙'
NOUNS='人花燈淚月葉酒話手'
LEADS=['~'+s for s in ['','我有','你有','還有','只見','看見','給你','留下']]
DIG4='一兩三四'
OTHER='春秋冬夏風雨雪夢'
DETS='這那每幾'

def digest(file):
    return sha256(Path(file).read_bytes()).hexdigest()

def provenance(stage):
    w=digest(Path(WDIR)/'model.safetensors')
    reg=digest(HOME/'PREREG.md')
    pr=digest(UP/'PREREG.md')
    print(stage,'live stock sha256',w,'verifier PREREG',reg,'D101 PREREG',pr)
    assert (w,reg,pr)==(HASH,PR,UP_PR)
    output=(UP/'output.txt').read_bytes()
    original,supp=output.split(b'\n[Supplementary checks')
    assert original.endswith(b'ALL INTEGRITY GATES PASS\n') and supp.endswith(b'SUPPLEMENTARY INTEGRITY GATES PASS\n')
    assert original.count(w.encode())==supp.count(w.encode())==2
    assert original.count(pr.encode())==2 and supp.count(pr.encode())==1
    block=sha256(original).hexdigest()
    assert block.encode() in supp and block in (UP/'AUDIT.md').read_text()
    assert b'QUARANTINE' not in output
    print('registered block',block,'full output',digest(UP/'output.txt'))
    for f in ['PREREG.md','analyze.py','poem.txt','AUDIT.md','audit.py','brief.md','index_line.txt','output.txt','followups.json']:
        sig=digest(UP/f)
        if f in ['PREREG.md','analyze.py','poem.txt','AUDIT.md','audit.py']:
            assert sig.encode() in output
        if stage=='start':print('D101',f,sig,'mtime_ns',(UP/f).stat().st_mtime_ns)
    if stage=='start':
        print('Source chronology checks mtime only, not proof of precommitment')
        ts=[(UP/f).stat().st_mtime_ns for f in ['PREREG.md','analyze.py','poem.txt','AUDIT.md','audit.py','output.txt','brief.md']]
        assert ts==sorted(ts)
    return [digest(UP/f) for f in sorted(UP.iterdir()) if f.is_file()]


def normalized(x):
    return x*torch.rsqrt(x.square().mean(dim=-1,keepdim=True)+.000001)


def logdist(score):
    # unknown is forbidden; temperature after forming the token distribution
    x=score/T
    x[...,1]=-math.inf
    return x.log_softmax(dim=-1)


class Check:
    def __init__(self):
        self.model=load(threads=1)
        self.w=self.model.W
        self.id=self.model.id
        self.v=self.model.vocab
        self.emb=self.rebuild(self.w['descriptors'])
        self.out=self.w['output.word']+self.w['output.meaning'].mm(self.w['descriptors'])
        assert torch.equal(self.out.T,self.model.unembed) and torch.equal(self.emb,self.model.embed)
        assert self.emb.dtype==torch.float64 and self.emb.device.type=='cpu' and torch.get_num_threads()==1
        assert len(self.v)==384 and self.v[1]=='＊'
        self.maxerr=0.;self.n=0;self.anchors=[]
        print('D101-v 2026-12-25 EIM-1 CPU threads=1 float64 384 symbols; masked ＊; T=0.85; stock + independent endpoint calculation')
    def rebuild(self,d):
        return (self.w['input.meaning'].mm(d)+self.w['input.word']).T
    def ids(self,s):
        ans=[self.id[c] for c in s];assert 1 not in ans
        return ans
    def name(self,scores):
        return self.v[scores.argmax().item()]
    def generate(self,seed):
        return self.model.generate('~',n=80,temperature=T,seed=seed)
    def own(self,rows,emb=None):
        # q dot k(prev left, current right) = sum of two attention score arrays;
        # score only last context position for output and combine *unnormalized* masses.
        weights=self.w
        b,t=rows.shape
        x=(self.emb if emb is None else emb)[rows]
        length=x.size(-1)
        def head(h,name,k):
            q1,q2=linear(h,weights[name+'.q']).chunk(2,-1)
            k1,k2=linear(h,weights[name+'.k']).chunk(2,-1)
            same=torch.bmm(q2,k2.mT)
            same[:,:,1:]+=torch.bmm(q1,k1[:,:-1].mT)
            s=same/math.sqrt(length)+weights['position.'+str(k)][:t,:t]
            s.masked_fill_(torch.triu(torch.ones(t,t,dtype=torch.bool),1),float('-inf'))
            return s
        for layer in range(2):
            key=f'layers.{layer}.'
            h=normalized(x)
            for i in range(2):
                name=key+'heads.'+str(i)
                a=head(h,name,i).softmax(dim=-1)
                x=x+linear(a@linear(h,weights[name+'.v']),weights[name+'.o'])
            x=x+linear(linear(normalized(x),weights[key+'first']).relu(),weights[key+'second'])
        x=normalized(x)
        direct=x[:,-1]@self.out+weights['bias'][t-1]
        pointer=head(x,'pointer',2)[:,-1]
        mass=direct.exp().scatter_add(1,rows,pointer.exp())
        return logdist(mass.log()),logdist(direct)
    def sample(self,texts,emb=None):
        # Different grouping from the original. Confirm every stock row against live forward.
        groups=defaultdict(list)
        for txt in dict.fromkeys(texts):
            assert txt[0]=='~' and len(txt)<=128
            groups[len(txt)].append(txt)
        data={}; nocopy={}
        for seq in groups.values():
            for j in range(0,len(seq),37):
                batch=seq[j:j+37];rows=torch.tensor([self.ids(x) for x in batch])
                lp,no=self.own(rows,emb)
                if emb is None:
                    actual=self.model.forward(rows)[:,-1].clone()
                    actual[:,1]=-math.inf
                    p=(actual/T).softmax(-1)
                    assert (p[:,1]==0).all() and ((p.sum(-1)-1).abs()<1e-12).all()
                    delta=(lp.exp()-p).abs().max().item()
                    self.maxerr=max(self.maxerr,delta);self.n+=len(batch)
                    assert delta<1e-12
                data.update(zip(batch,lp));nocopy.update(zip(batch,no))
        return data,nocopy
    def anchor(self,label,texts):
        # Recreate specifically the originally reported batch-v-single anchor. First row per length vs that row alone.
        groups=defaultdict(list)
        for s in texts:groups[len(s)].append(s)
        def p(txt):
            a=self.model.forward(torch.tensor([self.ids(x) for x in txt]))[:,-1]
            a[:,1]=-math.inf
            return (a/T).softmax(-1)[0]
        d=[(p(ss[:64])-p(ss[:1])).abs().max().item() for ss in groups.values()]
        self.anchors.append((label,len(texts),len(d),max(d)))
    def integrity(self):
        assert torch.equal(self.emb,self.model.embed) and torch.equal(self.model.unembed,self.out.T)
        assert torch.equal(self.rebuild(self.w['descriptors']),self.emb)
        print('Independent reader vs stock: rows',self.n,'max prob error',self.maxerr)
        print('D101 original anchor subgroups',self.anchors)
        n=sum(x[1] for x in self.anchors);m=sum(x[2] for x in self.anchors);d=max(x[3] for x in self.anchors)
        print('D101 batch-v-single stock spot check across',n,'rows:',m,'sentinels; max_abs_probability_gap='+format(d,'.4g'))
        assert n==3800 and m==22 and d<1e-11
