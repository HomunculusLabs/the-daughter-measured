"""D147 exploratory appendix only; see EXPLORATORY.md. dpy extra.py after analyze.py."""
import sys
sys.dont_write_bytecode=True
import csv,io,contextlib
from pathlib import Path
from sampling import start,end,REG,FILE,sha,check,FIRST,RESERVE,t,T,Daughter,readbank

class VocabOnly(Daughter):
    def _scores(self,x,name,index):
        if name=='pointer':return x.new_full((x.size(0),x.size(1),x.size(1)),-t.inf)
        return super()._scores(x,name,index)

def kl(y):return (y[:,:1]*(y[:,:1]/y).log()).sum(-1)
def renorm(y):return y/y.sum(-1,keepdim=True)
def f(x):return f'{x:.5f}'
def run():
    prior=sha(REG);m=start();d=m.id['次'];c=m.id['貓'];w=m.W
    print('EXPLORATORY D147 extra.py',sha(__file__),'plan after results',sha('EXPLORATORY.md'))
    base=Path('output.txt').read_text()
    assert sha('slots.tsv') in base and sha(FILE) in base and prior in base
    bank=readbank(m)
    idx=(bank==d).long().argmax(1);seen=(bank==c).cumsum(1).gather(1,idx[:,None]).squeeze(1)
    loc=((idx>0)&(idx<bank.shape[1]-1)&(seen==0)&(t.arange(len(bank))>=RESERVE)).nonzero().flatten()
    after=bank[loc,idx[loc]+1];assert not (after==d).any()
    with open('slots.tsv') as stream:
        rows=[r for r in csv.DictReader(stream,delimiter='\t') if r['donor']=='次' and r['bank']=='first']
    desc=w['descriptors'];v=w['input.word'][:,d];resident=w['input.word'][:,c]
    drop=w['input.meaning'][:,58]*(desc[58,desc[58]<=.3].mean()-desc[58,d]);coef=(v@drop)/(drop@drop);parallel=coef*drop
    print('norm resident %.7f donor %.7f tag58 deletion %.7f; projection coefficient on deletion %+.5f; cosine %+.5f'%(resident.norm(),v.norm(),drop.norm(),coef,parallel.norm()/v.norm()*coef.sign()))
    contributions={'real':None,'cat':None,'card':0.,'add':v,'parallel58':parallel,'orthogonal58':v-parallel}
    print('parallel58 + orthogonal58 = own input. Parallel is along the vector change caused by deleting the input quantity tag. Other columns fixed.')
    assert (parallel@(v-parallel)).abs()<1e-12
    elig=t.tensor([i not in (c,d,1) for i in range(384)])
    focus=t.tensor([m.id['。'],m.id['年']]);rest=elig.clone();rest[focus]=False
    other=elig & (desc[59]<=.3) & t.tensor([a.isalpha() for a in m.vocab])
    for label,cls in [('ON',Daughter),('OFF',VocabOnly)]:
        expected=[r for r in rows if r['mode']==label]
        assert [int(r['seed'])-FIRST for r in expected]==loc.tolist() and [int(r['t']) for r in expected]==idx[loc].tolist()
        assert all(m.vocab[int(y)]==x['next'].replace('⏎','\n').replace('␣',' ') for y,x in zip(after,expected))
        P=t.empty(len(loc),len(contributions),384)
        for k,(name,move) in enumerate(contributions.items()):
            weights=dict(w)
            if move is not None:
                weights['descriptors']=desc.clone();weights['descriptors'][:,c]=desc[:,d]
                weights['input.word']=w['input.word'].clone();weights['input.word'][:,c]+=move
            z=cls(weights,dict(config=m.c,vocab=m.vocab))
            for size in idx[loc].unique().tolist():
                sel=idx[loc]==size;seq=bank[loc[sel],:size+1].clone();assert (seq[:,-1]==d).all()
                if name!='real':seq[:,-1]=c
                y=z.forward(seq)[:,-1];y[:,1]=-t.inf
                P[sel,k]=(y/T).softmax(-1)
        logp=P.gather(-1,after[:,None,None].expand(-1,len(contributions),-1)).squeeze(-1).log()
        q=renorm(P[:,:,elig]);cost=kl(q)
        coarse=renorm(t.cat((P[:,:,focus],P[:,:,rest].sum(-1,keepdim=True)),dim=-1))
        residual=kl(renorm(P[:,:,rest]));weighted=coarse[:,:1,2]*residual
        check(label+' KL chain',float((cost-kl(coarse)-weighted).abs().max())<1e-10,'partition 。 / 年 / rest')
        h=logp[:,2]-logp[:,1];a=logp[:,3]-logp[:,2];net=logp[:,3]-logp[:,1]
        original=t.tensor([[float(row[k]) for k in ('catKL','cardKL','addKL','card-cat','add-card')] for row in expected])
        got=t.stack([cost[:,1],cost[:,2],cost[:,3],h,a],1)
        error=float((got-original).abs().max());check(label+' literal first-次 scores and selection',error<1e-9,'n',len(loc),'max delta vs rounded slots.tsv %.3e'%error)
        hurt=h<0
        print('EXTRA',label,'of',int(hurt.sum()),'card-hurt cases, helped by add',int((hurt&(a>0)).sum()),'at least restored to stock 貓',int((hurt&(net>=0)).sum()))
        print('EXTRA',label,'initial cardKL',f(cost[:,2].mean()),'coarseKL',f(kl(coarse)[:,2].mean()),'share %.2f%%'%(100*kl(coarse)[:,2].mean()/cost[:,2].mean()),'weighted residual KL',f(weighted[:,2].mean()))
        for key,take in [('except 。年',rest),('except signs & row59',other)]:
            z=kl(renorm(P[:,:,take])).mean(0)
            print('EXTRA renormalized both',label,key,'cat,card,add KL',*(f(x) for x in z[1:4]),'G %+.5f'%(z[2]-z[1]),'D %+.5f'%(z[2]-z[3]))
        for j,key in enumerate(contributions):
            print('EXTRA vector',label,key,'KL',f(cost[:,j].mean()),'Hgain over card %+.5f'%((logp[:,j]-logp[:,2]).mean()),'年 %.2f%% 。 %.2f%%'%(100*coarse[:,j,1].mean(),100*coarse[:,j,0].mean()))
    end(m,prior)
    print('Exploratory diagnostics only; registered D147 verdict unchanged.')
if __name__=='__main__':
    out=Path('output.txt');digest=sha(out)
    assert out.read_text().splitlines()[-1].startswith('VERDICT D147 ')
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf):run()
    assert digest==sha(out)
    with out.open('a') as f:print('\nPost-results appendix. Main output SHA256',digest,file=f);f.write(buf.getvalue())
    print(buf.getvalue())
