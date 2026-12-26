"""Check every stock draw by a teacher-forced pass (first mismatch would
invalidate that poem from there on). Also use the stock cache to check the
full D83 logit ledger by token and against every printed component.
"""
import sys
sys.dont_write_bytecode=True
from audit_model import *

ref=(src/'output.txt').read_text().splitlines()

def precision_gate():
    # Diagnostic ONLY. Match the original matrix shapes and operation order
    # for the floating roundoff report. Not used for the independent estimates.
    seq=Z[:5,:-2]; batch,T=seq.shape; loc=t.arange(T); origin=m.embed[seq]; twin=m.embed[A].expand_as(origin)
    def scores(name,h,r,alt):
        kr=r@w[name+'.k'].T; q=alt@w[name+'.q'].T
        prev=kr[:,:,:D//2]; kr_shift=t.cat([F.pad(prev[:,:-1],(0,0,1,0)),kr[:,:,D//2:]],dim=-1)
        own=t.cat([prev,alt@w[name+'.k'][D//2:].T],-1)
        pos=w[f'position.{h}'][1:T+1]; before=q@kr_shift.transpose(1,2)/math.sqrt(D)+pos[None,:,:T]
        before=before.masked_fill(loc>loc[:,None],-t.inf)
        selfval=(own*q).sum(2)/math.sqrt(D)+pos[loc,loc+1]
        return t.cat([before,selfval.unsqueeze(-1)],-1)
    def rms(x): return x/(x.square().mean(-1,keepdim=True)+1e-6).sqrt()
    for l in range(2):
        r=rms(origin);alt=rms(twin); realout=[];twinout=[]
        for h in range(2):
            name=f'layers.{l}.heads.{h}'
            a=m._scores(r,name,h).softmax(-1); b=scores(name,h,r,alt).softmax(-1)
            v=r@w[name+'.v'].T; v1=alt@w[name+'.v'].T
            realout.append((a@v)@w[name+'.o'].T)
            twinout.append((b[:,:,:T]@v+b[:,:,T:]*v1)@w[name+'.o'].T)
        def after(y):return y+(rms(y)@w[f'layers.{l}.first'].T).relu()@w[f'layers.{l}.second'].T
        origin=after(origin+sum(realout));twin=after(twin+sum(twinout))
    r=rms(origin);alt=rms(twin)
    def parts_of(x,source,logit):
        z=x@m.unembed.T+bias; raw=t.cat([z,logit],2).softmax(-1); v=raw[:,:,:V]
        c=t.zeros_like(v).scatter_add_(2,source[:,None].expand(-1,T,-1),raw[:,:,V:]);return v+c,c,v,z.softmax(-1)
    a=parts_of(r,seq,m._scores(r,'pointer',2)); b=parts_of(alt,F.pad(seq,(0,1),value=A),scores('pointer',2,r,alt))
    errs=[close(x,y) for x,y in zip(a,stock(seq))]
    for j in (0,1,2,7,19,39,58,78):
        xx=F.pad(seq[:,:j+1],(0,1),value=A)
        errs.extend(close(x[:,j],y[:,-1]) for x,y in zip(b,stock(xx)))
    print('Operation-order diagnostic, 5 pages x 8 lengths, maxerr',f'{max(errs):.3g}','D83:',ref[17])
precision_gate()
mat=t.zeros(2,8,3); worst=0.; count=0; mismatches=[]
for j in range(0,n,32):
    ids=Z[j:j+32,:-1].contiguous(); cache={}; lp=m.forward(ids,cache); prob=(lp/.85); prob[:,:,1]=-t.inf; prob=prob.softmax(-1)
    for k,pp in enumerate(prob):
        seed=83000001+j+k; g=t.Generator().manual_seed(seed)
        draws=t.cat([t.multinomial(v,1,generator=g) for v in pp]); count+=len(draws)
        if not t.equal(draws,Z[j+k,1:]): mismatches.append([seed,int((draws!=Z[j+k,1:]).nonzero()[0])])
    p=lp.exp(); cp=t.zeros_like(p).scatter_add_(2,ids[:,None,:].expand_as(cache['copy']),cache['copy'])
    v=p-cp
    parts_in=[ic[ids],iw[ids]]; x=m.embed[ids]
    for l in range(2):
        normed=scaled(x)
        for h in range(2):
            key=f'layers.{l}.heads.{h}'
            part=F.linear(F.linear(cache[key]@normed,w[key+'.v']),w[key+'.o'])
            parts_in.append(part); x=x+part
        part=F.linear(cache[f'layers.{l}.mlp'],w[f'layers.{l}.second']); parts_in.append(part); x=x+part
    at,idx=t.where(ids==A)
    for leg,a,b in [(0,A,P),(1,N,I)]:
        row=idx+leg-1; residual=x[at,row]; scale=(1e-6+residual.square().mean(1)).rsqrt()
        terms=t.stack([block[at,row] for block in parts_in],1)*scale[:,None,None]
        contrast=t.stack([u[a]-u[b] for u in (ot,oss,ow)])
        table=terms@contrast.T; mat[leg]+=table.sum(0)
        ratio=(v[at,row,a]/v[at,row,b]).log(); worst=max(worst,close(table.sum((1,2))+bias[a]-bias[b],ratio))
print('stock teacher-forced replay: chronological seeded multinomial over stock forward on all pages; draws',count,'seeds',n,'mismatches',len(mismatches),mismatches[:4],elapsed())
assert not mismatches
print('cache reconstruction: natural log-ratio maximal discrepancy',f'{worst:.3g}')
for leg,first in [(0,24),(1,34)]:
    for h,values in enumerate(mat[leg]/nr.sum()):
        tok=ref[first-1+h].split(); text=[f'{v:+.6f}' for v in (*values,values.sum())]
        assert text==tok[1:],(text,tok); print('D83 output',first+h,tok[0],*text)
print('ALL printed per-source ledger cells match stock cache')
integrity('END replay.py')
