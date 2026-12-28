"""D157-v. Run locally under dpy. Does not execute any campaign worker script.
Use stock forward (including softmax), independently alter attention output maps and
pointer slots; evaluate donor-by-recipient assignments and audit every saved sum.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import csv, gzip, hashlib, os, time
import torch
from collections import defaultdict
sys.path.insert(0, str(Path.cwd().parents[1]/'tools'))
from common import WDIR, Daughter, load

worker=Path('../20261227-burn-D157')
cut=Path('../20261225-burn-D39-repl.cut1')
weight=Path(WDIR)/'model.safetensors'
archive=cut/'p2-intact.txt.gz'
original=(worker/'output.txt').read_text()
log=(cut/'output.txt').read_text()
B,N,L,V=32,128,80,384
AP=('11','10','01','00')
labels='D C S N Tie'.split()
measures=labels+'hurtD hurtC hurtS NLL NLL_D NLL_C NLL_S vocabGap boostC boostD'.split()


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def check_files():
    targets=[Path('PREREG.md'),Path('analyze.py'),weight,archive,cut/'p2-controls.tsv',cut/'output.txt',*sorted(worker.iterdir())]
    assert sha(weight)=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    assert sha(Path('PREREG.md'))=='54b2da810606c0cbb96e929fc5a426b29d5974c2c94fd890a2fa0f3569254526'
    assert sha(worker/'PREREG.md')=='420226c9c637423cdc40017ff0d38f02b897338eeefd6497761b2fc5b4a16de6'
    pins={p:sha(p) for p in targets}
    for p,h in pins.items():
        print('sha256',p,h)
        if p in (weight,archive,cut/'p2-controls.tsv',cut/'output.txt',worker/'analyze.py',worker/'PREREG.md'):
            assert original.count(h)>=2
        if p in (worker/'groups.tsv.gz',worker/'blocks.tsv',worker/'poem.txt'): assert h in original
    sequence=['PREREG.md','analyze.py','groups.tsv.gz','blocks.tsv','output.txt','brief.md']
    seq=[(worker/p).stat().st_mtime_ns for p in sequence]
    print('D157 observed final modification ns:',dict(zip(sequence,seq)))
    assert seq==sorted(seq)
    assert (worker/'PREREG.md').stat().st_mtime_ns<(worker/'output.txt').stat().st_mtime_ns
    assert sha(cut/'p2-controls.tsv') in log
    assert log.startswith((cut/'output-strict.txt').read_text())
    for s in ('ANCHOR 29/30','ANCHOR 30/30','R-B D-C pp','REGISTERED VERDICT:', 'CORRECTED-RUN VERDICT:', 'P2 generation intact:'):
        hits=[l.strip() for l in log.splitlines() if s in l]; assert len(hits)==1
        print('cut1:',hits[0]); assert hits[0] in original or s=='P2 generation intact:'
    return pins


def table(p):
    with p.open() as f:
        return list(csv.DictReader(f,delimiter='\t'))


def old_tables():
    prior=table(cut/'p2-controls.tsv'); current=table(worker/'blocks.tsv')
    assert [int(r['block']) for r in prior]==list(range(1,B+1))
    assert len(current)==len(AP)*B
    src={(r['AP'],int(r['block'])): r for r in current}
    assert len(src)==len(current)
    keys=['n','all']+[a+k for a in 'RB' for k in measures[:8]]
    diff=[abs(float(r[k])-float(src['11',i+1][k])) for i,r in enumerate(prior) for k in keys]
    assert max(diff)<1e-6
    print(f'cut1 vs D157 anchor {sum(x<1e-6 for x in diff)}/{len(diff)}; worst absolute discrepancy {max(diff):.4g}')
    stats={k:sum(float(r[k]) for r in prior) for k in keys}
    m=[100*(stats[a+'D']-stats[a+'C'])/stats['n'] for a in 'RB']; delta=m[0]-m[1]
    print(f"cut1 ratio of sums, n {stats['n']:.0f}: actual {m[0]:.8f} borrowed {m[1]:.8f}, swing {delta:.8f} / {delta:.2f} pp")
    assert f'{delta:.2f}'=='28.27' and f'{delta:.6f}' in log
    return prior,src,keys


def corpus(stock):
    raw=gzip.decompress(archive.read_bytes()); h=hashlib.sha256(raw).hexdigest()
    print('decoded archive digest',h); assert h in log and h in original
    txt=[s.replace('⏎','\n') for s in raw.decode().removesuffix('\n').split('\n')]
    ids=torch.tensor([stock.encode(s) for s in txt]); assert ids.shape==(B*N,L+1)
    assert all(s==stock.decode(row) for s,row in zip(txt,ids.tolist())) and (ids[:,0]==stock.id['~']).all() and (ids!=1).all()
    print(f'{len(txt):,} stock poems, {L} draws after ~ at 0.85; shape {ids.shape}, no unknowns')
    for i in [0,1,len(ids)//4,len(ids)//2,len(ids)-1]:
        seed=843930001+i
        assert stock.generate('~',L,temperature=.85,seed=seed)==txt[i]
        print('stock replay match seed',seed)
    poem=stock.generate('~',L,temperature=.85,seed=20261227)
    assert poem==(worker/'poem.txt').read_text(); print('ritual poem.txt exact replay 20261227 excluded from scores')
    return ids.reshape(B,N,L+1)


def match(ids):
    # Group the time-major array via sorted integer keys. Use all ordered
    # off-diagonal pairs; real target scores are stored once per eligible prefix.
    plans=[]; groups=0; total=0; edges=0; mismatch=[]; masserr=0.
    with gzip.open(worker/'groups.tsv.gz','rt') as f:
        assert next(f).strip().split('\t')==['block_1','step_1','last_id','other_count','members_global_index_0:target_id']
        for b,x in enumerate(ids):
            keys=(torch.arange(L)[:,None]*V+x[:,:L].T).ravel()
            buckets=defaultdict(list)
            for j,k in enumerate(keys.tolist()): buckets[k].append(j)
            # plan to compare contains one entry per eligible group
            recip=[]; donor=[]; wt=[]; true_next=x[:,1:].T.ravel(); vals=true_next.tolist()
            for k,members in sorted(buckets.items()):
                count=len(members)
                if count==1: continue
                ti,char=divmod(int(k),V)
                tag=[f'{b*N+j%N}:{vals[j]}' for j in members]
                assert next(f).split()==[str(b+1),str(ti+1),str(char),str(count-1),*tag]
                groups+=1
                for ix,j in enumerate(members):
                    others=members[:ix]+members[ix+1:]
                    recip.extend([j]*len(others)); donor.extend(others); wt.extend([1/(count-1)]*len(others))
            r,d=torch.tensor(recip),torch.tensor(donor); w=torch.tensor(wt,dtype=torch.float64); ok=r.unique(); n=len(ok)
            assert (r!=d).all() and torch.equal(keys[r],keys[d]) and (r//N==d//N).all()
            eligible=torch.bincount(r,minlength=N*L).gt(0)
            assert torch.equal(eligible,torch.bincount(keys)[keys]>1)
            for pair in (r,d):
                masserr=max(masserr,abs(torch.bincount(pair,weights=w,minlength=N*L)-eligible.double()).max().item())
            _,inv=torch.unique(keys*V+true_next,return_inverse=True)
            masserr=max(masserr,abs(torch.bincount(inv[d],weights=w,minlength=len(inv))-torch.bincount(inv[ok],minlength=len(inv))).max().item())
            mismatch.append(w[true_next[r]!=true_next[d]].sum().item()); assert mismatch[-1]>0
            total+=n; edges+=len(w)
            # key into diagonal rows by donor, not by scoring prefix
            diagonal=torch.searchsorted(ok,d); assert torch.equal(ok[diagonal],d)
            s=torch.cat([ok,r]); u=torch.cat([ok,d])
            plans.append((s%N,s//N,true_next[u],n,diagonal,w))
        assert not f.read()
    print(f'{groups} groups exactly agree with regenerated plan. Eligible {total:,} of {ids[:,:,:L].numel():,} ({100*total/ids[:,:,:L].numel():.2f}%), {edges:,} off-diagonal edges.')
    print(f'Row, column and (time, last, next) max error {masserr:.3g}; true-target indicator contrast {100*sum(mismatch)/total:.4f} pp, positive every block.')
    assert masserr<1e-9
    return plans


class Reader(Daughter):
    # Delegate all scoring, including normalization, to production. Tap x for
    # recovering pre-softmax vocab and replace only pointer scores when requested.
    def _scores(self,x,name,index):
        if name=='pointer':
            self.last=x
            if self.off: return x.new_full((len(x),x.size(1),x.size(1)),-torch.inf)
        return super()._scores(x,name,index)


def variants(stock):
    edits=[[],['descriptors'],['bias'],['input.word','output.word']]
    out={}
    heads={k for k in stock.W if '.heads.' in k and k.endswith('.o')}; assert len(heads)==4
    for ap in AP:
        out[ap]=[]
        for edit in edits:
            zero=set(edit)|(heads if ap[0]=='0' else set())
            W={k:torch.zeros_like(v) if k in zero else v for k,v in stock.W.items()}
            m=Reader(W,{'config':stock.c,'vocab':stock.vocab}); m.off=(ap[1]=='0')
            assert {k for k,v in stock.W.items() if not torch.equal(v,m.W[k])}==zero
            assert all(not m.W[k].count_nonzero() for k in zero)
            out[ap].append(m)
    return out


def inspect(models,ids):
    # Check worker's reported numerical tolerance using its readout arithmetic
    # but production hidden states and attention (not the worker's script).
    for a in '10':
        errors=[]; prefix=[]
        for m in models[a+'1']:
            prod=m.forward(ids); x=m.last
            logits=x@m.unembed.T + m.W['bias'][:L]
            ptr=m._scores(x,'pointer',2)
            copy=torch.zeros_like(logits).scatter_add_(2,ids[:,None].expand(-1,L,-1),ptr.exp())
            unorm=logits+torch.log1p(copy*torch.exp(-logits))
            alt=unorm-torch.logaddexp(logits.logsumexp(-1,True),ptr.logsumexp(-1,True))
            errors.append((prod-alt).abs().max().item())
            for t in (1,19,53):
                short=m.forward(ids[:,:t]); prefix.append((prod[:,t-1]-short[:,-1]).abs().max().item())
        for m in models[a+'0']:
            prod=m.forward(ids); logits=m.last@m.unembed.T + m.W['bias'][:L]
            alt=logits-logits.logsumexp(-1,True)
            errors.append((prod-alt).abs().max().item())
        print(f'A={a} production states, log-mass arithmetic on {len(ids)} validation poems x {V} candidates all steps, max readout disagreement {max(errors):.3g}; prefix max {max(prefix):.3g}')
        assert max(errors+prefix)<1e-9


def evaluate(models,inp,plan):
    i,t,y,n,diag,w=plan
    results={}; worst=0.
    # For each edited state, recover the lift from the pointer from two stock
    # calls: lp_on - lp_off - log(vocabulary gate). No separate exp scatter.
    for a in '10':
        lp=torch.empty((2,4,len(i)),dtype=torch.float64); raw=lp.new_empty((2,len(i))); extra=torch.empty_like(raw)
        for j in range(4):
            for start in range(0,N,16):
                xx=inp[start:start+16]; use=(i>=start)&(i<start+len(xx)); ix=(i[use]-start,t[use],y[use])
                for p in (0,1):
                    m=models[a+str(p)][j]; capture={} if j in (1,2) and p else None
                    prob=m.forward(xx,cache=capture)
                    lp[p,j,use]=prob[ix]
                    if j in (1,2):
                        if not p:
                            logit=(m.last@m.unembed.T)+m.W['bias'][:L]
                            raw[j-1,use]=logit[ix]; del logit
                        else:
                            g=capture['copy'].sum(-1)[ix[:2]]
                            extra[j-1,use]=lp[1,j,use]-lp[0,j,use]-torch.log1p(-g)
                    del prob, capture
        assert torch.isfinite(lp).all() and torch.isfinite(raw).all() and torch.isfinite(extra).all()
        assert extra.min()>-1e-10
        for p in (0,1):
            ap=a+str(p)
            # The largest loss increase is the least likely deletion, if that
            # reduces log P relative to intact. Evaluate the cutoff before averaging.
            full=lp[p,0]; deleted=lp[p,1:]
            best,win=deleted.min(dim=0)
            win[((deleted-best)<=1e-9).sum(dim=0)>1]=4; win[best>=full]=3
            cnt=(win[None,:]==torch.arange(5)[:,None]).double()
            z=torch.vstack([cnt,full-deleted,-lp[p],raw[1]-raw[0],extra.flip(0)*p])
            assert z.shape==(len(measures),len(i))
            pairs=z[:,:n][:,diag]-z[:,n:]
            assert not pairs[:,t[n:]==0].any()
            if ap=='00': assert not pairs.any()
            sums=[z[:,:n].sum(dim=1),z[:,n:]@w,pairs@w]
            worst=max(worst,abs(sums[0]-sums[1]-sums[2]).max().item())
            vals={'n':n,'all':N*L}
            for arm,v in zip('RBX',sums): vals.update({arm+k:float(val) for k,val in zip(measures,v)})
            assert abs(vals['XhurtD']-vals['XhurtC']-vals['XvocabGap']-vals['XboostC']+vals['XboostD'])<1e-8
            if not p: assert abs(vals['XhurtC'])<1e-9
            results[ap]=vals
    return results,worst


@torch.inference_mode()
def main():
    pins=check_files()
    prior,src,keys=old_tables()
    stock=load(threads=1)
    assert stock.embed.dtype==torch.float64 and stock.embed.device.type=='cpu' and torch.get_num_threads()==1 and os.nice(0)>=15
    print('Environment',torch.__version__,stock.embed.dtype,stock.embed.device,'threads',torch.get_num_threads(),'nice',os.nice(0))
    ids=corpus(stock); plans=match(ids); models=variants(stock)
    inspect(models,ids[0,:5,:L])
    diff=[]; anchor=[]; agg=[]; cnull=[]; identity=[]
    with open('replay.tsv','w') as f:
        wr=None
        for b,(x,plan) in enumerate(zip(ids,plans),1):
            now,err=evaluate(models,x[:,:L],plan);agg.append(err)
            for ap in AP:
                row=now[ap]; ref=src[ap,b]
                assert set(row)==set(ref)-{'AP','block'}
                if wr is None:
                    wr=csv.DictWriter(f,['AP','block',*row.keys()],delimiter='\t',lineterminator='\n'); wr.writeheader()
                wr.writerow(dict(AP=ap,block=b,**row))
                if ap=='11':
                    anchor.extend(abs(row[k]-float(prior[b-1][k])) for k in keys)
                if ap[1]=='0': cnull.append(abs(row['XhurtC']))
                identity.append(abs(row['XhurtD']-row['XhurtC']-row['XvocabGap']-row['XboostC']+row['XboostD']))
                diff.extend(abs(v-float(ref[k])) for k,v in row.items())
            assert max(diff+anchor)<1e-6,(b,max(diff),max(anchor))
            if b%8==0: print('D157-v blocks complete',b,'/',B,'max delta',max(diff),flush=True)
    print(f'Independent cut1 anchor: {sum(x<1e-6 for x in anchor)}/{len(anchor)}, maximum abs error {max(anchor):.5g}')
    print(f'D157 entire blocks.tsv including mechanism fields: {sum(x<1e-6 for x in diff)}/{len(diff)}, maximum abs error {max(diff):.5g}')
    print(f'Exact same-target pair null on first step all arms; AP=00 exact zero every edge and {B}/{B} blocks. Max direct-vs-paired sum error {max(agg):.5g}.')
    print(f'No-copy ΔhurtC max abs block sum {max(cnull):.5g}, log decomposition block error {max(identity):.5g}')
    new=load(threads=1); assert all(torch.equal(new.W[k],w) for k,w in stock.W.items())
    assert all(sha(p)==h for p,h in pins.items()); print('Unchanged model, PREREG and all inputs; final weights sha256',sha(weight))
    print('replay.tsv',sha(Path('replay.tsv')))
    print('MODEL CHECK COMPLETE')

if __name__=='__main__':
    import contextlib
    with open('model.log','w',buffering=1) as dest, contextlib.redirect_stdout(dest):
        before=time.monotonic();main();print(f'Wall seconds {time.monotonic()-before:.2f}')
    print('D157-v model replay finished: model.log and replay.tsv')
