"""Post-A, test shifted projections via public cache only on diagnostic set."""
import sys
sys.dont_write_bytecode=True
from equations import np, fixtures, norm, states, load, digest, ROOT, datetime, blind, product


def mlp(data,g):
    errs=[]
    for center,eps in product((False,True),(1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,0.)):
        unit=norm(center,eps)
        rows=[]
        for ids,y,c in data:
            x=g.embed[ids]; w=g.w
            row=[]
            for i in (0,1):
                z=unit(x)
                for j in (0,1):
                    path=f'layers.{i}.heads.{j}'
                    x=x+c[path]@(z@w[path+'.v'].T)@w[path+'.o'].T
                h=np.maximum(0,unit(x)@w[f'layers.{i}.first'].T)
                row.append(abs(c[f'layers.{i}.mlp']-h).max())
                x=x+c[f'layers.{i}.mlp']@w[f'layers.{i}.second'].T
            rows.append(row)
        errs.append((np.max(rows),center,eps,np.max(rows,axis=0)))
    print('MLP peak errors when feeding stock attention, stock ReLU going into second mat',sorted(errs)[:6])
    return norm(*sorted(errs)[0][1:3])


def projtest(data,g):
    w=g.w
    unit=mlp(data,g)
    final=states(data,g)
    for i in range(3):
        path=f'layers.0.heads.{i}' if i<2 else 'pointer'
        q,k=(w[path+'.'+s] for s in ('q','k'))
        print(path, 'qk row dot avg by chunk', (q*k).sum(1).reshape(8,-1).mean(1))
        chunks=[];truth=[]
        for (ids,logy,c),(z,lnz) in zip(data,final):
            n=len(ids)
            x=unit(g.embed[ids]) if i<2 else z
            match=np.log(np.maximum(c[path if i<2 else 'copy'],1e-200))-w[f'position.{i}'][:n,:n]
            if i==2: match+=lnz[:,None]
            else: match=match-match.diagonal()[:,None]
            a=np.tril_indices(n)
            truth.extend(match[a]); feats=[]
            Q=x@q.T; K=x@k.T
            def back(y):return np.vstack([np.zeros_like(y[:1]),y[:-1]])
            for left,right in product([Q,back(Q)],[K,back(K)]):
                for qf,kf in zip(np.split(left,4,axis=1),np.split(right,4,axis=1)):
                    sim=qf@kf.T
                    if i!=2: sim-=sim.diagonal()[:,None]
                    feats.append(sim[a])
            chunks.append(np.stack(feats,axis=1))
            if ids==data[-1][0]:
                print('repeats logit without pos (centered on diag for heads)',np.tril(match))
                print('same-sequence projected qk /sqrt(d)',np.tril(Q@K.T/np.sqrt(Q.shape[1])))
        X=np.concatenate(chunks)
        beta=np.linalg.lstsq(X,truth,rcond=None)[0]
        print('q/prev q by k/prev k, coefficients for each successive quarter',beta.reshape(4,4),'maxerr',abs(X@beta-truth).max())


if __name__=='__main__':
    print('Black box B, lag test',datetime.now().astimezone().isoformat())
    projtest(fixtures(),blind.Blind(*load(),dtype=np.float64))
    print('weights',digest(ROOT/'model.safetensors'))
