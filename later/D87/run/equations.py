"""After A, black-box fitting of simple operation conventions on DIAG.
No weights fitted. Recover final states via the word channel column space,
and test the dot-product hypothesis via pairwise log odds on H0 and H1.
"""
import sys
sys.dont_write_bytecode=True
from infer import np, fixtures, norm, load, digest, ROOT, datetime, blind
from itertools import product


def states(data,model):
    X=[]; out=[]; lnz=[]
    for ids,logy,c in data:
        p=np.exp(logy)
        for j,tok in enumerate(ids):
            p[:,tok]-=c['copy'][:,j]
        assert (p>0).all()
        out.append(np.log(p)-model.w['bias'][:len(ids)])
    for rev in (False,True):
        m = model.w['output.meaning']
        u = model.w['output.word']+(m.T if rev else m)@model.w['descriptors']
        basis=np.vstack([u, -np.ones(u.shape[1])])
        # Supported projections should span observed log p(word)-bias up to scalar shift.
        y=np.concatenate(out)
        coeff=np.linalg.lstsq(basis.T,y.T,rcond=None)[0].T
        z=coeff[:,:-1]; lz=coeff[:,-1]
        print('output.meaning transpose?',rev,'worst residual',abs(y-coeff@basis).max())
        print('final mean, RMS, inferred log normalizer',np.stack([z.mean(1),np.sqrt((z*z).mean(1)),lz],1)[:5])
        if not rev: X=z; lnz=lz
    split=np.cumsum([len(a) for a,_,_ in data])[:-1]
    return list(zip(np.split(X,split),np.split(lnz,split)))


def xy(w,path,slot,data,X,rev=False):
    S=[]; P=[]; Y=[]
    for (ids,logy,c),(x,lnz) in zip(data,X):
        q,k=[x @ (w[path+'.'+s] if rev else w[path+'.'+s].T) for s in ('q','k')]
        score=q @ k.T
        n=len(ids)
        pos=w[f'position.{slot}'][:n,:n]
        if path=='pointer':
            y=np.log(np.maximum(c['copy'],1e-200))+lnz[:,None]
        else:
            y=np.log(np.maximum(c[path],1e-200))
            y=y-y.diagonal()[:,None]
            score=score-score.diagonal()[:,None]
            pos=pos-pos.diagonal()[:,None]
        a=np.tril_indices(n)
        Y.extend(y[a]);S.extend(score[a]);P.extend(pos[a])
    A=np.column_stack((S,P,np.ones(len(P))))
    fit=np.linalg.lstsq(A,Y,rcond=None)[0]
    res=Y-A@fit
    return np.std(res), np.max(abs(res)),fit,A,np.array(Y)


def check(data,g):
    w=g.w
    X=states(data,g)
    for slot in range(3):
        path='pointer' if slot==2 else f'layers.0.heads.{slot}'
        hits=[]
        for center,eps,rev,flip in product((False,True),(1e-5,1e-6,1e-8,0), (False,True),(False,True)):
            if slot==2 and (center or eps or flip): continue
            meaning=w['input.meaning']
            embed=w['input.word']+(meaning.T if flip else meaning)@w['descriptors']
            Z=X if slot==2 else [(norm(center,eps)(embed.T[ids]),None) for ids,_,_ in data]
            hits.append((xy(w,path,slot,data,Z,rev),(center,eps,rev,flip)))
        hits.sort(key=lambda row:row[0][0])
        print(path,'best logit fits: [qk multiplier, pos multiplier, offset] / (center,eps,reverseQK,reverseInput)')
        for (std,mx,fit,A,Y),key in hits[:4]: print('std',std,'max',mx,fit,key)
        std,mx,fit,A,Y=hits[0][0]
        print('examples: raw qk, pos, actual score, score minus pos, quotient')
        sel=abs(A[:,0])>0.01
        print(np.column_stack([A[sel,:2],Y[sel],Y[sel]-A[sel,1],(Y[sel]-A[sel,1])/A[sel,0]])[:10])


if __name__=='__main__':
    print('Black box B, log odds test',datetime.now().astimezone().isoformat())
    check(fixtures(),blind.Blind(*load(),dtype=np.float64))
    print('weights',digest(ROOT/'model.safetensors'))
