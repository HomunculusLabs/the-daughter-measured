"""Verifier supplement, descriptive only: within each Y, unpatched levels/share under
all fixed queries as well as native. D191 printed native shares and both sets
of slot-score/gap contrasts, but not both sets of share levels side by side.
"""
import sys
sys.dont_write_bytecode=True
from contextlib import redirect_stdout
import io
from analyze import (run,history,encode,observe,score,err,linear,load,t,csv,digest,weight,Path,expected)

def supplement():
    m=load(threads=1); w=m.W
    print('\nVerifier descriptive supplement: unpatched X change, within identical pages. No new tests.')
    print('D191 raw-score and gap contrasts rechecked, adding explicit share levels under exchanged queries. PT/PN here refer to X=T/N on the page, NOT isolated writes. P is conditional on the two places.')
    print('panel Y Q | S1T S2T PT | S1N S2N PN | deltaS1 deltaS2 deltaGap deltaP')
    for panel in ('short','long','matched'):
        with (run/(panel+'.tsv')).open() as f: rows=list(csv.DictReader(f,delimiter='\t'))
        scores=[]
        for i in range(0,len(rows),16):
            group=rows[i:i+16]; texts=[encode([r[z] for z in ('group','source','origin','A','B','C')],h) for r in group for h in history]
            n=len(texts); L=max(map(len,texts)); ids=t.tensor([m.encode(x.ljust(L,'月')) for x in texts])
            _,y,cp,_=observe(m,ids); ends=ids.eq(m.id['。']).nonzero()[:,1].view(n,3)
            last=ends[:,2]; cue=ends[:,:2]; j=t.arange(n)
            q=linear(y[j,last],w['pointer.q']).reshape(-1,4,128)
            prev=linear(y[j[:,None],cue],w['pointer.k'][:64]); cur=linear(y[j[:,None],cue+1],w['pointer.k'][64:])
            k=t.cat([prev,cur],-1).reshape(-1,4,2,128)
            pos=w['position.2'][last[:,None],cue+1].reshape(-1,4,2)
            s=score(q[:,:,None,None,:],k[:,None])+pos[:,None]
            scores.append(s)
        S=t.cat(scores); r=t.arange(4); native=S[:,r,r]; scopes=list(zip(history,S.unbind(1)))+[('native',native)]
        for h,mark in enumerate('TN'):
            for tag,z in scopes:
                a=z[:,h]; b=z[:,h+2]; pa=a.softmax(1)[:,1]; pb=b.softmax(1)[:,1]; da=b-a; dg=da[:,1]-da[:,0]; dp=pb-pa
                vals=[a[:,0],a[:,1],pa,b[:,0],b[:,1],pb,da[:,0],da[:,1],dg,dp]
                print(panel,mark,tag,' '.join(f'{x.mean():+.5f}' for x in vals))
                suffixes=['ds1','ds2','dgap','dP2'] if tag=='native' else [tag+'_'+s for s in ('s1','s2','gap')]
                for k,v in zip(suffixes,vals[6:]):
                    err(k,v,t.tensor([float(row[mark+'_'+k]) for row in rows]))
        if panel=='matched':
            for mark in 'TN':
                for label in ('S1','S2','gap','P2'):
                    pair=[t.tensor([float(row[label+o]) for row in rows if row['origin']==o]) for o in ('T'+mark,'N'+mark)]
                    mu=float((pair[1]-pair[0]).mean()); assert f'{label} {mu:+.5f}' in (run/'output.txt').read_text()
    print('All native and exchanged-query slot-score and gap contrasts align; native share contrasts and observed matched means checked.')

if __name__=='__main__':
    assert digest(weight)==expected
    inputs={p:digest(p) for p in run.iterdir() if p.is_file()}
    log=io.StringIO()
    with redirect_stdout(log): supplement()
    assert digest(weight)==expected and all(digest(p)==v for p,v in inputs.items())
    print('D191 inputs unchanged. Model sha256',digest(weight),file=log)
    with Path('output.txt').open('a') as f: f.write(log.getvalue())
    print(log.getvalue())
