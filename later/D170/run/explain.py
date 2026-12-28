"""Post hoc D170: run after analyze.py. No new examples, no verdict change."""
import sys
sys.dont_write_bytecode=True
import csv, gzip, json, io
from itertools import islice
from pathlib import Path
import analyze as a
from analyze import s, t, sha, close, B, NT, T, WIDTH, ROWS, FIRST, POS, WHO, ORDER

FIXED={'pairs.tsv.gz':'77d91919d0fb8502d7a26c3d60e7c3c54eaf6079499fc6598c46348b4d2542b3',
       'blocks.tsv':'ec8c0ca77c613c10eac4b08ae56c6bee16c0a5fe6ae889ad87dc61cce80c79e8',
       'analyze.py':'68f6d2659fec1a6af8412239b424362fe612a9f2f4c8d974f623438a01898f4f',s.FRESH:a.FRESH_HASH}

def terms(y,g):
    x=y-y.mean(0); C=x.T@x; Cg=x[g].T@x[g]; Co=C-Cg
    denom=C.trace().square()
    pieces=t.stack((Cg.square().sum(),2*(Cg*Co).sum(),Co.square().sum()))/denom
    u=a.unit(x[g]); gram=(u@u.T).square()
    off=~t.eye(len(g),dtype=t.bool)
    return t.stack([denom/C.square().sum(),gram[off].mean()]),pieces

def block(m,b,pages,rows,r):
    assert len(rows)==ROWS and int(r['block'])==b
    first=FIRST+b*WIDTH
    g=t.tensor([i for i,row in enumerate(rows) if 'mark' in row['panels'].split(',')])
    assert len(g)==int(r['n']) and (pages[WHO[g],POS[g]]==0).all()
    for i,row in enumerate(rows):
        assert int(row['block'])==b and (int(row['target_seed'])-first,int(row['t'])-1)==divmod(i,T)
    p=t.tensor([int(row['P_seed'])-first for row in rows]); assert ((p>=NT)&(p<NT+s.NP)).all()
    old=pages[p,POS-1]; desired=pages[WHO,POS-1]
    assert t.equal(old,t.tensor([int(row['P_prev']) for row in rows]))
    assert t.equal(desired,t.tensor([int(row['prev_id']) for row in rows]))
    reader=a.Reader(m,pages)
    N=reader.N[:NT,1:].reshape(ROWS,128)
    P=reader.get('P',ORDER,p,old,False)
    R=a.replace(P,g,N); E=P.clone()
    E[g]=reader.get('E',g,p[g],desired[g],False)
    # Predecessor after a separator and an actual edit to full stop.
    marks=t.tensor([m.id[c] for c in '。？！~\n， ']); dot=m.id['。']
    def sign_before(bank):return (POS[g]>=2)&t.isin(pages[bank[g],POS[g]-2],marks)
    inserted=(old[g]!=desired[g])&(desired[g]==dot)
    collided=inserted&sign_before(p)
    orig=inserted&sign_before(WHO)
    C=a.replace(R,g[collided],E); O=a.replace(R,g[~collided],E)
    vr,tr=terms(R,g); ve,te=terms(E,g); vc,_=terms(C,g); vo,_=terms(O,g)
    for key,v in (('N',terms(N,g)[0]),('P',terms(P,g)[0]),('R',vr),('E',ve)):
        close('saved '+key+' PR',v[0]-float(r[key+'_PR']))
        close('saved '+key+' A',v[1]-float(r[key+'_A']))
    norm=float(r['N_PR'])
    bypair=(te-tr)*(100*vr[0]*ve[0]/norm)
    scale=t.tensor([100/norm,1.],dtype=s.DT)
    total=scale*(vr-ve)
    c=scale*((vr-vc)+(vo-ve))/2
    o=scale*((vr-vo)+(vc-ve))/2
    close('pair sum',bypair.sum()-total[0]); close('two orders',c+o-total)
    return dict(block=b,eligible=len(g),inserted=int(inserted.sum()),collision=int(collided.sum()),original=int(orig.sum()),
                both=float(bypair[0]),mixed=float(bypair[1]),neither=float(bypair[2]),
                pr=float(total[0]),C_pr=float(c[0]),O_pr=float(o[0]),angle=float(total[1]),C_angle=float(c[1]),O_angle=float(o[1]))

@t.inference_mode()
def run():
    output=Path('output.txt'); prior=output.read_text(encoding='utf8')
    key='\nEXPLORATORY D170 |'
    assert prior.split(key)[0].rstrip().endswith('D170 PARTIALLY SUPPORTED 1/2')
    for path,want in FIXED.items(): assert sha(path)==want
    buf=io.StringIO()
    def emit(*args):print(*args,file=buf);print(*args,flush=True)
    emit(key,'post hoc accounting, NOT a new test |',s.now())
    emit('original primary run sha256 897005ffabf13dfd30ca41e2715706865b993fda4302b8f45d00a591d85050b2; current primary sha256',s.hashlib.sha256(prior.split(key)[0].encode()).hexdigest())
    s.check('SUPPLEMENT START',emit);m=s.model()
    emit('POSTHOC.md sha256',sha('POSTHOC.md'),'explain.py sha256',sha('explain.py'))
    pages=t.tensor([s.parse(m,json.loads(l)['text']) for l in s.FRESH.read_text(encoding='utf8').splitlines()]).view(B,WIDTH,T+1)
    results=[]
    with open('blocks.tsv',encoding='utf8') as f, gzip.open('pairs.tsv.gz','rt',encoding='utf8') as f2:
        ref=[r for r in csv.DictReader(f,delimiter='\t') if r['panel']=='mark']
        pairs=csv.DictReader(f2,delimiter='\t')
        for b in range(B): results.append(block(m,b,pages[b],list(islice(pairs,ROWS)),ref[b]))
        assert next(pairs,None) is None
    with open('extra.tsv','w',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(results)
    W=a.bootstrap(B)
    val={k:W@t.tensor([r[k] for r in results],dtype=s.DT) for k in results[0]}
    emit('Reused same blocks, same pairings, same bootstrap; signed contributions. Positive PR = extra narrowing, positive angle = agreement lost.')
    emit('100(PR_R - PR_E)/PR_N = scaled inverse PR change E-R ordered pairs, including diagonals')
    for k in ('both','mixed','neither','pr'):emit(k,a.fmt(val[k],7))
    n,d,c,h=[sum(r[k] for r in results) for k in ('eligible','inserted','collision','original')]
    emit('C: P edit really inserts 。 after a separator; O: all other eligible, including no-ops. Observational grouping, NOT randomized.')
    emit(f'C {c}/{n} eligible ({100*c/n:.3f}%). Of {d} inserted full stops, after separator {c} ({100*c/d:.3f}%) vs {h} ({100*h/d:.3f}%) for corresponding natural full stops.')
    for metric in ('pr','angle'):
        emit(metric,'total',a.fmt(val[metric],7))
        for group in ('C','O'):
            v=val[group+'_'+metric]; emit(group,'contribution',a.fmt(v,7),'% of net',a.ratio(v,val[metric]))
    emit('saved block PR/angles, pair and group identities PASS; max error',f'{max(a.errors.values()):.5e}')
    emit('extra.tsv sha256',sha('extra.tsv'))
    s.check('SUPPLEMENT END',emit)
    emit('Registered verdict unchanged: D170 PARTIALLY SUPPORTED 1/2')
    output.write_text(prior.split(key)[0]+buf.getvalue(),encoding='utf8')

if __name__=='__main__':run()
