"""Exploratory supplement, not a redefinition of D118's primary estimand. See POSTHOC.md."""
import sys
sys.dont_write_bytecode=True
import io,json,contextlib,re
from pathlib import Path
import analyze as a
from analyze import t,sha,peak,row,sf,PAIRS,J,LABEL,unit

def tidy(body):
    # Preserve the exact rounded primary cells, in a convenient rectangular table.
    rows={}; arm=None; lines=body.splitlines(); fields=[]
    for i,line in enumerate(lines):
        if line in ('====== CUT ======','====== PUT ======'): arm=line.split()[1]
        if not line.startswith('matrix '): continue
        prefix=line.split('rows=direction ')[1].split(',')[0]
        name=line.split()[1] if prefix=='p' else prefix+'_odds'
        if name not in fields: fields.append(name)
        assert line.endswith(' '.join(PAIRS))
        for n in J:
            y,*values=lines[i+1+n].split(); assert y==LABEL[n] and len(values)==len(J)
            for j,v in enumerate(values):
                key=(arm,y,PAIRS[j]); rec=rows.setdefault(key,{})
                assert name not in rec; rec[name]=v
    assert len(rows)==2*len(J)**2 and len(fields)==15
    nice={'pw':'word_pp','p':'vocab_pp','y':'target_logit','odds':'word_logodds','pre':'direct','u_odds':'unique_word_logodds','raw_odds':'raw_axis_word_logodds'}
    header=['arm','edit_ending','test_pair']+[nice.get(f,f) for f in fields]
    text='\t'.join(header)+'\n'+''.join('\t'.join([*key]+[rec[f] for f in fields])+'\n' for key,rec in rows.items())
    Path('matrix.tsv').write_text(text,encoding='utf8')
    print(f'matrix.tsv: {len(rows)} rows, {len(fields)} metrics each. Paired CUT and PUT 11 × 11 grids. sha256',sha('matrix.tsv'))
    return rows

def odds(z,k):
    # Independent of the primary softmax / logit implementation.
    others=[w for w in a.WORDS if w!=a.Y[k]]
    return z[...,a.Y[k]]-t.logsumexp(z[...,others],dim=-1)

def run(output):
    print('\n=== POSTHOC 2026-12-27 — descriptive diagnostics only; primary and verdict above unchanged ===')
    print('POSTHOC.md',sha('POSTHOC.md'),'diagnose.py',sha('diagnose.py'))
    print('stock sha256 pre',sha(a.WEIGHTS)); assert sha(a.WEIGHTS)==a.HASH
    print('Registered bars (for reading primary): whole >= 1 nat and >= 10 pp both arms; separation >= 2× on CUT and own > |other| on PUT. Common breadth >= 4/5 and >= 3/6. Transfer bet >= 3/5 and < 3/6.')
    print('Primary controls beaten on both CUT anchors (own, then norm-matched G from summary above):')
    controls=output.split('pair full own max|off| from |rand|95 ownN GmN')[1].splitlines()[1:3]
    for x in controls:
        c=x.split(); print(c[0],c[6]+'/63',c[7]+'/63')
    table=tidy(output)
    a.M=a.load(threads=1); a.W=a.M.W; a.U=a.M.unembed
    a.Z=[a.ov(a.norm(a.M.embed),a.net(0,i)) for i in range(2)]
    a.WORDS=[i for i,c in enumerate(a.M.vocab) if c not in '~＊。，？！\n ']
    a.Y=[a.M.id[y] for y in LABEL]; a.REF=[i for i in a.WORDS if a.M.vocab[i] not in ''.join(PAIRS)]
    du=a.U[a.Y]-a.U[a.REF].mean(0); ax=unit(du); de=a.Z[0][a.M.id['的']]
    test=t.tensor([a.M.encode(p['prefix']) for p in map(json.loads,Path('stems.jsonl').read_text().splitlines()) if p['set']=='test'])
    assert len(test)==128 and sha('stems.jsonl') in output
    ps=a.proj(de,ax[:2]); small=ps.norm(dim=1).min(); alt=unit(ps)*small
    print('Anchor CUTs: target own then other, mean word log odds. Matched length',sf(small),'unweighted. Hold last RMS fixed = no change of final divisor only.')
    for k in (0,1):
        b=a.base(a.append(test,'的',k)); ref=a.fixed(b,b.pre)
        for name,vec in [('projection',ps),('matched',alt)]:
            edited=a.fixed(b,b.pre-b.att*vec[None,:,:])
            zfix=edited.f/ref.s@a.U.T+b.bias
            for mode,z in [('liveRMS',edited.z),('fixedRMS',zfix)]:
                diff=(odds(ref.z,k)-odds(z,k)).mean(0)
                if mode=='liveRMS' and name=='projection':
                    for h in (0,1): assert sf(diff[h])==table['CUT',LABEL[h],PAIRS[k]]['odds']
                own,other=diff[k],diff[1-k]
                print(PAIRS[k],name,mode,'own',sf(own),'cross',sf(other),'ratio',f'{float(own/other.abs()):.3f}')
    # Orthogonal remainder: solve normal equations independently of primary QR.
    par=t.linalg.solve(du@du.T,du@de)@du; rem=de-par
    random=t.randn((63,len(de)),generator=t.Generator().manual_seed(11864))
    random=random-t.linalg.solve(du@du.T,du@random.T).T@du
    random=a.toward(unit(random),de)*rem.norm()
    assert peak(du@rem)<1e-12 and peak(random@du.T)<1e-12 and peak(random.norm(dim=1)-rem.norm())<1e-12
    print('S norm',sf(par.norm()),'R norm',sf(rem.norm()),'max |R dot centered target|',f'{peak(du@rem):.3e}')
    print('CUT whole, S=all readout span, R=orthogonal remainder. Clamped E fixes both MLP outputs for R. Last is random equal R norm absolute-mean rank count (number beaten).')
    print('pair whole S R R_clamped R_MLP0 R_L1value R_MLP1 R_scale R_margin R_competition R_rand_abs95 beaten')
    for k in J:
        b=a.base(a.append(test,'的',k)); ref=a.fixed(b,b.pre); o=odds(ref.z,k)
        edit=a.fixed(b,b.pre-b.att*t.stack([de,par,rem])[None,:,:]); diff=(o-odds(edit.z,k)).mean(0)
        clamp=a.fixed(b,b.pre-b.att*rem,ref); eclamp=(o-odds(clamp.z,k)).mean()
        g=du[k]; d=[(((getattr(ref,c)-getattr(edit,c)[:,2:3])@g)/ref.s.squeeze(-1)).mean() for c in ('m0','v1','m1')]
        scale=((edit.f[:,2]@g)*(1/ref.s[:,0,0]-1/edit.s[:,2,0])).mean()
        zd=ref.z[:,0]-edit.z[:,2]; margin=(zd[:,a.Y[k]]-zd[:,a.REF].mean(-1)).mean()
        assert abs(margin-sum(d)-scale)<1e-10
        null=[]
        for v in random.split(16):
            z=a.fixed(b,b.pre-b.att*v[None,:,:]).z
            null.append((o-odds(z,k)).mean(0).abs())
        comp=t.cat(null)
        print(PAIRS[k],row([*diff,eclamp,*d,scale,margin,diff[-1]-margin,t.quantile(comp,.95)]),str(int((comp<diff[-1].abs()).sum()))+'/63')
    print('stock sha256 post',sha(a.WEIGHTS)); assert sha(a.WEIGHTS)==a.HASH
    print('POSTHOC diagnostics done. Primary tables and verdict unchanged.')

if __name__=='__main__':
    log=Path('output.txt'); output=log.read_text(encoding='utf8')
    assert sha('analyze.py') in output and 'D118 DONE' in output and 'POSTHOC' not in output
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf): run(output)
    with log.open('a',encoding='utf8') as f: f.write(buf.getvalue())
    print(buf.getvalue())
