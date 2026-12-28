"""Descriptive post hoc attribution. No tuning, no new labels or votes."""
import gzip,torch,statistics
from design import *
from features import contrast

REGOUT='4030af2e142a49c49d9cfeb7d90b6baf08d4435636920580ca8b5e85aa74c0ac'
REGCODE='aeab0c1dd753831ef5ae22af80b9ea3b539bda8992b53656c87f2b5efe579689'

def appendix(records,v,paper,model,table,paired):
    print('\nPOST HOC | descriptive component checks after primary results, no verdict weight.')
    print('Registered output byte prefix SHA256',REGOUT,'code',REGCODE)
    print('D183 card 20261227. Refit subsets on the identical archive, without test labels. Within = one-side repeats; across = shifted exact Han matches between sides. All models include S with or without explicit shifted sign matches.')
    files=[D34/f'corpus-{n}.txt.gz' for n in ('ON','CUT')]
    raw=[]
    for f in files:
        with gzip.open(f,'rt',encoding='utf8') as g: raw.append([t.rstrip('\n').replace('⏎','\n') for t in g][1000:])
    lex=model['lex']; mat=[]
    for on,cut in zip(*raw,strict=True):
        if not early(on,cut): continue
        a,b=mask(cut),mask(on); n=min(len(a),len(b),73)
        mat.append(contrast(a[:n],b[:n],first(a,b),'F',lex))
    X=torch.tensor(mat,dtype=torch.float64); assert X.shape==(1171,152)
    Y=torch.tensor([contrast(v[r['seed']][1],v[r['seed']][0],r['d'],'F',lex) for r in table],dtype=X.dtype)
    # sign (42), shifted sign (12), within (42), shifted word (12), lexical (44)
    def block(i,j): return list(range(i,j))
    base=block(0,42); s=base+block(42,54); within=block(54,96); across=block(96,108); words=block(108,152)
    specs={'X':base,'S':s,'S+within':s+within,'S+across':s+across,'E':s+within+across,'F':s+within+across+words,'X+within':base+within,'X+within+words':base+within+words}
    hits={}; details=[]
    for name,which in specs.items():
        x=X[:,which]; n,k=x.shape; sd=x.square().mean(0).sqrt().clamp_min(1.e-12); sd[x.square().sum(0)==0]=1
        x=x/sd; coef=torch.linalg.solve((x.T@x)/n+0.10*torch.eye(k,dtype=x.dtype),x.mean(0))/sd
        margins=(Y[:,which]@coef).tolist(); ties=sum(x==0 for x in margins)
        a=hits[name]=[.5 if x==0 else float(x>0) for x in margins]
        if name in ('X','S','E','F'):
            assert torch.allclose(coef,torch.tensor(model['coef'][name],dtype=x.dtype),atol=1e-11,rtol=1e-11)
            assert all(abs(z-r[name+'_margin'])<1e-9 for z,r in zip(margins,table))
            assert all(b==(.5 if r[name+'_margin']==0 else r[name+'_hit']) for b,r in zip(a,table))
        print(f'{name} half ties {sum(a):g}/{len(a)} = {statistics.mean(a):.2%}, ties {ties}')
    for i,j in [('S+within','S'),('S+across','S'),('E','S+within'),('E','S+across'),('X+within','X'),('X+within+words','X+within')]:
        print(i,'minus',j,paired([a-b for a,b in zip(hits[i],hits[j])]))
    print('Simple lag-1 tally from d: call CUT if more glyphs match the other page one position later than vice versa; half ties.')
    for tag in ['sign','word','all']:
        lag=[r['lag_sign']+r['lag_word'] if tag=='all' else r['lag_'+tag] for r in table]
        wins=sum(x>0 for x in lag); ties=lag.count(0)
        print(tag,'won',wins,'tied',ties,'lost',len(lag)-wins-ties,'half-credit',f'{(wins+.5*ties)/len(lag):.2%}')
    # illustrate precisely the offset between the two masked strings on an ungraded pair
    for r in table:
        if 'eye_hit' in r or r['raw_split']!='cut_tilde': continue
        s=r['seed']; x,y,d=v[s]
        flags=''.join('1' if a==b else '0' for a,b in zip(y,x[1:]))
        spans=[m.span() for m in re.compile('1{6,}').finditer(flags,d-1) if any(c in SIG for c in y[m.start():m.end()])]
        if not spans: continue
        u,w=spans[0]; _,_,on,cut=records[s-START]; p=first(on,cut)-1
        print('First illustrative non-worker seed',s,'d',d,'first raw split at',p+1,'ON / CUT',repr(on[p]),repr(cut[p]))
        print('raw ON/CUT near split',repr(on[max(0,p-6):p+14]),repr(cut[max(0,p-6):p+14]))
        print('same visible string',y[u:w],f'CUT positions {u+1}–{w} versus ON {u+2}–{w+1}')
        assert y[u:w]==x[u+1:w+1]; break
    else: print('No illustration meeting the stated filter')
    print('No changes to primary results. appendix.py',sha('appendix.py'),'analysis sha256',sha('analyze.py'))
    assert sha(WEIGHT)==WH; print('Final weight SHA256 unchanged',sha(WEIGHT))
