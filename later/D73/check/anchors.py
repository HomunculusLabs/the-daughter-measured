"""Verify stage hashes, ordered pair atlas, and every seed via causal teacher forcing and actual sampling."""
import sys
sys.dont_write_bytecode=True
from utils_v import *
from collections import Counter
import gzip

def chronology():
    pre=(R/'PREREG.md').read_bytes();out=(R/'output.txt').read_bytes()
    a=pre.index(b'## 2026-12-25 19:03');b=out.index(b'start weights sha256',1)
    versions=[pre[:a].rstrip()+b'\n',pre[:a]]
    print('target discovery prereg prefix hashes',list(map(sha,versions)))
    assert any(sha(x).encode() in out[:b] and sha(x).encode() in pre[a:] for x in versions)
    assert sha(out[:b]).encode() in pre[a:]
    print('target discovery PREREG prefix committed, discovery log prefix matches addendum sha256',sha(out[:b]))
    assert sha(pre).encode() in out[b:].splitlines()[0]
    print('new registration digest on first confirm log line; final log',sha(out))
    for item in ['poem.txt','discovery-stock.txt','confirm-stock.txt','confirm-off.txt','poems.tsv','pairs.tsv','paired-free.tsv','vocab.tsv','local.tsv','LOCAL-CHECK.md']:
        h=sha(R/item);print(item,h);assert h.encode() in out
    assert (R/'verify.txt').read_bytes() in out and b'VERIFY PASS' in out
    print('verify.txt found in output.txt; D73 brief',sha(R/'brief.md'),'D73 index',sha(R/'index_line.txt'))
    print('original timestamps (filesystem corroboration, not a trusted timestamp service)')
    for f in ['discovery-stock.txt','pilot.py','PREREG.md','confirm-stock.txt','poems.tsv','local.tsv','output.txt','brief.md']:
        print(f,time.strftime('%Y-%m-%d %H:%M:%S %z',time.localtime((R/f).stat().st_mtime)))

def atlas(m):
    d=m.W; n=lambda s:d[H+'.'+s]
    norm=(m.embed.square().sum(1)/128+1e-6).sqrt()
    left=[e/norm for e in (d['input.word'], d['input.meaning']@d['descriptors'])]
    right=[d['output.word'],d['output.meaning']@d['descriptors']]
    assert t.allclose(sum(left).T,m.embed/norm[:,None]) and t.allclose(sum(right).T,m.unembed)
    matrices=[]; cs=[]
    for name,half in [('prev',slice(0,64)), ('curr',slice(64,128)), ('OV',None)]:
        if half is not None:
            terms=[(n('q')[half]@x).T @ (n('k')[half]@y)/math.sqrt(128) for x in left for y in left]
        else:
            terms=[(n('o')@(n('v')@x)).T @ y for x in left for y in right]
        y=sum(terms); z=y-y.mean(1,keepdim=True)
        shares=[((z*term).sum()/z.square().sum()).item() for term in terms]
        print('independent signed projection',name,'WW WD DW DD',*[f'{v:.12f}' for v in shares],'=>',*[f'{v:.4f}' for v in shares])
        cs.extend([name+'_'+s for s in ['full','WW','WD','DW','DD']]);matrices.extend([y,*terms])
    print('unshifted raw terms for 。 attending to 你 after 愛:',float(matrices[0][m.id['。'],m.id['愛']]),float(matrices[5][m.id['。'],m.id['你']]))
    print('position.1 lag-1 bias',float(d['position.1'][79,78])); assert all(t.unique(d['position.1'].diagonal(-j)).numel()==1 for j in range(128))
    target=t.stack(matrices,dim=-1).flatten(0,1)
    show=[c.replace('\n','⏎').replace(' ','␠') for c in m.vocab]
    values=[]
    with gzip.open(R/'all-pairs.tsv.gz','rt') as f:
        rows=csv.reader(f,delimiter='\t');assert next(rows)[4:]==cs
        for k,r in enumerate(rows):
            i,j=divmod(k,384); assert r[:4]==[str(i),str(j),show[i],show[j]]
            values.append(list(map(float,r[4:])))
    delta=(target-t.tensor(values)).abs(); assert (delta<target.abs()*5.1e-9+1e-14).all()
    print('atlas verified all',len(values),'pairs x',len(cs),'fields; max absolute error from TSV rounding',float(delta.max()))

def free():
    def metrics(text):
        letters=text[1:];n=len(letters); c=Counter(letters);h=-sum(v/n*math.log(v/n) for v in c.values())
        return [len({letters[i:i+2] for i in range(n-1)})/(n-1),len(c),h,letters.count('~'),letters.count('愛你'),letters.count('。'),letters.count('。~')]
    a,b=[t.tensor([metrics(s) for s in texts(f)]) for f in ('confirm-stock','confirm-off')]
    labels=['distinctBigram','tokens','Hnats','tilde','aiNi','period','close']
    checkrows('paired-free',dict(zip(labels,(a-b).T)))
    for j,k in enumerate(labels): print('free generation',k,'stock %.9f cut %.9f difference %.9f'%(a[:,j].mean(),b[:,j].mean(),(a-b)[:,j].mean()))

def allseeds(m,cut):
    assert not set(texts('discovery-stock')) & set(texts('confirm-stock'))
    print('No stock discovery-confirmation overlap by complete poem')
    assert m.generate('~',80,.85,20261225)+'\n'==(R/'poem.txt').read_text()
    print('ritual poem reproducible on seed 20261225')
    for name,seed in starts.items():
        model=cut if name.endswith('off') else m
        allids=tokenrows(model,name); n=len(allids)
        for i in (0,n//4,n//2,3*n//4,n-1):
            assert model.generate('~',80,.85,seed+i)==model.decode(allids[i].tolist()),(name,seed+i)
        print(name,'5/5 direct generate matches; validating every draw from stock-code full-prefix scores',flush=True)
        # Causality permits exact RNG replay for every prefix at once. Replay seed generators one draw at a time, not batched sampling.
        checked=0
        for sub in allids.split(16):
            lp=model.forward(sub[:,:-1]);lp[:,:,1]=-t.inf
            probs=t.softmax(lp/.85,-1)
            for row,target in zip(probs,sub[:,1:]):
                gen=t.Generator().manual_seed(seed+checked)
                replay=t.cat([t.multinomial(p,1,generator=gen) for p in row.unbind()])
                assert t.equal(replay,target),(name,seed+checked,t.where(replay!=target))
                checked+=1
        print('replayed',name,'bare ~ n=80 temperature=0.85',seed,'through',seed+checked-1,'poems',checked,'draws',80*checked,'all exact',flush=True)

receipt('anchors.log'); chronology();m,cut=launch();atlas(m);free();allseeds(m,cut);gate('end');print('ANCHORS PASS')
