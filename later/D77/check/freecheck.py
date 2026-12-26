"""Raw bytes, forward equivalence, anchors, all free pages and seed replay."""
import sys
sys.dont_write_bytecode=True
from base import *
from collections import Counter

def formula(m):
    # Read the actual payload using header offsets, no tensors from D77 or safetensors reader.
    data=WT.read_bytes();n=struct.unpack_from('<Q',data)[0];hdr=json.loads(data[8:8+n]);payload=data[8+n:]
    q=copy.copy(m); q.W=m.W.copy()
    k=th.arange(128).view(-1,1)-th.arange(128)
    x=(1+(k-1).abs()).double().log();F=th.float32;total=0
    print('F: signed binary32 using L=f(ln(1+|k-1|)), double log; masks j>t = -100000. Check splits k=0..63,64..127.')
    for i,slope in enumerate([2.50,0.70,0.45]):
        name=f'position.{i}';h=hdr[name];assert h['dtype']=='F32' and h['shape']==[128,128]
        a,b=h['data_offsets'];raw=payload[a:b]; y=th.frombuffer(bytearray(raw),dtype=F).view(128,128)
        mul=x.float()*th.tensor(slope,dtype=F)
        calc=(-mul if i<2 else th.tensor(.7,dtype=F)-mul).masked_fill(k<0,-100000)
        packed=struct.pack('<16384f',*calc.reshape(-1).tolist());assert packed==raw
        wrong=y.view(th.int32)!=calc.view(th.int32)
        split=[int(wrong[z].sum()) for z in ((k>=0)&(k<64),k>=64,k<0)]
        simple=(((0.0 if i<2 else .7)-slope*x).float()).masked_fill(k<0,-100000)
        nerr=int((simple.view(th.int32)!=y.view(th.int32)).sum());d=hashlib.sha256(packed).hexdigest(); assert log.count(d)==2
        assert f'contrast math.log64:64:sub wrong total {nerr}' in log
        assert th.signbit(calc[k==1]).all() if i<2 else (calc[k==1]>0).all()
        print(f'{name} slope={slope:.2f} intercept={float(calc[1,0]):.2f} peak k=1 bits={struct.pack(">f",float(calc[1,0])).hex()} wrong split {split} double-sub wrong {nerr}, sha256 {d}')
        q.W[name]=calc.double();total+=calc.numel()
    print(f'F EXACT {total}/{total}. Distinct intrinsics can agree: double log vs double log1p same bits after binary32 rounding:',th.equal(x.float(),(k-1).abs().double().log1p().float()))
    inp=th.arange(384).view(3,128);a={};b={};err=float((m.forward(inp,a)-q.forward(inp,b)).abs().max())
    assert a.keys()==b.keys();err=max(err,*(float((a[z]-b[z]).abs().max()) for z in a));print('length 128 cache and logp max_abs',err);assert err==0

def receipts():
    print('D77-v 2026-12-25, D77 artifacts under',SRC)
    for f in ['PREREG.md','analyze.py','formulas.py','simulate.py','order_eval.py','pages.jsonl.gz','free.tsv.gz','swaps.tsv.gz','fixed.tsv.gz','brief.md','index_line.txt','output.txt','generation.txt','verify.py','verify.txt','poem.txt']:
        src=SRC/f;h=digest(src);print(f,h,'mtime',src.stat().st_mtime_ns)
        if f=='PREREG.md': assert h=='559334e70661a5495cf381a8ad58de617d5c55af9eb33858b527a94beebd4a5e' and log.count(h)==2
        elif f.endswith(('.py','.gz')) and f!='verify.py':assert h in log
        if f!='PREREG.md':assert src.stat().st_mtime_ns>(SRC/'PREREG.md').stat().st_mtime_ns
    assert (SRC/'generation.txt').read_text() in log
    assert 'D77 gates PASS; original hash unchanged; end' in log
    print('Recorded source, receipt & data digests agree. PREREG precedes other files by mtime; not an external timestamp.')

def anchor(m):
    # Direct unaccelerated generation.
    ss=[m.encode(m.generate('~',80,temperature=.85,seed=j)) for j in range(1,25)]
    ids=th.tensor(ss)[:,:80];cache={};m.forward(ids,cache);c=cache['copy'];a=c.argmax(-1).tolist();hit=valid=0
    for r,top in zip(ss,a):
        for t in range(20,80):
            if r[t] in r[:t]:
                valid+=1; j=top[t];hit+=int(0<j<=t and r[j-1]==r[t])
    text=f'{float(c.sum(2).mean()):.3f}; t=20..79 match {hit}/{valid} = {hit/valid:.3f}'
    assert text in log; print('D09 1..24 stock.generate budget',text,flush=True)
    poem=m.generate('~',80,temperature=.85,seed=20261225);assert (SRC/'poem.txt').read_text()==poem+'\n' and json.dumps(poem,ensure_ascii=False) in log
    print('Ritual stock 20261225 verbatim',poem,flush=True)

def regenerate(m,arm,seed):
    if arm not in ['gate','route']:return m.encode(m.generate('~',80,temperature=.85,seed=seed))
    # Hybrids tested a second way: two separate unmodified forwards with different pointer tables.
    m2=edit(m,'zero2'); ids=[0];gen=th.Generator().manual_seed(seed)
    for _ in range(T):
        x=th.tensor([ids]);a={};b={};p=m.forward(x,a).exp()[0,-1]; m2.forward(x,b)
        s=a['copy'][0,-1];r=b['copy'][0,-1];voc=(p.scatter_add(0,x[0],-s))/(1-s.sum())
        amount,route=(r.sum(),s) if arm=='gate' else (s.sum(),r)
        prob=(voc*(1-amount)).scatter_add(0,x[0],route*(amount/route.sum()))
        prob[1]=0.;ids.append(int(th.multinomial((prob.log()/.85).softmax(0),1,generator=gen)))
    return ids

def freecheck(m):
    pages,gs=readpages(m);ref=readstats('free',N)
    print('Free data 2048 seeds 7700000..7702047, 80 new/seed, ~, unknown masked, temperature 0.85; all records exact round-trip.')
    print('Full next-token replay using independent official forward(cache) and seeded torch.multinomial per page. Separate sequential prefix regeneration at spread indices.')
    print('arm  distinct  tandem  copy  tilde  dot  close  aini')
    nchecked=0
    for arm in arms:
        q=edit(m,arm); rows=pages[arm];stats={k:[] for k in ['distinct','tandem','copy','tilde','dot','close','aini']};den=[]
        for i in [0,99,1001,2047]:
            assert regenerate(q,arm,startseed+i)==rows[i].tolist(),('prefix regeneration failed',arm,i)
        tick(arm+' spot checks done')
        for lo in range(0,N,32):
            whole=rows[lo:lo+32];x=whole[:,:-1];p,g,*_=read(q,x,arm)
            draws=samples(p)
            for j,prob in enumerate(draws):
                seed=startseed+lo+j;gen=th.Generator().manual_seed(seed)
                chosen=th.multinomial(prob,1,generator=gen).squeeze(-1)
                assert th.equal(chosen,whole[j,1:]),('RNG replay',arm,seed,(chosen!=whole[j,1:]).nonzero())
                nchecked+=chosen.numel()
            stats['copy'].extend(g.mean(-1).tolist())
        for seq in rows.tolist():
            y=m.decode(seq[1:]);pairs=list(zip(y,y[1:]));stats['distinct'].append(len(set(pairs))/len(pairs))
            ends={b for w in range(2,7) for b in range(w+w,len(y)+1) if y[b-w:b]==y[b-w-w:b-w]}
            stats['tandem'].append(len(ends)); stats['tilde'].append(y.count('~'));stats['aini'].append(y.count('愛你'));stats['dot'].append(y.count('。'));stats['close'].append(y.count('。~'));den.append(y[:-1].count('。'))
        line=[arm];maxerr=0.
        for key,num in stats.items():
            dr=den if key=='close' else [80 if key=='tandem' else 1]*N
            maxerr=max(maxerr,tablecheck('free',ref,arm,key,num,dr));line.append(f'{math.fsum(num)/sum(dr):.6f}')
        assert ' '.join(line) in log
        assert float((th.tensor(stats['copy'],dtype=D)-gs[arm]).abs().max())<1e-9
        print(' '.join(line),f'| sequential 4/4, full draw replay {len(rows)}/{len(rows)}, max seed-stat abs err {maxerr:.3g}',flush=True)
        tick(arm+' complete')
    print('Free generation conditional token checks',nchecked,'of',len(arms)*N*T,'page records',len(arms)*N,'PASS')

if __name__=='__main__':
    with open('free.log','w',buffering=1) as out,th.inference_mode():
        sys.stdout=out
        receipts();m=init();formula(m);tick('F complete');anchor(m);tick('anchor complete');freecheck(m);checksha();print('FORMULA ANCHOR FREE PASS');tick('free job complete')
