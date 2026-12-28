"""Verification phase B. Run by campaign dpy after replay.py in the D139-v directory.
Cross-check each paired statistic against the named output block rather than
accepting decimal substring matches. Source inputs are all read-only.
"""
import sys
sys.dont_write_bytecode=True
from replay import t,worker,root,wt,PIN,digest,N,X,Y,P,flavors,load
from pathlib import Path
import math, csv, re, json, itertools, collections, hashlib
from statistics import stdev

t.set_num_threads(1)
t.set_default_dtype(t.float64)
out=(worker/'output.txt').read_text()
base,after=out.split('--- D139 post hoc, 2026-12-27 | absolute vs relative ---')
replay=Path('replay.txt').read_text()
assert digest(Path('scores.pt')) in replay and digest(Path('PREREG.md')) in replay and digest(Path('replay.py')) in replay
raw=t.load('scores.pt',weights_only=True)
assert raw['source']==digest(worker/'output.txt')
q,distribution,rename=raw['values']
xidx,yidx=map(list,zip(*itertools.permutations(range(len(N)),2)))
unique=collections.Counter()
lookup={}

def identity():
    assert digest(wt)==PIN
    assert hashlib.sha256(base.encode()).hexdigest() in after
    assert hashlib.sha256(base.encode()).hexdigest() in (worker/'POSTHOC.md').read_text()
    assert base.rstrip().endswith('D139 COMPLETE | ALL INTEGRITY GATES PASS') and after.rstrip().endswith('D139 POSTHOC COMPLETE | ALL INTEGRITY GATES PASS')
    for fn in ('PREREG.md','analyze.py','pages.tsv','pairs.tsv','poem.txt','POSTHOC.md','split.py'):
        h=digest(worker/fn); assert h in (after if fn in ('POSTHOC.md','split.py') else base)
        say('source digest matched',fn,h)
    say('Pre-append output digest',hashlib.sha256(base.encode()).hexdigest(),'matched POSTHOC.md and output')
    say('Worker modification times (ns, local metadata only):')
    for name in ['PREREG.md','analyze.py','pages.tsv','pairs.tsv','poem.txt','POSTHOC.md','split.py','output.txt','brief.md']:
        say(name,(worker/name).stat().st_mtime_ns)
    prereg=(worker/'PREREG.md').read_text()
    assert all(v in prereg for v in P+X+Y)
    assert (worker/'PREREG.md').stat().st_mtime_ns<(worker/'analyze.py').stat().st_mtime_ns<(worker/'pages.tsv').stat().st_mtime_ns
    assert (worker/'pairs.tsv').stat().st_mtime_ns<(worker/'POSTHOC.md').stat().st_mtime_ns<(worker/'output.txt').stat().st_mtime_ns
    b=(worker/'brief.md').read_text()
    assert b.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D139')
    assert re.findall('^## (.*)$',b,re.M)==['Verified','What it means','Open questions']
    assert len((worker/'index_line.txt').read_text().splitlines())==1
    proposed=json.loads((worker/'followups.json').read_text())
    assert len(proposed)<=2 and all(set(x)=={'title','goal'} and all(isinstance(v,str) and v.strip() for v in x.values()) for x in proposed)
    say('brief metadata and headings, one-line index, followups.json schema PASS; proposals',len(proposed))
    say('Sampler temperature 0.85, id 1 blocked after mixing. Paired 95% percentiles; 4096 draws of pages, seed 13927. Gates >=1.25×, >=1.10×, >=12/16, >=75%, per prereg.')

def require(text,block):
    rows=[s.strip() for s in block.splitlines()]
    assert text in rows, (text, [r for r in rows if r.split(':')[0]==text.split(':')[0]])
    unique['rows']+=1
    say('  '+text)

def check_stat(name,pages,block,draw):
    # Empirical quantiles of actual vectors of resampled whole pages, not a
    # matrix of count weights. SE from the individual page values.
    pages=pages.reshape(len(pages),-1).mean(-1)
    assert t.isfinite(pages).all()
    avg=math.fsum(pages.tolist())/len(pages)
    means=pages[draw].mean(1).sort().values
    def bound(p):
        j=(len(means)-1)*p; i=math.floor(j)
        return math.exp(float(means[i])*(1-j+i)+float(means[i+1])*(j-i))
    est,low,high=math.exp(avg),bound(.025),bound(.975)
    se=stdev(pages.tolist())/math.sqrt(len(pages)); factor=math.exp(2.8*se)
    txt=f'{name}: {est:.5f}× [{low:.5f}, {high:.5f}]  log={avg:+.6f} SE={se:.6f} detectable={factor:.5f}× positive_pages={int((pages>0).sum())}/{len(pages)}'
    require(txt,block)
    unique['intervals']+=1
    return est,low,high

def effects(z):
    # Page-by-page paired difference of differences, using the same Y in
    # each of the two left-slot comparisons. Each row/column appears equally.
    xy=z[:,xidx,yidx]
    ref=xy.mean(1)
    yr=z[:,16,yidx]-xy
    col=z[:,xidx,16]-xy
    direct=z[:,16,16,None]-z[:,xidx,16]
    resid=(direct-yr).mean(1)
    time=t.stack([z[:,16,16,None]-z[:,h,16,None]-z[:,16,:16]+z[:,h,:16] for h in range(17,21)],1).mean((1,2))
    return ref,yr.mean(1),col.mean(1),resid,time

def check_power():
    additive=t.arange(len(X))[:,None]*.003+t.arange(len(Y))[None,:]*.2-15
    null=effects(additive[None])[3].exp().item()
    additive[16,16]+=math.log(2)
    pos=effects(additive[None])[3].exp().item()
    assert abs(null-1)<1e-12 and abs(pos-2)<1e-12
    assert all((p+x+'。'+w)[-3:]==(P[1]+x+'。'+w)[-3:] for p in P[:2] for x in N for y in N for w in ['','我','我的','我的'+y[0]])
    say(f'Additive grid interaction {null:.6f}; planted cell {pos:.6f}; identical last-three histories for both arms at all four queries across ordinary pairs PASS')

def post(mode,a,conditional,draw):
    stem='Primary '+mode+' '+a+' AFTER 我的: compare 年年 to ordinary X'
    sub=after.split(stem)[1].split('Primary ')[0]
    new=conditional[:,16,16]; old=conditional[:,xidx,16]
    alt=conditional[:,16,yidx]; baseline=conditional[:,xidx,yidx]
    say(stem)
    require(f'arithmetic P(名字): 年年 {new.exp().mean()*100:.5f}% ordinary {old.exp().mean()*100:.5f}%',sub)
    m=(new[:,None]-old).mean(1); n=(alt-baseline).mean(1)
    e=(alt.exp().sum(1)/baseline.exp().sum(1)).log()
    for key,arg in [('absolute 名字 ratio',m),('ordinary Y ratio',n),('relative residual',m-n),('sensitivity: arithmetic ordinary Y ratio',e),('sensitivity: relative residual',new-old.exp().mean(1).log()-e)]:
        check_stat(key,arg,sub,draw)
    assert t.allclose(m-n,effects(conditional)[3],atol=1e-12)

def study(panel,sl,j,draw):
    mode=flavors[j]; title=f'==== {panel} {mode} ===='
    block=base.split(title)[1].split('====')[0]
    say(title)
    def stat(name,z):return check_stat(name,z,block,draw)
    first,particle,also=q[j,sl].unbind(-1)  # page x arm x first noun
    mine=first+particle; w=distribution[j,sl]; full=mine[:,:2,:,None]+w
    U,M,T,V,W,L,H,UT,MT=mine[:,:,:16].unbind(1)
    for i,p in enumerate(P):
        vals=[float(g[:,i,:16].exp().mean()) for g in (first,particle,mine,first+also)]
        require(p+' '+' '.join(f'{f:.8f}' for f in vals)+f' P(我的)={100*vals[2]:.5f}%',block)
    S=U-M; verb=(V+L-W-H)/2
    def diff(a):return a[:,0,:16]-a[:,1,:16]
    here=stat('S 我的 U/M',S)
    breadth=int((S.mean(0)>0).sum())
    require(f'switch positive X {breadth}/16 min/max {float(S.mean(0).min().exp()):.5f}× {float(S.mean(0).max().exp()):.5f}×',block)
    say('  arithmetic positive X',int((U.exp().mean(0)>M.exp().mean(0)).sum()),'of',len(N),'all first slots including time controls, geometric positive',int(((mine[:,0]-mine[:,1]).mean(0)>0).sum()),'of',len(X))
    stat('我 U/M',diff(first));stat('的 given 我 U/M',diff(particle));stat('我也 U/M',diff(first+also));stat('switch 我的 vs 我也',diff(particle-also))
    stat('我的 U/她的',U-T);stat('我的 M/她的',M-T);stat('我的 你有/我有',V-W);stat('我的 你愛/我愛',L-H)
    stat('我的 average verb switch',verb)
    specific=stat('S / verb switch',S-verb)
    absolute=stat('我的 U / average 你-verb',U-(V+L)/2)
    pa=particle[:,:,:16]
    stat('的 given 我 U / average 你-verb',pa[:,0]-pa[:,[3,5]].mean(1))
    stat('的 given 我 switch / verb switch',diff(pa)-pa[:,[3,5]].mean(1)+pa[:,[4,6]].mean(1))
    stat('S first sign ~',UT-MT)
    marked=diff(rename[j,sl]);stat('S with only local pronoun copy relabeled',marked);stat('S / relabeled S',S-marked)
    if not j%2:stat('S pointer ON/OFF',S-diff(q[j+1,sl,:,:,:2].sum(-1)))
    od=full[:,:,xidx,yidx]
    require('arithmetic P(我的Y) ordinary U,M '+' '.join(f'{float(od[:,a].exp().mean()):.10g}' for a in (0,1)),block)
    gap=full[:,0]-full[:,1]; pairs=gap[:,xidx,yidx]; only=w[:,0,xidx,yidx]-w[:,1,xidx,yidx]
    completed=stat('我的Y U/M',pairs);stat('Y given 我的 U/M',only)
    wins=int((pairs.mean(0)>0).sum());wins_y=int((only.mean(0)>0).sum())
    require(f'positive pair means {wins}/240 Y-only positive {wins_y}/240',block)
    unobserved=t.tensor([not any(raw['counts'].get((a,N[x],N[y]),0) for a in P[:2]) for x,y in zip(xidx,yidx)])
    novel=stat('我的Y archive-unseen U/M',pairs[:,unobserved]); nn=int(unobserved.sum()); nwins=int((pairs[:,unobserved].mean(0)>0).sum())
    require(f'unseen positive pair means {nwins}/{nn}',block)
    stat('小貓 as X, 我的 U/M',mine[:,0,-1]-mine[:,1,-1])
    for tp,g in [('X',gap[:,-1,:16]),('Y',gap[:,:16,-1])]:
        stat('小貓 as '+tp+', 我的Y U/M',g)
        require(f'positive partners {int((g.mean(0)>0).sum())}/16',block)
    def clear(z,bar=1.25): return z[0]>=bar and z[1]>1
    bars=(clear(here) and breadth>=12,clear(specific,1.10) and absolute[1]>1,clear(completed) and wins>=.75*len(xidx) and nn>=len(xidx)/2 and clear(novel) and nwins>=.75*nn)
    sign='REFUTED' if here[2]<1 else ('positive' if here[1]>1 else 'unclear')
    require('bars switch/specificity/completed '+' '.join(map(str,bars))+' switch direction '+sign,block)
    for i,p in enumerate(P[:2]):
        vals=[float(f.exp().mean()) for f in (mine[:,i,16],w[:,i,16,16],full[:,i,16,16])]
        require(p+' '+' '.join(f'{v:.8f}' for v in vals)+' '+' '.join(f'{v*100:.5f}%' for v in vals),block)
    yr=mine[:,0,16]-mine[:,1,16]
    stat('年年: 我的 U/M',yr);stat('年年: 我的 U/M vs ordinary S',yr-S.mean(1))
    stat('年年: 名字 given 我的 U/M',w[:,0,16,16]-w[:,1,16,16]);stat('年年: 我的名字 U/M',gap[:,16,16])
    interact=[]; time=[]
    for a,f,y in [('U',full[:,0],w[:,0]),('M',full[:,1],w[:,1]),('U/M',gap,w[:,0]-w[:,1])]:
        b,x,yx,i,dt=effects(f)
        assert float((i-effects(y)[3]).abs().max())<1e-10
        exact=f[:,16,16]
        require(f'{a} geometric ordinary {float(b.mean().exp()):.9g} exact {float(exact.mean().exp()):.9g}',block)
        stat(a+' exact / ordinary',exact-b);stat(a+' 年年 row excess',x);stat(a+' 名字 column excess',yx)
        interact.append(stat(a+' interaction I',i));time.append(stat(a+' I vs doubled times',dt))
    selective=clear(interact[0]) and clear(interact[2]) and time[0][1]>1
    require(f'positive special binding {selective} residual check by conditional Y PASS',block)
    assert sum('positive_pages=' in line for line in block.splitlines())==sum('positive_pages=' in line for line in block.splitlines() if '× [' in line)
    if j<2:
        for ix,x in enumerate(X):
            for iy,y in enumerate(Y):
                if x==y and x in N:continue
                u,v=mine[:,:,ix][:,:2].T; a,b=full[:,:,ix,iy].T; delta=w[:,0,ix,iy]-w[:,1,ix,iy]
                values=[float(vv.exp().mean()) for vv in (u,v,a,b)]+[float(vv.mean().exp()) for vv in (u-v,delta,a-b)]
                lookup[panel,mode,x,y]=values
        if panel=='primary':
            post(mode,'U',w[:,0],draw);post(mode,'M',w[:,1],draw)
    return bars,sign,selective

def check_last_digit(examples):
    # Re-evaluate only discordant print roundings using ordinary unbranched
    # teacher forcing. Neither tree packing nor copy subtraction is used here.
    if not examples:return
    m=load(threads=1)
    with open(worker/'pages.tsv') as inp:
        pages=[(r['panel'],json.loads(r['history_json'])) for r in csv.DictReader(inp,delimiter='\t')]
    for key,col,text,value in examples:
        panel,md,x,y=key
        histories=[s for p,s in pages if p==panel]
        seq=[s+a+x+'。我的'+y for s in histories for a in P[:2]]
        base_score=m._scores
        def mute(h,name,index):
            s=base_score(h,name,index)
            return s.fill_(-t.inf) if name=='pointer' else s
        if md.endswith('OFF'):m._scores=mute
        batches=[]
        for k in range(0,len(seq),16):
            subset=seq[k:k+16]; length=max(map(len,subset))
            ids=t.tensor([m.encode(s.ljust(length,'~')) for s in subset]); row=t.arange(len(subset))[:,None]
            idx=t.tensor([len(s) for s in subset])[:,None]+t.arange(-5,-1)
            z=m.forward(ids[:,:-1])[row,idx]
            z[...,1]=-t.inf
            batches.append((z/.85).log_softmax(-1).gather(-1,ids[row,idx+1,None]).squeeze(-1))
        if md.endswith('OFF'):del m._scores
        z=t.cat(batches).reshape(-1,2,4)
        head=z[:,:,:2].sum(-1); tail=z[:,:,2:].sum(-1); both=head+tail
        expected=[a[:,i].exp().mean().item() for a in (head,both) for i in (0,1)]+[(a[:,0]-a[:,1]).mean().exp().item() for a in (head,tail,both)]
        check=expected[col]
        assert abs(math.log(check/float(text)))<1e-8 and abs(math.log(check/value))<1e-8
        say('  last-place rounding',*key,'score column',col,'archived',text,'tree',f'{value:.16g}','unpacked',f'{check:.16g}','PASS')

def ledger():
    error=0.; num=0; literal=0; read=set()
    borderline=[]
    with (worker/'pairs.tsv').open(encoding='utf8') as file:
        rows=csv.reader(file,delimiter='\t')
        assert next(rows)==['panel','mode','X','Y','archive_U','archive_M','mean_q我的_U','mean_q我的_M','mean_q我的Y_U','mean_q我的Y_M','geo_我的_U/M','geo_Ygiven我的_U/M','geo_我的Y_U/M']
        for label,md,x,y,uc,mc,*stats in rows:
            key=(label,md,x,y)
            assert key not in read and key in lookup and len(stats)==7
            read.add(key)
            assert [int(uc),int(mc)]==[raw['counts'].get((a,x,y),0) for a in P[:2]]
            for col,(s,v) in enumerate(zip(stats,lookup[key])):
                if s!=f'{v:.12g}':borderline.append((key,col,s,v))
                num+=1; literal+=s==f'{v:.12g}'; error=max(error,abs(math.log(float(s)/v)))
    assert read==lookup.keys() and error<1e-8
    say('pairs.tsv unique and exhaustive rows',len(read),'both archive counts matched throughout; probability fields',num,'identically formatted',literal,'worst absolute log error with TSV rounding',error,'PASS')
    say('last-place print differences',len(borderline))
    check_last_digit(borderline)

def receipts():
    # Document the exact worker output line behind every reported number.
    # In addition to the recomputation checks above, bind each token to the
    # intended source, including cases where the same decimal appears twice.
    src=out.splitlines()
    links={
      'brief.md':{2:[1],4:[1],8:[574],10:[7,18,23],12:[20,8,41],16:[34,35,42],17:[102,103,110],19:[64,62,131,129,68,135,9],20:[36,37,39,120,110,114,113],21:[58,57],25:[24,21,314,382],27:[74,75,84,90,96,8,163],29:[583,584,585],33:[24],41:[1]},
      'index_line.txt':{1:[1,574,34,35,7,64,131,23,96]},
      'followups.json':{1:[1,584,585]}}
    for file,ref in links.items():
        body=(worker/file).read_text(); say('number concordance:',file,digest(worker/file)); total=0
        for n,line in enumerate(body.splitlines(),1):
            toks=re.findall(r'D?\d+(?:[./]\d+)?(?:×|%)?',line)
            if not toks:continue
            selected=[]
            for tok in toks:
                want=ref[n]
                # Include the tag eim1, which is the 1 in EIM-1 on line 1.
                hits=[a for a in want if re.search(r'(?<![\d.])'+re.escape(tok)+r'(?![\d.])',src[a-1])]
                assert hits,(file,n,tok,want)
                selected.append(f'{tok}@{hits[0]}'); total+=1
            say(f'  L{n}',*selected)
        say(' ',total,'tokens missing 0 PASS')

def main():
    print(replay,end='',file=f)
    say('audit.py',digest(Path('audit.py')))
    identity();check_power()
    results={}
    for name,sl in [('primary',slice(0,128)),('transport',slice(128,192))]:
        size=sl.stop-sl.start
        resample=t.randint(size,(4096,size),generator=t.Generator().manual_seed(13927))
        for j in range(len(flavors)):results[name,j]=study(name,sl,j,resample)
    assert unique['intervals']==out.count('positive_pages=')
    say('reproduced output rows',unique['rows'],'including all ratio/interval/SE/detectable/positive-page lines',unique['intervals'])
    ledger();receipts()
    A,B=results['primary',0],results['primary',1]
    status='SUPPORTED' if all(A[0]) else ('PARTIAL' if any(A[0]) or all(B[0]) else 'NOT SUPPORTED')
    msg=f'PRIMARY registered stock productive switch: {status} stock bars {sum(A[0])}/3 OFF bars {sum(B[0])}/3 stock direction REFUTED {A[1]=="REFUTED"} positive special binding ON/OFF {A[2]} {B[2]}'
    assert msg in base
    say(msg)
    # The assertion about helping the rival is directly testable on matched
    # histories for the four-character continuation, not reach of the cue.
    joint=q[:2,:128,:2,16,:2].sum(-1)+distribution[:2,:128,:,16,16]
    prob=joint.exp().mean(1)
    say('年年→我的名字 stock / muted using arithmetic means in U and M',*(f'{v:.6f}' for v in (prob[0]/prob[1]).tolist()))
    say('年年→我的名字 stock minus muted, U and M',*(f'{v:.6f}' for v in (prob[0]-prob[1]).tolist()))
    assert digest(wt)==PIN and digest(worker/'output.txt')==raw['source']
    say('Final source and weight pins intact',digest(wt),'ALL CHECKS PASS')
    print(msg);print('pairs',len(lookup),'intervals',unique['intervals'],'ALL CHECKS PASS')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8') as f:
        def say(*values):print(*values,file=f,flush=True)
        main()
