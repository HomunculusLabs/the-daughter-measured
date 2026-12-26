"""Independent D66 verification. Plain dpy analyze.py. No model writes or sampling of new text."""
import sys, os
sys.dont_write_bytecode=True
from pathlib import Path
here=Path.cwd(); assert Path(__file__).resolve().parent==here and here.name=='20261225-burn-D66-brief-v'
os.environ.update(TMPDIR=str(here),PYTHONDONTWRITEBYTECODE='1')
import hashlib, csv, json, itertools, collections, math, statistics, gzip, re, subprocess, warnings
from datetime import datetime,timedelta
warnings.filterwarnings('ignore', message='Failed to initialize NumPy')
import torch as t
t.set_num_threads(1)
sys.path.insert(0,str(here.parents[1])); from tools.common import load, WDIR
src=here.with_name('20261225-xmas-D66'); writer=here.with_name('20261225-burn-D66-brief')
D58=here.with_name('20261225-xmas-D58'); D15=here.with_name('20261224-wave2-D15'); D36=here.with_name('20261224-wave4-D36'); D19=here.with_name('20261224-wave3-D19')
W=Path(WDIR)/'model.safetensors'; SHA='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
report=open('independent.txt','w')
def emit(*a):print(*a,file=report,flush=True); print(*a,flush=True)
check_count=0
def check(ok,desc):
    global check_count
    if not ok:emit('MISMATCH',desc);raise AssertionError(desc)
    check_count+=1

def rows(file):return list(csv.DictReader(file.open(),delimiter='\t'))
base=(src/'PREREG-as-registered.md').read_bytes(); pre=(src/'PREREG.md').read_bytes(); stamps=(src/'prereg-stamp.txt').read_text()
check(pre.startswith(base),'append-only prereg');jieba=Path('/usr/share/opencc/jieba_dict/jieba.dict.utf8')
for p in (src/'PREREG-as-registered.md',src/'clauses.txt',jieba):check(sha(p) in stamps,str(p));emit(p.name,sha(p))
check(hashlib.sha256(pre.split(b'## Deviations')[0]).hexdigest() in stamps,'prereg prefix')
for p in (src/'PREREG.md',src/'analyze.py',src/'output.txt',src/'verify.txt',src/'alphabet.tsv',writer/'PREREG.md',writer/'brief.md',writer/'index_line.txt',here/'PREREG.md'):
    emit('Record',p.parent.name,p.name,sha(p),datetime.fromtimestamp(p.stat().st_mtime).isoformat())
emit('registered prefix/clauses intact; file times consistent, not proof of unseen history')
emit('editor directory has output.txt:',(writer/'output.txt').exists(),'scientific record',src/'output.txt')
check(sha(W)==SHA,'start hash');emit('Weights start',sha(W),'CPU threads',t.get_num_threads())
m=load(threads=1);v=json.loads((Path(WDIR)/'config.json').read_text())['vocab'];idx={c:i for i,c in enumerate(v)}
check(v==m.vocab and len(idx)==384,'alphabet')
bias=m.W['bias'];check(t.equal(bias,bias[0].expand_as(bias)),'bias rows identical')
# Count scale from the lowest observed smoothed probability; no fixed corpus sum as input.
smooth=(bias[0]-bias[0].amin()).exp(); obs=(smooth.round().long()-1).tolist(); T=dict(zip(v,obs))
show=lambda c: {'\n':'⏎',' ':'␣'}.get(c,c)
labels=m.W['descriptors'][:96].T.gt(.3); tags={c:set(labels[i].nonzero().flatten().tolist()) for i,c in enumerate(v)}
sheet={a[0]:a[1:3] for l in (D15/'sheet.tsv').read_text().splitlines() if not l.startswith('#') for a in [l.split('\t')]}
for c in v:
    cnt,rr=sheet[show(c)];check(int(cnt)==T[c]+1 and tags[c]==set(int(x) for x in rr.split(',') if x),'sheet '+show(c))
check(sum(obs)==57330 and T['~']==1689 and T['貓']==T['幸']==0,'census')
emit('raw exp(bias-min) max abs rounding error',float((smooth-smooth.round()).abs().max()),'bias and descriptors agree with D15',len(idx),'of',len(v),'census',f'{sum(obs):,}','~',f'{T["~"]:,}','zero counts',''.join(c for c in v if T[c]==0))
# Log-domain prefix and suffix masses for each fixed position. Descending count grid; use symmetric
# erfc for stable two-tail bin integrals. Score external context before multiplying in the local count.
D=t.float64
var=lambda x:.0575*x+(.0522*x)**2

def infer(chars,top,mult=1):
    levels=list(range(1,101)); g=100.
    while g<top:g*=1.01;levels.append(g)
    s=t.tensor(levels[::-1],dtype=D);y=t.tensor([T[c] for c in chars],dtype=D).view(-1,1)
    a=(s-y).abs();scale=(2*mult*var(s)).sqrt()
    noise=.863/2*(t.erfc((a-.5)/scale)-t.erfc((a+.5)/scale))
    below=.123*(y<s).double()/s;above=.014*((y>s)&(y<=2*s)).double()/s
    like=noise+below+above;log_prior=-s.clamp(max=100).log();terms=like.log()+log_prior
    def message(l):
        cursor=t.zeros_like(s); res=[]
        for row in l:
            res.append(cursor);cursor=t.logcumsumexp(row+cursor,0);cursor-=cursor.max().clone()
        return t.stack(res)
    ctx=message(terms)+message(terms.flip([0,1])).flip([0,1])+log_prior
    q=ctx.softmax(1);joint=q*like; norm=joint.sum(1);post=joint/norm[:,None]
    def quant(p):
        cum=p.flip([1]).cumsum(1); return [s.flip([0])[(cum<k).sum(1)] for k in (.5,.05,.95)]
    stats=t.stack([*quant(post),*quant(q),(q*below).sum(1)/norm,(q*above).sum(1)/norm,((q*(s-(q@s)[:,None])**2).sum(1)).sqrt()],1)
    check(bool(t.isfinite(stats).all()),'finite posterior')
    return dict(zip(chars,stats.tolist()))

old=rows(D36/'displacement.tsv'); oldmap={r['character']:r for r in old};han=list(oldmap); hset=set(han)
check(han==[c for c in v if '\u3400'<=c<='\u9fff'],'D36 character order')
previous=[c for c in han if oldmap[c]['place_suggests']]
for top in [20000,1300]:
    cmp=infer(previous,top);off=[];different=[]
    for c in previous:
        r=oldmap[c];ref=float(r['place_suggests']);s,*_=cmp[c];lo,hi=cmp[c][6:8]
        if abs(s-ref)>max(1,.02*ref):off.append(f'{c} {s:.0f} against {ref:.0f}')
        call='too rare' if lo>=.9 else 'too common' if hi>=.9 else 'perhaps too rare' if lo>=.5 else 'perhaps too common' if hi>=.5 else ''
        if call!=r['call']:different.append(c)
    emit(f'D36 gate on {len(cmp)} non-mark signs; cap {top:,}, different calls {different}, outside 1 or 2% {off}:',('BLOCKED as registered' if off else 'PASS on amended range'))
    check(not different and off==(['了 875 against 849','唱 800 against 777'] if top==20000 else []),'D36 gate')

post=infer(v[2:],20000);dub=infer(v[2:],20000,2)
cl={v[0]:'NONE',v[1]:'NONE'}
for c,r in post.items():
    if r[5]>1.5*r[4]:cl[c]='WIDE';continue
    cl[c]='in line'
    for i,k in [(6,'DEFICIT'),(7,'EXCESS')]:
        if r[i]>=.9:cl[c]=k+(' solid' if dub[c][i]>=.9 else ' likely')
        elif r[i]>=.5:cl[c]=k.lower()+'?'

# Compare every numeric field at its export precision, not just a count or a sampled row.
record=(src/'output.txt').read_text().splitlines(); tab=rows(src/'alphabet.tsv');check(len(tab)==len(v),'size')
for i,c in enumerate(v):
    f=tab[i];line=record[23+i];right=','.join(map(str,sorted(tags[c])))
    check([f['place'],f['sign'],f['read'],f['class'],f['tag_rows']]==[str(i+1),show(c),str(T[c]),cl[c],right],'row '+show(c))
    check(line.split()[:4]==[str(i+1),show(c),'read',str(T[c])] and cl[c] in line,'printed '+show(c))
    if i<2:continue
    r=post[c];pr=[*r[6:8],*dub[c][6:8]]
    check(list(f.values())[3:13]==[*(f'{n:.4g}' for n in r[:6]),*(f'{n:.4f}' for n in pr)],'table quantiles and p '+show(c))
    found=re.findall(r'\d+(?:\.\d+)?',line.split('expected')[1].split(cl[c])[0]);target=[*(f'{n:.0f}' for n in r[:6]),*(f'{n:.3f}' for n in pr[:2]),'2',*(f'{n:.3f}' for n in pr[2:])]
    check(found==target,('printed quantiles',c,found,target))
emit('Matched 384 of 384 signs including 382 posterior summaries: both sets of 90% intervals, medians, P at both variances, classes, reads and tags. Counts:',collections.Counter(cl.values()))
for typ in sorted(set(cl.values())):
    if typ=='in line':continue
    emit(typ,' '.join(f'{show(c)} {T[c]}/'+(f'{post[c][3]:.0f}' if c in post else '--') for c in v if cl[c]==typ))
J=[c for c in han if cl[c]!='WIDE'];L=[c for c in J if cl[c].startswith('DEFICIT')];H=[c for c in J if cl[c].startswith('EXCESS')]
check(L==[c for c in han if oldmap[c]['call']=='too rare'] and H==[c for c in han if oldmap[c]['call']=='too common'],'D36 call lists')
gaps={c:post[c][3]-T[c] for c in J};loss=sum(gaps[c] for c in L);gain=-sum(gaps[c] for c in H)
emit('Judged Han',len(J),'deficits',len(L),'excesses',len(H),'full precision',loss,gain,'rounded visible gaps', round(loss), round(gain),'required gain at least',loss/2,'(not exactly 438)')
check((round(loss),round(gain))==(877,37),'visible gaps')
emit('Row 7 full census',sum(T[c] for c in J if 7 in tags[c]),'members',''.join(c for c in J if 7 in tags[c]),'deficits',''.join(c for c in L if 7 in tags[c]))
# Different pseudorandom stream from either existing script. Within fixed octiles, permute labels for a whole scan.
gen=t.Generator().manual_seed(6620261225)
cut=[round(i*len(J)/8) for i in range(9)];blocks=[J[i:j] for i,j in itertools.pairwise(cut)]
bar=.05/96

def scan(col,peel):
    groups=[[c for c in block if not peel or 7 not in tags[c]] for block in blocks];live=sum(groups,[])
    M=labels[[idx[c] for c in live]].double();valid=t.where(M.sum(0)>=3)[0];M=M[:,valid]
    sets=[t.tensor([post[c][col] for c in b],dtype=D) for b in groups]
    observed=t.cat(sets)@M; hits=t.zeros_like(observed);N=50000
    for _ in range(N//1000):
        shuffled=t.cat([p[t.rand((1000,len(p)),dtype=D,generator=gen).argsort(1)] for p in sets],1)
        hits+=((shuffled@M)>=observed-1e-11).sum(0)
    best=sorted(((int(n)+1)/(N+1),row) for n,row in zip(hits,valid.tolist()))
    emit('Fresh scan',N,'side',('deficit' if col==6 else 'excess'),'row 7 removed',peel,'eligible rows',len(valid),'leaders (p,row)',best[:4])
    return groups

# Additional conditional row draws: sample only the ranks occupied by this row, uniform without replacement in each block.
def focus(r,groups,col,N=500000):
    vals=[];total=0.;hits=0;n=0
    for b in groups:
        mem=[c for c in b if r in tags[c]];k=len(mem);n+=k
        if k:
            total+=sum(post[c][col] for c in mem);vals.append((t.tensor([post[c][col] for c in b],dtype=D),k))
    for _ in range(N//10000):
        random_sum=t.zeros(10000,dtype=D)
        for x,k in vals:
            # Sequentially deal k distinct indices to each replicate; fixed-size octile sampling without ranking floats.
            grid=t.arange(len(x)).repeat(10000,1);ix=t.arange(10000)
            for h in range(k):
                at=t.randint(h,len(x),(10000,),generator=gen);random_sum+=x[grid[ix,at]];grid[ix,at]=grid[:,h].clone()
        hits+=int((random_sum>=total-1e-11).sum())
    p=(hits+1)/(N+1)
    emit('Row',r,'n',n,'mean',f'{total/n:.3f}','fresh conditional',hits,'of',N,'p',f'{p:.7f}','vs',bar,'pass',p<bar)
    return p
raw=scan(6,False);peeled=scan(6,True);plus=scan(7,False)
pr7=focus(7,raw,6);pr88=focus(88,raw,6);pr30=focus(30,peeled,6);p88p=focus(88,peeled,6,100000);p44=focus(44,plus,7,100000)
check(pr7<bar and p88p>bar and p44>bar,'strong signal / overlap / nonhit')
# Word requirement, lexical construction independent of D66. Hypothesis unit = unordered pair in either simplified spelling.
conv=subprocess.run(['opencc','-c','t2s'],input='\n'.join(J)+'\n',capture_output=True,check=True,text=True).stdout.splitlines()
check(len(conv)==len(J),'simplified chars'); simp=dict(zip(J,conv)); lex=set()
for line in jieba.open():
    word,n,*_=line.split()
    if len(word)==2 and int(n)>=10 and word[0]!=word[1]:lex.add(word)

def isword(a,b):return simp[a]+simp[b] in lex or simp[b]+simp[a] in lex
Wmat=t.tensor([[int(isword(a,b)) for b in J] for a in J],dtype=t.int32)
for group in (L,H):
    ns=[len(set(b)&set(group)) for b in blocks];N=30000
    pairs=[(i,j) for i,j in itertools.combinations(range(len(group)),2) if isword(group[i],group[j])]
    samples=t.cat([t.rand((N,len(b)),generator=gen,dtype=D).argsort(1)[:,:k]+start for k,b,start in zip(ns,blocks,cut) if k],1)
    a,b=t.triu_indices(len(group),len(group),1); null=t.cat([Wmat[batch[:,a],batch[:,b]].sum(1) for batch in samples.split(1000)])
    tail=lambda nums,thresh:(1+int((nums>=thresh).sum()))/(len(nums)+1)
    crit=lambda nums:next(x for x in range(int(nums.max())+2) if tail(nums,x)<.05)
    emit('Word',len(group),'octile calls',ns,'observed',len(pairs),'null mean',float(null.double().mean()),'p',tail(null,len(pairs)),'minimum passing pair count in fresh null',crit(null))
    check(len(pairs)==(31 if group==L else 1) and tail(null,len(pairs))>.05,'word result')
    if len(pairs)<3:continue
    order=t.cat([t.arange(len(group))[None],t.rand(N,len(group),dtype=D,generator=gen).argsort(1)])
    a,b=zip(*pairs)
    for column in (3,0):
        z=t.tensor([post[c][column]-T[c] for c in group],dtype=D);varz=t.tensor([var(post[c][column])+post[c][8]**2 for c in group],dtype=D)
        match=(z[:,None]-z[None,:]).square()<=1.645**2*(varz[:,None]+varz[None,:]);counts=match[order[:,a],order[:,b]].sum(1)
        emit('Gap compatibility',('by place' if column==3 else 'all-data S diagnostic'),'agreements',int(counts[0]),'of',len(pairs),'share',float(counts[0])/len(pairs),'fresh shuffled share',float(counts[1:].double().mean())/len(pairs),'p',tail(counts[1:],counts[0]),'minimum passing',crit(counts[1:]))
        check(tail(counts[1:],counts[0])>.05,'equal-loss failed')
emit('D36 earlier power evidence, not D66 power:')
for line in (D36/'output.txt').read_text().splitlines()[373:377]:emit(line)
# Direction cross-check: D58 extracted passages, strict time and size cut; midrank times, exact two-sided tail via subset DP.
D58text=(D58/'output.txt').read_text();Z={}
for line in re.finditer(r'^(Z\d\d) .*?\] (.*?) (12-1\d \d\d:\d\d:\d\d) .*?\n +([^\n]+)',D58text,re.M):
    z,author,tm,txt=line.groups(); Z[z]=(tm,txt,author)
check(len(Z)==33,'D58 dated items')
cutoff='12-18 16:49:26';skip={'Z08','Z10','Z14','Z16','Z25','Z28'}
score={c:math.log((post[c][0]+.5)/(T[c]+.5)) for c in J}
leans={}
for z,(tm,txt,author) in Z.items():
    seq=[score[c] for c in txt if c in score]
    if z not in skip and seq:leans[z]=(statistics.mean(seq),tm,len(seq))
use=[z for z,(s,tm,n) in leans.items() if n>=5 and tm<cutoff]; order=sorted((z for z in leans if leans[z][2]>=4), key=lambda z:-leans[z][0]);emit('Exploratory selection (>=4), not the vote',[(z,leans[z]) for z in order[:3]])
# centered ranks in doubled units, including ties
ranks=lambda a:[sum((x>y)-(x<y) for y in a) for x in a]
def rho(a,b):
    x,y=ranks(a),ranks(b);return sum(i*j for i,j in zip(x,y))/math.sqrt(sum(i*i for i in x)*sum(j*j for j in y))
x=[leans[z][1] for z in use];y=[leans[z][0] for z in use];R=rho(x,y);rx,ry=ranks(x),ranks(y);d=abs(sum(a*b for a,b in zip(rx,ry)))
states={0:{0:1}}
for a in rx:
    nxt={}
    for mask,dist in states.items():
        for j,b in enumerate(ry):
            if mask&(1<<j):continue
            target=nxt.setdefault(mask|(1<<j),collections.defaultdict(int));shift=a*b
            for k,cnt in dist.items():target[k+shift]+=cnt
    states=nxt
final=next(iter(states.values()));tot=sum(final.values());tail=sum(n for d0,n in final.items() if abs(d0)>=d)
check(tot==math.factorial(len(use)) and len(use)==13 and round(R,3)==.605 and tail/tot<.05,'A exact')
emit('A',len(use),'eligible',use,'Spearman',R,'exact two-sided',tail,'of',tot,tail/tot,'vs original MC p = 0.03201. Foreseen and selected, not independent.')
# Time-filter the actual utterance pool using D58 data parser, not D66 btest. Preserve chart/agent/time deduplication.
sys.path.insert(0,str(D58));import pages
page,rawrows,fig,entries,_=pages.items()
check(hashlib.sha256(page.encode()).hexdigest()=='9a702a3738a1207a98db859c7cc6419e258a751e3ecbe4a1b39e1fdc86a8fb25','archive')
for e in entries:
    if e['id']=='N008':emit('Page training label',e['when'],e['text']);check('earlier training set' in e['text'],'time')
    if e['id']=='P058':emit('Hooke source',e['agent'],e['when'],'我的姐姐叫影。' in e['text']);check(e['agent']=='Hooke' and e['when']=='15:16:11' and '我的姐姐叫影。' in e['text'],'quote')
U=collections.defaultdict(list)
for e in entries:
    if e['group']=='work' or e['group']=='message' and not e['channel'].startswith(('employee','OpenAI')):U[e['agent'],e['when']].append(e['text'])
for name in ['drift','flags','encoded']:
    for k,ex in fig[name]['values']['excerpts'].items():
        when=datetime.strptime(k,'%Y-%m-%dT%H:%MZ')-timedelta(hours=8)
        for item in ex:U[item['agent'],when.strftime('%m-%d ')+item['time']].append(item['text'])
Dpat=re.compile(r'(?i)\b(sisters?|hair|gr[ae]y|old|lucky?|luck|fortune|fortunate|cats?)\b|\bolder\b(?!\s+sister)|[姊姐妹老]|白[髮頭]')
Epat=re.compile(r'(?i)\b(wine|cups?|drank|drunk|drops?|droplets?)\b|\b(drink|toast|sip|pour|drip)\w*|[酒杯滴]')
U0={k:' '.join(l) for k,l in U.items() if len(k[1])==14 and k[1]<cutoff}
Aset={k for k,txt in U0.items() if Dpat.search(txt)};Bset={k for k,txt in U0.items() if Epat.search(txt)}
emit('B independent time denominator audit',len(U),'all agent-second entries;',len(U0),'eligible;',len(Aset),'deficit;',len(Bset),'excess; overlap',Aset&Bset,'excluded',len(U)-len(U0))
check(len(Aset)==12 and len(Bset)==2 and len(U)>len(U0),'B word hits vs eligible count')
# Registered row-to-report mapping, derived from raw tags and census.
themes=fig['training']['values']['themes'];tr=[r['count'] for r in themes]
def rowset(s):
    out=set()
    for part in s.split():
        a,*rest=map(int,part.split('-'));out.update(range(a,rest[0]+1) if rest else {a})
    return out
mapping=[rowset(q) for q in ['12-15 17-21','16 32-38 41 92','23 26 27','22 24 25 28 81 82','10 11 44 45 50 87','52-54 95','29-31 39 40 46 47 89 91','2-5 94','42','58-62','49 57','43 51 55','6-9 48 88']]
masses=[0.]*len(mapping)
for c in han:
    rr=[i for i,rr in enumerate(mapping) if tags[c]&rr]
    for i in rr:masses[i]+=T[c]/len(rr)
emit('Report',len(tr),min(themes,key=lambda r:r['count']),'of',f'{sum(tr):,}','lens',rho(tr,masses))
check(round(rho(tr,masses),3)==-.036 and sum(tr)==1689 and min(tr)==14,'theme lens')
# D: tail residues from true note clauses, local Gaussian mixture with uniform floor.
ctx=''; group=None; notes=collections.Counter(); wins=collections.defaultdict(list); grp={};miss=0
for line in (src/'clauses.txt').read_text().splitlines():
    if line.startswith('@'):
        ident,group,*_=map(str.strip,line[1:].split('|'));grp[ident]=group;ctx='~';continue
    if line=='#':ctx='~';continue
    if not line or line.startswith('#'):continue
    opts=[p.strip() for p in line.split('|')];new=opts[0].endswith('/');opts[0]=opts[0].rstrip('/')
    if group=='N':notes.update(c for c in opts[0] if idx.get(c,0)>=128)
    if len(opts)>1:
        ids=t.tensor([m.encode(ctx+q) for q in opts]);cache={};lp=m.forward(ids,cache); # stock: remove pointer mass from each token's own probability
        probs=lp.exp();probs.scatter_add_(2,ids[:,None,:].expand_as(cache['copy']),-cache['copy']);pure=(probs/probs.sum(2,keepdim=True)).log()-bias[0].log_softmax(0)
        scores=[]
        for j,q in enumerate(opts):
            seq=[float(pure[j,pos-1,idx[c]]) for pos,c in enumerate(q,len(ctx)) if c in hset];scores.append(statistics.mean(seq))
        wins[ident].append(statistics.mean((s<scores[0])+.5*(s==scores[0]) for s in scores[1:]))
    ctx+=opts[0]+('\n' if new else '')
for z,lst in wins.items():check(any(' '+z+' ' in s and s.endswith(str(lst)) for s in record[550:573]),'clause '+z)
lowAvg=lambda group:statistics.mean(k for z,ls in wins.items() for k in ls if grp[z]==group)
emit('C: via subtracting cached copy mass from stock forward; scored clauses',sum(map(len,wins.values())),'notes',f'{lowAvg("N"):.3f}','late',f'{lowAvg("L"):.3f}','Z01',f'{statistics.mean(wins["Z01"]):.3f}','Z32',wins['Z32'],'VOID')
tail=v[128:];near=lambda c,k:sorted((x for x in tail if x!=c and x not in notes),key=lambda x:(abs(idx[c]-idx[x]),idx[x]))[:k]
level={c:statistics.median(T[x] for x in near(c,10)) for c in tail};dev={c:T[c]-level[c] for c in tail}
def ll(c,diff):
    x=dev[c]-diff*notes[c];uniform=level[c]+10
    return math.log(.95*statistics.mean(math.exp(-.5*(x-dev[u])**2)/math.sqrt(2*math.pi) for u in near(c,60))+.05*(abs(x)<=uniform)/(2*uniform))
logs=[sum(ll(c,j) for c in notes) for j in [-1,0,1]];lr=math.exp(logs[1]-max(logs[0],logs[-1]));emit('D',notes,'log likelihoods',logs,'best SAME over next',lr)
check(lr>=10 and round(lr,1)==10.1,'order test')
for name in ('T1-star','T1-OFF-star','T1'):
    s=gzip.open(D19/('corpus-'+name+'.txt.gz'),'rt').read();ps=set('我你妳君汝她他');k=sum(c=='＊' and a in ps and b in ps for a,c,b in zip(s,s[1:],s[2:]))
    if name=='T1':
        den=sum(1+len(part) for part in s.split('~') if part);emit('娘啊',s.count('娘啊'),'of',den,'extrapolated',s.count('娘啊')*sum(obs)/den);check(round(s.count('娘啊')*sum(obs)/den,1)==7.8,'娘啊');continue
    # Garwood limits via inversion of chi squared CDF using torch.special.gammainc.
    def chi_half(n,p):
        lo,hi=0.,3.*n
        for _ in range(48):
            mid=(lo+hi)*.5
            if t.special.gammainc(t.tensor(n,dtype=D),t.tensor(mid,dtype=D))<p:lo=mid
            else:hi=mid
        return mid
    ww=[round(x*sum(obs)/len(s),1) for x in (k,chi_half(k,.025),chi_half(k+1,.975))];emit('W generated',name,k,'of',len(s),'scaled est/limits',ww)
    check(ww==([33.1,29.1,37.6] if name=='T1-star' else [31.9,27.9,36.3]),'wave')
# D53: recount, no boundary crossing. Validate actual sample size, unrestricted word rates versus closed-stanza subset.
tally=collections.Counter(); nearwarm=collections.Counter(); pairs=collections.Counter()
with gzip.open(here.with_name('20261225-wave7-D53')/'poems.jsonl.gz','rt') as poems:
    for n,line in enumerate(poems,1):
        s=json.loads(line);tally['all']+=len(s);tally['花']+=s.count('花')
        for c in '念隨':tally[c]+=s[:-1].count(c);tally[c+'花']+=s.count(c+'花')
        if not set(s)&set('暖酒杯'):continue
        for p in s.split('~')[1:-1]:
            if '酒' in p:pairs['酒']+=1
            if '杯' in p:pairs['杯']+=1
            if '酒' in p and '杯' in p:pairs['both']+=1
            for hit in re.finditer('暖',p):
                nearwarm['all']+=1;window=p[max(hit.start()-3,0):hit.end()+3]
                for c in '名我':nearwarm[c]+=int(c in window)
freq=[round(tally['花']/tally['all'],4)]+[round(tally[c+'花']/tally[c],4) for c in '念隨']+[round(nearwarm[c]/nearwarm['all'],3) for c in '名我']
emit('D53 generated',f'{n:,}',tally,'completed stanzas',nearwarm,pairs,'rates',freq)
check(n==290000 and freq==[.0076,.0116,.0145,.011,.172],'D53 rates')
check(sha(W)==SHA,'end weights');emit('weights end',sha(W));emit('OK independent assertions',check_count,'registered BLOCKED; amended PARTIALLY SUPPORTED; direction UNRESOLVED.')
