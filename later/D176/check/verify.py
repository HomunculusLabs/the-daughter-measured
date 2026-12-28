"""Read-only D176-v. Run via campaign dpy from this directory.
No imports from D176 or D109. Use independent per-sequence tensor inference
and unnormalized scores as well as stock comparisons.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from collections import Counter,defaultdict
from itertools import product
from hashlib import sha256
from datetime import datetime
import os, json, re, csv, gzip, copy, math, traceback
here=Path(__file__).resolve().parent
assert here==Path.cwd() and here.name=='20261227-burn-D176-v'
sys.path.insert(0,str(here.parents[1]))
A=here.parent/'20261227-burn-D176'
B=here.parent/'20261227-burn-D109'
stock=Path.home()/'Projects/daughter-eim1'
wf=stock/'weights/daughter-eim1/model.safetensors'
WANT='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
PERSON='你妳我他她吾汝君自人誰兒女童姊姐娘妹'
read=lambda p:p.read_text(encoding='utf-8')
def tab(p):
    with p.open(newline='',encoding='utf8') as f: return list(csv.DictReader(f,delimiter='\t'))
def hashfile(p): return sha256(p.read_bytes()).hexdigest()
def stamp(): return datetime.now().astimezone().isoformat(timespec='seconds')
orig=read(A/'output.txt'); lines=['']+orig.splitlines()
errors=defaultdict(float); scores=Counter()
def check(name,x,y,lim=1e-8):
    x=torch.as_tensor(x,dtype=torch.float64); y=torch.as_tensor(y,dtype=torch.float64)
    assert x.shape==y.shape,(name,x.shape,y.shape)
    assert torch.equal(x.isnan(),y.isnan()) and not (x.isinf().any() or y.isinf().any()),name
    e=float((x.nan_to_num()-y.nan_to_num()).abs().max())
    assert e<lim,(name,e)
    errors[name]=max(errors[name],e); scores[name]+=x.numel()

def sources():
    print('D176-v',stamp(),'registration',hashfile(here/'PREREG.md'))
    print('start stock',hashfile(wf));assert hashfile(wf)==WANT
    print('source files (mtime only supports chronology; it cannot prove intent)')
    for f in sorted(A.iterdir(),key=lambda p:p.stat().st_mtime):
        h=hashfile(f); print(f.name,datetime.fromtimestamp(f.stat().st_mtime).astimezone().isoformat(),h)
        if f.name not in {'ready.json','check.py','sizing.py','index_line.txt','brief.md','followups.json','generation.txt','output.txt'}:assert h in orig
    for f in [stock/'daughter.py',wf,wf.with_name('config.json'),here.parents[1]/'tools/common.py',B/'d26_draw.py',B/'prefixes.tsv']:
        assert orig.count(hashfile(f))>=4
    assert hashfile(A/'d26_draw.py')==hashfile(B/'d26_draw.py')==hashfile(here.parent/'20261225-burn-D26-repl/sample.py')
    meta=json.loads(read(A/'ready.json'));assert meta['count']==32000
    for fld,name in {'log':'generation.txt','prereg':'PREREG.md','digest':'poems.jsonl.gz','prepare':'prepare.py'}.items():assert hashfile(A/name)==meta[fld]
    assert orig.startswith(read(A/'generation.txt')) and orig.endswith('ALL CHECKS PASS\n')
    base=orig.split('=== EXPLORATORY DIAGNOSTIC')[0]; h=sha256(base.encode()).hexdigest()
    assert h in read(A/'ADDENDUM.md') and h in orig and base.endswith('ALL CHECKS PASS\n')
    assert hashfile(A/'PREREG.md')=='41e6cd26e7643340f053a6e896275d4293d95b47e9fee9926d52a7af722c191f'
    assert (A/'PREREG.md').stat().st_mtime<(A/'prepare.py').stat().st_mtime<(A/'poems.jsonl.gz').stat().st_mtime<(A/'sites.tsv').stat().st_mtime<(A/'ADDENDUM.md').stat().st_mtime<(A/'diagnose.py').stat().st_mtime<(A/'output.txt').stat().st_mtime
    print('Generation manifest and pins PASS; D26-repl draw identical; D176 pre-addendum output SHA',h)
    assert read(A/'brief.md').startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
    assert re.findall('^## (.*)$',read(A/'brief.md'),re.M)==['Verified','What it means','Open questions']
    assert len(read(A/'index_line.txt').splitlines())==1
    follow=json.loads(read(A/'followups.json'));assert len(follow)==1 and set(follow[0])=={'title','goal'} and all(follow[0].values())
    # Per-line semantic source map. Positive magnitudes in prose can represent costs;
    # the sign in the measurement is checked separately in the numeric replay below.
    mapping={'brief.md':{4:[135],10:[48,57,59],16:[90,91,92,89,93,95],17:[143,144,145,142,146,148],19:[65,67,70],21:[95,131,55,97,98,101,103,104,102],23:[72,73,87,85,140,138,148,142],25:[121,174,122,175,128,129],27:[92,111,110,487,497,113,112],29:[188,212,306,330,328,556,562],31:[574,573,580,595,603,573,609,586,744],33:[12,49,66,55],39:[817,818,821,822,870]},'index_line.txt':{1:[135,89,90,91,92,142,121,122,487]},'followups.json':{1:[135,48,111,113,112]}}
    mapping['brief.md'][2]=[10] # daughter-eim1 metadata
    for filename,link in mapping.items():
        n=0
        for ln,s in enumerate(read(A/filename).splitlines(),1):
            values=re.findall(r'[+-]?\d+(?:\.\d+)?',s)
            if not values:continue
            n+=len(values); ref=link[ln]
            txt=' '.join(lines[j] for j in ref); miss=[]
            for z in values:
                if not re.search(r'(?<![.\d])'+re.escape(z)+r'(?!\d|\.\d)',txt):miss.append(z)
            print('crosswalk',filename,ln,'=> original output lines',','.join(map(str,ref)),'values',' '.join(values))
            assert not miss,(filename,ln,miss)
        print(filename,'numeric occurrences',n,'mapped; missing 0')

def corpus(p,start,total,m):
    poems={}; hits={}; last=[]
    with gzip.open(p,'rt',encoding='utf8') as f:
        for i,line in enumerate(f):
            seed,text=json.loads(line); assert seed==start+i and len(text)==81 and text[0]=='~'
            assert set(text)<=set(m.vocab) and '＊' not in text
            poems[seed]=text
            left,mark,_=text.partition('疼')
            if mark and len(left)==80:last.append(seed)
            elif mark:hits[seed]=left+mark
    assert len(poems)==total
    print(p.name,total,start,'to',seed,'疼',len(last)+len(hits),'excluded at 80',len(last),last,'first positions 1..79',len(hits),'distinct prefixes',len(set(hits.values())))
    return poems,hits,last

def test_poems(m):
    poems,fresh,last=corpus(A/'poems.jsonl.gz',2176100001,32000,m)
    earlier,cal,_=corpus(B/'new.jsonl.gz',2109100001,14400,m)
    assert hashfile(B/'new.jsonl.gz') in read(B/'output.txt')
    assert {int(r['seed']):json.loads(r['prefix_JSON']) for r in tab(B/'prefixes.tsv') if r['primary']=='1'}==cal
    assert not set(earlier)&set(poems)
    assert len(fresh)==516 and len(cal)==241 and len(last)==3
    print('D109 seed overlap 0; prefix text overlap',len(set(fresh.values())&set(cal.values())))
    replay=set(last)
    for seq,n in ((poems,11),(fresh,9)):
        replay.update(list(seq)[j] for j in torch.linspace(0,len(seq)-1,n).long().tolist())
    for s in sorted(replay):assert m.generate('~',80,temperature=.85,seed=s)==poems[s],s
    assert m.generate('~',80,temperature=.85,seed=20261227)+'\n'==read(A/'poem.txt')
    print('stock.generate exact full poem replay',len(replay),'of',len(replay),'including',len(replay&set(fresh)),'eligible hits, all excluded final hits, plus ritual 20261227; ~, temperature 0.85, blocked ＊')
    return cal,fresh

# Independent double inference. Compute predecessor and same-time parts of each
# score separately; never move the returned word or use the source's score code.
def unit(x):return x*torch.rsqrt(1e-6+torch.einsum('ij,ij->i',x,x)[:,None]/128.)
def states(x,w):
    L=len(x); upper=tuple(torch.triu_indices(L,L,offset=1))
    for layer in ('layers.0.','layers.1.'):
        z=unit(x); att=[]
        for i in ('0','1'):
            base=layer+'heads.'+i+'.'; k=z@w[base+'k'].T; q=z@w[base+'q'].T
            h=q[:,64:]@k[:,64:].T
            h[:,1:]+=q[:,:64]@k[:-1,:64].T
            h=h/math.sqrt(128)+w['position.'+i][:L,:L];h[upper]=-torch.inf
            a=torch.exp(h-h.amax(dim=1)[:,None]);a/=a.sum(dim=1)[:,None]
            att.append((a@z)@w[base+'v'].T@w[base+'o'].T)
        x=x+att[0]+att[1]
        x=x+(unit(x)@w[layer+'first'].T).clamp_min(0)@w[layer+'second'].T
    return unit(x)

def marginal(banks,bit):
    # subset formula, not explicit order enumeration
    d=round(math.log2(len(banks))); ans=0.
    for i in range(1<<d):
        if not i&bit:ans=ans+(banks[i|bit]-banks[i])/(d*math.comb(d-1,i.bit_count()))
    return ans

def parts(v0,v1,r0,r1,g0,g1):
    # Independently compute contribution by switching the arguments of the
    # actual probability function at fixed counterparts, in both directions.
    def mix(v,g,r):return 100*(v+g*(r-v))
    p=mix(v0,g0,r0); q=mix(v1,g1,r1)
    V=((mix(v1,g0,r0)-p)+(q-mix(v0,g1,r1)))/2
    T=((mix(v0,g0,r1)-p)+(q-mix(v1,g1,r0)))/2
    G=((mix(v0,g1,r0)-p)+(q-mix(v1,g0,r1)))/2
    dv=100*(v1-v0);dp=q-p
    loss=lambda x:(-x).clamp_min(0)
    slope=torch.where(dp+dv<0,-1.,0.)
    crossing=(dv*dp<0)
    slope[crossing]=(loss(dp)-loss(dv))[crossing]/(dp-dv)[crossing]
    D=V-dv
    check('V+G+T closure pp',V+G+T,dp)
    check('gross closure pp',slope*(D+G+T),loss(dp)-loss(dv))
    return dict(p0=p,p1=q,v0=100*v0,v1=100*v1,r0=100*r0,r1=100*r1,dp=dp,dv=dv,dr=100*(r1-r0),V=V,G=G,T=T,dilution=D,extra=dp-dv,lossON=loss(dp),lossOFF=loss(dv),gainON=loss(-dp),gainOFF=loss(-dv),grossExtra=loss(dp)-loss(dv),grossD=slope*D,grossG=slope*G,grossT=slope*T)

def known():
    # Three exclusive changes at once in three artificial tests and one crossing.
    v=torch.tensor([.4,.4,.4,.4]);r=torch.tensor([.6,.6,.6,.6]);g=torch.tensor([.25]*4)
    d=parts(v,torch.tensor([.2,.4,.4,.5]),r,torch.tensor([.6,.6,.4,.1]),g,torch.tensor([.25,.5,.25,.25]))
    check('isolated + crossing checks',torch.stack([d[z] for z in ['V','G','T','grossExtra']]),[[-15,0,0,7.5],[0,5,0,0],[0,0,-5,-12.5],[-5,0,5,5]])
    print('Known-answer direct interventions: isolated vocabulary, gate, target and sign-crossing PASS')

def setup(m):
    w=m.W
    d=w['descriptors'].clone();c=m.id['疼']; rows=[31,45,87]
    emb=w['descriptors'].T@w['input.meaning'].T+w['input.word'].T
    old=d[rows,c].clone();d[rows,c]=d[rows].amin(dim=1)
    print('Input-only 疼 tags 31,45,87',old,'to minima',d[rows,c]); assert (old>d[rows,c]).all()
    edit=d.T@w['input.meaning'].T+w['input.word'].T
    assert torch.any(emb!=edit,dim=1).nonzero().flatten().tolist()==[c]
    un=w['output.word']+w['output.meaning']@w['descriptors']
    check('stock input',emb,m.embed,1e-10);check('untouched output',un,m.unembed.T,1e-10)
    # Explicit stock implementation, independent input correction by delta.
    other=copy.copy(m);other.embed=m.embed.clone()
    other.embed[c]+=m.W['input.meaning'][:,rows]@(d[rows,c]-old)
    check('stock edited input',edit,other.embed,1e-10)
    return (m,other),w,[emb,edit],un

def runsite(text,prepared):
    models,w,emb,un=prepared; m=models[0]
    labels=torch.tensor([m.id[c] for c in text]); n=len(labels); per=[m.id[c] for c in PERSON];dot=m.id['。']
    assert text[-1]=='疼' and text.count('疼')==1 and len(set(per))==len(per)==18 and 1 not in per
    def pool(z):return torch.cat([z,z[per].sum().view(1)])
    def groups(s):return pool(torch.bincount(labels[:len(s)],weights=s,minlength=384))
    H=[states(e[labels],w) for e in emb]
    K=[h@w['pointer.k'].T for h in H]
    check('unchanged earlier keys',K[0][:-1],K[1][:-1],1e-10)
    q=[w['pointer.q']@h[-1] for h in H];bias=w['position.2'][n-1,:n]
    U=[torch.exp(h[-1]@un+w['bias'][n-1]) for h in H]
    Z=[u.sum() for u in U];v=[pool(u)/u.sum() for u in U]
    # Index bits: vocab 4, query 2, current key 1. Crossed half-query
    # banks separately test normalized earlier slots only.
    def raw(pred,same,key):
        y=K[key][:,64:]@q[same][64:]; y[1:]+=K[0][:-1,:64]@q[pred][:64]
        return torch.exp(y/math.sqrt(128)+bias)
    C=[raw(i,i,j) for i,j in product(range(2),repeat=2)]
    masses=[s.sum() for s in C];R=[groups(s)/s.sum() for s in C]
    g=[];full=[];x={};pred= {}; facts={}
    for idx in range(8):
        a=idx>>2;j=idx%4;den=Z[a]+masses[j]
        g.append(masses[j]/den);full.append((pool(U[a])+groups(C[j]))/den)
        check('joint mass',full[idx][:-1].sum(),1.,1e-10)
    for a,j in ((0,0),(1,3)):
        # Compare every endpoint and every copy slot to original Daughter.forward.
        cache={};probs=models[a].forward(labels[None,:],cache)[0,-1].exp()
        check('stock.forward final',probs,full[7*a][:-1],1e-10)
        check('stock.forward copy slots',cache['copy'][0,-1],C[j]/(Z[a]+masses[j]),1e-10)
        for k,ss in (('slot',C[j]),('oldslot',C[j][:-1])):
            winner=int(ss.argmax());facts[k+str(a)]=winner;facts[k+'id'+str(a)]=labels[winner]
    for k in ('slot','slotid','oldslot','oldslotid'):facts[k+'flip']=facts[k+'0']!=facts[k+'1']
    facts.update(g0=100*g[0],g1=100*g[7],dg=100*(g[7]-g[0]),dLogV=math.log(Z[1]/Z[0]),dLogC=math.log(masses[3]/masses[0]))
    x=parts(*v,R[0],R[3],g[0],g[7]);Glev=(R[0]-v[0]+R[3]-v[1])/2;Tlev=50*(g[0]+g[7])
    for bit,suffix in [(1,'K'),(2,'Q'),(4,'V')]:
        facts['dg'+suffix]=100*marginal(g,bit);x['G'+suffix]=Glev*facts['dg'+suffix]
        if bit!=4:x['T'+suffix]=Tlev*marginal(R,bit)
        x['restore'+suffix]=100*(full[7-bit]-full[7]);x['total'+suffix]=100*marginal(full,bit)
    for idx in range(8):x['patch'+format(idx,'03b')]=100*(full[idx]-full[0])
    E=[]
    for i,j in product(range(2),repeat=2):
        u=raw(i,j,0)[:-1];E.append(groups(u)/u.sum())
    b0=C[0][:-1].sum()/masses[0];b1=C[3][:-1].sum()/masses[3]
    facts.update(self0=100*(1-b0),self1=100*(1-b1))
    scale=Tlev*(b0+b1)/2
    x.update(earlier0=100*E[0],earlier1=100*E[3],Tearlier=scale*(E[3]-E[0]),TpredHalf=scale*marginal(E,2),TtargetHalf=scale*marginal(E,1))
    selfid=torch.zeros(385);selfid[labels[-1]]=1
    x['Tself']=Tlev*(b1-b0)*((E[0]+E[3])*.5-selfid)
    check('self + earlier split pp',x['Tself']+x['Tearlier'],x['T'])
    x['dLogSlot']=torch.log(groups(C[3])/groups(C[0]));x['dLogR']=torch.log(R[3]/R[0])
    # Exploratory disjoint substitutions directly on unnormalized slot exponentials.
    raw_metrics={};target=labels==dot
    for name,mask in [('dotOnly',target),('otherCopyOnly',~target)]:
        s=torch.where(mask,C[3],C[0]); den=Z[0]+s.sum();delta=100*((pool(U[0])+groups(s))/den-full[0])
        raw_metrics[name]={'dg':100*(s.sum()/den-g[0]),'dot':delta[dot],'PERSON':delta[-1]}
    return x,facts,raw_metrics

def evaluate(panel,prepared):
    out=[runsite(s,prepared) for s in panel.values()]
    X={k:torch.stack([e[0][k] for e in out]) for k in out[0][0]}
    F={k:torch.tensor([e[1][k] for e in out]) for k in out[0][1]}
    raw={name:{k:torch.stack([e[2][name][k] for e in out]) for k in data} for name,data in out[0][2].items()}
    return X,F,raw

def validate_site(fresh,m,X,F):
    rows=tab(A/'sites.tsv');assert len(rows)==len(fresh)
    for (seed,text),r in zip(fresh.items(),rows):
        assert int(r['seed'])==seed and json.loads(r['prefix_JSON'])==text and int(r['position'])==len(text)-1 and int(r['prior_dot'])==text.count('。')
    expect={**F,**{c+'_'+k:u[:,j] for c,j in (('dot',m.id['。']),('PERSON',-1)) for k,u in X.items()}}
    assert set(rows[0])==set(expect)|{'seed','position','prior_dot','prefix_JSON'}
    for k,z in expect.items():
        vals=[int(r[k]=='True') if r[k] in ('True','False') else float(r[k]) for r in rows];check('sites numeric+boolean',z,vals)
    print('sites.tsv all fields PASS',len(rows),'rows;',len(expect),'reconstructed numeric/boolean columns plus identity and counts')

if __name__=='__main__':
    with open('output.txt','w',encoding='utf8',buffering=1) as out:
        sys.stdout=out
        try:
            sources()
            try:
                import torch
                torch.set_num_interop_threads(1)
                torch.set_default_dtype(torch.float64)
                from tools.common import load
                m=load(threads=1)
            except Exception as e:
                print('blocked:',e);raise
            print('dpy nice',os.nice(0),'threads',torch.get_num_threads(),m.embed.device,m.embed.dtype,'torch',torch.__version__)
            assert torch.get_num_threads()==1 and m.embed.device.type=='cpu' and m.embed.dtype==torch.float64
            with torch.inference_mode():
                known();cal,fresh=test_poems(m);prepared=setup(m)
                dot=m.id['。'];print('PERSON',PERSON,'raw T=1 incl ＊. Rebuilding both endpoints from separate QK halves and stock.')
                CX,_,_=evaluate(cal,prepared)
                anchor='%.4f %.4f %+.3f %+.3f'%(CX['lossON'][:,dot].mean(),CX['lossOFF'][:,dot].mean(),CX['dp'][:,-1].mean(),CX['dv'][:,-1].mean())
                print('D109 separate calibration: gross ON OFF, PERSON signed ON OFF',anchor)
                assert anchor=='1.2252 0.6630 +0.748 +0.109'
                X,F,raw=evaluate(fresh,prepared)
                validate_site(fresh,m,X,F)
                from panels import analyze
                analyze(fresh,m,X,F,raw,orig,tab,A,check)
            for k,e in errors.items():print(k,'elements',scores[k],'max abs',f'{e:.5g}')
            print('end stock',hashfile(wf));assert hashfile(wf)==WANT
            assert orig==read(A/'output.txt')
            print('D176-v verification complete',stamp())
        except Exception:
            print(traceback.format_exc());raise
