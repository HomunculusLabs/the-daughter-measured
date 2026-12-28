"""From local inputs only: D158-v stock replay. dpy replay.py, then dpy recount.py."""
import sys,os
sys.dont_write_bytecode=True
from pathlib import Path
ROOT=Path(__file__).resolve().parent
assert ROOT==Path.cwd() and ROOT.name=='20261227-burn-D158-v'
os.environ['TMPDIR']=str(ROOT)
sys.path.insert(0,str(ROOT.parents[1]/'tools'))
import hashlib,gzip,json,re,math,itertools,collections,bisect
from datetime import datetime
from common import load,WDIR
import torch
R=ROOT.parent/'20261227-burn-D158'
C=ROOT.parent/'20261225-burn-D47-repl.cut1'
D47=ROOT.parent/'20261224-wave6-D47'
W=Path(WDIR)/'model.safetensors'
D='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
REG='5ae4ebad03d0d57d2e29534ab36bd0ba599d2b8423bcc06d125704e7b2c13ab4'
SELF='c15913fa9f5305372d1e3f1a49792080cfaf57cead4045227f9723547bec6546'
H=lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
OUT=R.joinpath('output.txt').read_text()
P='我你妳君'; I=re.search(r'^images \(51\): (\S+)',(D47/'output.txt').read_text(),re.M)[1]
BREAK='，。！？\n~'; EX=BREAK+' ＊'; T=.85; BASE=1582700001; N=4096
F=torch.float64

def readbank(path):
    with gzip.open(path,'rt',encoding='utf8') as f: return [json.loads(line) for line in f]

def log(*a):
    print(*a,flush=True)
    with open('output.txt','a',encoding='utf8') as f: print(*a,file=f)

def guards():
    assert H(W)==D and H(R/'PREREG.md')==REG and H(ROOT/'PREREG.md')==SELF
    log('Weights',D,'D158 plan',REG,'D158-v plan',SELF)

def receipts():
    guards(); assert OUT.startswith((R/'generation.log').read_text())
    pin=json.loads((R/'receipt.json').read_text())
    assert pin['code']=={'weights':D,'PREREG':REG,'generate':H(R/'generate.py')}
    assert set(pin['files'])=={'generation.log','poems.jsonl.gz','trials.jsonl.gz','poem.txt'}
    for name,digest in pin['files'].items(): assert digest==H(R/name) and digest in OUT
    assert all(H(R/f) in OUT for f in ['analyze.py','generate.py','PREREG.md']) and D in OUT
    assert I in (R/'PREREG.md').read_text() and I in OUT and P in OUT
    for f in sorted(R.iterdir()):
        assert f.is_file() and not f.is_symlink()
        log('D158',f.name,datetime.fromtimestamp(f.stat().st_mtime).astimezone().isoformat(),H(f))
    assert all((R/'PREREG.md').stat().st_mtime<f.stat().st_mtime for f in R.iterdir() if f.name!='PREREG.md')
    log('Local receipts, study plan before recorded artifacts, generation log prefix: PASS')
    cp=json.loads((C/'new-on.jsonl.receipt.json').read_text())
    assert cp['data']==H(C/'new-on.jsonl.gz') and cp['data'] in OUT and cp['weights']==D
    assert cp['arm']=='on' and cp['base']==847310001 and cp['count']==12000
    assert cp['source']==H(C/'sampler.py') and cp['plan']==H(C/'PREREG.md')
    log('D47-repl.cut1',cp)

def premise(m):
    archived=readbank(C/'new-on.jsonl.gz'); assert len(archived)==12000
    assert all(len(t)==81 and t[0]=='~' and '＊' not in t and set(t)<=set(m.vocab) for t in archived)
    seeds=[0,601,6200,11999,5111]
    for j in seeds: assert m.generate('~',80,T,847310001+j)==archived[j]
    log('cut1 stock spot replays 4/4 original plus additional offset; all matched',seeds)
    # Match across every eligible I-O pair within a poem; weight each pair by 1/n.
    totals=[[0,0,0.,0.,0.] for _ in (0,1)]
    for s in archived:
        raw=s.replace(' ','').split('~'); eligible=[]; si=0
        for j,st in enumerate(raw):
            if not st.strip(BREAK):continue
            si+=1
            if j<len(raw)-1:st+='~'
            cells=re.findall(r'([^。，？！~\n]+)[。，？！~\n]',st)
            if len(cells)>=2 and all(w not in P for w in cells[0]):
                eligible.append((si,cells[0][0] in I,any(w in P for w in cells[1])))
        for cut,rr in enumerate(totals):
            a=[h for k,x,h in eligible if k>cut and x]; b=[h for k,x,h in eligible if k>cut and not x]
            n=len(a)+len(b); rr[0]+=n
            if not a or not b:continue
            rr[1]+=1
            for left,right in itertools.product(a,b):
                rr[2]+=1/n; rr[3]+=left/n; rr[4]+=right/n
    for cut,(n,both,w,a,b) in enumerate(totals):
        line=f'cut1 drop-first-nonempty {cut} eligible {n} mixed {both} weight {w:.4f} I {a/w:.2%} O {b/w:.2%} diff {100*(a-b)/w:.2f} pp RR {a/b:.4f}'
        assert line in OUT and f'RR {a/b:.4f} ' in (C/'output.txt').read_text()
        log(line,'PASS')

def writer(m,ids):
    logp=m.forward(ids);logp[:,:,1]=-torch.inf
    return torch.softmax(logp/T,dim=-1)

def stock(m,poems):
    assert len(poems)==N and all(len(p)==81 and p.startswith('~') and set(p)<=set(m.vocab)-{'＊'} for p in poems)
    offsets=sorted({0,17,261,2560,N-1,N//2})
    for i in offsets:assert m.generate('~',80,T,BASE+i)==poems[i]
    assert m.generate('~',80,T,20261227)+'\n'==(R/'poem.txt').read_text()
    log('Stock generate 5/5 original + midpoint',offsets,'ritual 20261227 exact')
    # Using the full saved poem as teacher input is causal. Compare independently
    # to stock torch.multinomial, each seed unrolled over the 80 rows at once.
    starts={}; replayed=0
    for j in range(0,N,24):
        ids=torch.tensor([m.encode(s) for s in poems[j:j+24]])
        q=writer(m,ids)
        for k,row in enumerate(q):
            i=k+j; pred=torch.multinomial(row[:-1],1,generator=torch.Generator().manual_seed(BASE+i)).flatten()
            if not torch.equal(pred,ids[k,1:]):
                # Some torch versions consume different subsequences by batch shape.
                g=torch.Generator().manual_seed(BASE+i)
                pred=torch.cat([torch.multinomial(x,1,generator=g) for x in row[:-1]])
                assert torch.equal(pred,ids[k,1:]), (i,(pred!=ids[k,1:]).sum())
            replayed+=pred.numel()
            for offset,c in enumerate(poems[i]):
                if c=='~':starts[(i,offset)]=row[offset].clone()
    log('Stock teacher-forced source multinomial agreement',replayed,'draws,',N,'poems; T',T,'seeds',BASE,'..',BASE+N-1,'all starts',len(starts))
    return starts

def replay(m,poems,records,starts):
    vocab=m.vocab
    people=[j for j,c in enumerate(vocab) if c in P]; other=[j for j,c in enumerate(vocab) if c not in P+I+EX]
    image=[j for j,c in enumerate(vocab) if c in I]; non=sorted(image+other); marks=[j for j,c in enumerate(vocab) if c in EX]
    order=people+non+marks
    assert len(image)==51 and len(other)==321 and len(people)==4 and sorted(order)==list(range(len(vocab)))
    log('D47',len(image),'images',I,'persons',len(people),P,'non-image non-person words',len(other))
    assert [(i,j) for i,j,*_ in records]==sorted(starts,key=lambda xy:xy[::-1])
    def draw(v,indices,u):
        vals=[v[j] for j in indices]; target=math.fsum(vals)*u
        return vocab[indices[bisect.bisect_right(list(itertools.accumulate(vals)),target)]]
    def chance(row):
        v=row.tolist(); x=math.fsum(v[j] for j in people)
        return x/(x+math.fsum(v[j] for j in non))
    def evals(s):return writer(m,torch.tensor([m.encode(s)]))[0]
    g=torch.Generator().manual_seed(15827027)
    sample={round(j*(len(records)-1)/128) for j in range(129)}
    diag=collections.Counter();worst=collections.defaultdict(float); off=0
    def test(label,p,q):
        d=abs(p-q);assert d<1e-10,(label,p,q)
        worst[label]=max(worst[label],d);diag[label]+=1
    # Check the worker's claimed spot-replay set as well as our own systematic and edge sets.
    for pos,its in itertools.groupby(records,lambda t:t[1]):
        group=list(its)
        for l in range(0,len(group),96):
            part=group[l:l+96];b=len(part)
            u=torch.rand((b*((len(other)+1)//2+4+6+120),),generator=g,dtype=F)
            split,op,fr,nat=u.split([b*161,b*4,b*6,b*120]);split=split.reshape(b,-1).tolist();op=op.view(4,b).T.tolist();fr=fr.view(b,6).tolist();nat=nat.view(b,3,40).tolist()
            for r,(i,j,mass,arms) in enumerate(part):
                assert j==pos and len(mass)==4 and len(arms)==4
                prefix=poems[i][:pos+1];p=starts[(i,j)].tolist()
                ranking=sorted(other,key=lambda x:-p[x]);aa=[];bb=[]
                for h in range(0,len(other),2):
                    pair=ranking[h:h+2]; left,right=(aa,bb) if split[r][h//2]<.5 else (bb,aa)
                    left.append(pair[0]);
                    if len(pair)>1:right.append(pair[1])
                assert set(aa).isdisjoint(bb) and sorted(aa+bb)==other
                classes=[image,other,sorted(aa),sorted(bb)]
                check=(r==b-1 and (j==0 or l+b==len(group)))
                edge=any(len(arm[0])==40 for arm in arms)
                chosen=check or edge or off in sample
                diag['original']+=check;diag['edge']+=edge;diag['sample']+=off in sample;diag['rescored']+=chosen
                off+=1
                for a,(text,rb,fixed,probs,px) in enumerate(arms):
                    cl=classes[a];x=draw(p,cl,op[r][a]);assert x==text[0]==fixed[0]
                    diag['opens']+=1
                    test('mass',mass[a],math.fsum(p[k] for k in cl));test('px',px,p[m.id[x]])
                    if not chosen:continue
                    # Independently define phase boundaries by offsets from the saved string.
                    end=next((z for z,c in enumerate(text) if c in BREAK),len(text))
                    second=next((z for z in range(end+1,len(text)) if text[z] not in EX),len(text))
                    scores=evals(prefix+text[:-1])[j:]
                    for z in range(1,len(text)):
                        phase,tick=(0,z-1) if z<=end else (1,z-end-1) if z<=second else (2,z-second-1)
                        assert draw(scores[z].tolist(),order,nat[r][phase][tick])==text[z],(i,j,a,z)
                        diag['natural']+=1;diag['orig_natural']+=check
                    test('natural_p',rb,chance(scores[second]) if second<len(text) else 0.)
                    fx=evals(prefix+fixed)[j:];assert fixed[4]=='。'
                    for z,h in zip((1,2,3,5,6,7),fr[r]):
                        assert draw(fx[z].tolist(),non,h)==fixed[z];diag['forced']+=1;diag['orig_forced']+=check
                    test('short_p',probs[0],chance(evals(prefix+x+'。')[-1]))
                    for z in range(4):test('forced_p',probs[z+1],chance(fx[z+5]))
    assert off==len(records)==len(starts) and diag['sample']>=64
    assert f"{diag['original']} prefixes; {4*diag['original']} openers, {diag['orig_natural']} natural and {diag['orig_forced']} forced draws" in OUT
    log('RNG replay 15827027: all opening draws (I O A B), split masses and probabilities; continuation replay union: 129 spaced, all 40-char quartets, original spot set.')
    log('Stock exact discrete PASS',dict(diag));log('Maximum errors, threshold 1e-10',dict(worst))

@torch.inference_mode()
def main():
    Path('output.txt').write_text('D158-v same-model independent code verification. Source read-only.\n')
    receipts();m=load(threads=1);assert m.embed.dtype==F and torch.get_num_threads()==1
    log('CPU',m.embed.device,'threads',torch.get_num_threads(),'nice',os.nice(0),torch.__version__)
    premise(m);poems=readbank(R/'poems.jsonl.gz');starts=stock(m,poems)
    replay(m,poems,readbank(R/'trials.jsonl.gz'),starts); guards();log('D158-v replay PASS')

if __name__=='__main__':main()
