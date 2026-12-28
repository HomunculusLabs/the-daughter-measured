"""Mechanical replay/checks only. dpy check.py; no inference about effects or external review."""
import sys,os,gzip,re,math,json,hashlib,itertools
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
assert HERE==Path.cwd()
os.environ['TMPDIR']=str(HERE)
sys.path.insert(0,str(HERE.parents[1]/'tools'))
from common import load,WDIR
import torch

def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def gz(f):
    with gzip.open(f,mode='rt',encoding='utf8') as file:return list(map(json.loads,file))

image='月花春青日白風天輕晚夜枝雨落冬梨秋葉水雪光紅流朵吹雲空星霜舟冷山飛寒夏塵依荷桃香淚蝶漢潮樹煙草木橋江滴'
person='我你妳君';br='。，？！\n';notword=br+'~ ＊';armnames='IOAB'

def audit_text(raw):
    text=raw.replace(' ','');st=text.rstrip('~'); pieces=[x for x in re.split('[。，？！\n]',st) if x]
    assert '~' not in st and 1<=len(pieces)<=2
    first=pieces[0]; second=pieces[1] if len(pieces)>1 else ''
    hit=next((j for j,c in enumerate(second,1) if c in person),0)
    h1=not set(first).isdisjoint(person);seen=bool(second); fin=seen and text[-1] in br+'~';end=not seen and text[-1]=='~'
    cap=not (fin or end);assert not cap or len(raw)==40
    elig=fin and not h1
    return [1,hit>0,hit==1,hit>1,hit>6,seen,fin,end,cap and not seen,cap and seen,cap and hit>0,cap and not hit,h1,h1 and hit>0,h1 and end,h1 and cap,h1 and fin,elig,elig and hit>0,fin and hit>0,len(first),len(second),sum(c in person for c in second)]

@torch.inference_mode()
def main():
    m=load(threads=1)
    log=[]
    def emit(*args):
        log.append(' '.join(map(str,args))); print(log[-1])
    out=Path('output.txt').read_text();rec=json.loads(Path('receipt.json').read_text());pin=rec['code']['weights']
    weight=Path(WDIR)/'model.safetensors'
    assert pin==sha(weight) and sha('PREREG.md')==rec['code']['PREREG']
    for f,s in rec['files'].items():assert sha(f)==s
    assert sha('analyze.py') in out and sha('generate.py') in out and pin in out
    texts=gz('poems.jsonl.gz');data=gz('trials.jsonl.gz')
    totals=[[0]*23 for a in armnames]; obs=[[0.,0.] for a in armnames]
    for i,p,_,arms in data:
        assert texts[i][p]=='~'
        for j,(s,rb,probe,h,op) in enumerate(arms):
            vector=audit_text(s)
            assert bool(vector[5])==(rb>0)
            totals[j]=[x+y for x,y in zip(totals[j],vector)]
            obs[j][0]+=rb; obs[j][1]+=h[1]
    block=out.split('GROUP all')[1].split('GROUP internal')[0]
    for j,letter in enumerate(armnames):
        assert ('\n'+letter+' '+' '.join(map(str,totals[j]))+'\n') in block
        for name,value in [('total',totals[j][1]/len(data)),('openRB',obs[j][0]/totals[j][5]),('forced4open',obs[j][1]/len(data))]:
            assert any(name in line and f'{letter} {value*100:.3f}%' in line for line in block.splitlines() if line.startswith(('PRIMARY','PLACEBO')))
    emit('All raw paths counted with separate regex: exact ledger totals and endpoint means PASS for',len(data)*4,'arms')
    g=torch.Generator().manual_seed(15827027);f=lambda *shape:torch.rand(shape,generator=g,dtype=torch.float64)
    people=[i for i,c in enumerate(m.vocab) if c in person]
    words=[i for i,c in enumerate(m.vocab) if c not in notword];neutral=[i for i in words if i not in people]
    im=[i for i in words if m.vocab[i] in image];other=[i for i in neutral if i not in im]
    order=people+neutral+[i for i in range(len(m.vocab)) if i not in words]
    def draw(dist,allowed,u):
        mass=float(dist[allowed].sum());a=mass*float(u)
        for l in allowed:
            a-=float(dist[l])
            if a<0:return m.vocab[l]
        raise AssertionError('empty draw')
    def writer(s):
        q=m.forward(torch.tensor([m.encode(s)]))[0]/.85;q[:,1]=-torch.inf;return q.softmax(-1)
    npfx=nfree=nopen=nforce=0;maxerr=0.
    for pos,group in itertools.groupby(data,key=lambda item:item[1]):
        items=list(group)
        for start in range(0,len(items),96):
            batch=items[start:start+96];b=len(batch)
            split=f(b,(len(other)+1)//2);ou=f(4,b);fu=f(b,6);ru=f(b,3,40)
            # One last row at each represented offset, and every batch's last row at the bare prompt.
            if start+b<len(items) and pos!=0:continue
            i,pos,masses,arms=batch[-1];prefix=texts[i][:pos+1];t=len(prefix);op=writer(prefix)[-1]
            r=sorted(other,key=lambda l:-float(op[l]));siga=[l for k,l in enumerate(r) if bool(split[-1,k//2]<.5)==(k%2==0)]
            labels=[im,other,sorted(siga),sorted(set(other)-set(siga))]
            npfx+=1
            for j,(text,rb,probe,h,p) in enumerate(arms):
                l=labels[j];assert abs(op[l].sum().item()-masses[j])<1e-10
                assert draw(op,l,ou[j,-1])==text[0]==probe[0];nopen+=1
                qs=writer(prefix+text);phase=counter=0
                for k,w in enumerate(text[1:]):
                    nextchar=draw(qs[t+k],order,ru[-1,phase,counter]);assert nextchar==w;nfree+=1
                    if (phase==0 and w in br+'~') or (phase==1 and w not in notword):
                        if phase==1:maxerr=max(maxerr,abs(rb-float(qs[t+k,people].sum()/qs[t+k,words].sum())))
                        phase+=1;counter=0
                    else:counter+=1
                qs=writer(prefix+probe)
                for k,at in enumerate([1,2,3,5,6,7]):
                    assert draw(qs[t+at-1],neutral,fu[-1,k])==probe[at];nforce+=1
                short=writer(prefix+probe[0]+'。')[-1]
                for prob,dist in zip(h,[short,*qs[t+4:]]):maxerr=max(maxerr,abs(prob-float(dist[people].sum()/dist[words].sum())))
    assert maxerr<1e-10 and sha(weight)==pin
    emit('Direct stock forward + scalar CDF replay PASS:',npfx,'prefixes;',nopen,'openers,',nfree,'natural and',nforce,'forced draws. Max conditional score error',maxerr)
    emit('Post-check weights sha256',pin)
    emit('Receipts PASS')
    mark='\nSupplementary mechanical checks (check.py)\n'
    Path('output.txt').write_text(out.partition(mark)[0]+mark+'\n'.join(log)+'\n',encoding='utf8')
if __name__=='__main__':main()
