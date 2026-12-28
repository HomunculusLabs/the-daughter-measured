"""Generate D111 once in this directory, using dpy. No assignments printed."""
import sys,os,copy,time,json
sys.dont_write_bytecode=True
from design import *
assert P(__file__).resolve().parent==P.cwd()
sys.path.insert(0,str(P.cwd().parents[1]))
from tools.common import load,WDIR
import torch
sys.stdout.reconfigure(line_buffering=True)
start=time.monotonic()

def log(*args):
    s=' '.join(map(str,args)); print(s)
    with open('generation.log','a') as f: print(s,file=f)

assert sha('PREREG.md')=='ab4cfc7a3d974f725f77e660cb46c9e29e5c408554a4e3887fddbe82c899be21'
assert sha(WEIGHT)==SHA and sha(ARCH)==ARCHSHA and WEIGHT.parent==P(WDIR)
log('D111 EIM-1',now(),'PREREG sha256',sha('PREREG.md'),'weights before',sha(WEIGHT))
stock=load(threads=1)
assert torch.get_num_threads()==1 and os.nice(0)>=15 and stock.embed.device.type=='cpu'
log('torch',torch.__version__,'device',stock.embed.device,'dtype',stock.embed.dtype,'threads',torch.get_num_threads(),'nice',os.nice(0))
alt=copy.copy(stock)
# Keep stock sampler, forward, projections and weights. Only the attention mask is changed.
def cut_forward(ids,cache=None):
    alt.ids=ids
    return type(stock).forward(alt,ids,cache)

def cut_scores(x,name,index):
    scores=stock._scores(x,name,index)
    if name=='layers.0.heads.0':
        ids=alt.ids
        pos=torch.arange(ids.shape[1]).expand_as(ids)
        last=pos.masked_fill(ids.ne(stock.id['~']),-1).cummax(1).values
        b,t=(ids.eq(stock.id['。']) & last.ge(0)).nonzero(as_tuple=True)
        scores[b,t,last[b,t]]=-torch.inf
    return scores
alt.forward=cut_forward; alt._scores=cut_scores

def generate(m,s,n): return m.generate('~',n,temperature=0.85,seed=s)

def draw(m,s):
    text=generate(m,s,96)
    while len(mask(text))<V:
        extended=generate(m,s,len(text)-1+24)
        assert extended.startswith(text)
        text=extended
    assert len(text)<=129, 'unexpected slide; check context policy'
    return text

with torch.inference_mode():
    for record in ARCH.read_text().splitlines()[:8]:
        _,s,ok,on,cut=json.loads(record)
        assert generate(stock,s,80)==on and generate(alt,s,80)==cut
        assert (mask(on)[:40]!=mask(cut)[:40])==ok
    log('D34 archive gate: first 8/8 pairs ON and CUT exactly replayed; mask eligibility matches; archive sha256',sha(ARCH))
    save('poem.txt',generate(stock,20261227,80)+'\n')
    log('ritual 20261227 stock sha256',sha('poem.txt'))
    accepted=0; i=0
    with open('candidates.jsonl','x') as ledger:
        while accepted<N:
            s=START+i
            on,cut=draw(stock,s),draw(alt,s)
            if i<8:
                assert on[:81]==generate(stock,s,80) and cut[:81]==generate(alt,s,80)
            r=[mask(x[:81]) for x in [on,cut]]
            assert min(map(len,r))>=40
            ok=r[0][:40]!=r[1][:40]
            ledger.write(textdata([s,ok,on,cut])); accepted+=int(ok); i+=1
            if i%40==0:
                ledger.flush(); log('generation candidate count',i,'elapsed seconds',round(time.monotonic()-start,2))
    log('fresh first 8/8 pairs: raw 80 replay exactly matches long draw prefixes')
_,views=read_candidates()
key=makekey(views); save('key.json',textdata(key))
assert sha(WEIGHT)==SHA
log('D34 reader population ~ T=0.85 pointer on; ON intact; CUT only latest ~ from 。 in L0H0. initial draws 96; raw budget 80; V budget 73; early divergence by 40.')
log('ledger constructed, independent mask passes; elapsed seconds',round(time.monotonic()-start,2),'weights after',sha(WEIGHT))
save('generation.lock',textdata({'at':now(),'hash':hashes(['PREREG.md','generate.py','design.py','plan.py','poem.txt','generation.log','candidates.jsonl','key.json'])}))
print('Generation locked',sha('generation.lock'))
