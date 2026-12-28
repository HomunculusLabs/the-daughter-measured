"""Phase 1: float64 reference. For every archived prefix, reproduce its next draw."""
import sys
sys.dont_write_bytecode=True
from setup_d37 import *

def run():
    audit('ANCHOR START')
    log('D37-repl | Daughter EIM-1 | Original runs/20261224-wave4-D37 | CPU threads=1', 'torch',torch.__version__,'nice',os.nice(0))
    log('Reference source sha256',sha(Path(WDIR).parents[1]/'daughter.py'))
    log('Prompt ~ draws',T,'temperature',TEMP,'mask ＊ in sampler only. Score T=1 full vocabulary before masking.')
    log('ANCHOR archive path',ORIG.name,'seeds',f'{START["anchor"]}..{START["anchor"]+SIZE-1}')
    models={a:stock(a) for a in (*ARMS,'a0')}
    base=models['intact']
    texts={a:pages(base,'anchor',a) for a in ARMS}
    v=len(base.vocab)
    st={a:book(v) for a in models}
    for arm,seq in texts.items():
        checked=spotcheck(models[arm],'anchor',seq)
        log('Archive',arm,sha(textpath('anchor',arm)),'stock generated matches',f'{checked}/3',elapsed())
    per_arm=torch.zeros(len(ARMS),dtype=torch.long)
    st['sample']=torch.empty(SIZE,T,dtype=F)
    bs=40
    for b in range(0,SIZE,bs):
        e=seeded_exp(START['anchor']+b,bs,v)
        ref=texts['intact'][b:b+bs,:-1]
        for a,m in models.items():
            lp=m.forward(ref)
            record(st[a],base,ref,b,lp.exp())
            if a in ARMS:
                page=texts[a][b:b+bs]
                if a!='intact': lp=m.forward(page[:,:-1])
                s=sampler(lp)
                if a=='intact':st['sample'][b:b+bs]=s[...,base.id['月']]
                chosen=(s/e).argmax(2)
                err=chosen!=page[:,1:]
                if err.any():
                    log('First replay failure',a,b,err.nonzero()[0].tolist(),'total in batch',int(err.sum()))
                    raise AssertionError('Seeded replay failed')
                per_arm[ARMS.index(a)]+=chosen.numel()
        if b==0 or (b+bs)%400==0: log('Replayed through',b+bs,'of',SIZE,elapsed())
    st['written']=torch.stack([counts(base,texts[a]) for a in ARMS],1)
    log('All archived generated characters verified by stock seeded causal replay',per_arm.tolist(),'total',per_arm.sum().item(),'mismatches 0')
    for arm in models:
        totals=st[arm]['totals'].sum(1)
        assert (totals-texts['intact'][:,:-1].flatten().bincount(minlength=v)).abs().max()<1e-8
    audit('ANCHOR REPLAY END')
    st['cert']=(REG,DIGEST,START['anchor'],per_arm.tolist())
    torch.save(st,'anchor-stats.pt')
    log('Anchor sufficient statistics saved, no weights.',elapsed())

if __name__=='__main__': run()
