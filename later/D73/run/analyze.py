"""Run from here with the campaign dpy wrapper: analyze.py [discovery|confirm]."""
import sys
sys.dont_write_bytecode=True
from core import *

def startphase(phase):
    m=init(); tab=static(m); data=generate(m,phase,tab)
    if phase=='discovery':
        Path('poem.txt').write_text(poem(m,20261225)+'\n'); print('poem.txt seed 20261225',sha('poem.txt'))
    return m,tab,data

if __name__=='__main__':
    phase=sys.argv[1] if len(sys.argv)>1 else 'discovery'
    assert phase in ('discovery','sample','confirm','free')
    class Tee:
        def __init__(self): self.f=open('output.txt','w' if phase=='discovery' else 'a', buffering=1)
        def write(self,s): self.f.write(s); return sys.__stdout__.write(s)
        def flush(self): self.f.flush(); sys.__stdout__.flush()
    sys.stdout=Tee()
    from atlas import matrixatlas,drill
    if phase=='discovery':
        m,tab,data=startphase(phase); matrixatlas(m,tab); drill(m,tab,data)
    elif phase=='sample':
        m,tab,data=startphase('confirm')
    else:
        from evidence import confirm,free
        m=init(); tab=static(m); f='confirm-stock.txt'
        assert sha(f) in Path('output.txt').read_text()
        data=th.tensor([m.encode(s.replace('⏎','\n').replace('␠',' ')) for s in Path(f).read_text().splitlines()]); assert data.shape==(SEEDS['confirm'][1],81) and not (data==1).any()
        print('replay held-out stock',sha(f),data.shape)
        if phase=='confirm': confirm(m,tab,data)
        else: free(m,data,generate(m,'confirm',tab,True))
    hashgate('end')
