"""Direct check of numerical deviation. Diagnostic stress only, not a new test or refit of the whole bank."""
import sys
sys.dont_write_bytecode=True
from common_v import *
import torch,subprocess,ctypes as ct
from refit import refit
from infer import matrix,test_radius,predict,buckets

def build(filename):
    dll=home/(filename+'.so');cmd=['g++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared','-x','c++',str(A/filename),'-o',str(dll)]
    subprocess.run(cmd,env=dict(os.environ,TMPDIR=str(home)),check=True)
    native=ct.CDLL(str(dll));fit=native.fit_d36;fit.restype=None
    fit.argtypes=[ct.c_int,ct.POINTER(ct.c_int),ct.c_int,ct.POINTER(ct.c_double)]
    dll.unlink()
    def runner(x):
        n=len(x)-8; values=(ct.c_int*n)(*x[8:]);out=(ct.c_double*7)();fit(n,values,0,out);return list(out)
    return runner

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    assert sha(A/'attempt1.cpp.txt') in (A/'attempt1.txt').read_text() and sha(A/'scatter.cpp') in (A/'output.txt').read_text()
    f=build('attempt1.cpp.txt');native=build('scatter.cpp')
    z=json.loads((A/'failure_x.json').read_text());raw=f(z);print('Original native fit on 侯',raw[:6]);assert not math.isfinite(raw[1])
    data=tsv(A/'worlds.tsv');index={r['order_counts_hash']:r for r in data if int(r['extended'])};refits={}
    for lab,x,truth,_ in json.loads(Path('vinputs.json').read_text()):
        if lab=='actual' or lab.endswith('-retry'):
            result=native(x);assert result[0]==truth
            if lab!='actual':
                r=index[sha256(str(x).encode()).hexdigest()];assert int(r['extended'])==result[6]
            alternative=refit(x,lab=='actual',True)[0]
            print(lab,'native V',result[0],'native ll',result[1],'retries',int(result[6]),'tail-reflected V',alternative[1])
            if lab=='actual':assert abs(alternative[1]-truth)<1e-8
            else:refits[r['order_counts_hash']]=alternative[1]
    assert len(index)==len(refits)==8
    print('Sensitivity only: change emission tail evaluation on just the flagged rows. Retain the registered finite-precision scorer for all official estimates.')
    obs=matrix([json.loads((A/'observed.json').read_text())['obs']])
    for use_alt in [False,True]:
        def bank(f,split):
            return matrix([[refits.get(a['order_counts_hash'],float(a['V'])) if use_alt else float(a['V']),float(a['Q']),float(a['G']),int(a['bin'])] for a in data if a['arm']=='natural' and a['family']==f and a['split']==split])
        di=bank('D','fit');dt=bank('D','test'); print('alternative?',use_alt,'D V Q J medians',*[predict(di,obs,c)[0,1].item() for c in 'VQJ'])
        pv=[]
        for k in buckets:
            p=test_radius(di[di[:,3]==k,:2],dt[dt[:,3]==k,:2],obs); pv.append(round(float(p),5))
        print('D forward p',pv)
        for f,g in [('D','D'),('D','P'),('P','D'),('D','U')]:
            train=bank(f,'fit'); test=bank(g,'test'); y=test[:,2];a,b,c=predict(train,test[:,:2],'J').T
            print(f,'->',g,'J coverage',int(((a<=y)&(y<=c)).sum()),len(y))
if __name__=='__main__':save('numeric.txt',main)
