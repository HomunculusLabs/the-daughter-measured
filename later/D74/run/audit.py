"""Mechanical spot-check of the unexpected V2 effect, using stock cache directly.
Rebuild full key/value tensors for every inner coalition, credit by explicit orders.
No imports from the analysis modules; reads rounded case rows as assertions only.
"""
import sys, csv, random, itertools, hashlib, math
sys.dont_write_bytecode=True
from pathlib import Path
import torch
sys.path.insert(0,str(Path.cwd().parents[1]/'tools'))
from common import WDIR, load
from daughter import rms_norm

def audit():
    path=Path(WDIR)/'model.safetensors'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest=='7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
    model=load(threads=1); W=model.W
    def read(name): return Path(name+'.txt').read_text().replace('⏎','|').splitlines()
    stock,cal=read('stock'),read('calibration')
    restore=lambda s:s.replace('|','\n').replace('␣',' ')
    with open('endings.tsv') as stream: checks=random.Random(74104).sample(list(csv.DictReader(stream,delimiter='\t')),32)
    coeff=torch.zeros(6,64,dtype=torch.float64)
    for perm in itertools.permutations(range(6)):
        s=0
        for i in perm:
            coeff[i,s]-=1; s+=2**i; coeff[i,s]+=1
    coeff/=math.factorial(6)
    flags=torch.tensor([[int(i) for i in f'{z:06b}'[::-1]] for z in range(64)])
    worst=0.
    def mul(a,name): return a@W[name].t()
    with torch.inference_mode():
        for row in checks:
            t=int(row['t']); d=int(row['donor_t'])
            text=restore(stock[int(row['seed'])-7400001][:t+1]); pair=restore(cal[int(row['donor_seed'])-7403001][d-2:d]); assert text.endswith('愛你。')
            ids=torch.tensor([model.encode(text[:-3]+pair+'。'),model.encode(text)])
            cache={}; model.forward(ids,cache)
            emb=model.embed[ids]; lower=[]
            for h in ['layers.0.heads.0','layers.0.heads.1']:
                lower.append(mul(cache[h]@mul(rms_norm(emb),h+'.v'),h+'.o'))
            history=rms_norm(emb+sum(lower)+mul(cache['layers.0.mlp'],'layers.0.second'))
            terms=torch.zeros(6,dtype=torch.float64)
            for x,y in itertools.product(range(2),repeat=2):
                local=emb[0,-1]+lower[0][x,-1]+lower[1][y,-1]
                local=local+mul(mul(rms_norm(local),'layers.0.first').relu(),'layers.0.second')
                context=history.clone(); context[:,-1]=rms_norm(local)
                other='layers.1.heads.1'; other_a=model._scores(context,other,1)[:,-1].softmax(-1)
                y1=mul((other_a.unsqueeze(-1)*mul(context,other+'.v')).sum(1),other+'.o')
                target='layers.1.heads.0'; k=mul(context,target+'.k'); v=mul(context,target+'.v')
                k_all=k[0].repeat(64,1,1); v_all=v[0].repeat(64,1,1)
                v_all[:,-3]=v[flags[:,0],-3]; v_all[:,-2]=v[flags[:,1],-2]
                k_all[:,-3,64:]=k[flags[:,2],-3,64:]; k_all[:,-3,:64]=k[flags[:,3],-3,:64]
                k_all[:,-2,64:]=k[flags[:,4],-2,64:]; k_all[:,-2,:64]=k[flags[:,5],-2,:64]
                q=mul(context[0,-1],target+'.q')
                score=k_all[...,64:]@q[64:]; score[:,1:]+=k_all[:,:-1,:64]@q[:64]
                a=(score/math.sqrt(128)+W['position.0'][t,:t+1]).softmax(-1)
                y0=mul(torch.bmm(a.unsqueeze(1),v_all).squeeze(1),target+'.o')
                for z in [0,1]:
                    yy=local+y0+y1[z]
                    state=rms_norm(yy+mul(mul(rms_norm(yy),'layers.1.first').relu(),'layers.1.second'))
                    pred=(state@model.unembed.T+W['bias'][t])/.85; pred[:,1]=-torch.inf
                    f=pred.softmax(-1)[:,0].logit()
                    for slot,idx in [(0,x+2*y+8*z),(63,x+2*y+4+8*z)]:
                        worst=max(worst,abs(f[slot].item()-float(row['f'+str(idx)])))
                    n=x+y+z; terms+=(coeff@f)*math.factorial(n)*math.factorial(3-n)/24
            for val,key in zip(terms.tolist(),['V2(愛)','V1(你)','ownK2','shiftK2','ownK1','shiftK1']):
                worst=max(worst,abs(val-float(row[key])))
    assert worst<1e-7 and hashlib.sha256(path.read_bytes()).hexdigest()==digest
    result=f'spot check PASS: cache + direct mixed K/V tensors + all orders on {len(checks)} sampled sites; max discrepancy vs rounded table {worst:.4g}; sha256 unchanged {digest}'
    Path('audit.txt').write_text(result+'\n'); print(result)
if __name__=='__main__': audit()
