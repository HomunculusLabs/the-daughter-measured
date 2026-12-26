"""D98-v B: joint sign+newline two-position interventions. No D98 imports."""
import sys
sys.dont_write_bytecode=True
import time, math
from collections import defaultdict
from fresh_pairs import calibrate,torch,sha,weight,expected,batches,txt
from torch.nn.functional import linear

def norm(x):return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)
def tv(x,y):return (x-y).abs().sum(-1)*.5
def ci(x):
    f=x.mean().item(); h=1.96*x.std().item()/math.sqrt(x.numel())
    return f'{f:.5f} [{f-h:.5f}, {f+h:.5f}]'

def prob(p):
    u=p.log()/.85; u[...,1]=-math.inf
    return u.softmax(-1)

heads=[f'L{i}H{h}' for i in range(2) for h in range(2)]
routes=['Emb',*heads,'M0','M1','id','ptr','heads']

class Page:
    def __init__(self,m,prefix):
        self.m=m; W=m.W; self.ids=prefix; self.T=prefix.size(1); self.n=prefix.size(0)
        # Materialize prefix key/values once using stock attention maps and activation cache.
        cache={}; m.forward(prefix,cache)
        self.mem={}; x=m.embed[prefix]
        for l in range(2):
            h=norm(x); ad=0
            for i in range(2):
                a=f'layers.{l}.heads.{i}'
                v=linear(h,W[a+'.v']); self.mem[a]=(linear(h,W[a+'.k']),v)
                ad=ad+linear(cache[a]@v,W[a+'.o'])
            x=x+ad+linear(cache[f'layers.{l}.mlp'],W[f'layers.{l}.second'])
        self.mem['pointer']=(linear(norm(x),W['pointer.k']),None)
    def run(self,sign,route=None,clean=None):
        m=self.m; w=m.W; n=self.n;t=self.T; writes={}
        # first axis is mark-vs-period. Positions t and t+1 are processed together;
        # mask forbids any influence from t+1 on t.
        seq=torch.tensor([m.encode(sign+'\n'),m.encode('。\n')])[:,None,:].expand(2,n,2)
        def change(k,u):
            writes[k]=u
            if k==route or (route=='heads' and k in heads) or (route=='whole' and k in ('Emb','id')):
                return clean[k].flip(0)
            return u
        def attend(h,a,table):
            k,v=self.mem[a]; q=linear(h,w[a+'.q']); kk=linear(h,w[a+'.k'])
            # Dot product to current key coordinates and lagged coordinates separately.
            dim=kk.size(-1);half=dim//2
            kfull=torch.cat([k.unsqueeze(0).expand(2,-1,-1,-1),kk],2)
            curr=q[...,half:] @ kfull[...,half:].transpose(-2,-1)
            prev=q[...,:half] @ kfull[:,:,:-1,:half].transpose(-2,-1)
            curr[...,1:]+=prev
            raw=curr/math.sqrt(dim)+w[f'position.{table}'][t:t+2,:t+2]
            raw[...,0,-1]=-math.inf
            if v is None:return raw
            p=raw.softmax(-1)
            old=p[...,:t]@v.unsqueeze(0); new=p[...,t:]@linear(h,w[a+'.v'])
            return linear(old+new,w[a+'.o'])
        x=change('Emb',m.embed[seq])
        for l in range(2):
            h=norm(x); additions=[]
            for i in range(2):
                a=f'layers.{l}.heads.{i}'
                additions.append(change(f'L{l}H{i}',attend(h,a,i)))
            x=x+sum(additions)
            middle=linear(norm(x),w[f'layers.{l}.first']).relu()
            x=x+change(f'M{l}',linear(middle,w[f'layers.{l}.second']))
        h=norm(x); word=linear(h,m.unembed)+w['bias'][t:t+2]
        copy=change('ptr',attend(h,'pointer',2))
        dest=torch.cat([self.ids.unsqueeze(0).expand(2,-1,-1),change('id',seq)],-1)
        # Work in unnormalized probability units before the final temperature.
        raw=word.exp().scatter_add(-1,dest.unsqueeze(2).expand_as(copy),copy.exp())
        return prob(raw),writes
    def measure(self,sg):
        clean,writes=self.run(sg); rows={}; stock=[]
        for mark in [sg,'。']:
            ids=torch.cat([self.ids,torch.tensor(self.m.encode(mark+'\n')).expand(self.n,-1)],1)
            stock.append(prob(self.m.forward(ids)[:,-2:].exp()))
        oracle=torch.stack(stock); whole,_=self.run(sg,'whole',writes)
        diff=max((clean-oracle).abs().max().item(),(whole-oracle.flip(0)).abs().max().item())
        assert diff<1e-9
        rows['TV']=tv(clean[0],clean[1]); swap=clean.flip(0)
        for k in routes:
            pp,_=self.run(sg,k,writes)
            rows[k]=tv(clean,pp).mean(0); rows[k+'_gap']=tv(swap,pp).mean(0)
        return rows,diff

def main():
    start=time.time(); m=calibrate(); dif=0.; total=0
    assert torch.equal(m.W['descriptors'][:,m.id['？']],m.W['descriptors'][:,m.id['。']])
    print('descriptor difference',float((m.W['descriptors'][:,m.id['？']]-m.W['descriptors'][:,m.id['。']]).abs().max()))
    acc=defaultdict(lambda:defaultdict(list))
    for t,items in batches('U'):
        prefix=torch.tensor([m.encode(row['prefix']) for row in items]); page=Page(m,prefix)
        for mark in ['？','！']:
            res,err=page.measure(mark); dif=max(err,dif)
            for name,z in res.items(): acc[mark][name].append(z)
        total+=len(items)
        if total%1000<len(items):print('pages',total,'seconds',round(time.time()-start,2))
    print('stock check and joint Emb+id into donor both positions max err',dif,'pages',total);assert total==4096
    collected={}
    for label,sg,col in [('U','？',0),('U！vs。','！',0),('U+newline','？',1)]:
        d=collected[label]={k:torch.cat(z)[:,col] for k,z in acc[sg].items()}
        line=f"READING {label} n {total} post-sampling TV {ci(d['TV'])}"; print(line);assert line in txt
        for k in routes:
            row=f'{label} swap {k:7s} movement={ci(d[k])}'
            pct=100*(1-d[k+'_gap'].mean()/d['TV'].mean()); a=f'attenuation={pct:+.2f}%'
            print(row,a); assert any(x.startswith(row) and a in x for x in txt.splitlines()),row
    d=collected['U'];paired=collected['U！vs。']; result=d['TV'].mean()-1.96*d['TV'].std()/total**.5>.05
    print('TV criterion 0.05',bool(result))
    for key in [*heads,'M0','M1','id']:
        v=d['ptr']-d[key]; result&=v.mean()-1.96*v.std()/total**.5>0
        l='D: ptr minus '+key+' movement '+ci(v);print(l,'MDE80=%.5f'%(2.8*v.std()/total**.5));assert l in txt
    for head in heads:
        l='U sign control movement difference '+head+' '+ci(d[head]-paired[head]);print(l);assert l in txt
    print('D',bool(result)); print('weights END',sha(weight));assert sha(weight)==expected
    print('fresh routes PASS seconds',round(time.time()-start,2))
if __name__=='__main__':
    with open('fresh_routes.txt','w',buffering=1) as f:
        sys.stdout=f
        main()
