"""Post-result control, after analyze.py via campaign dpy. See SUPPLEMENT.md."""
import sys
sys.dont_write_bytecode=True
import analyze as a
import io, csv, json
from contextlib import redirect_stdout
from pathlib import Path
from collections import defaultdict
import torch as th

def hashes():
    return a.inputs()|{name:a.sha(name) for name in ('SUPPLEMENT.md','size_control.py','main.jsonl','sites.tsv')}

def readsites():
    pages=[]
    with open('main.jsonl',encoding='utf8') as f:
        for p,line in enumerate(f):
            row=json.loads(line);assert row['seed']==a.MAIN+p
            pages.append(a.M.encode(row['poem'][:a.LEN]))
    pages=th.tensor(pages);assert len(pages)==a.SIZE
    md=a.select(pages); uv=[];truth=[]
    with open('sites.tsv',encoding='utf8') as f:
        for m,row in enumerate(csv.DictReader(f,delimiter='\t')):
            p,t,j,h,_=md[m].tolist()
            assert [int(row[k]) for k in ['seed','t','j']]==[a.MAIN+p,t,j]
            uv.append(a.M.encode(row['U']+row['V']))
            truth.append([float(row['1a'+d+'.'+mode+'.'+target]) for d in 'DNTUVP' for mode in a.MODES for target in ['LF','T']])
    assert len(truth)==len(md)
    return pages,md,th.tensor(uv),th.tensor(truth).view(len(md),6,2,2)

def study():
    sig=hashes();assert sig['model.safetensors']==a.PIN and sig['PREREG.md']==a.DESIGN
    print('POST-RESULT SIZE CONTROL (unscored) start sha256',sig)
    a.M=M=a.load(threads=1);a.W=W=M.W
    assert th.get_num_threads()==1 and M.embed.dtype==th.float64 and M.embed.device.type=='cpu'
    a.D,a.N,a.T=M.encode('。\n~');a.signs=th.tensor([s in a.SIGNS for s in M.vocab]);a.signset=set(M.encode(a.SIGNS))
    a.V=a.norm(M.embed)@W[a.H00+'.v'].T;a.OV=ov=a.V@W[a.H00+'.o'].T
    pages,md,uv,truth=readsites()
    marks=ov[[a.D,a.N,a.T]];pool=marks.mean(0);radius=pool.norm()
    parallel=((marks@pool)/pool.square().sum())[:,None]*pool
    residual=marks-parallel
    a.check('parallel plus perpendicular',parallel+residual-marks)
    a.check('perpendicular',residual@pool)
    print(f'OV norms D N T P: {a.fmt(marks.norm(dim=1))} {radius:.5f} word mean={ov[uv].norm(dim=-1).mean():.5f}')
    print('signed projections in P units D N T:',a.fmt((marks@pool)/pool.square().sum()))
    # Work only on the contributing subset of the main rows.
    active,new_index=th.unique(md[:,0],return_inverse=True,sorted=True);data=pages[active]
    samples=[];out=[]
    for offset in range(0,len(data),32):
        st=a.stock(data[offset:offset+32],True)
        rows=((new_index>=offset)&(new_index<offset+32)).nonzero().flatten()
        for idx in rows.split(128):
            samples.append(idx);p,t,j=md[idx,:3].T;reader=a.Reader(st,new_index[idx]-offset,t);reader.setup(j)
            raw=th.cat((marks.expand(len(idx),-1,-1),ov[uv[idx]],pool.expand(len(idx),1,-1)),1)
            scaled=raw[:,:5]*(radius/raw[:,:5].norm(dim=2,keepdim=True))
            a.check('scaled to P norm',scaled.norm(dim=2)-radius)
            # Through the same native coefficient at each site, no redistribution.
            vs=th.cat((raw,scaled,parallel.expand(len(idx),-1,-1),(pool+residual).expand(len(idx),-1,-1)),1)
            y=reader.run(reader.propagate(reader.a[:,None,None]*vs))
            a.check('raw vs sites.tsv',y[:,:6]-truth[idx]);out.append(a.features(y))
    assert th.equal(th.cat(samples),th.arange(len(md)))
    y=th.cat(out);actual=y[:,:3];P=y[:,5:6];para=y[:,11:14];perp=y[:,14:17]
    credit1=(para-P+actual-perp)/2;credit2=(perp-P+actual-para)/2
    a.check('parallel allocation',credit1+credit2-(actual-P))
    differences={}
    for label,start in [('raw',0),('equalLength',6)]:differences[label+' W-P']=y[:,start+3:start+5].mean(1)-P[:,0]
    for label,x in [('raw',actual),('equalLength',y[:,6:9]),('parallelOnly',para),('perpOnly',perp),('parallelCredit',credit1),('perpCredit',credit2)]:
        differences[label+' D-mid']=x[:,0]-(x[:,1]+x[:,2])/2
        differences[label+' N-T']=x[:,1]-x[:,2]
    bs=a.boot(a.mult_weights(),md[:,0],differences)
    print('Native first, equalLength=normalize each donor OV to P length, mid=mean of N,T outcomes, W=mean of U,V outcomes. Pairs of 99% exploratory CIs B pp | L nat.')
    for i,mode in enumerate(a.MODES):
        for key,x in bs.items():print(mode,key,a.cistr(x[:,i,a.B]),'|',a.cistr(x[:,i,a.L]))
    for key,err in a.GATES.items():print('post-result gate',key,'%.6e'%err)
    post=hashes();assert sig==post
    print('POST-RESULT END sha256',post)
    a.stamp('size control PASS, original inputs unchanged. No change to verdict.')

if __name__=='__main__':
    dst=Path('output.txt');s=dst.read_text(encoding='utf8')
    assert 'PASS gates, inputs unchanged, DONE' in s and 'POST-RESULT SIZE CONTROL' not in s
    log=io.StringIO()
    with redirect_stdout(log):
        print('\nD187 registered log sha256',a.sha(dst))
        study()
    with dst.open('a',encoding='utf8') as f:f.write(log.getvalue())
    print('size_control completed')
