"""After analyze.py: descriptive, post-A swap grid; see POSTHOC.md."""
import sys,io,contextlib
sys.dont_write_bytecode=True
from analyze import m, E, H, W, U, V, C, norm, scale, full, replay, digest, weights, ch, I, ROOT, torch, gzip, json, F, Path

cases=['聲音','時候','歲月','花兒','月亮']
de,yi=m.encode('的一'); targets=[I[c[1]] for c in cases]

def final(r,pre):
    # pre: batch x alternatives x D, for last token only; return vocabulary only.
    def mlp(x,k):return x+(norm(x)@W[f'layers.{k}.first'].T).relu()@W[f'layers.{k}.second'].T
    x=mlp(pre,0); h=norm(x); total=0
    for i in range(2):
        nm=f'layers.1.heads.{i}'; wq,wk,wv,wo=[W[nm+'.'+w].T for w in 'qkvo']
        q=h@wq; prior=r.l1[:,:-1];k=prior@wk
        k_old=torch.cat((F.pad(k[:,:-1,:64],(0,0,1,0)),k[:,:,64:]),-1)
        s0=q@k_old.transpose(1,2);s1=(q[:,:,:64]*k[:,-1:,:64]).sum(-1)+(q[:,:,64:]*(h@wk)[:,:,64:]).sum(-1)
        att=(torch.cat((s0,s1[:,:,None]),-1)*scale+W[f'position.{i}'][r.T-1,:r.T]).softmax(-1)
        total=total+(att[:,:,:-1]@(prior@wv)+att[:,:,-1:]*(h@wv))@wo
    return (norm(mlp(x+total,1))@U.T+W['bias'][r.T-1]).softmax(-1)

def run():
    print('\n=== D72 exploratory RECEIVER GRID / see POSTHOC.md, no verdict weight ===')
    print('start sha256',weights(),'probe.py',digest('probe.py'),'POSTHOC.md',digest('POSTHOC.md'))
    path=ROOT.parent/'20261224-wave5-D42/poems-fresh-on.jsonl.gz'
    assert digest(path)=='437cbda1681e232f5fa0d821a31b2f8f32033a4dd01fe5c0ff0367357f6294e6'
    with gzip.open(path,'rt') as f:
        for _ in range(2048):next(f)
        stems=torch.tensor([m.encode(json.loads(next(f)))[:24] for _ in range(32)])
    print('32 B stems seeds 4212049..4212080, first 24 tokens. P in % = floor. For each actual source, replace it by the other only in K or V or both at the final L0H0 query.')
    print('V rank: replace only one-back value by every character at stock attention, rank 的 by mean target P. Raw rank: uncentered L[:,target]. Cross Δpp: V(的)-V(一), at fixed attention, outputs 音 候 月 兒 亮.')
    errors=[]
    for case in cases:
        qid,out=m.encode(case)
        for src,alt in [(yi,de),(de,yi)]:
            ids=torch.cat((stems,torch.tensor([[src,qid]]).repeat(len(stems),1)),1);r=full(ids)
            att=r.a.p[:,-1,-2]
            p0=r.pre[:,-1:, :];pp=p0+att[:,None,None]*(C.z-C.z[src])[None]
            choices=final(r,pp);means=choices.mean(0);scores=means[:,out];rank=int((scores>scores[de]).sum())+1
            raw=int((C.L[:,out]>C.L[de,out]).sum())+1
            s=r.a.s[:,-1].clone();s[:,-2]+=C.b[qid,alt]-C.b[qid,src];s[:,-1]+=C.a[qid,alt]-C.a[qid,src]
            a=s.softmax(-1);alt_pre=p0-r.a.w[:,-1:]+a[:,None,:]@C.z[ids]
            both=alt_pre+a[:,-2,None,None]*(C.z[alt]-C.z[src])
            ps=final(r,torch.cat((alt_pre,both),1)).mean(0)
            other=(means[de,targets]-means[yi,targets])*100
            errors.append((choices[:,src]-r.out.v[:,-1]).abs().max())
            for new in [alt,I['我'],I['~']]:
                patch=torch.zeros_like(r.pre);patch[:,-1]=att[:,None]*(C.z[new]-C.z[src]);v=replay(r,patch).v[:,-1]
                errors.append((choices[:,new]-v).abs().max())
            print(f'{ch(src)}{case[0]}→{case[1]} attention={att.mean():.4f} stock={100*scores[src]:.3f}% K={100*ps[0,out]:.3f}% V={100*scores[alt]:.3f}% KV={100*ps[1,out]:.3f}% rank={rank}/384 raw={raw}/384 median={scores.median()*100:.3f}% top5={m.decode(scores.topk(5).indices.tolist())}', 'cross',*[f'{v:+.3f}' for v in other])
    print(f'grid check vs stock and replay max|error|={max(errors):.3e}');assert max(errors)<1e-9
    print('grid end sha256',weights(),'PASS')
    # Formatting only: derive percentages from the main output's rounded shares.
    import re
    from decimal import Decimal
    def fmt(x):return f'{Decimal(x)*100:.2f}%'
    print('Unit conversions from rounded shares above:')
    for v in '愛疼想給月':
        for label in (['H0KV','H0K','H0V','H1KV'] if v=='愛' else ['H0KV']):
            frac=re.search(rf'^{v} {label} +G=.+? share=([+.0-9]+)',txt,re.M)[1]
            print(v,label,'share of G lost',fmt(frac))
    interval=re.search(r'H0KV lost fraction=([+.0-9]+) \[([+.0-9]+),([+.0-9]+)\]',txt)
    print('愛 KV 95% interval',*[fmt(a) for a in interval.groups()])
    vals=re.search(r'^word +n=\d+ mass ([.0-9]+) ([.0-9]+) ([.0-9]+) marks .+? pos ([.0-9]+) ([.0-9]+)',txt,re.M)
    print('Word mass self, one back, older; pos self, one back:',*[fmt(x) for x in vals.groups()])

if __name__=='__main__':
    txt=Path('output.txt').read_text()
    assert 'DONE' in txt and 'RECEIVER GRID' not in txt
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf):run()
    with open('output.txt','a') as f:f.write(buf.getvalue())
    print(buf.getvalue())
