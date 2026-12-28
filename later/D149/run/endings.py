"""Post hoc only, no new samples. Run via dpy after supplement.py. Quantify which *visible* endings
contribute to the lift, not when the pointer was accessed. A cut can change both wording and opportunities.
"""
from pathlib import Path
import hashlib, json, re, math, statistics as st, io, contextlib
marker='\nD149 POST HOC VISIBLE ENDINGS'
text=Path('output.txt').read_text().split(marker)[0]
assert 'SUPPLEMENT PASS' in text
assert hashlib.sha256(Path('tails-period.jsonl').read_bytes()).hexdigest() in text

def measure(groups):
    mu=st.mean(st.mean(x) for x in groups)
    se=math.sqrt(sum(st.variance(x)/len(x) for x in groups))/len(groups)
    return '%+.3f [%+.3f, %+.3f]'%(mu,mu-1.96*se,mu+1.96*se)

def main():
    print(marker,'2026-12-27, endings.py sha256',hashlib.sha256(Path('endings.py').read_bytes()).hexdigest())
    print('POST HOC: partition M ending by observed token immediately before it (spaces count). Not the moment of pointer use. Pointwise 95%, pp, equal group weights.')
    rr=[json.loads(x) for x in open('tails-period.jsonl')]; by={'A':[],'N':[]}
    for r in rr:
        c=r['page'][-1]; vals=[]
        for rep in r['tails']:
            group=[]
            for s in rep:
                word=next((a for a in re.split(r'[。？！，\n~]',s)[:-1] if a.strip(' ')),None)
                if word is None or not word.rstrip(' ').endswith('嗎'):
                    group.append(None); continue
                w=word.rstrip(' '); x=w[-2] if len(w)>1 else ''
                cat='same' if c==x else ('you_to_I' if c in '你妳' and x=='我' else 'remaining')
                group.append(cat)
            vals.append(group)
        by[r['group']].append(vals)
    allc=[]; allt=[]
    for tag,basket in [('all',{'same','you_to_I','remaining'}),('same',{'same'}),('different',{'you_to_I','remaining'}),('you_to_I',{'you_to_I'}),('remaining',{'remaining'})]:
        plain=[]; cut=[]; lost=[]; tot=[]
        for gs in by.values():
            cs=[]; ks=[]; ts=[]; ls=[]
            for dd in gs:
                nums=[sum(rep[a] in basket for rep in dd)*100/len(dd) for a in (0,1,2,3,12,13,14,15)]
                c,k=[(a-b+x-y)/2 for a,b,x,y in (nums[:4],nums[4:])]
                cs.append(c); ks.append(k); ls.append(c-k); ts.append(nums[0]-nums[3])
            plain.append(cs); cut.append(ks); lost.append(ls); tot.append(ts)
        print(tag,'C',measure(plain),'Ccut',measure(cut),'lost',measure(lost))
        if tag=='all': allc,allt=plain,tot
        if tag in ('same','different'): assert ('C pp point95 '+measure(plain)) in text
    av=lambda v:st.mean(st.mean(g) for g in v)
    share=av(allc)/av(allt); assert av(allt)>0
    infl=[[100*(c-share*y)/av(allt) for c,y in zip(x,t)] for x,t in zip(allc,allt)]
    h=1.96*math.sqrt(sum(st.variance(z)/len(z) for z in infl))/len(infl)
    print('Averaged label fraction C/T = %.2f%% [%.2f%%, %.2f%%] of diagonal rate change, delta method; not a token attribution.'%(100*share,100*share-h,100*share+h))
    print('POST HOC consistency PASS; no change to preregistered verdict.')

buf=io.StringIO()
with contextlib.redirect_stdout(buf): main()
Path('output.txt').write_text(text+buf.getvalue()); print(buf.getvalue())
