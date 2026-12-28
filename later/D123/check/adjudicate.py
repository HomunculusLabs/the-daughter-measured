"""Receipt check and contrasts using verifier-generated numbers only."""
import re,json,math,hashlib
from functools import lru_cache
import torch as t

# Brief line -> evidence lines in D123 output. For protocol constants use the original registration / reader too.
links={6:[303],10:[2],14:[26,27,28,29,30,31],18:[27,36],19:[28,53],20:[29,62],21:[30,70],22:[31,78],24:[27,31,88,89,101,116],26:[150,153],30:[34,35],32:[35,161,191,203,204,217],33:[21,24,185,191,201,221,251,252,254],41:[161,191,36,78],42:[161,191,36,78],43:[161,191,36,78],44:[161,191,36,78],46:[161,191,207,208],48:[164,194],50:[166,196,210,170,200],54:[13],58:[161],59:[191],60:[205],62:[205,131,192],64:[315,316,319],66:[331,332]}
num=r'[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?:/\d+)?'
def receipts(folder,log,note):
    brief=(folder/'brief.md').read_text();index=(folder/'index_line.txt').read_text();items=json.loads((folder/'followups.json').read_text())
    assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D123') and all('## '+h+'\n' in brief for h in ('Verified','What it means','Open questions'))
    assert len(index.splitlines())==1 and 'SUPPORTED 4/4' in index
    assert len(items)<=2 and all(set(x)=={'title','goal'} and x['title'] and x['goal'] for x in items)
    note('followups.json valid; unscored question(s):',[q['title'] for q in items])
    o=log.splitlines()
    for name,text,context in [('brief',brief,links),('index',index,{1:[303,36,78,161,191]})]:
        all_tokens=re.findall(num,text);assert all(k in log for k in all_tokens)
        count=0
        for ln,line in enumerate(text.splitlines(),1):
            cleaned=re.sub(r'D\d+|L\d+H\d+|MLP\d+|eim1','',line)
            vals=re.findall(num,cleaned)
            if not vals:continue
            count+=len(vals); assert ln in context,(name,ln,vals)
            sources=' '.join(o[i-1].replace('–',' ') for i in context[ln]); more=''
            if ln in (26,30) and name=='brief':
                reg=(folder/'PREREG.md').read_text().splitlines(); py=(folder/'analyze.py').read_text().splitlines()
                if ln==26:
                    more='; D123 PREREG.md:12 and analyze.py:122 for moveX k=3'
                    assert 'last 3' in reg[11] and 'z.k==3' in py[121]
                    sources+=' '+reg[11]+' '+py[121]
                else:
                    more='; D123 PREREG.md:13 and analyze.py:125-145 for 24, 8'
                    assert 'first 24 Han' in reg[12] and 'w[:8]' in py[135]
                    sources+=' '+reg[12]+' '+' '.join(py[124:145])
            for v in vals:
                pat=r'(?<![.\d])'+re.escape(v)+r'(?!\d)'
                assert re.search(pat,sources),(name,ln,v,sources)
            note(name,ln,'D123 output lines',context[ln],more,':',' '.join(vals))
        note(name,'all literal numeric occurrences incl identifier components',len(all_tokens),'non-ID occurrences with contextual receipt',count,'missing 0')

@lru_cache(maxsize=8)
def indices(n,alternate=False):
    rng=t.Generator().manual_seed((882901 if alternate else 123027)+n)
    return t.randint(n,(2000,n),generator=rng)
def ci(a,alternate=False):
    vals=a[indices(a.numel(),alternate)].mean(1)
    xx=t.quantile(vals,t.tensor([.025,.975]))
    return (float(a.mean()),*xx.tolist())
def txt(bounds):return '%+.5f [%+.5f,%+.5f]'%tuple(bounds)
def joint(a,b,lrows,hrows):
    # Union draw; repeats of a shared poem carry to both samples in the same replicate.
    seeds=sorted({row[0] for row in lrows+hrows}); at={k:i for i,k in enumerate(seeds)}
    draw=indices(len(seeds));outs=[]
    for rows,x in [(lrows,a),(hrows,b)]:
        y=t.full((len(seeds),),t.nan);y[[at[r[0]] for r in rows]]=x
        outs.append(y[draw].nanmean(1))
    return (float(b.mean()-a.mean()),*t.quantile(outs[1]-outs[0],t.tensor([.025,.975])).tolist())
def diff(v):return v['G11']
def evaluate(panels,data,aux,note,log,folder):
    note('Receipt and interval checks; D123 output line numbers start at 1')
    receipts(folder,log,note)
    printed=log.splitlines(); comparisons=0; quoted=[]
    def anchor(s):
        nonlocal comparisons
        assert s in log,s
        comparisons+=1
    def lines(prefix):return [l for l in printed if l.startswith(prefix)]
    def stats(label,x,include_alt=False):
        m=ci(x)
        if include_alt:
            second=ci(x,True);note(label,txt(m),'width %.5f'%(m[2]-m[1]),'alternate',txt(second),'SE %.6f'%(x.std()/math.sqrt(x.numel())))
        else:note(label,txt(m))
        return m
    sh='natural_2-4';lo='natural_12-20'
    for key,z in data.items():
        x=z['G11']; m=ci(x);p=int((x>0).sum()); n=x.numel()
        msg=f'{key} n={n} G={txt(m)} positive={p} frac={p/n:.5f}'
        anchor(msg);note(msg)
        if key in (sh,lo,'Q3','Q16','M3','Q11','Q12','M11','M12'):stats(key+' G',x,True)
        # Check every printed named panel mean. G11 in the export is printed as G.
        for row in lines(key+' '):
            if ' link=' in row: continue  # post-hoc arm effects checked including intervals below
            if row.startswith((key+' R changes ',key+' factor rises ',key+' T-majority ')):continue  # paired changes, not levels
            for label,number in re.findall(r' (\w+)=([+-]\d+\.\d+)',row):
                k='G11' if label=='G' else label
                assert f'{z[k].mean():+.5f}'==number,(key,k,number)
                comparisons+=1
        if key in (sh,lo,'Q3','Q16','M3'):
            for k in ('B','H','I','ctrlB','B_T','B_N','RN11','RT11'):
                val=f'{k}={txt(ci(z[k]))}'; assert val in lines(key+' effects ')[0],(key,val)
            note(key,'G11 G01 G10 G00 B H I X-1 near far',*[f'{z[k].mean():+.5f}' for k in ('G11','G01','G10','G00','B','H','I','Gctrl1','Gnear1','Gfar1')])
            note(key,'M11_00 M11_10 M11_01 M11_11 past11 current11 paste_live paste_freeze',*[f'{z[k].mean():+.5f}' for k in ('M11_00','M11_10','M11_01','M11_11','past11','current11','paste_none_live','paste_none_freeze')])
            note(key,'RN11 RT11 RgN RgT PN_atT PT_atT PN_atN PT_atN',*[f'{z[k].mean():+.5f}' for k in ('RN11','RT11','RgN','RgT','PN_atT','PT_atT','PN_atN','PT_atN')])
        if key.startswith('natural'):
            g=panels[key]

            for name,fun in [('originT',lambda s,j:s[j]=='~'),('originN',lambda s,j:s[j]=='\n'),('prior',lambda s,j:re.search('。[~\n]',s[:j-1])),('no_prior',lambda s,j:not re.search('。[~\n]',s[:j-1]))]:
                ix=[i for i,(_,s,j) in enumerate(g) if fun(s,j)]
                msg=f'{key} {name} n {len(ix)} G {x[ix].mean():+.5f} RN {z["RN11"][ix].mean():+.5f} RT {z["RT11"][ix].mean():+.5f}'
                anchor(msg)
                if key==lo:note(msg)
            lengths=t.tensor([len(s)-j-2 for _,s,j in g])
            for k in lengths.unique().tolist():
                vv=x[lengths==k];msg=f'{key} k {k} n {len(vv)} G {vv.mean():+.5f} sd {vv.std():+.5f}'
                anchor(msg)
                if key==lo:note(msg)
        if key in (sh,lo,'Q3','Q16'):
            d=aux[key]
            for i in 'TN':
                for o in 'TN':
                    effect=d['link1'+i+o]-d['link0'+i+o]
                    msg=f'{key} n={n} X={i} out={o} link={txt(ci(effect))} P_live={d["prob1"+i+o].mean():.5f} P_cut={d["prob0"+i+o].mean():.5f}'
                    anchor(msg);note('post hoc',msg)
    for mode in ('Q','M'):
        ks=list(range(2,13))+[14,16]
        means=[data[mode+str(k) if k<16 else 'Q16']['G11'].mean() for k in ks]
        first=next(k for k,g in zip(ks,means) if g>0)
        msg=f'{mode} first positive tested mean {first}';note(msg);anchor(msg)
    for mode,a,b in [('Q','Q3','Q16'),('M','M3','Q16'),('moveX','moveX',lo),('truncate','truncate',lo),('natural',sh,lo)]:
        l,h=data[a],data[b];lr,hr=panels[a],panels[b]
        common=len(set(kk[0] for kk in lr)&set(kk[0] for kk in hr))
        if mode!='natural':
            assert [r[0] for r in lr]==[r[0] for r in hr]
            sg=int(((l['G11']<0)&(h['G11']>0)).sum());up=int((h['G11']>l['G11']).sum())
            msg=f'paired {mode} short_negative_long_positive {sg} of {len(lr)} fraction={sg/len(lr):.5f} rose {up}'
            anchor(msg);note(msg)
        rise=lambda k:ci(h[k]-l[k]) if mode!='natural' else joint(l[k],h[k],lr,hr)
        msg=f'CHANGE {mode} shared providers {common} rise={txt(rise("G11"))}'
        anchor(msg);note(msg)
        keys=['RN11','RT11','RgN','RgT','B','H','I','G00','G01','G10','Bavg','Havg','M11_00','M11_10','M11_01','M11_11','past11','current11','paste_none_live','paste_none_freeze']
        if mode in ('moveX','truncate'):keys=keys[:12]
        for k in keys:
            v=f'{k}={txt(rise(k))}'
            assert any(v in row for row in lines(mode+' ')),(mode,v)
            comparisons+=1
            if mode=='Q' or k in keys[:4]:note('rise',mode,v)
        if mode not in ('moveX','truncate'):
            anchor('ctrl rise '+txt(rise('Gctrl1')));note('rise',mode,'X-1 control',txt(rise('Gctrl1')))
    # Test A/B, both original RNG and independent resamples.
    def crosses(a,b,alt):
        x=data[a]['G11']; y=data[b]['G11']
        return min(len(x),len(y))>=40 and ci(x,alt)[2]<0<ci(y,alt)[1]
    l,h=data['Q3'],data['Q16'];ch={k:h[k]-l[k] for k in l}; rise=ch['G11']
    cc={'rise':rise,'B3':l['B'],'H3':l['H'],'H16':h['H'],'B half margin':ch['B']-.5*rise,'vs X-1 margin':ch['B']-ch['ctrlB'],'T-majority margin':-ch['RT11']-.5*rise,'geometric margin':-ch['RgT']-.5*rise}
    for k,x in cc.items():
        m=stats('test Q '+k,x,True);anchor(txt(m))
    for alt in [False,True]:
        A=crosses(sh,lo,alt); B=crosses('Q3','Q16',alt) and crosses('M3','Q16',alt)
        C=ci(l['B'],alt)[2]<0 and all(ci(cc[k],alt)[1]>0 for k in ('H3','H16','B half margin','vs X-1 margin')) and float(rise.mean())>0
        D=ci(cc['T-majority margin'],alt)[1]>0 and float(cc['geometric margin'].mean())>0 and float(rise.mean())>0
        count=sum([A,B,C,D]);label=('SUPPORTED' if count==4 else 'PARTIALLY SUPPORTED' if count else 'REFUTED')
        msg=f'D123 A natural {A} B balanced {B} C brake {C} D tilde majority {D} => {label} {count}/4'
        note('alternate' if alt else 'registered',msg);anchor(msg)
    for seed in (123998,812391):
        rg=t.Generator().manual_seed(seed); flip=t.randint(0,2,(2000,len(rise)),generator=rg)*2-1
        x=(flip*rise).mean(1); high=int((x>=rise.mean()).sum())
        huge=int((((flip*l['G11']).mean(1)<=l['G11'].mean())&((flip*h['G11']).mean(1)>=h['G11'].mean())).sum())
        msg=f'absolute rise 95th {t.quantile(x.abs(),.95):+.5f} at least observed rise {high} meet both endpoint magnitudes {huge}'
        note('Q orientation shuffles 2000 seed',seed,msg)
        if seed==123998:anchor(msg)
    note('Contextual summary comparisons incl panel values and contrasts',comparisons,'PASS; percentile intervals pointwise 95%, 2000 draws, same bootstrap seed and separate check for scoring')
    note('adjudicate.py sha256',hashlib.sha256(open('adjudicate.py','rb').read()).hexdigest())

if __name__=='__main__':
    from pathlib import Path
    folder=Path('../20261227-burn-D123')
    receipts(folder,(folder/'output.txt').read_text(),print)
