"""Run after replay.py via dpy; validate all tables, bars and literal receipts."""
import sys
sys.dont_write_bytecode=True
import json,math,re,csv,collections,hashlib,contextlib,traceback,statistics,os
from pathlib import Path
from replay import t,table,sha,check,src,wt,expected,fields

t.set_num_threads(1)
orig=(src/'output.txt').read_text();ll=orig.splitlines();lines=lambda *ns:' '.join(ll[n-1] for n in ns)

def recalc(blocks):
    val=dict(zip(fields,blocks.unbind(-1)))
    for name in ('rk','re','rp','rq'):val[name]/=val['rn']
    p=val['wap']=val['ap']/val['wp'];q=val['waq']=val['aq']/val['wq']
    val['wk']=val['wd']/val['wp']-t.log(val['wp']/val['wq'])
    val['we']=t.xlogy(p,p/q)+t.xlogy(1-p,(1-p)/(1-q))
    for s in 'rw':
        kt=val[s+'k'];ke=val[s+'e'];assert kt.min()>1e-10 and ke.min()>-1e-12 and (ke<=kt+1e-12).all()
        val[s+'s']=ke/kt
    val['J']=t.minimum(val['rs'],val['ws'])*((p>q)&(val['rp']>val['rq']))
    for name in ('p00','p10','p01','p11','l00','l10','l01','l11','zero'):val[name]/=val['fn']
    for family in 'pl':
        z,i,o,b=[val[family+a] for a in ('00','10','01','11')]
        val[family+'I']=(b-i)-(o-z)
        for k,v in zip(('In','Out','Both','InLast','OutLast'),(i-z,o-z,b-z,b-o,b-i)):val[family+k]=v
    return val

def interval(x):
    # Independent linear interpolation of the two order-statistic quantiles.
    u=x[1:].sort(dim=0).values
    assert u.isfinite().all()
    def quant(p):
        h=p*(len(u)-1);k=int(h);return u[k]+(h-k)*(u[k+1]-u[k])
    return t.stack([x[0],quant(.025),quant(.975)])

def analysis():
    print('\nAudit (computed from this verifier’s replay.tsv)',sha('audit.py'))
    check('dpy CPU slot',os.nice(0)>=15 and t.get_num_threads()==1)
    check('replay intact',sha('replay.tsv') in Path('output.txt').read_text())
    base=table(src/'edges.tsv');sel=table(src/'selection.tsv');replayed=table('replay.tsv')
    check('edges table corresponds literally to output', (src/'edges.tsv').read_text() in orig)
    edges=[r['edge'] for r in base]+['念君'];n=len(edges);idx=collections.defaultdict(list)
    for j,r in enumerate(base):
        assert sel[j]['edge']==edges[j] and sel[j]['count']==r['discovery'] and {'named':'case','named-control':'case-ctrl'}.get(sel[j]['kind'],sel[j]['kind'])==r['kind'];idx[r['kind']].append(j)
    w,s,c=[idx[k] for k in ['word','syntax','cross']];m=len(w);assert m==len(s)==len(c) and idx['case']==[0]
    assert len(replayed)==96*n and all(v['edge']==edges[j%n] and int(v['block'])==j//n for j,v in enumerate(replayed))
    a=t.tensor([[float(v[k]) for k in fields] for v in replayed]).reshape(96,n,-1)
    rep=2000;gen=t.Generator().manual_seed(20261227);sample=t.randint(96,(rep,96),generator=gen)
    bins=(sample+96*t.arange(rep)[:,None]).flatten().bincount(minlength=96*rep).view(rep,96).double()
    totals=t.cat((a.sum(0)[None],t.einsum('ib,bef->ief',bins,a)),0)
    h=recalc(totals)
    check('paired percentile bootstrap and chain bounds',all(x.isfinite().all() for x in h.values()),'draws',rep,'blocks',len(a),'min bootstrap natural opportunities',int(h['fn'][1:].min()))
    se={k:v[0] for k,v in h.items()};se['I_valid']=t.full((n,),rep)
    for col,metric in [('J','J'),('I','lI')]:_,se[col+'_low'],se[col+'_high']=interval(h[metric])
    errors={key:max(abs(float(r[key])-float(se[key][j])) for j,r in enumerate(base)) for key in list(base[0])[3:]}
    check('all edge estimates, bounds and valid counts',max(errors.values())<=5.001e-8,'rows',len(base),'columns',len(errors),'max difference',max(errors.values()))
    for line,j in [(340,0),(341,-1)]:
        printed=dict(re.findall(r'(\w+)=([-\d.]+)',lines(line)))
        check('dense sensitivity '+edges[j],len(printed)>15 and all(abs(float(se[key][j])-float(x))<=5.001e-8 for key,x in printed.items()),len(printed),'metrics')
    def mean(k,g):return h[k][:,g].mean(1)
    def diff(k,g):return mean(k,w)-mean(k,g)
    def bands(label,x):
        band=interval(x).tolist();print(label,'%.10f [%.10f, %.10f]'%tuple(band));return band
    bands('告訴 rs',h['rs'][:,0]);bands('告訴 ws',h['ws'][:,0]);joint=bands('告訴 J',h['J'][:,0]);bands('告訴 I',h['lI'][:,0]);bands('告訴 I zero',h['zero'][:,0]);
    # Validate every published interval to the precision actually rendered in the primary log.
    cimap={'告訴':([0],None),'只要 case-match':(idx['case-ctrl'],None),'words':(w,None),'syntax':(s,None),'crossed':(c,None),'words - syntax':(w,s),'words - crossed':(w,c)}
    ratio=lambda j,k,field:max(int(sel[j][field])/int(sel[k][field]),int(sel[k][field])/int(sel[j][field]))
    tight=[i for i,(j,k) in enumerate(zip(w,s)) if max(ratio(j,k,'left'),ratio(j,k,'right'))<=2]
    print('Endpoint calipers:',[(edges[w[i]],edges[s[i]]) for i in tight])
    factor=max(ratio(j,k,'count') for j,k in zip(w,s));print('maximum unsigned matched count factor',factor,format(factor,'.4f'))
    for field,label,ln in [('count','edge',16),('left','left',17),('right','right',18)]:
        ranks=[ratio(j,k,field) for j,k in zip(w,s)];assert f'{label} median={statistics.median(ranks):.4f} max={max(ranks):.4f}' in lines(ln)
    tw=[w[k] for k in tight];ts=[s[k] for k in tight]
    cimap.update({'tight words':(tw,None),'tight syntax':(ts,None),'tight difference':(tw,ts)})
    ces=[]
    for ln in ll:
        if 'width=' not in ln:continue
        head,dat=ln.split('  ',1);tag,k=head.rsplit(' ',1);g,z=cimap[tag]
        vals=[float(x) for x in re.findall(r'-?\d+\.\d+',dat)]
        assert len(vals)==4 and dat.endswith('valid=2000/2000')
        ci=interval(mean(k,g)-(mean(k,z) if z else 0)).tolist();ci.append(ci[-1]-ci[-2])
        ces.append(max(abs(x-y) for x,y in zip(vals,ci)))
    check('aggregate interval rows and widths',len(ces)>60 and max(ces)<=5.001e-7,len(ces),'max discrepancy at printed precision',max(ces))
    # Full sensitivity subsets from frozen rules, not chosen from the J values.
    reg=(src/'PREREG.md').read_text();P,V,N=[re.search(' '+k+' = ([^, .]+)',reg)[1] for k in 'PVN']
    def strict(a,b):return (a=='的' and b in N) or (a in P and b in V) or (a in V and b in P+'了')
    strictset=[i for i,v in enumerate(s) if strict(*edges[v])]
    cont=[i for i in range(m) if edges[w[i]] not in '每年 我們 還是 這裏 多少 怎麼 只有 如何 可以 以後'.split() and edges[s[i]] not in '也是 還有 還給 就是 不會 都是 這個 每個'.split()]
    for ids0,ln in [(strictset,333),(cont,336)]:
        v=[w[i] for i in ids0];z=[s[i] for i in ids0]
        assert lines(ln).endswith(' '.join(edges[j]+':'+edges[k] for j,k in zip(v,z)))
        for offset,k in enumerate(['J','lI'],1):
            left,right=float(mean(k,v)[0]),float(mean(k,z)[0]);vals=[float(x) for x in re.findall(r'-?\d+\.\d{6}',lines(ln+offset))];threshold=.5 if k=='J' else 0
            counts=[int((se[k][group]>threshold).sum()) for group in (v,z)]
            assert len(vals)==3 and max(abs(x-y) for x,y in zip([left,right,left-right],vals))<6e-7 and lines(ln+offset).endswith(f'{counts[0]}/{len(v)} vs {counts[1]}/{len(v)}')
            print('Supplement',len(v),k,left,right,counts)
    rmaj=(se['rs']>.5)&(se['rp']>se['rq']);wmaj=(se['ws']>.5)&(se['wap']>se['waq']);maj=se['J']>.5;pos=se['lI']>0
    assert (maj==(rmaj&wmaj)).all()
    for label,g in [('word',w),('syntax',s),('cross',c)]:
        print(label,'observed',int(se['observed'][g].sum()),'min opportunities',int(se['fn'][g].min()),'majority R,W,J,positive I',*[int(a[g].sum()) for a in [rmaj,wmaj,maj,pos]],'of',len(g))
        print('J majority edges',*[edges[j] for j in g if maj[j]])
        for k in ('J','lI'):bands(label+' '+k,mean(k,g))
    gaps=[bands('words - '+tag+' J',diff('J',g)) for tag,g in [('syntax',s),('cross',c)]]
    iw=bands('words I',mean('lI',w));ig=bands('words - syntax I',diff('lI',s))
    print('Power diagnostic only, fixed list. Bootstrap majority counts',collections.Counter((h['J'][1:,w]>.5).sum(1).tolist()),'control maximum J',float(se['J'][s].max()),'crossed maximum',float(se['J'][c].max()))
    print('Matched wins J',int((se['J'][w]>se['J'][s]).sum()),'I',int((se['lI'][w]>se['lI'][s]).sum()))
    nmaj=int(maj[w].sum());good=[edges[j] for j in w if maj[j]];nobs=int(se['observed'][w].sum());hits=int(se['observed'][w][maj[w]].sum())
    print('majority types',good,'observed',hits,nobs,hits/nobs)
    check('support floors before votes',m>=10 and se['fn'][0]>=15 and se['fn'][w+s].min()>=15,'case',int(se['fn'][0]),'minimum primary',int(se['fn'][w+s].min()))
    votes=(joint[1]>.5, nmaj>=math.ceil(m/3) and all(b[0]>=.15 and b[1]>0 for b in gaps),iw[0]>=.25 and ig[0]>=.15 and min(iw[1],ig[1])>0 and int(pos[w].sum())>m/2)
    check('registered calls',votes==(True,False,True) and 'VERDICT D148 PARTIALLY SUPPORTED 2/3: case=PASS panel=MISS interaction=PASS' in orig, votes,'PARTIALLY SUPPORTED',f'{sum(votes)}/3')
    # Map all values, in order of appearance, to computed strings and targeted source rows.
    items={};nm=lambda k:int(se[k][0]);uk=lambda k:float(se[k][0]);prop=lambda v:f'{v:.2%}';fx=lambda k:f'{uk(k):.4f}';sg=lambda k:f'{uk(k):+.4f}';frac=lambda arr,g:f'{int(arr[g].sum())}/{len(g)}'
    def pctci(x):return [f'{100*float(v):.2f}' for v in interval(x)[1:]]
    def deci(x):return [f'{float(v):.4f}' for v in interval(x)[1:]]
    case1=prop(uk('rs'));case2=prop(uk('ws'));a1=frac(maj,w);a2=frac(maj,s);num=f'{sum(votes)}/{len(votes)}';dd=edges.index('女兒');d1=prop(se['rs'][dd]);d2=prop(se['ws'][dd]);tag='148'
    def item(ln,refs,*nums):items[ln]=(refs,list(map(str,nums)))
    item(2,[1],1);item(3,[1],tag);item(4,[1],2026,12,27);item(5,[1],20261227,tag);item(7,[1],tag)
    item(11,[349,380,324],case1,case2,a1,num);item(15,[1,8],97,0)
    item(17,[376,350,349,389],f'{nm("rn"):,}',prop(uk('rp')),prop(uk('rq')),fx('re'),fx('rk'),case1,*pctci(h['rs'][:,0]))
    item(18,[376,350,349,390],f'{nm("wn"):,}',prop(uk('wap')),prop(uk('waq')),nm('an'),fx('we'),fx('wk'),case2,*pctci(h['ws'][:,0]))
    item(24,[9,58,348,59],4000,f'{len(a)*128:,}',80,'0.85','95%',f'{rep:,}',len(a))
    item(26,[377,381,398,268],prop(mean('J',w)[0]),prop(mean('J',s)[0]),f'{100*gaps[0][0]:.2f}',*pctci(diff('J',s)),f"{mean('J',c)[0]:.6f}")
    item(27,[227,384,380,407],frac(rmaj,w),a2,math.ceil(m/3),f'{hits:,}/{nobs:,}',prop(hits/nobs))
    item(28,[16,300,19,402,406,404,333],f'{factor:.4f}',len(tight),m,2,f"{100*(mean('J',tw)[0]-mean('J',ts)[0]):.2f}",prop(se['J'][-1]),prop(mean('J',[w[j] for j in strictset])[0]),prop(mean('J',[s[j] for j in strictset])[0]),len(strictset))
    item(32,[376],nm('fn'))
    for ln,k in enumerate(['p00','p10','p01','p11'],36):item(ln,[350],f'{uk(k):.4%}')
    item(41,[351,392],sg('lIn'),sg('lOut'),sg('lBoth'),sg('lI'),*deci(h['lI'][:,0]),sg('zero'))
    iwstr=f'{iw[0]:+.4f}';isstr=f"{mean('lI',s)[0]:+.4f}"
    item(43,[379,383,399,226,242,403],iwstr,isstr,f'{ig[0]:.4f}',*deci(diff('lI',s)),frac(pos,w),frac(pos,s),f"{mean('lI',tw)[0]-mean('lI',ts)[0]:.4f}")
    item(45,[57,61,9],97,'6/6','3/3');item(49,[367,369],d1,d2,f"{se['lI'][dd]:+.4f}")
    check('other-side count and matches',frac(rmaj,w)==frac(wmaj,w) and ', '.join(good[:-1]) in (src/'brief.md').read_text() and ','.join(good) in lines(228))
    number=r'\d+(?:,\d{3})*(?:\.\d+)?';pattern=re.compile(r'\+?'+number+'(?:/'+number+r')?%?')
    def audit(filename,ledger):
        text=(src/filename).read_text();fresh={i:pattern.findall(l) for i,l in enumerate(text.splitlines(),1) if pattern.search(l)}
        assert fresh.keys()==ledger.keys(),(fresh.keys(),ledger.keys())
        for ln,tokens in fresh.items():
            refs,calc=ledger[ln];print(filename,ln,'=> worker output.txt',','.join(map(str,refs)),'|',' '.join(tokens))
            assert tokens==calc,(filename,ln,tokens,calc)
            assert all(v in lines(*refs) for v in tokens),[v for v in tokens if v not in lines(*refs)]
        check(filename+' ordered numeric values and focused receipts',True,'tokens',sum(map(len,fresh.values())))
    audit('brief.md',items)
    audit('index_line.txt',{1:([1,324,349,380,384,351,379,383],[tag,num,case1,case2,a1,a2,sg('lI'),iwstr,isstr])})
    audit('followups.json',{4:([1,226,242],[tag,str(int(pos[w].sum())),str(int(pos[s].sum()))]),8:([1,367],[tag,d1,d2])})
    brief=(src/'brief.md').read_text();follow=json.loads((src/'followups.json').read_text());index=(src/'index_line.txt').read_text()
    check('required structure',brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]') and re.findall(r'^## (.*)$',brief,re.M)==['Verified','What it means','Open questions'] and len(index.splitlines())==1 and len(follow)<=2 and all(set(v)=={'title','goal'} for v in follow))
    check('worker gates',all('PASS' in ln for ln in ll if ln.startswith('GATE ')) and 'BLOCKED' not in orig,'gates',sum(ln.startswith('GATE ') for ln in ll))
    check('weights unchanged',sha(wt)==expected,sha(wt))
    print('AUDIT COMPLETE')

if __name__=='__main__':
    assert 'REPLAY COMPLETE' in Path('output.txt').read_text()
    with open('output.txt','a',buffering=1) as f,contextlib.redirect_stdout(f):
        try:analysis()
        except Exception:traceback.print_exc(file=f);raise
