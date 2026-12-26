"""Pre-production D71 freeze inputs and one-time family scale calibration."""
import sys
sys.dont_write_bytecode=True
from core import *
from decimal import Decimal as D, ROUND_HALF_UP

def census_tables(m):
    old={x['character']:x for x in tsv(D36)}; rows=tsv(D66); v=m.vocab
    require(len(v)==len(rows)==384 and len(old)==376 and v[:2]==['~','＊'],'vocab')
    actual=[round(float(b.exp()*57714/384))-1 for b in m.W['bias'][0]]
    require(sum(actual)==N and actual[:2]==[K,1864],'bias')
    fixed={}; scale={}
    for i,(c,x) in enumerate(zip(v,rows)):
        require(int(x['place'])==i+1 and show(c)==x['sign'] and int(x['read'])==actual[i],'D66 alignment '+show(c))
        if c in old: require(int(old[c]['training_count'])==actual[i],'D36 alignment')
        if i<2: fixed[i]=actual[i]
        elif x['class'] not in ['in line','WIDE']: fixed[i]=int(D(x['expected']).to_integral_value(rounding=ROUND_HALF_UP))
        else: scale[i]=D(x['expected'])
    k=D(N-sum(fixed.values()))/sum(scale.values()); tor={i:k*t for i,t in scale.items()}
    counts=fixed|{i:int(t) for i,t in tor.items()}
    for i in sorted(tor,key=lambda j:(int(tor[j])-tor[j],j))[:N-sum(counts.values())]: counts[i]+=1
    t={c:counts[i] for i,c in enumerate(v)}; r=dict(zip(v,actual))
    require(len(fixed)==46 and sum(t.values())==sum(r.values())==N,'classes and counts')
    pins=dict(zip('妹姊貓幸髮頭老酒滴',[49,58,18,9,47,51,46,20,9]))
    require(all(t[c]==n for c,n in pins.items()),'D69 pins')
    for path,targets in [('census_targets.tsv',t),('twin_targets.tsv',r)]:
        tab=[]
        for i,(x,c) in enumerate(zip(rows,v)):
            lo,hi=band(c,targets[c]); source='stock.bias' if targets is r else 'fixed.frame' if i==0 else 'imputed.read' if i==1 else 'D66.round' if i in fixed else 'D66.Hamilton'
            tab.append(dict(id=i,unicode=f'{ord(c):04X}',sign=show(c),target=targets[c],low=lo,high=hi,source=source,read=r[c],D36_place=old.get(c,{}).get('place_suggests',''),D66_expected=x['expected'],low90=x['exp_low90'],high90=x['exp_high90'],classification=x['class'],tags=x['tag_rows']))
        table(path,tab)
        print(path,len(tab),'sum',sum(targets.values()),'bytes',sum(len(c.encode())*z for c,z in targets.items()),'pins', {show(c):targets[c] for c in '~＊妹姊貓幸髮頭老酒滴白唱妳她。\n ，？！'})
    print('D36 read agrees',len(old),'D66 read = stock',len(rows),'flagged pinned',len(fixed)-2,'backbone multiplier',k)
    save('vocab.json',v)
    names='發花 梭坡 乜斜 一七 姑蘇 懷來 灰堆 言前 人辰 江陽 中東 遙條 由求'.split()
    ix=[0,1,2,3,3,3,4,5,6,7,7,8,8,9,10,10,10,11,12]
    desc=m.W['descriptors'][96:115]; rhyme={c:names[ix[int(desc[:,i].argmax())]] for i,c in enumerate(v) if han(c)}
    require(len(rhyme)==376 and len(set(rhyme.values()))==13,'rhyme rows'); save('rhyme.json',rhyme)
    return rhyme

def anchors():
    lines=D58.read_text().splitlines(); a={}
    for i,s in enumerate(lines):
        if re.match(r'^Z\d\d ',s): a[s[:3]]=lines[i+1].strip().replace(' / ','\n')
    require(len(a)==33,'D58 excerpts')
    key=''; plus=defaultdict(list)
    for s in CLAUSES.read_text().splitlines():
        if s.startswith('@ '): key=s.split()[1]
        elif key and not s.startswith('#'): plus[key].append(s.split(' | ')[0].rstrip('/'))
    for z,parts in plus.items(): a['D66:'+z]='\n'.join(parts)
    a['uncertain-holdout']='願為我開'; save('ref/anchors.json',a)
    return {('Z%02d'%i):a['Z%02d'%i] for i in [1,2,3,4,5,6,7,9,12,15,17]}

def calibrate(m,rhyme):
    literary=anchors(); data={k:han(v) for k,v in literary.items()}
    print('family reference D58 excerpts; raw Han, no Morse, short excerpts contribute only to bundles')
    for key,s in data.items(): print(key,len(s),'D2/TTR',shares(s))
    letters=''.join(data[k] for k in ['Z02','Z03','Z04','Z05','Z12','Z15'])
    print('six prose notes chars',len(letters),'D2, TTR',shares(letters))
    cross=[]
    for key in [None]+list(data):
        texts=[s for k,s in data.items() if k!=key]; d2,tt=matched(texts,SEED,2048)
        pairs,ttrs=zip(*(shares(s) for s in texts if len(s)>=20))
        row=dict(omit=key or 'none',N=sum(map(len,texts)),bundle_D2=statistics.mean(d2),bundle_ttr=statistics.mean(tt),lo=q(tt,.025),hi=q(tt,.975),passage_D2=statistics.mean(pairs),passage_TTR=statistics.mean(ttrs),rhyme=rhyme_counts([x for k,x in literary.items() if k!=key],rhyme))
        cross.append(row); print('LOO',norm(row))
    save('leave_one_out.json',cross)
    pairs,ttrs=zip(*(shares(s) for s in data.values() if len(s)>=20))
    own=[]; seen=0
    for s in stock():
        seen+=1
        if len(own)<4096:
            for part in s.split('~')[1:-1]:
                if 12<=len(part)+1<=80 and len(own)<4096: own.append(part+'~')
    require(seen==40000 and len(own)==4096,'stock calibration sample')
    vals=nll(m,own); bounds=[q(vals,.025),q(vals,.975)]; print('stock bank',seen,'own passages',len(vals),'NLL',bounds,'PPL',list(map(math.exp,bounds)))
    a=obj('ref/classical.json'); print('classical docs incl anthology overlap',a['documents'],'source files',len(a['url_sha256_n']))
    require(a['documents']>70000,'coverage')
    rules=dict(label=LABEL,protocol_sha256=PSHA,seed=SEED,high_min=100,high_pct=10,mid_pct=20,rare_below=20,rare_abs=1,zero_exact=True,N=N,N_pct=2,K=K,unknown_target=1864,unknown_local_max=.15,min_length=12,max_length=80,D2_at_230=[.70,.80],bundle_draws=256,TTR_at_230=[min(x['lo'] for x in cross),max(x['hi'] for x in cross)],passage_D2=[min(pairs),max(pairs)],passage_TTR=[min(ttrs),max(ttrs)],passage_min_han=20,trigram_jaccard_max=.5,rhyme_max=.2,anchor_block=6,classical_block=7,stock_block=11,mean_NLL=bounds,blind_n=10,blind_D24=2,engines_min=3,engine_max=.50,dream_overlap_max=.2,min_admitted_pool=4*K,repairs_max=2,commission_size=600)
    save('thresholds.json',rules); print('RULES',norm(rules))

def main():
    require(not Path('MANIFEST.sha256').exists(),'sealed'); require(sha(PROTOCOL)==PSHA,'protocol file')
    print('D71-tooling 2026-12-25 D69 §3.1 §3.2 §3.4 §3.5; synthetic counterfactual; no candidate writing or training')
    print('protocol file',sha(PROTOCOL)); raw=PROTOCOL.read_bytes().split(b'## MANIFEST (computed')[0]
    print('literal preappend with blank',digest(raw),'one final LF',digest(raw.rstrip()+b'\n'),'internal claim',PROTOCOL.read_text().splitlines()[53].split()[0])
    refs=[D36,D66,D58,REPORT,CLAUSES,BANK,PROTOCOL,PROTOCOL.parent/'proposals/BRIEF.md',W,WD/'config.json',MODEL/'daughter.py',RUNS.parent/'tools/common.py',JIEBA,Path('/usr/sbin/opencc')]
    for s in PROTOCOL.read_text().splitlines()[54:]:
        h,name=s.split(); p=PROTOCOL.parent/'proposals'/name; require(sha(p)==h,'D69 reference hash '+name); refs.append(p)
    print('D69 listed proposal, review and salvage hashes verified',len(PROTOCOL.read_text().splitlines()[54:]))
    print('weight start',sha(W)); save('inputs.json',{str(p):sha(p) for p in refs}); m=reader(); calibrate(m,census_tables(m)); print('weight end',sha(W))
if __name__=='__main__': main()
