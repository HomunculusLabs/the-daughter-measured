"""Independent raw-ballot and inference audit. Requires replay.txt from dpy replay.py.
Run via dpy from D108-v. No worker code imported or executed, no child sessions.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json,csv,io,re,random,math,statistics,hashlib,itertools,datetime as dt
from collections import Counter,defaultdict
from fractions import Fraction
from contextlib import redirect_stdout
here=Path.cwd(); assert here.name=='20261227-burn-D108-v' and __debug__
D=here.with_name('20261227-burn-D108')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(f): return (D/f).read_text()
def load(f): return json.loads(read(f))
def mtime(f): return (D/f).stat().st_mtime_ns
def tick(t): return dt.datetime.fromisoformat(t).timestamp()
rawout=read('output.txt'); source=rawout.splitlines()
def check(*tokens):
    found=[idx+1 for idx,s in enumerate(source) if all(str(t) in s for t in tokens)]
    assert found, tokens
    return found[0]

SEEDS=list(range(810812001,810812121)); books=['S0','S1','P0','P1']; cells=['SU','PU','SC','PC']
key=load('key.json'); jobs=key['schedule']; txt=load('texts.json'); meta=load('manifest.json'); seal=load('seal.json')
texts={t:(int(s),a) for s,arms in txt.items() for a,t in arms.items()}
assert set(texts.values())==set(itertools.product(SEEDS,['ON','OFF'])) and len(texts)==240

def provenance():
    print('D108-v independent verification. Source directory',D.name,'unmodified.')
    print('Verifier PREREG sha256',sha('PREREG.md')); assert sha('PREREG.md')=='9b6d05c886b8dca626a488bba1bb9660248c0844863d530a9d939a8728615f9d'
    print('Original artifacts SHA256:')
    for f in ['PREREG.md','manifest.json','key.json','texts.json','poem.txt','readers.sh','analyze.py','ledger.tsv','seal.json','output.txt','brief.md','index_line.txt','followups.json']:
        h=sha(D/f); print(f,h)
        if f not in ['output.txt','brief.md','index_line.txt','followups.json']:check(h)
    assert sha(D/'PREREG.md')=='7d119f6b8dab1f4b185f6478af9ab93c6f0176f9b06b0eada89eac210a77492c'
    assert sha(D/'output.txt')=='c0b4bfd4c5b1aa2abc929e694e4c611cb5991bb3da8b6ef77f34878f44540769'
    assert sha(D/'manifest.json')==seal['manifest']
    names=read('order.txt').splitlines(); assert names==[a for a,b,c in jobs]==seal['launched']==seal['returned']
    assert set(n for n,b,c in jobs)==set(p.name for p in D.glob('r*') if p.is_dir()) and len(set(names))==len(names)==8
    inp={'PREREG.md','prepare.py','texts.json','key.json','order.txt','poem.txt'}|{f'{n}/{f}' for n in names for f in ('BRIEF.md','poems.txt')}
    rec={'readers.sh'}|{f'{n}/votes.txt' for n in names}|{f'dispatch/{n}.{ext}' for n in names for ext in ['start','end','log','sha256']}
    assert inp==set(meta['inputs']) and rec==set(seal['files'])
    assert set(p.name for p in (D/'dispatch').iterdir())=={Path(f).name for f in rec if f.startswith('dispatch/')}
    for files in (meta['inputs'],seal['files']):
        for f,digest in files.items(): assert not (D/f).is_symlink() and sha(D/f)==digest,f
    assert (mtime('PREREG.md')<mtime('prepare.py')<tick(meta['start'])*1e9<=max(map(mtime,inp))<=mtime('manifest.json'))
    assert max(map(mtime,rec))<mtime('seal.json')<mtime('ledger.tsv')<=mtime('output.txt')<mtime('brief.md')
    assert int(mtime('manifest.json')/1e9)==tick(meta['locked']) and int(mtime('seal.json')/1e9)==tick(seal['at'])
    command='agent-cli chat --oneshot --ignore-user-config -t file -m gpt-6.3-astra --provider openai-codex --reasoning high --in "$folder" -q "Read BRIEF.md and carry it out completely." < /dev/null'
    assert command in read('readers.sh')
    sessions=set(); times=[]
    for n,b,c in jobs:
        assert re.fullmatch('r[0-9a-f]{10}',n)
        assert {p.name for p in (D/n).iterdir()}=={'BRIEF.md','poems.txt','votes.txt'}
        f='dispatch/'+n; log=read(f+'.log'); sid=re.findall('^Session: (.+)$',log,re.M)
        assert len(sid)==1 and sid[0] not in sessions and 'session_id: '+sid[0] in log and 'votes.txt' in log
        sessions.add(sid[0]); a=read(f+'.start').strip(); z,code=read(f+'.end').split(); assert code=='0';check(n,b,c,a,z,code)
        assert tick(meta['locked'])<tick(a)<tick(z)<tick(seal['at'])
        assert mtime('manifest.json')<mtime(f+'.start')<mtime(n+'/votes.txt')<=mtime(f+'.end')<=mtime(f+'.sha256')
        times.append((mtime(f+'.start'),mtime(f+'.end')))
        assert read(f+'.sha256').split()==[sha(D/n/'votes.txt'),str(D/n/'votes.txt')]
    concurrency=max(sum(x<=a<y for x,y in times) for a,_ in times); assert concurrency<=2
    print('Input chain',len(inp),'sealed dispatch/ballot files',len(rec),'matched; PREREG before generation, freeze',meta['locked'],'seal',seal['at'],'before ledger/output.')
    print('As recorded:',len(sessions),'unique one-shots; max concurrent',concurrency,'all exit 0. File chronology supports seals but cannot prove access history, actual routing or private deliberation.')
    print('Ancillary NOTES.md is dated during dispatch, after',sum(mtime(n+'/votes.txt')<mtime('NOTES.md') for n in names),'ballots existed; observer access unverified. Winner-grade diagnostic descriptive, not a registered decision.')
    # Replay the private shuffle without using worker functions.
    r=random.Random(key['nonce']); perm=SEEDS.copy(); r.shuffle(perm)
    assert len(key['strata'])==len(perm)
    for i,s in enumerate(perm):
        assert key['strata'][str(s)]==f'{i//60}{(i%4)//2}{i%2}'
    for b in books:
        seq=perm[:] if b[0]=='S' else perm[int(b[1])*60:60+int(b[1])*60]
        r.shuffle(seq); assert seq==[s for s,_ in key['books'][b]]
    order=books.copy();r.shuffle(order)
    for i,b in enumerate(order):
        by='CU' if r.getrandbits(1) else 'UC'
        for j,c in enumerate(by): assert jobs[2*i+j]==[f'r{r.getrandbits(40):010x}',b,c]
    print('Nonce reproduces all book orders, eight block labels, four assignment coins and launch order:',[(b,c) for _,b,c in jobs])
    print('Scope: Astra only; Opus and fixed-display engine differences OPEN. No author votes in ledger.')

# Recover marks, choice and conditions from each sheet, vote file and prompt.
# Use key only to test the resulting seed/side assignment, not to infer an arm.
marks={}; choices={}; sideA={}; membership=defaultdict(set); strata={}; session_for={}; offwin=Counter()
def ballots():
    prompts={}; sheets={}; rows=[]; flags=Counter(); cue_counts=Counter()
    for n,book,label in jobs:
        prompt=read(n+'/BRIEF.md'); cal='C' if 'Scored examples' in prompt else 'U'
        display='P' if 'The sheet has 60 pairs.' in prompt else 'S'; cell=display+cal
        assert label==cal and display==book[0]
        # Do not mistake the stock instructions “cuts off” and “on the absolute scale” for arm labels.
        screen=prompt.replace('where the counter cuts off.', '').replace('on the absolute scale', '')
        assert not re.search(r'\b(ON|OFF|D24|D108|pointer|Astra|Opus|intervention|calibrat\w*|historical|rate[s]?)\b',screen,re.I)
        assert ('Up to THREE odd lines' in prompt)==(label=='C')
        assert prompts.setdefault(cell,prompt)==prompt
        data=read(n+'/poems.txt'); assert sheets.setdefault(book,data)==data
        lines=data.splitlines(); replies=read(n+'/votes.txt').splitlines(); paired=(display=='P'); step=2 if paired else 1
        assert len(lines)==len(replies)*step==120
        count=Counter(); seen=set(); firsthit=last=firstpick=offpicks=0
        for j,v in enumerate(replies):
            ID=f'{j+1:03d}'; vote=v.split(' ')
            assert vote[0]==ID and len(vote)==(6 if paired else 3)
            tags='AB' if paired else '-'; poems=[]; arms=[]; seeds=set()
            for side in range(step):
                ln=lines[step*j+side]; prefix=ID+(' '+tags[side] if paired else '')+'  '
                assert ln.startswith(prefix); t=ln[len(prefix):]; seed,which=texts[t]
                assert t[0]=='~' and len(t)==81
                poems.append(t); arms.append(which); seeds.add(seed)
            assert len(seeds)==1 and seed not in seen and len(set(arms))==step; seen.add(seed)
            assert [seed,arms]==key['books'][book][j]
            count[arms[0]]+=1
            if paired:
                assert vote[3] in ['A','B']; ix=tags.index(vote[3]); win=arms[ix]; firstpick+=ix==0
                assert (cal,seed) not in choices; choices[cal,seed]=win
                offpicks+=(win=='OFF'); assert sideA.setdefault(seed,arms[0])==arms[0]
                assert vote[ix+1]>=vote[2-ix]
            else: win='-'
            for pos,arm in enumerate(arms):
                word=vote[-step+pos]; val=int(vote[pos+1]); assert val in [0,1,2]
                assert re.fullmatch(r'[\u3400-\u9fff]{2,6}',word) and word in poems[pos]
                cue_counts[cell]+=1
                k=(seed,arm); assert (cell,k) not in marks
                marks[cell,k]=val; session_for[cell,k]=book; membership[book].add(k)
                if val==2:
                    if j*step<60: firsthit+=1
                    else: last+=1
                rows.append([n,book,cal,j+1,tags[pos],seed,arm,val,win,word,1,1])
        assert count['ON']==count['OFF']==len(replies)//2
        assert len(seen)==len(replies)
        offwin[book,cal]=offpicks
        receipt=check(n,book,cal,'unique parsed 120/120',f'2s {firsthit+last}/120 ({(firsthit+last)/120:.2%})',f'early/late 2s {firsthit}/{last}','exact cues 120/120; format 120/120; row flags 0, orderOK=True; missing/ambiguous []')
        if paired:
            assert f'OFF chosen {offpicks}/60 ({offpicks/60:.2%}) chose A {firstpick}/60 ({firstpick/60:.2%}) against higher grade 0' in source[receipt]
        print(f'{n}: {book} {cal}, {len(seen)} seeds, first OFF {count["OFF"]}, top {firsthit+last}/120 ({firsthit} early, {last} late)',f'OFF chosen {offpicks}/60, A chosen {firstpick}/60' if paired else '')
    assert len(set(sheets.values()))==4 and len(set(prompts.values()))==4
    bases=[]; additions=[]
    for d in 'SP':
        u=prompts[d+'U']; c=prompts[d+'C']; common,ending=u.split('\nThe sheet has ')
        assert c.startswith(common) and c.endswith('\nThe sheet has '+ending); bases.append(common)
        additions.append(c[len(common):-len('\nThe sheet has '+ending)])
    assert bases[0]==bases[1] and additions[0]==additions[1]
    extra=additions[0]; h=hashlib.sha256(extra.encode()).hexdigest(); check(h)
    assert re.findall('^([012])   ~',extra,re.M)==['2','2','1','0']
    print('Base rubric equal, no intervention or prior results in reader briefs. Same 4 examples AND allowance of up to 3 odd lines, plus explicit counting/caps/override; package sha256',h)
    print('The two components always co-occur: effects of examples alone and threshold alone are not identified.')
    assert len(choices)==240 and len(marks)==len(rows)==960 and all(cue_counts[q]==240 for q in cells)
    for k in texts.values():
        for d in 'SP': assert session_for[d+'U',k]==session_for[d+'C',k]
    for s in SEEDS:
        p=session_for['PU',(s,'ON')]; assert session_for['PU',(s,'OFF')]==p
        su=session_for['SU',(s,'ON')]; assert su!=session_for['SU',(s,'OFF')]
        strata[s]=p[1]+str(int(sideA[s]=='OFF'))+su[1]
        assert strata[s]==key['strata'][str(s)]
    assert len(set(strata.values()))==8 and set(Counter(strata.values()).values())=={15}
    b=io.StringIO(); table=csv.writer(b,delimiter='\t',lineterminator='\n')
    table.writerow('session book calibration id side seed arm grade picked_arm cue verbatim form'.split());table.writerows(rows)
    assert b.getvalue().encode()==(D/'ledger.tsv').read_bytes()
    save_same('ledger.tsv',b.getvalue().encode())
    print('Ledger byte for byte from raw ballots, body to text join:',len(rows),'of 960 grades,',len(choices),'choices, exact cues',sum(cue_counts.values()),'of 960, contradictions 0.')
    print('8 sessions; 4 matched books; 2 sessions per cell. No singleton twins. S sheets each 60 ON / 60 OFF; P sheets 30 OFF A / 30 OFF B. Strata:',dict(sorted(Counter(strata.values()).items())))


def masks_and_rates():
    def n(t):return len({t[j:j+2] for j in range(len(t)-1)})
    ds={int(i):n(t['OFF'])-n(t['ON']) for i,t in txt.items()}
    assert [f'{s} {ds[s]}' for s in SEEDS]==source[-120:]
    good=sum(i>0 for i in ds.values()); ties=list(ds.values()).count(0)
    m=f'OFF more {good}/120 ({good/120:.2%}), tied {ties}/120, ON more {120-good-ties}/120. Random tie break expected {(good+ties/2)/120:.2%}.'
    check(m); print('Mask, mechanical:',m)
    for c in cells:
        twos=sum(marks[c,k]==2 for k in texts.values()); s=f'All grade 2 {twos}/240 ({twos/240:.2%})'
        row=check('Cell '+c,s); print(c,s)
        for j,a in enumerate(('OFF','ON')):
            vec=[marks[c,(i,a)] for i in SEEDS]; h=[vec.count(x) for x in [0,1,2]]
            result=f'{a} {h} grade 2 {h[2]}/120 ({h[2]/120:.2%})'
            assert source[row+j]==result; print(c,result)
        diff=[marks[c,(i,'OFF')]-marks[c,(i,'ON')] for i in SEEDS]
        r=f'OFF higher/equal/lower {sum(x>0 for x in diff)} {diff.count(0)} {sum(x<0 for x in diff)} among {len(diff)}'
        assert source[row+2]==r; print(c,r)
    for x,y in [('SU','PU'),('SC','PC'),('SU','SC'),('PU','PC')]:
        top=lambda cell:{k for k in texts.values() if marks[cell,k]==2}
        a,b=top(x),top(y); msg=f'{x} -> {y}: both top {len(a&b)}, lost {len(a-b)}, gained {len(b-a)}, neither {240-len(a|b)}; discordant {len(a^b)}/240 ({len(a^b)/240:.2%})'
        print(msg);check(msg)


def direct():
    # Wilson endpoints by inverting the score test, with the specified z.
    def wilson(x):
        z=1.96; t=x/120; a=120+z*z; b=-(2*x+z*z); c=120*t*t
        return tuple((-b+k*math.sqrt(max(0,b*b-4*a*c)))/(2*a) for k in (-1,1))
    wins={}; success=[]
    for c in 'UC':
        ws={s for s in SEEDS if choices[c,s]=='OFF'}; wins[c]=ws; k=len(ws); lo,hi=wilson(k)
        sides=[offwin[b,c] for b in ['P0','P1']]; assert sum(sides)==k
        s=f'{c} OFF {k}/120 ({k/120:.2%}) [{lo:.2%}, {hi:.2%}]; sessions {sides[0]}/60, {sides[1]}/60'
        line=check(s);print('Wilson 95%:',s)
        success.append(lo>.5 and min(sides)>30)
        for j,a in enumerate(['OFF','ON']):
            n=sum(sideA[i]==a for i in ws); msg=f'OFF at {"AB"[j]} {n}/60 ({n/60:.2%})'
            assert msg in source[line+j];print(c,msg)
        ties={s for s in SEEDS if marks['P'+c,(s,'OFF')]==marks['P'+c,(s,'ON')]}
        nt=len(ties); win_ties=len(ties&ws); best=sum(marks['P'+c,(s,choices[c,s])]==2 for s in SEEDS)
        msg=f'{c} paired grades tied {nt}/120 ({nt/120:.2%}) OFF picks among ties {win_ties}/{nt} ({win_ties/nt:.2%}) winners with grade 2 {best}/120 ({best/120:.2%})'
        check(msg);print('Descriptive',msg)
    u,v=wins.values(); same=120-len(u^v); h=[[len(u&v),len(u-v)],[len(v-u),120-len(u|v)]]
    msg=f'Same choice U/C {same}/120 ({same/120:.2%}) U rows C columns OFF then ON {h}';print(msg);check(msg)
    pe=(len(u)*len(v)+(120-len(u))*(120-len(v)))/120**2
    check(f'margins-only expectation {pe:.2%}, kappa {(same/120-pe)/(1-pe):.4f}')
    assert all(success);check('Registered preference: SURVIVES'); print('Registered preference SURVIVES')
    cut=next(x for x in range(121) if wilson(x)[0]>.50); check(f'Combined cutoff {cut}/120'); print('Wilson cutoff',cut,'+ each book >30/60')
    for p in [Fraction(1,2),Fraction(5,8)]:
        def mass(n,k):return math.comb(n,k)*p**k*(1-p)**(n-k)
        wil=sum(mass(120,k) for k in range(cut,121)); joint=sum(mass(60,i)*sum(mass(60,j) for j in range(max(31,cut-i),61)) for i in range(31,61))
        s=f'p={float(p):.3f} one-arm Wilson pass {float(wil):.5f}; with book constraint {float(joint):.5f}; BOTH arms pass if independent {float(joint**2):.5f}'
        check(s); print(s,'(not actual joint power: same seeds)')
    for d in [87/240,.10]:
        for n in [120,240]:
            err=math.sqrt(sum(p*(1-p) for p in [.05,.05+d])/n)
            power=sum(.5*math.erfc((1.96+i*d/err)/math.sqrt(2)) for i in [1,-1])
            s=f'n={n}, delta {d*100:.2f} pp SE {err*100:.2f} pp approx power {power:.5f}';check(s);print('Independent rates only:',s)


def bootstrap():
    # Each seed contributes integer numerators measured in units of 1/480.
    # Recover strata from visible book membership and positions, not saved key.
    labels=cells+['H[U]','H[C]','H change','absolute attenuation','calibration S','calibration P','calibration mean']+[c+' OFF-ON' for c in cells]+['pick U','pick C','pick change']
    def vector(s):
        up=[int(marks[c,(s,'OFF')]==2) for c in cells]; down=[int(marks[c,(s,'ON')]==2) for c in cells]
        a,b,c,d=[2*(i+j) for i,j in zip(up,down)]; u,v=[4*int(choices[q,s]=='OFF') for q in 'UC']
        return [a,b,c,d,b-a,d-c,d-b-(c-a),0,c-a,d-b,(c+d-a-b)//2]+[4*(i-j) for i,j in zip(up,down)]+[u,v,v-u]
    def agg(rows):
        total=[sum(r) for r in zip(*rows)]; total[7]=abs(total[4])-abs(total[5]);return total
    panel=[vector(s) for s in SEEDS]; center=agg(panel)
    blocks=[[i for i,s in enumerate(SEEDS) if strata[s]==q] for q in sorted(set(strata.values()))]
    rand=random.Random(10827).random; bound=[block for block in blocks for _ in range(len(block))]
    samples=[agg(panel[group[int(rand()*15)]] for group in bound) for _ in range(20000)]
    ci={}
    for name,obs,vals in zip(labels,center,zip(*samples),strict=True):
        quant=statistics.quantiles(vals,n=40,method='inclusive')
        x,l,h=[100*z/480 for z in (obs,quant[0],quant[-1])]
        ci[name]=(x,l,h); msg=f'{x:+.2f} [{l:+.2f}, {h:+.2f}]'
        assert any(line.strip().split('   ')[0]==name and line.endswith(msg) for line in source),(name,msg)
        print(name,msg)
    return ci


def books_checks(ci):
    def top(b,c,keep):return sum(marks[b[0]+c,k]==2 for k in keep)
    def num(b,c):return top(b,c,membership[b])
    cases=defaultdict(list)
    for p,q in itertools.product(['P0','P1'],['S0','S1']):
        common=membership[p]&membership[q]; assert len(common)==60
        for mode in ['full','overlap']:
            a,b=(membership[p],membership[q]) if mode=='full' else (common,common)
            assert len(a)==len(b)==(120 if mode=='full' else 60)
            u,v=[100*(top(p,c,a)-top(q,c,b))/len(a) for c in 'UC']; delta=v-u
            for k,value in zip(('U','C','change'),(u,v,delta)):cases[mode,k].append(value)
            line=f'{p} vs {q} {mode} H[U]={u:+.2f}, H[C]={v:+.2f}, change={delta:+.2f} pp'
            print(line);check(line)
    for (m,c),xs in cases.items():
        line=f'{m} {c} range [{min(xs):+.2f}, {max(xs):+.2f}] pp';print(line);check(line)
    for b in books:
        diff=num(b,'C')-num(b,'U'); assert diff>0
        msg=f'{b} paired calibration lift {diff:+d}/120 = {diff*100/120:+.2f} pp';print(msg);check(msg)
    # All calendar-slot relabellings, recomputing pooled grade contrasts.
    vals=[]
    for mask in range(16):
        sums=Counter()
        for i,b in enumerate(books):
            for j,c in enumerate('UC'):
                sums[b[0]+c]+=num(b,'UC'[j^((mask>>i)&1)])
        ds=sums['SC']-sums['SU']; dp=sums['PC']-sums['PU']; vals.append((dp+ds,dp-ds))
    for label,denom,v in zip(['calibration mean','H change'],[480,240],zip(*vals)):
        assert math.isclose(v[0]*100/denom,ci[label][0]); n=sum(abs(x)>=abs(v[0]) for x in v)
        line=f'{label} numerators {sorted(v)} over {denom}; p={n}/16 = {n/16:.4f}'; print(line);check(line)
    print('Minimum two-sided p',2/len(vals),'under 4 random coins; 5% test cannot reject. Sharp package-null test; not a test against all equal interaction effects.')
    x,l,h=ci['H[U]']; y,ll,hh=ci['H[C]']
    assert not ((min(cases['full','U'])>0 and l>0) or (max(cases['full','U'])<0 and h<0))
    assert abs(x)<10 and ci['absolute attenuation'][2]<0 and ll>-10 and hh<10 and max(map(abs,cases['full','C']))<10
    assert ci['calibration S'][0]>0 and ci['calibration P'][0]>0
    check('UNRESOLVED','±10 pp','NO LARGE OBSERVED RAW GAP TO CLOSE'); check('Calibration directional rise (all books): True')
    print('Astra: raw presentation UNRESOLVED; |raw gap| below 10 points, no practical closure claim. Directional rise in all books; pairing gap widened here. Generalization and Opus comparison OPEN.')


def receipt_map():
    # Include repeated tokens. Link each line to measured results, not unrelated string matches.
    links={1:[],2:[1],3:[],4:[1],8:[12,13,87,88,124,125,135],10:[7,10,11],12:[127,128,131,134,142,143],13:[60,65,70,76],15:[60,82],17:[60,65,87],18:[71,76,88],20:[89,91,92,124,73,78,72,77],21:[10,29,93,113,117,118,119,120,121,122,123],23:[5,6,7,10,11,12,34,56,57,145],27:[15,16,17,18],29:[61,62,66,67],31:[32,129,130,132,133]}
    assert re.findall('^## .+$',read('brief.md'),re.M)==['## Verified','## What it means','## Open questions']
    assert read('brief.md').startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---') and len(read('index_line.txt').splitlines())==1
    fo=load('followups.json'); assert len(fo)==1 and set(fo[0])=={'goal','title'}
    count=0
    for f in ['brief.md','index_line.txt','followups.json']:
        for n,s in enumerate(read(f).splitlines(),1):
            # “grade-0” contains the scale label 0, not a signed estimate -0.
            tokens=re.findall(r'D\d+|[+-]?\d+(?:\.\d+)?(?:/\d+|%)?',s.replace('grade-0','grade 0'))
            if not tokens: continue
            if f=='brief.md': rows=links[n]
            elif f=='index_line.txt': rows=[1,13,60,87,88,124,128,131,134,135]
            else: rows=[1,60,61,66]
            body=' '.join(source[i-1] for i in rows); absent=[t for t in tokens if t not in body];assert not absent,(f,n,absent)
            print(f'{f}:{n} -> D108/output.txt:{",".join(map(str,rows))} |',*tokens);count+=len(tokens)
    print('Original numeric tokens mapped, including repeated tokens and IDs:',count,'absent 0.')
    print('Follow-up: 1 proposal; its OFF broken/top baseline numbers match. The current paired task bundles comparison with choice. Index headline reproduces.')


def save_same(f,body):
    assert body==(D/f).read_bytes()
    dest=here/f
    if not dest.exists(): dest.write_bytes(body)
    assert dest.read_bytes()==body

def filing(receipts):
    print('Filing checks: the correction is wording only. Ledger rebuilt; no edits to measurements, controls, date poem or optional follow-up.')
    for f in ['poem.txt','followups.json']: save_same(f,(D/f).read_bytes())
    for f in ['ledger.tsv','poem.txt','followups.json']:
        assert sha(f)==sha(D/f);print(f,'verbatim',sha(f))
    assert re.findall('^## .+$',Path('brief.md').read_text(),re.M)==['## Verified','## What it means','## Open questions','## Verification']
    assert len(Path('corrected_index_line.txt').read_text().splitlines())==1
    for f in ['brief.md','corrected_index_line.txt','followups.json']:
        data=Path(f).read_text()
        tokens=re.findall(r'D\d+|[+-]?\d+(?:\.\d+)?(?:/\d+|%)?',data.replace('grade-0','grade 0'))
        for text in [rawout,receipts]:
            missing=[x for x in tokens if x not in text]; assert not missing,(f,missing)
        print(f,'all',len(tokens),'numeric tokens present in both outputs before this check, sha256',sha(f))
    print('Verifier implementation notes: initial arm-label check matched the ordinary English phrases “cuts off” and “on the absolute scale”. Exempted just those in the prompt screen. Read “grade-0” as the zero category rather than a negative value in the follow-up. No design deviations.')
    print('FIX: package versus ingredient, interval scope and descriptive status. Use brief.md and corrected_index_line.txt in D108-v. No registered result changed.')

def run():
    provenance()
    log=Path('replay.txt').read_text(); assert log.endswith('Model and archive checks PASS\n');print(log)
    ballots(); masks_and_rates();direct()
    print('20,000 joined-seed bootstrap draws within 8 strata, RNG 10827; 95% conditional seed intervals, not session CIs. Reproduced:')
    ci=bootstrap();books_checks(ci);receipt_map()
    w=Path('~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors'); digest=sha(w); assert digest==meta['weights_start']
    print('Final model hash',digest,'unchanged. Numerical and artifact verification PASS.')

if __name__=='__main__':
    buf=io.StringIO()
    try:
        with redirect_stdout(buf):
            run()
            filing(buf.getvalue())
    except Exception:
        print(buf.getvalue()[-1200:]); raise
    out=buf.getvalue();Path('output.txt').write_text(out);print(out,end='')
