"""D160: secondary arithmetic and delivery checks. Run via dpy validate.py [delivery].
Recompute the principal estimates from the flat ledger, not the estimator functions.
"""
import sys
sys.dont_write_bytecode=True
import csv,hashlib,re,json,gzip,math,statistics,collections
from pathlib import Path

def read(f):return Path(f).read_text(encoding='utf8')
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def verify():
    output=read('output.txt')
    assert output.endswith('D160 analysis complete.\n')
    for f in ['draw.json','grade.lock','released.json','guess.lock']:
        assert sha(f) in output
        for k,t in json.loads(read(f))['files'].items():assert sha(k)==t,(f,k)
    for f in ['analyze.py','estimates.py','PREREG.md','ledger.tsv']:assert sha(f) in output
    rows=list(csv.DictReader(read('ledger.tsv').splitlines(),delimiter='\t'));assert len(rows)==1600
    assigned=collections.defaultdict(dict);dirs={role:read(role+'.order').splitlines() for role in ('grade','guess')}
    answers={};books={}
    for role in dirs:
        for j,name in enumerate(dirs[role],1):
            for b in (1,2):
                for line in read(f'{name}/answers{b}.txt').splitlines():
                    i,a,*_rest=line.split();answers[role,j,int(i)]=a
                for line in read(f'{name}/book{b}.txt').splitlines():
                    i,p=line.split();books[role,j,int(i)]=p
    assert len(answers)==len(books)==3200
    for r in rows:
        s=int(r['seed']);c=r['arm'][0].upper()+r['display'];assert c not in assigned[s];assigned[s][c]=r
        for role in dirs:
            key=(role,int(r[role+'_reader']),int(r[role+'_id']))
            assert answers.pop(key)==r[role] and books.pop(key)==r['visible']
    assert not answers and not books and len(assigned)==400
    for k,d in assigned.items():
        assert set(d)=={'SU','SP','FU','FP'}
        for a in ['grade','guess']:
            assert {r[a+'_reader'] for r in d.values()}==set('1234') and len({r[a+'_q'] for r in d.values()})==1
    sources=Path('../20261225-xmas-D68');cue=set('妹姊貓幸髮頭老白戲兮妳她女姐');sign=set('~。！？，⏎␣')
    old={int(z['seed']) for z in csv.DictReader(read(sources/'sheet-key.tsv').splitlines(),delimiter='\t')}
    for p in ('20261225-burn-D68-reread.cut1','20261225-burn-D68-reread','20261227-burn-D117'):
        old.update(r['seed'] for r in json.loads(read('../'+p+'/key.json'))['rows'])
    h=collections.Counter();seen=0;box_tally=collections.Counter()
    with gzip.open(sources/'stock-poems.jsonl.gz','rt') as file1,gzip.open(sources/'fork-poems.jsonl.gz','rt') as file2:
        for z,t in zip(file1,file2,strict=True):
            x,y=json.loads(z),json.loads(t);k=x['seed'];assert k==y['seed']
            if k in old or x['text'][1:41]==y['text'][1:41]:continue
            texts=[item['text'].translate(str.maketrans({'\n':'⏎',' ':'␣'})) for item in (x,y)]
            slots={i for text in texts for i,v in enumerate(text) if v in cue};hit=False
            for a,poem in zip('SF',texts):
                uu=''.join('□' if i in slots else ch for i,ch in enumerate(poem));pp=''.join(ch if ch in sign else uu[i] for i,ch in enumerate(poem))
                hit|=uu!=pp
                for display,q in [('U',uu),('P',pp)]:
                    box_tally[display]+=(('□' in q)==(a=='F'))
                    if k in assigned:
                        r=assigned[k][a+display];assert q==r['visible'];assert int(r[r['arm']+'_change'])==int(uu!=pp)
            h[int(hit)]+=1
            if k in assigned:
                seen+=1;assert {r['H'] for r in assigned[k].values()}=={str(int(hit))}
    assert seen==400 and h.total()==5702
    for c in 'UP':assert f'{box_tally[c]}/{2*h.total()}' in output
    print('PASS full cohort and both masks, 4 cells/seed, responses, witnesses bound to books via ID, lock hashes and box-rule accuracy.')
    def check(metric,known,scope):
        groups=collections.defaultdict(int);kind='grade' if metric=='read' else 'guess'
        for row in rows:
            if known and int(row[row['arm']+'_change'])==0:v=0
            elif kind=='grade':v=int(row['grade']=='2')*(-1 if row['arm']=='stock' else 1)
            else:v=.5*int(row['guess']==row['arm'][0].upper())
            groups[int(row['H']),int(row[kind+'_q'])]+=v*(1 if row['display']=='P' else -1)
        assert len(groups)==100
        centers=[];variances=[]
        for j in [0,1]:
            w=h[j]/h.total() if scope=='frame' else int(scope==f'H{j}')
            v=[w*t/4 for (a,b),t in groups.items() if a==j];n=len(v);assert n==50
            center=sum(v)/n;centers.append(center);variances.append(sum((x-center)**2 for x in v)/(n*(n-1)))
        v=sum(centers);err=1.96*math.sqrt(sum(variances))
        receipt=f'{100*v:+.2f} [{100*(v-err):+.2f}, {100*(v+err):+.2f}]'
        print(kind,scope,('efficient' if known else 'ordinary'),receipt)
        assert receipt in output,receipt
    for s in ['frame','H1','H0']:
        for t in ['read','arm']:
            check(t,False,s)
            if s!='H0':check(t,True,s)
    print('PASS primary, ordinary, placebo, arm checks from ledger. Weight checks:')
    for w in ('daughter-eim1/weights/daughter-eim1','daughter-furnished'):
        digest=sha('~/Projects/'+w+'/model.safetensors');assert digest in output;print(w,digest)
    if 'delivery' in sys.argv:
        b=read('brief.md');i=read('index_line.txt');assert len(i.strip().splitlines())==1
        assert b.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ') and all('\n## '+s+'\n' in b for s in ['Verified','What it means','Open questions'])
        nums=sorted(set(re.findall(r'[+-]?\d+(?:\.\d+)?',b+i)))
        missing=[z for z in nums if z not in output]
        print('Numeric tokens',len(nums),'missing',missing);assert not missing
        print('PASS required files and sections, single-line index and numbers')
        for f in ('PREREG.md','analyze.py','output.txt','brief.md','index_line.txt'):print(f,sha(f))
if __name__=='__main__':verify()
