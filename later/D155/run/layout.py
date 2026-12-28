"""Post hoc layout diagnostic and raw string checks. No new samples."""
import sys
sys.dont_write_bytecode=True
import csv,re
from lab import torch,init,end,log,Path,sha,N,T,ARMS,FIRST,boot,RNG,show

def han(char): return '\u4e00'<=char<='\u9fff'

def check_one(poem,row):
    # At every scored 。 only characters through t, including the full stop,
    # count toward its depth. Last emitted character doesn't have a readout.
    first=poem.find('~',1)
    if first<0: first=T+1
    nums={f'surv{t}':int(first>t) for t in (20,40,60,80)}
    nums.update(firstLength=first-1,firstHan=sum(map(han,poem[1:first])),marks=poem.count('~')-1,
                LF=poem.count('\n'),dotLF=poem.count('。\n'),hasDD=int('。。' in poem),hasLL=int('\n\n' in poem),
                marksNotDot=poem[1:].count('~')-poem.count('。~'),period=poem[:-1].count('。'))
    # Consecutive full-stop outcomes, not consecutive tokens. Use just a binary
    # string of successes/failures within each stanza (last unscored 。 excluded).
    outcome=''.join(('1' if poem[j+1]=='\n' else '0') if c=='。' else '0' if c=='~' else '' for j,c in enumerate(poem[:-1]))
    nums['longest']=max(map(len,outcome.split('0')))
    for k in [2,3,4]:nums['run'+str(k)]=int('1'*k in outcome)
    late=[j for j,c in enumerate(poem[:-1]) if j-poem.rfind('~',0,j+1)>=41]
    dots=[j for j in late if poem[j]=='。']
    nums.update(E=len(dots),L=len(late),hasE=int(bool(dots)),Efirst=sum(j<first for j in dots),lateLF=sum(poem[j+1]=='\n' for j in dots))
    nums['otherEvent']=int(first<=40 and poem[first-1]!='。')
    for k,v in nums.items(): assert float(row[k])==v,(k,v,row[k])
    double=sum(poem[j-1]=='。' for j in dots)
    substantive=sum(any(han(c) for c in poem[1+max(poem.rfind('。',0,j),poem.rfind('~',0,j)):j]) for j in dots)
    afterHan=int(first<=40 and han(poem[first-1]))
    assert substantive+double<=len(dots)
    return [len(dots),double,len(dots)-double,substantive,afterHan,nums['otherEvent']-afterHan],len(nums)

def main():
    txt=Path('output.txt').read_text()
    assert 'ANALYSIS COMPLETE' in txt and all(k+' sha256 '+sha(k) in txt for k in ('draws.pt','per_seed.tsv'))
    m=init('4 | layout, explicitly POST HOC, frozen ledger only')
    book=torch.load('draws.pt',map_location='cpu',weights_only=True)
    rows=[]; checked=0
    with open('per_seed.tsv',encoding='utf8') as f:
        tsv=csv.DictReader(f,delimiter='\t')
        for a,arm in enumerate(ARMS):
            for j,toks in enumerate(book['ids'][a].tolist()):
                r=next(tsv); assert r['arm']==arm and int(r['seed'])==FIRST+j
                vals,k=check_one(m.decode(toks),r); rows.append(vals); checked+=k
        assert next(tsv,None) is None
    log('direct string arithmetic vs per_seed.tsv',checked,'checks passed on',len(rows),'poems')
    arr=torch.tensor(rows,dtype=torch.float64).view(4,N,-1)
    d=boot(N,RNG)@arr/N
    for col,name in enumerate(['E original','late 。 immediately after 。','E excluding adjacent second or later 。','E requiring Han since 。 or ~','first ~ by 40 after Han','first ~ by 40 after neither Han nor 。']):
        z=d[:,:,col]
        log(name,*(a+' '+show(v) for a,v in zip(ARMS,z)))
        for j in (1,2):
            log(' ',name,ARMS[j]+'-S',show(z[j]-z[0]),'retained above O',show((z[j]-z[3])/(z[0]-z[3])) if col in (0,2,3) else 'n/a')
    log('post hoc fraction late 。 immediately after 。',*(a+' '+show(z) for a,z in zip(ARMS,d[:,:,1]/d[:,:,0])))
    log('reference precision | S P D O | % of all poems. Absolute query 41 to 79 versus depth 41 to 79. Survival through 40 and E primary, not layout filters.')
    with open('per_seed.tsv',encoding='utf8') as f:
        reader=list(csv.DictReader(f,delimiter='\t'))
        for key in ('surv40','surv80','hasE','run3','hasDD','hasLL','otherEvent'):
            x=torch.tensor([float(r[key]) for r in reader]).view(4,N)
            log(key,*(f'{a} {int(v.sum())}/{N} {100*v.mean():.2f}%' for a,v in zip(ARMS,x)))
    log('PREREG: P after 。 only; D everywhere. softmax(position.2). majority 0.50, budget retention threshold 0.80. Depth 41–79, t=0..79. pre/post unchanged.')
    end(); log('LAYOUT COMPLETE')
if __name__=='__main__': main()
