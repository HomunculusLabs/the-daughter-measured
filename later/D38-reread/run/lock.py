"""Pre-unblind transcription checker. Never touches the key."""
import sys
sys.dont_write_bytecode=True
from blind import Path,sha,save,anchor,json,re

def judgments(done=True):
    got={}
    paths=[]
    errors=[]
    for c in 'SP':
        page={int(i):t for i,t in (s.split(' ',1) for s in Path(c+'.txt').read_text().splitlines())}
        scores={}
        for p in sorted(Path().glob(c+'*.marks')):
            paths.append(str(p))
            for row in p.read_text().splitlines():
                if not row.strip(): continue
                start,*a=row.split()
                for i,e in enumerate(a,int(start)):
                    hit=re.fullmatch(r'(2|[01][srh])(.+)',e)
                    if i not in page or i in scores or not hit or hit[2]!=anchor(page[i]):
                        errors.append((str(p),i,e,anchor(page.get(i,''))))
                    else:
                        scores[i]=e[0:1]+'-' if e[0]=='2' else e[:2]
        missing=sorted(set(page)-set(scores))
        print(c,'transcribed',len(scores),'of',len(page),'next missing',missing[:10])
        if done: assert not missing or errors
        got.update({f'{c}{i}':v for i,v in scores.items()})
    if errors: print('Transcription errors (file,id,entry,expected text check):',errors)
    assert not errors
    return got,paths

def freeze():
    setup=json.loads(Path('setup.json').read_text())
    assert all(sha(p)==h for p,h in setup['local'].items())
    done='seal' in sys.argv
    got,paths=judgments(done)
    if done:
        allp=sorted([*paths,*setup['local'],'setup.json','lock.py'])
        save('marks-locked.sha256',''.join(sha(p)+'  '+p+'\n' for p in allp))
        print('LOCKED',len(got),'rows | manifest sha256',sha('marks-locked.sha256'))

if __name__=='__main__': freeze()
