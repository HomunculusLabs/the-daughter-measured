"""Local consistency and literal receipt checks (campaign dpy checks.py). No model load."""
from pathlib import Path
import csv,re,hashlib,json,math
from statistics import mean
from collections import defaultdict,Counter

def read(name):return Path(name).read_text(encoding='utf8')
def rows(name):
    with open(name,encoding='utf8') as f:yield from csv.DictReader(f,delimiter='\t')
def sha(name):return hashlib.sha256(Path(name).read_bytes()).hexdigest()

def check():
    log=read('output.txt');assert 'REGISTERED direct' in log and 'GATES PASS supplement' in log and 'Traceback' not in log
    for p in ['analyze.py','PREREG.md','frames.tsv','cells.tsv','benchmarks.tsv','SUPPLEMENT.md','native.py','native.tsv','poem.txt','~/Projects/daughter-eim1/weights/daughter-eim1/model.safetensors']:
        assert sha(p) in log,p
    assert hashlib.sha256(Path('PREREG.md').read_bytes().split(b'\n## Run notes')[0]).hexdigest() in log
    frames=defaultdict(list);spont=set();groups=defaultdict(dict)
    for r in rows('frames.tsv'):
        h=json.loads(r['history_json']);assert len(h)==int(r['subject_index']) and h[0]=='~'
        assert abs(sum(float(r[x]) for x in ['role','rest','sound','own'])-float(r['V']))<1e-7
        assert abs((float(r['recipientF'])+float(r['recipientS']))/2-float(r['V']))<1e-7
        assert abs(float(r['roleLast'])+float(r['noRole'])-float(r['V']))<1e-7
        seed=r['seed'];src,b,c=r['source'],r['bridge'],r['cue'];frames[src,b,c].append(r)
        if src=='native':
            assert seed not in spont and r['original'] in '我你妳吾汝君' and r['actual'];spont.add(seed)
        else:
            assert r['original']=='-' and r['actual']==''
            assert groups[src].setdefault(seed,h)==h
        if src=='clean':assert not set('我你妳吾汝君').intersection(h)
    assert len(groups['planted'])==256 and all(len(groups[k])==64 for k in ('modern','old','clean'))
    cells=defaultdict(list)
    for r in rows('cells.tsv'):
        F,S=r['F/S'];sec,f=r['s/f'].split('/')
        assert F in '我吾' and S in '你妳汝君' and f in '我吾' and sec in '你妳汝君' and len({F,S,f,sec})==4
        reg=lambda x:x in '我你妳'
        assert (r['strict']=='1')==(reg(F)==reg(S) and reg(f)==reg(sec))
        assert abs(sum(float(r[x]) for x in ['role','rest','sound','own'])-float(r['V']))<1e-7
        cells[r['source'],r['bridge'],r['cue']].append(r)
    for (src,b,cc),q in cells.items():
        assert len({(r['F/S'],r['s/f']) for r in q})==len(q)==24
        strict=[r for r in q if int(r['strict'])];assert len(strict)==8
        for met in ('H','V','role','own','rest','sound','mass'):
            want=mean(mean(float(r[met]) for r in frames[src,b,c]) for c in cc)
            assert abs(mean(float(r[met]) for r in strict)-want)<1e-7
            if cc=='愛疼給':
                text=log.split('PANEL '+src+' bridge '+b+' '+cc+' ')[1].split('MATRIX')[0]
                val=float(re.search('^'+met+r'\s+([+\-0-9.]+) ',text,re.M)[1]);assert abs(val-want)<.0000051
    n=0
    for r in rows('native.tsv'):
        assert r['seed'] not in spont and r['cue'] in '愛疼給';spont.add(r['seed']);n+=1
    sh=defaultdict(list)
    for r in rows('benchmarks.tsv'):
        src,b,cc,k=(r[x] for x in ('source','bridge','cue','family'));sh[src,b,cc,k].append(r)
    for (src,b,cc,k),q in sh.items():
        assert len({r['panel'] for r in q})==len(q)==39
        met='V' if k=='NPvalue' else 'H'
        expected=mean(mean(float(r[met]) for r in frames[src,b,c][:48]) for c in cc)
        assert all(abs(expected-float(r['real']))<1e-7 for r in q)
        beaten=sum(abs(float(r['control']))<abs(expected) for r in q)
        text=log.split('SHAM '+src+' '+b+' '+cc+' '+k+' ')[1].splitlines()[0]
        assert f'beaten {beaten}/39' in text
    print('Integrity/algebra/selection support OK:',sum(map(len,frames.values())),'page-suffix rows,',len(cells),'crossing tables,',len(sh),'control series,',n,'additional native recipients; model/protocol/file hashes match.')
    for p in ['brief.md','index_line.txt']:
        content=read(p);tokens=re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?',content)
        absent=sorted({v for v in tokens if v not in log})
        assert not absent,(p,absent)
        if p.startswith('brief'):
            assert content.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D131')
            assert all(('\n## '+title+'\n') in content for title in ('Verified','What it means','Open questions'))
        else:assert len(content.splitlines())==1
        print(p,len(tokens),'numeric tokens, all found literally; format OK')
    if Path('followups.json').exists():
        x=json.loads(read('followups.json'));assert len(x)<=2 and all(set(o)=={'title','goal'} for o in x)
    print('PASS')

if __name__=='__main__':check()
