"""D38-reread: trace each digit in context, including metadata; no text used to estimate outcomes here."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import re,json,hashlib,statistics
from collections import Counter
from contextlib import redirect_stdout
R=Path('../20261225-burn-D38-reread')
old=Path('../20261224-wave4-D38')
nums=re.compile(r'[+\-]?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?%?')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def audit():
    evidence=(R/'output.txt').read_text().splitlines(); doc=(R/'brief.md').read_text().splitlines(); idx=(R/'index_line.txt').read_text().splitlines()
    assert doc[:3]==['---','tags: [daughter-eim1, brief, runner-astra]','---'] and doc[3].startswith('# ')
    assert [x for x in doc if x.startswith('## ')]==['## Verified','## What it means','## Open questions'] and len(idx)==1
    print('Expected deliverables:',[(name,sha(R/name)) for name in ['PREREG.md','brief.md','index_line.txt','output.txt','analyze.py']])
    refs={2:[1],4:[1],8:[273,1],10:[26,30,27,1,10,32],12:[2,4,30],16:[59,61],17:[121,123],18:[201,203],19:[1,47,49],21:[5,4,58,60,64,203,65,207,63,125],23:[85,86,87,88,89],25:[68],26:[84],27:[130],28:[146],29:[210],30:[220],32:[2],34:[152,136,160],35:[90,74,98,271],36:[90,152],38:[93,155,1,156,227,217],40:[233,236,5,241,239,168,243,244],46:[114,109,88,195,152,190,136],48:[289,279],50:[104,184,34,3]}
    for label,lines,targets in [('brief.md',doc,refs),('index_line.txt',idx,{1:[1,273,30,121,59,152,90,239]})]:
        seen=0
        for i,line in enumerate(lines,1):
            values=nums.findall(line)
            if not values:continue
            seen+=len(values);subset=[evidence[t-1] for t in targets[i]]
            for v in values:
                assert any(v in t for t in subset),(label,i,v)
            print(label,i,'->',','.join(map(str,targets[i])),':',' '.join(values))
        print(label,'numeric occurrences',seen,'missing 0')
    # Test order of table entries as well as their literal presence, including sign where one is stated.
    for i,ln in zip(range(25,31),(68,84,130,146,210,220)):
        vals=nums.findall(doc[i-1]); assert 'good counts '+' / '.join(vals[1:])+' of '+vals[0] in evidence[ln-1]
    for i,ln in zip([16,17,18,19],[59,121,201,47]):
        x=doc[i-1].split('|'); val=x[3].strip().replace('[','[+').replace(', ',', +'); assert 'linear kappa +'+val in evidence[ln-1]
        assert 'exact '+x[2].strip() in evidence[ln-1]; assert 'Opus good '+x[4].strip() in evidence[ln+1] and 'Astra good '+x[5].strip() in evidence[ln+1]
    for i,seq in {34:[152,136,160],35:[90,74,98],36:[90,152],38:[93,155,156,227,217],40:[241]}.items():
        triples=re.findall(r'[+-]\d+\.\d+ \[[+-]\d+\.\d+, [+-]\d+\.\d+\]',doc[i-1]);assert len(triples)==len(seq)
        for txt,line in zip(triples,seq):assert txt in evidence[line-1],(txt,line)
    assert ['84/120','98/240','61/120','53/240','60/120','53/240','93/165','63/335','28/60','44/177']==re.findall(r'\d+/\d+',doc[39])
    assert re.findall(r'[+-]\d+\.\d+',doc[45])==[nums.findall(evidence[line-1].split('slope ')[1] if 'slope ' in evidence[line-1] else evidence[line-1])[0] if line not in [152,136] else nums.findall(evidence[line-1])[0] for line in [114,109,195,152,190,136]]
    rows=json.loads(Path('fresh_rows.json').read_text());print('Raw rows and context audit',len(rows))
    for identifier in ['S646','S21']:
        r=rows[identifier]; assert r['text'] in doc[47] and identifier in doc[47]; assert any(x.startswith(identifier+' ') and x.endswith(r['text']) for x in evidence)
    for name in ['why0','why1']:
        none=[r['id'] for r in rows.values() if r['q']==1 and min(r['arms'])<3 and r[name]=='r'];assert not none;print('Stuck flags below 0.75 incl. controls',name,len(none))
    for ident in ['S179','S619','S711']:
        row=rows[ident]; check=re.sub('[。，？！ ⏎~]','',row['text'])[:2]; tok=str(row['astra'])+row['why1']+check
        assert tok in (R/'audit.md').read_text();print('Pre-lock anchor logged and matched after correction',ident,tok)
    controls=[r for r in rows.values() if r['d24'] is not None]; print('D24 controls split',Counter(r['arms'][0]/4 for r in controls))
    assert list(sorted(Counter(r['arms'][0] for r in controls).values()))==[15,15]
    orig=old/'PREREG-as-registered.md';assert (old/'PREREG.md').read_bytes().startswith(orig.read_bytes())
    assert len(json.loads((R/'followups.json').read_text()))<=2
    print('Signed CI order, agreement columns, dial columns, selector counts, accounting, two verbatim examples, source-file format PASS')
    print('Independent checks complete. No reported numerical discrepancy.')
if __name__=='__main__':
    with Path('fresh_citations.txt').open('w') as f,redirect_stdout(f):audit()
    print(Path('fresh_citations.txt').read_text())
