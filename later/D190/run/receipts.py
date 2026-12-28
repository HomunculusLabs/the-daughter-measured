"""D190: format, literal-number, and table transcription checks. No model."""
from pathlib import Path
import csv, hashlib, json, re
import xml.etree.ElementTree as ET
p=Path
out=p('output.txt').read_text(); brief=p('brief.md').read_text()
assert brief.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D190')
assert re.findall(r'^## (.+)$',brief,re.M)==['Verified','What it means','Open questions']
assert len(p('index_line.txt').read_text().splitlines())==1
assert len(json.loads(p('followups.json').read_text()))<=2
assert 'PASS all hashes unchanged' in out and 'PARTIALLY SUPPORTED 3/4' in out and 'All saved natural selections and exact matched pairs checked PASS' in out
assert re.search(r'PASS D123 controlled Q k 3 G -0.42139 cut \+0.26605',out)
for file in ['brief.md','index_line.txt','followups.json']:
    text=p(file).read_text();tokens=re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:%|/\d+)?',text)
    missing=[s for s in tokens if s not in out]
    print(file,len(tokens),'number occurrences; missing',missing);assert not missing
for file in ['PREREG.md','analyze.py','summarize.py']:
    assert hashlib.sha256(p(file).read_bytes()).hexdigest() in out
with open('gaps.tsv') as f: table=list(csv.DictReader(f,delimiter='\t'))
assert len(table)==9*9*9
D={(r['P']+r['Q'],int(r['k']),r['edit']):r for r in table}
rows=re.findall(r'^\| ([。？！]{2}) \| (.*)$',brief,re.M);assert len(rows)==14
for pair,s in rows[:9]:
    a,b=[D[pair,k,'live'] for k in (3,16)]
    target=[a['R_newline'],a['R_stanza'],b['R_newline'],b['R_stanza'],a['G'],b['G'],D[pair,3,'cut']['G'],D[pair,16,'cut']['G']]
    assert re.findall(r'[+-]\d+\.\d+',s)==target,pair
for pair,s in rows[9:]:
    expect=[]
    for edit in ['live','K','U','KU']:
        z=re.search(f'^ERROR grid {pair} to 。。 {edit} E \\+([0-9.]+)',out,re.M);expect.append(z[1])
    assert re.findall(r'\d+\.\d+',s)==expect,pair
assert len(ET.parse('clock.svg').findall('.//{*}circle'))==81
print('PASS formats, hashes, all literal numbers, endpoint and error tables, plot XML. No adjudication.')
