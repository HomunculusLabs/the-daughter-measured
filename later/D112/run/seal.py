"""Validate alignment and responses without summaries; seal raw answer files before analysis."""
import sys
sys.dont_write_bytecode=True
import json, re, hashlib
from collections import defaultdict
from pathlib import Path
from sheets import sheets,plan,dirs,sha

# Only clerical alignments if needed; no implicit edits or guessed results.
fix={}

def read(t, panel):
    d=Path(dirs[t]);answers={};manifest=[]; errors=[]
    for f,s in sheets(panel,t): assert (d/f).read_text()==s,f
    groups=defaultdict(list)
    for q in plan(panel,t):groups[q['page']].append(q)
    for p,qs in sorted(groups.items()):
        path=d/f'answers{p}.txt';manifest.append(f'{sha(path)}  {path}')
        lines=[z.strip() for z in path.read_text().splitlines() if z.strip()]
        if len(lines)!=len(qs):errors.append((path,len(lines),len(qs)))
        for line,q in zip(lines,qs):
            s=q['serial'];ix=q['idx'];fields=line.split()
            if len(fields)!=3:errors.append((path,s,'columns'));continue
            serial,al,code=fields
            if serial!=s:errors.append((path,s,'serial',serial))
            if al!=q['align'] and (t,s,al,q['align']) not in fix:errors.append((path,s,'alignment',al,q['align']))
            if t=='r' and not re.fullmatch('[NPAO]{'+str(len(q['align']))+'}',code):errors.append((path,s,'role syntax'))
            if t=='o' and code not in q['menu']:errors.append((path,s,'label'))
            if t=='s' and code not in ('0','1','2'):errors.append((path,s,'grade'))
            assert ix not in answers
            answers[ix]=(q,code)
    if errors:raise ValueError(errors)
    assert len(answers)==len(panel)
    return answers,manifest

def chain(panel,t,mode):
    a,manifest=read(t,panel)
    path=Path(dirs[t]+'.lock');s='\n'.join(manifest)+'\n'
    if mode=='lock' and not path.exists():path.write_text(s)
    assert s==path.read_text()
    return a

def main():
    panel=json.loads(Path('panel.json').read_text());assert sha('panel.json') in Path('prep.txt').read_text()
    for t in sys.argv[1:] or 'ros':
        a=chain(panel,t,'lock');print(dirs[t],'validated',len(a),'raw answer manifest SHA256',sha(dirs[t]+'.lock'))
if __name__=='__main__':main()
