"""Auditing lexical fit independently of Daughter; read-only system dictionary."""
import sys
sys.dont_write_bytecode=True
import csv
from pathlib import Path
import json
from datetime import datetime
from design import sha, NOUN, ALL

dic=Path('/usr/share/opencc/jieba_dict/jieba.dict.utf8')
assert sha(dic)=='6f7d4350e8861ef4139b2e3a6fad05430c19ae71f4b8378190edecac8aae2e6a'
assert sha('locked.json')=='c71ffcd5785c2da663b2ef51648e3ceaeea7b7bf0f6c350b8943b5fab2cb97b0'
print('D150 supplemental POS screen (post-fluency, pre-Daughter)',datetime.now().astimezone().isoformat())
print('SHA',dic,sha(dic),'SUPPLEMENT.md',sha('SUPPLEMENT.md'))
accepted=json.loads(Path('locked.json').read_text())['accepted']
with open('fluency.tsv') as fp:
    forms={r['predicate']:r['simple_intact'][-3:-1] for r in csv.DictReader(fp,delimiter='\t') if r['frame']=='D'}
assert set(forms)==set(ALL+NOUN)
lookup=set(forms.values()) | {v[0] for v in forms.values()}
d={}
with dic.open() as fp:
    for line in fp:
        fields=line.strip().split()
        if len(fields)==3 and fields[0] in lookup:
            d.setdefault(fields[0],set()).add(fields[2])
exact=[]; initial=[]
with open('lexical.tsv','w') as fp:
    w=csv.writer(fp,delimiter='\t',lineterminator='\n')
    w.writerow('item simplified tag initial_tag exact_verb initial_verb'.split())
    for item in ALL+NOUN:
        simple=forms[item]
        tags,initialtags=[sorted(d.get(key,{'-'})) for key in (simple,simple[0])]
        yes=any(t.startswith('v') for t in tags); weak=any(t.startswith('v') for t in initialtags)
        if yes: exact.append(item)
        if weak: initial.append(item)
        w.writerow([item,simple,','.join(tags),','.join(initialtags),int(yes),int(weak)])
for b,items in [('accepted',sum(accepted.values(),[])),('noun',NOUN)]:
    print('Jieba',b,'exact verbal POS',f'{len(set(items)&set(exact))}/{len(items)}',
          'either exact or verbal initial',f'{len(set(items)&set(exact+initial))}/{len(items)}',
          'full tags:',*(f'{i}:{"/".join(sorted(d.get(forms[i],{"-"})))}' for i in items))
print('SHA lexical.tsv',sha('lexical.tsv'),'lexcheck.py',sha('lexcheck.py'))
