"""Run after replay.py, via campaign dpy. All imports from this verifier, no sibling script execution."""
import sys
sys.dont_write_bytecode=True
from contextlib import redirect_stdout
from io import StringIO
import re
import torch
from source_audit import work,old,new,read,file,weight,wt,seals,fresh
from statistics_audit import compare,validate_examples,explore,power,top_mark_sensitivity

def number_ledger(report,independent):
    # Map each claim-bearing line to its relevant subset of original reread output, not the whole file.
    where={
      'brief.md':{
        2:[1],4:[1],8:[1,34,51,64,81],10:[2,23],12:[1,25,27,30],
        16:[30,31,32,34,35],17:[47,48,49,51,52],19:[49,51,59,60],
        20:[64,65,67,73],21:[75,76,80,81,82],22:[52],
        24:[96,99,100,103,104,115,116,119,120,131,147],
        26:[159,160,162,164,167],30:[83,84],32:[87,91],36:[24]},
      'index_line.txt':{1:[1,34,47,48,49,51,52,64,80,81,157,160]}}
    lines=report.splitlines(); total=0
    print('\nNumeric provenance: reread file:line => reread output.txt lines; all have separate verifier receipts above.')
    for fname,refs in where.items():
        doc=read(new/fname); count=0; used=set()
        assert 'REPLICATED' in doc and 'VERDICT REPLICATED' in independent
        for j,line in enumerate(doc.splitlines(),1):
            tokens=re.findall(r'\d+/\d+|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?%?',line)
            if not tokens: continue
            sub='\n'.join(lines[t-1] for t in refs[j])
            for val in tokens:
                assert val in sub,(fname,j,val,sub)
                assert val in independent,(fname,j,val,'no independent receipt')
            print(f'  {fname}:{j} => {refs[j]} |',*tokens)
            count+=len(tokens); used.add(j)
        assert set(refs)==used
        for quote in re.findall('“([^”]+)”',doc):
            assert quote in report and quote in independent
        if fname=='brief.md':
            assert doc.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# ')
            assert re.findall('^## (.*)$',doc,re.M)==['Verified','What it means','Open questions']
        else: assert len(doc.splitlines())==1
        print(' ',fname,'numeric tokens',count,'SHA256',file(new/fname)); total+=count
    print(f'{total}/{total} numeric tokens including run and method identifiers located; quoted passages exact.')

def main():
    torch.set_num_threads(1); assert torch.get_num_threads()==1
    body=StringIO()
    with redirect_stdout(body):
        print('D34-reread-v 2026-12-25 independent filing audit of',new.name,'from',old.name)
        print('D34 L0H0; D24 rubric; P3. 95% Wilson z=1.959964 and 10000 paired bootstrap draws, seed 0, D34 order, zero-based endpoints 250 and 9749.')
        report=seals()
        data=fresh()
        rows={s:sorted((p for p in data if p.sheet==s),key=lambda p:p.oldid) for s in [1,2]}
        kappa,vals=compare(rows[1],1,report)
        compare(rows[2],2,report)
        validate_examples(rows[1],report)
        explore(rows[1],report)
        power(rows[1],vals,kappa)
        top_mark_sensitivity(rows[1])
        number_ledger(report,body.getvalue())
        assert file(weight)==wt and read(new/'output.txt')==report
        print('Weights after audit',file(weight),'unchanged')
        print('Computational audit PASS. No change to preregistered thresholds. Reading judgments are archived observations, not re-created judgments.')
    dest=work/'output.txt'; dest.write_text(body.getvalue(),encoding='utf-8')
    print(body.getvalue(),end='')

if __name__=='__main__': main()
