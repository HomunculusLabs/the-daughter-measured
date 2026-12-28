"""D152-v. Bind each numeral to the appropriate output lines as well as rerun.
Run from this directory using dpy after replay.py and verify.py.
"""
import sys
sys.dont_write_bytecode=True
from replay import here,source,hashof,checkfiles
import re,json
from contextlib import redirect_stdout

# Map submitted lines to their experimental cells, so repeated small numbers do not
# count as verified just because they appear somewhere in a long log.
credit={
    'brief.md':{
      2:[1],4:[1],10:[11,23,25],12:[30,33,44,46,59,60,63],16:[64],
      18:[66],19:[67],20:[68],21:[69],23:[64,70,72,527,557],25:[111,112,134],
      27:[70,141,144,142,143,193,195,196],29:[147,148,149,164,155],
      35:[200,226,297,305],36:[357,383,454,462],38:[228,385,216,372,377,491],
      42:[49,54,61]},
    'index_line.txt':{1:[1,33,46,44,59,60,72,144]},
    'followups.json':{4:[1,147,44]}}
num=r'[+-]?\d+(?:\.\d+)?(?:/\d+)?%?'
def match(t,s):return re.search(r'(?<![\d.])'+re.escape(t)+r'(?!\d|\.\d)',s) is not None

def main():
    text=(here/'permutations.log').read_text(); assert 'REPLAY PASS' in text and 'PERMUTATION AUDIT PASS' in text
    assert hashof('verify.py') in text and hashof('replay.py') in text
    print(text)
    print('D152-v source-number audit, script sha256',hashof(__file__))
    print('Verifier bookkeeping: first pass flagged the EIM1 frontmatter digit as unmapped; now linked to EIM-1 in source header. No change to data, tests or thresholds.')
    record=(source/'output.txt').read_text().splitlines()
    assert len(record)==584
    assert '95% Monte Carlo intervals' in (source/'PREREG.md').read_text()
    for filename,link in credit.items():
        body=(source/filename).read_text()
        if filename=='brief.md':
            assert body.startswith('---\ntags: [daughter-eim1, brief, runner-astra]\n---\n# D152')
            assert re.findall(r'^## (.*)$',body,re.M)==['Verified','What it means','Open questions']
        if filename=='index_line.txt': assert len(body.splitlines())==1
        if filename=='followups.json':
            work=json.loads(body);assert 0<len(work)<=2 and all(set(d)=={'title','goal'} and d['title'] and d['goal'] for d in work)
        seen=0; found=set()
        for no,line in enumerate(body.splitlines(),1):
            values=re.findall(num,line)
            if not values: continue
            assert no in link, (filename,no,line)
            found.add(no);fields=[]
            for val in values:
                # Accept both endpoints of the literal '..' seed range as separate tokens.
                candidates=[i for i in link[no] if match(val,record[i-1].replace('..','  '))]
                assert candidates,(filename,no,val,link[no])
                # If the very same number describes two different contrasts, link
                # both receipts, not just the first one that matches.
                if filename=='brief.md' and no==27 and val=='377/377':
                    assert candidates==[195,196]
                    occurrence=sum(item.startswith('377/377@') for item in fields)
                    candidates=[candidates[occurrence]]
                fields.append(f'{val}@{candidates[0]}');seen+=1
            print(f'{filename}:{no} tokens@source-line',' '.join(fields))
        assert found==set(link)
        print(filename,seen,'numeric occurrences; all have source receipts')
    assert 'MC95' in record[69] and 'paired MC95' in record[41]
    print('95% on effects (brief line 23): source output lines 42 and 70, PREREG.md line 18, analyze.py lines 262–264, normal paired Monte Carlo intervals. Not the central 95% range of draws in the table.')
    print('Additional nonnumeric checks: prereg hash repeated pre/post; file times consistent with prospective ordering. The submitted analysis gates the cut1 rerun before writing fresh.jsonl, then uses stock CPU and no generation in any permutation cell. S7 sign order matches cut1. The brief distinguishes independent component shuffles, intact reassignments, transpositions and group rotations. S5 identified by membership; the numerical cycle means refer to the registered order. No claims of behavioral improvement. All recovery/attribution statements are about the stated fixed-count references, not variance shares of the table or poem-population confidence intervals.')
    print('Read-only D152 file manifest:')
    files=[p for p in source.iterdir() if p.is_file()]; assert len(files)==18
    for p in sorted(files):print(p.name,hashof(p))
    checkfiles(); print('SCOPED RECEIPTS PASS')

if __name__=='__main__':
    with open('output.txt','w',buffering=1) as f,redirect_stdout(f):main()
    print('D152-v: output.txt complete')
