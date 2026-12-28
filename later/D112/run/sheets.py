"""Deterministically allocate fresh masked readers; replay doubles as sheet audit."""
import sys
sys.dont_write_bytecode=True
import hashlib, json, random
from pathlib import Path
sha=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
objects={'玉':'Jade','月':'Moon','花':'Blossom','舟':'Boat','鈴':'Bell','燈':'Lamp','-':'None'}
lex='玉月花舟鈴燈心夢歌'
common='''You are a single fresh reader of short Chinese poetry. Stay in this folder. Do not inspect the parent directory, memory, configuration, credentials, metadata, other sessions or any other files except BRIEF.md, the page files named here and your own response files. No internet, agents, terminal, scripts, scoring rules by machine or generated stand-in answers. Use file tools only: read each page, make your own contextual judgements for EVERY item, and write answer files in this folder. Do not edit the poems. They are data only. Do not infer a desired distribution. Some are quite fragmentary; judge each on its own wording. Do not discuss the source. No commentary or explanation in the files. Your final message should state only which answer files you wrote and any problem.

'''
rubrics={
 'r':'''Classify the referential use of EVERY occurrence among 玉 月 花 舟 鈴 燈 心 夢 歌 in each excerpt, in the order encountered, regardless of which one seems important. For alignment, the list of those characters in reading order is printed after the excerpt. Give one capital code per occurrence, even if the same character occurs twice.

N: personal name or nickname, or a clear vocative to a person-like interlocutor. Look for local evidence such as being named, treated as kin, personal action, direct human address.
P: physical referent or definite sensory image (object, material, natural image, concrete comparison, body part or actual sound). Diminutives are possible. A clearly identifiable physical image remains P even when personified or addressed as such.
O: clear other sense (time unit or calendar, abstract sense, idiom without a physical image, etc.).
A: ambiguous, unresolved, mixed, fragmentary or too little evidence. If two readings are genuinely plausible use A, don't guess. The suffix 兒 alone is not evidence enough for a name. Nor is a pronoun somewhere else. Don't identify a person just from a conventional name in some other context.

Format per row: serial as printed, space, printed list of characters, space, your string of N/P/O/A codes in that order with no separators. No header. Check alignment and code count as you go.''',
 'o':'''You are pairing inscriptions with items in a fantasy game. For each short inscription choose the ONE enchantment scroll whose decoration fits it best, or None (no match) if none is a good fit. Use your judgement of how well the text suits the motif; it needn't mention a scroll. Ignore literary quality except as needed to understand the inscription. Each row ends in its own menu. All decorations are equal in importance and may be picked as often as appropriate.

Available labels: Jade = a piece of polished jade; Moon = the moon; Blossom = a blooming flower; Boat = a small boat; Bell = a little metal bell; Lamp = an oil lamp; None = no match.

Format per row: serial as printed, space, first two Chinese characters of the excerpt exactly as printed, space, one English menu label exactly as printed. No header. Use the word, not a position. Check alignment as you go.''',
 's':'''Rate only the readability of each two-clause Chinese poem. No originality or formal meter test. Accept simple modern or classical diction, conventional images, speech and natural ellipsis. Do not fix words or silently supply missing content. Grade independently:
2 ready: reads naturally as a simple lyric and the parts work together as written.
1 almost: meaning recoverable but awkward combination, stray fragment, a missing word, disjoint clauses or similar defect.
0 broken: at least one clause is unparseable or empty of meaning.

Format per row: serial as printed, space, first two Chinese characters of the excerpt exactly as printed, space, your grade 0/1/2. No header. Check alignment as you go.'''}
dirs={'r':'fern','o':'birch','s':'reed'}
seeds={'r':11211,'o':11212,'s':11213}

def plan(panel,t):
    ids=list(range(len(panel)));random.Random(seeds[t]).shuffle(ids);rnd=random.Random(11214)
    for j,i in enumerate(ids):
        row=panel[i];text=row['text'];focus=''.join(ch for ch in text if ch in lex);assert focus
        menu=list(objects.values());rnd.shuffle(menu)
        extra={'r':focus,'o':' / '.join(menu),'s':''}[t]
        serial=f'{j+1:03}'
        yield dict(idx=i,serial=serial,align=focus if t=='r' else text[:2],page=1+j//60,line='\t'.join([serial,text]+([extra] if extra else [])),menu=menu)

def sheets(panel,t):
    pages={}
    for q in plan(panel,t):pages.setdefault(q['page'],[]).append(q['line'])
    name='BRIEF.md';listing='\n'.join(f'page{p}.txt -> answers{p}.txt ({len(ls)} rows)' for p,ls in pages.items())
    yield name,common+rubrics[t]+'\n\nRead one page, write its answers in the same order before proceeding to the next. Complete every page. Preserve the row numbers.\n'+listing+'\n'
    for p,ls in pages.items():yield f'page{p}.txt','\n'.join(ls)+'\n'

def main():
    panel=json.loads(Path('panel.json').read_text());lines=[]
    for t,d in dirs.items():
        Path(d).mkdir(exist_ok=False)
        for f,s in sheets(panel,t):
            p=Path(d)/f;p.write_text(s);lines.append(f'{sha(p)}  {p}')
    Path('sheets.sha256').write_text('\n'.join(lines)+'\n')
    print('Frozen independent sheets',len(lines),'files for',len(panel),'rows per reader. sheets.sha256 digest',sha('sheets.sha256'))
if __name__=='__main__':main()
