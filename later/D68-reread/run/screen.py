"""Build a masked copy of required context for the reader. No experiment data."""
from pathlib import Path
import re, sys
ch = re.compile(r'[\u2e80-\u9fff\uf900-\ufaff\U00020000-\U000323af]+')
if len(sys.argv)==1:
    files = {'state':Path('../../STATE.md'), 'skill':Path('lab-profile/skills/research/daughter-eim1/SKILL.md'), 'queue':Path('../../queue.md'), 'index':Path('Daughter EIM1 - Briefs Index.md')}
    for key,p in files.items():
        def sanitize(line):
            if key!='queue' and re.search(r'\bD(68|61|62|63|64|65|66|67|69|70|71|72|73|74|75|76|77|78|79|80)\b|furnish|16[ -](?:edit|char|glyph|row)|reading cost',line,re.I) and (key=='index' or len(line)>480):
                return '[prior findings withheld for blind]'
            return ch.sub('[…]',line)
        Path('masked-'+key+'.txt').write_text('\n'.join(map(sanitize,p.read_text().splitlines()))+'\n')
else:
    for name in sys.argv[1:]:
        if name!='PREREG-as-registered.md' and not re.fullmatch(r'[A-Za-z0-9_-]+\.py',name): raise ValueError(name)
        p=Path('../20261225-xmas-D68')/name
        Path('masked-'+name+'.txt').write_text(ch.sub('[…]',p.read_text()))
