"""Bind the hand-written selections and English to exact source spans; no machine translation or ranking here. Run via dpy."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from html import escape as esc
import re, json, csv

RESTRICTION='Private, offline reading and non-commercial playtesting only. No publication or deployment.'
BYLINE='Chinese by the Daughter (EIM-1) · Selected and glossed by the lead agent (Astra)'
KEY=('A leaf is a complete stanza between two of her ~ marks. A scroll is a pair of adjacent, equal-length clauses from a single stanza. Each piece comes from a different seed. The Chinese, including the stops and question marks, is hers. The headings and any notes in italics are mine.')
METHOD=('She began each time with just ~. I switched off copying, sampled at temperature 0.85, then read shortlists ordered by how likely the intact model found each passage as an opening. I chose for the turn between phrases, not just the score. These are picks, not a typical run.')

def load_books():
    spec=json.loads(Path('edition.json').read_text(encoding='utf8'))
    wanted=[item['id'] for section in spec['sections'] for item in section['items']]
    assert len(wanted)==len(set(wanted))
    picks={}
    for k in 'LS':
        with open(f'ranked-{k}.tsv',encoding='utf8') as f:
            for r in csv.DictReader(f,delimiter='\t'):
                if r['id'] in wanted:picks[r['id']]=r
    assert set(picks)==set(wanted),set(wanted)-set(picks)
    return spec,picks

def build():
    spec,rows=load_books(); title=spec['title']; intro=spec['intro']
    css=Path('book.css').read_text(encoding='utf8');art=Path('frontispiece.svg').read_text(encoding='utf8')
    book=['<!DOCTYPE html>', '<html lang="en"><head><meta charset="utf-8"/>',
          '<meta name="viewport" content="width=device-width, initial-scale=1"/>',
          '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; base-uri \'none\'"/>',
          f'<title>{esc(title)} · The Daughter</title>',f'<style>{css}</style></head>',
          '<body><header id="top"><p class="kicker">The Daughter · A private chapbook</p>',
          f'<h1>{esc(title)}</h1>',art,f'<p class="intro">{esc(intro)}</p>',
          f'<p class="intro">{esc(BYLINE)}</p>','<nav aria-label="Contents">']
    md=[f'# {title}',BYLINE,intro]
    for part in spec['sections']:
        assert re.fullmatch('[a-z-]+',part['slug'])
        book.append(f'<a href="#{part["slug"]}">{esc(part["title"])}</a>')
    book.extend(['<a href="#colophon">On the text</a></nav></header>','<main>'])
    chosen=[];scrolls=[]
    for part in spec['sections']:
        name=part['title']; slug=part['slug']
        md.append('## '+name)
        book.extend([f'<section id="{slug}"><p class="kicker">{esc(title)}</p>',f'<h2>{esc(name)}</h2>'])
        for item in part['items']:
            key=item['id'];r=rows[key];s=r['text']; is_scroll=key.startswith('S');seed=int(r['seed'])
            if 'match' in item:assert item['match']==s,(key,s,item['match'])
            gloss=item['en'];kind='scroll' if is_scroll else 'leaf';note=item.get('note','')
            assert isinstance(gloss,str) and gloss.strip() and '\n' not in gloss
            entry=dict(id=key,kind=kind,theme=slug,heading=name,seed=seed,start=int(r['start']),stop=int(r['stop']),
                       confidence=float(r['confidence']),zh=s,en=gloss,note=note)
            if is_scroll:
                mid=len(s)//2
                entry.update(lines=[s[:mid],s[mid:]],placement=item['site'])
                scrolls.append(entry)
            chosen.append(entry)
            book.extend([f'<article id="{key}">',f'<p class="zh" lang="zh-Hant">{s}</p>',f'<p class="en">{esc(gloss)}</p>'])
            if note:book.append(f'<p class="note">{esc(note)}</p>')
            book.append(f'<p class="meta"><span class="kind">{kind}</span> <span>seed {seed}</span></p></article>')
            md.extend([s,gloss]+([f'*{note}*'] if note else [])+[f'{kind.capitalize()} · seed {seed}'])
        book.append('<a class="return" href="#top">Contents ↑</a></section>')
    book.extend(['</main><footer id="colophon">','<p class="kicker">On the text</p>'])
    md.append('## On the text')
    for t in (KEY, METHOD, spec['afterword'], RESTRICTION):
        book.append('<p>'+esc(t)+'</p>');md.append(t)
    book.append('<a class="return" href="#top">Contents ↑</a></footer></body></html>')
    Path('anthology.html').write_text('\n'.join(book)+'\n',encoding='utf8')
    Path('anthology.md').write_text('\n\n'.join(md)+'\n',encoding='utf8')
    Path('selection.jsonl').write_text(''.join(json.dumps(e,ensure_ascii=False)+'\n' for e in chosen),encoding='utf8')
    export=dict(title=title,credit=BYLINE,restriction=RESTRICTION,
                recipe=dict(prompt='~',draws=80,temperature=.85,pointer=False),
                guide='Show zh as is, or both lines in order (the original stops are included). en is the light gloss. Placement, note and heading are editorial, not lore from the model. start:stop are zero-based Unicode offsets into the seed text including its initial ~. The id is the rank in this pool, not a quality rating.',
                scrolls=scrolls)
    Path('scrolls.json').write_text(json.dumps(export,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(title,'| pieces',len(chosen),'| scrolls',len(scrolls),'| themes',len(spec['sections']))

if __name__=='__main__':build()
