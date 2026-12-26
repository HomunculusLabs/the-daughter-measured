"""Make two literal-span catalogues and confidence-ordered reading sheets. Run after analyze.py using dpy."""
import sys
sys.dont_write_bytecode = True
# Put this directory first so we import the local analyze, not the cached generator.
from analyze import HERE, OLD, BASE, B, GOAL, sha, gate, check_model, load, torch, json, Path
from collections import defaultdict, Counter
import re, math
from datetime import datetime

HAN = r'[\u3400-\u9fff]'
PAIR = re.compile(rf'(?<=[~。，？！ \n])(?=({HAN}{{4,7}})([。，？！])({HAN}{{4,7}})([。？！]))')
# No clipped stanzas or silently trimmed whitespace. A leaf has at least 6 Han and fits in 38 glyphs.
LEAF = re.compile(r'(?<=~)([\u3400-\u9fff。，？！]{5,37}[。？！])(?=~)')

def spans(text, old):
    for hit in PAIR.finditer(text):
        a,x,b,y = hit.groups()
        if len(a)==len(b) and len(set(a+b))==len(a+b):
            s = a+x+b+y
            if s not in old:
                yield 'S', hit.start(), s
    for hit in LEAF.finditer(text):
        s = hit[1]
        if len(re.findall(HAN,s)) >= 6 and s not in old:
            yield 'L',hit.start(),s

def confidence(m, candidates):
    # D35 recipe.confidence gives mean log p; take exp after sorting on the score.
    buckets = defaultdict(list)
    for s in candidates:
        buckets[len(s)].append(s)
    result = {}
    for k in sorted(buckets):
        texts = buckets[k]
        for i in range(0,len(texts),128):
            group = texts[i:i+128]
            ids = torch.tensor([m.encode('~'+s) for s in group])
            probs = m.forward(ids[:,:-1]).gather(2,ids[:,1:,None]).squeeze(-1)
            for s,lps in zip(group,probs.tolist()):
                result[s] = math.exp(sum(lps)/len(s))
    return result

# Reading aids only. These are search cues, never claims that a passage has a given meaning.
MOTIFS = {
    'water': '江水舟行路橋山潮雨遠',
    'night': '螢星宵夕月影燈雲光',
    'garden': '桃梨春枝朵香蝶葉花荷樹草',
    'winter': '冬雪霜冷寒秋髮老歲',
    'things': '燈盞酒杯衣絲袖繡紙頁窗鈴琴珠塵金玉',
    'kin': '娘姊妹姐家門窗她女童',
    'letter': '寫字頁紙信寄詩句言讀',
    'music': '歌唱曲鈴琴弦耳聽響喚',
    'distance': '昨明早晚今昔遲還待別見歸等留返回走',
    'ask': '？',
    'dream':'醒夢睡寂忘',
    'misc':'笑哭淚怕慢換買賣價手眼頭醉債分呼離疼真謝',
}

def aids(ranks):
    for kind, rows in ranks.items():
        for mode in ('first','other','texture'):
            with open(f'read-{kind}-{mode}.txt','w',encoding='utf8') as f:
                seen = set()
                for motif,chars in MOTIFS.items():
                    print('\n'+motif,file=f)
                    count,line=0,[]
                    for i,(s,score,seed,pos) in enumerate(rows,1):
                        if not set(s).intersection(chars) or s in seen: continue
                        if mode!='first' and re.search('我也|愛你|你的|名字|我愛|我的|聽見|聽到',s):continue
                        if kind == 'L' and (s.count('。')+s.count('？')+s.count('！')+s.count('，')<2 or len(s)<9):continue
                        if mode=='texture':
                            if len(set(s).intersection('琴琴弦舟夜樹雪絲夢信寫門窗家橋月星影燈雨水手姊妹女年衣枝路風人老酒淚歸暖花字歸山聽笑紙雲髮酒寒冬寂問聲唱說誰時等走來夢忘記'))<3:continue
                        line.append(f'{kind}{i} {s}')
                        seen.add(s);count+=1
                        if len(line) == (4 if kind=='S' else 3):
                            print('  '.join(line),file=f);line=[]
                        if count>=32:break
                    if line:print('  '.join(line),file=f)

def main():
    gen = Path('generation.log').read_text(encoding='utf8')
    assert gen.rstrip().endswith('GENERATION COMPLETE') and sha('pool.jsonl') in gen
    log = open('ranking.log','w',encoding='utf8')
    def say(*args):
        print(*args,file=log,flush=True);print(*args,flush=True)
    say('rank start',datetime.now().astimezone().isoformat(),'weights sha256',gate())
    m=load(threads=1);check_model(m)
    oldpath=OLD/'good-scrolls.txt'
    old={s for s in oldpath.read_text(encoding='utf8').splitlines() if s and not s.startswith('#')}
    say('D35 exclusion set',len(old),'sha256',sha(oldpath))
    seen={'S':{},'L':{}}; counted=Counter()
    with open('pool.jsonl',encoding='utf8') as src:
        for i,line in enumerate(src,1):
            sample=json.loads(line);seed,t=sample['seed'],sample['text']
            assert seed == BASE+i-1 and len(t)==81 and t.startswith('~') and 1 not in m.encode(t)
            for kind,pos,s in spans(t,old):
                assert s == t[pos:pos+len(s)]
                counted[kind]+=1
                seen[kind].setdefault(s,(seed,pos))
    assert i%B==0 and 0<i<=GOAL
    say('pool records checked',i,'first seed',BASE,'last seed',BASE+i-1)
    say('S: two adjacent clauses, 4 to 7 Han each, no Han twice; L: whole stanza, 6 or more Han, at most 38 signs, no whitespace. Literal punctuation, D35 exclusions in both.')
    for kind in seen:
        say(kind,'occurrences after exclusions',counted[kind],'distinct',len(seen[kind]))
    both=dict.fromkeys(s for k in seen for s in seen[k]);say('distinct scores to compute',len(both))
    scores=confidence(m,both)
    say('confidence = exp(mean log p from full stock forward after ~, signs included, no sampling mask, no temperature); descending, tie by text')
    ranks={}
    for k,items in seen.items():
        ranked=sorted(((s,scores[s],*loc) for s,loc in items.items()),key=lambda r:(-r[1],r[0]))
        ranks[k]=ranked
        filename=f'ranked-{k}.tsv'
        with open(filename,'w',encoding='utf8') as file:
            print('id\tconfidence\tseed\tstart\tstop\ttext',file=file)
            for idx,(s,score,seed,pos) in enumerate(ranked,1):
                print(f'{k}{idx}',repr(score),seed,pos,pos+len(s),s,sep='\t',file=file)
        say('ranked',filename,len(ranked),'sha256',sha(filename))
    aids(ranks)
    say('weights sha256 after ranking',gate());say('RANKING COMPLETE');log.close()
    Path('output.txt').write_text(gen+Path('ranking.log').read_text(encoding='utf8'),encoding='utf8')

if __name__=='__main__':main()
