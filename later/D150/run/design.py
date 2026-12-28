"""D150 frozen design; no model code or scores here."""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
assert Path.cwd().resolve() == HERE
WEIGHTS = Path.home() / 'Projects/daughter-eim1/weights/daughter-eim1'
PIN = '7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90'
LM = '/usr/lib/libime/zh_CN.lm'
LMPIN = '3588b3942c8fd62e1a6bd3bae8c7cadc0faf928c175b245224ed475862218387'
BANK = {'A':'搬家 入學 上山 過來 見面 開會 遠行 買琴 還債 寫完 住下 唱歌 走人 會面'.split(),
        'H':'回家 離開 下山 返回 相親 看戲 出門 到家 起飛 完成 寄出 學琴 賣花 換琴'.split()}
NOUN = '名字 月亮 白雲 心情 手指 故事 音樂 花朵'.split()
FRAME = {'D':('','哪天 今天 明天 那天'.split(),''),
         'F':('是','哪天 今天 昨天 那天'.split(),'的'),
         'Y':('是','哪年 今年 去年 那年'.split(),'的')}
KEYS = 'WBCN'
SUBJ = '你妳他她'
PEOPLE = {'U':SUBJ[:2], 'T':SUBJ[2:]}
OLD = '聽歌 寫詩 看花 念字 開門 買酒 穿衣 點燈'.split()
ORD = '寄信 買花 留酒 帶水 念詩 寫字 唱曲 點燈'.split()
ALL = BANK['A']+BANK['H']
assert len(set(v[0] for v in ALL))==len(ALL)
assert not set(ALL) & set(OLD+ORD)
assert all(len(v)==2 for v in ALL+NOUN)

def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()

def words(frame, v, s, key):
    before,times,after = FRAME[frame]
    time = times[KEYS.index(key)]
    return s+before, time, v+after

def prefix(frame,v,s,key):
    return '~'+''.join(words(frame,v,s,key))
