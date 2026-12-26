"""D71 seeded planning. Writes metadata only. No language generator or daughter call."""
import sys
sys.dont_write_bytecode=True
from core import *
THEMES=['Time and memory','Nature and seasons','Song and sound','Speech and thought','Love and feelings','Coming and going','Objects and appearance','You and me','Dreams and sleep','Numbers and amounts','Gifts and trade','Presence and staying','Names and family']
T=[419,300,250,179,164,154,94,32,27,20,20,16,14]
S=[389,280,230,164,154,143,94,32,27,20,20,16,120]
ROWS=[{12,14,15,17,18,21},{16,32,33,34,35,36,37,38,92},{23,26,27},{22,24,25,28,81},{10,11,94},{52,53,54,80,95},{30,40,46,91},{2,3,5,51},{20,42},{58,59},{49,57},{43,55},{6,7,8,9,48,88}]
MOVES=[
 'recognize a changed habit|remember the first time|find a trace of youth|measure a season by visits|notice someone aging|forget a detail but keep a feeling',
 'hear weather indoors|first sign of a season|warm something cold|mistake a shadow for life|wait for a flower|notice a change in light',
 'try a softer voice|trade places with the singer|miss a beat|recognize a voice|hear a sound twice|mistake an echo for an answer',
 'retract a word|ask in a different way|make sense of a silence|hesitate over an answer|try to teach one small thing|hear a different meaning',
 'show care through a small act|offer comfort awkwardly|recognize affection late|admit a worry|let the other choose|ask what to keep',
 'turn back once|meet a little late|wait on the wrong side|come nearer|walk the last steps slowly|send something ahead',
 'a change in clothing|set something down|notice a strand of hair|catch a reflection|touch a worn surface|hold a small light',
 'compare two little habits|exchange roles|try to agree|mishear a request|borrow a gesture|share a quiet task',
 'wake too soon|fall asleep mid-thought|mix up two mornings|keep someone sleeping|recall one dream detail|stay awake for company',
 'count and start over|share an uneven amount|compare the small and the many|lose track halfway|leave one aside|ask how often',
 'offer something used|return a small gift|disagree about value|give what cannot be bought|trade one thing for another|ask for very little',
 'stay past the last sound|keep a place open|make room beside someone|sit a little longer|wait without asking|discover someone still there',
 'a sister asks to help|mother and daughter listen|siblings exchange a small task|remember growing up together|domestic companionship|a familiar way of calling someone']
TURNS=['notice a change','leave a question','offer without insisting','correct yourself','repeat with a new sense','end on an action','leave the image open','let the listener answer','name a feeling plainly','change who acts']
# Short lexemes only; not quotations, surnames, or continuation prompts. Program checks every code point.
WORDS='''白貓 小貓 黃貓 老貓 花貓 貓兒 我的貓 家裡的貓 窗邊的貓 燈下的貓 幸好 幸有 幸而 幸未 幸逢 幸得 幸見 幸聞 幸甚 三生有幸 何幸 多幸 有幸 姊妹 姐妹 小妹 姊姊 妹妹 姐姐 小姊 小姐 家姊 姊兒 小女 女兒 女子 娘親 姑娘 姑娘家 娘家 我娘 親人 親愛 兒女 母女 白髮 青絲 白頭 共白頭 同老 年老 老去 長久 頭髮 髮絲 回頭 低頭 開頭 老人 老家 年少 兒時 舊時 少年 年輕 小時 年年 長大 童年 兒童 童心 幼童 小時候 同年 久別 好久 很久 很好 很小 很早 很長 很晚 相識 不識 舊識 初識 識得 知道 相知
一盞燈 寒燈 晚燈 燈影 燈火 點燈 燈光 今夕 朝夕 夕照 星漢 雲漢 銀漢 漢字 漢人 唱戲 聽戲 戲曲 戲言 遊戲 看戲 繡衣 繡花 繡袖 穿衣 新衣 舊衣 衣袖 長袖 袖口 衣裡 冬衣 風吹 青草 草木 草地 花草 四季 四時 春季 冬季 夏季 秋季 換季 一寸 寸心 一寸心 一寸金 一絲 深情 舊情 親情 情話 心情 愛情 人情 情深 歡喜 喜歡 喜愛 歡樂 快樂 但願 我願 相依 依舊 依然 願意 有意 無意 意思 心意 害怕 不怕 怕冷 可怕 我怕 我敢 敢問 不敢 敢說 一吻 吻別 親吻 落淚 眼淚 淚水 流淚 有淚 心疼 疼愛 疼你 疼她 戲水
唱歌 歌曲 小曲 歌聲 琴聲 琴弦 聽琴 彈琴 木琴 一曲 曲子 弦上 絲弦 鈴聲 鈴響 風鈴 聲響 響起 喊聲 喊叫 喊我 呼喊 呼喚 呼聲 叫聲 喚醒 耳邊 耳中 入耳 聲音 聽見 聽說 聽聞 見聞 我聞 寂寞 寂靜 寂然 空寂 依稀 空空 空中 天空 寂夜 寫字 文字 言語 無言 話語 說話 一句 句子 這句 告訴 訴說 告別 回話 答話 問答 回答 相告 來信 寄信 信中 寫信 不信 相信 書信 寄給 寄來 紙上 白紙 一頁 紙張 這頁 紙片 寫詩 詩句 詩人 詩中 學會 學著 學唱 教我 教你 教她 不知 最後 最好 最愛 何處 此處 到處 哪裡 哪裏 怎麼 怎樣 什麼 甚麼 甚好 何必 也許 許多 不許 哪個 我呢 好吧 來吧 來啦 好啦 是嘛 好嘛 來呀 走啊 之間 之後 之前 之中 如此 而已 然而 然後 自然 當然 若是 如若 如今 如夢 相似 好像 仿佛 像是 不同 相同 模樣 這樣 那樣 一樣
夏夜 夏日 初夏 夏天 冬天 今宵 夜深 通宵 元宵 春宵 朝陽 朝來 早晚 早晨 清早 清晨 清水 清風 微風 微笑 春風 春雨 霜雪 秋霜 霜落 冷暖 寒冷 寒夜 寒風 雨滴 水滴 點滴 滴水 點點 潮水 潮聲 潮來 江水 江上 江邊 江山 山中 山上 小山 山下 山路 小舟 同舟 舟中 風中 煙雨 煙火 雲煙 青煙 紅塵 塵土 塵世 塵埃 飛來 飛去 飛花 螢火 流螢 蝴蝶 蝶影 飛蝶 花蝶 荷花 荷葉 桃花 桃樹 梨樹 樹木 樹下 樹上 木頭 木門 樹枝 枝頭 花朵 一朵 一片 落葉 葉子 花香 清香 香氣 春色 顏色 紅色 白色 天藍 藍天 藍色 黃花 黃昏 黃金 青山 星光 明亮 月亮 月光 光亮 天亮 星星 一輪 車輪 年輪 映照 日照 照見 月照 照亮 門前 開門 門外 家門 門口 窗前 窗邊 窗下 窗外 火光 火花 火紅 心火 玉珠 明珠 珍珠 珠子 戴花 戴上 面前 面上 一面 見面 眼前 雙眼 一眼 眼中 雙手 手中 手上 手心 心中 身上 身邊 身影 自己 自從 我自 自有 一身 世上 人世 一世 永遠 永久 永不 永在
出門 出去 出來 回來 回去 回家 歸來 歸去 入夢 入夜 入睡 睡醒 醒來 睡覺 睡著 夢裡 夢裏 夢見 夢中 覺得 不覺 夢醒 睡前 睡意 走路 走來 走過 離開 別離 分離 分開 分手 分別 別人 他人 他的 他們 尋找 尋夢 尋來 去尋 行人 行走 行路 同行 道路 路上 路過 路邊 過橋 小橋 橋上 橋下 一直 直至 直到 遠方 何方 地方 方向 前方 此地 天地 地上 各地 來到 一起 同來 一同 共同 一共 從前 從來 從此 隨手 隨風 隨我 一路 帶來 帶走 帶著 搬家 搬來 搬走 搬到 居住 住下 住在 留住 等待 期待 守候 時候 何時 相逢 重逢 逢春 遇見 相見 遲來 來遲 遲早 先來 先走 後來 後天 以後 以前 至今 從今 曾經 經過 已經 過去 昔日 今昔 往昔 今朝 回憶 記憶 懷念 懷中 想念 思念 忘記 重來 重見 重複 再來 回復 復來 反復 終於 終日 終生 始終 來不及 及時 不及 讓我 讓你 最初 當時 當年 當初 原來 原有 原是 所以 所有 所愛 只要 只有 只能 不能 也是 真是 真好 真心 太早 太晚 太多 太少 太久 都是 皆是 皆有 人皆 若有 而今 欲言 欲睡 欲去 願望 盼望 希望 一望 望見 看見 看著
第一次 第一 初一 初七 七月 七日 七夕 二月 二人 二十 十二 三月 三年 三次 一次 幾次 兩次 半夜 一半 半月 半年 一刻 此刻 時刻 一遍 幾遍 遍地 百年 一百 千萬 萬里 萬年 千里 幾里 家里 幾個 一個 雙雙 一雙 多少 不夠 足夠 夠了 不住 完了 寫完 唱完 說完 做完 成為 變成 做成 長成 完成 盡頭 盡是 盡情 用盡 不盡 餘生 餘音 餘年 多餘 一杯 杯中 酒杯 杯子 酒香 酒醉 醉了 喝醉 醉人 一醉 醉酒 盞中 換來 換回 交換 換衣 買賣 買來 買下 賣出 賣給 無價 價錢 價格 還債 債主 舊債 情債 金子 千金 紙上 把手 一把 手把 送給 給我 給你 謝謝 多謝 感謝 碎了 心碎 破碎 碎片 碎花 美好 美人 美麗 真美 年華 花開 花落 繁華 華美 春華 下午 中午 午後 午時 早午 午睡 慢慢 慢走 走慢 夢魂 魂夢 心魂 歌者 來者 後者 何者 汝心 與汝 汝我 吾心 吾愛 與君 君子 歸兮 風兮 來兮 何兮 王侯 諸侯 封侯'''

WORDS+=' 好嗎 妳的 愛妳 歲月 年歲 誰知 名字 無名 又來 昨夜 昨天 每次 每年 亦是 就是 盈盈 沒有 故人 故鄉 更多 更好 猶在 總是 依戀 留戀 返回 返家 越過 滿月 滿天 才能 方才 將來 將要 侯門 和好 和聲'
def lexicon(vocab):
    # Only hand-curated candidates surviving a literal whitelist intersection.
    words=[w for w in dict.fromkeys(WORDS.split()) if set(w)<=vocab and w not in {'一寸金','家里','姊兒','小姊'}]
    table('collocations.tsv',[dict(head=c,choices=' '.join(w for w in words if c in w)) for c in obj('vocab.json') if han(c)])
    Path('WORDS.txt').write_text(' '.join(words)+'\n')
    print('in-vocab collocations',len(words),'no suggested compound (use as single, not mandatory)', ''.join(c for c in obj('vocab.json') if han(c) and c not in ''.join(words)))

def apportion(w,n):
    v=[n*x/sum(w) for x in w]; z=[int(x) for x in v]
    for i in sorted(range(len(v)),key=lambda i:z[i]-v[i])[:n-sum(z)]: z[i]+=1
    return z

def lengths(r,n):
    draws=[r.lognormvariate(0,.55) for _ in range(n)]; lo=0; hi=90; total=round(n*N/K)
    for _ in range(50):
        x=(lo+hi)/2; l=[max(12,min(80,round(d*x))) for d in draws]
        if sum(l)<total: lo=x
        else: hi=x
    d=total-sum(l)
    for i in range(abs(d)): l[next(j for j in range(n) if 12<l[j]<80)]+=1 if d>0 else -1
    require(sum(l)==total,'lengths'); return l

def deal(arm,deck,number,offset,engine):
    # Same form, length and refrain schedules in both arms. Opportunities follow the target arm.
    r=random.Random(SEED+offset); n=60*number; z=target(arm); hints=Counter(); rows=[]
    tags={x['sign']:set(map(int,x['tags'].split(','))) for x in tsv('census_targets.tsv') if han(x['sign'])}
    def schedule_vec(w):
        v=[i for i,t in enumerate(apportion(w,n)) for _ in range(t)]; r.shuffle(v); return v
    themes=schedule_vec(T if arm=='T' else S); forms=schedule_vec([50,30,20]); ls=lengths(r,n)
    refrains=set(r.sample(range(n),n//5)); addresses=schedule_vec([56,12 if arm=='S' else 8,8,1,23 if arm=='S' else 27])
    for i,(th,f,length,reg) in enumerate(zip(themes,forms,ls,addresses)):
        rows.append(dict(id=f'{arm}{deck}{i//60+1:02}-{i%60+1:02}',seed=SEED*100000+offset+i,theme=THEMES[th],form=('letter','stanza','prose-poem')[f],length=length,opportunities=[],refrain=i in refrains,move=r.choice(MOVES[th].split('|')),turn=r.choice(TURNS),address=('你','妳','君','汝','open')[reg],marks={},oov_hint=0))
    for c in '。\n ，？！＊':
        # Avoid uniform per-card cadence: proportional randomized apportionment, no impossible frames.
        def weight(j):
            a=rows[j]; L=a['length']; f=a['form']; w=(L-1)*r.uniform(.4,1.6)
            if c=='\n': w*=2.7 if f=='stanza' else .3 if f=='prose-poem' else 0
            if c=='？' and 'question' in a['turn']: w*=3
            if c=='。' and f=='stanza': w*=.72
            return w
        weights=[weight(i) for i in range(n)]; cum=[]; mass=0
        for w in weights: mass+=w; cum.append(mass)
        import bisect
        count=attempt=0
        while count<round(z[c]*n/K):
            attempt+=1
            require(attempt<500*n,'unattainable marks '+show(c))
            a=rows[bisect.bisect(cum,r.random()*mass)]; m=a['marks']; L=a['length']
            if c=='＊':
                if a['oov_hint']>=min(L*15//100,round(L/20)+1): continue
                a['oov_hint']+=1
            else:
                if sum(m.values())>=int((L-1)*.33) or (c!='。' and m.get(show(c),0)>=(max(1,L//8) if c=='\n' else max(1,L//15))): continue
                m[show(c)]=m.get(show(c),0)+1
            count+=1
    # Sample among open seats, prefer semantic tag rows, with explicit cross-theme homes.
    homes={'姊妹姐娘女':[12,4,7,0],'貓':[12,11,8,1,6],'幸':[4,11,0,10,12],'髮頭老絲':[0,6,12,1],'兮':[2,1,5],'酒杯滴個':[10,9,1,6]}
    population=[c for c in z if han(c) and 0<z[c]<=60]; budgets=apportion([z[c]**.76*(1.42 if c in '姊妹貓幸髮老' else 1) for c in population],round(n*2.25))
    bag=[c for c,num in zip(population,budgets) for _ in range(num)]; r.shuffle(bag); open_slots=list(range(n))
    for c in bag:
        home=next((h for g,h in homes.items() if c in g),[])
        def score(j):
            a=rows[j]; th=themes[j]; have=a['opportunities']
            if c in have or (c in '君汝妳你' and a['address'] not in (c,'open')): return -1000
            return (2 if th in home else 0)+min(1,len(tags[c]&ROWS[th]))+.4*min(2,sum(bool(tags[q]&tags[c]) for q in have))+.25*(a['length']>30)-.3*len(have)+r.random()*1.5
        options=r.sample(open_slots,min(12,len(open_slots))); i=max(options,key=score); a=rows[i]; have=a['opportunities']
        if c in have or (c in '君汝妳你' and a['address'] not in (c,'open')): continue
        have.append(c); hints[c]+=1
        if len(have)==(2 if a['length']<20 else 3): open_slots.remove(i)
    for a in rows:
        if not a['refrain'] and a['turn']=='repeat with a new sense': a['turn']='notice a change in who listens'
    folder=Path(('' if arm=='S' else 'twin/')+dict(A='cards',B='complement',R='reserve')[deck]); folder.mkdir(parents=True,exist_ok=True)
    for b in range(number):
        path=folder/f'batch-{b+1:02}.jsonl'; batch=rows[b*60:b*60+60]; dump(path,batch)
        yield dict(arm=arm,file=str(path),engine=engine if engine else ('neon' if b%2 else 'opus'),first=batch[0]['id'],last=batch[-1]['id'],count=len(batch),phase='top-up' if deck=='R' else 'initial',sha256=sha(path))
    print(folder,'batches',number,'cards',n,'tokens planned',sum(ls),'mean',statistics.mean(ls),'refrain',len(refrains),'opportunity types',len(hints),'pins',[(c,hints[c]) for c in '妹姊貓幸髮頭老酒滴'])

def main():
    require(not Path('MANIFEST.sha256').exists(),'sealed'); require(sum(S)==sum(T)==K,'themes')
    source=REPORT.read_text().splitlines()[559]; require(all(re.search(re.escape(h)+r'[\d.]+%'+str(t),source) for h,t in zip(THEMES,T)),'reported schedule')
    table('themes.tsv',[dict(theme=h,twin=t,sister=s,astra_cards=n,tag_rows=','.join(map(str,sorted(rows)))) for h,t,s,n,rows in zip(THEMES,T,S,apportion(S,3600),ROWS)])
    print('theme schedule',len(S),'T',T,sum(T),'S',S,sum(S)); lexicon(set(obj('vocab.json')))
    plan=[]
    for arm in ('S','T'):
        for deck,nb,offset,eng in [('A',60,0,'astra'),('B',60,10000,None),('R',20,20000,None)]: plan+=list(deal(arm,deck,nb,offset,eng))
    table('batches.tsv',plan)
    print('initial per arm 3600 + 3600 = 7200; reserve 1200 non-Astra; admitted minimum',4*K,'engine cap 50% of pool and 844 of 1689 selected max, >=3 engines')
if __name__=='__main__': main()
