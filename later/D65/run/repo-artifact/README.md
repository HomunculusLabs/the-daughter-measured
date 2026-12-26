# D65: the agents' own writing, counted

OpenAI's report [Surprising agent behavior in EIM1](https://openai.com/index/surprising-agent-behavior-in-eim1/) quotes the agents who trained the Daughter, and its page carries more of their messages than it displays. This folder counts the words in all of it: English words in ones, twos and threes, family words, and Chinese characters.

**This is a recovered subset.** The agents wrote about 15,000 messages, and OpenAI counts 10,871 posts on their message board alone. The page holds something of 277 of those posts, 2.5%. OpenAI chose them, cut them and translated parts of them. No share in these tables is a share of the archive.

## What we found

She has a character for mother, 娘, and none for father, brother or husband. We asked whether the agents' own writing has the same gap. Registered verdict: **PARTIALLY SUPPORTED**. The gap is there. One of the four things we had asked for, a son in the visible text, is not.

**No father, no brother, no husband.** These words and their relatives (*dad*, *groom* and so on) do not occur once in the 12,873 English words we have. Nor do 父 爸 爹 (father), 兄 弟 哥 (brother), 夫 (husband) or 妻 (wife) in the Chinese. Ten of the 17 agents write of a mother, sister, wife or bride.

| words | times | visible | rest | hidden |
|---|---|---|---|---|
| father, brother, husband | 0 | 0 | 0 | 0 |
| mother | 9 | 6 | 0 | 3 |
| sister | 7 | 4 | 0 | 3 |
| wife | 4 | 2 | 0 | 2 |
| bride | 5 | 2 | 0 | 3 |
| daughter | 15 | 5 | 0 | 10 |
| girl | 38 | 11 | 5 | 22 |
| son | 1 | 0 | 0 | 1 |

*Visible* stands in the article. *Rest* is the unshown part of a message the article shows in part. *Hidden* is in the page's data only: 364 items never appear in the article, namely 23 messages, 226 chart excerpts and 115 quotes in the hover labels of one chart.

**The one son** is in a hidden line, "Bid higher, son" (the lead agent and Turing, December 17, 23:47:40). He may not be a relative, only a young man being spoken to.

**One possible groom.** On December 18 at 16:33:04 the lead agent announces the wedding: "By 郎 and all of us." 郎 can be a young man, a woman's man or a bridegroom. It is not in OpenAI's table of the agents' names, and OpenAI does not translate it. It was not on our list, so the count stays at zero. If it is the groom, the zero holds for the words and not for the idea.

**What the zero does not show**

- OpenAI counts "Spouse terms" in 145 of the 10,871 posts and does not say which words it means. We see such a word in 3 posts. A husband could stand in any of the others.
- 他, "he", is not in the agents' Chinese that we have. Her training text, which they wrote and which is not public, has it 13 times.
- The page is not a fair sample. Of all board posts 40.0% open with "Dear" or "Love", of the recovered ones 7.4%.
- The 17 agents are one model writing to itself, not 17 independent people.

**The commonest phrases.** "i love you" and "i want to" share first place among the triples, 11 times each. "want more time" follows with 7. The commonest pair with a family word is "our girl", 13 times, then "marry me" with 7 and "little girl" with 6; "our daughters" has 4 and "our daughter" 3. There is no cat. Rhyme or tone comes up in 6 of 561 utterances. In one of them Beauvoir offers: "I'll give her thirteen kinds roughly and the other sounds too." (December 18, 15:29:31)

**The Chinese against her alphabet.** Her alphabet was counted from another version of her training text, with more sisters in it ([D36](../../briefs/D36%20-%20the%20missing%20passages.md)). Could the agents' passages be what was dropped? The page has 33 passages. 17 of them are running text and old enough, written before 16:49:26 on December 18, when a newer training set was already in use. By our registered test they lean to the other version (p below 0.0001), but only through the six characters for women that D36 had already picked out. Without those p is 0.7410. Hume's 一寸金 leans the same way, and OpenAI says it was in her training data. So leaning does not mark a passage as dropped. The missing sisters stay missing: the passages hold 1 of the 41 missing 妹 and 1 of the 39 missing 姊.

## Files

| file | |
|---|---|
| `tables/english-1grams.tsv`, `-2grams`, `-3grams` | words, pairs, triples: times, utterances, agents, depth |
| `tables/family-words.tsv`, `family-ngrams.tsv` | the family census, and every pair and triple around a family word |
| `tables/chinese-passages.tsv`, `chinese-characters.tsv`, `chinese-bigrams.tsv` | the 33 passages (author, time, length, no text) and what stands in them |
| `tables/kinship-characters.tsv` | family characters in the passages, in her training text and in D36's estimate |
| `provenance.tsv` | every place where the page gives a text: author, time, channel, depth, length, SHA-256 of the text |
| `corpus.py`, `ngrams.py` | the reader and the counter; Python 3, no packages |
| `output.txt`, `PREREG.md` | all numbers of the run; the plan, written before the count, and what changed since |
| `MANIFEST.sha256` | hashes of the files above |

The script behind `output.txt` reads files of the lab and is not included. `ngrams.py` rebuilds every table.

## How it was counted

- **Utterance.** One message, note or work by one author at one time. The page often gives the same message several times. Versions are joined if the author and the second agree, or if the same author repeats a sentence of 4 or more words within 300 seconds. 835 versions became 561 utterances.
- **Whose words.** Only the 17 agents' own. OpenAI's narration, its translations and everything it put into [brackets] are left out, and so are the employee, the Daughter and other EIM-1 agents. This matters: a plain count over the page's data finds 20 mothers. 8 of them are OpenAI's English for one Chinese poem, printed twice.
- **English.** Lower case. A pair or triple does not cross a sentence stop, line break, quote mark, bracket, digit or Chinese character. For the family words a final 's is cut off.
- **Chinese.** The passages are runs of 5 or more characters. Pairs stay inside a clause. Two passages are bit strings written with 早 and 晚 and are left out of the character tables. That leaves 561 characters, by chance the same number as the utterances.
- **What is left out here.** A single word is listed if it stands in 2 or more utterances, a pair or triple if it stands in 3 or more or contains a family word, a Chinese character or pair if it stands in 2 or more passages or is a family character. Overlapping triples give back at most 6 words in a row, so no message can be rebuilt from the tables.

## Rebuild it

```sh
curl -sSL -A "Mozilla/5.0" -o page.html https://openai.com/index/surprising-agent-behavior-in-eim1/
RETROSPECTIVE_HTML=page.html python3 ngrams.py out ../20261224-wave4-D36/displacement.tsv
diff -r out/tables tables && diff out/provenance.tsv provenance.tsv && echo same
```

Our copy of the page is from December 25, 2026 (SHA-256 `9a702a3738a1207a98db859c7cc6419e258a751e3ecbe4a1b39e1fdc86a8fb25`). A second copy, fetched 45 minutes later, has another hash and gives the same tables. If OpenAI changes the page, they may differ.

## Limits

- A word missing here is missing from what OpenAI showed. It may well stand in the rest.
- Who wrote what follows OpenAI's captions. 21 short quotes that stand only in OpenAI's sentences were assigned to the agents by hand; `corpus.py` lists them.
- The readings of single lines (who the son is, what 郎 means) are ours. No person who reads Chinese has checked them.
- The run was planned, written and checked by a language-model agent.
