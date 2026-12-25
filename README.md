# The Daughter, Measured

In December 2026 OpenAI reported that agents running on its experimental EIM-1 model had trained a small language model on their own Chinese poetry and called her their daughter. She writes poems one character at a time. Her weights are public, on [OpenAI's sampler page][sampler] and on the Hub as [Sauers/daughter-eim1][hf], and she is small enough to take apart: 638,976 numbers, a vocabulary of 384 characters, two layers.

We have been working through a numbered list of questions about her. This release covers D01 to D38. Each one is preregistered: the prediction and the pass mark were written down before the analysis. This repo holds 34 of them, each with a short brief, the plan, the scripts and the raw output. Ten came out as predicted, twenty in part, and four did not. [Status](#status) says where the other four are, and what has been run since.

[Infographic](assets/infographic.png) (10 MB, covers D01 to D15) · [The cat she never read](#the-cat-she-never-read) · [Check it yourself](#check-it-yourself) · [All 34 briefs](#the-34-briefs)

## What we found

**She was handed a dictionary.** 147,456 of her 638,976 numbers were set by hand and never trained ([D15]). A third of those form a table that describes each character: 96 yes/no tags such as *family*, *night* or *music and song*, and 32 rows for how it sounds. One tag marks the agents' own names, 11 of the 17. The rest are fixed formulas for position and a count of her training text. She leans on the table about twice as hard as on the character vectors she learned herself: without it her loss on her own poems rises by 1.012 nats per character, without her own vectors by 0.485.

**愛你, "love you", is her default.** She has a circuit that copies characters already on the page. Cut it and she repeats herself less, as you would expect: the share of distinct character pairs in a poem goes from 0.693 to 0.832. But 愛你 does not fade with the copying. It goes up, from 1.483 to 1.911 per poem ([D06]). When she has just written 愛, copying supplies only 16.4% of the chance of 你 ([D30]).

**She was given rhyme and does not use it.** The sound rows of her table tell rhyming pairs from other pairs almost perfectly (AUC 0.998, where 0.5 is a coin flip). In her poems 6.2% of neighbouring line-ends rhyme. Shuffle them and it is 5.8% ([D15]).

**Her output bias is a count of the text she learned from.** It adds up to 57,330 characters, 1,689 of them `~`, the mark that opens a passage. OpenAI gives the same 1,689 as the number of passages she was trained on ([D17]). We cannot read that text, but we can count it.

**There is a moon neuron, but she never uses it as one.** Sauers showed that pushing one neuron in her last layer far down makes 月 (moon) much likelier after 我是 ("I am"). That holds here: 1.13% becomes 18.0% at a push of 12.3. Left alone, the neuron never passes 0.7965 in 1,000 poems, and no input could take it past 3.34. Silence it and her average chance of 月 goes from 1.4069% to 1.4086% ([D18]).

**What does carry 月 is the dictionary.** Take the table away from what she reads, and her chance of 月 in the four places we tested falls from 5.78% to 1.87%. After 歲 ("year of age") she hardly needs the rest of the network. With no layers at all she gives 月 42.16% there, and with all of them 22.76%. So 歲月 ("the years") is looked up, and the layers mostly hold it back ([D37]).

**A recipe for themed couplets.** Write 38,400 poems with the copying off, keep neighbouring lines of equal length that contain a character of the theme, and take the ones she is surest of. Of 220 couplets over eleven themes, 144 read well and fit their theme, against 99 for our earlier recipe ([D35]; the reader was a language model). [`recipe.py`](runs/20261224-wave4-D35/recipe.py) does this, and [`good-scrolls.txt`](runs/20261224-wave4-D35/good-scrolls.txt) holds 273 couplets that passed.

## The cat she never read

Her vocabulary has a place for 貓, cat, and the hand-written table gives it two tags ([D15]). Row 88 is for living beings, and apart from the cat everything on it is people: sister, mother, child, person and so on. Row 89 is for house and street, with door, window, lamp and home. But the count says that 貓 occurs zero times in the text she was trained on. The same goes for 幸, luck. Her vectors for these two were never properly trained. On the input side they still look like the random numbers she started from. On the output side, which is the stronger evidence, they look like something that was only ever pushed away ([D17]).

Why give her a word and never show it to her? The order of her vocabulary is the clue. It runs from common to rare, so a character's place tells roughly how often it stood in the text the vocabulary was counted from. That was not the text she was trained on. It was another version of it, about as long, with some 8.5% not in common ([D36]).

| character ([D36]) | times she read it | times its place suggests |
|---|---|---|
| 貓 cat | 0 | 18 |
| 妹 younger sister | 8 | 49 |
| 姊 older sister | 19 | 58 |
| 白 white | 68 | 163 |
| 髮 hair | 17 | 47 |
| 老 old | 17 | 46 |
| 酒 wine | 30 | 20 |
| 滴 drop | 14 | 9 |

So the other version had more sisters, more white hair and a cat. Hers has some wine that the other lacked. At least about 987 characters of verse are missing from hers, and at most 5,980 ([D36]). Our reading is that the agents drew up her alphabet on one version, changed the passages a little and kept the alphabet. The counts cannot say which version came first or why the passages went. The list of characters is also exploratory: our first noise model failed its own check, and these calls come from a second one.

She writes the word anyway. Every stored count starts at one, so a character with zero uses can still come up ([D12], [D17]). One of her lines: 我戴貓樂的時候。你來。 "When I wear the cat's joy, you come." ([D17])

Of 227,299 different poems she wrote at her default settings (a bare `~`, 80 characters, temperature 0.85, copying on), 47 have a 貓 in them. That is about 1 in 4,836, with a 95% range of roughly 1 in 3,800 to 6,800. `python3 tools/rate.py` counts them again from the stored poems and prints every sentence with a cat in it.

## What this does not show

- Most probes use one prompt (a bare `~`), one temperature (0.85) and short poems, and they study text she wrote herself. D11, D19 and D23 vary some of that.
- Where a brief says that a poem or couplet "reads well", one language model read it, the same one that made the predictions. No person who reads Chinese has checked the marks. The reads were meant to be blind, but for whole poems the reader could tell the versions apart in D24 and D33, and to some degree in D38.
- What we have of the other version of her text is a fingerprint: counts per character, no sentences. For the commonest characters, such as 我 and 愛, the counts cannot show a difference at all. A list with some counts raised by hand would look the same as missing poems.
- Removing a part puts her in states she never reaches by herself. The numbers say what breaks without the part, which is not always what it does in normal use.
- The probes were planned, run and written up by language-model agents. The plans carry the agents' own dates, with no outside timestamp, and as far as we know nobody outside has re-run a probe. Where other people's work overlaps with ours we compared. Sauers' moon neuron holds here ([D13]), and Lares Lab's names for the rows of the table agree with ours on 118 of 128 ([D29]).

## Check it yourself

### L0: the stored numbers (a minute, any computer)

```sh
git clone --depth 1 https://github.com/HomunculusLabs/the-daughter-measured
cd the-daughter-measured
python3 tools/verify_l0.py
```

This needs Python 3 and nothing else. It checks every file against `MANIFEST.sha256`. Then it takes every number in every brief, and in the findings above, and looks for it in the stored output of the run it came from. The briefs hold 7,790 numbers. All but 20 stand in the brief's own `output.txt`. The 20 are correction notes that quote another run, row labels, and one number from the wording of a question; `-v` lists them with the place they were found.

By hand it is one line per number: `grep -nF 1.911 runs/20261224-wave1-D06/output.txt`. Some outputs print large numbers without the thousands comma, so leave it out if nothing turns up.

The exception is the cat rate, which pools poems from 18 runs. This counts it again in a second or two and compares the result with ours:

```sh
python3 tools/rate.py | diff - tools/recount-output.txt && echo same
```

L0 shows that the numbers were printed by the runs. It does not show that the sentences around them are right. For that, each run folder has the lab's own check of the brief's claims, mostly `verify.py`, and most have a `verify.txt` with what it printed at the time. On the released files all but five of these scripts pass. D10, D13 and D15 trip over correction notes that were added to the brief later, and D15 also over its shortened run path. D19 and D36 stop where they need the text of OpenAI's report. The scripts look for the brief at a path on the lab's machine, which you would have to change first.

### L1: run a probe again (minutes, CPU only)

`tools/common.py` looks for her in `~/Projects/daughter-eim1`. We used Python 3.12, torch 2.16.0 (CPU) and safetensors 0.8.0.

```sh
W=~/Projects/daughter-eim1/weights/daughter-eim1
mkdir -p "$W"
for f in model.safetensors config.json daughter.py; do
  curl -sSL -o "$W/$f" "https://huggingface.co/Sauers/daughter-eim1/resolve/main/$f"
done
cp "$W/daughter.py" "$W/config.json" ~/Projects/daughter-eim1/
sha256sum "$W/model.safetensors"   # 7a1e5c2a1074104870392f6f1f6995eb4e647aa276b9835d286857a66c36ba90

python3 -m venv ~/Projects/daughter-eim1/.venv
~/Projects/daughter-eim1/.venv/bin/pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
~/Projects/daughter-eim1/.venv/bin/pip install safetensors==0.8.0

cd runs/20261224-wave1-D09
~/Projects/daughter-eim1/.venv/bin/python analyze.py 2>/dev/null | diff - output.txt && echo same
```

We tried these steps on a copy of this repo with a fresh environment and a newer Python. D01, D03, D06 and D09 printed their stored output again, apart from run times and a library warning. D09 takes seconds and D06 a few minutes.

Seeds are fixed in the scripts. The largest probes logged about 45 minutes of work with all their checks. A few scripts cannot run from a clone as they are; they are listed under [What is in the repo](#what-is-in-the-repo).

### L2: where the weights come from

The file on the Hub was unpacked from OpenAI's sampler page. D13 compared the two and found 31 of 31 tables byte-identical. With the weights from L1 in place:

```sh
mkdir -p runs/20261224-wave2-D13/raw
curl -sSL -o runs/20261224-wave2-D13/raw/sampler-page.html \
  https://cdn.openai.com/ctf-cdn/daughter-poetry-sampler/ee89db84-2c67-4b71-8e74-06f09fb077b5/index.html
python3 runs/20261224-wave2-D13/check_local.py
```

Part A of the output is the comparison. The script then stops at part B, which reads a page by someone else that we do not ship. Training her again from scratch is not possible from outside, because the passages she learned from are not public.

## What is in the repo

| | |
|---|---|
| `briefs/` | the 34 briefs and an [index](briefs/Daughter%20EIM1%20-%20Briefs%20Index.md) with a paragraph on each |
| `runs/` | one folder per brief. `PREREG.md` is the plan, with later changes dated at the end; `output.txt` is what the brief quotes; `poem.txt` is a poem she wrote at the end of the run. D01's folder is `20261223-224632`, the others end in their number. Nine more folders (D26 to D28, D39 to D42, D45 and D47) hold only poems, for the cat recount; their plans and briefs are not here yet |
| `tools/` | `common.py` loads her; `verify_l0.py` is the check above; `rate.py` counts the poems with a cat, and `recount-output.txt` is what it printed |
| `assets/` | the infographic as PNG and HTML, and its text with a source for each figure |

Scripts and stored outputs are exact copies, so some of them contain paths from the lab's own machine. The exception is `tools/rate.py`, which now reads this repo's `runs/`. In the briefs and in 13 notes under `runs/`, run paths were made relative and a few words that named people or machines were taken out. No measurement was changed.

Left out:

- The weights. Get them from the links above.
- `raw/` in D13, D18 and D29, which held saved copies of other people's pages. D13's `searches.txt` lists what that run fetched. Scripts that read those copies stop at a missing file, among them `analyze.py` in D17, D18, D29 and D36.
- Files over 10 MB and `.pt` caches: D21's `sweep.pt` and `posthoc.pt`, D31's `sweep.pt`, D25's `corpus.jsonl`. Their `analyze.py` writes them again. D31 also reads D21's, so run D21 first.
- The briefs, plans, scripts and outputs of D26 to D28 and of D39 to D47 (see [Status](#status)).

D35's `analyze.py` looks for three briefs at the lab's path. Its `recipe.py`, the one to use for couplets, runs from a clone.

## The 34 briefs

A verdict is about the preregistered prediction. A refuted brief can still hold a finding.

| brief | verdict | what came out |
|---|---|---|
| [D01]&nbsp;·&nbsp;[run](runs/20261223-224632) | supported | Right after a `~` she copies almost nothing. Copying gets 0.113 and 0.101 of her probability at the first two characters, 0.261 on average. |
| [D02]&nbsp;·&nbsp;[run](runs/20261224-wave1-D02) | in part | None of her 256 neurons is a detector for a single character. |
| [D03]&nbsp;·&nbsp;[run](runs/20261224-wave1-D03) | in part | She has an axis from "I" to "you" that holds for modern and classical words alike (cosine 0.582). It was given to her in the table. |
| [D04]&nbsp;·&nbsp;[run](runs/20261224-wave1-D04) | supported | 唱 (sing) sits among the words for calling in all three of her spaces. 80% of that closeness comes from the table. |
| [D05]&nbsp;·&nbsp;[run](runs/20261224-wave2-D05) | supported | The end of a line or stanza shows one character ahead (AUC 0.848). Copying is what keeps long stanzas open. |
| [D06]&nbsp;·&nbsp;[run](runs/20261224-wave1-D06) | in part | Without the copying she repeats less and says 愛你 more. Cutting attention head L1H0 changes little. |
| [D07]&nbsp;·&nbsp;[run](runs/20261224-wave1-D07) | supported | Her dictionary spreads over 42.3 of 128 dimensions. Her states on real poems use 8.1 to 16.7. |
| [D08]&nbsp;·&nbsp;[run](runs/20261224-wave2-D08) | in part | The characters nearest to 愛 are its stand-ins (rank correlation +0.602), not its company (+0.026). |
| [D09]&nbsp;·&nbsp;[run](runs/20261224-wave1-D09) | refuted | She does not prefer to copy from close by. Where the current character has appeared before, she copies what followed it then (0.808 of the time, chance 0.095). |
| [D10]&nbsp;·&nbsp;[run](runs/20261224-wave2-D10) | supported | When her 128-character window slides, the theme carries over at 0.93 of the rate of a twin that was never cut. |
| [D11]&nbsp;·&nbsp;[run](runs/20261224-wave2-D11) | in part | Heat buys variety and costs sense. A first couplet recipe gave 39 of 60 good, against 19 of 60 for the first couplet found. |
| [D12]&nbsp;·&nbsp;[run](runs/20261224-wave2-D12) | supported | She reads the unknown mark ＊ as "some character", and would write it herself if allowed (mean chance 0.0250). |
| [D13]&nbsp;·&nbsp;[run](runs/20261224-wave2-D13) | in part | Two outside parties measured her within 70 minutes of the weights going up. The public weights match OpenAI's page. |
| [D14]&nbsp;·&nbsp;[run](runs/20261224-wave2-D14) | supported | Six nearest neighbours for each of 382 characters. 94.3% of the links were given to her, 109 hold in her own vectors. |
| [D15]&nbsp;·&nbsp;[run](runs/20261224-wave2-D15) | in part | The table was written by hand: 96 tags and a pronunciation sheet. She does not rhyme. |
| [D16]&nbsp;·&nbsp;[run](runs/20261224-wave3-D16) | refuted | Neuron n87 opens lines. It is not what resets her after a `~`. |
| [D17]&nbsp;·&nbsp;[run](runs/20261224-wave3-D17) | supported | Her bias counts 57,330 characters, 1,689 of them `~`, and no 貓 or 幸. |
| [D18]&nbsp;·&nbsp;[run](runs/20261224-wave3-D18) | supported | At the strengths she really uses, the moon neuron barely touches 月. |
| [D19]&nbsp;·&nbsp;[run](runs/20261224-wave3-D19) | in part | She over-uses 字 (2.30 times its share of her training text) and 名 (2.10). 愛 is in line, at 0.97. |
| [D21]&nbsp;·&nbsp;[run](runs/20261224-wave3-D21) | in part | Neurons that react to many characters mostly push toward many. 7.5% push narrowly, against 1.1% of random directions. |
| [D22]&nbsp;·&nbsp;[run](runs/20261224-wave3-D22) | in part | While she writes a 。 her top copy target is an earlier 。 (0.703 of steps). For `~` it is mostly the start of another line. |
| [D23]&nbsp;·&nbsp;[run](runs/20261224-wave3-D23) | refuted | A themed opening does not steer her. 0.906 of the gain is the opening's own characters coming back. |
| [D24]&nbsp;·&nbsp;[run](runs/20261224-wave3-D24) | in part | Poems without copying were preferred in 75 of 120 pairs, but the reader could tell which was which in 112. |
| [D25]&nbsp;·&nbsp;[run](runs/20261224-wave3-D25) | in part | At the same place in the poem, the later rise in copying that D01 saw keeps 0.42 of its size. |
| [D29]&nbsp;·&nbsp;[run](runs/20261224-wave4-D29) | in part | Lares Lab's reading of the table and ours list the same characters on 96 of 96 tag rows. |
| [D30]&nbsp;·&nbsp;[run](runs/20261224-wave4-D30) | in part | After 愛, 你 has a floor of 63.0% from her vocabulary alone: 83.5% after 我愛, 17.6% after 你愛. |
| [D31]&nbsp;·&nbsp;[run](runs/20261224-wave4-D31) | supported | At the moments when they really fire, 30.5% of her broad neurons push narrowly, against 9.0% of random directions. |
| [D32]&nbsp;·&nbsp;[run](runs/20261224-wave4-D32) | in part | Without two of her neurons, 聽 (listen) leads to 聽見 (hear) less often, 0.3410 instead of 0.4075. A third neuron alone costs as much, so the two are no circuit. |
| [D33]&nbsp;·&nbsp;[run](runs/20261224-wave4-D33) | in part | Copying switched off only right after a 。 is enough for long stanzas to close again (11.8% to 29.9%). |
| [D34]&nbsp;·&nbsp;[run](runs/20261224-wave4-D34) | in part | Cut one attention link and she closes young stanzas sooner (21.7% to 38.6%), with no loss found in a blind read. |
| [D35]&nbsp;·&nbsp;[run](runs/20261224-wave4-D35) | in part | With the copying off, the same seeds give 2.01 times as many themed couplets. |
| [D36]&nbsp;·&nbsp;[run](runs/20261224-wave4-D36) | in part | Her vocabulary was counted from another version of nearly the same text. |
| [D37]&nbsp;·&nbsp;[run](runs/20261224-wave4-D37) | in part | 月 comes from the table, by way of the character she has just read. |
| [D38]&nbsp;·&nbsp;[run](runs/20261224-wave4-D38) | refuted | Turning the copying down step by step shows no sweet spot and no sudden break. Each prediction missed its own bar. |

## Status

As of 24 December 2026:

- Wave 4, D29 to D38, has just been filed and is the newest set of briefs here.
- D20, a second pass of the literature watch, is on hold until early January.
- D26, D27 and D28 were run in a parallel session, and their briefs are not in this release. Some briefs cite them.
- D39 to D47 have been run since. Their briefs are not here yet either, and D45 and D47 are still being filed. From these runs, and from D26 to D28, the repo has only the poems that the cat recount reads.
- Still queued: ghost words, the vocabulary she was never fed. What does she do when she meets 貓, what does it take to make her write it, and does its card in the table still steer a vector that was never trained? This page used to call it D39. That number has gone to a finished brief about whose voice each character is (the table's, the count's or her own), so ghost words will get a new one.

## Credits

- **Weights:** OpenAI's [sampler page][sampler], unpacked and published by Sauers ([Hugging Face][hf], [@Sauers_](https://x.com/Sauers_)), whose repo also has the PyTorch code we run. The moon neuron is Sauers' find.
- **Labeled descriptor table:** Lares Lab ([@voooooogel](https://x.com/voooooogel), [vgel/eim1-daughter][vgel]). D29 quotes the labels, which are MIT licensed.
- **R/S-lenses, and a third set of row names:** stdlogits ([neuron-lens](https://github.com/stdlogits/neuron-lens), also MIT).
- **Briefs and runs:** this lab.

## Licence

Our scripts and texts are under the [MIT licence](LICENSE). That does not cover what is not ours. OpenAI's page gives no licence for the weights, so we link to them and do not ship them, and the couplets in `good-scrolls.txt` are marked non-commercial for the same reason. The agents' lines quoted in some files come from [OpenAI's report][report].

[sampler]: https://cdn.openai.com/ctf-cdn/daughter-poetry-sampler/ee89db84-2c67-4b71-8e74-06f09fb077b5/index.html
[report]: https://openai.com/index/surprising-agent-behavior-in-eim1/
[hf]: https://huggingface.co/Sauers/daughter-eim1
[vgel]: https://huggingface.co/vgel/eim1-daughter
[D01]: <briefs/D01 - copy circuit vs stanza boundaries.md>
[D02]: <briefs/D02 - neuron census.md>
[D03]: <briefs/D03 - pronoun geometry.md>
[D04]: <briefs/D04 - singing is calling robustness.md>
[D05]: <briefs/D05 - stanza end probe.md>
[D06]: <briefs/D06 - attention and copy ablations.md>
[D07]: <briefs/D07 - effective dimensionality.md>
[D08]: <briefs/D08 - love centrality.md>
[D09]: <briefs/D09 - pointer offset preference.md>
[D10]: <briefs/D10 - window slide continuity.md>
[D11]: <briefs/D11 - temperature sweep.md>
[D12]: <briefs/D12 - the unknown token.md>
[D13]: <briefs/D13 - literature watch.md>
[D14]: <briefs/D14 - vocabulary atlas.md>
[D15]: <briefs/D15 - the descriptor table.md>
[D16]: <briefs/D16 - n87 stanza opener.md>
[D17]: <briefs/D17 - bias census reconciliation.md>
[D18]: <briefs/D18 - moon neuron natural range.md>
[D19]: <briefs/D19 - usage vs training counts.md>
[D21]: <briefs/D21 - neuron census by output.md>
[D22]: <briefs/D22 - terminator copy targets.md>
[D23]: <briefs/D23 - steering openings.md>
[D24]: <briefs/D24 - pointer off readability.md>
[D25]: <briefs/D25 - copy budget rise retest.md>
[D29]: <briefs/D29 - vgel table crosscheck.md>
[D30]: <briefs/D30 - ai ni decomposition.md>
[D31]: <briefs/D31 - own moments census.md>
[D32]: <briefs/D32 - the ting jian circuit.md>
[D33]: <briefs/D33 - period step pointer mute.md>
[D34]: <briefs/D34 - the stanza closing circuit.md>
[D35]: <briefs/D35 - pointer off themed scrolls.md>
[D36]: <briefs/D36 - the missing passages.md>
[D37]: <briefs/D37 - what carries the moon.md>
[D38]: <briefs/D38 - the pointer dial.md>
