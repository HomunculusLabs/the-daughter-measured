# The hub: everything since D38

Added 25 December 2026, extended 28 December with D102 to D194, five more repeats, two more audits and an overview. One folder per result: `brief.md`, `run/` (plan, scripts, stored output) and, for the newest batch, `check/` (the checker's verdict and reruns).

**How far to trust it.** The newest results were written by gpt-6.3-astra lanes and checked by a second instance of the same model. That is not an independent reader, and none failed outright, so read "checked" as "rerun and proofread", not "refereed". Where the checker asked for fixes, the brief here is the corrected one, and `run/` holds the original outputs.

The four audits (D01 to D52) list places where the older briefs, including those in `briefs/`, say more than their data supports. None changes a registered verdict. Those briefs have **not** been edited yet, so read an audit next to the brief it covers.

These folders have **not** been through `tools/verify_l0.py`'s number check, which covers only `briefs/`. Unlike the older runs, files here are not exact copies: names, internal links and machine paths were replaced.

## Start here

- [The Daughter, the moon and the cat](synthesis/brief.md): an overview of what the results up to D194 add up to, in plain words.
- [Walk through her](explainer/run/index.html): an offline page to explore her dictionary, pointer and poems. Download it and open it in a browser.
- [Her anthology](anthology/brief.md): curated poems.
- [Steering who speaks](D91/brief.md): push her input toward 我 and she favours 你.
- [Greedy dreams](D88/brief.md): all 384 one-character openings end in 32 loops.
- [Where 愛你 lives](D83/brief.md): one head carries most of the 我/你 switch.
- [Small numbers](D86/brief.md): she survives int8 once a masking trap is avoided.
- [A blind re-read](D24-reread/brief.md): the preference for poems without copying came out again, but few poems read well on their own.
- [Stop the loop, keep the refrain](D114/brief.md): a small rule at the copier cuts stuck lines.
- [Same odds, different poems](D136/brief.md): the browser and the Python code, compared.
- [Sister-corpus tooling](D71-tooling/brief.md): rules and gates for a synthetic corpus. Writing its passages has begun, nothing has been trained, and the passages are not here.

## All of it

| folder | title | checked by |
|---|---|---|
| [D02-repl](D02-repl/brief.md) | A favourite is not a detector | second instance, same model |
| [D07-repl](D07-repl/brief.md) | Effective dimensionality with the wrong history | second instance, same model |
| [D09-repl](D09-repl/brief.md) | What follows a repeated character? | second instance, same model |
| [D15-repl](D15-repl/brief.md) | The rhyme is there. Is it an answer? | second instance, same model |
| [D24-reread](D24-reread/brief.md) | D24 reread — We picked much the same poems. We disagreed on what was good enough. | second instance, same model |
| [D26](D26/brief.md) | Which tenderness | the lane's own check |
| [D26-repl](D26-repl/brief.md) | Does 疼 behave like 愛? | second instance, same model |
| [D27](D27/brief.md) | Pointer vs endings | the lane's own check |
| [D27-repl](D27-repl/brief.md) | How copying keeps a stanza open | second instance, same model |
| [D28](D28/brief.md) | Rhyme-feature ablation | the lane's own check |
| [D34-reread](D34-reread/brief.md) | Same preference, different bar for a good poem | second instance, same model |
| [D35-reread](D35-reread/brief.md) | D35 reread — Which scrolls would both readers keep? | second instance, same model |
| [D36-repl](D36-repl/brief.md) | Which count list put the sisters ahead? | second instance, same model |
| [D37-repl](D37-repl/brief.md) | How much of 歲月 is a lookup? | second instance, same model |
| [D38-reread](D38-reread/brief.md) | D38 reread — The surest stanzas survive a stricter reader | second instance, same model |
| [D39](D39/brief.md) | Whose voice is each character | the lane's own check |
| [D39-repl](D39-repl/brief.md) | The dictionary leads, but what counts as a vote? | second instance, same model |
| [D40](D40/brief.md) | The addressee | the lane's own check |
| [D41](D41/brief.md) | What she can and cannot say | the lane's own check |
| [D42](D42/brief.md) | Does she have rhetoric? | the lane's own check |
| [D43](D43/brief.md) | Poem arcs | the lane's own check |
| [D44](D44/brief.md) | Who reads the signs | the lane's own check |
| [D45](D45/brief.md) | Census at the openings | the lane's own check |
| [D46](D46/brief.md) | The ~ dial | the lane's own check |
| [D47](D47/brief.md) | Image, then person | the lane's own check |
| [D47-repl](D47-repl/brief.md) | Image, then person | second instance, same model |
| [D48](D48/brief.md) | Rhyme by echo | the lane's own check |
| [D49](D49/brief.md) | Steering her into rhyme | the lane's own check |
| [D49-audit](D49-audit/brief.md) | Steering her into rhyme | second instance, same model |
| [D50](D50/brief.md) | Is the sound sheet load-bearing? | the lane's own check |
| [D51](D51/brief.md) | Line-end sound geometry, conditional | the lane's own check |
| [D52](D52/brief.md) | Ghost words | the lane's own check |
| [D52-repl](D52-repl/brief.md) | The first 貓 can make the shortlist | second instance, same model |
| [D53](D53/brief.md) | What brings the cat, what the cat brings | the lane's own check |
| [D53-audit](D53-audit/brief.md) | What brings the cat | second instance, same model |
| [D58](D58/brief.md) | The report's hidden rooms | second instance, same model |
| [D59](D59/brief.md) | An inch of gold | second instance, same model |
| [D60](D60/brief.md) | Which age is the public daughter? | second instance, same model |
| [D61](D61/brief.md) | The tributes' fingerprints | second instance, same model |
| [D62](D62/brief.md) | The report's recordings | second instance, same model |
| [D63](D63/brief.md) | Anti-collision, replicated | second instance, same model |
| [D64](D64/brief.md) | The echo null, replicated | second instance, same model |
| [D65](D65/brief.md) | Ngrams over the family's recovered letters | second instance, same model |
| [D66](D66/brief.md) | The editing diff | second instance, same model |
| [D66-repl](D66-repl/brief.md) | The women stand out, but they aren’t most of the missing count | second instance, same model |
| [D68](D68/brief.md) | The furnished daughter | second instance, same model |
| [D68-reread](D68-reread/brief.md) | Can the furnished Daughter still carry a poem? | second instance, same model |
| [D70](D70/brief.md) | The consistency battery | second instance, same model |
| [D71-tooling](D71-tooling/brief.md) | Freeze before the first letter | second instance, same model |
| [D72](D72/brief.md) | L0H0: the character before the one she’s reading | second instance, same model |
| [D73](D73/brief.md) | L0H1 mixes the page. At 愛你。 it reads 你 by way of 愛. | second instance, same model |
| [D74](D74/brief.md) | L1H0 reads back to 愛, not 你 | second instance, same model |
| [D75](D75/brief.md) | L1H1: keeping a line break going | second instance, same model |
| [D76](D76/brief.md) | The copy gate | second instance, same model |
| [D77](D77/brief.md) | What the position tables buy | second instance, same model |
| [D78](D78/brief.md) | Layer 0 reads widely, but the stanza mark has a favorite cue | second instance, same model |
| [D79](D79/brief.md) | Does L0 n25 pass its vote for 見 to L1 n64? | second instance, same model |
| [D80](D80/brief.md) | Winter calls the moon | second instance, same model |
| [D81](D81/brief.md) | The -in family: the tilt returns, mostly in 音 君 心 | second instance, same model |
| [D82](D82/brief.md) | Why she writes 名字: the choice comes after 的 | second instance, same model |
| [D83](D83/brief.md) | Where the default 愛你 lives | second instance, same model |
| [D84](D84/brief.md) | The look-at-the-world switch | second instance, same model |
| [D85](D85/brief.md) | Old age in the window | second instance, same model |
| [D86](D86/brief.md) | Small numbers: the mask is not a weight | second instance, same model |
| [D87](D87/brief.md) | Half a key looks back | second instance, same model |
| [D88](D88/brief.md) | Greedy dreams: which refrain wins? | second instance, same model |
| [D89](D89/brief.md) | Both surviving fragments say “my name” | second instance, same model |
| [D90](D90/brief.md) | Does she know her family's lines? | second instance, same model |
| [D91](D91/brief.md) | Steering who speaks | second instance, same model |
| [D92](D92/brief.md) | Steering old and new | second instance, same model |
| [D93](D93/brief.md) | When spring comes back, what comes with it? | second instance, same model |
| [D94](D94/brief.md) | A dictionary of her own features | second instance, same model |
| [D95](D95/brief.md) | When is the next character decided? | second instance, same model |
| [D96](D96/brief.md) | Weight spectra: what can you erase? | second instance, same model |
| [D97](D97/brief.md) | Teaching by card: 我貓你 | second instance, same model |
| [D98](D98/brief.md) | The question word and the question mark travel separately | second instance, same model |
| [D99](D99/brief.md) | She places the particle. Does she pick it for the question? | second instance, same model |
| [D100](D100/brief.md) | 不愛: less likely to reach 你, not a switch to 我 | second instance, same model |
| [D101](D101/brief.md) | Her numbers: she writes 兩朵花, but does she count the flowers? | second instance, same model |
| [D102](D102/brief.md) | A strong clue for 相, a small vote for 相見 | second instance, same model |
| [D103](D103/brief.md) | The full stops drift apart, but putting them back widens the gap | second instance, same model |
| [D104](D104/brief.md) | Which copy of 我 followed 是? | second instance, same model |
| [D105](D105/brief.md) | 想你 or 想唱? Less “you” doesn’t mean more “sing” | second instance, same model |
| [D106](D106/brief.md) | A number calls for a counter before either layer runs | second instance, same model |
| [D107](D107/brief.md) | Is the sound weaker because the line is ending? | second instance, same model |
| [D108](D108/brief.md) | Picking the better poem is not the same as calling it good | second instance, same model |
| [D109](D109/brief.md) | Who comes after 疼? | second instance, same model |
| [D110](D110/brief.md) | The newest stanza mark helps, but another can do the job | second instance, same model |
| [D111](D111/brief.md) | The edit was harder to spot on equal-length displays. The same version usually won. | second instance, same model |
| [D112](D112/brief.md) | Does a jade name work on a jade scroll? | second instance, same model |
| [D113](D113/brief.md) | Which half wins depends on how loudly it gets to speak | second instance, same model |
| [D114](D114/brief.md) | Stop the loop, keep the refrain | second instance, same model |
| [D115](D115/brief.md) | The dictionary wins on the reread | second instance, same model |
| [D116](D116/brief.md) | The women’s row and 女 pick out the same shortfalls | second instance, same model |
| [D117](D117/brief.md) | Did knowing about the edit change the grade? | second instance, same model |
| [D118](D118/brief.md) | What 的 tells the Daughter about the end of a word | second instance, same model |
| [D119](D119/brief.md) | The line-break brake travels through the character after a mark | second instance, same model |
| [D120](D120/brief.md) | Familiar sounds in words she hasn’t written | second instance, same model |
| [D121](D121/brief.md) | Leaving 愛你。 open does make her say it again | second instance, same model |
| [D122](D122/brief.md) | When two earlier full stops disagree | second instance, same model |
| [D123](D123/brief.md) | Why a recent stanza break discourages another | second instance, same model |
| [D124](D124/brief.md) | The same answer twice buys a clearer echo, not a bigger copy budget | second instance, same model |
| [D125](D125/brief.md) | The copier amplifies short loops. It doesn’t have to start them. | second instance, same model |
| [D126](D126/brief.md) | After 。, these neurons mostly say “break here” | second instance, same model |
| [D127](D127/brief.md) | After 聽, the two votes really do cancel, but not every time | second instance, same model |
| [D128](D128/brief.md) | The character before winter changes who wins | second instance, same model |
| [D129](D129/brief.md) | A borrowed sound travels, even inside the next line | second instance, same model |
| [D130](D130/brief.md) | “My name” or “your name”? What changes at 的 | second instance, same model |
| [D131](D131/brief.md) | The other person, even in different words | second instance, same model |
| [D132](D132/brief.md) | Does the stanza cue survive the first word? | second instance, same model |
| [D133](D133/brief.md) | A refrain can come back without taking over | second instance, same model |
| [D134](D134/brief.md) | One scale per dictionary row is enough | second instance, same model |
| [D135](D135/brief.md) | The half that knows the better word doesn’t always win | second instance, same model |
| [D136](D136/brief.md) | Same odds, different poems | second instance, same model |
| [D137](D137/brief.md) | A second chance to copy the opening | second instance, same model |
| [D138](D138/brief.md) | The false refrain after ~喚 | second instance, same model |
| [D139](D139/brief.md) | “My” follows “my” more readily than “your” | second instance, same model |
| [D140](D140/brief.md) | Two Moons: what comes back with 歸來? | second instance, same model |
| [D141](D141/brief.md) | The first hint of 我 does more than the last | second instance, same model |
| [D142](D142/brief.md) | Does changing the line breaks amplify the old voice? | second instance, same model |
| [D143](D143/brief.md) | A delayed first flower | second instance, same model |
| [D144](D144/brief.md) | Which 我 opens the line? | second instance, same model |
| [D145](D145/brief.md) | An earlier question mark can beat a matching full stop | second instance, same model |
| [D146](D146/brief.md) | Whose voice survives a change of coordinates? | second instance, same model |
| [D147](D147/brief.md) | After 一次, a full stop or a year? | second instance, same model |
| [D148](D148/brief.md) | What the card misses in 告訴 (“tell”) | second instance, same model |
| [D149](D149/brief.md) | She copies 嗎, and reading it matters less | second instance, same model |
| [D150](D150/brief.md) | “That day” moves the ending more than “which day” | second instance, same model |
| [D151](D151/brief.md) | A full stop just after a line break fools n30 | second instance, same model |
| [D152](D152/brief.md) | The most frequent character has the longest input vector | second instance, same model |
| [D153](D153/brief.md) | A sound-alike can bring back the full stop | second instance, same model |
| [D154](D154/brief.md) | What follows 疼 when it isn't a person? | second instance, same model |
| [D155](D155/brief.md) | Can a distance-only copier sustain its own long stanzas? | second instance, same model |
| [D156](D156/brief.md) | Which assumption moves the overlap estimate? | second instance, same model |
| [D157](D157/brief.md) | Copying flips who wins most often, but not who costs most | second instance, same model |
| [D158](D158/brief.md) | More second clauses, fewer mentions of a person | second instance, same model |
| [D159](D159/brief.md) | A first 貓 fits through a shortlist of 139 | second instance, same model |
| [D160](D160/brief.md) | Did hiding the punctuation make the original poems look worse? | second instance, same model |
| [D170](D170/brief.md) | The character before `~` brings the marks back together | second instance, same model |
| [D171](D171/brief.md) | More probability for 知, but no edge over 見 after 不 or 我 | second instance, same model |
| [D172](D172/brief.md) | 不想的: more chances to stop, less likely to take them | second instance, same model |
| [D173](D173/brief.md) | The same place won, but 還 beat 的 | second instance, same model |
| [D174](D174/brief.md) | Which copy of 盈? What survives when the cues look alike | second instance, same model |
| [D175](D175/brief.md) | What a number changes in 一輪月 | second instance, same model |
| [D176](D176/brief.md) | Why 疼 loses a full stop | second instance, same model |
| [D177](D177/brief.md) | A likely next character leaves less room for sound, but the character just read also matters | second instance, same model |
| [D178](D178/brief.md) | Did the other poem help, or did the reader need a winner? | second instance, same model |
| [D179](D179/brief.md) | The older stanza marks were already helping | second instance, same model |
| [D180](D180/brief.md) | Does copying have to nominate its own winners? | second instance, same model |
| [D181](D181/brief.md) | Page counts soften the loss. Where she points changes who wins. | second instance, same model |
| [D182](D182/brief.md) | Random splits get the direction right, but reverse far less often | second instance, same model |
| [D183](D183/brief.md) | A hidden stanza break can put two equal pages out of step | second instance, same model |
| [D184](D184/brief.md) | The pointer brings 月 back; the vocabulary finishes 月兒 | second instance, same model |
| [D185](D185/brief.md) | Whose scroll when both motifs end in 兒? | second instance, same model |
| [D186](D186/brief.md) | One shared neuron helps finish 聲音 and 時候 in different ways | second instance, same model |
| [D187](D187/brief.md) | The first character carries a brake on the next break | second instance, same model |
| [D188](D188/brief.md) | More weight on the copier, not a better search for a newline | second instance, same model |
| [D189](D189/brief.md) | Familiar syllable endings mostly win at the output | second instance, same model |
| [D190](D190/brief.md) | Does a question start the same stanza clock? | second instance, same model |
| [D191](D191/brief.md) | A newline weakens the next full stop as a copy cue | second instance, same model |
| [D192](D192/brief.md) | What the copy pointer remembers before 。 | second instance, same model |
| [D193](D193/brief.md) | The pages most likely to repeat already favor copying | second instance, same model |
| [D194](D194/brief.md) | Two independent bids predict the small cost of agreement | second instance, same model |
| [anthology](anthology/brief.md) | The Moon Goes with the Boat | second instance, same model |
| [audit-1](audit-1/brief.md) | What survives a check of D01–D12? | second instance, same model |
| [audit-2](audit-2/brief.md) | Consistency audit, D13–D25 | second instance, same model |
| [audit-3](audit-3/brief.md) | Consistency audit, D26–D38 | second instance, same model |
| [audit-4](audit-4/brief.md) | Consistency audit, D39–D52 | second instance, same model |
| [explainer](explainer/brief.md) | Walk through her — The Daughter | second instance, same model |
| [synthesis](synthesis/brief.md) | The Daughter, the moon and the cat | second instance, same model |

## Not here

The weights, saved copies of other people's pages and media, model caches, logs and files over 2 MB. Some scripts need those and will not run from a clone.
