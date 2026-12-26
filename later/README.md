# The hub: everything since D38

Added 25 December 2026. One folder per result: `brief.md`, `run/` (plan, scripts, stored output) and, for the newest batch, `check/` (the checker's verdict and reruns).

**How far to trust it.** The newest results were written by gpt-6.3-astra lanes and checked by a second instance of the same model. That is not an independent reader, and none failed outright, so read "checked" as "rerun and proofread", not "refereed". Where the checker asked for fixes, the brief here is the corrected one, and `run/` holds the original outputs. These folders have **not** been through `tools/verify_l0.py`'s number check, which covers only `briefs/`. Unlike the older runs, files here are not exact copies: names, internal links and machine paths were replaced.

## Start here

- [Walk through her](explainer/run/index.html): an offline page to explore her dictionary, pointer and poems. Download it and open it in a browser.
- [Her anthology](anthology/brief.md): curated poems. **Not checked yet.**
- [Steering who speaks](D91/brief.md): push her input toward 我 and she favours 你.
- [Greedy dreams](D88/brief.md): all 384 one-character openings end in 32 loops.
- [Where 愛你 lives](D83/brief.md): one head carries most of the 我/你 switch.
- [Small numbers](D86/brief.md): she survives int8 once a masking trap is avoided.
- [A blind re-read](D24-reread/brief.md): the preference for poems without copying came out again, but few poems read well on their own.
- [Sister-corpus tooling](D71-tooling/brief.md): rules and gates for a synthetic corpus. No corpus has been built and nothing was trained.

## All of it

| folder | title | checked by |
|---|---|---|
| [D02-repl](D02-repl/brief.md) | A favourite is not a detector | second instance, same model |
| [D07-repl](D07-repl/brief.md) | Effective dimensionality with the wrong history | second instance, same model |
| [D09-repl](D09-repl/brief.md) | What follows a repeated character? | second instance, same model |
| [D15-repl](D15-repl/brief.md) | The rhyme is there. Is it an answer? | second instance, same model |
| [D24-reread](D24-reread/brief.md) | D24 reread — We picked much the same poems. We disagreed on what was good enough. | second instance, same model |
| [D26](D26/brief.md) | Which tenderness | the lane's own check |
| [D27](D27/brief.md) | Pointer vs endings | the lane's own check |
| [D27-repl](D27-repl/brief.md) | How copying keeps a stanza open | second instance, same model |
| [D28](D28/brief.md) | Rhyme-feature ablation | the lane's own check |
| [D34-reread](D34-reread/brief.md) | Same preference, different bar for a good poem | second instance, same model |
| [D35-reread](D35-reread/brief.md) | D35 reread — Which scrolls would both readers keep? | second instance, same model |
| [D38-reread](D38-reread/brief.md) | D38 reread — The surest stanzas survive a stricter reader | second instance, same model |
| [D39](D39/brief.md) | Whose voice is each character | the lane's own check |
| [D40](D40/brief.md) | The addressee | the lane's own check |
| [D41](D41/brief.md) | What she can and cannot say | the lane's own check |
| [D42](D42/brief.md) | Does she have rhetoric? | the lane's own check |
| [D43](D43/brief.md) | Poem arcs | the lane's own check |
| [D44](D44/brief.md) | Who reads the signs | the lane's own check |
| [D45](D45/brief.md) | Census at the openings | the lane's own check |
| [D46](D46/brief.md) | The ~ dial | the lane's own check |
| [D47](D47/brief.md) | Image, then person | the lane's own check |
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
| [audit-1](audit-1/brief.md) | What survives a check of D01–D12? | second instance, same model |
| [audit-4](audit-4/brief.md) | Consistency audit, D39–D52 | second instance, same model |
| [explainer](explainer/brief.md) | Walk through her — The Daughter | second instance, same model |
| [anthology](anthology/brief.md) | The Moon Goes with the Boat | not checked yet |

## Not here

The weights, saved copies of other people's pages and media, model caches, logs and files over 2 MB. Some scripts need those and will not run from a clone.
