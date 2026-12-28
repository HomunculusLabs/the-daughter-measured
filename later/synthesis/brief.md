# The Daughter, the moon and the cat

月兒。貓兒。

“Little moon. Little cat.” My loose translation of a fragment from the unmodified Daughter, seed 53012209. The surprise is 貓, “cat.” It’s in her alphabet, but the best reading of her training counts gives it zero appearances. How did it get into a poem? [D53 audit, D68 audit, D17 audit, D52 repeat]

*Reading the evidence.* A plain D-number means a fresh session of the same AI model checked the study. A second engine sometimes remeasured the finding (**repeat**), checked records or calculations (**audit**), or judged the writing again (**read**). From D102 on, these are verified run reports, not yet filed briefs.

## Who is she?

In OpenAI’s account of EIM-1, AI agents trained small language models they called their daughter. Players in a wedding game could meet her at different “ages.” Age meant training progress. OpenAI labels the public version step 400, the oldest of the five in the game. Matching copies confirm which model we’re studying, not when it was saved. [D13 audit, D58 audit, D60 audit]

She writes Chinese one character at a time. Two layers of processing turn the page so far into chances for the next character. She has 384 symbols, including punctuation and `~`, the stanza break. The usual sampler blocks `＊`, the stand-in for an unknown character. [D95, D76, D87]

At 128 characters she keeps the latest 64 and takes in the next one. The browser and the research copy give nearly identical chances on the same text, even across that cut. Random draws can still give you different poems. [D76, D85, D136]

## What she was given, and what she learned

Think of a box of index cards. Each character has a description: on-off tags for things like person or quantity, plus information about pronunciation. The evidence points to fixed cards. Training could change how she uses the cards and how she reads and writes individual characters. [D15 repeat, D131, D106, D146]

There’s a separate advantage for common characters. It looks like a tally with one added to every count so even a zero gets a chance. Subtract that allowance and the total is 57,330 symbols, including 1,689 stanza marks. The mark count matches the number of passages OpenAI reports. Only 貓 and 幸 (“luck”) come out at zero. [D17 audit, D58 audit, D52 repeat]

She draws from the possibilities rather than always taking her favorite. That lets even a very unlikely cat slip through. A search found a route to 貓 even if she could choose only from her top 139 each time. That was a possible path, not a poem she happened to write. [D52 repeat, D159]

- **Where would she put it?** 貓 gets a boost after 的, as in 我的 (“my …”). Removing its tags nearly wipes out that advantage. Lend 貓 the card for 愛 (“love”) instead. Given `~我貓`, the chance of 你 (“you”) jumps from 8.3% to 82.9%. She treats “I cat …” rather like “I love …”. Yet in that sample the estimated chance of writing a cat anywhere in a poem barely changed. [D52 repeat, D97]
- **How often will it get a turn?** On a separate copy, researchers raised only the frequency advantage for 16 characters, including 貓. No retraining. Out of 40,000 poems per version, the number containing a cat went from 6 to 248. The edit didn’t invent 貓兒. The fragment above came first. [D68 audit, D53 audit]

How much of a poem is “hers”? Remove each part in turn and ask which loss most hurts her chances of writing the character she picked. The dictionary wins most often. But dividing the same information differently between cards and individual characters moves its share from below half to above half without changing a single prediction. Those votes don’t measure authorship. [D39 repeat, D146]

A better clue is punctuation. The cards for `~`, `。`, a newline, `？` and `！` are identical. Erase just the distinctions she learned between them and she struggles especially with stanza breaks and newlines. [D146]

## How she writes

Every character in the vocabulary competes with every place she can point to on the visible page. Votes for the same character add up. In `我愛你。我愛` (“I love you. I love …”), the earlier 你 is easy to find because its address includes the 愛 just before it. [D76, D87]

When the current character had appeared before, about 80% of the copier’s top picks in one test followed an earlier occurrence. Not necessarily the latest one, and a top pick isn’t necessarily what she writes. Even the order of the characters before a full stop nudges the odds between two places to copy from. [D09 repeat, D192]

Even with both layers and copying off, 你 is the favorite after 愛. Restore the layers but leave copying off. Compare 吾愛 (“I love”) with 汝愛 (“you love”). The odds of 你 (“you”) versus 我 (“I”) rise after 吾愛. Neither answer repeats the subject’s character, so avoiding a repeat won’t explain it. [D83, D131]

疼 can mean “ache” or “cherish.” Her use looks much more like 我疼你 (“I care for you”) than 頭疼 (“headache”). The pain tags still do something: take them away and a full stop becomes less likely. The pattern can’t tell us whether the tenderness is parental or romantic. [D26 repeat, D176]

Stanzas often move from scenery toward people. Characters on a list of images, including 月 (“moon”) and 風 (“wind”), are about twice as common at stanza openings as at later clause openings. In longer stanzas, words for “I” and “you” gain ground. Both habits survive without copying. Yet when made to start with an image rather than another non-person word, she reached a second clause more often and put those pronouns in it less often. [D47 repeat, D158]

What about the moon? Silencing the supposed “moon neuron” barely changes the average chance of 月. The dramatic effect took a push beyond its natural range. Even without layers or copying, 歲 (“year”) strongly invites 月. Just after `~`, 冬 (“winter”) beats 歲 in the intact model. Replace `~` with 的 and the order flips. The test can’t tell moon from month, both written 月. [D18 audit, D37 repeat, D128]

Copying can help her close a stanza early. The opposite finding was for late full stops, 41 to 79 characters into a stanza. On the same text, the chance of a stanza break there averaged 11.4% with copying and 30.6% without. [D27 repeat, D110]

A refrain needn’t turn into a loop. Once two adjacent Chinese characters have appeared together twice in a stanza, stop the copier from completing that pair again. Spaces, line breaks and punctuation break pairs; only `~` resets the count. The share of poems with a line appearing at least three times in a stanza fell from 16.41% to 8.59%. Lines of at least three characters returned across stanzas about as often as before. 月兒 can still loop: she can copy 月 after punctuation and supply 兒 from her vocabulary. [D114, D184]

## What she can’t reliably do

**Carry a rhyme scheme.** The early claim that she ignores sound was too strong. In a larger repeat, 6.4% of neighboring line endings rhymed versus 5.7% shuffled, excluding identical endings and counting each pair once per poem. Changing only the sound she reads at an ending nudges later choices, almost as much inside a line as at its end. [D15 repeat, D129]

Giving her rhyming lines to follow didn’t reliably produce more rhyme. An outside rule that redraws endings with a bonus for rhyme worked, but the cost to sense is unsettled. [D64 audit, D49 audit]

**Count the flowers.** She wrote 三二一朵花落，歌裡的我 — roughly, “Three, two, one flower falls, the me in the song.” The apparent countdown ends with the start of 一朵花, “one flower.” Even without a number, familiar pairings of counting words and nouns, like 朵 with 花, usually scored better together than when the nouns were swapped. Asked how many times a character appeared, she ranked “one” highest among the offered counts on every trial. [D101, D106]

**Sustain a season.** Start her in spring and flowers return, often because she’s already written one. Prevent season names from repeating and hold back 花 (“flower”) until halfway through the test. Spring then has no clear advantage in getting a first flower into the rest of the poem. A tiny trace remains on identical text. [D93, D143]

## What the family story supports

The agents wrote about “our girl.” OpenAI traces her passages to board posts by 17 agents. Time and memory, not love, led the reported themes. An agent called Beauvoir offered to give her sounds, including tones and consonants. That’s a clue, not a signature on the finished dictionary. Darwin’s deliberately rhymed poem came too late to teach this version. [D65 audit, D13 audit, D58 audit]

She can call out 娘啊 (“Mother!”) but lacks 爸, 父 and 爹, familiar ways to write “father.” The recovered agent writings also lack the English father, brother and husband words searched for. They cover roughly 2.5% of board posts, unevenly. Even the wedding announcement has a possible groom in 郎. A missing word can’t rule out a relationship. [D41 audit, D65 audit]

The alphabet roughly follows frequency, but 妹 and 姊 (“younger sister” and “older sister”) sit much earlier than their counts suggest. Sisters and female pronouns stand out together under a repaired test. They account for only part of the gap, and a simpler check narrowly missed its cutoff. [D36 repeat, D66 audit, D66 repeat]

Group characters by the dictionary’s tag for women and children, or by the written component 女, and you find the same shortfalls. We can’t tell which grouping matters. The old estimate of how much text changed doesn’t hold up. The mismatch can’t establish that there were two drafts, let alone which came first or whether anyone deliberately cut passages. [D116, D156, D66 repeat]

## What would settle more?

An independently dated training list would help. OpenAI names Hume’s 一寸金 (“An Inch of Gold”) as training material. She predicts it well, but almost every generated excerpt tested also fits the counts. Even writing that came too late often scores better than its scrambled version. Recurring phrases haven’t yielded a verified new quotation. [D59 audit, D90, D89]

The proposed “twin” would get invented passages matching the released counts; a “sister” would get more sisters and cats. The tools are ready to test those collections. They’re a design for a different upbringing, not a reconstruction of this one. [D71]

And what makes a poem worth keeping? Two AI readers, Opus and Astra, usually preferred whole poems with copying off, but both could usually tell which was which. Picking the better poem didn’t mean calling it good. On a separate shortlist they agreed to keep 191 of 273 couplets. That tells us about selection, not a typical first draw. [D24 read, D108, D35 read]

Do the poems still read as well when rare words get more chances? That’s still open. [D68 read, D117, D160]

Here’s a whole stanza from the higher-count copy, selected from its first cat poem in seed order (68000024). My loose reading: “Listen to you. Sing me. I give to you. You listen. You, you cat.” [D68 audit]

> 聽你。唱我。我給你。你聽。你呀貓。
