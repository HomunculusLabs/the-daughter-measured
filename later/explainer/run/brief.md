# Walk through her — The Daughter

Run: runs/20261225-burn-explainer · card explainer · 2026-12-25

Open index.html directly in a browser with JavaScript on. Only the HTML is needed. The model does not run in the browser. Select any generated character, follow an earlier match, or open its card. From the card, jump to another occurrence. Search by character, English hint, numbered pinyin or #ID, filter the fixed tags, and compare neighbors in the full input and fixed sheet.

## Verified

On the first page, 有 at step 5 gets 85.1% of its probability from the earlier 有 at step 3. Across all possible characters the pointer has only 9.1% of the probability at this step. Try 有 again at step 10: now there are two earlier matches, but together they account for only 0.3% of its probability. The same-symbol strip lets you jump between those steps. The sampler draws from the merged distribution; it never picks a route. Copy share describes the split before masking and temperature.

All 6 consecutive stock poems are unedited (seeds 20261225–20261230, temperature 0.85, 80 draws from ~). The registered contrast held: of 185 repeated Han occurrences, 93 had copy share >50% and 43 had <10%. The initial selections are deliberately the strongest repeated Han examples per poem. These examples do not estimate a population rate.

All 384 entries, 96 fixed tags and 57,330 inferred training occurrences are searchable. The census follows D17, not the uncorrected D15 sheet. The bias inversion is rounded exp(bias minus minimum bias) minus one. 貓 and 幸 both have zero counts, not zero probability. Tag names and pinyin follow D15 with D29 label revisions; short English glosses are editorial aids, not translations in context.

## Checks

analyze.py used the dispatcher’s dpy launcher. Exact stock replay: 6/6. For each of 480 draws, a second calculation of the full merged distribution and positional terms agreed with the stock prefix call within 1e-09 absolute error. The matching-source sum was zero on all 172 first appearances. The weight digest matched at start and end. See output.txt and PREREG.md. build.mjs bundles the data with inline script, styles and a local OFL font subset. 

Opened the actual file offline in headless Chromium. Exercised all 480 step readouts, checked 1,363 matching source links against the prefix and the embedded data, and followed the strongest source in each poem. Checked the prompt, verbatim mode, keyboard stepping, all 384 cards, both neighbor lists, all 96 tag filters, searches, sorts and jumps both ways between cards and poems. The browser confirmed that the selected glyph used the embedded font. No horizontal overflow at the tested widths from 320 to 1440 CSS pixels. External requests: 0. Page errors: 0. This is a Chromium test, not cross-browser certification or an independent linguistic review.

## Reproduce locally

Run from this directory in the lane environment, in order:

    dispatcher/dpy analyze.py
    node build.mjs
    nice -n 15 node browser.mjs
    node verify.mjs

The model script needs the stock project, lane loader and D15 tables. The build uses the installed Noto Serif CJK collection and license, a C compiler, HarfBuzz subset and woff2_compress. No installation is needed to read the HTML. browser.mjs writes desktop.png, mobile.png, dictionary.png and pointer.png, then appends browser receipts to the combined output.txt. verify.mjs checks the packaged data, hashes and numeric citations. The corpus itself is not available; these counts are inferred from a bias convention and cannot identify individual training passages.
