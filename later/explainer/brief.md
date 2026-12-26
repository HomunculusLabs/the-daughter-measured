# Walk through her — The Daughter

Run: runs/20261225-burn-explainer · card explainer · 2026-12-25

Open runs/20261225-burn-explainer/index.html directly in a browser with JavaScript on. Only that file is needed. The model does not run in the browser. Select a generated character, follow an earlier match, or open its dictionary card. From the card, jump to another use in the saved poems. Search by character, English hint, numbered pinyin or #ID, filter by a fixed tag, and compare neighbors in the full input and fixed sheet.

## Verified

In the first poem, select 有 at step 5. The earlier 有 at step 3 supplies 85.1% of the model’s probability for 有, even though the pointer’s budget across all possible characters is just 9.1%. Now use the same-symbol strip to visit step 10. There are two earlier matches, but together they supply only 0.3% of the probability for 有. These are shares before masking and temperature. The sampler draws from the merged character distribution; it never picks a route.

All 6 consecutive stock poems are unedited: seeds 20261225–20261230, temperature 0.85, 80 draws after a supplied ~. The contrast in PREREG.md held: of 185 repeated Han occurrences, 93 had copy share >50% and 43 had <10%. Each poem opens on its strongest repeated Han example. The comparison of the two 有 steps was chosen after extraction. These examples do not estimate a population rate.

The dictionary has 384 searchable cards and 96 tag filters. Each card shows an inferred training count for its symbol. The counts sum to 57,330. The page shows subtotals for filtered cards, not individual training occurrences. Only uses in the saved poems have links to positions.

The census follows D17: round exp(bias minus minimum bias), then subtract one. The uncorrected D15 sheet includes that extra count. 貓 and 幸 both have zero inferred counts, not zero probability. The numbered readings come from D15. Tag names reflect D15, D29 and editorial interpretation; English hints are not translations in context.

## Checks

Exact stock replay: 6/6. For each of 480 draws, a second calculation of the full merged distribution and positional terms agreed with the stock prefix call within 1e-09 absolute error. The matching-source sum was zero on all 172 first appearances within poems. The weight digest matched at start and end. See the original run’s output.txt and PREREG.md. build.mjs bundles data, inline script, styles and a local OFL font subset.

The original headless Chromium test exercised all 480 step readouts, checked 1,363 matching source links against the prefix and embedded data, and followed the strongest source in each poem. It checked the prompt, verbatim mode, keyboard stepping, all 384 cards, both neighbor lists, all 96 tag filters, searches, sorts and jumps both ways between cards and poems. The selected glyph used the embedded font. No horizontal overflow at the tested widths from 320 to 1440 CSS pixels. External requests: 0. Page errors: 0. This is not cross-browser certification or an independent linguistic review.

## Reproduce locally

These are the build commands for the original explainer directory, not the verification directory. They rewrite generated artifacts; use a working copy alongside the original in the lane environment for a fresh build. Reading the finished HTML requires none of them.

    dispatcher/dpy analyze.py
    node build.mjs
    nice -n 15 node browser.mjs
    node verify.mjs

The model script needs the stock project, lane loader and D15 tables. The build uses the installed Noto Serif CJK collection and license, a C compiler, HarfBuzz subset and woff2_compress. browser.mjs writes desktop.png, mobile.png, dictionary.png and pointer.png and combines the receipts in output.txt. verify.mjs checks the packaged data, hashes and numeric citations.

## Verification

- Corrected the search claim. The 57,330 figure is an aggregate, not a searchable collection of training positions. Search looks up cards, not count values. The index now calls these per-symbol counts. The original HTML needs no change.
- Clarified the example selection and evidence boundary. The high/low contrast is in the plan; the specific 有 comparison is illustrative. The dated execution notes disclose a newline lookup fix, browser launch and layout-test fixes, and the same-symbol strip. No change to the sample, definitions or thresholds was evident. The final plan includes later notes, so its timestamp alone cannot establish the original wording before extraction.
- Independent check: runs/20261225-burn-explainer-v/output.txt. Stock generation, a separate calculation of the readout from the weights, all card counts, tags, both neighbor lists and the offline Chromium checks reproduced the reported results. Substituting the whole pointer budget for the selected character’s share failed on 480/480 draws. Omitting the census subtraction failed on 384/384 cards. These checks test the display and arithmetic, not membership in the unavailable training text.
