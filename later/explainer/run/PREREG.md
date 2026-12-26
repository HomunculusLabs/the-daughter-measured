# Walk through her · explainer card · 2026-12-25

Question: Can a reader follow a single printed character back to all its earlier sources, distinguish its share from the whole pointer budget, then visit the same entry in the fixed dictionary and the inferred census, in a single offline file? An instrument, not a new population estimate. SWITCH RUN. This card only, with the dispatcher’s local-only write restrictions.

Prediction and gates (before extraction):

* The stock fixed log-count inversion (D17, additive one) will give 384 entries totalling 57,330, including 1,689 stanza markers, with 貓 and 幸 at zero. Decode from the model, not D15’s count+1 column. Show on/off tags with human glosses (D15/D29, mark interpretive); offer neighbours by cosine on full input vectors and a way to browse by frequency. No tensors shipped.
* Six consecutive bare-~ stock samples, seeds 20261225 through 20261230, 80 draws each, temperature 0.85. Keep all of them verbatim, no curation. First seed also goes to poem.txt. Initial focus can select a high-share example; label the choice. I expect at least one Han occurrence with >50% matching-pointer share and another repeated Han with <10%. If not, report it; no resampling. Prompt is never scored.
* Use stock CPU load(threads=1), locked dpy job, start/end SHA-256. At each draw y, replay exact prefix. P(y) from forward before masking and temperature. Sum cached copy mass at positions holding y, divide by P(y) for the displayed share. Show total copy mass separately. Validate by re-forming vocabulary and pointer channels from a readout of the final state or an independent forward, including every same-character source. Require agreement with stock for the whole distribution within 1e-9 absolute, no lookahead, source indices strictly before the draw, conservation, and exact replay using stock mask/temperature/seed. Check that first appearances have zero share. This is probability accounting, not a latent coin flip or causal tracing.
* Deliver an offline HTML with no network dependencies. Test the actual file in a local headless browser if available: navigation, selection, filters/counts, earlier-source links, empty cases, narrow/wide layout and no remote requests. Verify receipt coverage of brief numbers and index line. No changes to shared files, weights, or repositories. Record deviations below.

## 2026-12-25 · execution notes

First extraction stopped after loading and reading the bias but before generation. Unicode name lookup raises for the newline; supply an empty default for unnamed controls. Same gates, seeds and method on rerun. The environment warns about missing NumPy; no NumPy operations are used.

Chromium's first launches failed before navigation: the run path plus its temporary socket name exceeded the Unix socket limit. Use a checked shorter /proc path to the same disposable directory inside this run. No change in evidence criteria.

Browser test correction: compare scrollWidth to clientWidth, not window.innerWidth. A vertical scrollbar makes the document narrower than the window; both dimensions are now separately checked. The first run that reached the page passed the interaction sweeps but stopped at that harness assertion. The page error count refers to DevTools (not host service diagnostics on Chromium stderr).

Presentation addition after extraction: selecting a token also indexes all its occurrences in that poem. The two-step 有 comparison in the brief is a deliberately chosen illustration noticed after extraction, not an additional test. The registered thresholds, six samples and per-prefix checks are unchanged.
