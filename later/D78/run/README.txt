D78 | Reading the layer-0 census

Run in this directory via the campaign wrapper only:
  dispatcher/dpy analyze.py --short | tee output.txt
  dispatcher/dpy verify.py | tee verify.txt

The original collection (analyze.py --compute, progress.log) wrote poems.tsv;
its sweep was stopped on timing alone. The registered --short fallback used here
scores the first 120 poems of each set (scored.tsv, progress-short.log). Keep
poems.tsv for exact receipt replay; without it the same seeds are generated anew.
For just the tables run analyze.py --report. This checks design, weights and corpus
hashes and replays the recorded checks before summarizing the cache.
report.py contains the statistics and file writers; it is imported
by analyze.py. No retraining. Expects the existing read-only lane layout with
D02 census.tsv, D21 sweep.pt, D31 kernel.py + poems.tsv + own_census.tsv, tools/common.py
and the stock model. The torch .pt cache is local only, not for publication.

census.tsv: the main index; one row per L0 ReLU, zero-based. Fresh read fields
(top_read, top_share, recall, top_support, max_mean_char, eps2 and fresh_K90) use
the pooled local maximum. D02_read is the pre-existing class defining the primary
subset. read_frozen, own_K90, fire_rate and fires_on use the D21 maximum on new
poems, i.e. the actual WRITE test moments. Characters sorted by frequency among
active positions are not the same as mean activation favourites. Fields adds and
takes give top five shares on their own signed side, not predicted next-token
probabilities. P_off_top and delta_top use probabilities, not percentages. A and B
have separate read/write labels, strongest_quarter_write uses pooled strengths,
block_narrow_rate uses simultaneous poem-block resamples. cue_A is selected using A's
top output and the largest signed contribution over A's input groups. The rest fields
are B with that current input excluded. B_net_topA_fraction_from_cue divides signed
sums and can be negative, exceed one, or be undefined; read it only with net effects.
A transfer requires a replicated narrow label with the same top character and >=50
other moments. Random deletions condition on A's target and omit the same number of
B positions, uniformly. Reverse transfer selects both target and cue on B instead.

by_char.tsv: long format, every neuron × vocabulary character (including unseen).
The input and output columns are parallel marginal summaries: output_delta is the
mean effect on the row character as a NEXT character, averaged over ALL that neuron's
own moments. It is not conditioned on that row character as an input. In contrast,
the last columns explicitly group effects on the chosen target by current character.
They are sums, not means; divide by n_A or n_B for that character to obtain a mean.
NA means no observations or undefined ratio; omitted seeds are never imputed.

directions.tsv: all writer directions for every neuron. dir_id 0 natural; 1–20
Gaussian; 21–28 other L0 columns (donor field). AB and BA prefix discovery→test.
A control replaces the original column against the same off baseline: it never
changes where or how hard the neuron fires. read_controls.tsv: matched projections
and a shuffled-label calibration. poems.tsv has NO header, columns split, seed, text
including prompt and final generated character. ⏎ = newline and ␣ = space. poem.txt
is the separate date-seeded ritual poem, verbatim apart from a terminal newline.
