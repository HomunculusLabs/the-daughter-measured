# D88 | reading the map

Start with `brief.md`. `output.txt` includes the full greedy atlas. For one opening or one state, use the UTF-8 tables. The marker `~` is literal throughout; `⏎` denotes the single line-break token and `␠` denotes one space. Do not strip either from a cycle. JSON files instead contain the original characters with JSON escaping.

- `openings.tsv` — one row per prompt, raw then marked. `skip_generated` is the number of continuation tokens to skip before repeating `rotation_at_onset` forever. No prompt tokens count towards the skip. `entry_total` is the text length (prompt included) at the first on-orbit **slide page**, not the first periodic character. `proof_total` is the first repeated slide page. Destinations are motif IDs in replicate order. Blank = that secondary arm was not run for this prompt convention.
- `basins.tsv` — one row per shortest cyclic text across all regimes. `canonical` is its minimum token-ID rotation, `read_as` a display rotation. `raw` and `marked` are counts of opening types following that text under greedy decoding; the final pair of columns lists the openings themselves. Additional columns are counts of samples **after cooling** (not distinct prompts). A motif unvisited by a greedy prompt can still have a nonempty sampled basin.
- `orbits.tsv` — one row per deterministic orbit under the 64-step map. Each entry gives its first page in canonical block rotation; reconstruct the next page by keeping the final token of this page and appending `out` from `edges.jsonl`. Its return probabilities are for an uninterrupted match of the entire orbit from that page, not for the 128-token window used by prediction D. They can round to 1 in floating point.
- `samples.tsv` — every finite-temperature path, keyed by form/temperature/replicate/token ID. `first_differing_draw` is one-based vs the original greedy path, blank for identical. The independently sampled text ends at total length 257. `extra_blocks_until_entry` starts counting **there**. Zero means already on the orbit; other rows are in the indicated basin but not on the orbit. `samples.jsonl` holds the exact texts, including prompts.
- `alphabet.json`, `edges.jsonl`, `compute.log` — vocabulary and replayed deterministic transition graph with joint log probabilities of each greedy segment at 0.05 and 0.10 and minimum top-two gap (masked log-probability units before temperature). The graph also includes the initial shorter prompts. `poem.txt` is the separate lane ritual, never part of any measurement.

## Running

Use only the designated campaign wrapper in this directory. The first job regenerates the trajectories; the second builds all summary outputs from them. Both overwrite generated results. Never run them concurrently.

    dispatcher/dpy analyze.py
    dispatcher/dpy report.py

Seeds: `20261225 + 1000*arm + replicate`, zero based, with arms raw 0.05, marked 0.05, raw 0.10, raw 0.85 in that order. Each seed generates one CPU torch float64 uniform matrix, rows in token-ID order and columns in draw order. On an already computed page, a segment is reused only if all uniforms land in the recorded greedy CDF bins for that temperature. Otherwise it is generated from scratch and all choices replayed with those uniforms using stock forward. Cached keys and values never persist across a slide. Scores for analytic survival use log1p of summed exponentiated gaps, not simulated counts.

After the brief and index line exist, run `dispatcher/dpy checks.py` for the membership, graph, digest and numeric-string checks in `verify.txt`. Tooling note, 2026-12-25 EST: this last checker initially assumed identical row order in the replicate-major JSONL and condition-major TSV and stopped at their first row-order difference. It now checks uniqueness and joins on form, temperature, replicate and opener ID, checking the seed too. No trajectories, statistics or registered rules changed. The false-repeat and weakest-loop examples were added after looking at the first tabulation; they are exploratory, as are the punctuation-stripped diagnostic and Monte Carlo intervals.

The frozen model and its Python code remain in their original read-only location. The date-seeded ritual calls stock generate; T=0 in the experiment is masked argmax rather than division by zero. See `PREREG.md` for definitions and decision rules.
