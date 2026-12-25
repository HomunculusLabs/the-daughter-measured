# PREREG — D01: copy circuit vs stanza boundaries

Tick: 20261223-224632 EST (first tick; also the lane's test-fire).
Queue item: D01 — "over ≥20 poems, how does the total copy budget behave as a function of
distance to the previous/next `~` marker?"

## Question
Does the total copy budget (probability mass routed to the pointer/copy branch rather than
the vocabulary branch) depend on where we are inside a stanza — collapsing right after a
`~` (fresh stanza, little worth copying) and peaking mid-stanza?

## Prediction (as queued, made operational)
- (a) collapse: mean copy budget at pos_in_stanza 0 and at 1 are BOTH below the corpus-wide
  mean copy budget.
- (b) mid-stanza peak: among positions 2..15 with n ≥ 30 samples, the maximum bucket mean
  is ≥ 1.3× the pos-0 mean, and the argmax position lies in 2..15.
- Verdict: supported = (a) and (b); partially supported = (a) only; refuted = pos-0 or
  pos-1 mean ≥ corpus mean, or the profile is flat (every bucket mean with n ≥ 30 within
  ±10% of the corpus mean). "No structure found" is a valid outcome and will be reported
  as such.

## Method
- Corpus: 24 poems (≥20 required), `generate(prompt="~", n=80, temperature=0.85)`,
  deterministic seeds 1..24. CPU only, float64, `torch.set_num_threads(4)`, one process.
- Copy budget at generation step s := `cache["copy"][0, -1].sum()` (sum of the pointer
  softmax slice over window positions) — same definition as evening-1's "mean copy budget
  0.35". Computed by replicating `Daughter.generate` step-for-step with a cache dict
  (cache only records; computation identical). Determinism check: texts for seeds 1–3
  must match `common.poem()` exactly, else the run aborts.
- Geometry (poem position p = 1..80 for generated chars; full[0] = prompt `~`):
  - pos_in_stanza(p) = (p−1) − (last `~` index ≤ p−1). 0 = first char after a `~`;
    a `~` terminator itself lands at pos = stanza length.
  - dist_to_end(p) = next `~` index − p (≥ 1), for non-`~` chars that have a later `~`;
    censored otherwise (poem truncated mid-stanza). Terminator `~` steps are tallied
    separately, not forced into either profile.
  - No window slide occurs (window ≤ 81 < 128), so poem positions and window positions
    coincide; D10 owns slides.
- Reported: overall mean copy budget; terminator vs non-terminator means; mean copy by
  pos_in_stanza (0..15 individually, 16+ pooled; mean and n); mean copy by dist_to_end
  buckets 1–2 / 3–4 / 5–7 / 8–12 / 13+ (mean and n); censored count; stanza-length
  distribution (count, mean, median, max, truncated-stanza count); verdict per the rules
  above. Every number quoted in the brief must be greppable in output.txt.

## Deviations
- None at preregistration time. (Deviations, if any, get a dated section appended below;
  never silent edits.)
- 2026-12-23 22:50: first execution crashed at import (LANE resolved one dirname short;
  ModuleNotFoundError). No analysis ran, no numbers were produced. Fixed the path only —
  methodology unchanged — and re-ran.
