D71 — writer handoff | synthetic counterfactual only

Authority: the complete D69 file SHA-256 720526176878fc385f6ecbddf7ec1aa78cedf0c8b4cabc22e7fa8b64fe2be9ca. Wait for MANIFEST.sha256 and a successful integrity check by dispatch. No corpus was commissioned by this tool build. Keep writing out of this directory. For a future training decision the only base is fresh stock, never the furnished fork. No training is authorized here.

Dispatch gives each independent writer exactly STYLE.md, vocab.json (ordered, includes ~ and the non-writable ＊), WORDS.txt or the equivalent collocations.tsv lookup, this instruction, and its assigned batch file. Use this same prompt for each assignment. Do not open ref/, outputs, prior drafts, the stock sampler, project materials, or any other lane. Zero raw anchors shown. No sharing drafts. Work from the card's semantic situation, not from a retrieved example. Read STYLE.md first.

Assignments are in batches.tsv. cards/batch-01.jsonl through cards/batch-60.jsonl are the S half reserved for Astra: 60 batches × 60 = 3,600 opportunities. This is the ceiling, NOT a pool by itself. complement/ has equally many fresh cards, odd batches Opus and even Neon. Never backfill missing engines with another Astra session. twin/ has its own matching three decks, separate from S. reserve/ in each arm is optional predealt non-Astra top-up for attrition. T is the training-census control. Use T first for validation. Each pool must admit at least 6,756 eligible passages from at least three engines. Astra supplies at most its half of the pool; EVERY engine is capped at 50% of the pool and of every final corpus (844 of 1,689). Different accounts, temperatures, and sessions are not new engines. Future repair decks SX or TX use Opus, Neon, Fable in repeating order. No blind reader may write for the corpus being judged.

What to write, exactly

Work in your own assigned run directory. For one batch produce <prefix>.raw.jsonl, e.g. SA01.raw.jsonl. UTF-8 without BOM, Unix LF after every record. Exactly 60 JSON objects in card order. Each object has exactly these three string fields:

    id      copy the entire card id unchanged, e.g. SA01-01
    text    one newly written original traditional-Chinese passage, ending in exactly one ASCII ~
    gloss   a short separate English statement of who does what, for the editor; never enters training

Do not write the labels above into the file as lines. No markdown, blank lines, header in the raw staging file, extra fields, card metadata in text, or literal ＊. In JSON encode an internal line break as \n on the same physical line. Do not trim, transcode variants, or patch a line mechanically. The text must be 12–80 Unicode code points INCLUDING its final ~, at least six Han. No leading punctuation, adjacent punctuation, padding, four-character stutters, mixed forms of you, or final dangling comma. Internal single spaces and newlines cost a token each. Natural OOV Han only, maximum 15% of all tokens; aim roughly at oov_hint. Opportunities are optional even in repairs. Refrain true requests a repeated element with movement. Theme and independence matter more than the suggested move. No shared names or plot. Card seeds fix the planning draw; don't pretend to seed your engine if the interface cannot. Record actual model and settings (including 'provider defaults; no sampler seed exposed' if true).

In your own run directory, use these commands with real values. Choose a different prefix, card path and engine for each assignment. Never write into $F. Use the queue wrapper for all jobs. Lint is local only; no outputs from a reader are shown. Rejects can stay in a stamped submission for the central rejection log. Preserve rejected drafts in your lane; only a new whole passage can replace a failed draft before submission. Do not submit multiple versions of the same card.

    F=runs/20261225-burn-D71-tooling
    D=dispatcher/dpy
    $D "$F/admit.py" lint "$F/cards/batch-01.jsonl" SA01.raw.jsonl
    $D "$F/admit.py" stamp "$F/cards/batch-01.jsonl" SA01.raw.jsonl astra "$MODEL_VERSION" "$ACTUAL_SETTINGS" --attest-independent-stock-free > SA01.jsonl

Set MODEL_VERSION and ACTUAL_SETTINGS explicitly; attest only if true. Submit the stamped SA01.jsonl (one generated provenance header + the 60 original rows), not the raw scratch file. Check exit status, never deliver empty redirected files. No side-channel calls, public posting, weight access or use of any stock/fork writing in any phase. Dispatch, not the writer, handles admission, independent reading, and packing.
