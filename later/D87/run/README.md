D87: using the independent implementation

The inference dependency is NumPy plus Python's standard library. numpy_port.py and tables.py are the complete port. No Torch conversion, calls into daughter.py, learned calibration, downloads or writes are needed. This loader is specific to the registered stock F32 tensor file, checks its SHA-256, and expects that file and config.json in the given directory. The weights are not included. No installation is required here. When using the campaign dpy interpreter, execute scripts from this directory; import np_env before importing numpy_port to make the already-unpacked NumPy wheel visible if necessary. For a regular environment with NumPy installed, omit np_env.

    from np_env import np
    from numpy_port import NumpyDaughter
    m = NumpyDaughter.load(dtype=np.float64)
    cache = {}
    lp = m.forward(m.encode('~我愛你。我愛'), cache)
    raw = np.exp(lp[-1])
    copy_share = cache['copy'][-1].sum()

The result is log probabilities, not pre-softmax scores. The cache contains the four attention matrices, two post-ReLU arrays and pointer probability by source position. Do not zero id 1 in forward; generation masks it after the two channels merge. In particular, adding a word's vocabulary score to the pointer logits is not equivalent to adding its probability masses. The positional bias tables already contain very negative future scores. This frozen implementation is for unedited stock and relies on those entries for causality; a port that edits/replaces those tables should also apply an explicit future mask as the reference does. It is not a window manager, RNG or sampler.

Reproduce from this run directory:

    set -o pipefail
    dispatcher/dpy analyze.py | tee output.txt

This checks the frozen artifacts in situ, regenerates the test inputs using the local reference, compares all outputs, writes a compact set of last-row fixtures in anchors.json and saves the ritual poem separately. The printed metrics use the reference's native CPU float64 by default. For probability deltas both sets of returned logs are exponentiated in double without renormalization. MaxLogErr is in nats. MeanTV pools rows, not sequences; top-1 flips compare raw probabilities including id 1. The worstTV coordinate is the zero-based row and its largest coordinate error, not necessarily where the global maxPerr lies. The 'novel' row index is within each filtered sequence. Ablations change computation only, never tensor data. The cyclic shift negative control deliberately points to the wrong token and is not a causal sampler.

Audit trail, in order

* PREREG.md: questions, tests, thresholds, environmental note. The first dpy import found no numpy. np_env.py imports an existing cp312 NumPy wheel read-only, with bytecode writing disabled. No installation. dpy's OMP/MKL/OpenBLAS thread environment and torch.set_num_threads(1) are used because the actual Daughter.load signature only accepts folder and dtype. No common lane forward helper used.
* schema.py, tables.py, blind.py, freeze.txt: first-pass assumptions and uncalibrated results before any daughter import, followed by tensor diagnostics. To run this code again without modifying its original timestamped receipt, run dpy np_env.py with no redirection. blind.py returns probabilities, unlike numpy_port.py which mirrors the native log output. File names in gates are relative to this directory unless absolute.
* stock_api.py, diagnose.py, diagnostic.txt: only after A froze. The first diagnostic passed a Python list and the error exposed the rank lookup T = ids.shape[1]. The adapter was fixed to [batch,time] int64. No stock implementation was otherwise read before the second port froze. The seven diagnostic prompts in blind.DIAG supplied both outputs and named caches. 'Before source' for B does not mean blind to behavior or to the shape lookup.
* infer.py/grid.txt: scale and normalization alone fail. equations.py/odds.txt: subtract the copy cache scattered to token ids, take logs and remove the bias. The output dictionary with a row-constant intercept recovers the final normalized state. Transposing output.meaning instead does not fit. Unlagged QK cannot explain the cache even with score and position multipliers fitted. lag.py/lag.txt: feed cached attention to isolate normalization and ReLU. Regress position-subtracted row log odds on quarter dot products with current vs previous queries and keys; these are diagnostic tests of operation choices, not weight learning. Only current query against previous key in the first half, and current query against current key in the second half survive. Recheck using both layers in analyze.py. No fitted parameters are carried into inference.
* numpy_port.py, freeze_b.py, freeze_b.txt: second implementation frozen after the diagnostics but before full source inspection. Its two planes of partial scores are added in score space instead of explicitly assembling a shifted key. It accumulates head contributions into the residual successively (using one fixed normalized input), uses the position tables' future mask, and adds each copy column directly to the vocabulary probabilities. Stock instead forms one key, adds a head sum to the residual, hard-masks the future again, and scatter-adds into a separate buffer first. These operations need not be bit-identical. The hashes record content equality, not third-party timestamp attestation. Keep the original freeze receipts when rerunning; redirecting new runs over them invalidates the checks.
* analyze.py, output.txt: source-adjudicated test, no port changes. No novel claim about the model's training text, the JavaScript implementation or the intended design is implied by matching the local PyTorch reference.
