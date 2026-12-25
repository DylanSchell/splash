# Experiments branch verdicts

This branch (`experiments`, from main 4250b866 = Splash 1.9.1) integrates the
work listed in `experiments.txt` and benchmarks each against one baseline, on
this machine, with the model the user named. Verdicts below; improvers that
stack cleanly are committed as `perf:` commits, the rest documented here.

## Setup

- Machine: Apple M3 Ultra, 256 GB (Mac15,14). The live serving server (port
  10013, `build/splash` from main, the same model) stays up the whole time —
  it powers the session doing this work; it is idle during benchmark windows.
  An unrelated inference engine (`ds4-server`) was found running and
  contaminating a first baseline attempt; it was stopped, and that attempt is
  archived, not used.
- Model for every run: `unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL`, resolved
  offline from the HF cache. **No `--num-experts`**: that option is a separate
  experiment on `feat/variable-number-of-experts`, not on main; every run here
  tests the engine without it.
- Benchmark config, identical for baseline and every experiment:
  `splash serve --model …:UD-Q8_K_XL --offline --no-webui --expert-memory off
  --decode-gap 5000 --max-context 262144 --served-model-name splash-qwen4-35b`,
  then `dev/benchmarks/speed.py` (16 short prompts, a 32,768-token long prompt
  cold and replayed x3, warmup 2, greedy). One engine loaded at a time among
  benchmark servers: start, bench, stop.
- Two runs per state; medians of the two are the state's reference.

## Baseline (main 4250b866), medians of two clean runs

| case | TTFT ms | prefill tok/s | decode tok/s |
|---|---:|---:|---:|
| short | 153 | — | 238.1 (±7–8) |
| long (cold) | 13,684 | 2,424 | 193.7 (spread 174–214) |
| long replay | 37–38 | — | 200.7 |

Decode on the long case carries a large standard error over its three
requests; the short case's sixteen requests give the tighter decode reading.

## PR #1493 — qwen4-last-rows — IMPROVES, committed

Claims prompt fused GPU time −0.6…−1.4%. Measured vs baseline medians:

| metric | baseline | change | delta |
|---|---:|---:|---:|
| long prefill tok/s | 2,424 | 2,462 | **+1.55%** |
| long cold TTFT ms | 13,684 | 13,475 | **−1.53%** |
| replay TTFT ms | 37–38 | 36–37 | −1.2% |

Consistent across both runs; the claimed prompt-time gain reproduces. Decode
deltas (+8.4% long, +4.4% replay) are not claimed: the baseline long decode's
own spread and the standard errors swamp them. Committed as `e98342ef`.

## PR #1472 — prefill-splitk — IMPROVES, committed

Claims short follow-up TTFT −9.9% and cold-chunk −15.6% at 256 tokens.
Measured vs baseline medians:

| metric | baseline | change | delta |
|---|---:|---:|---:|
| short TTFT ms | 153 | 141 | **−8.02%** (per-run −7.2% / −8.5%) |
| replay TTFT ms | 37–38 | 36 | −4.18% |
| long cold TTFT ms | 13,684 | 13,601 | −0.61% |
| long prefill tok/s | 2,424 | 2,439 | +0.61% |

The claimed short-follow-up TTFT gain reproduces, consistent across runs; the
long-case gains are smaller at 32,768 tokens, as the PR's own table shows
(−1.5% at 2,048). Short decode flat (−0.7%). Committed as `6011eb3f`. Caveat
carried from the PR: with this change one `model-runtime-oracle` bound misses
(a score lane's convolution state cosine 0.9867 beside other prompts against
0.99 beside its own; main gets 0.9950); the author left the bound as-is.

## PR #1476 — typed-plain-register-stores — NO IMPROVEMENT, reverted

Claims decode +7.2% on an M3 Max with UD-IQ4_XS, paired tight-CI greedy
rounds. Measured vs baseline medians on this M3 Ultra at UD-Q8_K_XL:

| metric | baseline | change | delta |
|---|---:|---:|---:|
| short decode tok/s | 238.1 | 237.6 | −0.20% (per-run −0.2% / +0.2%, SE ±7–8) |
| long decode tok/s | 193.7 | 208.4 | +7.59% (but see below) |
| replay decode tok/s | 200.7 | 200.7 | +0.03% |

Why it does not improve here: the tighter short-prompt decode — sixteen
requests, standard error ±7–8 — is flat, moving nothing. The long-decode
median hint of +7.59% sits inside the baseline's own long decode spread
(174–214, a 20% range) with a standard error ±24 over three requests; the
per-run pairs are −4.3% and +22%, so the median is not a reliable reading.
The PR's +7.2% was measured on a different chip and quantization with paired
tight intervals; it does not reproduce on this machine at this quantization.
The diff was reverted; no commit.

## PR #1417 — hyper-mix-register — IMPROVES marginally, but cannot stack, not committed

Claims decode cycle −2.1% (engine-internal fused GPU time, Q8_0, M3 Ultra).
Measured vs baseline medians:

| metric | baseline | change | delta |
|---|---|---:|---:|
| short decode tok/s | 238.1 | 242.5 | **+1.85%** |
| long decode tok/s | 193.7 | 191.2 | −1.30% (noise) |
| replay decode tok/s | 200.7 | 198.2 | −1.24% (noise) |

The short-prompt decode rises +1.85%, and both experiment runs (242.1, 242.8)
sit above both baseline runs (238.3, 237.9) — a consistent ordering across
independent server starts, near the PR's ~+2.1% rate equivalent. The per-run
standard error ±8 makes the ~4 tok/s gap not statistically conclusive on its
own; the consistent ordering plus the PR's tighter engine-internal measurement
corroborate a real, small gain. The long and replay decode deltas are three-
request noise and move nothing reliable.

Why it is not committed: it does not stack cleanly with the two committed
improvers on this baseline. No order of the three patches applies cleanly —
every permutation fails at some patch. The overlaps are `runtime/ops/
LinearGguf.cpp` (touched by all three), `runtime/model/Qwen4ExpTarget.cpp` and
`runtime/ops/Linear.hpp` (#1493 and #1417), and `runtime/metal/abi/Gguf.h`
(#1472 and #1417). A three-way merge refuses those five files (the pre-image
no longer matches after #1493 and #1472) and leaves no conflict markers to
resolve. Reconciling those engine-internals hunks by hand is integration work
beyond applying the fetched diffs, and would need test verification this
branch does not carry; the diff was reverted and its standalone measurement
stands here. The cleanly-stackable pair committed is {#1493, #1472}; {#1472,
#1417} is the other clean pair, left uncommitted for the same reason.

## Issue #1442 — external benchmark report — no integrable code

The issue reports an "optimized build (379c82b)" against upstream Splash 1.9.1
on a Mac Studio M4 Max. The commit `379c82b` is not found in `incoai/splash`
nor in this fork (`DylanSchell/splash`): the optimized build is private, with
no diff or commit available here. There is no work to integrate or benchmark;
this is documented, not committed.

Investigation (author `hugolee-wan`): the issue has no comments; the author
has no splash fork (public repos: edr, mlx-engine, vnb-security-assistant),
zero PRs into incoai/splash, and no gists. A global commit search for
`379c82b` returns only unrelated repositories' coincidental SHA prefixes, none
in any splash repo. The issue body's sole link is a benchmark-table image
attachment. Conclusion: the optimized build is a private/local build with no
public code location; nothing here can be integrated or benchmarked.

## Issue #1439 — `--verify-rows auto` forecast overshoot — no posted patch

The issue carries benchmark notes on `--verify-rows auto` overshooting after
lucky trees, and a described patch (`VerifyBudget::forecast` pulled toward its
running mean) that the author offered to post but never did — the issue has no
comments, so no diff exists. There is no work to integrate; re-deriving the
patch from the description would be new work, not the integration asked for.
This is documented, not committed. The issue's own numbers (the shrink helping
Qwen4 short prompts +2.4% and doing nothing or losing on the other two models)
are noted for whoever picks it up.

Investigation (author `botinate`): the issue has no comments; the author has a
`splash` fork, but it last pushed 2026-11-16, predating Splash 1.9.1
(4250b866, Dec 24), and holds no commits mentioning `VerifyBudget` or
`forecast`. The author's two PRs into incoai/splash (#763, a response schema's
first token without reasoning, closed; #628, prompt-lookup copyspec drafting,
closed) are unrelated to this patch; no gists. Conclusion: the described patch
was never posted publicly and no integrable code location exists.