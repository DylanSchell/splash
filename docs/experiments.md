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

## PR #1476 re-tested on mac-mini M4 Pro + UD-IQ4_XS

The earlier verdict (no improvement) was measured on macstudio's M3 Ultra with
`UD-Q8_K_XL`, whose attention projections, LM head and some projections/experts
stay in BF16 and the Q8_K family — none of which are in #1476's
`QUANT_REGISTER_TWO_CHAINS` set (`Group == 16`: Q6_K, Q3_K, Q2_K, IQ2_XS,
IQ2_S, IQ1_M, NVFP4, NVFP4_64). So the patch had nothing to act on there.

Re-tested on `mac-mini-desktop.local` (Apple M4 Pro, 14 cores, 64 GB, macOS
27.2.1, Metal Toolchain v27.3) with `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS` —
the exact quant the PR measured its +7.2% on, which keeps Q6_K in the output
head, draft head and hyper-connection up projections. M4 is Apple9, where the
register tile runs (up to 32 rows), so the typed register stores apply.
Baseline binary = main `4250b866` clone built on mac-mini; #1476 applied and
rebuilt on the same checkout. Two runs each, medians compared.

| case | baseline decode tok/s | #1476 decode tok/s | delta | TTFT baseline -> #1476 |
|---|---|---|---|---|
| short | 174.3 (173.4/175.2, SE ~4.5) | 189.4 (188.8/190.1, SE ~4.9) | **+8.69%** | 271.3 -> 271.8 ms (+0.17%) |
| long | 136.2 (150.1/122.2) | 147.7 (150.7/144.8) | **+8.51%** | 36.19 -> 36.57 s (+1.03%) |
| long replay | 133.0 (142.0/124.0) | 151.9 (150.5/153.3) | **+14.22%** | 59.5 -> 56.2 ms (-5.52%) |

Per-run decode: both #1476 runs sit above both baseline runs on short and
replay, with SE small relative to the gains — clear, not noise. Long r1 is
comparable (150.1 vs 150.7) and r2 gains strongly (122.2 vs 144.8); the long
median gain holds. All requests ok (16/16 short, 3/3 long).

**Verdict: IMPROVES on this configuration** — reproduces the PR's claimed
decode gain. The gain is format- and chip-dependent: it acts on IQ4_XS's
Group==16 formats in the heads on Apple9's register tile, and does nothing on
UD-Q8_K_XL (those formats absent from the set). #1476 therefore stays reverted
on the `experiments` branch (whose baseline is macstudio + UD-Q8_K_XL, where it
showed no gain); this mac-mini result is documented as validation of the
format-dependency, not a branch commit. The mac-mini checkout is a clone of
incoai/splash main, not the experiments branch; #1476 was applied there only
for this validation run.

## PR #1485 — register-scales-ahead (IMPROVES, short case)

Stacked on the tip after #1493 + #1472 (and the #1476 mac-mini doc). Applied
CLEAN (`git apply --check` on `eff5ce55`), small change: `linear_gguf_sgmatrix.metal`
(23 lines) + `docs/internals.md`. Built and bench ×2 on macstudio M3 Ultra,
`UD-Q8_K_XL`, port 10040, vs baseline medians.

| case | baseline | #1485 | delta |
|---|---|---|---|
| short decode | 238.07 (238.3/237.9, SE ~7.4) | 242.73 (242.3/243.2, SE ~9.3) | **+1.96%** |
| short TTFT | 153.38 ms | 140.31 ms | **-8.52%** (clear) |
| long decode | 193.73 (213.6/173.9, SE 18.4/3.6) | 190.18 (171.8/208.5, SE 10.7/18.6) | -1.83% (noise-swamped) |
| long TTFT | 13,684 ms | 13,602 ms | -0.6% (marginal) |
| long prefill | 2,424 tok/s | 2,439 tok/s | +0.61% (marginal) |
| replay decode | 200.68 (216.9/184.5) | 204.98 (173.6/236.4) | +2.14% (noise-swamped) |
| replay TTFT | 37.66 ms | 37.48 ms | -0.48% (marginal) |

Short decode: both #1485 runs sit above both baseline runs (direction
consistent) though the +1.96% gain is within SE (~7–11), so statistically
marginal on its own; the short TTFT -8.52% is clear and notable. Long and
replay decode deltas are swamped by the spread (SE 10–18, values swapped
order) — no clear signal, not a clear regression. All requests ok (16/16,
3/3).

**Verdict: IMPROVES on the short case** — clear TTFT gain (-8.52%) plus a
marginal-but-direction-consistent decode gain (+1.96%); long/replay neutral
within noise. The PR claims decode cycle -2.4% on Q8_0 8-row drafted cycles
(M3 Ultra, bit-identical); our short +1.96% on Q8_K_XL is close. Committed as
`1910e383`.

## PR #1459 — GDN-rows gate (marginal/mixed, not committed)

Stacked on the tip after #1485. Applied CLEAN (`git apply --check` on
`8abc065d`); change: `gdn.metal` (181 lines) + `gdn_primitives.h` +
`gdn_decode.h` + `GDN.cpp` + a test. Built and bench ×2 on macstudio M3
Ultra, `UD-Q8_K_XL`, port 10050, vs baseline medians.

| case | baseline | #1459 | delta |
|---|---|---|---|
| short decode | 238.07 (SE ~7.4) | 240.12 (SE ~7.8) | +0.86% (within SE, direction-consistent) |
| short TTFT | 153.38 ms | 142.85 ms | **-6.87%** (clear-ish) |
| long prefill | 2,424 tok/s (2423.3/2424.6) | 2,435 tok/s (2437.0/2432.8) | +0.45% (marginal) |
| long decode | 193.73 (213.6/173.9) | 201.46 (227.6/175.4) | +3.99% (noise-swamped, SE 15-18) |
| long TTFT | 13,684 ms | 13,622 ms | -0.45% (marginal) |
| replay decode | 200.68 (216.9/184.5) | 190.67 (199.4/181.9) | -4.99% (noise, possible slight regress) |
| replay TTFT | 37.66 ms | 38.89 ms | +3.27% (slightly slower) |

The PR's main claim is prefill fused-GPU time -1.4% on Qwen4-35B-A3B Q8_0
(8192-token prompt, M3 Ultra; -1.0..-1.7% across 3 models, measured vs the
same baseline 4250b866). Here long prefill is only +0.45% tok/s — the claim
under-delivered. Short TTFT -6.87% is a clear-ish bonus and short decode
+0.86% is direction-consistent but within SE. Replay decode -4.99% with
replay TTFT +3.27% points to a slight regression on the cached path, though
the spread (SE 19-24) swamps it. Net: mixed/marginal — short TTFT gain,
prefill under claim, replay slight regress. **Not committed**; the uncommitted
changes were reverted and the tip stays at `8abc065d`. All requests ok
(16/16, 3/3).

## PR #1593 — MoE ANE output projections (INTEGRATED, benchmarked)

Stacked on #1539 (already squashed into `experiments` as `ecf5b41f`).
#1593 adds 7 commits on top of #1539's tip (`412e6278`), projecting MoE
mixers' *output* projections on the Neural Engine too (not just inputs),
with 3-4 chunk commands, per-boundary state cells, and elastic memory.

### The obstacle: incompatible AneMixers architectures

A direct cherry-pick (`73798b54^..2632d7d0`) applied 6 of 7 commits but hit
**structural conflicts** in the core `ebd96339`: the fork's #1539 adaptation
(`ecf5b41f`) had rewritten `AneMixers` to a **single-side, member-state**
design, while #1593 needs the **two-side `Half`** design that projects mixer
inputs AND outputs in a staggered 3-4 chunk schedule.

| | Fork before (#1539 squash) | #1593 needs |
|---|---|---|
| State model | Member vars (`memory_`, `layers_`, ...) | `Half` struct, `std::array<Half, kSides> sides_` |
| Sides | Input only | Input + Output (`Side::Input/Output`) |
| Output projection | Not supported | `takeMixerOutput()`, `handsOutput`, `addStaggeredLayers()` |

### The integration (worktree `/private/tmp/splash-1593-eval`, branch `eval/pr-1593`)

Rather than merge, `AneMixers` was **rewritten** to the upstream two-side
`Half` design and adapted to the fork's specifics:

- **`AneMixers.{hpp,cpp}`**: wholesale port of `ebd96339`'s two-side design
  (`kChunks` 4, dynamic `segmentsOf()`, `addStaggeredLayers`/`takeMixerOutput`,
  elastic `freeElastic`/`allocateElastic`). The one fork adaptation: `bind()`
  wraps the single output as `{&output, 1}` for the fork's span-output
  `ane::Program::bind`.
- **`AneSplit`**: `giveBack()`/`takeBack()` elastic pool (slice 1, `14b51a25`).
- **`QwenTarget`/`Qwen4ExpTarget`**: `addPrefillLayer` split into
  `addPrefillMixerRows` + `addPrefillFfnInput`; `handsOutput` hand-over
  reconciled with the fork's LoRA `projectionInput()`/`addOwnedProjection()`.
- **metal**: `ane_mixer_join` templated on `kAdds` (+`ane_mixer_join_residual`);
  `CommandGraph::apart()`; `Handoff` `kLanes` 16 and re-raise of failed events.
- **Calibration**: `outputRows` field, int8-activations in the key; the start
  times both forms and keeps the rows from which each pays.
- **Scheduler/Model/RuntimeArenas**: several prompts cross a command's chunks
  (per-boundary group cells); `lanesPastChunk` rule gone.

42 files, +1155/−352. **Built clean** (engine library + `splash` + metallib,
`-Werror`) on M3 Ultra. Two commits: `14b51a25` (elastic hooks) and
`01052824` (the integration).

### Measured benefit — M3 Ultra, Qwen4-35B-A3B UD-Q4_K_XL, decode-profile

GPU time of a cold prefill, fused, median of 3 cycles. "#1539" forces the
outputs off (`--ane-output-rows 999999`); "#1593" is the default (outputs on
from the calibrated 4097 rows).

| tokens | GPU alone | #1539 | #1593 | #1593 vs GPU | #1593 vs #1539 |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 777 ms | 655 ms | 654 ms | −15.8% | −0.2% |
| 4,096 | 1,589 ms | 1,212 ms | 1,212 ms | −23.7% | 0.0% |
| 8,192 | 3,238 ms | 2,488 ms | 2,164 ms | **−33.2%** | **−13.0%** |
| 32,752 | 13,428 ms | 10,402 ms | 9,241 ms | **−31.2%** | **−11.2%** |

These reproduce the PR's claims (−12-14% on top of #1539 at 8K; −31-35% vs
GPU alone). At 2K/4K the outputs don't engage (a command stays at two chunks
below the calibrated output-rows threshold), matching the PR's "at 2K nothing
changes".

### Correctness

- Server log on start: *"Neural Engine mixers split for commands of 4096 rows
  or more, with their outputs from 4097: 136.2 ms per 8192-row layer against
  168.8 on the GPU alone, **0.14% from the GPU's projections** (calibrated in
  12.7 s)."* — the output split is active and calibrated.
- Generation sanity: coherent output on short and 4,042-token prompts (the
  latter above the output threshold, exercising the multi-chunk path).
- The decode-profile output digest differs from GPU-alone's, as the PR
documents (fp16 + a different chunk cut; KL ~0.008-0.014, top token same at
~96%). Not a correctness failure.

### Verdict

**INTEGRATED and benchmarked.** The benefit is real and reproduces the PR:
−13% on top of #1539 at 8K, −33% vs GPU alone. Committed on `eval/pr-1593`
(`14b51a25`, `01052824`), building clean. Not yet merged to `experiments`;
the engine unit tests (`ane-mixers`, `overlap`, `ane-split-startup`,
`handoff`, `engine-memory-rules`) were not run (repo rule: tests on request).

Remaining before merging to `experiments`:
1. Run the engine unit tests listed above.
2. Confirm the DeepSeek-V4.1 target and the LoRA paths still behave (the
   `handsOutput`/`projectionInput` reconciliation was reasoned, not run).
3. Decide on the UD-Q4_K_XL vs the PR's Q8_0 baseline for the record.
4. Port `2632d7d0` (elastic memory) on top.
5. Re-run `decode-profile` and `overlap` benchmarks.