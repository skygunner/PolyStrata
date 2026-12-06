# Qwen4-35B-A3B: the strata and strata-poly engine routes, measured

[中文版](QWEN4_ENGINE_PATHS.zh-CN.md)

This page compares the two implementations that now exist for Qwen4-35B-A3B (`qwen4exp`):

- **This branch** ([PR #430](https://github.com/simplexai-labs/PolyStrata/pull/430), `qwen4-35b` @ `52c562ff0`):
  the model adapted to the existing **strata engine path** — the `strata` binary built with
  `-DSTRATA_GEOMETRY=q4_lite`, a preprocessed trunk view and native pack, an external Q8_0 MTP drafter
  runtime, and a fixed `--spec 2` verify window. The adaptation itself is described in [QWEN4.md](QWEN4.md).
- **Upstream main** (@ `df2c3ff30`): a native Qwen4 implementation on the **strata-poly engine**
  (`engine/src/poly/qwen4.cpp`), reading the published two-shard GGUF directly, drafting with the MTP block
  embedded in the file, and choosing the verify window per round with an adaptive policy.

Both repositories contain both engine families; what differs is which one serves Qwen4 and how the model is
prepared for it. This page records the route differences and a same-box measurement snapshot. **It does not
claim that either route is better.** Upstream's implementation is evolving (for example
[#440](https://github.com/simplexai-labs/PolyStrata/pull/440), PLE row-by-row O_DIRECT reads, is open, and
BasinKV sparse KV offload has landed), so its numbers can move. All measurements here are one RTX 3080 Ti
12 GB (sm_86), 46 GB RAM, Linux, CUDA 12.8, one request at a time, Unsloth UD-IQ4_XS — the same published
GGUF files on both routes.

## The two routes

| Aspect | This branch (strata route) | Upstream main (strata-poly route) |
| --- | --- | --- |
| Engine binary | `strata` (`-DSTRATA_GEOMETRY=q4_lite`) | `strata-poly` |
| Qwen4 code | `engine/src/program/generate.cpp`, `engine/src/split/`, `engine/src/core/layer.cpp` adaptations | `engine/src/poly/qwen4.cpp` / `.cu`, native `qwen4exp` forward pass |
| Model loading | 40-layer trunk view (`tools/qwen4_split_gguf.py`) → native pack (`tools/iq_pack.py`), passed as `--pack` / `--native` | published 2-shard GGUF mmap'd directly (`--model`), no repack |
| Fused projections | split into separate tensors **by quantized byte rows** (no requantization) | read natively in fused form (`attn_qkv_gate`, `ssm_beta_alpha`, `*_down_inject`) |
| PLE n-gram table | published shard 2 passed separately as `--ple-gguf` | read by the poly engine from the published shard; [#440](https://github.com/simplexai-labs/PolyStrata/pull/440) (open) reworks this to row-by-row O_DIRECT reads |
| Expert profile | `tools/make_profile.py --n-layer 40` → `expert-profile.bin` | setup preparation → `expert-profile.txt` |
| MTP weights | separate Q8_0 sidecar (`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`, 1.87 GiB) → drafter runtime (`tools/mtp_qwen4_rt.py`), passed as `--mtp`; costs 907 MiB VRAM after the trunk-vocab dedup (1,938 MiB before it) | `blk.40` embedded in the published UD file: Q5_K matrices, F32 norms, BF16 indexer; loaded automatically, no flag |
| MTP attention | indexer/QSA path **implemented** — the sidecar's `blk.40.indexer.*` converted, block scores → top-k → selected cells; `STRATA_MTP_INDEXER=0` keeps the dense approximation ([details](QWEN4.md#the-mtp-drafters-indexer-mtp-qsa)) | indexer/QSA path retained (`blk.40.indexer.*` loaded like a trunk attention block) |
| Verify window | `--spec 2` fixed cap; `--spec-min-p` stays `0.0`; suffix drafter available | no `--window` → the engine resolves a default cap of **8** for this model (GDN recurrent state, `snaps_spread()` true because `full_snaps_` is only set on the DFlash2 path); the adaptive `DraftPolicy` then picks the size per round |
| KV / RAM | `--kv-grow`: KV allocated only for cells reached | `--conversation-cache-mib auto` (8 GiB, up to 4 parked conversations here); BasinKV offload available but not enabled in the measured config |
| Sampling default with MTP | Qwen4 (`pre="qwen4"`) requests that name no sampling use the **model card** (this branch's change) | #3354 rule: MTP requests that name no sampling stay **greedy** (`serve/server.py`, `mtp_greedy`) |
| Model aliases | the runner writes `aliases` into the run config | serve supports `aliases` (#297); the qwen4 setup writes none |

What is shared: the published GGUF files, the serving surface (OpenAI and Anthropic APIs), and — byte for
byte — `engine/include/strata/spec/draft_policy.hpp`, the adaptive draft policy and its cost learner. The
routes differ in the cap they give that policy and in the drafter they feed it, not in the policy code.

## Measurement 1: the window cap, within upstream (controlled)

The same upstream stack and the same harness sweep (7 requests, 256 generated tokens each, prompts of
1,017 / 1,023 / 1,023 / 31,718 / 32,765 / 65,499 / 130,652 tokens, all cold reads) were run with the default
window and with a variant config adding `--window 2`. Two passes of the capped variant were recorded.
Acceptance is per draft token, from the serve log's `drafts accepted X of Y` lines.

| Run | Acceptance | Mean decode | Tokens committed per round | Rounds per 256 tokens |
| --- | ---: | ---: | ---: | ---: |
| default (adaptive, cap 8) | 942/1281 = **73.5%** | **154.4 tok/s** | ~2.11 | ~121 |
| `--window 2`, pass 1 | 785/955 = **82.2%** | **152.4 tok/s** | ~1.78 | ~144 |
| `--window 2`, pass 2 | 786/923 = **85.2%** | **148.2 tok/s** | ~1.78 | ~144 |

Per-request decode (tok/s):

| Prompt tokens | default | w2 pass 1 | w2 pass 2 |
| ---: | ---: | ---: | ---: |
| 1,017 | 148.1 | 146.8 | 124.6 * |
| 1,023 | 170.1 | 167.1 | 170.6 |
| 1,023 | 172.0 | 173.9 | 162.3 |
| 31,718 | 159.7 | 150.4 | 154.6 |
| 32,765 | 165.4 | 160.9 | 161.1 |
| 65,499 | 150.6 | 146.5 | 144.6 |
| 130,652 | 114.9 | 121.4 | 119.6 |

\* The pass-2 run at 1,017 tokens also prefilled 14× slower than usual (6,326 ms at 160.8 tok/s against
~450 ms at ~2,250 tok/s in every other run). That points to machine-level contention during that request,
not to the window setting; it is kept in the table and flagged, not silently dropped.

What this shows:

- **Capping the window at 2 raises acceptance from ~73.5% to ~82–85%.** The cap removes the deeper,
  lower-confidence drafts from the denominator; the drafter is the same Q5_K embedded block in both runs.
- **Decode does not improve with the cap — it drops ~1–4% on average.** The adaptive policy commits ~2.11
  tokens per verification round against ~1.78 capped: ~18% more rounds, each ~16% cheaper (14.2 ms vs
  11.9 ms per round on the 1,017-token request). The two effects nearly cancel, with a small net loss.
- **At 130,652 tokens the capped window is ~6% faster** (114.9 → 121.4/119.6 tok/s): verifying a deep
  window over a very long KV costs more, and the shallow window wins there.
- Acceptance rate and decode throughput are different objectives. The shared adaptive policy optimizes
  learned per-round cost (tokens/s), not acceptance; a lower acceptance at a wider cap is the policy
  spending draft tokens where they still pay off.

## Measurement 2: across the two routes (observational, not a controlled A/B)

The branch's own serve log on the same box and the same UD-IQ4_XS file, same harness prompt sizes
(128-token generations there, 256 above), cold reads on both sides:

| Prompt tokens | This branch, prefill | Upstream, prefill |
| ---: | ---: | ---: |
| 1,017 | 2,262–2,329 tok/s | 2,181–2,290 tok/s |
| 31,718 | 3,884–3,905 tok/s | 2,357–2,385 tok/s |
| 65,499 | 3,704–3,731 tok/s | 2,094–2,169 tok/s |
| 130,652 | 3,466–3,516 tok/s | 1,819–1,887 tok/s |

Decode: this branch measured 147.4–178.9 tok/s across those requests (acceptance 69.9–92.4% per request);
upstream's default-window sweep measured 114.9–172.0 tok/s. Expert residency at the shipped 131,072
context: this branch keeps 3,305 of 10,240 trunk experts in VRAM plus the 1,915 MiB drafter
([QWEN4.md](QWEN4.md)) — a snapshot taken **before** the trunk-vocab deduplication, which has since cut the drafter
to 907 MiB and raised initial residency to 3,941 at the same context; upstream's log reports 4,796 of 10,496 routed experts in 7.6 GiB (its count includes
the embedded drafter block) with 723 MiB free at the end.

**These cross-route numbers carry real caveats:**

1. **Different verification sampling by default.** This branch applies model-card sampling to Qwen4 MTP
   requests that name no sampling; upstream keeps such requests greedy (#3354). Unless the harness pins
   sampling explicitly, acceptance and decode on the two routes are measured under different verification
   regimes. Prefill is unaffected by sampling.
2. **Different generation lengths** (128 vs 256 tokens) and different sessions; fixed costs amortize
   differently.
3. **One card, one quantization, one request at a time.** Nothing here generalizes to other hardware.
4. **No ablation.** Attributing the prefill gap to the native pack layout and the CPU prefill share
   (`--prefill auto`) versus the poly mmap path is static analysis of the two code paths, not a verified
   cause.

The prefill gap at long prompts (~1.5–1.9× at 31K–131K, cold on both sides) is the most robust of these
observations because it does not depend on the sampling regime. The decode and acceptance comparisons are
directional reference points, not a like-for-like verdict.

## Analysis

- **The acceptance gap between the routes is mostly window depth, not drafter precision.** At a matched
  cap of 2, upstream's embedded Q5_K drafter accepts 82–85% (greedy verification) — in the same range as
  this branch's Q8_0 sidecar at `--spec 2` (~82% in its own serve regime; 0.703 teacher-forced greedy in
  [QWEN4.md](QWEN4.md#speed)). The 73.5% at the default cap is what the adaptive policy's deeper rounds
  produce, and Measurement 1 shows it buys throughput rather than losing quality. This snapshot therefore
  does **not** support a claim that the Q5_K embedded drafter is intrinsically worse than the Q8_0 sidecar.
- **Drafter precision trades against VRAM and residency.** The Q8_0 sidecar cost 1,915 MiB of VRAM in the snapshot
  above; the trunk-vocab deduplication has since cut it to **907 MiB** (1,938 MiB measured immediately before the
  change, same card and config), so the gap to the embedded Q5_K block is now much narrower than this snapshot
  showed. The embedded block is still smaller (its matrices are Q5_K in the published file). On a 12 GB card
  that difference goes to trunk expert residency. On a card where everything fits, the trade is different.
- **This branch now runs the indexer too.** The sidecar's `blk.40.indexer.*` tensors are converted and the draft
  layer runs the same block-score / top-k selection as the trunk, so the dense-attention approximation is no longer
  this branch's limitation — it is the opt-out (`STRATA_MTP_INDEXER=0`, or a sidecar without the tensors). At a 64K
  prompt the indexer decoded **10.8% faster** than the approximation on the same box
  ([details](QWEN4.md#the-mtp-drafters-indexer-mtp-qsa)). The matched-cap acceptance above was measured with the
  approximation and still stands as that configuration's number.
- **This analysis changed no defaults on either side.** The `--window 2` variant was a diagnostic config on the
  upstream checkout; this branch ships `--spec 2` as before. Separate later work settled `--mtp-hnorm` to `stream`
  on reference-implementation and same-box A/B evidence ([details](QWEN4.md#two-defaults-measured));
  `--spec-min-p` stays `0.0`.

### Comparing long prompts across repeated runs

For a full prefill comparison, match requests by prompt hash, output length and zero reused tokens (`timings.cache_n == 0`).
A server kept running between rounds can restore the same prompt from an SSD checkpoint. In the RTX 3080 Ti
UD-IQ4_XS test, a request labelled “40K first” reused 40,958 of 40,962 tokens in a later round, leaving four to process.
Report full prefills, cross-round restores and immediate cached repeats separately, with the sample count for each.

## What would verify the remaining questions

- A cross-route run with the harness pinning sampling and generation length on both stacks, repeated to
  bound variance, would turn Measurement 2 into a controlled comparison.
- A prefill-share ablation on the strata route (and the equivalent on poly) would test the static-analysis
  attribution of the prefill gap.
- Upstream's in-flight work (#440's PLE reader, BasinKV configurations) should be re-measured when it
  lands; the numbers above are a snapshot at `df2c3ff30`, not a moving target.

## Maintenance direction

`qwen4-35b-dev` remains this fork's own high-performance route and is maintained as such; the numbers above are a
snapshot, not a commitment to track upstream. Other upstream improvements may be absorbed selectively when they earn
their cost here, and exposing upstream's Qwen4 route as an optional backend is worth studying. None of that is done in
this round: no upstream merge, no route-selection parameter, no periodic sync job. Every performance statement keeps
its hardware, configuration and workload attached.

## References

- [QWEN4.md](QWEN4.md) — this branch's adaptation, conversion chain and speed measurements.
- [PR #430](https://github.com/simplexai-labs/PolyStrata/pull/430) — this branch's submission (closed).
- [#440](https://github.com/simplexai-labs/PolyStrata/pull/440) — upstream's PLE O_DIRECT reader (open).
- [Niko1221/Strata#7774](https://github.com/Niko1221/Strata/pull/7774) — the reference implementation this
  branch's conversion tools follow.
- Upstream sources at `df2c3ff30`: `engine/src/poly/qwen4.cpp` (embedded MTP, fused tensors, indexer),
  `engine/src/poly/engine.cpp` (window default resolution), `terminal/setup.py` (`QWEN4_FAMILIES`),
  `terminal/serve/server.py` (`mtp_greedy`, #3354).