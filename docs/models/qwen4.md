# Qwen4-35B-A3B

Back to [README.md](../../README.md)

**Qwen4-35B-A3B**: a 35B mixture-of-experts model that uses only 3B of its weights per answer. It needs an NVIDIA
card with **12 GB of VRAM or more** and **32 GB of RAM or more**. The speeds on this page were measured on one
RTX 3080 Ti (12 GB).

## Running it from a fresh clone

One command from the repository root:

```sh
git clone -b qwen4-35b https://github.com/skygunner/PolyStrata.git
cd PolyStrata
./qwen4-run.sh
```

The script preflights before it touches anything: GPU 0's **free** VRAM (other programs may already hold some), a
bindable serving port, system RAM and free disk space. Any failure is reported before a download or a build starts.
`--check` runs exactly these checks and changes nothing — no directories, no environment, no config. After the
preflight it builds the engine if needed (the CUDA architecture is detected from the card), installs the full
`terminal/requirements.txt`, prepares the four artifacts, writes the run config and starts the server.

Artifacts are reused only when they are **complete**: the pack's completion marker `native_experts.txt` is written
last, and the drafter runtime carries a size-checked `complete.json` that also states whether the drafter's indexer is
present — a record without that field predates the indexer and is reconverted. The record also states `trunk_vocab`:
the drafter reads the trunk's embedding and head through the weight table it is bound to, so its runtime carries no
second copy of either; a schema-1 record, or one without that marker, predates the deduplication and is reconverted.
A half-written artifact from an interrupted run is rebuilt, never served. The config is written atomically, and an
existing shared-settings file is merged — your keys are kept, only missing defaults are filled in.

**Upgrading an install made before the deduplication.** Only the drafter runtime changes. `./qwen4-run.sh --build-only`
reconverts it and leaves the trunk view, pack and profile alone; it needs no upstream and no git sync, and it also
writes the run config and fills missing shared-settings defaults. A clean checkout that tracks your own remote can use
`--update`, which fast-forwards and then hands the run to the target commit's runner so the artifacts are judged by the
new rules. To keep your run config exactly as it is, run `terminal/tools/mtp_qwen4_rt.py` yourself. The three commands,
the check to run afterwards and an A/B layout that keeps the old runtime:
[the technical page](../QWEN4.md#upgrading-an-existing-install).

If the model files are not on disk yet, use `./qwen4-run.sh --download` (about 32 GiB). Once running, the OpenAI-compatible
API is at `http://127.0.0.1:8080/v1` and the monitoring panel at `http://127.0.0.1:8080/`.

## How this branch adapts the model

The published GGUF is readable by llama.cpp but not by this engine as shipped. The branch resolves four independent
mismatches, in order:

1. **The layer count.** The file's `block_count` is 41, but block 41 is the MTP drafter, not a trunk layer. Geometry
   reading starts from the compiled shape and inherited `nextn_predict_layers = 1` when the key was absent, then
   rejected 41 layers against a 40-entry compress-ratio array. The field is now reset before the key is read, the
   array is validated over trunk + drafter, and `n_mtp_layers` no longer takes part in the kernel-shape guard — it
   describes the file's layout, not the shapes the kernels execute.
2. **The tokenizer rule.** `qwen4` uses the qwen35 split **with `ignore_merges`**. Without the flag, about 201
   whole-piece tokens (mostly multi-character Chinese words such as 俱乐部) can never be reproduced by the merge path
   and Chinese gets chopped up. Adapted the way llama.cpp master reads it, with regression tests.
3. **Four fused tensors, split without re-quantizing.** `attn_qkv_gate`, `ssm_beta_alpha` and the two
   `*_down_inject` tensors concatenate several projections along output rows. Every block format here is
   self-contained along the input dimension, so the splitter copies **quantized bytes row by row** — no
   dequantize/requantize round trip, zero quality loss. The packer refuses an unsplit file.
4. **Speed and long context.** The model's own MTP block becomes a drafter runtime (`--mtp` + `--spec 2`), measured
   about 46% faster than without it. The 128K context fits in 12 GB with `--kv-grow` (KV allocated on demand, not
   reserved up front), at the cost of about 234 fewer cached experts.

The serving layer needed no engine change: `terminal/models.json` supplies the registry facts the engine cannot
derive, and the runner writes the run config. The server also speaks Qwen4's own reasoning-effort words and applies
its model-card sampling with MTP (below). Two deliberate non-goals: the `qsa_pattn` fast path now handles the 16:2
head ratio behind a parity gate (the reference PR's change would read and write out of bounds), but it stays
SM60-gated, so the production build for this geometry does not compile it; and the DFlash2 tap work is not
ported. The reasons: [the technical page](../QWEN4.md#relationship-to-pr-7774).

> **The run config is not in the repository.** It names paths on one machine and is excluded by `.gitignore`;
> `qwen4-run.sh` generates it. To prepare the files by hand or write your own config, [QWEN4.md](../QWEN4.md) (the
> English technical page) has the four preparation commands and the full config template — replace `/path/to/` with
> your own directories. Starting the server by hand is one command:
>
> ```sh
> cd terminal
> .venv/bin/python -m serve.server --engine strata \
>     --config strata-qwen4-35b-ud-iq4_xs.json --host 127.0.0.1 --port 8080
> ```
>
> Then talk to the OpenAI-compatible API (`http://127.0.0.1:8080/v1/chat/completions`) or the Anthropic API
> (`/v1/messages`). It binds loopback only and sets no API key; add `api_key` to the config before opening it to
> your LAN.

## How fast is it?

> **Measured on:** one NVIDIA RTX 3080 Ti (12 GB), 46 GB RAM, Linux, engine strata 0.1.66, Unsloth UD-IQ4_XS
> (~4-bit). Workload: a 256-token story from a 28-token prompt, one request at a time.

| Setting | Writes answers | Reads your prompt |
| --- | ---: | ---: |
| **MTP on (recommended)** | **155 tokens/s** | about 200-230 tokens/s |
| MTP off | 106 tokens/s | about 200-230 tokens/s |

MTP is **about 46% faster**. It is the model's own "drafter layer": it guesses a few tokens, the main model checks
them in one pass, and the correct guesses are kept together.

**The drafter runs the model's own indexer (MTP QSA).** The conversion tool converts the sidecar's indexer tensors, and
the engine scores every block, takes the top-k and attends to the selected cells, as the main model does. A sidecar
without those tensors, or `STRATA_MTP_INDEXER=0`, keeps the previous dense-attention approximation over the retained
cells. Either way the target model verifies every draft, so accepted tokens are the target's own and the path does not
by itself make answers wrong. At a 64K prompt on the tested box the indexer decoded at **139.0 tokens/s against the
approximation's 125.5** (+10.8%), trading acceptance (0.697 against 0.814) for a cheaper round; its cost stops growing
with the context. The short-prompt acceptance and speed above were measured with the approximation and
`--mtp-hnorm pooled`, and stay as that configuration's numbers.

`--mtp-hnorm` now defaults to **`stream`**: the reference implementations normalize each hyper-connection stream on its
own, and `pooled` (one RMS over all four) matches none of them. Two runs of each at 32K gave 0.815 / 0.852 acceptance
for `stream` against 0.679 / 0.679 for `pooled`. `--spec-min-p` stays **`0.0`**: its sweep's differences sit inside this
box's run-to-run spread and need repeats per value before the default changes.

Through the serving API the same workload measured **154.5 tokens/s** (a short Chinese text, 344 tokens, normal
stop). With the context raised to 128K: **163.9 tokens/s** writing (450 tokens, 72% of drafts accepted), a Chinese
"explain the blue sky in three sentences" at **165.5 tokens/s** (360 tokens, normal stop, 2.47 s end to end), and a
long prompt read at **2,899 tokens/s** (24,282 tokens in one go). A highly predictable continuation reaches 98%
acceptance and 347 tokens/s — that is not a representative chat rate.

**Faster in a real agent session.** One long session through the serving API (117 requests, prompts growing to about
78K tokens, 97% prompt reuse) averaged **192.9 tokens/s decode and 1,906 tokens/s prefill**, with per-request decode
between 126.9 and 256.0 tokens/s and a 73-81% expert VRAM hit rate. One turn wrote 1,955 tokens at 169.1 tokens/s.
The monitor showed 11.4 of 12 GB VRAM, 3,305 cached experts and 39.5 of 47 GB system RAM. It beats the short-prompt
numbers because the cached prefix does most of the prompt work.

Short answers are slower per token because the fixed costs do not amortize: a 32-token English answer at about
80 tokens/s and a 64-token Chinese one at about 94 tokens/s (without MTP).

**A card with more VRAM is faster.** 12 GB cannot hold every expert; about two thirds are read from RAM while
answering, so the speed depends on RAM and PCIe bandwidth. A community run on an RTX 3090 (24 GB, 62 GB RAM), same
UD-IQ4_XS file and MTP `--spec 2`, measured about 180 tokens/s
([#7780](https://github.com/Niko1221/Strata/issues/7780)).

## What you need

| | |
| --- | --- |
| **Graphics card** | NVIDIA GeForce RTX 20, 30, 40 or 50 series, **12 GB of VRAM or more**. This page's numbers come from an RTX 3080 Ti. |
| **RAM** | **32 GB or more**; the tested box has 46 GB. With less, experts are re-read from disk and it shows. |
| **Disk** | About **55 GB** free while preparing the files (30 GB originals + 19 GB trunk view + 2 GB drafter + 3 GB pack). Use an SSD if you can. |
| **System** | Linux, with a current NVIDIA driver. The one-command runner is a bash script; Windows was not measured here. |

**Memory pressure distorts the measurement.** With many memory-hungry programs open, expert weights can be pushed
into swap and the answer rate drops to a fraction of normal. That is not the model or the card. The technical page
shows how to spot it at a glance ([the validity gate](../QWEN4.md#the-validity-gate-watch-the-cpu-pools-bandwidth)).

## Chinese support

The tokenizer treats Chinese specially: a word like 俱乐部 stays one whole token instead of being chopped into
pieces. The engine follows the model authors' reading (`ignore_merges`), so Chinese prompts are understood correctly.

Measured: asked in Chinese "What is the capital of France? Answer with one word", the model thought, then answered
**巴黎** (Paris). Correct.

## Reasoning effort and sampling

**Reasoning effort uses Qwen4's own words:** `xhigh`, `high`, `low`, `off`, default `high` — the template itself
has no `medium`, so a client's `medium` maps to `high` instead of erroring; `max`/`maximum` mean `xhigh`, and
`none`/`minimal`/`disabled`/`false` mean `off`. Anthropic's `thinking.budget_tokens` maps to the official levels:
below 2048 → `low`, 2048-8191 → `high`, 8192 and above → `xhigh`. The dialect is selected from the tokenizer's
`pre="qwen4"`, not from the GGUF architecture name — Qwen3.8-Flash-Next shares `qwen4exp` and keeps the generic
Qwen words.

**With MTP on, the defaults follow the model card.** Other models stay greedy when an MTP request names no
sampling; Qwen4 is the exception and uses the official recommendations: thinking `temperature 1.0, top_p 0.95,
top_k 20`; non-thinking `temperature 0.7, top_p 0.80, top_k 20, presence_penalty 1.5`. Sampling you set explicitly
in the request, in shared settings or in the config's sampling block still wins, and an explicit `temperature: 0`
is still greedy.

**`preserve_thinking` is two different things.** Qwen4's chat template preserves reasoning that the *client*
already sends back in the history. Separately, the server can remember this session's reasoning and restore it when
the client returns only the answer text — that is the opt-in `preserve_thinking` run-config key, and **the runner
does not enable it**. The template's default behaviour is not server-side memory.

## Known limits

- **This is a think-first model; give it a budget.** The answer arrives in `content`, the reasoning in
  `reasoning_content`. Asked for "exactly 200 words", it may count words inside the think block and spend the whole
  budget there, ending with `length` instead of `stop` and an empty answer. That is not a fault. **The config sets a
  512-token thinking budget**: at the cap it wraps the thinking up politely and then answers — the same prompt then
  wrote a 969-character story. For tasks that need longer deliberation, pass a larger `reasoning_budget_tokens` per
  request (`0` means unlimited).
- **Under memory pressure, the first long answer after a start is slow.** The engine holds about 20 GB of expert
  weights in RAM. With a browser and other programs open, the first long answer can run at a fraction of the normal
  rate and then recover: the same request measured 24.7 tokens/s cold and 143.9 tokens/s warm. Close some programs,
  or judge the speed after the first answer.
- **The CLI does not stop at the end of the turn.** With `--max-new` it keeps generating past the end markers. That
  is the benchmark harness, not the model; **the serving API stops correctly** (measured). Judge correctness on the
  text before the first end marker.
- **No pictures yet.** The model directory ships a vision encoder (`mmproj-F16.gguf`); this adaptation is text-only.
- **The drafter's indexer is implemented; one snapshot corner stays approximate** (above): a borrowed prefix ends
  inside an indexer block, so at most three cells of that one pooled key are rebuilt from the resumed position.
- **One request at a time was measured.** There is no concurrency data.
- **The context is 128K (131072 tokens).** A 12 GB card cannot reserve that much KV up front, so the config uses
  `--kv-grow`: KV occupies only the cells a request reaches, the rest of VRAM stays with the expert cache, and slots
  are handed back as the context grows. The cost is about 234 fewer cached experts (3,539 → 3,305), not answer
  quality. The mode needs a single GPU and an expert profile; this config has both. To save more VRAM you can change
  the KV precision (`--kv int8` and friends) or stream KV from RAM (`--kv-resident`); neither is used here.

## How does it work?

The technical details, the full preparation commands, the measurement method, and the three deliberate differences
from the reference implementation: [QWEN4.md](../QWEN4.md).

## Not done yet (TODO)

- **Setup menu integration.** Preparing the files still means the four commands (or `qwen4-run.sh`); it is not an
  installer option yet. The entry must know that the 40-layer trunk view comes first — a normal family entry would
  offer the published shard 1 and fail — plus RAM and disk guidance. Serving was done first deliberately.
- **The QSA fast path at 16:2 in production.** The G=8 reduction tree and `px_head` permutation are done and
  parity-gated; the kernel is still SM60-gated, so enabling it for sm_86 prefill is its own measurement.
- **`--spec-min-p`.** Still `0.0`: the sweep's differences sit inside this box's run-to-run spread and need repeats
  per value. `--mtp-hnorm` is settled and now defaults to `stream`.
- **An IQ4_NL drafter.** Not implemented: this conversion chain requires Q8_0, and neither an IQ4_NL sidecar nor the
  Qwen4 MTP HF weights exist on the tested box. `--mtp-q4` (Q4_0 copies) is a different thing and costs VRAM here
  (+566 MiB for 11 projections).
- **Vision is not wired.** The model directory ships `mmproj-F16.gguf`; this adaptation is text-only.
- **Concurrency and other cards are unmeasured.** Every number here is one request at a time on one RTX 3080 Ti;
  multi-slot batching, AMD/Intel paths and bigger cards need their own measurements before any claim.