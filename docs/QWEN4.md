# Qwen4-35B-A3B: the trunk view, the MTP layer and speed

[中文版](QWEN4.zh-CN.md)

This page is for people who run [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B mixture of experts,
3B active, 256 experts, top-8) with PolyStrata on the Strata project's own engine path. The GGUF architecture is
`qwen4exp`: 40 trunk layers, 30 of them recurrent (GDN) and 10 full attention with a compressed KV selection (QSA),
plus hyper-connections on every block. For sizes and memory see [MODELS.md](MODELS.md).

For how this strata-engine adaptation relates to upstream main's native `strata-poly` Qwen4 implementation —
route differences, default behaviour and a same-box measurement snapshot — see
[QWEN4_ENGINE_PATHS.md](QWEN4_ENGINE_PATHS.md) ([中文版](QWEN4_ENGINE_PATHS.zh-CN.md)).

The numbers below were measured on one RTX 3080 Ti (12 GB). This is a 12 GB hybrid-mode run: about a third of the
experts stay in VRAM and the rest are read from RAM over PCIe, so a card with more memory will be faster.

## How this branch adapts the model

The published GGUF is readable by llama.cpp, but not by this engine as shipped. Four mismatches have to be resolved,
in this order, and each one is a separate, testable change rather than a patch to the model:

```
Unsloth shard 1 (41 blocks, fused tensors)
        │  1. geometry: 41 blocks = 40 trunk + 1 in-file MTP drafter
        │  2. tokenizer: pre "qwen4" = the qwen35 split + ignore_merges
        ▼
40-layer trunk view (qwen4_split_gguf.py, quantized bytes untouched)
        │  3. split the four fused projections into the layout the kernels read
        ▼
native pack + even expert profile (iq_pack.py --compat-bf16, make_profile.py --n-layer 40)
        │
        ├── shard 2 is not trunk data: it is the PLE table, passed as --ple-gguf
        └── MTP sidecar → drafter runtime (mtp_qwen4_rt.py) → --mtp … --spec 2
        ▼
serve.server + models.json → OpenAI and Anthropic APIs, 131072 tokens with --kv-grow
```

**1. Geometry is the first blocker.** `read_geometry` starts from the compiled shape (`q4_lite` declares one MTP
layer), so the trunk view — which deliberately drops the key — inherited `n_mtp_layers = 1` and was rejected for
counting 41 layers against a 40-entry `compress_ratios`. The fix resets the field to 0 before reading the key,
validates the ratio array over trunk + MTP (an MTP block is full attention), and removes `n_mtp_layers` from the
kernel-shape guard, because it describes the file's layout, not the shapes the kernels execute. `q4_lite.hpp` now
documents that it matches the published model rather than a synthetic target.

**2. The tokenizer is a correctness issue, not a speed one.** `pre_tokenizer_kind` accepts `qwen4` as an alias of the
`qwen35` split, but `IGNORE_MERGES` gains `qwen4`. Without it, whole CJK pieces that exist in the vocabulary are
rebuilt from merges and never match; about 201 single-piece tokens are unreachable that way. See
[the tokenizer section](#the-tokenizer-qwen4-takes-ignore_merges).

**3. Tensor layout is solved without losing a single bit of quantization.** The four fused tensors are concatenations
along output rows, and every block format used here is self-contained along the input dimension. The splitter therefore
copies quantized rows byte for byte — no dequantize/requantize round trip — and writes a GGUF whose metadata describes
only the trunk. `iq_pack.py` then packs that view and *refuses* an unsplit file, so the mistake cannot come back.

**4. Speed comes from the model's own MTP block, and 128K comes from growing KV on demand.** The sidecar is the same
weights as `blk.40`, repackaged as a drafter runtime; `--spec 2` is the measured optimum on 12 GB
([why](#speed)). `--kv-grow` allocates KV only for the cells a request reaches instead of reserving 131072 tokens up
front, which is what makes the long context affordable on this card: 3,305 resident experts instead of 3,539.

The serving layer needed no engine change. `terminal/models.json` supplies the facts the engine path cannot derive
(the config names its GGUF with `--native`, not `--model`), and the run config carries the arguments and the thinking
budget. A sibling `*.shared-settings.json` can hold the default output cap for clients that do not send one. The
server does speak Qwen4's own reasoning-effort words and applies its model-card sampling with MTP — both are described
under [Serving it](#serving-it).

**Deliberate non-goals:** the `qsa_pattn` fast path now handles 16:2 (`G = 8`) behind a parity gate instead of deriving
`G` unsafely, but it stays SM60-gated, so this geometry's production sm_86 build does not compile it and serving is
unchanged; the DFlash2 tap work is not ported. Both are explained under
[Relationship to PR #7774](#relationship-to-pr-7774).

## What the published file contains

Unsloth's [Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) ships three things the engine reads
separately:

| File | What it holds |
| --- | --- |
| `UD-IQ4_XS/...-00001-of-00002.gguf` | The trunk **and** the MTP block: `block_count` 41, `nextn_predict_layers` 1, so `blk.40.*` is the drafter, not a trunk layer. Also the fused projections. |
| `UD-IQ4_XS/...-00002-of-00002.gguf` | One tensor, `per_layer_token_embd.weight` (PLE), and no metadata at all. |
| `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | The same `blk.40` drafter on its own, Q8_0, 1.87 GiB. |

Two consequences for the pack:

- **The trunk view.** The engine's geometry counts `block_count - nextn_predict_layers` layers, and the MTP block is
  loaded as a drafter, not as layer 40. `tools/qwen4_split_gguf.py` writes a 40-layer view of shard 1: it drops
  `blk.40.*` and `per_layer_token_embd.weight`, sets `block_count` to 40, removes `nextn_predict_layers`, truncates
  `attention.compress_ratios` and `attention.recurrent_layers` to the trunk, and removes the `split.*` keys.
- **The fused projections.** `attn_qkv_gate`, `ssm_beta_alpha` and the hyper-connections' `*_down_inject` are one
  tensor each where the engine expects two or three. The splitter separates them **by byte rows, without
  re-quantizing**: every block format here (Q8_0, Q5_K, Q4_K, IQ4_XS) is self-contained along the input dimension, so
  an output-row slice of the quantized bytes is exactly the quantized slice of the matrix. The row order is the one
  llama.cpp's `qwen4exp` loader reads: qkv then gate, beta then alpha, down then inject. The widths come from the
  metadata (`state` 128, `group` 16, `inner` 4096 here), not from constants.

`tools/iq_pack.py` refuses a file that still has fused names and points at the splitter, so a pack can never be built
from the unsplit shard by accident.

## Quick start

**One command, on a fresh clone:** `./qwen4-run.sh` checks the machine, builds the engine if needed, prepares the four
artifacts idempotently, writes the run config and starts the server. It is now a thin shell over `./setup.sh --family
qwen4-strata`; the install/build/update logic lives in `terminal/setup.py`. Any missing Unsloth file (about 32 GiB) is
fetched automatically, so the old `--download` flag is a no-op (still accepted). `--check` runs setup's PC fit check.
Details and options are in the script's `--help`. The four manual steps below are what it runs, and are still the
reference for debugging.

The install preflight runs before anything is downloaded or built: GPU 0's **free** VRAM (other workloads may already hold
some), a bindable serving port, system RAM, and free disk on the filesystems that would hold the model and the pack. It
refuses before any work when a check fails. `--check` is setup's general PC check (which models fit this RAM/VRAM), not
this route's preflight. The Python environment installs the full `terminal/requirements.txt` (the conversion tools need
`regex` and `jinja2`, not just `numpy`), and the engine build targets the detected compute capability (`QWEN4_CUDA_ARCH`
overrides it).

Artifacts are reused only when they are **complete**: the pack needs `native_experts.txt`, its completion marker,
which `iq_pack.py` publishes last, after every selected expert artifact; the MTP runtime needs `complete.json`, a
size-checked record of all four files. Older records can omit the `indexer` field even when the weights are present.
Check `dense.txt` for all four indexer tensors (`indexer.{q_proj,k_proj,q_norm,k_norm}.weight`) or look for
`the draft layer's indexer` in the engine startup log. The launcher rebuilds an old runtime with a schema-2 record
that includes `indexer` and `trunk_vocab: true`. The latter means the drafter uses the trunk's embedding and output
head without storing a second copy of those weights. A half-written pack or
drafter from an interrupted run is rebuilt, not served.
The run config is written atomically (temporary file, then rename), and an existing `*.shared-settings.json` is merged:
your keys are kept, only missing defaults are filled in.

Four steps, then run. `M` is the model directory and `P` the pack directory. Step 1 creates its output directory, so the
first command works in a fresh model directory.

```sh
# 1. the 40-layer trunk view (keeps the quantized bytes; ~20 GB, needs room beside the original)
python terminal/tools/qwen4_split_gguf.py \
    --gguf "$M/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
    --out  "$M/trunk40/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf"

# 2. the native pack (--compat-bf16 is required: the small projections must reach the engine as BF16)
python terminal/tools/iq_pack.py --gguf "$M/trunk40/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf" \
    --out "$P" --compat-bf16

# 3. an even expert profile: 40 layers x 256 experts (make_profile.py defaults to Flash-Next's 48)
python terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out "$P/expert-profile.bin"

# 4. the MTP sidecar as a drafter runtime (optional, but it is where the speed is).
#    The sidecar's top-level token_embd/output are not copied: the drafter reads both from the trunk it is bound to.
python terminal/tools/mtp_qwen4_rt.py --gguf "$M/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" --out "$P/mtp-rt"

# 4b. Or from the ORIGINAL first shard alone (single source, no sidecar): the blk.40 experts keep
#     their stored Q5_K bytes (528 MiB vs the sidecar's 816 MiB); dense.bin is the same Q8_0 layout.
python terminal/tools/mtp_qwen4_rt.py \
    --gguf "$M/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" --out "$P/mtp-rt-q5"
```

For step 4b, use `--mtp "$P/mtp-rt-q5"` in the command below. For the default Q8 draft, run:

```sh
T="$M/trunk40/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf"
./build-q4lite/strata --pack "$P" \
    --native "$T" --native-dense-gguf "$T" \
    --ple-gguf "$M/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf" \
    --expert-profile "$P/expert-profile.bin" \
    --mtp "$P/mtp-rt" --spec 2 --prefill auto \
    --tokens-file prompt.txt --max-new 256 --greedy --vram-reserve-mib 512
```

Three things that are easy to get wrong:

- **Name the trunk view in `--native-dense-gguf` too.** With only `--native`, the engine adds the `--ple-gguf` file to
  the dense list, and shard 2 then arrives twice; the load is refused as a duplicate tensor.
- **`--ple-gguf` is shard 2**, the PLE file, not a second half of the trunk.
- **`--expert-profile` is not optional in practice.** A native IQ pack needs `--spec T` (T >= 2) and `--prefill`, and
  serving without a profile has been reported to crash ([#7777](https://github.com/Niko1221/Strata/issues/7777)).

The build used here:

```sh
cmake -G Ninja -S engine -B build-q4lite -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
    -DSTRATA_BUILD_TESTS=OFF -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON \
    "-DCMAKE_CUDA_ARCHITECTURES=86-real;86-virtual" \
    -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14
cmake --build build-q4lite --target strata -j"$(nproc)"
```

(`86-real;86-virtual` is the tested RTX 3080 Ti; `qwen4-run.sh` derives the architecture from the GPU instead.)

### Upgrading an existing install

A drafter runtime prepared before the deduplication carries `token_embd.weight` and `output.weight` in `dense.bin`. The
loader never reads those copies — it takes the embedding and head from the trunk weight table it is bound to — so they
are only VRAM. With the Q8_0 sidecar and UD-IQ4_XS trunk on the RTX 3080 Ti (12 GB): `dense.bin` went from 1,151,024,128 to 70,335,488 bytes, 1,030.625 MiB
saved; at the same config and prompt the automatic expert budget raised initial residency from 3,307 to 3,941 (3,089 →
3,723 after KV growth), 634 more experts. The rest of the drafter keeps its bytes.

To upgrade an existing pack, use the updated converter to rebuild only `mtp-rt/` from the Q8_0 sidecar GGUF (step 4
above). Keep the trunk view, native pack and expert profile. The launcher can run this step for you.

**Single-source Q5 draft.** Use step 4b to build `$P/mtp-rt-q5` directly from the original UD-IQ4_XS first shard.
The 256 routed experts keep their Q5_K bytes (528 MiB). The converter writes nine Q8_0 projections and converts the
six hyper-connection source matrices to BF16. The dense file has the same layout and size as the Q8 sidecar conversion
(70,335,488 bytes). Of its 30 tensors, 13 match byte for byte, including all four indexer tensors. The other 17 differ.

On one RTX 3080 Ti (12 GB), serving used 619 MiB for the Q5 draft layer versus 907 MiB for the deduplicated Q8
draft. The automatic cache consequently held 4,118 expert slots versus 3,941. Decode speed varied by request.

To serve Q5, copy `terminal/strata-qwen4-35b-ud-iq4_xs.json` to `terminal/qwen4-mtp-q5.json`. In the copy,
set the argument after `--mtp` to the **absolute path** of `mtp-rt-q5`. If the original has a sibling
`.shared-settings.json`, copy it to `terminal/qwen4-mtp-q5.shared-settings.json` as well. Start the copy directly:

```sh
cd terminal
.venv/bin/python -m serve.server --engine strata --config qwen4-mtp-q5.json --host 127.0.0.1 --port 8080
```

The startup log should show `native Q5_K/Q5_K`. The installer's own config defaults to the Q8 drafter (`--mtp-quant q8`);
`--mtp-quant q5` is a different route that converts the Q5_K_M sidecar, not this single-source `mtp-rt-q5`.

**1. This branch, with the new code already in place: `--build-only`.** No git sync is involved, so the branch needs no
upstream and tracked local changes are left alone. `QWEN4_MODEL_DIR` names the model root (it maps to `--models-dir`);
the pack location is fixed by the family (`<data>/packs/qwen4-35b-<model>-trunk40`), so the old `QWEN4_PACK_DIR` is no
longer used:

```sh
QWEN4_MODEL_DIR=/path/to/models/Qwen4-35B-A3B-GGUF ./qwen4-run.sh --build-only
```

It prepares whatever is missing and exits without starting a server (`--no-start`). With a complete engine, trunk view,
pack and profile, the only work left is reconverting the old `mtp-rt`. **This entry also writes the run config, carrying
over the keys you added by hand** (`carry_user_args` / `carry_over`) and keeping the earlier file as `*.json.bak`. If you
want your run config untouched, use entry 3 instead.

**2. A clean checkout that tracks your own remote: `--update`.** setup's `update_pull` fast-forwards this branch
(`git pull --ff-only`) and then **re-execs the target commit's `setup.py`** (`PULLED_ENV`), so the artifacts are judged by
the new completion rules rather than the ones the old copy computed before the merge. For this route `update_qwen4_strata`
rebuilds the engine and re-judges the four-step artifacts, reconverting a stale pack / MTP runtime; it does not rewrite
your config or refresh the shared draft subset (H1/H2/H3). It does **not** start the server — setup says to start it when
you want. A detached HEAD, a branch with no upstream, tracked local changes, or a history that cannot fast-forward are
each refused; nothing is stashed and no branch is switched.

```sh
./qwen4-run.sh --update
```

**Crossing the thin-shell change.** `--update` now hands the run to the target commit's `setup.py` (via `update_pull`'s
re-exec), so a fast-forward across this change re-judges the artifacts with the new rules in the same run. If you prefer
to do it by hand, or your checkout's old `qwen4-run.sh` predates the thin shell, fast-forward yourself and then prepare:

```sh
git fetch <your-remote> && git merge --ff-only <your-remote>/<your-branch>
./qwen4-run.sh --build-only
```

If you already ran an old `--update`, check the manifest (below); a record still at schema 1 needs exactly the same
`--build-only` step. This is not a way to pull this fork's implementation from the real upstream main.

**3. A manual install, the candidate branch, or a run config you want to keep as it is.** Run the converter yourself,
from the repository root, with the venv that has `terminal/requirements.txt` installed. `M` is the model directory
holding `MTP/` and `UD-IQ4_XS/`; `P` is the pack directory holding `mtp-rt/`:

```sh
terminal/.venv/bin/python terminal/tools/mtp_qwen4_rt.py \
    --gguf "$M/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" --out "$P/mtp-rt"
```

Nothing else is touched: no config is written and no service is started or stopped.

**Check the result before starting the engine** (all three entries):

```sh
terminal/.venv/bin/python - "$P/mtp-rt" <<'PY'
import json, sys
from pathlib import Path
rt = Path(sys.argv[1])
m = json.loads((rt / "complete.json").read_text(encoding="utf-8"))
print("schema", m["schema"], "| trunk_vocab", m.get("trunk_vocab"), "| indexer", m.get("indexer"))
for name, size in m["artifacts"].items():
    actual = (rt / name).stat().st_size
    print(f"{name}: record {size} B, on disk {actual} B, {'ok' if size == actual else 'MISMATCH'}")
names = [line.split()[0] for line in (rt / "dense.txt").read_text(encoding="utf-8").splitlines() if line.split()]
print("top-level vocab tensors:", [n for n in names if n in ("token_embd.weight", "output.weight")] or "none")
PY
```

`schema` must be **2** and `trunk_vocab` **true**, all four sizes must match the record, and `dense.txt` must list no
top-level `token_embd.weight` or `output.weight`. `indexer` depends on the source sidecar's vintage: the published Q8_0
file carries the four `blk.40.indexer.*` tensors and converts to `true`, an older sidecar without them converts to
`false` and the drafter keeps its dense attention. Both are valid records — the field states what the source carried.
The launcher's own reuse test additionally requires the `indexer` key to be present and the record's source name and
size to match the sidecar on disk.

**To keep the old runtime for an A/B**, write the new one beside it instead of over it, and change only `--mtp` in a
separate test config:

```sh
terminal/.venv/bin/python terminal/tools/mtp_qwen4_rt.py \
    --gguf "$M/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" --out "$P/mtp-rt-dedup"
# in a copy of your run config: "--mtp", "$P/mtp-rt"  ->  "$P/mtp-rt-dedup"
```

If the original config has a sibling `<name>.shared-settings.json`, copy it under the test config's name before
starting the server so both use the same settings. Use the original config again to switch back.

**Retrying a failed conversion.** The tool removes the old `complete.json` before it starts, converts into a temporary
directory beside the output, and publishes the four artifacts and the record by rename only after the conversion
succeeds. A failed run therefore leaves **no completion record** — the old `complete.json` is not kept — so the
directory is not a complete set even where the previous four files survive. Re-run the same command to publish a
complete set, and never start the engine on a directory without its record.

**A running engine keeps the weights it loaded.** Replacing the files does not change a live instance; it reads the new
runtime the next time you load it.

## Serving it

The run config is `terminal/strata-qwen4-35b-ud-iq4_xs.json`; `terminal/models.json` supplies the registry facts the
engine path cannot derive from a `--model` argument (this config names its file with `--native`, which the PolyStrata
engine's main argument loop reads — `--model` is only recognised by the qwen35moe family pre-scan).

The config is **not in the repository**: `.gitignore` excludes `/terminal/strata-*.json`, because it names paths on one
machine. Save this as `terminal/strata-qwen4-35b-ud-iq4_xs.json`, with `/path/to/packs/` and `/path/to/models/` pointing
at the `$P` and `$M` of the quick start above:

```json
{
  "exe": "build-q4lite/strata",
  "args": [
    "--pack", "/path/to/packs/qwen4-35b-ud-iq4_xs-trunk40",
    "--native", "/path/to/models/Qwen4-35B-A3B-GGUF/trunk40/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf",
    "--native-dense-gguf", "/path/to/models/Qwen4-35B-A3B-GGUF/trunk40/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf",
    "--ple-gguf", "/path/to/models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
    "--expert-profile", "/path/to/packs/qwen4-35b-ud-iq4_xs-trunk40/expert-profile.bin",
    "--mtp", "/path/to/packs/qwen4-35b-ud-iq4_xs-trunk40/mtp-rt",
    "--spec", "2", "--prefill", "auto",
    "--max-context", "131072", "--kv-grow", "--vram-reserve-mib", "512"
  ],
  "cwd": ".",
  "tokenizer": "/path/to/packs/qwen4-35b-ud-iq4_xs-trunk40/tokenizer",
  "model_name": "qwen4-35b-a3b-ud-iq4_xs",
  "aliases": ["qwen4", "qwen4-35b", "Qwen4-35B-A3B"],
  "display_name": "Qwen4-35B-A3B UD-IQ4_XS (MTP)",
  "log": "terminal/strata-qwen4-35b-ud-iq4_xs.log",
  "port": 8080,
  "gpu": 0,
  "host": "127.0.0.1",
  "open_browser": false,
  "answer_room": true,
  "reasoning_budget_tokens": 512
}
```

`tokenizer` must be the pack's tokenizer directory: it has to contain `vocab.json`, which is what `serve.models.describe()`
reads. `aliases` are the names the OpenAI API accepts besides `model_name` (the runner writes the same list as
`terminal/models.json`). On a card with less than 12 GB, or to leave more VRAM for experts, lower `--max-context`;
`--kv-grow` is what makes 131072 affordable here (below).

If the engine cannot find its CUDA libraries, add `"lib_dirs": ["/usr/local/cuda/bin", "/usr/local/cuda/lib64"]` (your own
CUDA paths). It is optional — the server only prepends those directories to the library search path — but the run measured
here sets it, because CUDA 12.8 lives in `/usr/local/cuda` rather than on the default loader path.

```sh
cd terminal
.venv/bin/python -m serve.server --engine strata \
    --config strata-qwen4-35b-ud-iq4_xs.json --host 127.0.0.1 --port 8080
```

The server adds `--serve` itself. It binds loopback only and sets no API key; add `api_key` to the config before
binding any other address.

**Context: 131072 tokens with `--kv-grow`.** A 12 GB card cannot reserve KV for 128K tokens up front, so the config
uses `--kv-grow`: KV occupies only the cells a request actually reaches, the rest of VRAM stays with the expert cache,
and slots are handed back as the context grows. It requires a single GPU and `--expert-profile`, both of which this
config already has. At 131072 the cache holds **3305 resident experts in 5.24 GiB** (3539 / 5.62 GiB at 8192), so the
long context costs about 234 experts, not the answer quality. `--kv fp16|int8|q4_0|k8v4` and `--kv-resident N` are the
other levers if you need to trade KV precision or stream KV from RAM; neither is used here.

Both protocols were checked against the running server at `--max-context 8192`:

| Request | Result |
| --- | --- |
| `GET /v1/models` | lists `qwen4-35b-a3b-ud-iq4_xs` |
| `POST /v1/chat/completions`, Chinese, one word | `巴黎`, `finish_reason: stop`, 0.61 s |
| `POST /v1/messages` (Anthropic), English, one word | `Paris`, `stop_reason: end_turn`, 0.42 s |
| `POST /v1/chat/completions`, Chinese short prose | 344 tokens in 2,226 ms = **154.5 tok/s**, `stop`, drafts 166/207 accepted |

And again at the shipped `--max-context 131072 --kv-grow --spec 2`:

| Request | Result |
| --- | --- |
| English story, `reasoning_budget_tokens: 512`, `max_tokens 900` | 698 tokens, `stop`, 969 characters of `content`, 3.92 s end to end |
| Engine-side decode, 37-token prompt | 450 tokens in 2,745 ms = **163.9 tok/s**, drafts 190/263 accepted |
| Chinese, "explain the blue sky in three sentences" | 360 tokens in 2,175 ms = **165.5 tok/s**, `stop`, drafts 153/206 accepted, 2.47 s end to end |
| Engine-side decode, 505-token prompt, 486 reused | 230 tokens in 662 ms = 347.5 tok/s, drafts 208/211 accepted |
| Long prompt read | **24,282 tokens in 8,375 ms = 2,899 tok/s** prefill |

The 347.5 tok/s row is a highly predictable continuation (98.6% of drafts accepted) and is not a representative chat
rate; 163.9 tok/s at 72% acceptance is. The serving rate matches the CLI's 155.32 tok/s, and the server **does** stop at
the end of the turn — the CLI's `--max-new` overrun below is a harness difference, not a model one.

**Thinking budgets.** This is a thinking model: the answer arrives in `content` and the reasoning in
`reasoning_content`. A prompt that asks for an exact word count can spend the whole budget reasoning — asked for a
200-word story, it enumerated word counts inside the think block ("three(8) sentences(9) on(10)…") and used 700 tokens
without reaching `content`, `finish_reason: length`. That is the model being careful, not a loop.

The config sets **`reasoning_budget_tokens: 512`**, which closes the think block politely (wrap-up, then `</think>`,
then the answer) instead of cutting it off. The same 200-word prompt that previously returned empty `content` then
produced 969 characters of story with `finish_reason: stop`. A per-request `reasoning_budget_tokens` overrides the
config value, and Anthropic's `thinking.budget_tokens` maps to it; `0` or absent means unlimited. Raise it for tasks
that genuinely need long deliberation.

**Reasoning effort: Qwen4's own words.** The official levels are `xhigh`, `high`, `low` and `off`, default `high`;
the template itself has no `medium`. The server accepts those words (plus the usual off-aliases
`none`/`minimal`/`disabled`/`false`, and `max`/`maximum` for `xhigh`) and maps a client's `medium` to the default
`high` instead of erroring, so clients that only know the generic words keep working. Anthropic's
`thinking.budget_tokens` maps to `low` below 2048, `high` from 2048 to 8191, and `xhigh` from 8192. The dialect is
selected from the tokenizer's `pre="qwen4"`, **not** from the GGUF architecture: Qwen3.8-Flash-Next shares `qwen4exp`
and keeps the generic Qwen words. The same dialect applies to the run config, the shared settings and `POST /settings`,
and the tokenizer is read before the config's effort value is validated, so a Qwen4 config with `xhigh` loads.

**Sampling with MTP.** For other models, an MTP request that names no sampling stays greedy (#3354), so drafts are
not silently disabled by card defaults. Qwen4 **on the strata engine** is the exception: its model-card sampling applies
with the drafter too — thinking `temperature 1.0, top_p 0.95, top_k 20`; non-thinking `temperature 0.7, top_p 0.80,
top_k 20, presence_penalty 1.5`. (The `strata-poly` route keeps #3354's greedy under MTP; the exception is scoped to a
real strata engine, identified by its exe, so the two routes keep their own validated behaviour.) Explicit request
fields, shared settings and the config's sampling block still win over the card, and an explicit `temperature: 0` is
still greedy. `GET /props` reports the same defaults the generation path uses.

**`preserve_thinking` is two different things.** Qwen4's chat template preserves reasoning that the *client* already
sends back in the history. Separately, the server can remember this session's reasoning and restore it when the client
returns only the answer text — that is the opt-in `preserve_thinking` run-config key, and the runner does **not** enable
it. The template's behaviour is not server-side memory.

**RAM is the serving constraint on this box.** The engine holds about 20 GB RSS (16.25 GiB of experts loaded into RAM
and partly locked for the GPU). With a desktop session also running, `MemAvailable` fell to 12 GB and zram swap to
6.6 GB, and the first long request decoded at **24.7 tok/s** while the CPU pool read **2.6 GB/s**. The same request
after the working set warmed ran at 143.9 tok/s. Watch the same bandwidth line as in
[the validity gate](#the-validity-gate-watch-the-cpu-pools-bandwidth); on a 46 GB box with other programs open, expect
the first long answer after a start to be slow.

## Speed

> **Measured on:** one NVIDIA RTX 3080 Ti 12 GB (CUDA 12.8, sm_86), 46 GB RAM, PCIe link read at 25.4 GB/s,
> Unsloth UD-IQ4_XS, engine `strata 0.1.66` built with `-DSTRATA_GEOMETRY=q4_lite`. Workload: a 28-token story prompt,
> 256 greedy tokens, `--prefill auto --vram-reserve-mib 512`, one request at a time. Every run quoted here passed the
> validity gate below.

**Natural greedy decode** — each setting generates its own continuation:

| Drafter | Decode | Acceptance | Tokens per round |
| --- | ---: | ---: | ---: |
| none (`--spec 2`, suffix drafts only) | 106.28 tok/s | 0.056 | 1.06 |
| **MTP `--spec 2`** | **153.35 tok/s** | 0.675 | 1.71 |
| MTP `--spec 3` | 144.07 tok/s | 0.483 | 1.97 |
| MTP `--spec 4` | 126.87 tok/s | 0.374 | 2.12 |

**Same text for every setting** (`--spec-follow`, teacher-forced on the 256 tokens above). This is the fair
comparison: the rows above are not the same continuation, and a wider window looks better or worse partly because the
text it happened to produce was easier or harder to predict.

| Drafter | Decode | Acceptance | Tokens per round |
| --- | ---: | ---: | ---: |
| none (`--spec 2`) | 106.12 tok/s | 0.056 | 1.06 |
| **MTP `--spec 2`** | **155.32 tok/s** | 0.703 | 1.74 |
| MTP `--spec 3` | 146.99 tok/s | 0.516 | 2.04 |
| MTP `--spec 4` | 128.33 tok/s | 0.383 | 2.14 |

Both agree: **`--spec 2` is the best window on this card, about 46% faster than no MTP.** A wider window proposes more
tokens per round but accepts a smaller share of them, and on 12 GB the extra verification reads more experts from RAM.
`--spec-follow` is a diagnostic: it replaces the output before acceptance, so it measures speed on a fixed text, not
what the model would have said.

A community run on a different card agrees about the window: an RTX 3090 24 GB with 62 GiB of RAM, same UD-IQ4_XS
file, measured `--spec 2` at **+27% chat and +17% agent decode against `--spec 4`**
([#7780](https://github.com/Niko1221/Strata/issues/7780)). That box reached 179.6 tok/s chat decode with MTP `--spec 2`,
against 155.32 here — the difference is the experts it can keep in VRAM.

Prompt read on the same workload: 200 to 233 tok/s, time to first token 196 to 216 ms. Short answers are slower per
token because the fixed costs do not amortize: a 32-token English answer decoded at 79.6 tok/s and a 64-token Chinese
one at 94.2 tok/s without MTP.

**A real agent workload, not a benchmark prompt.** A longer session through the serving API (117 requests, prompts
growing to about 78K tokens, 97% prompt reuse) averaged **192.9 tok/s decode and 1,906 tok/s prefill**, with per-request
decode between 126.9 and 256.0 tok/s and a 73-81% expert VRAM hit rate. One turn produced 1,955 tokens at 169.1 tok/s.
The monitor showed 11.4 of 12 GB VRAM, 3,305 cached experts and 39.5 of 47 GB system RAM. This is the configuration
shipped here (131072 context, `--kv-grow`, MTP `--spec 2`), and it is faster than the short-prompt numbers above
because the cached prefix does most of the prompt work.

![The serving monitor during that session: 192.9 tok/s decode, 1,906 tok/s prefill, 117 requests, 3,305 cached experts](media/qwen4-35b-a3b-monitor.png)

**What the MTP layer costs.** With the deduplicated runtime it takes **907 MiB** of VRAM (816 experts, 67 dense),
against **1,938 MiB** before the trunk's embedding and head were dropped from it — 1,030.6 MiB the engine never read.
Measured at default auto residency on one RTX 3080 Ti (131,072 context, `--kv-grow`, 512 MiB reserve), the freed VRAM
raises the initial resident expert count from **3,307 to 3,941** of 10,240, and after KV growth on a long prompt from
3,089 to 3,723 — 634 more experts at both stages. The speedup is what is left after paying that: on a card where every
expert already fits, the trade is different.

**What was compared, and how.** `dense.bin` went from 1,151,024,128 bytes (32 tensors) to 70,335,488 bytes (30): the
new blob is exactly the old one's prefix, and the two removed entries are the top-level `token_embd.weight` and
`output.weight`, 540,344,320 bytes each. `experts.bin` and `experts.txt` are byte-identical, same SHA-256. The unit
tests check the order of the 30 retained entries and spot-check payloads; the 30/30 payload equality, every attribute
and the whole dense prefix come from comparing the two real artifacts, not from the unit tests. Two rounds per
configuration on that box observed average short-answer decode 158.55 → 166.90 tok/s and long-prompt decode
180.95 → 191.10 tok/s (+5.27%, +5.61%). The two arms' texts were not fully identical, so this stays a local observation
on that workload rather than a published gain, and no default changed because of it.

### The MTP drafter's indexer (MTP QSA)

`mtp_qwen4_rt.py` converts the sidecar's `blk.40.indexer.{q_proj,k_proj,q_norm,k_norm}`, and the engine runs the draft
layer's own indexer/top-k KV selection (QSA) — the same computation the trunk runs: project the indexer key, pool and
rotate it on each block completion, score every block, take the top-k, attend to the selected cells. A sidecar without
those tensors, or `STRATA_MTP_INDEXER=0`, keeps the previous **dense-attention approximation** over the retained cells.

- The target model verifies every draft either way, so an accepted token is the target's own. The path changes the
  draft distribution and the acceptance rate, not the correctness of an accepted token.
- With the indexer the drafter reads a bounded selection (2,048 cells plus the tail) instead of every retained cell,
  so its per-round cost stops growing with the context.
- The drafter has no turn checkpoint, so a conversation snapshot carries its whole indexer block with its K/V. A
  borrowed prefix ends inside a block: the tail is cleared and the spare row takes the dead key, as a checkpoint
  restore does. At most `idx_block - 1` cells of that one pooled key are then approximate — one block of 8,192 at a
  32K prefix, and nothing at all below 2,048 cells. The trunk is exact here because its checkpoint exists.

**Long context, indexer against the dense approximation.** A 64K prompt (65,570 tokens of real repository prose with
a needle spliced at half depth), 256 greedy tokens, `--spec 2`, 2,000 expert cache slots so the resident expert set
matches, `STRATA_PREFILL_CPU_SHARE=0`. Every arm read 72.6-80.4 GB/s, inside the validity gate below.

| Drafter | Decode | Acceptance | ms/round |
| --- | ---: | ---: | ---: |
| dense approximation | 125.51 tok/s | 0.814 | 1.050 |
| **indexer** | **139.03 tok/s** | 0.697 | 0.983 |
| indexer compiled in, `STRATA_MTP_INDEXER=0` | 125.01 tok/s | 0.814 | 1.049 |

The indexer trades acceptance for a cheaper round and wins on decode (**+10.8%**). The `STRATA_MTP_INDEXER=0` arm
reproduces the dense runtime's emitted ids exactly, so the approximation is unchanged for anyone who keeps it.

At 32K and 128K the two paths' acceptance overlaps within this box's run-to-run spread, and **every arm retrieved the
needle correctly at 128K** — selection still finds the right blocks at the longest context tested. Those two batches
read 52-72 GB/s, so their decode timings are not quoted; the acceptance counts and the needle check are.

The spread is real and worth knowing before reading any acceptance number here: two runs of the *same* configuration
(`--mtp-q4 proj` and `--mtp-q4 all`, which are identical on this pack because the head subset is absent) measured 0.733
and 0.826 acceptance and 135.5 and 127.1 tok/s. Natural greedy decode is not bit-reproducible on this engine — the
adaptive VRAM tier and the CPU pool's reduction order move with timing.

#### The step record's width: a context-dependent overflow

`qsa_block_topk` reads `step[kStepWidth]` and takes `n_kv <= width` as "everything is selected": it then writes `n_kv`
ascending ids and returns. The ids buffer holds `cap` ids per query. The dense path fills `n_kv` and `window_ids`
overwrites it with the window's own count (and its `cap` is sized to the context anyway); the indexer path has no such
overwrite and its `cap` is the constant selection width, so filling `n_kv` there sent the kernel down the identity
branch and wrote past the buffer by `n_kv - cap` ids.

That is why the first indexer runs looked healthy at 32K and collapsed at 64K: the overflow grows with the context.
Measured acceptance was 0.715 at 32K and **0.217 at 64K, twice**, against 0.76-0.89 for the same runtime with the
indexer off. All five host fill sites now go through `MtpDrafter::fill_step`, which calls `qsa_step_fill` — the one
writer of the quadruple — for the indexer and keeps the old arithmetic for the dense path. After the fix the 64K
acceptance is 0.697 / 0.660 and the 128K needle is found.

`mtp_step_test` is the regression: it checks the arithmetic without a device and runs the real selection over a guarded
ids buffer with one. Fail-first on the old filling, **16 checks failed**, the overflow measured at 30,751 ids past the
buffer for a 32,802-cell context and 63,519 for 65,570.

### Two defaults, measured

**`--mtp-hnorm` now defaults to `stream`.** It was frozen at `pooled` pending a same-box A/B; that measurement is done
and the structural question is settled. `pre_fc_norm_hidden.weight` is 8192 = 4 x 2048 wide, and the reference readings
normalize **each hyper-connection stream on its own**, scaled by its slice of the weight:

- upstream's `q4_mtp_eh_concat_kernel` launches one block per (token, stream), sums squares over `n_embd` only, and
  reads `w_hnorm + c * n_embd`;
- llama.cpp's `qwen4exp` MTP graph does the same;
- `tools/mtp_qwen4_rt.py` documents the conversion as "applied per hc stream to `hnorm(h)`".

`pooled` — one RMS over all four streams — matches none of them. On this box at 32K, two runs of each:

| `--mtp-hnorm` | Acceptance | Decode | Tokens per round |
| --- | ---: | ---: | ---: |
| `pooled` (the old default) | 0.679, 0.679 | 138.73, 137.56 tok/s | 1.71 |
| **`stream` (the new default)** | **0.815, 0.852** | **142.30, 137.78 tok/s** | 1.90 |

The two `pooled` runs were bit-identical; both `stream` runs accepted more and needed fewer rounds, and both decoded
faster despite reading *less* bandwidth (60.0 / 52.1 GB/s against 62.2 / 65.2). A DGX Spark run independently recorded
`stream` at **+4.3% decode** ([DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md)). `pooled` stays available as the opt-out.

**`--spec-min-p` stays `0.0`.** Swept on the indexer path at 32K, one run per value: 0.05 gave 0.777 acceptance and
146.74 tok/s, 0.10 gave 0.678 / 139.01, 0.20 gave 0.748 / 137.71, 0.40 gave 0.837 / 134.22, against the 0.0 baseline's
0.679 / ~138.1. The ordering is not monotonic and the differences sit inside the run-to-run spread measured above, so
one run per value cannot settle it. 0.40 shows the expected trade — the highest acceptance, the lowest decode, because
a draft below the threshold ends the chain. Changing this default needs repeats per value on a quiet box.

**`--mtp-q4` stays off, and is not a VRAM saving here.** The Q4_0 copies are *additive*: the prompt path's batched K/V
pass keeps the Q8_0 originals. On this card 11 projections as Q4_0 cost **+566 MiB** (1,989 -> 2,555 MiB) and displaced
26 resident experts (3,000 -> 2,974 slots). Acceptance rose (0.733 / 0.826) but decode did not (135.5 / 127.1 tok/s
against the baseline's 135.4). `head` and the head part of `all` are inert without a draft-head subset
(`rt/draft_vocab.bin` or `--mtp-draft-vocab`); the engine says so rather than silently drafting over the full head. On a
card where the experts already fit the trade is different — a DGX Spark run recorded `--mtp-q4 all` at **+3.5% decode**
([DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md)). The 12 GB result is a residency result, not a verdict on Q4_0 drafting.

### The validity gate: watch the CPU pool's bandwidth

The CPU expert pool has to read weights from RAM. When memory pressure has pushed those pages into zram swap, the
pool decompresses them instead and the run is meaningless — not slow hardware, just a contaminated measurement. The
line to check is in every run's stats:

```
pool multi   gate/up 0.930  quantize 0.016  down 0.498 ms/round; 66.3 GB/s over the rows phases
```

Healthy runs on this box read **60 to 70 GB/s**. Two runs of the same `--spec 4` setting measured 126.87 tok/s at
66.5 GB/s and 23.74 tok/s at **1.2 GB/s**; the second had 8.9 GB of zram swap in use and `allocstall_movable` climbing.
It is not a performance cliff at `--spec 4`. Any number below roughly 50 GB/s should be re-measured after the box
settles, and consecutive large runs are exactly what creates the pressure.

## The tokenizer: `qwen4` takes `ignore_merges`

The GGUF's `tokenizer.ggml.pre` is `qwen4`. It uses the same pre-tokenizer pattern as `qwen35`, but **with
`ignore_merges` on**, as upstream llama.cpp does (`src/llama-vocab.cpp`, the `qwen4` branch sets
`pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35; ignore_merges = true;`). The `qwen35` branch does not set it.

This is not a detail. With `ignore_merges`, a whole piece that is in the vocabulary stays one token instead of being
built from merges: `俱乐部` encodes to the single token 104328. About 201 single-piece CJK tokens in this vocabulary
cannot be reproduced by the merge path at all, which is the evidence for the flag, not against it.

An English-only oracle comparison cannot tell the two apart — English text does not contain those pieces — so the
regression test asserts the flag directly and adds a case that distinguishes the two rules with no merges present.

## Limits

- **The CLI does not stop at the end of the turn.** `--max-new N` keeps generating past `<|im_end|>` and
  `<|endoftext|>`, so a short probe's tail is garbage. That is the benchmark harness, not the model: the server owns
  the stop. Judge correctness on the text before the first end marker.
- **`qsa_pattn` supports this geometry now, but production here still does not use it.** The reduce-scatter and
  `px_head` permutation are templated on G (8 or 12), so 16:2 no longer trips the head-count check. The kernel remains
  gated on `STRATA_EXPERIMENTAL_SM60`, which the shipped `q4_lite` build leaves off: on sm_86 prefill falls back to the
  decode loop exactly as before, and the G=8 work brings no speedup on this card. It is exercised through the any-arch
  parity entry, which bypasses only the compute-capability gate. See [the divergence](#relationship-to-pr-7774) below.
- **12 GB is hybrid mode.** At the shipped 131072 context, 6,935 of 10,240 experts are not in VRAM (3,305 resident,
  5.24 GiB); at 8192 it was 6,701. Either way the answer depends on the PCIe link and on RAM bandwidth. The prefill CPU
  share is on by default and can change the text slightly (the engine prints the mean KL it expects).
- **Greedy text is not bit-stable across speculation widths.** With `--spec` the verify window computes several
  positions in one pass, which changes reduction order; near-tie argmaxes then break differently. Two runs of the same
  prompt diverged at token 52 and both continued as coherent prose. Use `--spec-follow` to compare settings on one
  text, and `--window-hashes` with `--adapt-every 0` to compare two builds' arithmetic. **When comparing
  `--window-hashes`, fix the expert layout and the CPU/GPU split first, run a same-runtime repeat as the control, then
  align the windows by position and width.** The auto-detected PCIe fraction and the prefill CPU share both move
  between runs, and comparing rows by index then reports differences that are not arithmetic. With `--expert-cache 3307
  --adapt-every 0 --pcie-frac 0.55` and `STRATA_PREFILL_CPU_SHARE=0`, four serial runs old/new/new/old on one RTX 3080 Ti
  each reported MTP 58/70 and 71 windows, and the four complete window files were byte-identical. The flag is a
  fine-grained diagnostic for a controlled configuration, not a general equality test.
- Both sources contain the model's draft layer with different quantizations. Pass the converted Q8 or Q5 directory
  to `--mtp` to enable drafting. The trunk view contains only the 40 target layers.
- **The drafter's indexer is implemented; one snapshot corner stays approximate.** A borrowed prefix ends inside an
  indexer block, so at most `idx_block - 1` cells of that one pooled key are rebuilt from the resumed position (above).
  The rest is the model's own selection. Every number here is one RTX 3080 Ti.

## Testing

```sh
cd terminal
.venv/bin/python -m unittest tools.test_strata_tokenizer tools.test_qwen4_split_gguf \
    tools.test_qwen4_intake tools.test_make_profile tools.test_iq_pack \
    tools.test_mtp_qwen4_rt tools.test_qwen4_run
```

150 tests, 4 skipped (the skips need a tokenizer fixture that is not present).

| Test | Checks |
| --- | --- |
| `test_qwen4_split_gguf.py` | The metadata truncation and F32 bytes; **Q8_0 block bytes survive the split unchanged**; a row count that does not match the metadata is refused; a failed or interrupted write keeps the previous output and leaves no temporary file; a first install into a directory that does not exist yet creates it — nested parents included — before any temporary file is written, so the first quick-start command works in a fresh model directory. |
| `test_strata_tokenizer.py` | `qwen4` is the `qwen35` rule with `ignore_merges`, including a case that separates the two rules; the English oracle; a real GGUF → `extract()` → `from_dir()` round trip with an empty merge set, CJK whole words, combining marks, emoji and control characters. |
| `test_make_profile.py` | `--n-layer` and the unchanged 48-layer default; the full 40-layer CLI path with its re-read verification. |
| `test_qwen4_intake.py` | A `pre="qwen4"` set builds and probes (case A); the drafter report points at `tools/mtp_qwen4_rt.py` for Qwen4 and keeps `tools/mtp_pack.py` for Flash-Next. |
| `test_iq_pack.py` | `native_experts.txt` is published last: an interrupted run leaves no completion marker, a resume does not depend on it, and a complete old pack survives a later interrupted index write. |
| `test_mtp_qwen4_rt.py` | The four drafter artifacts are published only after a successful conversion, with a size-checked `complete.json`; a conversion failure keeps previously written data files and clears the completion record. The indexer tensors convert with their real kinds, rows and byte-exact payloads; `--plus-one-norms` reaches the indexer norms; an older sidecar without an indexer still converts and carries none of those tensors; the completion record reports the indexer's presence in both directions. The trunk's `token_embd.weight` and `output.weight` are not copied into the runtime, the blob ends with the last computed tensor, all retained tensors keep their order and selected payloads are checked byte for byte, the routed experts are untouched, and the completion record marks the deduplicated layout with and without an indexer. |
| `test_qwen4_run.py` | The launcher, offline with fake hardware and tools: `--check` changes nothing, free VRAM and a busy port are refused before preparation, the build uses the detected architecture and the full requirements, incomplete packs/drafters are rebuilt, a drafter runtime with no `indexer` field in its record is reconverted while a current one is reused, and shared settings are merged without losing user keys. Against a temporary local bare remote: an `--update` that fast-forwards across a change of completion rules hands the run to the target commit's runner, which reconverts the stale runtime and asks about a restart exactly once; an `--update` with nothing to move keeps the current verdicts and does not hand off; `--build-only` migrates a schema-1 runtime with no upstream configured and tracked local changes present, leaves the trunk/pack/profile alone, and a second run rewrites none of the five drafter files. The refusals (no upstream, tracked dirty tree) point at `--build-only` instead of asking for a stash. |

The serving changes have their own regressions — `serve.test_effort_paths` and `serve.test_model_card_sampling`
(34 tests: the Qwen4 effort dialect on all three API paths, config/shared/settings, and the Qwen4+MTP model-card
defaults with explicit overrides) — and were re-run together with the wider serving suite around them (19 modules
covering the frontend, models, settings, security, reasoning and thinking paths): 826 tests, 3 skipped, all passing.
The effort dialect maps a client's `medium` to `high` (the template itself has no `medium` and would raise): the
updated `Qwen4EffortPaths` regressions failed on the old code first — 19 tests, 13 failures and 2 errors, all on the
`medium` paths — and pass after the mapping was added to the frontend table and the shared-settings validator.

The engine-side work has its own regressions, run against a GPU build (`build-q4lite-tests`, sm_86):

| Test | Checks |
| --- | --- |
| `mtp_step_test` | The step quadruple contract: the arithmetic fill matches `qsa_step_fill` at every cell count; a guarded real selection at 32K/40K/64K/128K writes only inside the capacity, and the cells below the selection width stay identity. Fail-first on the old code: 16 failures, up to 63519 out-of-bounds ids at 65570 KV. |
| `conversation_snapshot_test` | 4639 checks, including the new `draft_indexer_roundtrip`: the block-span layout round-trips byte-exactly, a stale prefix resets, and a borrowed prefix keeps the block-granular approximation honest. |
| CTest (GPU build) | 426 of 448 pass. The 22 failures are the pre-existing set plus two attributed ones: `native_i8_parity` fails 3/3 with the indexer changes stashed (a stochastic carved-tm parity check, pre-existing), and `poly_bell_test` passes when the machine is idle (load-sensitive timing flake). Neither is touched by this work. |

## Relationship to PR #7774

[Niko1221/Strata#7774](https://github.com/Niko1221/Strata/pull/7774) is the reference implementation for this model.
The splitter, the MTP runtime tool, `--n-layer`, the `qwen4` tokenizer rule and the geometry changes follow it. Three
deliberate differences:

1. **`qsa_pattn.cu` is templated on G (8 or 12), not derived from the geometry unchecked.** The PR derives `G` from the
   geometry, which makes it 8 for `q4_lite`, but its reduction reads `r[s + 6]` for `s` up to 5 (slots 8 to 11 of an
   8-element array) and writes `sp[h0]` with `h0` up to 11 into `[G][CHUNK]`; the PR's own review thread flags the same
   out-of-bounds read and the `px_head` permutation. Here the permutation generalises to
   `P_L(i) = HALF*((i/HALF)^b3) + ((i%HALF + QUARTER*b2)%HALF)` with `HALF=G/2` and `QUARTER=G/4`, the reduction keeps
   `warp_sum_x`'s xor nesting (16,8,4,2,1) so every partial sum adds in the same order, and the third-quarter lane fold
   exists only for G=12 (`if constexpr`). The parity gate separates "not built" from "geometry refused" and runs both
   ratios through the same 468 cases: G=8 **0 differ** (19,644,888 nonzero outputs), G=12 **0 differ** (29,724,792) —
   the G=12 path stays bit for bit. Fail-first on the old kernel: 468/468 differ. The kernel is still SM60-gated, so
   production sm_86 serving is unchanged.
2. **`gguf_reader.hpp` resets `g.n_mtp_layers = 0` before reading the key.** `read_geometry` starts from
   `g = core::kCompiledGeometry`, not a default-constructed geometry, so with `q4_lite` declaring one MTP layer a file
   *without* `nextn_predict_layers` inherited 1 and counted 41 layers against a 40-entry `compress_ratios`. The trunk
   view was refused. Absent key must mean no MTP block. Flash-Next is unaffected (its compiled value is already 0).
   `compiled_geometry_mismatch` also no longer compares `n_mtp_layers`, so a build that declares the layer and a trunk
   view that does not carry it accept each other.
3. **The DFlash2 tap work is not ported.** `core/tap_plan.hpp`, the `verify.*` changes and the `--draft-tap` option in
   `generate.cpp` serve `--draft dflash2` block-input taps, a different drafter. They are guarded by
   `STRATA_HAVE_DFLASH2` and default to the old behaviour. Nothing on the MTP path needs them, and the PR's own note
   says a 12 GB NVIDIA card is slower with DFlash2 than with the MTP at every cap but code.

Ported from the PR beyond the above: the WMMA wave pin in `qsa_prompt_attn.cu` (a store guard that only half the wave
passes must not pull the WMMAs into that branch, which matters at G <= 8 on gfx11/gfx12) and the non-finite output
count in `qsa_prompt_attn_parity.cpp` (a NaN fails every later comparison silently).

## TODO

- **setup menu integration — done (phase 3).** `./setup.sh --family qwen4-strata` now prepares this model: it knows the
  trunk view is required (a normal family entry would offer the published shard 1 and fail), builds the q4_lite engine for
  the detected card, runs the four-step artifact chain, and writes the run config with `carry_user_args` persistence plus
  pack size, RAM and disk guidance. `--mtp-quant q5|q8` picks the drafter sidecar; UD-IQ4_XS and UD-Q5_K_M both install.
  `qwen4-run.sh` is now a thin shell over that entry, keeping only `--stop` native (it must target this checkout's server).
- **QSA at 16:2 in production.** The G=8 reduction tree and `px_head` permutation are done and parity-gated (above),
  but the kernel is still SM60-gated. Enabling it for sm_86 prefill is its own measurement, not a flag flip.
- **`--spec-min-p`.** Still `0.0`: the sweep's differences sit inside this box's run-to-run spread and need repeats per
  value on a quiet box before the default changes (above). `--mtp-hnorm` is settled and now defaults to `stream`.
- **An IQ4_NL drafter.** The community direction is a ~780 MiB IQ4_NL sidecar against this Q8_0 one's 2,194 MiB. It is
  not implemented: the conversion chain takes the Q8_0 sidecar or the original first shard (Q5_K experts), and neither
  an IQ4_NL sidecar nor the Qwen4 MTP HF weights exist on the tested box, so nothing here measures it. `--mtp-q4` is a different thing (Q4_0 copies of the Q8_0 projections)
  and costs VRAM here rather than saving it (above).
- **Vision — wired by the installer (phase 3).** `./setup.sh --family qwen4-strata` builds the CPU picture reader
  (`strata-vision`) and uses the shipped `mmproj-F16.gguf`; on an 11 GB card the encoder stays on the CPU so the engine
  keeps the whole card. The earlier text-only state was before the installer carried the vision step.
- **Concurrency and other cards are unmeasured.** All numbers are one request at a time on one RTX 3080 Ti. Multi-slot
  batching, AMD/Intel paths and cards with more VRAM need their own measurements before any claim is made.