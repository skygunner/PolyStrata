#!/usr/bin/env bash
# qwen4-run.sh - one command from a fresh clone of the qwen4-35b-dev branch to a running
# Qwen4-35B-A3B server. Idempotent: existing artifacts are reused, so re-running is safe.
#
#   ./qwen4-run.sh                 prepare whatever is missing, then serve
#   ./qwen4-run.sh --download      also fetch the Unsloth GGUF files (~32 GiB)
#   ./qwen4-run.sh --check         preflight only; change nothing
#   ./qwen4-run.sh --build-only    prepare everything, do not start the server
#   ./qwen4-run.sh --rebuild       force a rebuild of the engine
#   ./qwen4-run.sh --update        fast-forward this checkout, re-judge the artifacts by the new rules, rebuild,
#                                  then ask whether to start/restart
#   ./qwen4-run.sh --stop          stop the instance this launcher started (identity-checked)
#
# Overrides: QWEN4_MODEL_DIR, QWEN4_PACK_DIR, QWEN4_PORT, QWEN4_HOST, QWEN4_CUDA_ARCH.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${QWEN4_MODEL_DIR:-$HOME/PolyStrata-data/models/Qwen4-35B-A3B-GGUF}"
PACK_DIR="${QWEN4_PACK_DIR:-$HOME/PolyStrata-data/packs/qwen4-35b-ud-iq4_xs-trunk40}"
HOST="${QWEN4_HOST:-127.0.0.1}"
PORT="${QWEN4_PORT:-8080}"
SHARD1="UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
SHARD2="UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
MTP="MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"
TRUNK="trunk40/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf"
ENGINE="$ROOT/build-q4lite/strata"
VENV="$ROOT/terminal/.venv"
CONFIG="$ROOT/terminal/strata-qwen4-strata-ud-iq4_xs.json"
SHARED="$ROOT/terminal/strata-qwen4-strata-ud-iq4_xs.shared-settings.json"
DOWNLOAD=0; CHECK=0; SERVE=1; REBUILD=0; UPDATE=0; STOP=0; HANDOFF=0

# Only the leading comment block is the help text; printing a fixed line range leaked shell code.
usage() { awk 'NR>1 && /^#/ {print; next} NR>1 {exit}' "${BASH_SOURCE[0]}"; }
# The invocation as given, so a fast-forward can hand the same request to the target commit's runner.
ORIG_ARGS=("$@")
while [ $# -gt 0 ]; do
  case "$1" in
    --download) DOWNLOAD=1 ;;
    --check) CHECK=1 ;;
    --build-only) SERVE=0 ;;
    --rebuild) REBUILD=1 ;;
    --update) UPDATE=1; REBUILD=1; SERVE=0 ;;
    # Internal: the fast-forward already happened in the previous copy of this script. Same run, no second git sync.
    --update-handoff) UPDATE=1; REBUILD=1; SERVE=0; HANDOFF=1 ;;
    --stop) STOP=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

say() { printf '\n== %s\n' "$*"; }
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "$1 not found. $2"; }

# Stop the instance this launcher starts. The server is identified by its working directory AND its command line
# (this repo's terminal/, this config), never by the port alone: a bare PID is never signalled, and another
# checkout's server is left alone. Engine children are captured before the signal, so a leftover is still verified
# against its own start time and executable rather than assumed.
stop_instance() {
  python3 - "$ROOT" "$(basename "$CONFIG")" "$ENGINE" <<'PY'
import os, signal, sys, time
from pathlib import Path
root, config, engine = sys.argv[1], sys.argv[2], str(Path(sys.argv[3]).resolve())
want_cwd = str(Path(root) / "terminal")

def text(pid, name):
    try:
        return Path("/proc/%d/%s" % (pid, name)).read_text()
    except OSError:
        return None

def argv(pid):
    t = text(pid, "cmdline")
    return [p for p in t.split("\0") if p] if t else []

def link(pid, name):
    try:
        return os.readlink("/proc/%d/%s" % (pid, name))
    except OSError:
        return None

def fields(pid):
    t = text(pid, "stat")
    return t.rsplit(")", 1)[1].split() if t and ")" in t else None

def token(pid):
    f = fields(pid)
    return f[19] if f and len(f) > 19 else None

def same(pid, tok):
    f = fields(pid)
    # a zombie is already gone; its parent has not reaped it yet
    return tok is not None and f is not None and len(f) > 19 and f[19] == tok and f[0] != "Z"

def pids():
    return [int(p) for p in os.listdir("/proc") if p.isdigit()]

servers = []
for pid in pids():
    a = argv(pid)
    if "serve.server" not in a or "--config" not in a:
        continue
    i = a.index("--config")
    if i + 1 < len(a) and a[i + 1] == config and link(pid, "cwd") == want_cwd:
        servers.append(pid)

if not servers:
    print("no running instance of %s in %s" % (config, want_cwd))
    sys.exit(0)

def end(pid, tok, grace):
    os.kill(pid, signal.SIGTERM)
    for _ in range(grace * 10):
        if not same(pid, tok):
            return True
        time.sleep(0.1)
    if same(pid, tok):
        os.kill(pid, signal.SIGKILL)
        for _ in range(50):
            if not same(pid, tok):
                return True
            time.sleep(0.1)
    return not same(pid, tok)

failed = []
for pid in servers:
    tok = token(pid)
    if tok is None:
        print("pid %d: identity unreadable, left alone" % pid)
        failed.append(pid)
        continue
    kids = []
    for c in pids():
        f = fields(c)
        if f and f[1] == str(pid) and link(c, "exe") == engine:
            kids.append((c, token(c)))
    print("stopping server pid %d (%s)" % (pid, config))
    if not end(pid, tok, 20):
        print("pid %d did not exit" % pid)
        failed.append(pid)
        continue
    for c, ct in kids:
        if same(c, ct):
            print("stopping leftover engine pid %d" % c)
            if not end(c, ct, 10):
                failed.append(c)
print("stopped" if not failed else "could not stop: %s" % failed)
sys.exit(1 if failed else 0)
PY
}

if [ "$STOP" -eq 1 ]; then
  need python3 "Install Python 3.10 or newer."
  stop_instance
  exit $?
fi

say "Preflight"
need python3 "Install Python 3.10 or newer."
need nvidia-smi "This model needs an NVIDIA card with 12 GB or more of VRAM."
need cmake "Install cmake."
need ninja "Install ninja-build."
need gcc-14 "Install gcc-14/g++-14 (the engine is built with them)."
need g++-14 "Install gcc-14/g++-14."
command -v nvcc >/dev/null 2>&1 || die "nvcc not found. Install the CUDA toolkit (12.x) first."
# GPU 0: total, free and compute capability in one query. The tested card is a 12 GB (12288 MiB)
# RTX 3080 Ti; what matters is the FREE memory, because other workloads may already hold some.
GPU_CSV="$(nvidia-smi -i 0 --query-gpu=memory.total,memory.free,compute_cap --format=csv,noheader,nounits)"
IFS=', ' read -r VRAM_MIB VRAM_FREE_MIB COMPUTE_CAP <<< "$GPU_CSV"
# An 11 GB Turing (11264 MiB total) cannot offer 11264 MiB FREE: the display holds ~180 MiB. Scale the serving
# floor to the card (a 12 GB card keeps the tested 11264); --expert-cache auto sizes to what is actually free.
VRAM_NEED_MIB=$(( VRAM_MIB - 768 )); [ "$VRAM_NEED_MIB" -gt 11264 ] && VRAM_NEED_MIB=11264
if [ "$SERVE" -eq 1 ]; then
  [ "${VRAM_FREE_MIB:-0}" -ge "$VRAM_NEED_MIB" ] || die "GPU 0 has only ${VRAM_FREE_MIB:-0} MiB free; serving needs about ${VRAM_NEED_MIB} MiB free on this ${VRAM_MIB} MiB card. Free the GPU or use a bigger card."
else
  # Building needs no VRAM, and a running service holds most of it: --build-only and --update must still work.
  echo "note: GPU 0 has ${VRAM_FREE_MIB:-0} MiB free; serving needs about ${VRAM_NEED_MIB} MiB (re-checked before a start)."
fi
CUDA_ARCH="${QWEN4_CUDA_ARCH:-${COMPUTE_CAP//./}}"
CUDA_ARCH="${CUDA_ARCH}-real;${CUDA_ARCH}-virtual"
# A binary built for another arch (e.g. sm_86) has no kernel image for this card and fails at the first launch.
# Rebuild when the cached build lacks the detected architecture, so moving the checkout between cards just works.
ARCH_BASE="${COMPUTE_CAP//./}"
if [ -x "$ENGINE" ] && [ -f "$ROOT/build-q4lite/CMakeCache.txt" ]; then
  CACHED_ARCH="$(grep -m1 '^CMAKE_CUDA_ARCHITECTURES:' "$ROOT/build-q4lite/CMakeCache.txt" | cut -d= -f2)"
  case ";${CACHED_ARCH};" in
    *";${ARCH_BASE}-real;"*|*";${ARCH_BASE}-virtual;"*|*";${ARCH_BASE};"*) : ;;
    *) REBUILD=1; echo "note: cached build '${CACHED_ARCH}' has no sm_${ARCH_BASE} image; rebuilding for this card." ;;
  esac
fi
RAM_GIB=$(( $(awk '/MemTotal/{print $2}' /proc/meminfo) / 1048576 ))
[ "$RAM_GIB" -ge 30 ] || die "System RAM is ${RAM_GIB} GiB; 32 GB or more is required (46 GiB tested)."
RAM_AVAIL_GIB=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1048576 ))
echo "GPU ${VRAM_MIB} MiB (${VRAM_FREE_MIB} MiB free), RAM ${RAM_GIB} GiB (${RAM_AVAIL_GIB} GiB available), CUDA $(nvcc --version | awk '/release/{print $6}')"
echo "models: $MODEL_DIR"
echo "pack:   $PACK_DIR"

# The serving port must be bindable before anything is downloaded or built.
if [ "$SERVE" -eq 1 ]; then
  python3 - "$HOST" "$PORT" <<'PY' || die "cannot bind $HOST:$PORT - the port is already in use (or the host is not local). Pick another QWEN4_PORT."
import socket, sys
with socket.socket() as s:
    s.bind((sys.argv[1], int(sys.argv[2])))
PY
fi

# Disk: check the filesystems that would hold the model and the pack, without creating anything.
# df needs an existing path, so walk up to the nearest existing parent of a missing directory.
existing_parent() { local p="$1"; while [ ! -e "$p" ]; do p="$(dirname -- "$p")"; done; printf '%s\n' "$p"; }
free_gib() { df -Pk "$(existing_parent "$1")" | awk 'NR==2{print int($4/1048576)}'; }
fs_dev() { df -Pk "$(existing_parent "$1")" | awk 'NR==2{print $1}'; }

pack_complete() {
  local f
  for f in index.txt dense.bin conversions.json native_experts.txt tokenizer/vocab.json tokenizer/chat_template.jinja; do
    [ -f "$PACK_DIR/$f" ] || return 1
  done
}
mtp_complete() {
  [ -f "$MODEL_DIR/$MTP" ] || return 1
  python3 - "$PACK_DIR/mtp-rt" "$MODEL_DIR/$MTP" <<'PY'
import json, sys
from pathlib import Path
rt, src = Path(sys.argv[1]), Path(sys.argv[2])
try:
    m = json.loads((rt / "complete.json").read_text(encoding="utf-8"))
    checks = [
        m.get("schema") == 2,
        m.get("source", {}).get("name") == src.name,
        m.get("source", {}).get("size") == src.stat().st_size,
        # Older converters could write indexer tensors without recording them. Reconvert once to get an explicit
        # marker for either layout, including sidecars that have no indexer.
        "indexer" in m,
        # A schema-1 runtime still carries the trunk's embedding and head: ~1 GiB of VRAM the engine never reads. Its
        # sizes are self-consistent too, so only the version and this marker reveal it: reconvert, do not serve it.
        m.get("trunk_vocab") is True,
    ]
    checks += [m.get("artifacts", {}).get(name) == (rt / name).stat().st_size
               for name in ("dense.bin", "dense.txt", "experts.bin", "experts.txt")]
except Exception:
    sys.exit(1)
# Explicit checks, not assert: PYTHONOPTIMIZE=1 strips asserts, which would accept any parsable completion record.
sys.exit(0 if all(checks) else 1)
PY
}

# --update runs BEFORE the artifact verdicts below. A fast-forward can replace this script and the converters with
# versions whose completion rules are stricter; judging reuse first and merging afterwards would keep the old copy's
# verdict, and a runtime the new rules reject would still be served. --check stays read-only and never syncs.
if [ "$UPDATE" -eq 1 ] && [ "$HANDOFF" -eq 0 ] && [ "$CHECK" -eq 0 ]; then
  say "Updating this checkout (fast-forward only)"
  git -C "$ROOT" rev-parse --git-dir >/dev/null 2>&1 || die "--update needs a git checkout; $ROOT is not one."
  BRANCH="$(git -C "$ROOT" symbolic-ref --quiet --short HEAD || true)"
  [ -n "$BRANCH" ] || die "--update needs a branch, but HEAD is detached. Check out the branch you follow, then re-run."
  UPSTREAM="$(git -C "$ROOT" rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>/dev/null || true)"
  [ -n "$UPSTREAM" ] || die "branch '$BRANCH' has no upstream. --update only follows the upstream configured for this branch; set it once: git branch --set-upstream-to=<remote>/<branch> $BRANCH
No git sync is needed to prepare or migrate the model files: run $0 --build-only instead."
  if ! git -C "$ROOT" diff --quiet || ! git -C "$ROOT" diff --cached --quiet; then
    die "tracked files have local changes; --update will not pull over them (git status --short). Commit them, or leave them alone and prepare/migrate the model files without any git sync: $0 --build-only"
  fi
  git -C "$ROOT" fetch --quiet "${UPSTREAM%%/*}" || die "git fetch failed; nothing was changed."
  BEFORE="$(git -C "$ROOT" rev-parse --short HEAD)"
  git -C "$ROOT" merge --ff-only --quiet "$UPSTREAM" || die "'$BRANCH' cannot fast-forward to '$UPSTREAM' (rebased, force-pushed, or local commits). Nothing was merged; reconcile it yourself, then re-run."
  AFTER="$(git -C "$ROOT" rev-parse --short HEAD)"
  if [ "$BEFORE" = "$AFTER" ]; then
    echo "already up to date ($AFTER)"
  else
    echo "$BEFORE -> $AFTER"
    # Hand the rest of the run to the target commit's runner: it judges the artifacts by ITS rules, rebuilds,
    # reconverts what is stale and asks about a restart exactly once. --update-handoff skips this git block, so
    # there is no second fetch and no recursion. The merge replaced the file this shell is reading, so nothing
    # after this point in the old copy is relied on.
    HANDOFF_ARGS=()
    for arg in ${ORIG_ARGS[@]+"${ORIG_ARGS[@]}"}; do
      [ "$arg" = "--update" ] || HANDOFF_ARGS+=("$arg")
    done
    exec bash "$ROOT/qwen4-run.sh" --update-handoff ${HANDOFF_ARGS[@]+"${HANDOFF_ARGS[@]}"}
  fi
fi

TRUNK_OK=0; [ -f "$MODEL_DIR/$TRUNK" ] && TRUNK_OK=1
PACK_OK=0; if pack_complete; then PACK_OK=1; fi
MTP_OK=0; if mtp_complete; then MTP_OK=1; fi
if [ "$TRUNK_OK" -eq 0 ] || [ "$PACK_OK" -eq 0 ]; then
  FREE_GIB="$(free_gib "$MODEL_DIR")"
  [ "$FREE_GIB" -ge 60 ] || die "Only ${FREE_GIB} GiB free under $MODEL_DIR; about 60 GiB is needed for the first run."
  if [ "$(fs_dev "$PACK_DIR")" != "$(fs_dev "$MODEL_DIR")" ]; then
    PACK_FREE_GIB="$(free_gib "$PACK_DIR")"
    [ "$PACK_FREE_GIB" -ge 60 ] || die "Only ${PACK_FREE_GIB} GiB free under $PACK_DIR; about 60 GiB is needed for the first run."
  fi
fi
[ "$CHECK" -eq 0 ] || { say "Preflight passed (--check: nothing was changed)"; exit 0; }

mkdir -p "$MODEL_DIR" "$PACK_DIR"

if [ "$DOWNLOAD" -eq 1 ]; then
  say "Downloading the Unsloth files (about 32 GiB)"
  python3 -m venv "$VENV"
  "$VENV/bin/python" -m pip install -q --upgrade pip huggingface_hub
  HF_HUB_ENABLE_HF_TRANSFER=0 "$VENV/bin/python" - "$MODEL_DIR" <<'PY'
import sys
from huggingface_hub import hf_hub_download
dest = sys.argv[1]
for rel in ("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
            "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"):
    p = hf_hub_download(repo_id="unsloth/Qwen4-35B-A3B-GGUF", filename=rel, local_dir=dest)
    print("downloaded:", p)
PY
fi
[ -f "$MODEL_DIR/$SHARD1" ] || die "Missing $MODEL_DIR/$SHARD1
Download it from https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF or re-run with --download."
[ -f "$MODEL_DIR/$SHARD2" ] || die "Missing $MODEL_DIR/$SHARD2 (the PLE table)."
[ -f "$MODEL_DIR/$MTP" ] || die "Missing $MODEL_DIR/$MTP (the drafter)."

if [ ! -x "$VENV/bin/python" ]; then
  say "Creating the Python environment"
  python3 -m venv "$VENV"
fi
# The conversion tools need the full runtime requirements (regex, jinja2, ...), not just numpy.
"$VENV/bin/python" -c 'import numpy, regex, jinja2' 2>/dev/null || \
  "$VENV/bin/python" -m pip install -q -r "$ROOT/terminal/requirements.txt"
PY="$VENV/bin/python"

if [ "$REBUILD" -eq 1 ] || [ ! -x "$ENGINE" ]; then
  say "Building the engine (geometry q4_lite)"
  cmake -G Ninja -S "$ROOT/engine" -B "$ROOT/build-q4lite" -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_GEOMETRY=q4_lite \
    -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON \
    "-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH" \
    -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 -DCMAKE_CUDA_HOST_COMPILER=g++-14
  cmake --build "$ROOT/build-q4lite" --target strata -j"$(nproc)"
fi

# The CPU picture reader (strata-vision) is its own project, built without CUDA so the encoder runs on the CPU and
# leaves the whole card to the engine (on an 11 GB card a resident GPU encoder halves prompt speed). Idempotent;
# a failure here is not fatal: the run config only adds vision when the binary exists.
VISION_EXE="$ROOT/build-vision/bin/strata-vision"
if [ "$REBUILD" -eq 1 ] || [ ! -x "$VISION_EXE" ]; then
  say "Building the CPU vision encoder (strata-vision)"
  cmake -G Ninja -S "$ROOT/terminal/tools/vision" -B "$ROOT/build-vision" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 \
    && cmake --build "$ROOT/build-vision" --target strata-vision -j"$(nproc)" \
    || echo "note: strata-vision build failed; continuing without the picture reader (text only)."
fi

if [ ! -f "$MODEL_DIR/$TRUNK" ]; then
  say "1/4 Writing the 40-layer trunk view (quantized bytes are copied, not requantized)"
  "$PY" "$ROOT/terminal/tools/qwen4_split_gguf.py" --gguf "$MODEL_DIR/$SHARD1" --out "$MODEL_DIR/$TRUNK"
fi
if [ "$PACK_OK" -eq 0 ]; then
  say "2/4 Building the native pack"
  "$PY" "$ROOT/terminal/tools/iq_pack.py" --gguf "$MODEL_DIR/$TRUNK" --out "$PACK_DIR" --compat-bf16
  pack_complete || die "iq_pack.py did not leave a complete pack in $PACK_DIR (native_experts.txt is the completion marker)."
fi
if [ ! -f "$PACK_DIR/expert-profile.bin" ]; then
  say "3/4 Writing the even expert profile (40 layers x 256 experts)"
  "$PY" "$ROOT/terminal/tools/make_profile.py" --no-base --n-layer 40 --n-expert 256 \
    --out "$PACK_DIR/expert-profile.bin"
  [ -f "$PACK_DIR/expert-profile.bin" ] || die "make_profile.py did not write $PACK_DIR/expert-profile.bin."
fi
if [ "$MTP_OK" -eq 0 ]; then
  say "4/4 Turning the MTP sidecar into a drafter runtime"
  "$PY" "$ROOT/terminal/tools/mtp_qwen4_rt.py" --gguf "$MODEL_DIR/$MTP" --out "$PACK_DIR/mtp-rt"
  mtp_complete || die "mtp_qwen4_rt.py did not leave a complete drafter runtime in $PACK_DIR/mtp-rt (complete.json is the completion record)."
fi

say "Writing the run config"
"$PY" - "$ROOT" "$MODEL_DIR" "$PACK_DIR" "$CONFIG" "$SHARED" "$HOST" "$PORT" "$ARCH_BASE" "$VRAM_MIB" "$VISION_EXE" "$MODEL_DIR/mmproj-F16.gguf" "$MODEL_DIR/$SHARD1" <<'PY'
import json, os, sys
from pathlib import Path
root, m, p, cfg_path, shared_path, host, port, arch_base, vram_mib, vision_exe, mmproj, shard1 = sys.argv[1:]
# Turing (sm_75) or any card under 12 GB: int8 KV streaming + an auto-sized expert cache fit the smaller VRAM, and
# the bitwise Turing kernel series is opt-in (STRATA_SM75_PERF). Larger cards keep the full-resident --kv-grow path.
low_vram = arch_base == "75" or int(vram_mib) < 12288
trunk = str(Path(m) / "trunk40/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf")
args = [
    "--pack", str(Path(p)),
    "--native", trunk,
    "--native-dense-gguf", trunk,
    "--ple-gguf", str(Path(m) / "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"),
    "--expert-profile", str(Path(p) / "expert-profile.bin"),
    "--mtp", str(Path(p) / "mtp-rt"),
    "--spec", "2", "--prefill", "auto", "--max-context", "131072",
]
env = {}
if low_vram:
    args += ["--kv", "int8", "--kv-resident", "32768", "--expert-cache", "auto", "--vram-reserve-mib", "512"]
    env["STRATA_SM75_PERF"] = "1"
else:
    args += ["--kv-grow", "--vram-reserve-mib", "512"]
# The picture reader on the CPU (gpu:false) leaves the whole card to the engine; added only when it was built.
vision_on = low_vram and Path(vision_exe).is_file() and Path(mmproj).is_file()
if vision_on:
    args.append("--vision")
cfg = {
    "exe": str(Path(root) / "build-q4lite/strata"),
    "args": args,
    "cwd": str(Path(root)),
    "tokenizer": str(Path(p) / "tokenizer"),
    "model_name": "qwen4-35b-a3b_strata-ud-iq4_xs",
    "aliases": ["qwen4", "qwen4-35b", "Qwen4-35B-A3B"],
    "display_name": "Qwen4-35B-A3B UD-IQ4_XS (strata, MTP)",
    "log": str(Path(root) / "terminal/strata-qwen4-strata-ud-iq4_xs.log"),
    "port": int(port), "gpu": 0, "host": host,
    "open_browser": False, "answer_room": True, "reasoning_budget_tokens": 512,
}
if env:
    cfg["env"] = env
if vision_on:
    cfg["vision"] = {
        "exe": vision_exe, "mmproj": mmproj, "model": shard1,
        "gpu": False, "max_tokens": 1024, "threads": min(16, os.cpu_count() or 8),
    }
def publish(path, obj):
    # Write beside the target, then rename: a crash never leaves a half-written config.
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)

publish(cfg_path, cfg)
# Shared settings belong to the user: keep every existing key, only fill in missing defaults.
shared = {}
if Path(shared_path).exists():
    shared = json.loads(Path(shared_path).read_text(encoding="utf-8"))
shared.setdefault("max_tokens", 65536)
publish(shared_path, shared)
print("wrote", cfg_path)
print("wrote", shared_path)
PY

if [ "$UPDATE" -eq 1 ]; then
  say "Updated and rebuilt"
  printf 'Start or restart the service now? [y/N] '
  read -r ANSWER || ANSWER=""
  case "$ANSWER" in
    y|Y|yes|YES) ;;
    *) say "Not started. Start later with: $0"; exit 0 ;;
  esac
  # The old instance holds the port and the VRAM: stop it (identity-checked) before starting the new one.
  stop_instance
  VRAM_FREE_MIB="$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)"
  [ "${VRAM_FREE_MIB:-0}" -ge "$VRAM_NEED_MIB" ] || die "GPU 0 has only ${VRAM_FREE_MIB:-0} MiB free after stopping; serving needs about ${VRAM_NEED_MIB} MiB."
  SERVE=1
fi

if [ "$SERVE" -eq 0 ]; then
  say "Ready (--build-only). Start with: cd terminal && .venv/bin/python -m serve.server --engine strata --config $(basename "$CONFIG") --host $HOST --port $PORT"
  exit 0
fi

say "Serving on http://$HOST:$PORT/v1 (Ctrl-C stops; the first load takes 1-3 minutes)"
cd "$ROOT/terminal"
exec "$PY" -m serve.server --engine strata --config "$(basename "$CONFIG")" --host "$HOST" --port "$PORT"
