#!/usr/bin/env bash
# Qwen4-35B-A3B on the Strata project's engine - thin launcher over the shared installer.
#
#   ./qwen4-run.sh                 install if needed, then serve
#   ./qwen4-run.sh --check         check this PC and exit
#   ./qwen4-run.sh --build-only    prepare the engine/artifacts idempotently, do not serve
#   ./qwen4-run.sh --rebuild       force an engine rebuild
#   ./qwen4-run.sh --update        fast-forward this checkout, rebuild, re-judge artifacts (does not serve)
#   ./qwen4-run.sh --stop          stop the server THIS checkout started (native; setup.sh has no equivalent)
#   ./qwen4-run.sh --help          show this help
#
# Install/build/update logic lives in terminal/setup.py (install_qwen4_strata / update_qwen4_strata).
# This file keeps only --stop, which must target this checkout's own server, and forwards everything else
# to setup.sh --family qwen4-strata, translating --build-only to --no-start and --rebuild to --build.
# Environment: QWEN4_HOST / QWEN4_PORT / QWEN4_MODEL_DIR map to --host / --port / --models-dir.
# The pack layout is fixed by the model family (DATA/packs/<family pack>); QWEN4_PACK_DIR is no longer used.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="strata-qwen4-strata-ud-iq4_xs.json"
ENGINE="$ROOT/build-q4lite/strata"

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
  sed -n '2,/^[^#]/{ /^[^#]/!p; }' "$0"
  exit 0
fi

# Stop only the server this checkout started: same working directory, same config, this checkout's engine.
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
    # the old launcher ran `python -m serve.server`; setup's start() runs `python .../serve/server.py`. Match both.
    if not ("serve.server" in a or any(x.endswith("serve/server.py") for x in a)) or "--config" not in a:
        continue
    i = a.index("--config")
    if i + 1 < len(a) and Path(a[i + 1]).name == config and link(pid, "cwd") == want_cwd:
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

if [ "${1:-}" = "--stop" ]; then
  stop_instance
  exit 0
fi

# Forward to the shared installer, translating this launcher's flag names to setup's:
#   --build-only -> --no-start   (prepare idempotently, do not serve; no forced rebuild)
#   --rebuild    -> --build      (force an engine rebuild)
#   --download   -> dropped      (setup fetches any missing model file by default)
#   --update-handoff -> dropped  (obsolete: setup's update re-execs via PULLED_ENV, not this flag)
#   --update / --check / everything else -> verbatim
args=()
for arg in "$@"; do
  case "$arg" in
    --build-only) args+=(--no-start) ;;
    --rebuild) args+=(--build) ;;
    --download|--update-handoff) ;;
    *) args+=("$arg") ;;
  esac
done
if [ -n "${QWEN4_HOST:-}" ]; then args+=(--host "$QWEN4_HOST"); fi
if [ -n "${QWEN4_PORT:-}" ]; then args+=(--port "$QWEN4_PORT"); fi
if [ -n "${QWEN4_MODEL_DIR:-}" ]; then args+=(--models-dir "$QWEN4_MODEL_DIR"); fi
exec "$ROOT/setup.sh" --family qwen4-strata ${args[@]+"${args[@]}"}
