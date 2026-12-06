"""Isolated behavioral tests for the repository's qwen4-run.sh launcher.

Fake hardware/build commands and tiny artifact files keep these tests offline: no GPU, download, compilation,
model conversion, or server is used.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SHARD1 = "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
SHARD2 = "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
MTP = "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"
TRUNK = "trunk40/Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf"
ARTIFACTS = ("dense.bin", "dense.txt", "experts.bin", "experts.txt")
CONFIG_NAME = "strata-qwen4-35b-ud-iq4_xs.json"

# The completion rules as published before the trunk-vocab dedup: schema 1, no trunk_vocab marker. A checkout on
# this version judges a legacy runtime complete, so a fast-forward to stricter rules must re-judge it.
SCHEMA1_RULES = '''mtp_complete() {
  [ -f "$MODEL_DIR/$MTP" ] || return 1
  python3 - "$PACK_DIR/mtp-rt" "$MODEL_DIR/$MTP" <<'PY'
import json, sys
from pathlib import Path
rt, src = Path(sys.argv[1]), Path(sys.argv[2])
try:
    m = json.loads((rt / "complete.json").read_text(encoding="utf-8"))
    checks = [
        m.get("schema") == 1,
        m.get("source", {}).get("name") == src.name,
        m.get("source", {}).get("size") == src.stat().st_size,
        "indexer" in m,
    ]
    checks += [m.get("artifacts", {}).get(name) == (rt / name).stat().st_size
               for name in ("dense.bin", "dense.txt", "experts.bin", "experts.txt")]
except Exception:
    sys.exit(1)
sys.exit(0 if all(checks) else 1)
PY
}
'''


def schema1_runner() -> str:
    """The launcher under test, with the pre-dedup drafter completion rules grafted in."""
    text = (REPO / "qwen4-run.sh").read_text(encoding="utf-8")
    current = re.search(r"^mtp_complete\(\) \{.*?^\}\n", text, re.S | re.M)
    if not current:
        raise RuntimeError("no mtp_complete() in the launcher under test")
    return text.replace(current.group(0), SCHEMA1_RULES)



def put(path: Path, data: bytes = b"x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def executable(path: Path, text: str) -> None:
    put(path, textwrap.dedent(text).encode())
    path.chmod(0o755)


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name) / "clone"
        self.root.mkdir()
        self.script = self.root / "qwen4-run.sh"
        shutil.copy2(REPO / "qwen4-run.sh", self.script)
        self.model = Path(self.td.name) / "models"
        self.pack = Path(self.td.name) / "pack"
        self.fake = Path(self.td.name) / "bin"
        self.fake.mkdir()
        self.cmake_log = Path(self.td.name) / "cmake.log"
        self.pip_log = Path(self.td.name) / "pip.log"
        self.tool_log = Path(self.td.name) / "tools.log"
        self.make_commands()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]

    def tearDown(self):
        self.td.cleanup()

    def make_commands(self):
        executable(self.fake / "nvidia-smi", """\
            #!/usr/bin/env bash
            if [[ "$*" == *"memory.total,memory.free,compute_cap"* ]]; then
              printf '%s, %s, %s\\n' "${FAKE_GPU_TOTAL:-12288}" "${FAKE_GPU_FREE:-12288}" "${FAKE_GPU_CC:-8.6}"
            else
              printf '%s\\n' "${FAKE_GPU_TOTAL:-12288}"
            fi
        """)
        executable(self.fake / "nvcc", """\
            #!/usr/bin/env bash
            printf 'Cuda compilation tools, release 12.8, V12.8.0\\n'
        """)
        executable(self.fake / "cmake", """\
            #!/usr/bin/env bash
            printf '%s\\n' "$*" >> "$CMAKE_LOG"
            if [ "$1" = "--build" ]; then
              mkdir -p "$TEST_ROOT/build-q4lite"
              printf x > "$TEST_ROOT/build-q4lite/strata"
              chmod +x "$TEST_ROOT/build-q4lite/strata"
            fi
        """)
        for name in ("ninja", "gcc-14", "g++-14"):
            executable(self.fake / name, "#!/usr/bin/env bash\nexit 0\n")

    def env(self, **extra):
        env = os.environ.copy()
        env.update({
            "PATH": str(self.fake) + os.pathsep + env["PATH"],
            "HOME": str(Path(self.td.name) / "home"),
            "QWEN4_MODEL_DIR": str(self.model),
            "QWEN4_PACK_DIR": str(self.pack),
            "QWEN4_HOST": "127.0.0.1",
            "QWEN4_PORT": str(self.port),
            "TEST_ROOT": str(self.root),
            "CMAKE_LOG": str(self.cmake_log),
            "PIP_LOG": str(self.pip_log),
            "TOOL_LOG": str(self.tool_log),
            "REAL_PYTHON": sys.executable,
            "FAKE_PUBLISH": str(Path(self.td.name) / "fake_publish.py"),
        })
        env.update({k: str(v) for k, v in extra.items()})
        return env

    def run_script(self, *args, stdin="", **extra):
        return subprocess.run([str(self.script), *args], env=self.env(**extra), text=True, input=stdin,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)

    def make_venv(self):
        executable(self.root / "terminal/.venv/bin/python", """\
            #!/usr/bin/env bash
            if [ "$1" = "-c" ]; then
              case "$2" in
                *"import numpy"*) exit "${REQUIREMENTS_STATUS:-0}" ;;
                *"import huggingface_hub"*) exit 0 ;;
              esac
            fi
            if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then
              printf '%s\\n' "$*" >> "$PIP_LOG"
              exit 0
            fi
            case "$1" in
              *.py) printf '%s\\n' "$*" >> "$TOOL_LOG"; exit 0 ;;
            esac
            exec "$REAL_PYTHON" "$@"
        """)
        put(self.root / "terminal/requirements.txt", b"# test fixture\n")

    def sources(self):
        for rel in (SHARD1, SHARD2, MTP, TRUNK):
            put(self.model / rel)

    def complete_pack(self):
        for rel in ("index.txt", "dense.bin", "conversions.json", "native_experts.txt",
                    "expert-profile.bin", "tokenizer/vocab.json", "tokenizer/chat_template.jinja"):
            put(self.pack / rel)

    def mtp_record(self, **overrides):
        rt = self.pack / "mtp-rt"
        record = {
            "schema": 2,
            "source": {"name": Path(MTP).name, "size": (self.model / MTP).stat().st_size},
            "artifacts": {name: (rt / name).stat().st_size for name in ARTIFACTS},
            "indexer": True,
            "trunk_vocab": True,
        }
        record.update(overrides)
        return record

    def write_record(self, record):
        put(self.pack / "mtp-rt/complete.json", json.dumps(record).encode())

    def complete_mtp(self, **overrides):
        rt = self.pack / "mtp-rt"
        for name in ARTIFACTS:
            put(rt / name)
        self.write_record(self.mtp_record(**overrides))

    def legacy_mtp(self):
        """A runtime converted before the dedup: schema 1, no trunk_vocab marker, sizes self-consistent."""
        rt = self.pack / "mtp-rt"
        for name in ARTIFACTS:
            put(rt / name)
        record = self.mtp_record(schema=1)
        del record["trunk_vocab"]
        self.write_record(record)

    def prepare_all(self):
        self.sources()
        self.complete_pack()
        self.complete_mtp()
        self.make_venv()

    def test_check_does_not_create_output_directories(self):
        result = self.run_script("--check")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("nothing was changed", result.stdout)
        for path in (self.model, self.pack, self.root / "terminal/.venv", self.root / "build-q4lite"):
            self.assertFalse(path.exists(), path)

    def test_check_rejects_insufficient_free_vram(self):
        result = self.run_script("--check", FAKE_GPU_FREE=1000)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("free", result.stdout.lower())
        self.assertFalse(self.model.exists())

    def test_check_rejects_a_busy_port_before_preparation(self):
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", self.port))
            listener.listen()
            result = self.run_script("--check")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("port", result.stdout.lower())
        self.assertFalse(self.cmake_log.exists())
        self.assertFalse(self.model.exists())

    def test_build_uses_detected_arch_full_requirements_and_merges_settings(self):
        self.prepare_all()
        put(self.root / "terminal/strata-qwen4-35b-ud-iq4_xs.shared-settings.json",
            json.dumps({"max_tokens": 123, "custom": "keep"}).encode())
        result = self.run_script("--build-only", FAKE_GPU_CC="9.0", REQUIREMENTS_STATUS=1)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("90-real;90-virtual", self.cmake_log.read_text())
        self.assertIn("-m pip install -q -r", self.pip_log.read_text())
        self.assertIn("terminal/requirements.txt", self.pip_log.read_text())
        shared = json.loads((self.root / "terminal/strata-qwen4-35b-ud-iq4_xs.shared-settings.json").read_text())
        self.assertEqual(shared, {"max_tokens": 123, "custom": "keep"})
        cfg = json.loads((self.root / "terminal/strata-qwen4-35b-ud-iq4_xs.json").read_text())
        self.assertEqual(cfg["aliases"], ["qwen4", "qwen4-35b", "Qwen4-35B-A3B"])
        self.assertFalse(list((self.root / "terminal").glob("*.tmp")))

    def test_pack_without_its_completion_marker_is_rebuilt(self):
        self.prepare_all()
        (self.pack / "native_experts.txt").unlink()
        executable(self.root / "build-q4lite/strata", "#!/usr/bin/env bash\nexit 0\n")
        result = self.run_script("--build-only")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("iq_pack.py", self.tool_log.read_text())

    def test_mtp_without_a_complete_manifest_is_rebuilt(self):
        self.prepare_all()
        (self.pack / "mtp-rt/complete.json").unlink()
        executable(self.root / "build-q4lite/strata", "#!/usr/bin/env bash\nexit 0\n")
        result = self.run_script("--build-only")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("mtp_qwen4_rt.py", self.tool_log.read_text())

    def test_mtp_runtime_from_before_the_indexer_is_rebuilt(self):
        # A drafter converted before the indexer existed is byte-consistent with its own record, so the sizes cannot
        # tell it apart. Without the marker the launcher must reconvert: serving it would silently keep the dense
        # attention approximation instead of the drafter's QSA selection.
        self.prepare_all()
        rt = self.pack / "mtp-rt"
        record = json.loads((rt / "complete.json").read_text(encoding="utf-8"))
        del record["indexer"]
        put(rt / "complete.json", json.dumps(record).encode())
        executable(self.root / "build-q4lite/strata", "#!/usr/bin/env bash\nexit 0\n")
        result = self.run_script("--build-only")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("mtp_qwen4_rt.py", self.tool_log.read_text())

    def test_mtp_runtime_with_the_indexer_marker_is_reused(self):
        self.prepare_all()
        executable(self.root / "build-q4lite/strata", "#!/usr/bin/env bash\nexit 0\n")
        result = self.run_script("--build-only")
        self.assertEqual(result.returncode, 0, result.stdout)
        logged = self.tool_log.read_text() if self.tool_log.exists() else ""
        self.assertNotIn("mtp_qwen4_rt.py", logged)

    def test_mtp_runtime_carrying_the_trunk_vocab_is_rebuilt(self):
        # A schema-1 runtime duplicates the trunk's embedding and head: ~1 GiB of VRAM the engine never reads. Its
        # four artifact sizes match its own record, so only the version and the marker reveal the old layout.
        self.prepare_all()
        self.legacy_mtp()
        executable(self.root / "build-q4lite/strata", "#!/usr/bin/env bash\nexit 0\n")
        result = self.run_script("--build-only")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("mtp_qwen4_rt.py", self.tool_log.read_text())

    def test_mtp_runtime_without_the_trunk_vocab_marker_is_rebuilt(self):
        self.prepare_all()
        record = self.mtp_record()
        del record["trunk_vocab"]
        self.write_record(record)
        executable(self.root / "build-q4lite/strata", "#!/usr/bin/env bash\nexit 0\n")
        result = self.run_script("--build-only")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("mtp_qwen4_rt.py", self.tool_log.read_text())

    def test_completion_checks_survive_python_optimize(self):
        # PYTHONOPTIMIZE=1 strips assert statements. Checks written as asserts would silently accept any parsable
        # completion record, and the launcher would serve a stale or half-written runtime.
        self.prepare_all()
        executable(self.root / "build-q4lite/strata", "#!/usr/bin/env bash\nexit 0\n")
        src_size = (self.model / MTP).stat().st_size
        bad_source = self.mtp_record(source={"name": Path(MTP).name, "size": src_size + 1})
        bad_name = self.mtp_record(source={"name": "someone-elses.gguf", "size": src_size})
        bad_size = self.mtp_record()
        bad_size["artifacts"]["dense.bin"] += 1
        no_indexer = self.mtp_record()
        del no_indexer["indexer"]
        no_marker = self.mtp_record()
        del no_marker["trunk_vocab"]
        legacy = self.mtp_record(schema=1)
        del legacy["trunk_vocab"]
        cases = {
            "schema-1-carrying-the-trunk-vocab": legacy,
            "missing-indexer-marker": no_indexer,
            "missing-trunk-vocab-marker": no_marker,
            "wrong-source-size": bad_source,
            "wrong-source-name": bad_name,
            "wrong-artifact-size": bad_size,
            "unknown-schema": self.mtp_record(schema=3),
        }
        for label, record in cases.items():
            with self.subTest(label):
                self.write_record(record)
                self.tool_log.unlink(missing_ok=True)
                result = self.run_script("--build-only", PYTHONOPTIMIZE="1")
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn("mtp_qwen4_rt.py", self.tool_log.read_text())
        with self.subTest("unparsable-record"):
            put(self.pack / "mtp-rt/complete.json", b"{not json")
            self.tool_log.unlink(missing_ok=True)
            result = self.run_script("--build-only", PYTHONOPTIMIZE="1")
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn("mtp_qwen4_rt.py", self.tool_log.read_text())

    def test_a_complete_runtime_is_reused_under_python_optimize(self):
        # The counterpart: -O must not degrade the check into "always reconvert".
        self.prepare_all()
        executable(self.root / "build-q4lite/strata", "#!/usr/bin/env bash\nexit 0\n")
        result = self.run_script("--build-only", PYTHONOPTIMIZE="1")
        self.assertEqual(result.returncode, 0, result.stdout)
        logged = self.tool_log.read_text() if self.tool_log.exists() else ""
        self.assertNotIn("mtp_qwen4_rt.py", logged)

    # ---- --stop and --update ---------------------------------------------------------------------------------

    def git(self, *args, cwd=None):
        return subprocess.run(["git", "-C", str(cwd or self.root), "-c", "user.email=t@example.invalid",
                               "-c", "user.name=Test", *args], capture_output=True, text=True)

    def make_checkout(self, upstream=True, diverge=False, runner=None):
        """A real git checkout of the launcher with a local bare remote: no network is used."""
        if runner is not None:
            self.script.write_text(runner, encoding="utf-8")
            self.script.chmod(0o755)
        self.git("init", "-q")
        self.git("symbolic-ref", "HEAD", "refs/heads/test")
        self.git("add", "qwen4-run.sh")
        self.git("commit", "-qm", "launcher")
        if not upstream:
            return
        remote = Path(self.td.name) / "remote.git"
        self.git("init", "-q", "--bare", str(remote), cwd=Path(self.td.name))
        # the bare HEAD must name the branch we push, or a clone of it checks out nothing and a later push fails
        self.git("symbolic-ref", "HEAD", "refs/heads/test", cwd=remote)
        self.git("remote", "add", "origin", str(remote))
        pushed = self.git("push", "-q", "-u", "origin", "test")
        self.assertEqual(pushed.returncode, 0, pushed.stderr)
        if diverge:
            put(self.root / "local.txt", b"local\n")
            self.git("add", "local.txt")
            self.git("commit", "-qm", "local work")
            self.advance_remote()

    def advance_remote(self, runner=None):
        """Put a commit on the remote that this checkout does not have; return its sha."""
        other = Path(self.td.name) / "other"
        if not other.exists():
            cloned = self.git("clone", "-q", str(Path(self.td.name) / "remote.git"), str(other), cwd=Path(self.td.name))
            self.assertEqual(cloned.returncode, 0, cloned.stderr)
        if runner is not None:
            script = other / "qwen4-run.sh"
            script.write_text(runner, encoding="utf-8")
            script.chmod(0o755)
            self.git("add", "qwen4-run.sh", cwd=other)
        put(other / "new.txt", b"new\n")
        self.git("add", "new.txt", cwd=other)
        self.git("commit", "-qm", "remote work", cwd=other)
        pushed = self.git("push", "-q", "origin", "test", cwd=other)
        self.assertEqual(pushed.returncode, 0, pushed.stderr)
        return self.git("rev-parse", "HEAD", cwd=other).stdout.strip()

    def publishing_converter(self):
        """Make the fake venv's mtp_qwen4_rt.py publish a complete schema-2 set, so a migration can succeed offline."""
        publish = Path(self.td.name) / "fake_publish.py"
        put(publish, textwrap.dedent("""\
            import json, sys
            from pathlib import Path
            out = Path(sys.argv[sys.argv.index("--out") + 1])
            src = Path(sys.argv[sys.argv.index("--gguf") + 1])
            out.mkdir(parents=True, exist_ok=True)
            for name in ("dense.bin", "dense.txt", "experts.bin", "experts.txt"):
                (out / name).write_bytes(b"new-" + name.encode())
            (out / "complete.json").write_text(json.dumps({
                "schema": 2,
                "source": {"name": src.name, "size": src.stat().st_size},
                "artifacts": {n: (out / n).stat().st_size for n in
                              ("dense.bin", "dense.txt", "experts.bin", "experts.txt")},
                "indexer": True, "trunk_vocab": True,}, indent=2) + "\\n")
        """).encode())
        executable(self.root / "terminal/.venv/bin/python", """\
            #!/usr/bin/env bash
            if [ "$1" = "-c" ]; then
              case "$2" in
                *"import numpy"*) exit "${REQUIREMENTS_STATUS:-0}" ;;
                *"import huggingface_hub"*) exit 0 ;;
              esac
            fi
            if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then
              printf '%s\\n' "$*" >> "$PIP_LOG"
              exit 0
            fi
            case "$1" in
              *mtp_qwen4_rt.py)
                printf '%s\\n' "$*" >> "$TOOL_LOG"
                exec "$REAL_PYTHON" "$FAKE_PUBLISH" "$@" ;;
              *.py) printf '%s\\n' "$*" >> "$TOOL_LOG"; exit 0 ;;
            esac
            exec "$REAL_PYTHON" "$@"
        """)
        return publish

    def reap(self, proc):
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    def spawn_fake_server(self, cwd, config_name=CONFIG_NAME):
        """A process whose command line and working directory look like this launcher's server."""
        sleeper = Path(self.td.name) / "sleeper.py"
        put(sleeper, b"import time\ntime.sleep(120)\n")
        Path(cwd).mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen([sys.executable, str(sleeper), "-m", "serve.server", "--config", config_name],
                                cwd=str(cwd), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(self.reap, proc)
        return proc

    def test_help_prints_only_the_comment_header(self):
        result = self.run_script("--help")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertNotIn("set -euo pipefail", result.stdout)
        self.assertNotIn("ROOT=", result.stdout)

    def test_stop_ends_the_server_for_this_config(self):
        self.make_venv()
        proc = self.spawn_fake_server(self.root / "terminal")
        result = self.run_script("--stop")
        self.assertEqual(result.returncode, 0, result.stdout)
        proc.wait(timeout=15)
        self.assertIsNotNone(proc.poll())

    def test_stop_leaves_a_different_checkout_alone(self):
        self.make_venv()
        proc = self.spawn_fake_server(Path(self.td.name) / "other-clone" / "terminal")
        result = self.run_script("--stop")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIsNone(proc.poll())

    def test_stop_leaves_a_different_config_alone(self):
        self.make_venv()
        proc = self.spawn_fake_server(self.root / "terminal", "someone-elses.json")
        result = self.run_script("--stop")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIsNone(proc.poll())

    def test_update_refuses_to_pull_over_local_changes(self):
        self.prepare_all()
        self.make_checkout()
        with (self.root / "qwen4-run.sh").open("a", encoding="utf-8") as f:
            f.write("# local edit\n")
        result = self.run_script("--update", stdin="n\n")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("local changes", result.stdout)
        # The user is not told to stash for a model upgrade: --build-only prepares and migrates without a git sync.
        self.assertIn("--build-only", result.stdout)

    def test_update_refuses_a_non_fast_forward(self):
        self.prepare_all()
        self.make_checkout(diverge=True)
        result = self.run_script("--update", stdin="n\n")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("fast-forward", result.stdout)

    def test_update_refuses_without_an_upstream(self):
        self.prepare_all()
        self.make_checkout(upstream=False)
        result = self.run_script("--update", stdin="n\n")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("upstream", result.stdout)
        # Upgrading the model must not require binding an upstream: say what does work without a git sync.
        self.assertIn("--build-only", result.stdout)

    def test_update_hands_off_to_the_target_commit_rules(self):
        # The verdicts used to be computed before the merge. A fast-forward that tightens the completion rules then
        # kept the pre-merge MTP_OK, and a runtime the new rules reject was still served. The runner must hand the
        # rest of the run to the target commit's copy, which re-judges the artifacts, and report success only when
        # the real state is correct.
        self.prepare_all()
        self.legacy_mtp()
        publish = self.publishing_converter()
        executable(self.root / "build-q4lite/strata", "#!/usr/bin/env bash\nexit 0\n")
        self.make_checkout(runner=schema1_runner())
        sha = self.advance_remote(runner=(REPO / "qwen4-run.sh").read_text(encoding="utf-8"))
        result = self.run_script("--update", stdin="n\n")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.git("rev-parse", "HEAD").stdout.strip(), sha)
        self.assertIn("mtp_qwen4_rt.py", self.tool_log.read_text())
        record = json.loads((self.pack / "mtp-rt/complete.json").read_text(encoding="utf-8"))
        self.assertEqual(record["schema"], 2)
        self.assertIs(record["trunk_vocab"], True)
        self.assertTrue(publish.exists())
        # one sync, one handoff, one restart question: no second fetch, no recursion, no double prompt
        self.assertEqual(result.stdout.count("Updating this checkout (fast-forward only)"), 1)
        self.assertEqual(result.stdout.count("Start or restart the service now?"), 1)
        self.assertEqual(result.stdout.count(" -> "), 1)
        self.assertIn("Not started", result.stdout)

    def test_update_without_a_move_keeps_the_current_verdicts(self):
        # Nothing changed on disk, so the running copy IS the target: no handoff, and a complete runtime is reused.
        self.prepare_all()
        executable(self.root / "build-q4lite/strata", "#!/usr/bin/env bash\nexit 0\n")
        self.make_checkout()
        result = self.run_script("--update", stdin="n\n")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("already up to date", result.stdout)
        self.assertEqual(result.stdout.count("Updating this checkout (fast-forward only)"), 1)
        self.assertEqual(result.stdout.count("Start or restart the service now?"), 1)
        logged = self.tool_log.read_text() if self.tool_log.exists() else ""
        self.assertNotIn("mtp_qwen4_rt.py", logged)

    def test_build_only_migrates_without_an_upstream_and_keeps_local_changes(self):
        # The dev shape: no tracking upstream and a tracked local edit. --build-only must still migrate the runtime,
        # and must not touch git or the user's edit.
        self.prepare_all()
        self.legacy_mtp()
        self.publishing_converter()
        executable(self.root / "build-q4lite/strata", "#!/usr/bin/env bash\nexit 0\n")
        self.make_checkout(upstream=False)
        models = self.root / "terminal/models.json"
        put(models, b'{"local": "edit"}\n')
        self.git("add", "terminal/models.json")
        self.git("commit", "-qm", "a tracked file the user edits")
        models.write_text('{"local": "edit kept"}\n', encoding="utf-8")
        result = self.run_script("--build-only", PYTHONOPTIMIZE="1")
        self.assertEqual(result.returncode, 0, result.stdout)
        record = json.loads((self.pack / "mtp-rt/complete.json").read_text(encoding="utf-8"))
        self.assertEqual(record["schema"], 2)
        self.assertIs(record["trunk_vocab"], True)
        self.assertEqual(models.read_text(encoding="utf-8"), '{"local": "edit kept"}\n')
        self.assertEqual(self.git("diff", "--name-only").stdout.strip(), "terminal/models.json")

    def test_update_fast_forwards_to_the_remote_commit(self):
        self.prepare_all()
        self.make_checkout()
        sha = self.advance_remote()
        result = self.run_script("--update", stdin="n\n")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.git("rev-parse", "HEAD").stdout.strip(), sha)

    def test_update_rebuilds_and_does_not_serve_without_a_yes(self):
        self.prepare_all()
        self.make_checkout()
        # a running service holds the GPU: an update must still be able to build
        result = self.run_script("--update", stdin="n\n", FAKE_GPU_FREE=1000)
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("--build", self.cmake_log.read_text())
        self.assertTrue((self.root / "terminal" / CONFIG_NAME).exists())

    def test_update_starts_the_service_on_a_yes(self):
        self.prepare_all()
        self.make_checkout()
        serve = self.root / "terminal/serve"
        put(serve / "__init__.py", b"")
        put(serve / "server.py", b"from pathlib import Path\nPath('serve-ran').write_text('yes')\n")
        result = self.run_script("--update", stdin="y\n")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertTrue((self.root / "terminal/serve-ran").exists())


if __name__ == "__main__":
    unittest.main()
