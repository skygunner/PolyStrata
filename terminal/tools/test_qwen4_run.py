"""Behavioral tests for the thin qwen4-run.sh launcher.

The launcher keeps --help and --stop native and forwards everything else to
setup.sh --family qwen4-strata (--build-only becomes --build --no-start). The
install/build/completion/update logic it used to carry now lives in terminal/setup.py
and is tested in tools/test_setup_qwen4_strata.py; these tests cover only the shell.
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CONFIG_NAME = "strata-qwen4-strata-ud-iq4_xs.json"


def put(path: Path, data: bytes = b"x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def executable(path: Path, text: str) -> None:
    put(path, textwrap.dedent(text).encode())
    path.chmod(0o755)


class ThinLauncherTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name) / "clone"
        self.root.mkdir()
        self.script = self.root / "qwen4-run.sh"
        shutil.copy2(REPO / "qwen4-run.sh", self.script)
        self.forward_log = Path(self.td.name) / "forward.log"
        # a fake setup.sh records the arguments the launcher forwards, then exits
        executable(self.root / "setup.sh", """\
            #!/usr/bin/env bash
            printf '%s\\n' "$*" >> "$FORWARD_LOG"
        """)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]

    def tearDown(self):
        self.td.cleanup()

    def env(self, **extra):
        env = os.environ.copy()
        for k in list(env):                      # deterministic: no inherited QWEN4_* overrides
            if k.startswith("QWEN4_"):
                del env[k]
        env.update({"FORWARD_LOG": str(self.forward_log), "HOME": str(Path(self.td.name) / "home")})
        env.update({k: str(v) for k, v in extra.items()})
        return env

    def run_script(self, *args, stdin="", **extra):
        return subprocess.run([str(self.script), *args], env=self.env(**extra), text=True, input=stdin,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)

    def forwarded(self):
        return self.forward_log.read_text(encoding="utf-8").strip() if self.forward_log.exists() else ""

    def make_venv(self):
        executable(self.root / "terminal/.venv/bin/python", "#!/usr/bin/env bash\nexit 0\n")

    def reap(self, proc):
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    def spawn_fake_server(self, cwd, config_name=CONFIG_NAME, config_arg=None, setup_form=False):
        """A process whose command line and working directory look like this launcher's server.
        config_arg: the literal --config value. setup_form: mimic setup's start() exactly — it runs
        `python .../serve/server.py --config <absolute path>` (file path, not the `-m serve.server` module form)."""
        sleeper = Path(self.td.name) / "sleeper.py"
        put(sleeper, b"import time\ntime.sleep(120)\n")
        Path(cwd).mkdir(parents=True, exist_ok=True)
        if setup_form:
            cmd = [sys.executable, str(sleeper), str(Path(cwd) / "serve" / "server.py"), "--engine", "strata",
                   "--config", str(Path(cwd) / config_name), "--port", "8080"]
        else:
            cmd = [sys.executable, str(sleeper), "-m", "serve.server", "--config",
                   config_arg if config_arg is not None else config_name]
        proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(self.reap, proc)
        return proc

    # ---- native --help and --stop --------------------------------------------------------------------------

    def test_help_prints_only_the_comment_header(self):
        result = self.run_script("--help")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertNotIn("set -euo pipefail", result.stdout)
        self.assertNotIn("ROOT=", result.stdout)
        self.assertEqual(self.forwarded(), "")           # --help never reaches setup.sh

    def test_stop_ends_the_server_for_this_config(self):
        self.make_venv()
        proc = self.spawn_fake_server(self.root / "terminal")
        result = self.run_script("--stop")
        self.assertEqual(result.returncode, 0, result.stdout)
        proc.wait(timeout=15)
        self.assertIsNotNone(proc.poll())
        self.assertEqual(self.forwarded(), "")           # --stop is native, not forwarded

    def test_stop_ends_server_started_by_setup(self):
        # setup's start() runs `python .../serve/server.py --config <absolute path>`: --stop must match the
        # file-path cmdline form AND the full config path (the old launcher used `-m serve.server` + basename)
        self.make_venv()
        proc = self.spawn_fake_server(self.root / "terminal", setup_form=True)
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

    # ---- forwarding to setup.sh ----------------------------------------------------------------------------

    def test_plain_run_forwards_the_family(self):
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.forwarded(), "--family qwen4-strata")

    def test_build_only_becomes_no_start(self):
        result = self.run_script("--build-only")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.forwarded(), "--family qwen4-strata --no-start")

    def test_rebuild_becomes_build(self):
        result = self.run_script("--rebuild")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.forwarded(), "--family qwen4-strata --build")

    def test_download_is_dropped_setup_fetches_by_default(self):
        result = self.run_script("--download")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.forwarded(), "--family qwen4-strata")

    def test_obsolete_update_handoff_is_dropped(self):
        result = self.run_script("--update-handoff")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.forwarded(), "--family qwen4-strata")

    def test_update_forwards_verbatim(self):
        result = self.run_script("--update")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.forwarded(), "--family qwen4-strata --update")

    def test_check_forwards_verbatim(self):
        result = self.run_script("--check")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.forwarded(), "--family qwen4-strata --check")

    def test_extra_flags_forward_verbatim(self):
        result = self.run_script("--no-start", "--port", "9999", "--yes")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.forwarded(), "--family qwen4-strata --no-start --port 9999 --yes")

    def test_env_host_port_model_dir_map_to_flags(self):
        result = self.run_script("--no-start", QWEN4_HOST="0.0.0.0", QWEN4_PORT="9999",
                                 QWEN4_MODEL_DIR="/tmp/qwen4-models")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.forwarded(),
                         "--family qwen4-strata --no-start --host 0.0.0.0 --port 9999 --models-dir /tmp/qwen4-models")


if __name__ == "__main__":
    unittest.main()