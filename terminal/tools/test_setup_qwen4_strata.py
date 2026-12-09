"""Tests for Qwen4-35B-A3B on the Strata project's engine (--family qwen4-strata): the separate family table,
the _strata / _strata-poly naming coexistence, config attribution (longest-tag rule), and the phase-2 delegation
installer. No GPU or network needed.

    python -m unittest tools.test_setup_qwen4_strata
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import setup  # noqa: E402


def quiet(fn, *args, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        return fn(*args, **kw), out.getvalue()


def write_strata_cfg(tmp: Path, name: str = "strata-qwen4-strata-ud-iq4_xs.json", kv: str = "int8") -> Path:
    """A minimal strata-route run config: enough for choices_from_config / calibration_targets."""
    cfg = {
        "exe": str(tmp / "build-q4lite/strata"),
        "args": ["--pack", str(tmp / "pack"), "--native", str(tmp / "trunk.gguf"),
                 "--spec", "2", "--prefill", "auto", "--max-context", "131072",
                 "--kv", kv, "--kv-resident", "32768", "--vram-reserve-mib", "512", "--vision"],
        "cwd": str(tmp),
        "model_name": "qwen4-35b-a3b_strata-" + name[len("strata-qwen4-strata-"):-len(".json")],
        "aliases": ["qwen4", "qwen4-35b", "Qwen4-35B-A3B"],
        "vision": {"gpu": False},
        "port": 8080, "host": "127.0.0.1", "gpu": 0,
    }
    p = tmp / name
    p.write_text(json.dumps(cfg), encoding="utf-8")
    return p


class FamilyTable(unittest.TestCase):
    def test_isolated_from_pinned_tables(self):
        self.assertNotIn("qwen4-strata", setup.FAMILIES)
        self.assertNotIn("qwen4-strata", setup.OWN_PATH_FAMILIES)
        self.assertNotIn("qwen4-strata", setup.QWEN4_FAMILIES)
        self.assertIn("qwen4-strata", setup.QWEN4_STRATA_FAMILIES)
        fam = setup.QWEN4_STRATA_FAMILIES["qwen4-strata"]
        self.assertEqual(fam["engine"], "strata")
        self.assertEqual(fam["arch"], "qwen4exp")
        # the upstream route keeps its own engine value (pinned by test_setup_qwen4)
        self.assertEqual(setup.QWEN4_FAMILIES["qwen4"]["engine"], "poly")
        self.assertEqual(setup.QWEN4_FAMILIES["qwen4-gsq"]["engine"], "poly")

    def test_names_coexist_and_tags_unchanged(self):
        fam = setup.QWEN4_STRATA_FAMILIES["qwen4-strata"]
        self.assertEqual(fam["name"], "qwen4-35b-a3b_strata")
        self.assertEqual(setup.QWEN4_FAMILIES["qwen4"]["name"], "qwen4-35b-a3b_strata-poly")
        self.assertEqual(setup.QWEN4_FAMILIES["qwen4-gsq"]["name"], "qwen4-35b-a3b-gsq-rco_strata-poly")
        # tags are pinned by the upstream config-file-name assertions: they must not move
        self.assertEqual(fam["tag"], "qwen4-strata-")
        self.assertEqual(setup.QWEN4_FAMILIES["qwen4"]["tag"], "qwen4-")
        self.assertEqual(setup.QWEN4_FAMILIES["qwen4-gsq"]["tag"], "qwen4-gsq-")
        # the strata tag extends the upstream one, so the longest-prefix rule needs its extra length
        self.assertTrue(fam["tag"].startswith(setup.QWEN4_FAMILIES["qwen4"]["tag"]))
        self.assertGreater(len(fam["tag"]), len(setup.QWEN4_FAMILIES["qwen4"]["tag"]))

    def test_sizes_and_family_models(self):
        fam = setup.QWEN4_STRATA_FAMILIES["qwen4-strata"]
        self.assertEqual(set(fam["models"]), {"UD-IQ4_XS", "UD-Q5_K_M"})
        for d in fam["models"].values():
            self.assertGreater(d["ram_gb"], 0)
            self.assertGreater(d["download_gb"], 0)
        self.assertEqual(setup.family_models("qwen4-strata"), fam["models"])

    def test_models_json_keys_follow_the_family_name(self):
        reg = json.loads((ROOT / "models.json").read_text(encoding="utf-8"))
        name = setup.QWEN4_STRATA_FAMILIES["qwen4-strata"]["name"]
        self.assertIn(f"{name}-ud-iq4_xs", reg)
        self.assertIn(f"{name}-ud-q5_k_m", reg)
        self.assertNotIn("qwen4-35b-a3b-ud-iq4_xs", reg)
        self.assertIn("qwen4", reg[f"{name}-ud-iq4_xs"]["aliases"])

    def test_menu_union_offers_strata_before_poly(self):
        # the menu's `rest` list splats this union: strata first is the owner's default-preference rule
        union = {**setup.QWEN4_STRATA_FAMILIES, **setup.QWEN4_FAMILIES}
        self.assertEqual(list(union)[0], "qwen4-strata")

    def test_calibration_skips_the_strata_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_strata_cfg(Path(tmp))
            self.assertEqual(setup.calibration_targets([p], None, None), [])


class ConfigAttribution(unittest.TestCase):
    def test_strata_config_attributed_to_its_own_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_strata_cfg(Path(tmp))
            ch = setup.choices_from_config(p)
            self.assertEqual(ch["family"], "qwen4-strata")
            self.assertEqual(ch["model"], "UD-IQ4_XS")
            self.assertEqual(ch["kv"], "int8")
            self.assertEqual(ch["context"], 131072)
            self.assertEqual(ch["vision"], "cpu")

    def test_strata_kv_passes_only_int8_and_q4_0(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            self.assertEqual(setup.choices_from_config(write_strata_cfg(t, kv="q4_0"))["kv"], "q4_0")
            self.assertIsNone(setup.choices_from_config(write_strata_cfg(t, kv="fp16"))["kv"])
            self.assertIsNone(setup.choices_from_config(write_strata_cfg(t, kv="nvfp4"))["kv"])

    def test_q5_size_attributed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write_strata_cfg(Path(tmp), name="strata-qwen4-strata-ud-q5_k_m.json", kv="q4_0")
            ch = setup.choices_from_config(p)
            self.assertEqual(ch["family"], "qwen4-strata")
            self.assertEqual(ch["model"], "UD-Q5_K_M")

    def test_upstream_config_still_attributed_to_poly_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            cfg = {"exe": str(t / "engine-poly/strata-poly"),
                   "args": ["--model", str(t / "shard1.gguf"), "--max-context", "65536", "--kv", "fp16"],
                   "cwd": str(t), "port": 8080, "host": "127.0.0.1", "gpu": 0}
            p = t / "strata-qwen4-ud-iq4_xs.json"
            p.write_text(json.dumps(cfg), encoding="utf-8")
            ch = setup.choices_from_config(p)
            self.assertEqual(ch["family"], "qwen4")
            self.assertEqual(ch["model"], "UD-IQ4_XS")
            self.assertEqual(ch["kv"], "fp16")


class DelegationInstaller(unittest.TestCase):
    """Phase 2: install_qwen4_strata delegates UD-IQ4_XS to qwen4-run.sh and refuses other sizes."""

    def _call(self, root: Path, model=None, call_rc=0):
        a = argparse.Namespace(model=model)
        with mock.patch.object(setup, "ROOT", root), \
                mock.patch.object(setup.subprocess, "call", return_value=call_rc) as call:
            rc, out = quiet(setup.install_qwen4_strata, a, "qwen4-strata",
                            {"index": 0, "name": "RTX 2080 Ti", "vram_gb": 11.0, "arch": 75, "count": 1},
                            False, None, [], 46.0, root.parent / "data", [], 8080, None)
        return rc, out, call

    def test_delegates_iq4_xs_to_the_launcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "terminal").mkdir()
            launcher = t / "qwen4-run.sh"
            launcher.write_text("#!/usr/bin/env bash\n")
            rc, out, call = self._call(t / "terminal")
            self.assertEqual(rc, 0)
            call.assert_called_once_with(["bash", str(launcher)])
            self.assertIn("qwen4-run.sh", out)

    def test_default_size_is_iq4_xs(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "terminal").mkdir()
            (t / "qwen4-run.sh").write_text("#!/usr/bin/env bash\n")
            rc, _out, call = self._call(t / "terminal", model=None)
            self.assertEqual(rc, 0)
            self.assertTrue(call.called)

    def test_launcher_exit_code_is_forwarded(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "terminal").mkdir()
            (t / "qwen4-run.sh").write_text("#!/usr/bin/env bash\n")
            rc, _out, _call = self._call(t / "terminal", call_rc=3)
            self.assertEqual(rc, 3)

    def test_q5_refused_with_phase3_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "terminal").mkdir()
            (t / "qwen4-run.sh").write_text("#!/usr/bin/env bash\n")
            with self.assertRaises(SystemExit) as cm:
                self._call(t / "terminal", model="UD-Q5_K_M")
            self.assertEqual(cm.exception.code, 1)

    def test_missing_launcher_fails_before_any_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "terminal").mkdir()
            with self.assertRaises(SystemExit) as cm:
                self._call(t / "terminal")
            self.assertEqual(cm.exception.code, 1)


if __name__ == "__main__":
    unittest.main()