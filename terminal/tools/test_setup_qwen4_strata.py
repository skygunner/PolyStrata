"""Tests for Qwen4-35B-A3B on the Strata project's engine (--family qwen4-strata): the separate family table,
the _strata / _strata-poly naming coexistence, config attribution (longest-tag rule), the rich installer, the
--update guard (H3), and the pack/drafter completion rules migrated from the old qwen4-run.sh. No GPU or network.

    python -m unittest tools.test_setup_qwen4_strata
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import textwrap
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


def put(path: Path, data: bytes = b"x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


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


class RichInstaller(unittest.TestCase):
    """Phase 3: install_qwen4_strata does the full install itself (CC routing, four-step chain, config, start),
    with setup-arg passthrough and Q5_K_M.  Build / download / start are mocked; the config write and carry are real."""

    def _tree(self, t: Path):
        repo = t
        term = repo / "terminal"
        term.mkdir(parents=True, exist_ok=True)
        data = repo / "data"
        md = data / "models" / "Qwen4-35B-A3B-GGUF"
        for sub in ("UD-IQ4_XS", "UD-Q5_K_M", "MTP", "trunk40"):
            (md / sub).mkdir(parents=True, exist_ok=True)
        for q in ("UD-IQ4_XS", "UD-Q5_K_M"):
            for i in (1, 2):
                (md / q / f"Qwen4-35B-A3B-{q}-0000{i}-of-00002.gguf").write_bytes(b"x")
        for s in ("mtp-Qwen4-35B-A3B-Q8_0.gguf", "mtp-Qwen4-35B-A3B-Q5_K_M.gguf"):
            (md / "MTP" / s).write_bytes(b"x")
        (md / "mmproj-F16.gguf").write_bytes(b"x")
        (md / "trunk40" / "Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf").write_bytes(b"x")
        pack = data / "packs" / "qwen4-35b-ud-iq4_xs-trunk40"
        pack.mkdir(parents=True, exist_ok=True)
        (repo / "build-q4lite").mkdir(exist_ok=True)
        (repo / "build-vision" / "bin").mkdir(parents=True, exist_ok=True)
        return repo, term, data, md

    def _ns(self, data, **kw):
        d = dict(model=None, mtp_quant=None, no_start=True, build=False, yes=True, vision=None, kv=None,
                 context=None, host=None, api_key=None, browser=None, vram_reserve_mib=None, vision_tokens=None,
                 models_dir=str(data / "models"))
        d.update(kw)
        return argparse.Namespace(**d)

    def _call(self, t, gpu=None, hip=False, multi=None, ram=46.0, port=8080, ns=None, free="11264, 10800"):
        repo, term, data, md = self._tree(t)
        a = ns if ns is not None else self._ns(data)
        gpu = gpu or {"index": 0, "name": "RTX 2080 Ti", "vram_gb": 11.0, "arch": "75", "count": 1}
        eng = repo / "build-q4lite" / "strata"
        vexe = repo / "build-vision" / "bin" / "strata-vision"
        trunk = md / "trunk40" / "Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf"
        with mock.patch.object(setup, "ROOT", term), \
                mock.patch.object(setup, "out", return_value=free), \
                mock.patch.object(setup, "free_gb", return_value=200.0), \
                mock.patch.object(setup, "pip_install"), \
                mock.patch.object(setup, "done", return_value=True), \
                mock.patch.object(setup, "download"), \
                mock.patch.object(setup, "verify_sha256"), \
                mock.patch.object(setup, "run"), \
                mock.patch.object(setup, "qwen4_strata_build_engine", return_value=eng) as be, \
                mock.patch.object(setup, "qwen4_strata_build_vision", return_value=vexe), \
                mock.patch.object(setup, "qwen4_strata_artifacts", return_value=trunk) as art, \
                mock.patch.object(setup, "write_run_script", return_value=term / "run-x.sh"), \
                mock.patch.object(setup, "start", return_value=0) as st:
            rc, out = quiet(setup.install_qwen4_strata, a, "qwen4-strata", gpu, hip, None,
                            multi or [], ram, data, [], port, None)
        cfgp = term / f"strata-qwen4-strata-{(a.model or 'UD-IQ4_XS').lower()}.json"
        cfg = json.loads(cfgp.read_text(encoding="utf-8")) if cfgp.is_file() else None
        return rc, out, cfg, dict(be=be, art=art, st=st, repo=repo, term=term, data=data, md=md)

    def test_iq4_xs_writes_strata_config_sm75_args(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, out, cfg, h = self._call(Path(tmp))
            self.assertEqual(rc, 0)
            self.assertEqual(cfg["engine"], "qwen4-strata")
            self.assertEqual(cfg["mtp_quant"], "q8")
            self.assertEqual(cfg["model_name"], "qwen4-35b-a3b_strata-ud-iq4_xs")
            self.assertTrue(cfg["exe"].endswith("build-q4lite/strata"))
            self.assertEqual(cfg["env"]["STRATA_SM75_PERF"], "1")
            for flag, val in (("--kv", "int8"), ("--kv-resident", "32768"), ("--expert-cache", "auto"),
                              ("--max-context", "131072"), ("--prefill", "auto"), ("--spec", "2")):
                self.assertEqual(cfg["args"][cfg["args"].index(flag) + 1], val)
            self.assertIn("--vision", cfg["args"])
            self.assertFalse(cfg["vision"]["gpu"])
            self.assertIn("qwen4", cfg["aliases"])
            h["st"].assert_not_called()                      # --no-start
            h["be"].assert_called_once()
            h["art"].assert_called_once()

    def test_q5_k_m_installs_without_the_bare_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            ns = self._ns(t / "data", model="UD-Q5_K_M")
            rc, out, cfg, h = self._call(t, ns=ns)
            self.assertEqual(rc, 0)
            self.assertEqual(cfg["model_name"], "qwen4-35b-a3b_strata-ud-q5_k_m")
            self.assertNotIn("aliases", cfg)                 # the bare qwen4 alias stays with the default IQ4_XS tier
            self.assertIn("qwen4-35b-ud-q5_k_m-trunk40", cfg["args"][cfg["args"].index("--pack") + 1])

    def test_mtp_quant_q5_selects_the_q5_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            ns = self._ns(t / "data", mtp_quant="q5")
            rc, out, cfg, h = self._call(t, ns=ns)
            self.assertEqual(cfg["mtp_quant"], "q5")
            self.assertIn("mtp-Qwen4-35B-A3B-Q5_K_M.gguf", out)
            self.assertEqual(h["art"].call_args[0][4].name, "mtp-Qwen4-35B-A3B-Q5_K_M.gguf")

    def test_port_host_context_passthrough(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            ns = self._ns(t / "data", host="0.0.0.0", context=65536)
            rc, out, cfg, h = self._call(t, port=9090, ns=ns)
            self.assertEqual(cfg["port"], 9090)
            self.assertEqual(cfg["host"], "0.0.0.0")
            self.assertEqual(cfg["args"][cfg["args"].index("--max-context") + 1], "65536")

    def test_big_card_uses_kv_grow_and_no_sm75_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            gpu = {"index": 0, "name": "RTX 4090", "vram_gb": 24.0, "arch": "89", "count": 1}
            rc, out, cfg, h = self._call(t, gpu=gpu, free="24576, 24000")
            self.assertIn("--kv-grow", cfg["args"])
            self.assertNotIn("--kv-resident", cfg["args"])
            self.assertNotIn("env", cfg)
            self.assertNotIn("--vision", cfg["args"])        # vision defaults off on a big card (the launcher's rule)

    def test_explicit_vram_reserve_is_carried(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            ns = self._ns(t / "data", vram_reserve_mib=900)
            rc, out, cfg, h = self._call(t, ns=ns)
            self.assertEqual(cfg["args"][cfg["args"].index("--vram-reserve-mib") + 1], "900")

    def test_hip_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as cm:
                self._call(Path(tmp), hip=True)
            self.assertEqual(cm.exception.code, 1)

    def test_multi_gpu_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as cm:
                self._call(Path(tmp), multi=[0, 1])
            self.assertEqual(cm.exception.code, 1)

    def test_unknown_size_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            with self.assertRaises(SystemExit) as cm:
                self._call(t, ns=self._ns(t / "data", model="UD-Q9_XXL"))
            self.assertEqual(cm.exception.code, 1)

    def test_insufficient_free_vram_refused_when_serving(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            with self.assertRaises(SystemExit) as cm:
                self._call(t, ns=self._ns(t / "data", no_start=False), free="11264, 100")
            self.assertEqual(cm.exception.code, 1)

    def test_no_start_skips_the_serving_vram_floor(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, out, cfg, h = self._call(Path(tmp), free="11264, 100")   # no_start=True (default)
            self.assertEqual(rc, 0)
            h["st"].assert_not_called()

    def test_rerun_carries_a_user_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            repo, term, data, md = self._tree(t)
            cfgp = term / "strata-qwen4-strata-ud-iq4_xs.json"
            cfgp.write_text(json.dumps({"exe": str(repo / "build-q4lite/strata"), "args": ["--pack", str(data / "packs/x")],
                                        "engine": "qwen4-strata", "sampling": {"temperature": 0.7},
                                        "answer_room": False, "model_name": "qwen4-35b-a3b_strata-ud-iq4_xs"}), encoding="utf-8")
            rc, out, cfg, h = self._call(t)
            self.assertEqual(cfg["sampling"], {"temperature": 0.7})    # a key setup does not write: carried
            self.assertFalse(cfg["answer_room"])                       # the user's own value, not reset to True
            self.assertIn("kept from your earlier", out)


class UpdateGuard(unittest.TestCase):
    """H1/H2/H3: --update and a start must not run the generic draft-subset refresh / prefill upgrade on our config."""

    def test_detection(self):
        self.assertTrue(setup.qwen4_strata_config({"engine": "qwen4-strata"}))
        self.assertTrue(setup.qwen4_strata_config({"exe": "/x/build-q4lite/strata"}))
        self.assertFalse(setup.qwen4_strata_config({"exe": "/x/engine-poly/strata-poly"}))
        self.assertFalse(setup.qwen4_strata_config({"exe": "/x/engine/strata"}))
        self.assertFalse(setup.qwen4_strata_config({"exe": "/x/engine-cuda12/strata"}))
        self.assertFalse(setup.qwen4_strata_config({}))

    def test_update_rebuilds_and_rejudges_without_touching_draft_vocab(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            md = t / "models" / "Qwen4-35B-A3B-GGUF"
            (md / "trunk40").mkdir(parents=True)
            native = md / "trunk40" / "Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf"
            native.write_bytes(b"x")
            pack = t / "packs" / "qwen4-35b-ud-iq4_xs-trunk40"
            pack.mkdir(parents=True)
            (md / "MTP").mkdir()
            (md / "MTP" / "mtp-Qwen4-35B-A3B-Q8_0.gguf").write_bytes(b"x")
            cfg = {"engine": "qwen4-strata", "gpu": 0, "mtp_quant": "q8",
                   "args": ["--pack", str(pack), "--native", str(native)]}
            cfgp = t / "strata-qwen4-strata-ud-iq4_xs.json"
            cfgp.write_text(json.dumps(cfg), encoding="utf-8")
            a = argparse.Namespace(build=False)
            with mock.patch.object(setup, "ROOT", t / "terminal"), \
                    mock.patch.object(setup, "gpus", return_value=[{"index": 0, "arch": "75"}]), \
                    mock.patch.object(setup, "qwen4_strata_build_engine") as be, \
                    mock.patch.object(setup, "qwen4_strata_artifacts") as art, \
                    mock.patch.object(setup, "refresh_draft_vocab") as rdv, \
                    mock.patch.object(setup, "refresh_shared_draft_vocab") as rsv, \
                    mock.patch.object(setup, "upgrade_config") as uc, \
                    mock.patch.object(setup, "write_config") as wc:
                setup.update_qwen4_strata(cfg, cfgp, a)
            be.assert_called_once()
            art.assert_called_once()
            rdv.assert_not_called()
            rsv.assert_not_called()
            uc.assert_not_called()
            wc.assert_not_called()                             # the config (and its args) are left as they are

    def test_update_rejudges_a_schema1_runtime_and_reconverts_it(self):
        # The old launcher's "fast-forward to stricter rules re-judges the artifacts" test, relocated: a schema-1
        # runtime (sizes self-consistent, but carrying the trunk vocab) is incomplete under the schema-2 rules, so
        # the artifact step reconverts it. H3: the shared draft-vocab refresh is never what re-judges it.
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            pack, sidecar, rt = completion_tree(t)
            legacy = mtp_record(rt, sidecar, schema=1)
            legacy.pop("trunk_vocab", None)
            (rt / "complete.json").write_text(json.dumps(legacy), encoding="utf-8")
            # the trunk view already exists at the path artifacts() looks for, so the split step is skipped and
            # only the stale schema-1 drafter runtime is re-judged and reconverted
            trunk = t / "models" / "trunk40" / "Qwen4-35B-A3B-UD-IQ4_XS-trunk40.gguf"
            put(trunk)
            calls = []

            def fake_run(cmd, *a, **k):
                calls.append([str(x) for x in cmd])
                if any("mtp_qwen4_rt.py" in str(x) for x in cmd):
                    rec = mtp_record(rt, sidecar)              # the converter publishes a complete schema-2 set
                    (rt / "complete.json").write_text(json.dumps(rec), encoding="utf-8")
                return 0

            with mock.patch.object(setup, "run", side_effect=fake_run), \
                    mock.patch.object(setup, "refresh_draft_vocab") as rdv, \
                    mock.patch.object(setup, "refresh_shared_draft_vocab") as rsv:
                setup.qwen4_strata_artifacts(t, t / "models", pack, "UD-IQ4_XS", sidecar, Path(sys.executable))
            self.assertTrue(any("mtp_qwen4_rt.py" in " ".join(c) for c in calls), calls)
            record = json.loads((rt / "complete.json").read_text(encoding="utf-8"))
            self.assertEqual(record["schema"], 2)
            self.assertIs(record["trunk_vocab"], True)
            rdv.assert_not_called()
            rsv.assert_not_called()


def completion_tree(root: Path):
    """A complete trunk pack and a complete schema-2 drafter runtime beside a tiny MTP sidecar."""
    pack = root / "pack"
    sidecar = root / "models" / "MTP" / "mtp-Qwen4-35B-A3B-Q8_0.gguf"
    put(sidecar, b"sidecar-bytes")
    for rel in ("index.txt", "dense.bin", "conversions.json", "native_experts.txt", "expert-profile.bin",
                "tokenizer/vocab.json", "tokenizer/chat_template.jinja"):
        put(pack / rel)
    rt = pack / "mtp-rt"
    for name in ("dense.bin", "dense.txt", "experts.bin", "experts.txt"):
        put(rt / name)
    put(rt / "complete.json", json.dumps(mtp_record(rt, sidecar)).encode())
    return pack, sidecar, rt


def mtp_record(rt: Path, sidecar: Path, **overrides):
    record = {
        "schema": 2,
        "source": {"name": sidecar.name, "size": sidecar.stat().st_size},
        "artifacts": {n: (rt / n).stat().st_size for n in ("dense.bin", "dense.txt", "experts.bin", "experts.txt")},
        "indexer": True,
        "trunk_vocab": True,
    }
    record.update(overrides)
    return record


class CompletionRules(unittest.TestCase):
    """The pack/drafter completion rules migrated from qwen4-run.sh's pack_complete()/mtp_complete()."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.pack, self.sidecar, self.rt = completion_tree(Path(self.td.name))

    def tearDown(self):
        self.td.cleanup()

    def write(self, record):
        put(self.rt / "complete.json", json.dumps(record).encode())

    def test_complete_pack_is_reused(self):
        self.assertTrue(setup.qwen4_strata_pack_complete(self.pack))

    def test_pack_missing_a_required_file_is_rebuilt(self):
        (self.pack / "native_experts.txt").unlink()
        self.assertFalse(setup.qwen4_strata_pack_complete(self.pack))

    def test_complete_mtp_is_reused(self):
        self.assertTrue(setup.qwen4_strata_mtp_complete(self.pack, self.sidecar))

    def test_mtp_without_a_manifest_is_rebuilt(self):
        (self.rt / "complete.json").unlink()
        self.assertFalse(setup.qwen4_strata_mtp_complete(self.pack, self.sidecar))

    def test_mtp_without_the_indexer_marker_is_rebuilt(self):
        rec = mtp_record(self.rt, self.sidecar)
        del rec["indexer"]
        self.write(rec)
        self.assertFalse(setup.qwen4_strata_mtp_complete(self.pack, self.sidecar))

    def test_schema1_runtime_carrying_the_trunk_vocab_is_rebuilt(self):
        rec = mtp_record(self.rt, self.sidecar, schema=1)
        del rec["trunk_vocab"]
        self.write(rec)
        self.assertFalse(setup.qwen4_strata_mtp_complete(self.pack, self.sidecar))

    def test_mtp_without_the_trunk_vocab_marker_is_rebuilt(self):
        rec = mtp_record(self.rt, self.sidecar)
        del rec["trunk_vocab"]
        self.write(rec)
        self.assertFalse(setup.qwen4_strata_mtp_complete(self.pack, self.sidecar))

    def test_mtp_with_a_wrong_source_size_is_rebuilt(self):
        rec = mtp_record(self.rt, self.sidecar)
        rec["source"]["size"] += 1
        self.write(rec)
        self.assertFalse(setup.qwen4_strata_mtp_complete(self.pack, self.sidecar))

    def test_mtp_with_a_wrong_source_name_is_rebuilt(self):
        rec = mtp_record(self.rt, self.sidecar)
        rec["source"]["name"] = "someone-elses.gguf"
        self.write(rec)
        self.assertFalse(setup.qwen4_strata_mtp_complete(self.pack, self.sidecar))

    def test_mtp_with_a_wrong_artifact_size_is_rebuilt(self):
        rec = mtp_record(self.rt, self.sidecar)
        rec["artifacts"]["dense.bin"] += 1
        self.write(rec)
        self.assertFalse(setup.qwen4_strata_mtp_complete(self.pack, self.sidecar))

    def test_mtp_with_an_unknown_schema_is_rebuilt(self):
        self.write(mtp_record(self.rt, self.sidecar, schema=3))
        self.assertFalse(setup.qwen4_strata_mtp_complete(self.pack, self.sidecar))

    def test_mtp_with_an_unparsable_manifest_is_rebuilt(self):
        put(self.rt / "complete.json", b"{not json")
        self.assertFalse(setup.qwen4_strata_mtp_complete(self.pack, self.sidecar))

    def test_completion_checks_survive_python_optimize(self):
        # PYTHONOPTIMIZE=1 strips assert statements; the rules use explicit check lists, so -O must neither accept
        # a stale runtime nor degrade into "always reconvert". Proven in a real -O subprocess.
        code = textwrap.dedent(f"""
            import json, sys
            from pathlib import Path
            sys.path.insert(0, {str(ROOT)!r})
            import setup
            pack, sidecar, rt = Path({str(self.pack)!r}), Path({str(self.sidecar)!r}), Path({str(self.rt)!r})
            base = json.loads((rt / "complete.json").read_text())
            good = setup.qwen4_strata_mtp_complete(pack, sidecar)
            bad = []
            for mut in ("schema1", "no_indexer", "no_marker", "bad_size", "bad_name", "bad_artifact", "schema3"):
                r = json.loads(json.dumps(base))
                if mut == "schema1": r["schema"] = 1; r.pop("trunk_vocab", None)
                elif mut == "no_indexer": r.pop("indexer", None)
                elif mut == "no_marker": r.pop("trunk_vocab", None)
                elif mut == "bad_size": r["source"]["size"] += 1
                elif mut == "bad_name": r["source"]["name"] = "other.gguf"
                elif mut == "bad_artifact": r["artifacts"]["dense.bin"] += 1
                elif mut == "schema3": r["schema"] = 3
                (rt / "complete.json").write_text(json.dumps(r))
                bad.append(setup.qwen4_strata_mtp_complete(pack, sidecar))
            (rt / "complete.json").write_text("{{not json")
            bad.append(setup.qwen4_strata_mtp_complete(pack, sidecar))
            (rt / "complete.json").write_text(json.dumps(base))
            print(json.dumps({{"good": good, "bad": bad, "reused": setup.qwen4_strata_mtp_complete(pack, sidecar)}}))
        """)
        env = {**os.environ, "PYTHONOPTIMIZE": "1"}
        r = subprocess.run([sys.executable, "-O", "-c", code], capture_output=True, text=True, env=env, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        verdict = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertIs(verdict["good"], True)
        self.assertIs(verdict["reused"], True)                 # -O does not force a reconvert
        self.assertEqual(verdict["bad"], [False] * 8)          # every stale/broken record still rejected under -O


class BuildEngineArch(unittest.TestCase):
    """qwen4_strata_build_engine reuses a matching build and rebuilds a mismatched one (the old cmake-arch test)."""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.repo = Path(self.td.name)
        self.build = self.repo / "build-q4lite"
        self.build.mkdir()
        self.exe = self.build / "strata"

    def tearDown(self):
        self.td.cleanup()

    def cache(self, arch):
        (self.build / "CMakeCache.txt").write_text(f"CMAKE_CUDA_ARCHITECTURES:STRING={arch}\n", encoding="utf-8")

    def test_matching_arch_reuses_the_build(self):
        put(self.exe, b"#!/bin/sh\nexit 0\n")
        self.exe.chmod(0o755)
        self.cache("75-real;75-virtual")
        with mock.patch.object(setup, "run") as run:
            got = setup.qwen4_strata_build_engine(self.repo, "75", False)
        self.assertEqual(got, self.exe)
        run.assert_not_called()

    def test_mismatched_arch_rebuilds(self):
        put(self.exe, b"#!/bin/sh\nexit 0\n")
        self.cache("89-real;89-virtual")
        with mock.patch.object(setup, "run", return_value=0) as run:
            setup.qwen4_strata_build_engine(self.repo, "75", False)
        cmds = [" ".join(str(x) for x in c.args[0]) for c in run.call_args_list]
        self.assertTrue(any("75-real;75-virtual" in c and "-S" in c for c in cmds), cmds)
        self.assertTrue(any("--build" in c for c in cmds), cmds)

    def test_missing_engine_builds(self):
        with mock.patch.object(setup, "run", return_value=0) as run:
            setup.qwen4_strata_build_engine(self.repo, "75", False)
        self.assertTrue(run.called)

    def test_rebuild_flag_forces_a_build_even_when_matching(self):
        put(self.exe, b"#!/bin/sh\nexit 0\n")
        self.cache("75-real;75-virtual")
        with mock.patch.object(setup, "run", return_value=0) as run:
            setup.qwen4_strata_build_engine(self.repo, "75", True)
        self.assertTrue(run.called)


class PreflightPort(unittest.TestCase):
    """A busy port is refused before any install work (the old --check port test, at the install layer)."""

    def test_busy_port_is_refused_before_work(self):
        import socket
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            term = t / "terminal"
            term.mkdir()
            data = t / "data"
            (data / "models").mkdir(parents=True)
            gpu = {"index": 0, "name": "RTX 2080 Ti", "vram_gb": 11.0, "arch": "75", "count": 1}
            a = argparse.Namespace(model=None, mtp_quant=None, no_start=False, build=False, yes=True, vision=None,
                                   kv=None, context=None, host=None, api_key=None, browser=None,
                                   vram_reserve_mib=None, vision_tokens=None, models_dir=str(data / "models"))
            with socket.socket() as listener:
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind(("127.0.0.1", 0))
                listener.listen()
                port = listener.getsockname()[1]
                with mock.patch.object(setup, "ROOT", term), \
                        mock.patch.object(setup, "out", return_value="11264, 11000"), \
                        mock.patch.object(setup, "free_gb", return_value=200.0), \
                        mock.patch.object(setup, "pip_install") as pip, \
                        mock.patch.object(setup, "qwen4_strata_build_engine") as be:
                    with self.assertRaises(SystemExit):
                        quiet(setup.install_qwen4_strata, a, "qwen4-strata", gpu, False, None, [], 46.0,
                              data, [], port, None)
                pip.assert_not_called()                        # refused before the venv/build work
                be.assert_not_called()


if __name__ == "__main__":
    unittest.main()