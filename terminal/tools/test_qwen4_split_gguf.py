"""terminal/tools/test_qwen4_split_gguf.py - the 40-block trunk view of a qwen4exp file (qwen4_split_gguf.py).

    python terminal/tools/test_qwen4_split_gguf.py [-v]

A tiny synthetic file carries the merged tensors, an ordinary one, an in-file MTP block (blk.2 with
block_count 3 / nextn_predict_layers 1) and a PLE table.  The test checks the output's metadata (trunk
block_count, no nextn, the per-layer arrays cut to the trunk, no split.*) and that each merged tensor became the
canonical pair with the source rows, byte for byte - the parts are slices, never a re-quantization.  One merged
tensor is Q8_0, as the published file's are: a quantized row is self-contained, so the same slice must hold.
"""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()
import qwen4_split_gguf as SPLIT  # noqa: E402

# The synthetic geometry: state 2 x group 2 -> 4 qk values, value 8 -> qkv 16, gate 8; hc 2, low rank 4.
N, STATE, GROUP, INNER, HC, LR = 16, 2, 2, 8, 2, 4
QKV, GATE, BETA = 2 * STATE * GROUP + INNER, INNER, INNER // STATE
Q8 = gguf.GGMLQuantizationType.Q8_0
Q8_NE0, Q8_ROW = 32, 34          # one Q8_0 block: 32 codes (ne0) and a 2-byte scale, so 34 bytes a row
META = {
    "qwen4exp.block_count": 3,              # 2 trunk + the MTP block
    "qwen4exp.nextn_predict_layers": 1,
    "qwen4exp.embedding_length": N,
    "qwen4exp.ssm.state_size": STATE,
    "qwen4exp.ssm.group_count": GROUP,
    "qwen4exp.ssm.inner_size": INNER,
    "qwen4exp.hyper_connection.count": HC,
    "qwen4exp.hyper_connection.low_rank": LR,
}


def write_fixture(path: Path) -> dict[str, np.ndarray]:
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    for key, val in META.items():
        w.add_key_value(key, val, gguf.GGUFValueType.UINT32)
    # one entry per BLOCK (trunk + tail), as the published file lists them
    w.add_key_value("qwen4exp.attention.compress_ratios", [0, 4, 4], gguf.GGUFValueType.ARRAY,
                    gguf.GGUFValueType.UINT32)
    w.add_key_value("qwen4exp.attention.recurrent_layers", [True, False, True], gguf.GGUFValueType.ARRAY,
                    gguf.GGUFValueType.BOOL)
    w.add_key_value("split.count", 2, gguf.GGUFValueType.UINT32)
    w.add_key_value("split.no", 0, gguf.GGUFValueType.UINT32)
    w.add_key_value("split.tensors.count", 5, gguf.GGUFValueType.UINT32)
    # numpy rows are the GGUF ne1 (output) rows; dim 0 (ne0) is the contiguous row width
    vals = {
        "blk.0.attn_qkv_gate.weight": np.arange(N * (QKV + GATE), dtype=np.float32).reshape(QKV + GATE, N),
        "blk.0.ssm_beta_alpha.weight": np.arange(N * 2 * BETA, dtype=np.float32).reshape(2 * BETA, N),
        "blk.0.hc_attn_down_inject.weight": np.arange(N * (LR + HC), dtype=np.float32).reshape(LR + HC, N),
        "blk.0.plain.weight": np.arange(N * 3, dtype=np.float32).reshape(3, N),
        "blk.2.mtp.weight": np.arange(N * 2, dtype=np.float32).reshape(2, N),
        "per_layer_token_embd.weight": np.arange(4 * 2, dtype=np.float32).reshape(2, 4),
    }
    for name, arr in vals.items():
        w.add_tensor(name, arr)
    # a quantized merged tensor: ne0 32 (one Q8_0 block per row), LR + HC output rows
    q8 = np.arange(Q8_ROW * (LR + HC), dtype=np.uint8).reshape(LR + HC, Q8_ROW)
    w.add_tensor("blk.1.hc_ffn_down_inject.weight", q8, raw_dtype=Q8)
    vals["blk.1.hc_ffn_down_inject.weight"] = q8
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return vals


def rows_bytes(tensor) -> np.ndarray:
    """the tensor's payload as (output rows, bytes per row), whatever its quantization."""
    data = np.asarray(tensor.data)
    flat = data.reshape(-1).view(np.uint8)
    rows = int(tensor.shape[1]) if len(tensor.shape) > 1 else 1
    return flat.reshape(rows, flat.size // rows)


class TrunkView(unittest.TestCase):
    def test_trunk_metadata_and_splits(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src, out = Path(td) / "model-00001-of-00002.gguf", Path(td) / "trunk.gguf"
            vals = write_fixture(src)
            argv = sys.argv
            sys.argv = ["qwen4_split_gguf.py", "--gguf", str(src), "--out", str(out)]
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(SPLIT.main(), 0)
            finally:
                sys.argv = argv

            r = gguf.GGUFReader(str(out))
            meta = {k: f.contents() for k, f in r.fields.items()}
            self.assertEqual(meta["qwen4exp.block_count"], 2)          # 3 - nextn 1
            self.assertNotIn("qwen4exp.nextn_predict_layers", meta)
            self.assertEqual(list(meta["qwen4exp.attention.compress_ratios"]), [0, 4])
            self.assertEqual(list(meta["qwen4exp.attention.recurrent_layers"]), [True, False])
            for key in ("split.count", "split.no", "split.tensors.count"):
                self.assertNotIn(key, meta)

            t = {x.name: x for x in r.tensors}
            self.assertNotIn("blk.0.attn_qkv_gate.weight", t)
            self.assertNotIn("blk.2.mtp.weight", t)
            self.assertNotIn("per_layer_token_embd.weight", t)
            self.assertEqual(list(t["blk.0.attn_qkv.weight"].shape), [N, QKV])
            self.assertEqual(list(t["blk.0.attn_gate.weight"].shape), [N, GATE])
            self.assertEqual(list(t["blk.0.ssm_beta.weight"].shape), [N, BETA])
            self.assertEqual(list(t["blk.0.ssm_alpha.weight"].shape), [N, BETA])
            self.assertEqual(list(t["blk.0.hc_attn_down.weight"].shape), [N, LR])
            self.assertEqual(list(t["blk.0.hc_attn_inject.weight"].shape), [N, HC])
            self.assertEqual(list(t["blk.0.plain.weight"].shape), [N, 3])

            # the rows are the source rows, in order (qkv rows then gate rows, beta then alpha, down then inject)
            qkv = vals["blk.0.attn_qkv_gate.weight"]
            np.testing.assert_array_equal(np.asarray(t["blk.0.attn_qkv.weight"].data), qkv[:QKV])
            np.testing.assert_array_equal(np.asarray(t["blk.0.attn_gate.weight"].data), qkv[QKV:])
            ba = vals["blk.0.ssm_beta_alpha.weight"]
            np.testing.assert_array_equal(np.asarray(t["blk.0.ssm_beta.weight"].data), ba[:BETA])
            np.testing.assert_array_equal(np.asarray(t["blk.0.ssm_alpha.weight"].data), ba[BETA:])
            hc = vals["blk.0.hc_attn_down_inject.weight"]
            np.testing.assert_array_equal(np.asarray(t["blk.0.hc_attn_down.weight"].data), hc[:LR])
            np.testing.assert_array_equal(np.asarray(t["blk.0.hc_attn_inject.weight"].data), hc[LR:])

    def test_a_quantized_merged_tensor_keeps_its_blocks(self):
        # The published file's merged tensors are Q8_0 / Q5_K.  A block lies along ne0, so an output-row range
        # is a whole number of blocks: the parts must be the source bytes, not a re-quantization.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src, out = Path(td) / "model-00001-of-00002.gguf", Path(td) / "trunk.gguf"
            vals = write_fixture(src)
            argv = sys.argv
            sys.argv = ["qwen4_split_gguf.py", "--gguf", str(src), "--out", str(out)]
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(SPLIT.main(), 0)
            finally:
                sys.argv = argv
            t = {x.name: x for x in gguf.GGUFReader(str(out)).tensors}
            name = "blk.1.hc_ffn_down_inject.weight"
            self.assertNotIn(name, t)
            self.assertEqual(t["blk.1.hc_ffn_down.weight"].tensor_type, Q8)
            self.assertEqual(t["blk.1.hc_ffn_inject.weight"].tensor_type, Q8)
            self.assertEqual(list(t["blk.1.hc_ffn_down.weight"].shape), [Q8_NE0, LR])
            self.assertEqual(list(t["blk.1.hc_ffn_inject.weight"].shape), [Q8_NE0, HC])
            src_rows = vals[name]
            np.testing.assert_array_equal(rows_bytes(t["blk.1.hc_ffn_down.weight"]), src_rows[:LR])
            np.testing.assert_array_equal(rows_bytes(t["blk.1.hc_ffn_inject.weight"]), src_rows[LR:])

    def test_a_first_install_creates_the_output_directory(self):
        # The documented first command writes $M/trunk40/<name>.gguf, and a fresh install has no trunk40/ yet. The
        # splitter must create the output's parent before it opens the temporary file, so the runner and a manual
        # invocation both succeed on the first try instead of failing on a missing directory.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src = Path(td) / "model-00001-of-00002.gguf"
            out = Path(td) / "models" / "trunk40" / "nested" / "trunk.gguf"
            write_fixture(src)
            self.assertFalse(out.parent.exists())
            argv = sys.argv
            sys.argv = ["qwen4_split_gguf.py", "--gguf", str(src), "--out", str(out)]
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(SPLIT.main(), 0)
            finally:
                sys.argv = argv
            self.assertTrue(out.is_file())
            self.assertFalse(Path(str(out) + ".tmp").exists())
            r = gguf.GGUFReader(str(out))
            self.assertEqual(r.fields["qwen4exp.block_count"].contents(), 2)
            self.assertNotIn("blk.2.mtp.weight", {t.name for t in r.tensors})

    def test_a_row_count_that_disagrees_with_the_geometry_is_refused(self):
        # A wrong split would silently feed the kernels another tensor's rows, so the tool checks the count.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src, out = Path(td) / "model-00001-of-00002.gguf", Path(td) / "trunk.gguf"
            bad_src = Path(td) / "bad-00001-of-00002.gguf"
            write_fixture(src)
            r = gguf.GGUFReader(str(src))
            w = gguf.GGUFWriter(str(bad_src), arch="qwen4exp")
            for key, f in r.fields.items():
                if key.startswith("GGUF.") or key == "general.architecture":
                    continue
                vtype = gguf.GGUFValueType(f.types[0])
                subtype = gguf.GGUFValueType(f.types[1]) if len(f.types) > 1 else None
                w.add_key_value(key, f.contents(), vtype, subtype)
            for t in r.tensors:
                if t.name == "blk.0.attn_qkv_gate.weight":
                    bad = np.zeros((QKV + GATE + 1, N), dtype=np.float32)
                    w.add_tensor(t.name, bad)
                else:
                    w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            out.write_bytes(b"previous trunk")
            argv = sys.argv
            sys.argv = ["qwen4_split_gguf.py", "--gguf", str(bad_src), "--out", str(out)]
            try:
                with contextlib.redirect_stdout(io.StringIO()) as buf:
                    self.assertEqual(SPLIT.main(), 1)
            finally:
                sys.argv = argv
            self.assertIn("output rows", buf.getvalue())
            self.assertEqual(out.read_bytes(), b"previous trunk")
            self.assertFalse(Path(str(out) + ".tmp").exists())

    def test_an_interrupted_write_preserves_the_previous_output(self):
        # A valid trunk is staged separately: a failure after tensor writing must not destroy an earlier GGUF.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src, out = Path(td) / "model-00001-of-00002.gguf", Path(td) / "trunk.gguf"
            write_fixture(src)
            out.write_bytes(b"previous trunk")
            real = gguf.GGUFWriter.write_tensors_to_file

            def interrupted(writer):
                real(writer)
                raise KeyboardInterrupt("stopped after writing tensors")

            argv = sys.argv
            sys.argv = ["qwen4_split_gguf.py", "--gguf", str(src), "--out", str(out)]
            try:
                with patch.object(gguf.GGUFWriter, "write_tensors_to_file", interrupted):
                    with self.assertRaises(KeyboardInterrupt):
                        SPLIT.main()
            finally:
                sys.argv = argv
            self.assertEqual(out.read_bytes(), b"previous trunk")
            self.assertFalse(Path(str(out) + ".tmp").exists())


if __name__ == "__main__":
    unittest.main()