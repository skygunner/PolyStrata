"""Atomic publication tests for the Qwen4 MTP runtime conversion.

The fixtures are small synthetic sidecars: no model download or native engine is needed. Q8_0 fixtures cover the
published sidecar; Q5_K fixtures cover the single-source path (the original model's first shard, whose blk.40 carries
Q5_K routed experts and projections).
"""
from __future__ import annotations

import contextlib
import io
import json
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
import mtp_qwen4_rt as MTP  # noqa: E402

Q = gguf.GGMLQuantizationType
V = gguf.GGUFValueType
BLOCK = "blk.40."
ARTIFACTS = ("dense.bin", "dense.txt", "experts.bin", "experts.txt")

# The fixture's indexer: 2 query heads x 32 key dims over a 32-wide residual.  Distinctive values, so the tests check
# the converted bytes and not just the entries' presence.
IDX_Q = (np.arange(64 * 32, dtype=np.float32).reshape(64, 32) - 1024.0) / 512.0
IDX_K = (np.arange(32 * 32, dtype=np.float32).reshape(32, 32) - 512.0) / 256.0
IDX_QN = np.linspace(0.5, 1.5, 32, dtype=np.float32)
IDX_KN = np.linspace(1.5, 0.5, 32, dtype=np.float32)
# The fixture's eh_proj: distinctive values, so the two requantized halves can be checked byte for byte.
EH = (np.arange(32 * 64, dtype=np.float32).reshape(32, 64) - 1024.0) / 4096.0

# Every tensor the drafter computes with, in publication order. The trunk's embedding and head are deliberately
# absent: core/mtp.cpp reads both through the trunk weight table it is bound to, so a copy inside the drafter
# runtime is VRAM the engine never reads (2 x 540,344,320 B on the published sidecar).
RETAINED = (
    "fc_embedding.weight",
    "fc_hidden.weight",
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
    "hyper_connection_mixer.input_mix_weight_down.weight",
    "hyper_connection_mixer.input_mix_weight_up.weight",
    "hyper_connection_mixer.hc_norm.weight",
    "attn_hyper_connection.input_mix_weight_down.weight",
    "attn_hyper_connection.block_inject_weight.weight",
    "attn_hyper_connection.input_mix_weight_up.weight",
    "attn_hyper_connection.hc_norm.weight",
    "mlp_hyper_connection.input_mix_weight_down.weight",
    "mlp_hyper_connection.block_inject_weight.weight",
    "mlp_hyper_connection.input_mix_weight_up.weight",
    "mlp_hyper_connection.hc_norm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "indexer.q_proj.weight",
    "indexer.k_proj.weight",
    "indexer.q_norm.weight",
    "indexer.k_norm.weight",
    "mlp.shared_expert.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight",
    "mlp.shared_expert.down_proj.weight",
    "mlp.gate.weight",
    "mlp.shared_expert_gate.weight",
)
VOCAB = ("token_embd.weight", "output.weight")


def q8_bytes(name: str, shape: tuple[int, ...]) -> np.ndarray:
    """The fixture's raw Q8_0 payload: a name-derived pattern, so verbatim-copied tensors can be checked byte for byte."""
    raw_shape = (*shape[:-1], (shape[-1] // 32) * 34)
    n = int(np.prod(raw_shape))
    seed = sum(name.encode()) % 251
    return ((np.arange(n, dtype=np.uint32) * 37 + seed) % 256).astype(np.uint8).reshape(raw_shape)


def q8(path_writer, name: str, shape: tuple[int, ...]) -> None:
    """Add raw Q8_0 data; numpy's last dimension holds 34 bytes per 32-value row."""
    path_writer.add_tensor(name, q8_bytes(name, shape), raw_dtype=Q.Q8_0)


def write_sidecar(path: Path, bad_down: bool = False, indexer: bool = True) -> None:
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    w.add_key_value("qwen4exp.block_count", 41, V.UINT32)
    w.add_key_value("qwen4exp.nextn_predict_layers", 1, V.UINT32)
    w.add_key_value("qwen4exp.hyper_connection.count", 2, V.UINT32)

    def f32(name: str, shape: tuple[int, ...]) -> None:
        w.add_tensor(name, np.zeros(shape, dtype=np.float32))

    def f32v(name: str, values: np.ndarray) -> None:
        w.add_tensor(name, np.ascontiguousarray(values, dtype=np.float32))

    f32v(BLOCK + "nextn.eh_proj.weight", EH)
    for name in ("nextn.enorm.weight", "nextn.hnorm.weight", "nextn.hc_head_norm.weight",
                 "hc_attn_norm.weight", "hc_ffn_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight",
                 "ffn_gate_inp_shexp.weight"):
        f32(BLOCK + name, (32,))
    f32(BLOCK + "nextn.hc_head_down.weight", (4, 32))
    f32(BLOCK + "nextn.hc_head_up.weight", (32, 4))
    for prefix in ("hc_attn", "hc_ffn"):
        f32(BLOCK + prefix + "_down_inject.weight", (6, 32))
        f32(BLOCK + prefix + "_up.weight", (32, 32))
    for name in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                 "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"):
        q8(w, BLOCK + name, (32, 32))
    if indexer:
        f32v(BLOCK + "indexer.q_proj.weight", IDX_Q)
        f32v(BLOCK + "indexer.k_proj.weight", IDX_K)
        f32v(BLOCK + "indexer.q_norm.weight", IDX_QN)
        f32v(BLOCK + "indexer.k_norm.weight", IDX_KN)
    f32(BLOCK + "ffn_gate_inp.weight", (2, 32))
    q8(w, "token_embd.weight", (32, 32))
    q8(w, "output.weight", (32, 32))
    q8(w, BLOCK + "ffn_gate_exps.weight", (2, 32, 32))
    q8(w, BLOCK + "ffn_up_exps.weight", (2, 32, 32))
    if bad_down:
        f32(BLOCK + "ffn_down_exps.weight", (2, 32, 32))
    else:
        q8(w, BLOCK + "ffn_down_exps.weight", (2, 32, 32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def run(src: Path, out: Path, extra: tuple[str, ...] = ()) -> int:
    with patch.object(sys, "argv", ["mtp_qwen4_rt.py", "--gguf", str(src), "--out", str(out), *extra]):
        with contextlib.redirect_stdout(io.StringIO()):
            return MTP.main()


def dense_entries(out: Path) -> dict[str, tuple[str, int, int, int, int]]:
    entries = {}
    for line in (out / "dense.txt").read_text(encoding="utf-8").splitlines():
        name, kind, rows, cols, off, nbytes = line.split()
        entries[name] = (kind, int(rows), int(cols), int(off), int(nbytes))
    return entries


class AtomicPublicationTests(unittest.TestCase):
    def test_complete_runtime_has_a_size_checked_completion_record(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out = root / "mtp.gguf", root / "rt"
            write_sidecar(src)
            self.assertEqual(run(src, out), 0)
            for name in ARTIFACTS:
                self.assertGreater((out / name).stat().st_size, 0)
            complete = json.loads((out / "complete.json").read_text(encoding="utf-8"))
            self.assertEqual(complete["schema"], 2)
            self.assertIs(complete["trunk_vocab"], True)
            self.assertEqual(complete["source"], {"name": src.name, "size": src.stat().st_size})
            self.assertEqual(complete["artifacts"], {name: (out / name).stat().st_size for name in ARTIFACTS})
            self.assertIs(complete["indexer"], True)
            self.assertFalse(list(root.glob("rt.tmp-*")))

    def test_late_failure_preserves_artifacts_but_invalidates_completion(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out = root / "bad.gguf", root / "rt"
            write_sidecar(src, bad_down=True)
            out.mkdir()
            before = {}
            for name in ARTIFACTS:
                (out / name).write_bytes(("previous " + name).encode())
                before[name] = (out / name).read_bytes()
            (out / "complete.json").write_text("previous completion", encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "down experts"):
                run(src, out)
            for name in ARTIFACTS:
                self.assertEqual((out / name).read_bytes(), before[name], name)
            self.assertFalse((out / "complete.json").exists())
            self.assertFalse(list(root.glob("rt.tmp-*")))


class IndexerConversionTests(unittest.TestCase):
    """The drafter's QSA selection needs the sidecar's own indexer projections and norms (blk.40.indexer.*)."""

    EXPECTED = {
        "indexer.q_proj.weight": ("bf16", 64, 32, IDX_Q),
        "indexer.k_proj.weight": ("bf16", 32, 32, IDX_K),
        "indexer.q_norm.weight": ("f32", 1, 32, IDX_QN),
        "indexer.k_norm.weight": ("f32", 1, 32, IDX_KN),
    }

    def check(self, out: Path, plus_one: bool = False) -> None:
        entries = dense_entries(out)
        blob = (out / "dense.bin").read_bytes()
        for name, (kind, rows, cols, values) in self.EXPECTED.items():
            self.assertIn(name, entries, f"{name} was not converted")
            k, r, c, off, nbytes = entries[name]
            self.assertEqual((k, r, c), (kind, rows, cols), name)
            raw = MTP.f32(values + 1.0 if plus_one else values) if kind == "f32" else MTP.bf16(values)
            self.assertEqual(nbytes, len(raw), name)
            self.assertEqual(blob[off:off + nbytes], raw, name)

    def test_indexer_projections_and_norms_reach_the_runtime(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out = root / "mtp.gguf", root / "rt"
            write_sidecar(src)
            self.assertEqual(run(src, out), 0)
            self.check(out)

    def test_plus_one_norms_apply_to_the_indexer_norms(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out = root / "mtp.gguf", root / "rt"
            write_sidecar(src)
            self.assertEqual(run(src, out, ("--plus-one-norms",)), 0)
            self.check(out, plus_one=True)

    def test_a_sidecar_without_an_indexer_still_converts(self):
        # an older sidecar: the runtime keeps its dense attention, so the conversion must not require the tensors
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out = root / "mtp.gguf", root / "rt"
            write_sidecar(src, indexer=False)
            self.assertEqual(run(src, out), 0)
            entries = dense_entries(out)
            for name in self.EXPECTED:
                self.assertNotIn(name, entries)
            complete = json.loads((out / "complete.json").read_text(encoding="utf-8"))
            self.assertIs(complete["indexer"], False)


class TrunkVocabTests(unittest.TestCase):
    """The drafter binds the trunk's embedding and head, so its runtime must not carry a second copy of either."""

    def ordered_names(self, out: Path) -> list[str]:
        return [line.split()[0] for line in (out / "dense.txt").read_text(encoding="utf-8").splitlines()]

    def test_the_runtime_does_not_carry_the_trunks_vocab(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out = root / "mtp.gguf", root / "rt"
            write_sidecar(src)
            self.assertEqual(run(src, out), 0)
            entries = dense_entries(out)
            for name in VOCAB:
                self.assertNotIn(name, entries, f"{name} belongs to the trunk; the drafter must not duplicate it")
            # dropping the manifest entries alone would leave the payload behind: the blob must end with the last
            # computed tensor, with no trailing vocab bytes.
            end = max(off + nbytes for _, _, _, off, nbytes in entries.values())
            self.assertEqual((out / "dense.bin").stat().st_size, end)

    def test_every_computed_tensor_keeps_its_place_and_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out = root / "mtp.gguf", root / "rt"
            write_sidecar(src)
            self.assertEqual(run(src, out), 0)
            self.assertEqual(self.ordered_names(out), list(RETAINED))
            entries, blob = dense_entries(out), (out / "dense.bin").read_bytes()
            expected = {
                "fc_embedding.weight": MTP.q8_0(EH[:, :32]),
                "fc_hidden.weight": MTP.q8_0(EH[:, 32:]),
                "self_attn.o_proj.weight": q8_bytes(BLOCK + "attn_output.weight", (32, 32)).tobytes(),
                "mlp.shared_expert.down_proj.weight": q8_bytes(BLOCK + "ffn_down_shexp.weight", (32, 32)).tobytes(),
            }
            for name, raw in expected.items():
                _, _, _, off, nbytes = entries[name]
                self.assertEqual(nbytes, len(raw), name)
                self.assertEqual(blob[off:off + nbytes], raw, name)

    def test_the_routed_experts_are_untouched(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out = root / "mtp.gguf", root / "rt"
            write_sidecar(src)
            self.assertEqual(run(src, out), 0)
            g = q8_bytes(BLOCK + "ffn_gate_exps.weight", (2, 32, 32))
            u = q8_bytes(BLOCK + "ffn_up_exps.weight", (2, 32, 32))
            d = q8_bytes(BLOCK + "ffn_down_exps.weight", (2, 32, 32))
            want = b"".join(g[e].tobytes() + u[e].tobytes() + d[e].tobytes() for e in range(2))
            self.assertEqual((out / "experts.bin").read_bytes(), want)

    def test_the_completion_record_marks_the_trunk_vocab(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out = root / "mtp.gguf", root / "rt"
            write_sidecar(src)
            self.assertEqual(run(src, out), 0)
            complete = json.loads((out / "complete.json").read_text(encoding="utf-8"))
            # A launcher cannot tell a deduplicated runtime from an older one by the four artifact sizes: both are
            # self-consistent. The version and the marker read back from dense.txt are what reveal the layout.
            self.assertEqual(complete["schema"], 2)
            self.assertIs(complete["trunk_vocab"], True)

    def test_a_sidecar_without_an_indexer_still_drops_the_vocab(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out = root / "mtp.gguf", root / "rt"
            write_sidecar(src, indexer=False)
            self.assertEqual(run(src, out), 0)
            self.assertEqual(self.ordered_names(out), [n for n in RETAINED if not n.startswith("indexer.")])
            entries = dense_entries(out)
            for name in VOCAB:
                self.assertNotIn(name, entries)
            complete = json.loads((out / "complete.json").read_text(encoding="utf-8"))
            self.assertIs(complete["indexer"], False)
            self.assertIs(complete["trunk_vocab"], True)


# ---- the single-source Q5_K fixture ---------------------------------------------------------------------------
# The original UD-IQ4_XS first shard embeds blk.40 with Q5_K routed experts and projections, F32 norms and a BF16
# indexer. Q5_K quantizes 256 values per 176-byte block, so every quantized input dimension here is a multiple of 256.
N5, FF5, NE5, HC5 = 256, 256, 2, 2
HCD5 = N5 * HC5                                     # the hyper-connection dim: hc streams x n_embd
Q5_BLOCK, Q5_SIZE = gguf.GGML_QUANT_SIZES[Q.Q5_K]


def pat5(rows: int, cols: int, seed: int) -> np.ndarray:
    """Distinctive [out, in] float values, so a decoded-and-requantized payload can be checked byte for byte."""
    n = rows * cols
    return (np.arange(n, dtype=np.float32).reshape(rows, cols) - n / 2.0 + 1000.0 * seed) / n


# source tensor -> [out, in] shape. The fixture builds the Q5_K blocks themselves (the shipped quantizers decode
# Q5_K but do not encode it): fp16 d/dmin stay small and finite, the 6-bit scale bytes, high bits and low nibbles
# carry a name-derived pattern, so the decoded values are distinctive and every requantized payload is checkable.
Q5_SHAPES = {
    BLOCK + "nextn.eh_proj.weight": (N5, 2 * N5),
    BLOCK + "attn_q.weight": (2 * N5, N5),
    BLOCK + "attn_k.weight": (N5 // 2, N5),
    BLOCK + "attn_v.weight": (N5 // 2, N5),
    BLOCK + "attn_output.weight": (N5, 2 * N5),
    BLOCK + "ffn_gate_shexp.weight": (FF5, N5),
    BLOCK + "ffn_up_shexp.weight": (FF5, N5),
    BLOCK + "ffn_down_shexp.weight": (N5, FF5),
    BLOCK + "nextn.hc_head_down.weight": (N5, HCD5),
    BLOCK + "nextn.hc_head_up.weight": (HCD5, N5),
    BLOCK + "hc_attn_down_inject.weight": (N5 + HC5, HCD5),
    BLOCK + "hc_attn_up.weight": (HCD5, N5),
    BLOCK + "hc_ffn_down_inject.weight": (N5 + HC5, HCD5),
    BLOCK + "hc_ffn_up.weight": (HCD5, N5),
}
BF16_MATS = {
    BLOCK + "indexer.q_proj.weight": pat5(64, N5, 15),
    BLOCK + "indexer.k_proj.weight": pat5(32, N5, 16),
}
Q5_NORMS = {
    BLOCK + "nextn.enorm.weight": N5,
    BLOCK + "nextn.hnorm.weight": HCD5,
    BLOCK + "nextn.hc_head_norm.weight": HCD5,
    BLOCK + "hc_attn_norm.weight": HCD5,
    BLOCK + "hc_ffn_norm.weight": HCD5,
    BLOCK + "attn_q_norm.weight": N5 // 2,
    BLOCK + "attn_k_norm.weight": N5 // 2,
    BLOCK + "indexer.q_norm.weight": 32,
    BLOCK + "indexer.k_norm.weight": 32,
}


def norm5(name: str) -> np.ndarray:
    n = Q5_NORMS[name]
    return np.linspace(0.5, 1.5, n, dtype=np.float32) + sum(name.encode()) % 7


def q5_store(name: str, rows: int, cols: int) -> np.ndarray:
    """The fixture's stored Q5_K bytes for a [out, in] matrix: rows x (cols/256) valid 176-byte blocks."""
    n = rows * (cols // Q5_BLOCK)
    seed = sum(name.encode()) % 251
    b = np.zeros((n, Q5_SIZE), dtype=np.uint8)
    i = np.arange(n, dtype=np.uint32)
    d = (0.01 + 0.001 * ((i + seed) % 17)).astype(np.float16)
    dm = (0.005 + 0.001 * ((i + seed) % 13)).astype(np.float16)
    b[:, 0:2] = d.view(np.uint8).reshape(n, 2)
    b[:, 2:4] = dm.view(np.uint8).reshape(n, 2)
    rest = np.arange(Q5_SIZE - 4, dtype=np.uint32)[None, :]
    b[:, 4:] = ((i[:, None] * 37 + rest * 11 + seed) % 256).astype(np.uint8)
    return b.reshape(rows, (cols // Q5_BLOCK) * Q5_SIZE)


def q5_bytes(name: str, shape: tuple[int, ...]) -> np.ndarray:
    """Raw Q5_K expert payload: name-derived blocks, so verbatim-copied experts can be checked byte for byte."""
    return q5_store(name, int(np.prod(shape[:-1])), shape[-1]).reshape(
        *shape[:-1], (shape[-1] // Q5_BLOCK) * Q5_SIZE)


def decoded5(name: str) -> np.ndarray:
    """What the source tensor's stored bytes decode to, as [out, in] float32: the requantization input."""
    if name in Q5_SHAPES:
        rows, cols = Q5_SHAPES[name]
        raw = q5_store(name, rows, cols)
        return gguf.quants.dequantize(raw.reshape(-1), Q.Q5_K).astype(np.float32).reshape(rows, cols)
    values = BF16_MATS[name]
    raw = gguf.quants.quantize(np.ascontiguousarray(values, dtype=np.float32).reshape(-1), Q.BF16)
    return gguf.quants.dequantize(raw, Q.BF16).astype(np.float32).reshape(values.shape)


def write_q5_source(path: Path, *, down_type=None, attn_q_type=None, up_ne: int = NE5) -> None:
    """A synthetic single-source shard: blk.40 with Q5_K experts/projections, F32 norms, a BF16 indexer, trunk vocab.

    down_type / attn_q_type override one tensor's storage type (error fixtures); up_ne breaks the routed-expert
    geometry (the shape fixture)."""
    w = gguf.GGUFWriter(str(path), arch="qwen4exp")
    w.add_key_value("qwen4exp.block_count", 41, V.UINT32)
    w.add_key_value("qwen4exp.nextn_predict_layers", 1, V.UINT32)
    w.add_key_value("qwen4exp.hyper_connection.count", HC5, V.UINT32)
    for name, (rows, cols) in Q5_SHAPES.items():
        if name == BLOCK + "attn_q.weight" and attn_q_type is not None:
            w.add_tensor(name, np.zeros((cols, rows), dtype=np.float32))
            continue
        w.add_tensor(name, q5_store(name, rows, cols), raw_dtype=Q.Q5_K)
    for name, values in BF16_MATS.items():
        raw = gguf.quants.quantize(np.ascontiguousarray(values, dtype=np.float32).reshape(-1), Q.BF16)
        rows, cols = values.shape
        w.add_tensor(name, raw.reshape(rows, cols * 2), raw_dtype=Q.BF16)
    for name in Q5_NORMS:
        w.add_tensor(name, norm5(name))
    w.add_tensor(BLOCK + "ffn_gate_inp.weight", np.linspace(-1.0, 1.0, NE5 * N5, dtype=np.float32).reshape(NE5, N5))
    w.add_tensor(BLOCK + "ffn_gate_inp_shexp.weight", np.linspace(0.25, 0.75, N5, dtype=np.float32))
    q8(w, "token_embd.weight", (N5, N5))
    q8(w, "output.weight", (N5, N5))
    # the routed experts are Q5_K pattern bytes by default; down_type overrides one tensor's storage type
    w.add_tensor(BLOCK + "ffn_gate_exps.weight", q5_bytes(BLOCK + "ffn_gate_exps.weight", (NE5, FF5, N5)),
                 raw_dtype=Q.Q5_K)
    w.add_tensor(BLOCK + "ffn_up_exps.weight", q5_bytes(BLOCK + "ffn_up_exps.weight", (up_ne, FF5, N5)),
                 raw_dtype=Q.Q5_K)
    if down_type is None or down_type == Q.Q5_K:
        w.add_tensor(BLOCK + "ffn_down_exps.weight", q5_bytes(BLOCK + "ffn_down_exps.weight", (NE5, N5, FF5)),
                     raw_dtype=Q.Q5_K)
    elif down_type == Q.Q8_0:
        q8(w, BLOCK + "ffn_down_exps.weight", (NE5, N5, FF5))
    else:
        w.add_tensor(BLOCK + "ffn_down_exps.weight", np.zeros((NE5, N5, FF5), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


class SingleSourceQ5Tests(unittest.TestCase):
    """The original first shard converts alone: Q5_K experts ride verbatim, Q5_K projections decode to Q8_0."""

    def convert(self, root: Path, **kw) -> Path:
        src, out = root / "shard1.gguf", root / "rt-q5"
        write_q5_source(src, **kw)
        self.assertEqual(run(src, out), 0)
        return out

    def test_the_q5_source_publishes_a_complete_runtime(self):
        with tempfile.TemporaryDirectory() as td:
            out = self.convert(Path(td))
            self.assertEqual([line.split()[0] for line in (out / "dense.txt").read_text().splitlines()], list(RETAINED))
            complete = json.loads((out / "complete.json").read_text())
            self.assertEqual(complete["schema"], 2)
            self.assertIs(complete["indexer"], True)
            self.assertIs(complete["trunk_vocab"], True)
            self.assertEqual(complete["artifacts"], {n: (out / n).stat().st_size for n in ARTIFACTS})
            self.assertEqual(complete["source"]["name"], "shard1.gguf")

    def test_the_routed_experts_stay_q5_k_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as td:
            out = self.convert(Path(td))
            g = q5_bytes(BLOCK + "ffn_gate_exps.weight", (NE5, FF5, N5))
            u = q5_bytes(BLOCK + "ffn_up_exps.weight", (NE5, FF5, N5))
            d = q5_bytes(BLOCK + "ffn_down_exps.weight", (NE5, N5, FF5))
            want = b"".join(g[e].tobytes() + u[e].tobytes() + d[e].tobytes() for e in range(NE5))
            self.assertEqual((out / "experts.bin").read_bytes(), want)
            meta = dict(line.split() for line in (out / "experts.txt").read_text().splitlines())
            self.assertEqual(meta["gu_type"], str(int(Q.Q5_K)))
            self.assertEqual(meta["d_type"], str(int(Q.Q5_K)))
            self.assertEqual(meta["n_expert"], str(NE5))
            self.assertEqual(meta["n_embd"], str(N5))
            self.assertEqual(meta["n_ff"], str(FF5))
            blob = 2 * FF5 * (N5 // Q5_BLOCK) * Q5_SIZE + N5 * (FF5 // Q5_BLOCK) * Q5_SIZE
            self.assertEqual(meta["blob_bytes"], str(blob))
            self.assertEqual((out / "experts.bin").stat().st_size, NE5 * blob)

    def test_the_q5_projections_decode_to_q8_0_in_the_same_layout(self):
        with tempfile.TemporaryDirectory() as td:
            out = self.convert(Path(td))
            entries, blob = dense_entries(out), (out / "dense.bin").read_bytes()
            pairs = [(BLOCK + "nextn.eh_proj.weight", "fc_embedding.weight"),
                     (BLOCK + "nextn.eh_proj.weight", "fc_hidden.weight"),
                     (BLOCK + "attn_q.weight", "self_attn.q_proj.weight"),
                     (BLOCK + "attn_k.weight", "self_attn.k_proj.weight"),
                     (BLOCK + "attn_v.weight", "self_attn.v_proj.weight"),
                     (BLOCK + "attn_output.weight", "self_attn.o_proj.weight"),
                     (BLOCK + "ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"),
                     (BLOCK + "ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"),
                     (BLOCK + "ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight")]
            for src, dst in pairs:
                values = decoded5(src)
                # eh_proj halves decode from the same stored tensor: slice the decoded whole, not the raw floats
                if dst == "fc_embedding.weight":
                    values = values[:, :N5]
                elif dst == "fc_hidden.weight":
                    values = values[:, N5:]
                kind, rows, cols, off, nbytes = entries[dst]
                self.assertEqual((kind, rows, cols), ("q8_0", values.shape[0], values.shape[1]), dst)
                raw = MTP.q8_0(values)
                self.assertEqual(nbytes, len(raw), dst)
                self.assertEqual(blob[off:off + nbytes], raw, dst)

    def test_the_hc_matrices_indexer_and_norms_convert_from_the_q5_source(self):
        with tempfile.TemporaryDirectory() as td:
            out = self.convert(Path(td))
            entries, blob = dense_entries(out), (out / "dense.bin").read_bytes()
            hc_pairs = [
                (BLOCK + "nextn.hc_head_down.weight", "hyper_connection_mixer.input_mix_weight_down.weight", None),
                (BLOCK + "nextn.hc_head_up.weight", "hyper_connection_mixer.input_mix_weight_up.weight", None),
                (BLOCK + "hc_attn_down_inject.weight", "attn_hyper_connection.input_mix_weight_down.weight", "down"),
                (BLOCK + "hc_attn_down_inject.weight", "attn_hyper_connection.block_inject_weight.weight", "inject"),
                (BLOCK + "hc_attn_up.weight", "attn_hyper_connection.input_mix_weight_up.weight", None),
                (BLOCK + "hc_ffn_down_inject.weight", "mlp_hyper_connection.input_mix_weight_down.weight", "down"),
                (BLOCK + "hc_ffn_down_inject.weight", "mlp_hyper_connection.block_inject_weight.weight", "inject"),
                (BLOCK + "hc_ffn_up.weight", "mlp_hyper_connection.input_mix_weight_up.weight", None),
                (BLOCK + "indexer.q_proj.weight", "indexer.q_proj.weight", None),
                (BLOCK + "indexer.k_proj.weight", "indexer.k_proj.weight", None),
            ]
            for src, dst, part in hc_pairs:
                values = decoded5(src)
                if part == "down":
                    values = values[:N5]
                elif part == "inject":
                    values = values[N5:]
                kind, rows, cols, off, nbytes = entries[dst]
                self.assertEqual((kind, rows, cols), ("bf16", values.shape[0], values.shape[1]), dst)
                raw = MTP.bf16(values)
                self.assertEqual(blob[off:off + nbytes], raw, dst)
            for src, dst in ((BLOCK + "nextn.enorm.weight", "pre_fc_norm_embedding.weight"),
                             (BLOCK + "nextn.hnorm.weight", "pre_fc_norm_hidden.weight"),
                             (BLOCK + "nextn.hc_head_norm.weight", "hyper_connection_mixer.hc_norm.weight"),
                             (BLOCK + "hc_attn_norm.weight", "attn_hyper_connection.hc_norm.weight"),
                             (BLOCK + "hc_ffn_norm.weight", "mlp_hyper_connection.hc_norm.weight"),
                             (BLOCK + "attn_q_norm.weight", "self_attn.q_norm.weight"),
                             (BLOCK + "attn_k_norm.weight", "self_attn.k_norm.weight"),
                             (BLOCK + "indexer.q_norm.weight", "indexer.q_norm.weight"),
                             (BLOCK + "indexer.k_norm.weight", "indexer.k_norm.weight")):
                kind, rows, cols, off, nbytes = entries[dst]
                self.assertEqual((kind, rows, cols), ("f32", 1, Q5_NORMS[src]), dst)
                self.assertEqual(blob[off:off + nbytes], MTP.f32(norm5(src)), dst)

    def test_mixed_expert_types_are_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out = root / "mixed.gguf", root / "rt"
            write_q5_source(src, down_type=Q.Q8_0)
            with self.assertRaisesRegex(SystemExit, "down experts"):
                run(src, out)
            self.assertFalse((out / "complete.json").exists())

    def test_unsupported_expert_types_are_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out = root / "f32.gguf", root / "rt"
            write_q5_source(src, down_type="f32")
            with self.assertRaisesRegex(SystemExit, "down experts"):
                run(src, out)

    def test_an_unsupported_projection_type_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out = root / "f32proj.gguf", root / "rt"
            write_q5_source(src, attn_q_type="f32")
            with self.assertRaisesRegex(SystemExit, "unsupported projection type"):
                run(src, out)

    def test_misaligned_expert_dimensions_are_refused(self):
        # The shipped reader already validates each tensor's ne0 against the quantization block, so a misaligned ff
        # can only reach the converter through a foreign reader. Simulate that geometry on a valid fixture: the
        # converter's own alignment guard must refuse it before any reshape.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out = root / "misaligned.gguf", root / "rt"
            write_q5_source(src)
            real = MTP.gguf.GGUFReader

            def patched(path):
                r = real(path)
                for t in r.tensors:
                    if t.name in (BLOCK + "ffn_gate_exps.weight", BLOCK + "ffn_up_exps.weight"):
                        t.shape[1] = FF5 + 128      # ff = 384: whole 128-value rows, not whole 256-value blocks
                    elif t.name == BLOCK + "ffn_down_exps.weight":
                        t.shape[0] = FF5 + 128
                return r

            with patch.object(MTP.gguf, "GGUFReader", patched):
                with self.assertRaisesRegex(SystemExit, "multiples of the 256-value"):
                    run(src, out)
            self.assertFalse((out / "complete.json").exists())

    def test_inconsistent_expert_shapes_are_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out = root / "shapes.gguf", root / "rt"
            write_q5_source(src, up_ne=NE5 + 1)
            with self.assertRaisesRegex(SystemExit, "inconsistent routed expert shapes"):
                run(src, out)

    def test_a_failed_q5_conversion_keeps_old_artifacts_and_clears_completion(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out = root / "mixed.gguf", root / "rt"
            write_q5_source(src, down_type=Q.Q8_0)
            out.mkdir()
            before = {}
            for name in ARTIFACTS:
                (out / name).write_bytes(("previous " + name).encode())
                before[name] = (out / name).read_bytes()
            (out / "complete.json").write_text("previous completion", encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "down experts"):
                run(src, out)
            for name in ARTIFACTS:
                self.assertEqual((out / name).read_bytes(), before[name], name)
            self.assertFalse((out / "complete.json").exists())
            self.assertFalse(list(root.glob("rt.tmp-*")))


class WrongSourceTests(unittest.TestCase):
    """A trunk40 view, a later shard or a foreign architecture must fail with the specific reason."""

    def write_trunk_view(self, path: Path, arch: str = "qwen4exp") -> None:
        w = gguf.GGUFWriter(str(path), arch=arch)
        w.add_key_value("qwen4exp.block_count", 40, V.UINT32)
        q8(w, "token_embd.weight", (32, 32))
        q8(w, "blk.0.attn_q.weight", (32, 32))     # trunk blocks only: blk.40 was cut (or lives in another shard)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

    def test_a_trunk40_view_or_later_shard_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out = root / "trunk40.gguf", root / "rt"
            self.write_trunk_view(src)
            with self.assertRaisesRegex(SystemExit, "missing blk.40.nextn.eh_proj.weight"):
                run(src, out)
            self.assertFalse((out / "complete.json").exists())

    def test_a_foreign_architecture_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, out = root / "llama.gguf", root / "rt"
            self.write_trunk_view(src, arch="llama")
            with self.assertRaisesRegex(SystemExit, "expected a qwen4exp"):
                run(src, out)


if __name__ == "__main__":
    unittest.main()
