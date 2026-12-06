"""The published Qwen4-35B-A3B MTP sidecar as a PolyStrata drafter runtime.

The sidecar (`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`, 2.0 GB) is a 41-block qwen4exp file: `blk.40.*` (a full attention
block with hyper-connections and a Q8_0 shared expert), `blk.40.nextn.*` (eh_proj / enorm / hnorm and the hc head),
`token_embd` and `output`. The engine's drafter runtime (`core/mtp.cpp`) is Flash-Next's `fc_*` layout. The two are
the same computation written differently:

  fc_embedding  = eh_proj[:, :N]      (the token-embedding half)      applied to enorm(e)
  fc_hidden     = eh_proj[:, N:]      (the hidden half)               applied per hc stream to hnorm(h)
  hyper_connection_mixer.*            <- nextn.hc_head_* (the low-rank head)
  attn_hyper_connection.*             <- hc_attn_* (down+inject fused in the sidecar)
  mlp_hyper_connection.*              <- hc_ffn_*
  self_attn.*                         <- attn_*
  indexer.*                         <- indexer.* (the QSA selection's own projections and norms; an older
                                       sidecar without them converts unchanged and the runtime keeps dense attention)
  mlp.shared_expert.*                 <- ffn_*_shexp

Dense tensors are Q8_0 (or F32/1-D norms, BF16 for the hyper-connection and indexer projections), matching what
mtp_rt.py writes. The routed experts are the sidecar's Q8_0 gate/up/down, sliced per expert into the native
`[gate rows | up rows | down rows]` blob - the engine's native expert kernels take Q8_0 unchanged.

The original model's first shard works as a single-source alternative: `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
embeds the same `blk.40` MTP block, with Q5_K routed experts (17 Q5_K, 11 F32, 2 BF16 tensors). The three routed
expert tensors are copied verbatim as Q5_K in the same native layout (528 MiB instead of the Q8_0 sidecar's 816 MiB);
the eight input projections (eh_proj's two halves, four attention, three shared-expert - nine Q8_0 outputs) are
decoded and requantized to Q8_0, and everything else converts exactly as from the sidecar. No second shard, Q8_0
sidecar or pre-converted pack is needed. A Q8_0 input keeps its verbatim-copy behavior byte for byte.

The sidecar's top-level `token_embd` and `output` are deliberately NOT copied: the drafter is bound to the trunk's
weight table and reads both through it (`core/mtp.cpp`), so a second copy here would be VRAM the engine never reads
(2 x 540,344,320 B for the published 248320 x 2048 Q8_0 pair).

    python terminal/tools/mtp_qwen4_rt.py \
        --gguf .../MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --out .../mtp/rt
    # or, from the original UD-IQ4_XS first shard alone (Q5_K experts):
    python terminal/tools/mtp_qwen4_rt.py \
        --gguf .../UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --out .../mtp/rt-q5

Then run the engine with `--mtp .../mtp/rt --spec 4`.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402

gguf = gguf_lib()
Q = gguf.GGMLQuantizationType
NL = chr(10)
# The sidecar's MTP block index: block_count - nextn_predict_layers.
BLOCK = "blk.40."
ARTIFACTS = ("dense.bin", "dense.txt", "experts.bin", "experts.txt")


def q8_0(values: np.ndarray) -> bytes:
    return gguf.quants.quantize(np.ascontiguousarray(values, dtype=np.float32).reshape(-1), Q.Q8_0).tobytes()


def bf16(values: np.ndarray) -> bytes:
    return gguf.quants.quantize(np.ascontiguousarray(values, dtype=np.float32).reshape(-1), Q.BF16).tobytes()


def f32(values: np.ndarray) -> bytes:
    return np.ascontiguousarray(values, dtype="<f4").reshape(-1).tobytes()


class Out:
    def __init__(self, path: Path):
        self.path = path
        self.lines: list[str] = []
        self.off = 0
        self.f = open(path / "dense.bin", "wb")

    def add(self, name: str, kind: str, rows: int, cols: int, raw: bytes) -> None:
        pad = (-self.off) % 256
        if pad:
            self.f.write(bytes(pad))
            self.off += pad
        self.f.write(raw)
        self.lines.append(f"{name} {kind} {rows} {cols} {self.off} {len(raw)}")
        self.off += len(raw)

    def close(self) -> int:
        self.f.close()
        (self.path / "dense.txt").write_text(NL.join(self.lines) + NL, encoding="utf-8")
        return self.off


def convert(a: argparse.Namespace, work: Path, out: Path) -> int:
    r = gguf.GGUFReader(a.gguf)
    T = {t.name: t for t in r.tensors}

    # The source is a full 41-block qwen4exp file whose last block is the drafter: either the published MTP sidecar
    # or the original model's first shard (its blk.40 is the same MTP block). A trunk-only view or a later shard
    # does not carry blk.40.
    arch = next((str(f.contents()) for f in r.fields.values() if f.name == "general.architecture"), "")
    if arch != "qwen4exp":
        raise SystemExit(f"expected a qwen4exp MTP source (sidecar or original first shard), got {arch!r}")
    for need in (BLOCK + "nextn.eh_proj.weight", BLOCK + "attn_q.weight", BLOCK + "ffn_gate_exps.weight"):
        if need not in T:
            raise SystemExit(f"missing {need}; expected the MTP sidecar or the original first shard with the full "
                             "blk.40 MTP block - a trunk40 view or a later shard does not carry it")

    def vals(name: str) -> np.ndarray:
        t = T[name]
        return gguf.quants.dequantize(np.asarray(t.data).reshape(-1), t.tensor_type).astype(np.float32)

    def mat(name: str) -> np.ndarray:
        """numpy [out, in] float32."""
        t = T[name]
        ne0 = int(t.shape[0])
        ne1 = int(t.shape[1]) if len(t.shape) > 1 else 1
        return vals(name).reshape(ne1, ne0)

    def raw_bytes(name: str) -> bytes:
        return np.ascontiguousarray(T[name].data).tobytes()

    def norm_values(name: str) -> np.ndarray:
        v = vals(name)
        return v + 1.0 if a.plus_one_norms else v

    o = Out(work)
    # ---- input branches: eh_proj -> fc_embedding | fc_hidden (columns 0..N-1 = embedding, N..2N-1 = hidden)
    eh = mat(BLOCK + "nextn.eh_proj.weight")
    n = eh.shape[0]
    if eh.shape != (n, 2 * n):
        raise SystemExit(f"eh_proj is {eh.shape}, expected (n, 2n)")
    o.add("fc_embedding.weight", "q8_0", n, n, q8_0(eh[:, :n]))
    o.add("fc_hidden.weight", "q8_0", n, n, q8_0(eh[:, n:]))
    o.add("pre_fc_norm_embedding.weight", "f32", 1, n, f32(norm_values(BLOCK + "nextn.enorm.weight")))
    hn = norm_values(BLOCK + "nextn.hnorm.weight")
    o.add("pre_fc_norm_hidden.weight", "f32", 1, hn.size, f32(hn))

    # ---- the hc head (the mixer after the MTP block)
    hm = mat(BLOCK + "nextn.hc_head_down.weight")     # [hc_lr, hc_dim]
    hu = mat(BLOCK + "nextn.hc_head_up.weight")       # [hc_dim, hc_lr]
    o.add("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", hm.shape[0], hm.shape[1], bf16(hm))
    o.add("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", hu.shape[0], hu.shape[1], bf16(hu))
    hc_norm = norm_values(BLOCK + "nextn.hc_head_norm.weight")
    o.add("hyper_connection_mixer.hc_norm.weight", "f32", 1, hc_norm.size, f32(hc_norm))

    # ---- attention / FFN hyper-connections: the sidecar fuses down+inject in one [hc_lr + hc, hc_dim] tensor
    def hc_pair(prefix: str, down_inject: str, up: str, norm: str, hc: int) -> None:
        x = mat(down_inject)                          # [hc_lr + hc, hc_dim]
        lr = x.shape[0] - hc
        if lr <= 0:
            raise SystemExit(f"{down_inject} has {x.shape[0]} rows, too few for {hc} inject rows")
        o.add(prefix + ".input_mix_weight_down.weight", "bf16", lr, x.shape[1], bf16(x[:lr]))
        o.add(prefix + ".block_inject_weight.weight", "bf16", hc, x.shape[1], bf16(x[lr:]))
        u = mat(up)
        o.add(prefix + ".input_mix_weight_up.weight", "bf16", u.shape[0], u.shape[1], bf16(u))
        g = norm_values(norm)
        o.add(prefix + ".hc_norm.weight", "f32", 1, g.size, f32(g))

    hc = int(next(f.contents() for f in r.fields.values() if f.name == "qwen4exp.hyper_connection.count"))
    hc_pair("attn_hyper_connection", BLOCK + "hc_attn_down_inject.weight", BLOCK + "hc_attn_up.weight",
            BLOCK + "hc_attn_norm.weight", hc)
    hc_pair("mlp_hyper_connection", BLOCK + "hc_ffn_down_inject.weight", BLOCK + "hc_ffn_up.weight",
            BLOCK + "hc_ffn_norm.weight", hc)

    # ---- attention projections (Q8_0 copied verbatim, Q5_K decoded and requantized) and their norms
    for src, dst in ((BLOCK + "attn_q.weight", "self_attn.q_proj.weight"),
                     (BLOCK + "attn_k.weight", "self_attn.k_proj.weight"),
                     (BLOCK + "attn_v.weight", "self_attn.v_proj.weight"),
                     (BLOCK + "attn_output.weight", "self_attn.o_proj.weight")):
        t = T[src]
        if t.tensor_type == Q.Q5_K:
            payload = q8_0(mat(src))
        elif t.tensor_type == Q.Q8_0:
            payload = raw_bytes(src)
        else:
            raise SystemExit(f"{src}: unsupported projection type {t.tensor_type}, expected Q8_0 or Q5_K")
        o.add(dst, "q8_0", int(t.shape[1]), int(t.shape[0]), payload)
    for src, dst in ((BLOCK + "attn_q_norm.weight", "self_attn.q_norm.weight"),
                     (BLOCK + "attn_k_norm.weight", "self_attn.k_norm.weight")):
        g = norm_values(src)
        o.add(dst, "f32", 1, g.size, f32(g))

    # ---- the indexer: the QSA selection scores pooled keys with the drafter's OWN q/k projections, not the
    # attention's.  All four travel together or not at all; without them the runtime keeps its dense attention.
    idx_names = [BLOCK + "indexer." + s for s in ("q_proj.weight", "k_proj.weight", "q_norm.weight", "k_norm.weight")]
    present = [nm for nm in idx_names if nm in T]
    if present and len(present) != len(idx_names):
        raise SystemExit(f"the sidecar has {len(present)} of the 4 indexer tensors, not all of them")
    if present:
        iq = mat(idx_names[0])                    # [idx_heads * idx_dim, n_embd]
        ik = mat(idx_names[1])                    # [idx_dim, n_embd]
        if iq.shape[1] != n or ik.shape[1] != n:
            raise SystemExit(f"indexer projections are {iq.shape} / {ik.shape}, expected (..., {n})")
        if ik.shape[0] == 0 or iq.shape[0] % ik.shape[0] != 0:
            raise SystemExit(f"indexer q_proj has {iq.shape[0]} rows, not a multiple of the {ik.shape[0]}-wide key")
        o.add("indexer.q_proj.weight", "bf16", iq.shape[0], iq.shape[1], bf16(iq))
        o.add("indexer.k_proj.weight", "bf16", ik.shape[0], ik.shape[1], bf16(ik))
        for src, dst in ((idx_names[2], "indexer.q_norm.weight"), (idx_names[3], "indexer.k_norm.weight")):
            g = norm_values(src)
            if g.size != ik.shape[0]:
                raise SystemExit(f"{src} has {g.size} values, expected {ik.shape[0]} (the indexer key width)")
            o.add(dst, "f32", 1, g.size, f32(g))

    # ---- the shared expert, its gate, and the router
    for src, dst in ((BLOCK + "ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"),
                     (BLOCK + "ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"),
                     (BLOCK + "ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight")):
        t = T[src]
        if t.tensor_type == Q.Q5_K:
            payload = q8_0(mat(src))
        elif t.tensor_type == Q.Q8_0:
            payload = raw_bytes(src)
        else:
            raise SystemExit(f"{src}: unsupported projection type {t.tensor_type}, expected Q8_0 or Q5_K")
        o.add(dst, "q8_0", int(t.shape[1]), int(t.shape[0]), payload)
    # the runtime reads both of these through bf16(): the router scores and the shared-expert gate are BF16
    rg = mat(BLOCK + "ffn_gate_inp.weight")
    o.add("mlp.gate.weight", "bf16", rg.shape[0], rg.shape[1], bf16(rg))
    sg = vals(BLOCK + "ffn_gate_inp_shexp.weight")
    o.add("mlp.shared_expert_gate.weight", "bf16", 1, sg.size, bf16(sg))

    dense_bytes = o.close()

    # ---- routed experts: gate/up/down per expert -> the native [gate | up | down] blob, quantized bytes verbatim.
    # Q8_0 (the sidecar) and Q5_K (the original first shard) both ride the engine's native expert kernels unchanged.
    gt, ut, dt = T[BLOCK + "ffn_gate_exps.weight"], T[BLOCK + "ffn_up_exps.weight"], T[BLOCK + "ffn_down_exps.weight"]
    for t, name in ((gt, "gate"), (ut, "up"), (dt, "down")):
        if t.tensor_type not in (Q.Q5_K, Q.Q8_0):
            raise SystemExit(f"{name} experts are {t.tensor_type}, not Q5_K or Q8_0")
        if t.tensor_type != gt.tensor_type:
            raise SystemExit(f"{name} experts are {t.tensor_type} while gate is {gt.tensor_type}; "
                             "all three routed expert tensors must share one type")
    ne = int(gt.shape[2])
    h, ff = int(gt.shape[0]), int(gt.shape[1])
    if tuple(ut.shape) != (h, ff, ne) or tuple(dt.shape) != (ff, h, ne):
        raise SystemExit(f"inconsistent routed expert shapes: gate {tuple(gt.shape)}, up {tuple(ut.shape)}, "
                         f"down {tuple(dt.shape)}; expected up (h, ff, ne) and down (ff, h, ne)")
    block, size = gguf.GGML_QUANT_SIZES[gt.tensor_type]
    if h % block or ff % block:
        raise SystemExit(f"expert dimensions must be multiples of the {block}-value quantization block "
                         f"(n_embd={h}, n_ff={ff})")
    gu_row = (h // block) * size
    d_row = (ff // block) * size
    gbytes = np.ascontiguousarray(gt.data).reshape(ne, ff, gu_row)
    ubytes = np.ascontiguousarray(ut.data).reshape(ne, ff, gu_row)
    dbytes = np.ascontiguousarray(dt.data).reshape(ne, h, d_row)
    blob = 2 * ff * gu_row + h * d_row
    with open(work / "experts.bin", "wb") as f:
        for e in range(ne):
            f.write(gbytes[e].tobytes())
            f.write(ubytes[e].tobytes())
            f.write(dbytes[e].tobytes())
    (work / "experts.txt").write_text(
        NL.join(["format native",
                 f"gu_type {int(gt.tensor_type)}",
                 f"d_type {int(dt.tensor_type)}",
                 f"n_expert {ne}",
                 f"n_embd {h}",
                 f"n_ff {ff}",
                 f"blob_bytes {blob}"]) + NL,
        encoding="utf-8")
    print(f"wrote {out}: dense.bin {dense_bytes} B ({len(o.lines)} tensors), experts.bin {ne * blob} B "
          f"({ne} x {blob} B {gt.tensor_type.name})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plus-one-norms", action="store_true",
                    help="GemmaRMSNorm weights are stored as w-1: add 1 before writing (the Flash-Next checkpoint's convention)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    complete = out / "complete.json"
    # A rerun invalidates the old set before conversion starts. New files are published only after every conversion
    # succeeds, and the size-checked completion record is published last.
    complete.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix=out.name + ".tmp-", dir=out.parent) as tmp:
        work = Path(tmp)
        convert(a, work, out)
        sizes = {name: (work / name).stat().st_size for name in ARTIFACTS}
        # Whether this runtime carries the drafter's indexer, read back from the manifest just written. A launcher
        # cannot tell a pre-indexer runtime from a current one by the four artifact sizes: both are self-consistent.
        lines = [line.split() for line in (work / "dense.txt").read_text(encoding="utf-8").splitlines() if line.split()]
        indexer = any(parts[0].startswith("indexer.") for parts in lines)
        # The vocab layout is self-consistent either way too: a runtime that still carries the trunk's embedding and
        # head is an older one, wasting ~1 GiB of VRAM. Read the marker back from the manifest, do not assume it.
        names = {parts[0] for parts in lines}
        trunk_vocab = not (names & {"token_embd.weight", "output.weight"})
        (work / "complete.json").write_text(json.dumps({
            "schema": 2,
            "source": {"name": Path(a.gguf).name, "size": Path(a.gguf).stat().st_size},
            "artifacts": sizes,
            "indexer": indexer,
            "trunk_vocab": trunk_vocab,
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for name in ARTIFACTS:
            (work / name).replace(out / name)
        (work / "complete.json").replace(complete)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())