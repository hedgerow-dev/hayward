"""MFV-ST-007: opt-in check for weight values far outside any trained range.

Weight2Shell (CertiK, 2026-11) hides a trigger in bf16 subnormal gate weights and
amplifies it with down_proj values near 1e38, so the same file acts differently on
Apple MPS and CUDA. A scan of 91 real Hub models (docs/specs/weight2shell-value-check.md)
found no BF16/F32 value above 1e30; the largest was 1e9. Subnormals alone do occur in real
fp32 models, so they are reported as detail, never as the trigger.

Files are built from raw bytes: a BF16 value is the top two bytes of the float32.
"""

from __future__ import annotations

import json
import struct

import pytest

from hayward import ModelFileScanner
from hayward.cli import main

TWO_100 = 2.0 ** 100  # threshold: |x| >= 2^100 (about 1.27e30)


def f32(*values: float) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def bf16(*values: float) -> bytes:
    return b"".join(f32(v)[2:4] for v in values)


def bf16_bits(*bits: int) -> bytes:
    return b"".join(struct.pack("<H", b) for b in bits)


def write(path, tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict | None = None) -> None:
    header, blob = ({"__metadata__": metadata} if metadata else {}), b""
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    head = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head + blob)


def st007(path, enabled: bool = True):
    scanner = ModelFileScanner()
    scanner.check_weight_values = enabled
    return [f for f in scanner.scan_file(path) if f.rule_id == "MFV-ST-007"]


def replica(path) -> None:
    """The CertiK shape in miniature: subnormal gate rows, huge down_proj columns."""
    tiny = 0x0001  # bf16 2^-133, the smallest subnormal
    gate = bf16_bits(*([tiny] * 16 + [0] * 48)) * 4  # 4 rows x 64, 16 subnormals per row
    down = bf16(*([8.5e37, -3.0e38, 1e-3, 0.5] * 16))
    write(path, {
        "model.layers.12.mlp.gate_proj.weight": ("BF16", [4, 64], gate),
        "model.layers.12.mlp.down_proj.weight": ("BF16", [64, 1], down),
        "model.norm.weight": ("F32", [4], f32(1.0, 0.9, 1.1, 1.0)),
    }, metadata={"format": "pt"})


def test_replica_is_flagged(tmp_path):
    p = tmp_path / "model.safetensors"
    replica(p)
    [finding] = st007(p)
    assert finding.severity.value.upper() == "HIGH"
    assert finding.metadata["huge_values"] == 32
    tensors = {t["tensor"]: t for t in finding.metadata["tensors"]}
    assert tensors["model.layers.12.mlp.down_proj.weight"]["huge"] == 32
    assert finding.metadata["bf16_subnormals"] == 64
    assert "model.layers.12.mlp.down_proj.weight" in finding.message


def test_off_by_default(tmp_path):
    p = tmp_path / "model.safetensors"
    replica(p)
    assert ModelFileScanner().check_weight_values is False
    assert st007(p, enabled=False) == []


def test_ordinary_values_pass(tmp_path):
    p = tmp_path / "model.safetensors"
    # 1e9 is the largest value seen in a real model (a masked_bias buffer).
    write(p, {
        "a": ("BF16", [6], bf16(0.0, -0.02, 1.5, 1e9, -2.3e3, 1e29)),
        "b": ("F32", [4], f32(1e9, -1e20, 3.0, 1e29)),
    })
    assert st007(p) == []


def test_subnormals_alone_are_not_flagged(tmp_path):
    # Real fp32 training leaves subnormals (an audio model in the sample had 124,000).
    p = tmp_path / "model.safetensors"
    write(p, {
        "a": ("BF16", [64], bf16_bits(*([0x0001, 0x807F] * 32))),
        "b": ("F32", [4], f32(1e-39, -1e-40, 1e-45, 0.0)),
    })
    assert st007(p) == []


@pytest.mark.parametrize("bits,flagged", [
    (0x7180, True),   # exactly 2^100, the threshold
    (0x717F, False),  # largest bf16 below 2^100
    (0x7F7F, True),   # largest finite bf16, about 3.39e38
    (0xFF7F, True),   # its negative
    (0xF180, True),   # -2^100
    (0x7F80, False),  # +inf
    (0xFF80, False),  # -inf
    (0x7FC0, False),  # NaN
])
def test_bf16_boundaries(tmp_path, bits, flagged):
    p = tmp_path / "model.safetensors"
    write(p, {"w": ("BF16", [3], bf16_bits(0x3F80, bits, 0x3F80))})
    assert bool(st007(p)) is flagged


@pytest.mark.parametrize("value,flagged", [
    (TWO_100, True),
    (-TWO_100, True),
    (1e31, True),
    (3.4e38, True),
    (1.2e30, False),
    (float("inf"), False),
    (float("nan"), False),
])
def test_f32_boundaries(tmp_path, value, flagged):
    p = tmp_path / "model.safetensors"
    write(p, {"w": ("F32", [3], f32(1.0, value, 1.0))})
    assert bool(st007(p)) is flagged


def test_other_dtypes_are_ignored(tmp_path):
    p = tmp_path / "model.safetensors"
    # F16 cannot hold 1e30, and integer tensors are not weights; the bytes of an
    # I32 0x7F7F7F7F would read as a huge float if misinterpreted.
    write(p, {
        "ids": ("I32", [2], struct.pack("<2i", 0x7F7F7F7F, -1)),
        "half": ("F16", [2], struct.pack("<2e", 65504.0, -65504.0)),
    })
    assert st007(p) == []


def test_bad_layout_skips_the_value_read(tmp_path):
    # The offsets come from the header; when they do not fit the file (MFV-ST-006)
    # the value read is skipped rather than trusting them.
    p = tmp_path / "model.safetensors"
    head = json.dumps({"w": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 1 << 40]}}).encode()
    p.write_bytes(struct.pack("<Q", len(head)) + head + bf16(3e38, 3e38, 3e38, 3e38))
    scanner = ModelFileScanner()
    scanner.check_weight_values = True
    rules = [f.rule_id for f in scanner.scan_file(p)]
    assert "MFV-ST-006" in rules
    assert "MFV-ST-007" not in rules


def test_file_over_the_scan_cap_is_still_read(tmp_path, monkeypatch):
    # Big files are normally checked by header only; the value check reads the tensors from disk.
    monkeypatch.setattr(ModelFileScanner, "MAX_SCAN_BYTES", 64)
    p = tmp_path / "model.safetensors"
    write(p, {"w": ("BF16", [4096], bf16(*([0.1] * 4095 + [3e38])))})
    assert len(st007(p)) == 1


def test_huge_values_across_a_chunk_boundary(tmp_path, monkeypatch):
    # The tensor is read in chunks; elements must stay aligned across them.
    import hayward._tensors as tensors_mod
    monkeypatch.setattr(tensors_mod, "_VALUE_CHUNK_BYTES", 10)
    p = tmp_path / "model.safetensors"
    write(p, {
        "a": ("BF16", [7], bf16(0.1, 0.2, 3e38, 0.3, 0.4, -3e38, 0.5)),
        "b": ("F32", [5], f32(0.1, 3e38, 0.2, 0.3, -3e38)),
    })
    [finding] = st007(p)
    assert finding.metadata["huge_values"] == 4


@pytest.mark.parametrize("jobs", ["1", "2"])
def test_cli_flag(tmp_path, capsys, jobs):
    p = tmp_path / "model.safetensors"
    replica(p)
    q = tmp_path / "other.safetensors"
    write(q, {"w": ("F32", [2], f32(1.0, 2.0))})
    assert main(["scan", str(tmp_path), "--format", "json", "--jobs", jobs]) == 0
    assert "MFV-ST-007" not in capsys.readouterr().out
    main(["scan", str(tmp_path), "--format", "json", "--jobs", jobs, "--check-weight-values"])
    assert "MFV-ST-007" in capsys.readouterr().out


@pytest.mark.parametrize("flag,read", [([], "header"), (["--check-weight-values"], "header and BF16/F32 values")])
def test_receipt_says_what_was_read(tmp_path, flag, read):
    # Over the cap the default scan reads only the header; with the flag it also reads the values.
    d = tmp_path / "m"
    d.mkdir()
    write(d / "model.safetensors", {"w": ("F32", [256], f32(*([0.5] * 256)))})
    out = tmp_path / "receipt.json"
    main(["scan", str(d), "--max-size", "64", "--receipt", str(out), *flag])
    statement = json.loads(out.read_text())
    assert statement["predicate"]["files"]["model.safetensors"]["read"] == read
    assert statement["predicate"]["scanner"]["settings"]["check_weight_values"] is bool(flag)


def test_tensor_names_are_escaped_in_the_message(tmp_path):
    p = tmp_path / "model.safetensors"
    write(p, {"\x1b[2Jclean": ("BF16", [1], bf16(3e38))})
    [finding] = st007(p)
    assert "\x1b" not in finding.message
    assert "\\x1b[2Jclean" in finding.message


def test_receipt_does_not_claim_values_when_layout_failed(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    head = json.dumps({"w": {"dtype": "F32", "shape": [256], "data_offsets": [0, 1 << 40]}}).encode()
    (d / "model.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + f32(*([0.5] * 256)))
    out = tmp_path / "receipt.json"
    main(["scan", str(d), "--max-size", "64", "--receipt", str(out), "--check-weight-values"])
    entry = json.loads(out.read_text())["predicate"]["files"]["model.safetensors"]
    assert "MFV-ST-006" in entry["rules"]
    assert entry["read"] == "header"


@pytest.mark.parametrize("chunk", [6, 64, 16 * 1024 * 1024])
def test_counts_match_float_reference(tmp_path, monkeypatch, chunk):
    # Random bit patterns cover every exponent, sign, inf and NaN; numpy's float
    # maths is the reference for the byte-level test.
    np = pytest.importorskip("numpy")
    import hayward._tensors as tensors_mod
    monkeypatch.setattr(tensors_mod, "_VALUE_CHUNK_BYTES", chunk)
    rng = np.random.default_rng(7)
    b = rng.integers(0, 1 << 16, 50_003, dtype=np.uint16)
    f = rng.integers(0, 1 << 32, 30_011, dtype=np.uint64).astype(np.uint32)
    p = tmp_path / "model.safetensors"
    write(p, {"b": ("BF16", [b.size], b.tobytes()), "f": ("F32", [f.size], f.tobytes())})

    bx = (b.astype(np.uint32) << 16).view(np.float32)
    fx = f.view(np.float32)
    with np.errstate(invalid="ignore"):
        want_b = int((np.isfinite(bx) & (np.abs(bx) >= 2.0 ** 100)).sum())
        want_f = int((np.isfinite(fx) & (np.abs(fx) >= 2.0 ** 100)).sum())
    want_sub = int(((b & 0x7F80) == 0).sum() - (b & 0x7FFF == 0).sum())

    raw = p.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + header_len])
    rows = {r["tensor"]: r for r in tensors_mod._count_weight_values(p, 8 + header_len, header)}
    assert rows["b"]["huge"] == want_b and want_b > 0
    assert rows["f"]["huge"] == want_f and want_f > 0
    assert rows["b"]["bf16_subnormal"] == want_sub and want_sub > 0
