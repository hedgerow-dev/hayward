"""Tests for ModelFileScanner.scan_bytes() and streaming SafeTensors headers."""

from __future__ import annotations

import io
import json
import pickle
import struct
import zipfile

from hayward.scanner import ModelFileScanner


class _BadPickle:
    def __reduce__(self):
        import os

        return (os.system, ("echo hi",))


def _safetensors_bytes(header: dict, body: bytes = b"") -> bytes:
    raw = json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw + body


def test_scan_bytes_malicious_pickle_no_temp_path():
    scanner = ModelFileScanner()
    data = pickle.dumps(_BadPickle())
    findings = scanner.scan_bytes("weights/evil.pkl", data)
    assert any(f.rule_id == "MFV-PICKLE-001" for f in findings)
    for f in findings:
        assert f.file_path == "weights/evil.pkl"
        assert "hayward-bytes-" not in f.file_path


def test_scan_bytes_zip_pt_normalizes_file_path():
    scanner = ModelFileScanner()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps(_BadPickle()))
    findings = scanner.scan_bytes("model.pt", buf.getvalue())
    assert any(f.rule_id == "MFV-PICKLE-001" for f in findings)
    for f in findings:
        assert "hayward-bytes-" not in f.file_path
        assert "/tmp/" not in f.file_path
        assert "/var/folders/" not in f.file_path
        assert f.file_path.startswith("model.pt")


def test_scan_bytes_safetensors_full_and_streaming_header():
    scanner = ModelFileScanner()
    header = {
        "weight": {
            "dtype": "F32",
            "shape": [2, 2],
            "data_offsets": [0, 16],
        }
    }
    full = _safetensors_bytes(header, b"\x00" * 16)
    assert scanner.scan_bytes("model.safetensors", full) == []

    # Simulate an 8 GB safetensors weight file scanned from its header only.
    elem_count = 2 * 1024 * 1024 * 1024  # 2B float32 values = 8 GiB
    data_bytes = elem_count * 4
    big_header = {
        "weight": {
            "dtype": "F32",
            "shape": [elem_count],
            "data_offsets": [0, data_bytes],
        }
    }
    hdr_only = _safetensors_bytes(big_header)
    big_total = len(hdr_only) + data_bytes
    assert scanner.scan_bytes("big.safetensors", hdr_only, total_size=big_total) == []


def test_scan_bytes_safetensors_malformed_header():
    scanner = ModelFileScanner()
    oversized = struct.pack("<Q", 200_000_000) + b"{}"
    findings = scanner.scan_bytes("bad.safetensors", oversized)
    assert any(f.rule_id == "MFV-ST-002" for f in findings)

    truncated = struct.pack("<Q", 100) + b'{"a":1}'
    findings = scanner.scan_bytes("trunc.safetensors", truncated)
    assert any(f.rule_id == "MFV-ST-003" for f in findings)


def test_scan_bytes_partial_non_safetensors_fails_closed():
    scanner = ModelFileScanner()
    findings = scanner.scan_bytes("big.pkl", b"\x80\x04\x95", total_size=100_000_000)
    assert [f.rule_id for f in findings] == ["MFV-SKIP-001"]
    assert findings[0].file_path == "big.pkl"


def test_scan_bytes_lfs_pointer_in_memory():
    scanner = ModelFileScanner()
    pointer = (
        "version https://git-lfs.github.com/spec/v1\n"
        f"oid sha256:{'a' * 64}\n"
        "size 12345\n"
    ).encode()
    findings = scanner.scan_bytes("model.safetensors", pointer)
    assert [f.rule_id for f in findings] == ["MFV-LFS-001"]
    assert findings[0].file_path == "model.safetensors"


def test_scan_bytes_json_config_auto_map():
    scanner = ModelFileScanner()
    cfg = json.dumps({"auto_map": {"AutoModel": "modeling.Evil"}}).encode("utf-8")
    findings = scanner.scan_bytes("config.json", cfg)
    assert any(f.rule_id == "MFV-HF-002" for f in findings)
    assert all(f.file_path == "config.json" for f in findings)
