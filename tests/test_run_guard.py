"""Tests for hayward run (zero-code guard) and Buckthorn remote-code vetting."""

from __future__ import annotations

import pickle
import sys
import types

import pytest

from hayward import cli, guard


class _BadPickle:
    def __reduce__(self):
        import os

        return (os.system, ("echo pwned",))


def test_hayward_run_blocks_malicious_and_allows_clean(tmp_path):
    clean = tmp_path / "clean.pkl"
    evil = tmp_path / "evil.pkl"
    clean.write_bytes(pickle.dumps({"ok": [1, 2, 3]}))
    evil.write_bytes(pickle.dumps(_BadPickle()))

    script = "import pickle, sys\npickle.load(open(sys.argv[1], 'rb'))\n"
    assert cli.main(["run", "--", sys.executable, "-c", script, str(clean)]) == 0
    assert cli.main(["run", "--", sys.executable, "-c", script, str(evil)]) != 0
    assert cli.main(["run", "--mode", "warn", "--", sys.executable, "-c", script, str(evil)]) == 0


def test_hayward_run_missing_command_exits_2():
    assert cli.main(["run"]) == 2
    assert cli.main(["run", "--"]) == 2


def test_vet_remote_code_with_buckthorn_outcomes(tmp_path, monkeypatch):
    mod_dir = tmp_path / "transformers_modules" / "org" / "repo" / "abc123"
    mod_dir.mkdir(parents=True)
    py_file = mod_dir / "modeling.py"
    py_file.write_text("x = 1\n", encoding="utf-8")
    code = compile(py_file.read_text(encoding="utf-8"), str(py_file), "exec")

    def make_fake_buckthorn(verdict_value: str):
        bkt = types.ModuleType("buckthorn")
        hf = types.ModuleType("buckthorn.hf")

        class FakeFinding:
            def __init__(self, rule_id, message):
                self.rule_id = rule_id
                self.message = message

        class FakeResult:
            verdict = verdict_value
            findings = [FakeFinding("BKT-HF-008", "exfil")] if verdict_value != "clean" else []

        hf.scan_code_bytes = lambda name, data: FakeResult()
        bkt.hf = hf
        return bkt, hf

    try:
        guard.install(vet_remote_code=True)

        # Clean Buckthorn verdict lets the exec proceed.
        bkt_pkg, hf_mod = make_fake_buckthorn("clean")
        monkeypatch.setitem(sys.modules, "buckthorn", bkt_pkg)
        monkeypatch.setitem(sys.modules, "buckthorn.hf", hf_mod)
        guard._vet_cache.clear()
        guard._check_remote_code(code)

        # Flagged Buckthorn verdict raises UnsafeModelError (MFV-HF-002).
        bkt_pkg, hf_mod = make_fake_buckthorn("flagged")
        monkeypatch.setitem(sys.modules, "buckthorn", bkt_pkg)
        monkeypatch.setitem(sys.modules, "buckthorn.hf", hf_mod)
        guard._vet_cache.clear()
        with pytest.raises(guard.UnsafeModelError) as exc_info:
            guard._check_remote_code(code)
        assert "MFV-HF-002" in exc_info.value.rule_ids

        # Missing Buckthorn fails closed (MFV-HF-002).
        monkeypatch.setitem(sys.modules, "buckthorn", None)
        monkeypatch.setitem(sys.modules, "buckthorn.hf", None)
        guard._vet_cache.clear()
        with pytest.raises(guard.UnsafeModelError) as exc_info:
            guard._check_remote_code(code)
        assert "MFV-HF-002" in exc_info.value.rule_ids
        assert "not installed" in str(exc_info.value)
    finally:
        guard.uninstall()
