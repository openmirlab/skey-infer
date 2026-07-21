"""Offline public device, session, and bundled-checkpoint contracts."""
from __future__ import annotations

from pathlib import Path
import inspect
import pytest
import torch

from skey_infer import key_detection as kd


def test_session_status_lifecycle_and_model_call_counts(monkeypatch, tmp_path):
    calls = {"checkpoint": 0, "components": 0}
    checkpoint = tmp_path / "custom.pt"; checkpoint.write_bytes(b"x")
    monkeypatch.setattr(kd, "load_checkpoint", lambda path: calls.__setitem__("checkpoint", calls["checkpoint"] + 1) or {"audio": {"sr": 22050}})
    monkeypatch.setattr(kd, "load_model_components", lambda ckpt, device: calls.__setitem__("components", calls["components"] + 1) or (object(), object(), object()))
    handle = kd.KeySession(device="cpu", ckpt_path=checkpoint)
    assert handle.status == "unloaded"
    with pytest.raises(RuntimeError, match="not loaded"): handle.detect("audio.wav")
    handle.load(); handle.load()
    assert handle.status == "ready" and calls == {"checkpoint": 1, "components": 1}
    handle.release(); assert handle.status == "released"
    handle.load(); assert calls == {"checkpoint": 2, "components": 2}
    handle.close(); handle.close(); assert handle.status == "closed"
    with pytest.raises(RuntimeError, match="closed"): handle.load()
    with pytest.raises(RuntimeError, match="closed"): handle.detect("audio.wav")


def test_failed_and_context_close(monkeypatch):
    monkeypatch.setattr(kd, "load_checkpoint", lambda path: (_ for _ in ()).throw(FileNotFoundError("missing")))
    handle = kd.KeySession(device="cpu")
    with pytest.raises(FileNotFoundError): handle.load()
    assert handle.status == "failed"
    monkeypatch.setattr(kd, "load_checkpoint", lambda path: {"audio": {"sr": 22050}})
    monkeypatch.setattr(kd, "load_model_components", lambda ckpt, device: (object(), object(), object()))
    with kd.KeySession(device="cpu") as context:
        assert context.status == "ready"
    assert context.status == "closed"


def test_cache_info_bundled_custom_and_toml_runtime_resolution(monkeypatch, tmp_path):
    bundled = kd.KeySession(device="cpu").cache_info()
    assert bundled["bundled"] is True and bundled["cached"] is False
    custom = tmp_path / "custom.pt"; custom.write_bytes(b"x")
    assert kd.KeySession(device="cpu", ckpt_path=custom).cache_info()["exists"] is True
    monkeypatch.setattr(kd, "checkpoint_entry", lambda: {"name": "runtime.pt"})
    assert kd.default_checkpoint_path().name == "runtime.pt"


def test_auto_cpu_cuda_index_and_invalid_index(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert kd._resolve_device("auto") == torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert kd._resolve_device("cuda:1") == torch.device("cuda:1")
    with pytest.raises(RuntimeError, match="index"): kd._resolve_device("cuda:2")

def test_legacy_checkpoint_defaults_remain_public_signature_contract():
    assert inspect.signature(kd.KeySession).parameters["ckpt_path"].default == kd.DEFAULT_CHECKPOINT_PATH
    assert inspect.signature(kd.detect_key).parameters["ckpt_path"].default == kd.DEFAULT_CHECKPOINT_PATH
