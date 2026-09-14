"""Checkpoint-config and device-resolution contract tests -- coverage the phonon-readiness
audit flagged as thin (dev skill's "verify ... malformed-config errors" + device contract)."""
from pathlib import Path

import pytest
import torch

from skey_infer import key_detection as kd
from skey_infer.config import checkpoint_entry


def test_checkpoint_entry_has_required_fields():
    entry = checkpoint_entry()
    for field in ("name", "source", "provenance", "license", "integrity", "cache_behavior"):
        assert field in entry, f"checkpoint_entry() is missing required field {field!r}"
    assert entry["name"].endswith(".pt")


def test_checkpoint_entry_missing_file_raises(monkeypatch, tmp_path):
    import skey_infer.config as config_mod

    monkeypatch.setattr(config_mod, "__file__", str(tmp_path / "does_not_exist" / "__init__.py"))
    with pytest.raises(FileNotFoundError):
        config_mod.checkpoint_entry()


def test_checkpoint_entry_malformed_toml_raises(monkeypatch, tmp_path):
    import skey_infer.config as config_mod

    bad_dir = tmp_path / "badconfig"
    bad_dir.mkdir()
    (bad_dir / "checkpoints.toml").write_text("this is not valid toml [[[")
    monkeypatch.setattr(config_mod, "__file__", str(bad_dir / "__init__.py"))
    with pytest.raises(Exception):  # tomllib raises tomllib.TOMLDecodeError
        config_mod.checkpoint_entry()


def test_checkpoint_entry_missing_model_key_raises(monkeypatch, tmp_path):
    import skey_infer.config as config_mod

    bad_dir = tmp_path / "noModelConfig"
    bad_dir.mkdir()
    (bad_dir / "checkpoints.toml").write_text("[models.other]\nname = 'x.pt'\n")
    monkeypatch.setattr(config_mod, "__file__", str(bad_dir / "__init__.py"))
    with pytest.raises(KeyError):
        config_mod.checkpoint_entry()


def test_resolve_device_none_defaults_to_cpu():
    assert kd._resolve_device(None) == torch.device("cpu")


def test_resolve_device_explicit_cpu():
    assert kd._resolve_device("cpu") == torch.device("cpu")


def test_resolve_device_invalid_string_raises():
    with pytest.raises(ValueError):
        kd._resolve_device("tpu")


def test_resolve_device_cuda_bad_index_format_raises(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(ValueError, match="invalid CUDA device"):
        kd._resolve_device("cuda:abc")


def test_resolve_device_cuda_no_index_when_available(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert kd._resolve_device("cuda") == torch.device("cuda")


def test_resolve_device_auto_prefers_cuda_then_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert kd._resolve_device("auto") == torch.device("cuda")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert kd._resolve_device("auto") == torch.device("cpu")


def test_resolve_device_auto_never_resolves_to_mps_even_if_available(monkeypatch):
    """Org canon art. 4b: 'auto' must never select mps, even when mps reports available."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert kd._resolve_device("auto") == torch.device("cpu")


def test_resolve_device_mps_rejected_even_when_available(monkeypatch):
    """mps is permanently out of scope (org canon art. 4b) -- rejected regardless of
    whether torch reports it as available on this machine."""
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    with pytest.raises(ValueError, match="mps"):
        kd._resolve_device("mps")


def test_resolve_device_mps_rejected_when_unavailable():
    with pytest.raises(ValueError, match="mps"):
        kd._resolve_device("mps")
