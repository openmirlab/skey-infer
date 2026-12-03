"""Real dynamic-length parity against fresh, unpatched S-KEY components.

Reads: repository export tool, bundled checkpoint and optional ONNX test tools.
Uses the existing source music fixture; pure-tone chords exercise real refusal.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from skey_infer.key_detection import default_checkpoint_path, load_checkpoint, load_model_components

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("skey_export_tool", ROOT / "tools" / "export_onnx.py")
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


@pytest.fixture(scope="module", autouse=True)
def small_thread_budget():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def accepted_export(tmp_path_factory):
    output = tmp_path_factory.mktemp("verified-onnx") / "skey.onnx"
    receipt = exporter.export_verified(output)
    return output, receipt


def test_export_matches_separately_loaded_unpatched_pipeline(accepted_export):
    output, receipt = accepted_export
    checkpoint = load_checkpoint(default_checkpoint_path())
    hcqt, net, crop = load_model_components(checkpoint, torch.device("cpu"))
    assert sum(getattr(m, "norm", None) is torch.nn.functional.layer_norm for m in net.modules()) == 14
    assert isinstance(net.global_average_pool, torch.nn.AdaptiveAvgPool2d)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(output), sess_options=options, providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].name == "audio"
    assert session.get_inputs()[0].shape == [1, "samples"]
    assert session.get_outputs()[0].name == "probs"
    for _, audio in exporter.music_fixtures():
        with torch.inference_mode():
            reference = net(crop(hcqt(torch.from_numpy(audio).unsqueeze(0)), torch.zeros(1))).numpy()
        actual = session.run(None, {"audio": audio})[0]
        assert reference.argmax() == actual.argmax()
        assert np.max(np.abs(reference - actual)) <= 1e-4
        assert actual.dtype == np.float32 and actual.shape == (1, 24)
    assert len(receipt["comparisons"]) == 2
    assert receipt["acceptance"]["baseline"]["source_sha256"] == exporter.MUSIC_SHA256
    assert "Pure-tone" in receipt["acceptance"]["known_limit"]
    assert receipt["versions"]["libsndfile"]
    assert receipt["reference"].startswith("fresh unpatched")
    # Building the export copy must not patch the shared classes/reference instance.
    assert sum(getattr(m, "norm", None) is torch.nn.functional.layer_norm for m in net.modules()) == 14


def test_argmax_change_fails_even_within_float_tolerance():
    expected = np.zeros((1, 24), np.float32)
    expected[0, :2] = [0.50001, 0.49999]
    actual = expected.copy()
    actual[0, :2] = actual[0, :2][::-1]
    assert np.abs(actual - expected).max() < 1e-4
    with pytest.raises(ValueError, match="comparison failed"):
        exporter.validate_probabilities(expected, actual)


def test_float_drift_fails_even_with_equal_argmax():
    expected = np.zeros((1, 24), np.float32)
    expected[0, :2] = [0.8, 0.2]
    actual = expected.copy()
    actual[0, :2] = [0.79, 0.21]
    with pytest.raises(ValueError, match="comparison failed"):
        exporter.validate_probabilities(expected, actual)


def test_nonfinite_output_fails():
    valid = np.full((1, 24), 1 / 24, np.float32)
    invalid = valid.copy()
    invalid[0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        exporter.validate_probabilities(valid, invalid)


@pytest.mark.skipif(
    torch.__version__.split("+")[0] != "2.7.1" or ort.__version__ != "1.23.2",
    reason="Pure-tone refusal is a regression of the verified Torch 2.7.1 / ORT 1.23.2 tool environment",
)
@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("chord_index", [0, 1, 2])
def test_real_pure_chord_failure_preserves_destination(
    tmp_path, monkeypatch, accepted_export, existing, chord_index
):
    import soundfile

    output = tmp_path / "skey.onnx"
    original = b"previous accepted bytes"
    if existing:
        output.write_bytes(original)
    _, audio = list(exporter.generated_fixtures())[chord_index]
    chord = tmp_path / "known-limit.wav"
    soundfile.write(chord, audio[0], exporter.SAMPLE_RATE, subtype="FLOAT")

    # Reuse the real exported graph; the decoder, fresh reference and comparator run normally.
    def copy_export(_model, _args, path, **_kwargs):
        Path(path).write_bytes(accepted_export[0].read_bytes())

    monkeypatch.setattr(torch.onnx, "export", copy_export)
    with pytest.raises(ValueError, match="Unpatched reference comparison failed"):
        exporter.export_verified(output, [chord])
    assert output.read_bytes() == original if existing else not output.exists()
    assert set(tmp_path.iterdir()) == ({output, chord} if existing else {chord})


def test_required_baseline_is_not_optional(tmp_path, monkeypatch):
    monkeypatch.setattr(exporter, "MUSIC_FIXTURE", tmp_path / "missing.mp3")
    with pytest.raises(FileNotFoundError, match="Required baseline music"):
        exporter.export_verified(tmp_path / "unaccepted.onnx")
    assert not (tmp_path / "unaccepted.onnx").exists()
