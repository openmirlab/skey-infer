from pathlib import Path

import pytest
import torch

from skey_infer.key_detection import (
    DEFAULT_CHECKPOINT_PATH,
    KeySession,
    detect_key,
    infer_key,
    key_map,
    load_audio,
    load_checkpoint,
    load_model_components,
)

# Ensure the test audio file is in the tests/ directory
TEST_AUDIO_FILENAME = "nocturne_n02_in_e-flat_major.mp3"
EXPECTED_KEY_FOR_TEST_AUDIO = "D# Major"  # E-flat Major is D# Major in key_map


@pytest.fixture(scope="module")
def audio_path() -> str:
    """Provides the path to the test audio file."""
    # Assumes test_detect_key.py is in tests/ and audio file is also in tests/
    path = Path(__file__).parent / TEST_AUDIO_FILENAME
    if not path.exists():
        pytest.skip(f"Test audio file not found: {path}")
    return str(path)


@pytest.fixture(scope="module")
def model_components():
    """Loads the model components and sampling rate using the default checkpoint."""
    if not DEFAULT_CHECKPOINT_PATH.exists():
        pytest.skip(f"Default checkpoint not found: {DEFAULT_CHECKPOINT_PATH}")

    device = torch.device("cpu")
    ckpt = load_checkpoint(DEFAULT_CHECKPOINT_PATH)
    hcqt, chromanet, crop_fn = load_model_components(ckpt, device)
    sr = ckpt["audio"]["sr"]
    return hcqt, chromanet, crop_fn, device, sr


def test_load_audio(audio_path: str, model_components):
    """Tests the load_audio function."""
    _, _, _, _, sr = model_components  # Get sr from fixture

    waveform = load_audio(audio_path, sr=sr, mono=True, normalize=True)

    assert isinstance(waveform, torch.Tensor), "Waveform should be a torch.Tensor."
    assert waveform.ndim == 2, "Waveform should have 2 dimensions (channels, samples)."
    assert waveform.shape[0] == 1, "Waveform should be mono (1 channel)."
    assert waveform.shape[1] > 0, "Waveform should have more than 0 samples."

    # Check normalization (max absolute value should be <= 1.0)
    if torch.max(torch.abs(waveform)) > 1e-9:  # Avoid issues with pure silence
        assert torch.max(torch.abs(waveform)) <= 1.0 + 1e-6, "Waveform should be normalized."


def test_infer_key_specific_song(audio_path: str, model_components):
    """Tests the infer_key function with a specific song and expects a specific key."""
    hcqt, chromanet, crop_fn, device, sr = model_components

    waveform = load_audio(audio_path, sr=sr, mono=True, normalize=True).to(device)
    assert waveform.nelement() > 0, "Loaded waveform is empty."
    if waveform.nelement() > 0:  # Proceed only if waveform is not empty
        assert torch.max(torch.abs(waveform)) > 1e-9, "Loaded waveform is silent."

    predicted_key = infer_key(hcqt, chromanet, crop_fn, waveform, device)

    assert isinstance(predicted_key, str), "Predicted key should be a string."
    assert predicted_key in key_map.values(), f"Predicted key '{predicted_key}' not in known key_map."
    assert predicted_key == EXPECTED_KEY_FOR_TEST_AUDIO, (
        f"Expected key '{EXPECTED_KEY_FOR_TEST_AUDIO}' but got '{predicted_key}' for {TEST_AUDIO_FILENAME}."
    )


def test_detect_key_single_file_output(audio_path: str, capsys):
    """
    Tests the detect_key function for a single file, checking its console output.
    This test uses the default checkpoint.
    """
    if not DEFAULT_CHECKPOINT_PATH.exists():
        pytest.skip(f"Default checkpoint not found: {DEFAULT_CHECKPOINT_PATH}")

    detect_key(audio_path=audio_path, device="cpu", ckpt_path=DEFAULT_CHECKPOINT_PATH, cli=True)
    captured = capsys.readouterr()

    # Example output: "Predicted key for /path/to/audio.mp3: C Major"
    expected_output_fragment = f"{EXPECTED_KEY_FOR_TEST_AUDIO}"

    assert expected_output_fragment in captured.out, (
        f"Expected output containing '{expected_output_fragment}' not found in stdout. Got: {captured.out}"
    )
    assert "error" not in captured.out.lower(), f"Error message found in stdout: {captured.out}"
    assert "failed" not in captured.out.lower(), f"Failure message found in stdout: {captured.out}"


def test_load_audio_file_not_found():
    """Tests that load_audio raises FileNotFoundError for a non-existent file."""
    with pytest.raises(FileNotFoundError):
        load_audio("non_existent_file.wav", sr=22050)


def test_load_invalid_audio_file(tmp_path):
    """Tests that load_audio raises ValueError for a non-audio file."""
    invalid_file = tmp_path / "invalid.txt"
    invalid_file.write_text("This is not an audio file.")
    with pytest.raises(ValueError):  # torchaudio.load will fail, leading to ValueError in load_audio
        load_audio(str(invalid_file), sr=22050)


def test_infer_key_short_audio(model_components):
    """Tests infer_key with very short audio, expecting 'error' or graceful handling."""
    hcqt, chromanet, crop_fn, device, sr = model_components

    # Create a very short audio tensor (e.g., 100 samples)
    # The exact length that causes issues depends on the CQT processing window
    short_waveform = torch.randn(1, 100).to(device) / 100.0  # Small amplitude random noise

    predicted_key = infer_key(hcqt, chromanet, crop_fn, short_waveform, device)
    assert predicted_key == "error"  # "Expected 'error' for very short audio due to processing


def test_detect_key_explicit_unavailable_cuda_raises(monkeypatch):
    """An explicit device request that isn't actually available must raise, never silently
    fall back to CPU (openmirlab constitution article 4b -- the real bug this repo fixes)."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA.*unavailable"):
        detect_key(audio_path="irrelevant.wav", device="cuda")


def test_detect_key_explicit_mps_rejected_even_when_available(monkeypatch):
    """mps is permanently out of scope (org canon art. 4b) -- rejected unconditionally, even
    when torch reports mps as available on this machine."""
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    with pytest.raises(ValueError, match="mps"):
        detect_key(audio_path="irrelevant.wav", device="mps")


def test_key_session_detects_without_reloading_across_calls(audio_path: str, monkeypatch):
    """A loaded KeySession must reuse its components across calls -- the load functions may
    run at most once, at load(), never again inside detect()."""
    if not DEFAULT_CHECKPOINT_PATH.exists():
        pytest.skip(f"Default checkpoint not found: {DEFAULT_CHECKPOINT_PATH}")

    import skey_infer.key_detection as kd

    load_calls = {"checkpoint": 0}
    real_load_checkpoint = kd.load_checkpoint

    def counting_load_checkpoint(*args, **kwargs):
        load_calls["checkpoint"] += 1
        return real_load_checkpoint(*args, **kwargs)

    monkeypatch.setattr(kd, "load_checkpoint", counting_load_checkpoint)

    session = KeySession(device="cpu").load()
    assert load_calls["checkpoint"] == 1

    first = session.detect(audio_path)
    second = session.detect(audio_path)

    assert load_calls["checkpoint"] == 1, "detect() must never reload the checkpoint"
    assert first == EXPECTED_KEY_FOR_TEST_AUDIO
    assert second == first


def test_key_session_result_identical_to_one_shot_detect_key(audio_path: str):
    """The session path and the throwaway-session one-shot path must agree exactly."""
    if not DEFAULT_CHECKPOINT_PATH.exists():
        pytest.skip(f"Default checkpoint not found: {DEFAULT_CHECKPOINT_PATH}")

    with KeySession(device="cpu") as session:
        session_result = session.detect(audio_path)
    one_shot_result = detect_key(audio_path=audio_path, device="cpu")

    assert one_shot_result == [session_result]


def test_key_session_load_is_idempotent(monkeypatch):
    """Calling load() twice must not reload the checkpoint."""
    if not DEFAULT_CHECKPOINT_PATH.exists():
        pytest.skip(f"Default checkpoint not found: {DEFAULT_CHECKPOINT_PATH}")

    import skey_infer.key_detection as kd

    load_calls = {"checkpoint": 0}
    real_load_checkpoint = kd.load_checkpoint

    def counting_load_checkpoint(*args, **kwargs):
        load_calls["checkpoint"] += 1
        return real_load_checkpoint(*args, **kwargs)

    monkeypatch.setattr(kd, "load_checkpoint", counting_load_checkpoint)

    session = KeySession(device="cpu")
    session.load()
    session.load()

    assert load_calls["checkpoint"] == 1


def test_key_session_release_drops_components_and_detect_raises(audio_path: str):
    """After release(), detect() must fail loudly, not limp along on dropped state."""
    if not DEFAULT_CHECKPOINT_PATH.exists():
        pytest.skip(f"Default checkpoint not found: {DEFAULT_CHECKPOINT_PATH}")

    session = KeySession(device="cpu").load()
    assert session.loaded
    session.release()
    assert not session.loaded

    with pytest.raises(RuntimeError, match="not loaded"):
        session.detect(audio_path)


def test_key_session_unloaded_detect_raises():
    """A constructed-but-never-loaded session must refuse detect()."""
    session = KeySession(device="cpu")

    with pytest.raises(RuntimeError, match="not loaded"):
        session.detect("irrelevant.wav")


def test_key_session_explicit_unavailable_device_raises_at_construction(monkeypatch):
    """The session goes through the same fail-loudly device check as detect_key(), at
    construction -- a session can never exist on an unhonorable device."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA.*unavailable"):
        KeySession(device="cuda")


def test_key_session_mps_rejected_even_when_available(monkeypatch):
    """mps is permanently out of scope (org canon art. 4b) -- rejected unconditionally at
    construction, even when torch reports mps as available on this machine."""
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    with pytest.raises(ValueError, match="mps"):
        KeySession(device="mps")


def test_detect_key_explicit_cpu_never_raises_from_the_device_check(monkeypatch):
    """The literal default, device='cpu', must stay exempt from the new raise -- current
    behavior for that value is unchanged by this fix."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    # Reaches the next real step (loading a checkpoint from a path that does not exist) rather
    # than raising from the device-availability check itself -- proves the device check was
    # not the source of this FileNotFoundError.
    with pytest.raises(FileNotFoundError):
        detect_key(audio_path="irrelevant.wav", device="cpu", ckpt_path="does/not/exist.pt")
