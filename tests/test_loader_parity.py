"""Golden-fixture parity tests for load_audio()'s soundfile-direct decode path.

Proves load_audio() (skey_infer/key_detection.py) is bit-identical to the pre-migration
implementation that called torchaudio.load(path, backend="soundfile") -- the call that broke
on torchaudio>=2.11 (routes into torchcodec instead of libsndfile, see pyproject.toml's
dependency comment and CLAUDE.md's "Audio loading" section). The golden arrays were recorded
under torchaudio 2.7 (tools/generate_loader_fixtures.py, tests/fixtures/load_audio_golden.npz)
BEFORE the soundfile-direct rewrite landed, per constitution article 2.

Compares floats in memory (np.array_equal against the .npz payload), never round-trips
through a written WAV -- that would measure libsndfile's container/timestamp handling, not
load_audio()'s own math (dev skill's fixture discipline).
"""
from pathlib import Path

import numpy as np
import pytest

from skey_infer.key_detection import load_audio

FIXTURES_DIR = Path(__file__).parent / "fixtures"
GOLDEN_PATH = FIXTURES_DIR / "load_audio_golden.npz"
TARGET_SR = 22050

_CASES = [
    ("stereo_44100_with_silence.wav", FIXTURES_DIR, "stereo_44100_with_silence"),
    ("mono_22050.wav", FIXTURES_DIR, "mono_22050"),
    ("pure_silence_16000.wav", FIXTURES_DIR, "pure_silence_16000"),
    ("mono_44100_noise.wav", FIXTURES_DIR, "mono_44100_noise"),
    ("nocturne_n02_in_e-flat_major.mp3", FIXTURES_DIR.parent, "nocturne_n02_in_e_flat_major"),
]


@pytest.fixture(scope="module")
def golden():
    if not GOLDEN_PATH.exists():
        pytest.skip(f"Golden fixture not found: {GOLDEN_PATH}")
    return np.load(GOLDEN_PATH)


@pytest.mark.parametrize("filename,base_dir,golden_key", _CASES, ids=[c[2] for c in _CASES])
def test_load_audio_matches_golden_fixture(golden, filename, base_dir, golden_key):
    """Each fixture (resample+downmix, no-resample, pure silence, low-amplitude noise, and
    the real committed test track) must decode bit-identically to the torchaudio-2.7-recorded
    golden array."""
    path = base_dir / filename
    if not path.exists():
        pytest.skip(f"Fixture audio not found: {path}")

    actual = load_audio(str(path), sr=TARGET_SR, mono=True, normalize=True).numpy()
    expected = golden[golden_key]

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert np.array_equal(actual, expected), (
        f"load_audio({filename!r}) diverged from the torchaudio-2.7 golden fixture: "
        f"max abs diff = {np.abs(actual.astype(np.float64) - expected.astype(np.float64)).max():.3e} "
        f"relative to signal scale max|expected| = {np.abs(expected).max():.3e}"
    )


def test_pure_silence_fixture_stays_silent_no_div_by_zero(golden):
    """The degenerate normalize() branch (max_val == 0) must not divide by zero and must not
    fabricate signal out of silence."""
    expected = golden["pure_silence_16000"]
    assert np.abs(expected).max() == 0.0

    actual = load_audio(str(FIXTURES_DIR / "pure_silence_16000.wav"), sr=TARGET_SR, mono=True, normalize=True)
    assert float(actual.abs().max()) == 0.0


def test_non_silence_fixtures_are_non_trivial(golden):
    """Fixture discipline: a fixture that decodes to near-silence would make an 'agreement'
    with the golden array meaningless. Every non-silence fixture must show real signal."""
    for key in ("stereo_44100_with_silence", "mono_22050", "mono_44100_noise", "nocturne_n02_in_e_flat_major"):
        assert np.abs(golden[key]).max() > 1e-3, f"{key} golden fixture is unexpectedly near-silent"
