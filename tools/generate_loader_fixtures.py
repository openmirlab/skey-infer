"""Generates deterministic synthetic WAV fixtures and golden load_audio() outputs.

Run under the CURRENT (pre-migration) torchaudio 2.7 environment, BEFORE touching
skey_infer/key_detection.py's load_audio(), per constitution article 2: golden fixtures
must be recorded from the original implementation before the dependency swap. The
synthetic WAVs are committed to tests/fixtures/ (deterministic, regenerate-on-demand);
the recorded arrays are committed as tests/fixtures/load_audio_golden.npz (in-memory
float32 arrays, not written-and-reread WAVs -- comparing written WAV bytes would measure
libsndfile's container/timestamp behavior, not load_audio()'s own math).

Regenerate with:
    .venv/bin/python tools/generate_loader_fixtures.py
(only meaningful in an environment where skey_infer.key_detection.load_audio() still
goes through torchaudio.load(backend="soundfile") -- i.e. before the soundfile-direct
migration lands. After migration this script is historical documentation of how the
golden fixture was produced, not something to re-run against the new code.)
"""
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

FIXTURES_DIR = Path(__file__).parent.parent / "tests" / "fixtures"
FIXTURES_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SR = 22050  # matches the bundled checkpoint's ckpt["audio"]["sr"]


def _write(name, data, sr, subtype=None):
    path = FIXTURES_DIR / name
    sf.write(str(path), data, sr, subtype=subtype)
    return path


def make_synthetic_wavs():
    rng = np.random.default_rng(20260914)

    # 1) Stereo, 44100 Hz (needs resample + mono downmix): 3s two-tone signal + 1s
    #    genuine trailing silence (every real track's final chunk is padded -- fixture
    #    discipline requires exercising this).
    sr = 44100
    t = np.arange(int(3.0 * sr)) / sr
    left = 0.6 * np.sin(2 * np.pi * 220.0 * t)
    right = 0.6 * np.sin(2 * np.pi * 330.0 * t)
    silence = np.zeros(int(1.0 * sr))
    stereo = np.stack([np.concatenate([left, silence]), np.concatenate([right, silence])], axis=1).astype(np.float32)
    _write("stereo_44100_with_silence.wav", stereo, sr)

    # 2) Mono, already at the target sr (22050 Hz) -- exercises the no-resample branch.
    #    Silence at the start, tone in the middle, silence at the end.
    sr2 = TARGET_SR
    lead_silence = np.zeros(int(0.5 * sr2))
    t2 = np.arange(int(2.0 * sr2)) / sr2
    tone = 0.4 * np.sin(2 * np.pi * 440.0 * t2)
    trail_silence = np.zeros(int(0.5 * sr2))
    mono = np.concatenate([lead_silence, tone, trail_silence]).astype(np.float32)
    _write("mono_22050.wav", mono, sr2)

    # 3) Pure silence, mono, 16000 Hz -- degenerate normalize() branch (max_val == 0,
    #    must not divide by zero).
    sr3 = 16000
    pure_silence = np.zeros(int(1.0 * sr3), dtype=np.float32)
    _write("pure_silence_16000.wav", pure_silence, sr3)

    # 4) Mono, 44100 Hz, low-amplitude noise -- exercises normalize() scaling up a
    #    genuinely non-trivial (not near-zero) but sub-unity signal.
    sr4 = 44100
    noise = (rng.standard_normal(int(1.5 * sr4)) * 0.05).astype(np.float32)
    _write("mono_44100_noise.wav", noise, sr4)


def record_golden():
    from skey_infer.key_detection import load_audio  # current, pre-migration implementation

    print(f"torch={torch.__version__} torchaudio={torchaudio.__version__}")

    cases = [
        ("stereo_44100_with_silence.wav", FIXTURES_DIR),
        ("mono_22050.wav", FIXTURES_DIR),
        ("pure_silence_16000.wav", FIXTURES_DIR),
        ("mono_44100_noise.wav", FIXTURES_DIR),
        ("nocturne_n02_in_e-flat_major.mp3", FIXTURES_DIR.parent),  # real, committed test audio (MP3, decoded via soundfile/libsndfile)
    ]

    golden = {"_torch_version": torch.__version__, "_torchaudio_version": torchaudio.__version__}
    for name, base_dir in cases:
        path = base_dir / name
        waveform = load_audio(str(path), sr=TARGET_SR, mono=True, normalize=True)
        key = name.rsplit(".", 1)[0].replace("-", "_")
        golden[key] = waveform.numpy()
        print(f"{name}: shape={tuple(waveform.shape)} dtype={waveform.dtype} "
              f"max_abs={waveform.abs().max().item():.6g}")

    np.savez(FIXTURES_DIR / "load_audio_golden.npz", **golden)
    print(f"Wrote {FIXTURES_DIR / 'load_audio_golden.npz'}")


if __name__ == "__main__":
    make_synthetic_wavs()
    record_golden()
