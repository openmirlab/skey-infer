# skey-infer

**S-KEY: Self-supervised Learning of Major and Minor Keys from Audio**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7+-ee4c2c.svg)](https://pytorch.org/)

Musical key detection (24-class major/minor) from audio, using a
self-supervised ChromaNet trained without key labels.

---

## Why this exists

`skey-infer` reprovides [Deezer Research's S-KEY](https://github.com/deezer/skey),
the reference implementation for the ICASSP 2025 paper
"[S-KEY: Self-supervised Learning of Major and Minor Keys from Audio](https://arxiv.org/abs/2501.12907)"
by Yuexuan Kong et al. It is a research implementation; this repository
maintains its inference-only installation, device behavior and verification.

This package reprovides that research as a pip/uv-installable,
inference-only package: a stripped training surface (no dataloader, no loss
functions, no gin config in the shipped install), a fixed device-selection
bug (see below), and org-standard naming/packaging. The model architecture
and pre-trained weights are otherwise unchanged from the original release.

### The device-selection bug this repo fixes

Upstream's `detect_key(..., device="cuda")` on a machine without CUDA logged
a warning and silently ran on CPU instead -- a caller who explicitly asked
for GPU inference had no way to know it never happened.
`skey_infer.key_detection.detect_key` now raises `RuntimeError` instead: an
explicit device request that cannot be honored fails loudly, never silently
substitutes `cpu`. Passing `device="cpu"` (the function's own default) is
unaffected.

Supported devices are `"cpu"`, `"cuda"`, `"cuda:N"`, and `"auto"` (picks
CUDA if available, else CPU). `"mps"` is not supported: Apple MLX/MPS
backends are permanently out of scope for this project (org decision
2026-09-14, org canon art. 4b) and `device="mps"` raises `ValueError`.

---

## Acknowledgments

S-KEY is the work of Deezer Research:

- **Yuexuan Kong** -- lead author
- **Gabriel Meseguer-Brocal**, **Vincent Lostanlen**, **Mathieu Lagrange**,
  **Romain Hennequin** -- co-authors
- **Source repository**: [deezer/skey](https://github.com/deezer/skey) --
  the original research code this package reprovides
- **Paper**: [S-KEY: Self-supervised Learning of Major and Minor Keys from Audio](https://arxiv.org/abs/2501.12907),
  accepted at [ICASSP 2025](https://ieeexplore.ieee.org/xpl/conhome/10887540/proceeding)

## Citation

If you use this package in your research, please cite the original paper
(bibtex copied verbatim from the [upstream repository](https://github.com/deezer/skey)):

```bibtex
@INPROCEEDINGS{kongskey2025,
  author={Kong, Yuexuan and Meseguer-Brocal, Gabriel and Lostanlen, Vincent and Lagrange, Mathieu and Hennequin, Romain},
  booktitle={ICASSP 2025 - 2025 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  title={S-KEY: Self-supervised Learning of Major and Minor Keys from Audio},
  year={2025},
  pages={1-5},
  doi={10.1109/ICASSP49660.2025.10890222}}
```

---

## Features

- End-to-end musical key detection from raw audio (24 classes: 12 major + 12 minor)
- Self-supervised ChromaNet architecture (harmonic VQT front-end, ConvNeXt blocks) --
  trained without key labels, a different paradigm from supervised key-CNN approaches
- CLI and one-shot or reusable-session Python APIs
- Source-installed browser JS with a full audio-to-probabilities ONNX graph,
  SHA256-verified Hugging Face downloads and no wrapper npm package
- Reads any format `soundfile`/`libsndfile` supports (`.wav`, `.mp3`, ...)
- CPU and CUDA support (`"cpu"`, `"cuda"`, `"cuda:N"`, `"auto"`); MPS is not supported (org canon art. 4b)

---

## Scope

**In scope**: inference (forward pass) only, through Python/CLI or the separate
[browser JavaScript entry](#javascript-browser-entry-source-install). The Python package ships the
pre-trained ChromaNet checkpoint and the code path needed to run key
detection on audio (`skey_infer.key_detection.detect_key` / the
`skey-infer` CLI).

**Out of scope, forever**: model training and evaluation/benchmarking code.
Upstream's `training_utils/` (full `Stone` model definition, the training
loss functions, and a gin training config) is not part of this package --
`skey_infer/*.py` never imports it. Retraining requires cloning upstream
directly and plugging in your own dataloader and training loop.

### Python model weights: bundled by design (documented size-based exception)

The Python package does **not** download its weights at runtime. The pre-trained
checkpoint (`skey_infer/models/skey.pt`, a single ~750KB file) is committed
directly to this git repository and shipped inside the built wheel/sdist, so
inference runs fully offline after installation from this repository,
with no first-run download step. The browser JS entry instead downloads the
separately published [ONNX graph](https://huggingface.co/openmirlab/skey-onnx) on
first analysis and verifies its pinned SHA256; installing Python is not part of
that browser path.

This is a deliberate, documented exception to the org's default weights
contract (constitution article 4: weights are normally downloaded at
runtime, never committed to git). The exception is size-based, the same
justification as lv-chordia's bundled 28MB ensemble and
drum-classifier-infer's bundled ~7.3MB checkpoint -- at well under 1MB,
this is the smallest bundled-weights case in the org, and a runtime
download/cache/sha256-verify pipeline would buy essentially nothing over
shipping the bytes directly.

The code (`skey_infer/`) and the bundled checkpoint (`skey_infer/models/skey.pt`)
ship under the same single MIT `LICENSE` -- there is no separate,
more-restrictive weights license the way madmom's CC-BY-NC-SA-4.0 weights
differ from its BSD-2-Clause code; verified by reading the upstream
`LICENSE` and `README.md` directly (neither states a split).

### Audio loading: `soundfile` directly, `torchaudio` as a floor only

Audio decoding goes through `soundfile` (libsndfile) directly, not through
`torchaudio.load()`. This means `skey-infer` declares `torch`/`torchaudio`
as **floors, not ceilings**, without an upper version cap. Compatibility
with a particular later build still requires testing. `torchaudio` is used only for
`torchaudio.transforms.Resample`, a pure-tensor op unrelated to file
decoding.

This was a real fix, not a preference: `torchaudio.load(path,
backend="soundfile")` -- what this package used to call -- silently
changes behavior on `torchaudio>=2.11`, routing through `torchcodec`
instead of `libsndfile` and raising `ImportError: TorchCodec is required
for load_with_torchcodec` unless `torchcodec` is also installed. Loading
via `soundfile` directly removes that dependency on `torchaudio`'s internal
backend dispatch entirely. The new decode path is verified bit-identical
to the old `torchaudio.load(backend="soundfile")` output via golden
fixtures recorded before the change (`tests/test_loader_parity.py`,
`tools/generate_loader_fixtures.py`), and the full suite passes against
both `torch==2.7.1`/`torchaudio==2.7.1` (this package's original pins) and
`torch==2.13.0`/`torchaudio==2.11.0` (the newest `torchaudio` published on
PyPI at time of writing).

---

## Install

`skey-infer` is public on GitHub and is not published on PyPI. For Python,
install from a clone; browser users follow the separate [JS installation](js/README.md#install-from-source):

```bash
git clone https://github.com/openmirlab/skey-infer.git
cd skey-infer
python -m pip install .
```

## Quick Start

```python
from skey_infer import detect_key

keys = detect_key(audio_path="path/to/song.mp3", device="cpu")
print(keys)
# ['F Major']
```

```bash
skey-infer path/to/song.mp3 --device cpu
```

---

## Usage

### Python API

```python
from skey_infer import detect_key

# Single file -- returns a one-element list
detect_key(audio_path="song.wav", device="cpu")

# Multiple discovered files -- returns a list and writes prediction/predictions.csv.
# cli=True suppresses the returned list, not the CSV write.
detect_key(audio_path="path/to/songs/", extension="mp3", device="cpu")

# Explicit checkpoint override
detect_key(audio_path="song.wav", ckpt_path="path/to/custom.pt", device="cpu")
```

**Parameters**:

- `audio_path` (str): path to an audio file or a directory of audio files
- `extension` (str, optional): file extension to glob for when `audio_path`
  is a directory (default: `"wav"`)
- `device` (str, optional): `"cpu"` (default), `"cuda"`, `"cuda:N"`, or
  `"auto"`. An explicit `"cuda"`/`"cuda:N"` request on a machine where CUDA
  is unavailable raises `RuntimeError` -- it never silently falls back to
  CPU. `"mps"` is not supported and raises `ValueError` (org canon art. 4b);
  it is rejected unconditionally, whether or not MPS is actually available.
- `ckpt_path` (str | Path, optional): path to a `.pt` checkpoint. Defaults
  to the bundled `skey_infer/models/skey.pt`.
- `cli` (bool, optional): if `True`, suppresses the returned list. Console
  output and the multiple-file CSV write still occur in either mode.

### Reuse the Python model

`detect_key()` creates a throwaway session per call. For repeated file analysis,
load once and reuse the session:

```python
from skey_infer import KeySession

with KeySession(device="cpu") as session:
    first = session.detect("song.wav")
    second = session.detect("another.wav")
```

`detect()` returns one native key label (or the native `"error"` sentinel if
inference fails). `release()` drops resident components;
`load()` can reload them. `close()` (also called on context exit) is terminal.

### Command Line Interface

```bash
skey-infer path/to/audio.wav --device cpu
skey-infer path/to/audio/dir --ext mp3 --checkpoint path/to/model.pt --device cuda
```

Prints the predicted key when exactly one file is found. For multiple files,
writes `prediction/predictions.csv` under the supplied directory. No matching
files raises `FileNotFoundError`.

### Key label format

Labels come from the model's own 24-class vocabulary and are returned
verbatim -- note upstream's `key_map` is inconsistently cased between the
two modes (major labels are `"<Note> Major"`, capitalized; minor labels are
`"<Note> minor"`, lowercase; e.g. `"F Major"`, `"C# minor"`, `"Bb Major"`).
Note names use sharps except for `"Bb"`. See
`skey_infer/key_detection.py`'s `key_map` for the full 24-entry list. The browser
entry preserves that native `key` label and additionally returns sharp-spelled
`tonic` (Bb becomes A#) and lowercase `mode` for structured consumers.

---

## JavaScript browser entry (source install)

Use [`js/README.md`](js/README.md) for the no-build, native ESM installation and
relative-import example. Copy `js/` into your application and supply its
`onnxruntime-web` namespace; no wrapper npm package or Python runtime is required.
The first analysis verifies a commit-pinned Hugging Face graph's SHA256 before
loading it. The host supplies mono float32 PCM at 22050 Hz; VQT stays inside the
graph. The entry exposes key probabilities, native key index/label, sharp tonic,
mode and winning probability. It reuses a session and supports explicit disposal.

---

## Development

```bash
git clone https://github.com/openmirlab/skey-infer.git
cd skey-infer
pip install -e ".[dev]"
```

### Running tests

```bash
pytest tests/ -v
```

The suite covers audio loading, checkpoint loading, key inference against a
known-key fixture (`tests/nocturne_n02_in_e-flat_major.mp3`, expected
`"D# Major"`), CLI output, and the explicit-unavailable-device error path.
No network access is required; the checkpoint and test audio are tracked
in the repo.

---


### Verified ONNX export (source tool)

From a complete source checkout, install the optional tool
extras and export the full audio-to-key graph:

```bash
uv run --extra onnx python tools/export_onnx.py /tmp/skey.onnx > /tmp/skey-verification.json
uv run --extra onnx --extra dev pytest tests/test_onnx_export.py -q
# Additional inputs add verification gates; they never replace the baselines:
uv run --extra onnx python tools/export_onnx.py /tmp/skey.onnx path/to/music.wav
```

Input `audio` is mono float32 `[1, samples]` at 22050 Hz with dynamic length;
output `probs` is float32 `[1, 24]` softmax in `key_map` order. Export uses
opset 17 and the legacy exporter (`dynamo=False`). Only the export copy rewrites
14 non-affine layer norms and replaces the post-octave adaptive pool with a time
mean; the reference loads fresh, unpatched components.

Acceptance requires equal argmax and maximum absolute probability difference
at most `1e-4` on the first 10 and 30 seconds of the existing tracked Nocturne
fixture, decoded through `load_audio()`. Every additional supplied file must
also pass. The output is staged and replaced only after all comparisons pass;
failure preserves an existing destination. JSON stdout records source/checkpoint
identity, decoder/tool versions, fixture source and decoded sample hashes,
comparisons and the accepted artifact hash.

This is **music-fixture acceptance, not universal numerical equivalence**.
Pure-tone chords expose VQT lowpass floating-point accumulation differences
between PyTorch and ONNX Runtime; retained generated 4/8/13-second chords exceed
the same `1e-4` gate and are tested as real refusal cases. The exporter does not
change frontend arithmetic, relax the gate, or skip a failing additional input.

The exporter and its required MP3 are source-checkout-only, excluded from wheel/sdist and from
the published ONNX artifact. It was introduced by upstream commit
`214758b9178f26abe7c5212d3122f8412d8cd2e3`; upstream provides no recording-specific
rights/performer attribution. Existing test use does not establish a new audio
redistribution license. The exporter verifies its pinned source hash and refuses
to run when the baseline is unavailable. `onnx`/`onnxruntime` remain optional
tool dependencies, outside the runtime install.

### Built-distribution verification

CI tests every declared Python version using an installed wheel built from the
sdist. It checks the public API and runtime checkpoint configuration outside an
editable checkout before running the full offline suite. The package version
is single-sourced in `skey_infer/__about__.py`.

```bash
uv build
# Run in a clean environment with the runtime dependencies available:
python -m pip install dist/*.whl
python -I tools/verify_distribution.py
```

The distribution smoke check rejects imports resolved from this source checkout.

## License

**MIT License** -- Copyright (c) 2019-present, Deezer SA (original research
and code); openmirlab maintains this repackaging under the same license.
See [LICENSE](LICENSE) for full details.

---

## Support

- **Issues**: report bugs against this package at
  [openmirlab/skey-infer](https://github.com/openmirlab/skey-infer/issues)
- **Upstream**: for questions about the S-KEY model or research itself, see
  [deezer/skey](https://github.com/deezer/skey)
