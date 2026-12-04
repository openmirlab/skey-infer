# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [Unreleased]

- Clarify Python/browser installation, model acquisition, lifecycle and tested source pins in the current README guides.

- Add a source-installed native ESM S-KEY browser entry with caller-owned ONNX
  Runtime, SHA256-verified pinned graph loading, lifecycle guards, TypeScript
  declarations and offline JavaScript tests. No wrapper npm publication required.

- Add a staged, verified full-pipeline ONNX export tool and optional tool extras.
  Compare fresh unpatched PyTorch on retained 10s/30s music excerpts with the
  unchanged `1e-4` probability/equal-key gate; preserve failing pure-tone chords
  as real refusal regressions. Record provenance and the VQT numerical limit.


- Correct README installation guidance for the current Git-only distribution of `skey-infer`.
- Fix wheel-from-sdist packaging so all runtime modules and checkpoint metadata
  are installed. Add installed-wheel API/resource checks and CI for every
  declared Python version; single-source the unchanged version in `__about__.py`.

- **Removed** (breaking): MPS device support (org decision 2026-09-14, org
  canon art. 4b). Apple MLX/MPS backends are permanently out of scope for
  this project. `device="mps"` (and `"mps:N"`) now raises `ValueError`
  unconditionally instead of being resolved or validated against actual
  MPS availability; `"auto"` never selects `mps`. Supported device
  vocabulary is now `"cpu"`, `"cuda"`, `"cuda:N"`, and `"auto"`. Mirrors
  the sibling `mt3-infer` repo's device contract. No released version of
  `skey-infer` has ever shipped to PyPI, so this cannot break a published
  consumer of this package by version pin; it can still break any
  in-tree/vendored caller that explicitly passed `device="mps"`.
- **Fixed**: `load_audio()` now decodes via `soundfile` directly instead of
  `torchaudio.load(path, backend="soundfile")`, which silently breaks on
  `torchaudio>=2.11` (routes through `torchcodec`, raising `ImportError:
  TorchCodec is required for load_with_torchcodec`). `torchaudio` is now
  declared as a floor only (`torchaudio>=2.7.0`, ceiling removed) -- it is
  still used for `torchaudio.transforms.Resample`, unaffected by the
  backend-dispatch break. Verified bit-identical to the pre-fix output via
  golden fixtures (`tests/test_loader_parity.py`,
  `tools/generate_loader_fixtures.py`) and the full suite passing under
  both `torch==2.7.1`/`torchaudio==2.7.1` (original pins) and
  `torch==2.13.0`/`torchaudio==2.11.0` (newest `torchaudio` on PyPI).
  Downstream consumers (e.g. the phonon `skey-infer` provider) pinned to
  `torchaudio<2.8` solely because of this bug can drop that pin.
- Strengthened test coverage flagged thin by the phonon-readiness audit:
  checkpoint-config parsing/malformed-TOML errors, device-resolution edge
  cases (`auto`/`cuda:N`/invalid strings), and loader parity
  (`tests/test_config_and_device.py`, `tests/test_loader_parity.py`).
- Added strict device resolution and terminal `KeySession` lifecycle status;
  bundled checkpoint metadata now resolves through package TOML.

## Load-once session API (2026-07-19, branch `chore/openmirlab-adoption`)

### Added
- `KeySession`: a load-once inference session for callers that keep a
  process resident and detect keys repeatedly (the Phonon provider wrapper
  is the motivating consumer). `KeySession(device=..., ckpt_path=...).load()`
  loads the checkpoint and model components exactly once for the given
  device; `detect(audio_path)` runs inference on the preloaded components;
  `release()` drops the model references (reloadable via `load()`);
  context-manager protocol supported. The constructor enforces the same
  fail-loudly device-availability check as `detect_key()` (constitution
  article 4b). Exported from the package root (`skey_infer.KeySession`).

### Changed
- `detect_key()` is now a thin wrapper that creates a throwaway `KeySession`
  per call -- behavior, call order (device check -> checkpoint load ->
  component load), results, and the CLI are all unchanged; the inference
  math now lives in one place instead of two. Verified by the existing
  suite plus new tests asserting session-vs-one-shot result identity and
  that `detect()` never reloads the checkpoint (15 tests total, all green).

Forked from [deezer/skey](https://github.com/deezer/skey) (zero commits in
13+ months, no releases, not on PyPI, one unanswered issue since June 2025)
and brought up to openmirlab constitution standards.

### Fixed
- **Device-selection bug**: `detect_key(..., device="cuda"/"mps")` on a
  machine without that backend used to log a warning and silently run on
  CPU instead. It now raises `RuntimeError` -- an explicit device request
  that cannot be honored fails loudly (constitution article 4b).

### Removed
- `training_utils/` (the full `Stone` training model, loss functions, and
  gin training config) deleted entirely. Verified nothing in the shipped
  `skey_infer` package imported it before removal
  (`grep -rn training_utils skey_infer/*.py` -> no matches; the import
  direction ran the other way).
- `poetry.lock` (no longer applicable -- see Packaging below).

### Changed
- **Renamed** the importable package `skey` -> `skey_infer` (org convention,
  constitution article 1: `<upstream>-infer` / `<upstream>_infer`); PyPI/repo
  name is `skey-infer`. All internal imports updated.
- **Packaging**: switched from Poetry to hatchling
  (`[build-system] requires = ["hatchling"]`), matching org convention.
  Dependency pins converted from Poetry's caret/tilde ranges to explicit
  floors (`torch>=2.7.0`, `numpy>=2.2.0` -- chosen to stay under the
  numpy/Python-floor trap for this repo's `>=3.10` floor, `nnAudio>=0.3.3`,
  etc.), each with an inline justification comment.
  `Dockerfile` updated from a Poetry-based install to a plain `pip install`.
- **Docs**: `README.md` restructured to the org's mandated shape
  (Why-this-exists / Acknowledgments / Citation first, then
  Features/Scope/Install/...); this `CLAUDE.md` added.

### Notes
- Weights (`skey_infer/models/skey.pt`, ~750KB) remain bundled in git and
  the built wheel/sdist -- a documented size-based exception to the org's
  default runtime-download contract (constitution article 4), the same
  precedent as lv-chordia (28MB) and drum-classifier-infer (7.3MB), just
  smaller than either.
- Not yet pushed to `github.com/openmirlab/skey-infer` or published to
  PyPI -- this adoption is local-only pending explicit human sign-off to
  publish (constitution article 8: outward-facing actions require it).
