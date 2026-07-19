# CLAUDE.md

Guidance for Claude Code (or any agent) working in this repository.

## What this package is

`skey-infer` is an **inference-only** musical key detection package: given
an audio file, it returns the predicted global key (one of 24 major/minor
classes) as a string. It packages the pre-trained ChromaNet checkpoint from
the ICASSP 2025 paper "S-KEY: Self-supervised Learning of Major and Minor
Keys from Audio" (Kong, Meseguer-Brocal, Lostanlen, Lagrange, Hennequin --
Deezer Research; arXiv 2501.12907).

Adopted from [deezer/skey](https://github.com/deezer/skey) on 2026-07-19:
the upstream repo has had zero commits in 13+ months, no releases/tags, no
PyPI package, and one open issue since June 2025 -- a stalled single-author
research release. openmirlab is now the de facto maintainer (constitution
Mission).

There is no training code in this repository (see below), and no
dependency on any training dataset. If you find yourself adding a training
loop, a dataset loader, or an eval/benchmark script here, stop -- that
doesn't belong in this package.

## Training code: removed, not merely excluded

Upstream's `training_utils/` (`skey.py` -- the full `Stone` model
definition, `skey_loss.py` -- training loss functions, `config/skey.gin` --
a gin training config) has been deleted from this repository entirely
(not just excluded from packaging). Verified before deletion: `grep -rn
"training_utils" skey_infer/*.py` returns no matches -- nothing in the
importable `skey_infer` package ever imported it (the dependency ran the
other direction: `training_utils/skey.py` imported *from* `skey.chromanet`
and `skey.hcqt`, never the reverse). Upstream's own README already
documented `training_utils/` as "not used in the skey package for
inference" before this change; this just acts on that fact instead of
leaving dead training code in the shipped install (constitution article 4a:
training code must be absent from the shipped package and core install).
Retraining requires cloning upstream (`deezer/skey`) directly.

No gin/wandb/tensorboard/lightning dependency was ever declared in
`pyproject.toml` -- confirmed by grep before and after this change.

## Package rename: `skey` -> `skey_infer`

This is a fresh openmirlab adoption (unlike lv-chordia, which kept its
pre-`-infer`-convention name by an earlier, separate decision not to churn
an already-shipped package). Following constitution article 1
(`<upstream>-infer` / `<upstream>_infer`), the importable package was
renamed from `skey/` to `skey_infer/` (the same convention madmom-infer and
drum-classifier-infer already use -- neither kept the upstream's bare
import name). All internal imports (`skey.key_detection`, `skey.convnext`)
were updated to `skey_infer.*`; the bundled checkpoint file itself keeps
its original name (`skey_infer/models/skey.pt`) since that's an artifact
name, not the package name.

## Device handling -- the fixed bug

`skey_infer/key_detection.py`'s `detect_key(..., device=...)` used to
silently downgrade an unavailable explicit device to CPU with only a log
warning:

```python
if device != "cpu" and not torch.cuda.is_available() and not torch.backends.mps.is_available():
    logging.warning("CUDA and MPS not available. Falling back to CPU.")
    device = "cpu"
```

This violated constitution article 4b (an explicit device choice is
honored or the call fails loudly, never silently substituted) -- a caller
requesting `device="cuda"` on a CPU-only machine got CPU inference back
with no error, only a log line easy to miss. It now raises `RuntimeError`
instead of downgrading. See the function's own docstring `Raises` section.

`device`'s own default remains the literal string `"cpu"` (not `None`), so
there is no "unset" sentinel distinct from "explicitly cpu" at this layer
-- a caller who never passes `device` gets the same CPU behavior as one who
explicitly wrote `device="cpu"`, and both are equally exempt from the
raise. The explicit-vs-unset distinction (was a caller's request an actual
choice, or Phonon's own default?) is enforced one layer up, in the Phonon
provider wrapper's own `_resolve_device` (`providers/skey-infer/runtime.py`
in the `phonon` repo) -- this function's contract is narrower and simpler:
an explicit non-cpu value that cannot be honored always raises.

Verify with:

```bash
pytest tests/test_detect_key.py -v -k device
```

## Weights: bundled by design (documented size-based exception)

See `README.md`'s own "Model weights" section for the full reasoning --
summary: `skey_infer/models/skey.pt` (~750KB, a single file) is committed
to git and shipped in the wheel/sdist, the smallest bundled-weights
exception in the org (smaller than drum-classifier-infer's ~7.3MB and
lv-chordia's ~28MB, same size-based justification). Do not build a
runtime-download path for this without first updating this note, the
README, and `pyproject.toml`'s packaging config together -- this is a
deliberate call, not a standing TODO.

Code and weights ship under the single MIT `LICENSE` -- no license split
(verified by reading `LICENSE` and upstream's `README.md` directly; neither
states one, unlike madmom's separate BSD-code/CC-BY-NC-SA-weights split).

## Entry points

- CLI: `skey_infer/cli.py` (`skey-infer` console script) -> `detect_key()`
- Python API (one-shot): `skey_infer.detect_key` (re-exported from
  `skey_infer.key_detection`) -- creates a throwaway `KeySession` per call,
  so every call pays a full checkpoint + component load.
- Python API (resident): `skey_infer.KeySession` -- load-once session for
  callers that keep a process resident and detect keys repeatedly (added
  2026-07-19 for the Phonon provider wrapper). `KeySession(device=...).load()`
  loads the checkpoint + components once; `detect(audio_path)` reuses them;
  `release()` drops the references; context-manager protocol supported. The
  session constructor enforces the same fail-loudly device check as
  `detect_key()` (see "Device handling" above). `detect_key()` is now a thin
  wrapper over a throwaway session -- the inference math lives in one place.

`detect_key()` transitively imports: `key_detection.py` (checkpoint
loading, audio loading, orchestration), `chromanet.py` (`ChromaNet`,
`OctavePool`), `hcqt.py` (`VQT`, `CropCQT`), `convnext.py` (`ConvNeXtBlock`,
`TimeDownsamplingBlock`, vendored from Meta FAIR's ConvNeXt).

## Running tests

```bash
pip install -e ".[dev]"    # or: uv sync --extra dev
pytest tests/ -v
```

No network access or GPU is required; the checkpoint
(`skey_infer/models/skey.pt`) and the test audio
(`tests/nocturne_n02_in_e-flat_major.mp3`) are tracked in the repo.

## Linting

`pyproject.toml`'s `[tool.ruff]`/`[tool.ruff.lint]` (line-length 120,
`select = ["T203", "E741", "E742", "E743", "F", "I"]`, `ignore = ["F401"]`)
is upstream's own pre-existing config, carried forward unchanged. There is
no mypy config beyond the `mypy` dev dependency itself (no `[tool.mypy]`
section, no `mypy.ini`/`setup.cfg`) -- match this as-is rather than
inventing strict typing rules upstream never opted into.

## Versioning

The package version is single-sourced from `skey_infer.__version__` in
`skey_infer/__init__.py` (`[tool.hatch.version] path = ...` in
`pyproject.toml` reads it at build time). Don't add a second, hand-edited
version field to `pyproject.toml`.
