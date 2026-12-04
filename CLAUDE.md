# CLAUDE.md

**Distribution:** this GitHub repository is public; `skey-infer` is not on PyPI.
README.md separates Python source installation from browser source-copy installation.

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
warning (this is real pre-fix upstream code, verbatim from before commit
`e81beb5`'s openmirlab adoption -- not a paraphrase):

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

**MPS removed entirely (org decision 2026-09-14, org canon art. 4b).**
Apple MLX/MPS backends are permanently out of scope for this project.
`skey_infer.key_detection._resolve_device` rejects `"mps"`
(and `"mps:N"`) with `ValueError` unconditionally -- it never consults
`torch.backends.mps.is_available()` to decide this, so the rejection is
identical whether or not MPS is actually available on the machine.
Supported device vocabulary is now `"cpu"`, `"cuda"`, `"cuda:N"`, and
`"auto"` (cuda-else-cpu, never mps). This mirrors the sibling `mt3-infer`
repo's `get_device()` contract.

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

## Python weights: bundled by design (documented size-based exception)

See `README.md`'s "Python model weights" section for the full reasoning --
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

## Audio loading -- soundfile directly, torchaudio kept as a floor only

`skey_infer/key_detection.py`'s `load_audio()` used to call
`torchaudio.load(song_path, backend="soundfile")`. On `torchaudio>=2.11`
that call routes through `torchcodec` instead of `libsndfile` and raises
`ImportError: TorchCodec is required for load_with_torchcodec` unless
`torchcodec` is also installed -- this was the reason `pyproject.toml`
capped `torchaudio<2.8`, which in turn blocked this package from joining a
shared venv pinned to a newer torch/torchaudio (phonon-readiness audit,
2026-09-14).

Fixed (2026-09-14, branch `fix/phonon-readiness`) by decoding via
`soundfile.read(song_path, dtype="float32", always_2d=True)` directly, then
`torch.from_numpy(data).t()` to get `[channel, time]`. This reproduces
`torchaudio`'s own `soundfile` backend bit-for-bit for the arguments this
call always used (`normalize=True` forces `dtype="float32"` in
`torchaudio._backend.soundfile_backend.load()` regardless of the source
file's native subtype -- read that module directly before touching this
again, its docstring/mapping tables are the ground truth this port relies
on). `torchaudio` is still imported and still a real dependency --
`torchaudio.transforms.Resample` is unchanged and untouched by the
backend-dispatch break -- so `pyproject.toml` now declares `torchaudio` as
a **floor only** (`torchaudio>=2.7.0`, no upper bound).

**Proof, not assumption**: `tools/generate_loader_fixtures.py` records
golden `load_audio()` output arrays under the pre-migration code running on
`torch==2.7.1`/`torchaudio==2.7.1` (synthetic fixtures under
`tests/fixtures/` -- resample+downmix, no-resample, pure silence, low-
amplitude noise -- plus the real committed `nocturne_*.mp3` test track).
`tests/test_loader_parity.py` asserts the new `soundfile`-direct
`load_audio()` reproduces every one of those arrays via `np.array_equal`
(bit-identical, not tolerance-close) -- verified passing both under this
repo's normal `torch==2.7.1` dev env AND in a fresh env resolving
`torch==2.13.0`/`torchaudio==2.11.0` (the newest `torchaudio` published on
PyPI as of this fix -- `torchaudio` itself has not published a `2.13.0`
build; see the fresh-env verification commands below). The regression test
was validated by temporarily reintroducing a loader bug (dropping the
`.t()` transpose) and confirming `test_loader_parity.py` fails loudly
before being reverted.

Verify with:

```bash
uv run --with torch==2.13.0 --with torchaudio==2.11.0 \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match \
    pytest tests/ -v
```

(A plain `pytest tests/` against this repo's own `uv.lock` continues to
exercise `torch==2.7.1`/`torchaudio==2.7.1`, the original pins -- both are
green.)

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

The package version is single-sourced from `skey_infer/__about__.py`;
`skey_infer.__version__` re-exports it (`[tool.hatch.version] path = ...` in
`pyproject.toml` reads it at build time). Don't add a second, hand-edited
version field to `pyproject.toml`.

## Distribution gate (2026-10-02)

The sdist must retain every runtime Python module and `config/checkpoints.toml`.
Use `uv build` (sdist first, then wheel from that sdist), install its wheel in an
isolated environment, and run `python -I tools/verify_distribution.py` before
`python -I -m pytest tests -q -ra --import-mode=importlib`. The smoke tool rejects an
editable checkout import, verifies the installed version/resources, and touches
the public session without downloading weights. CI selects each declared Python
version explicitly and runs the full offline suite against the installed wheel.

Numerical implementations are unchanged by the distribution repair. The existing
model-output verification scope above still applies; a successful build does not
stand in for upstream numerical parity. Runtime version and Hatch version now
share `__about__.py`.

## ONNX export acceptance

For ONNX work, follow README's "Verified ONNX export" contract and run
`tests/test_onnx_export.py` with the optional ONNX tools installed. Acceptance
uses the existing 10s/30s music excerpts and the unchanged `1e-4`/equal-key gate.
Retain generated pure chords as actual refusal tests; additional user inputs
add gates. Keep the fresh reference unpatched and all rewrites local to the
export copy. Source-only fixture availability is mandatory; the wheel and sdist exclude
the exporter and music. Record the VQT pure-tone limitation and fixture/decoder provenance in
export receipts and publication cards. Numerical CPU-kernel emulation is not
part of this exporter.

## JavaScript source entry

For JS changes, read `js/README.md` for installation, contract, lifecycle and
artifact pins; keep it and `js/index.d.ts` aligned with `js/index.js`. Use native
ESM, caller-owned ORT and canonical mono PCM; preserve Python packaging and
runtime independence. Run `node --test js/tests/*.test.js`. Before claiming browser
parity, run the real entry on 10s/30s music against fresh unpatched Python
references from `tools/js_reference_fixtures.py`; keep generated PCM outside Git.
Retain the pure-tone limitation and mandatory pre-session SHA256 verification.

The Python bundled-weight exception does not describe browser acquisition:
JS downloads the pinned HF ONNX graph. Keep Python/JS installation, lifecycle
and acquisition paths separate in current reader documentation.
