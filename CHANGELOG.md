# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [Unreleased]

## openmirlab adoption (2026-07-19, branch `chore/openmirlab-adoption`)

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
