# S-KEY JavaScript entry

Native ESM source for the verified S-KEY ONNX graph. There is no npm package to
publish or install for this wrapper, and no build step or Python runtime.
The host application provides `onnxruntime-web`; tested runtime version is 1.23.2.

## Install from source

Clone this repository and copy **the whole `js/` directory** into your app, for
example `vendor/skey/`. Keep this repository's MIT `LICENSE` alongside the copied
source. Pin the source checkout to the commit you review (`git rev-parse HEAD`)
and record it in your dependency provenance; do not track a moving branch in a
production installation. `js/package.json` is private ESM configuration, not an
npm registry dependency.

```bash
git clone https://github.com/openmirlab/skey-infer.git
# In your application (or use its already installed compatible ORT version):
npm install onnxruntime-web@1.23.2
mkdir -p vendor/skey
cp -R skey-infer/js/. vendor/skey/
cp skey-infer/LICENSE vendor/skey/LICENSE
```

In a browser application with an ESM bundler:

```js
import * as ort from 'onnxruntime-web';
import { createSKey, MODEL } from './vendor/skey/index.js';

// Configure ORT's WASM asset paths once in your app, before any session loads.
// Serve matching 1.23.2 WASM assets as instructed by onnxruntime-web.
const skey = createSKey({ ort });

// Host decodes audio, downmixes and resamples. This is already mono 22050 Hz.
const audio = new Float32Array(22050 * 10);
const result = await skey.analyze(audio);
console.log(result.key, result.tonic, result.mode, result.confidence, MODEL.revision);
await skey.dispose();
```

The zero-filled example only demonstrates calling the API. Pass real decoded
music for useful key estimation. The host owns decoding, downmixing, resampling
and any amplitude policy; this wrapper never changes the samples. The VQT
frontend is inside the ONNX graph. No Python API is involved in browser execution.

Use HTTPS or localhost for Web Crypto SHA256, and allow network access to Hugging
Face and its redirected CDN. ORT's JavaScript and WASM assets must have matching
versions. Default execution provider is `wasm`; the host owns ORT worker/thread
and asset configuration. A plain browser page can import this relative entry too,
but must separately load a browser-compatible ORT ESM build and its WASM assets.
The wrapper has no bare imports and no runtime dependencies of its own.

## Stable contract

- `analyze(Float32Array, { signal?, onProgress? })`: nonempty, finite mono PCM at
  **22050 Hz**; graph input `audio`, float32 `[1, samples]` with dynamic length.
- Result: copied `probs` float32 `[24]`, `keyIndex` in native model order, `key`
  preserving native labels (`Bb Major`, `B minor`), sharp `tonic` (`A#`),
  `mode: 'major' | 'minor'`, and winning probability `confidence`. Confidence is
  not a calibrated certainty estimate. Tied argmax selects the first index.
- Native key order: A, Bb, B, C, C#, D, D#, E, F, F#, G, G# major; then
  B, C, C#, D, D#, E, F, F#, G, G#, A, Bb minor.
- `MODEL` exports the pinned URL, revision, SHA256 and graph contract. The first
  analysis downloads and verifies the complete file before creating a session;
  later calls reuse the session. Failed loads can be retried.
- To host a mirror, pass **both** `modelUrl` and `modelSha256`. SHA256 verification
  cannot be disabled. The replacement graph must preserve `audio -> probs` and
  its complete numerical contract; this is the caller's responsibility.
- `dispose()` releases the session; a later analysis downloads and loads again.
  Overlapping analyses or disposal reject as busy. Serialize calls in your app.
  An abort cancels fetch; an already running ORT inference completes internally
  before the aborted call rejects. Input/output tensors are disposed on success
  and failure. Progress callbacks receive `{ stage: 'model' | 'inference',
  fraction: 0 | 1 }`, indicating stage boundaries, not download byte progress.

The pinned graph is revision `399b821bea196e8ec7b67e66604845a02cd209df`,
`skey.onnx` (328,055 bytes), SHA256
`3255ada85908d37cc7ba2820e03637cab66558e5748f17542cefb7c9074fea88`.
Its music-fixture acceptance gate is identical key and maximum probability
error ≤ `1e-4` against fresh unpatched PyTorch. Pure synthetic chords are a
known VQT numerical limitation and exceed that gate. This runtime does **not**
detect or reject tones automatically. See the root README and the
[model card](https://huggingface.co/openmirlab/skey-onnx) for provenance and limits.

## Verification

```bash
node --test js/tests/*.test.js
```

The offline tests exercise the actual entry with a fake ORT/fetch, including hash
refusal, retries, session lifetime, cancellation, all 24 key labels and invalid
inputs/outputs. They do not establish browser numerical parity. For that, use real
music PCM generated from `tools/js_reference_fixtures.py` and compare against its
fresh unpatched PyTorch references in a real browser; keep generated PCM outside
Git because the fixture recording has no established redistribution license.

```bash
uv run --project . python tools/js_reference_fixtures.py /tmp/skey-fixtures.json
```

On 2026-12-04, an independent Chromium 150 consumer with ORT-web 1.23.2 WASM
compared the complete entry on 10/30-second music. Maximum probability errors
were `2.086162567138672e-6` / `1.1622905731201172e-5`, with identical key index 6,
below the unchanged `1e-4` gate. Both excerpts come from one piano recording;
these results do not establish corpus-wide equivalence.
