# S-KEY JavaScript entry

Native ESM source for the verified S-KEY ONNX graph. There is no wrapper npm
package, build step or Python runtime. The host supplies ONNX Runtime and decoded,
finite mono PCM at 22050 Hz; the graph includes the VQT frontend.

## Install from source

Run these commands in your browser application's root (Bash syntax). The source
pin contains the verified runtime; later documentation-only commits need not
change your runtime pin. Copy only runtime files/types and retain the MIT license.

```bash
git clone https://github.com/openmirlab/skey-infer.git
git -C skey-infer checkout 06f778ed63d2fa24b972bdd1e1b50d756519dfc8
mkdir -p public/vendor/skey
cp skey-infer/js/index.js skey-infer/js/index.d.ts skey-infer/LICENSE public/vendor/skey/
npm install onnxruntime-web@1.23.2
mkdir -p public/vendor/ort
cp node_modules/onnxruntime-web/dist/ort.wasm.min.mjs public/vendor/ort/
cp node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.{mjs,wasm} public/vendor/ort/
```

The static example serves `public/` as the site root over HTTPS or localhost.
Keep ORT's JS and WASM assets at the same version and serve `.wasm` as
`application/wasm`. For a bundler, vendor these same runtime files under its
source directory and import `onnxruntime-web/wasm`; the host still serves that
version's WASM assets. The wrapper has relative imports and no runtime dependency
of its own. `js/package.json` in the source checkout is private ESM test
configuration, not a published package.

## Use

Save this as a browser ES module in the served site, then call `analyzeTrack`
with decoded music. Decoding, downmixing, resampling and amplitude policy belong
to the host; the wrapper never changes samples. No Python API runs in the browser.

```js
import * as ort from '/vendor/ort/ort.wasm.min.mjs';
import { createSKey, MODEL } from '/vendor/skey/index.js';

ort.env.wasm.wasmPaths = '/vendor/ort/';
ort.env.wasm.numThreads = 1;
const skey = createSKey({ ort });

export async function analyzeTrack(pcm22050, signal) {
  const result = await skey.analyze(pcm22050, { signal });
  console.log(result.key, result.tonic, result.mode, result.confidence);
  return result;
}

// Call only when idle; a later analysis downloads and loads again.
export async function disposeTracker() { await skey.dispose(); }
console.log(MODEL.revision, MODEL.sha256);
```

Allow network access to Hugging Face and its redirected CDN. Web Crypto SHA256
requires HTTPS or localhost. The default execution provider is `wasm`; the host
owns asset paths, workers and thread configuration. Source installation copies no
ONNX file: first analysis fetches and verifies the graph, subsequent calls reuse
its session. Python's bundled-checkpoint/offline policy is a separate path.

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

Run from the repository root, not `js/`:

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
