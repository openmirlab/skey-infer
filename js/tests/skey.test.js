import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { createSKey, MODEL } from '../index.js';

const bytes = new Uint8Array([1, 2, 3]);
const sha256 = createHash('sha256').update(bytes).digest('hex');
const pcm = new Float32Array(2205);
function fixture(options = {}) {
  const state = { fetches: 0, creates: 0, runs: 0, released: 0, disposed: 0 };
  class Tensor {
    constructor(type, data, dims) { Object.assign(this, { type, data, dims }); }
    dispose() { state.disposed++; }
  }
  const session = {
    inputNames: ['audio'], outputNames: ['probs'],
    async run(feeds) {
      state.runs++;
      assert.deepEqual(feeds.audio.dims, [1, pcm.length]);
      await options.run?.();
      const probs = new Float32Array(24);
      probs[options.keyIndex ?? 0] = 1;
      const output = new Tensor('float32', probs, [1, 24]);
      options.output?.(output);
      return { probs: output };
    },
    async release() { state.released++; await options.release?.(); },
  };
  const ort = { Tensor, InferenceSession: { async create() {
    state.creates++;
    await options.create?.(state);
    return session;
  } } };
  const fetch = async (_url, init) => {
    state.fetches++;
    await options.fetch?.(state, init);
    return { ok: options.status === undefined, status: options.status,
      arrayBuffer: async () => (options.bytes ?? bytes).buffer };
  };
  return { state, session, api: createSKey({ ort, fetch, modelUrl: 'https://example.test/model', modelSha256: sha256 }) };
}
function deferred() {
  let resolve;
  const promise = new Promise(r => { resolve = r; });
  return { promise, resolve };
}

test('metadata pins a fixed graph contract; custom URL cannot bypass SHA256', () => {
  assert.match(MODEL.url, /resolve\/[a-f0-9]{40}\/skey.onnx$/);
  assert.equal(MODEL.sampleRate, 22050);
  assert.throws(() => createSKey({ ort: {} }), /onnxruntime-web/);
  const ort = { Tensor: class {}, InferenceSession: { create() {} } };
  assert.throws(() => createSKey({ ort, modelUrl: 'custom' }), /requires modelSha256/);
  assert.throws(() => createSKey({ ort, modelSha256: 'wrong' }), /hex digest/);
});
test('corruption refuses session creation', async () => {
  const { api, state } = fixture({ bytes: new Uint8Array([4]) });
  await assert.rejects(api.analyze(pcm), /SHA256 mismatch/);
  assert.equal(state.creates, 0);
});
test('download failure retries; session reused, disposed and reloaded', async () => {
  const { api, state } = fixture({ fetch(s) { if (s.fetches === 1) throw new Error('offline'); } });
  await assert.rejects(api.analyze(pcm), /offline/);
  await api.analyze(pcm);
  await api.analyze(pcm);
  assert.equal(state.creates, 1);
  assert.equal(state.fetches, 2);
  assert.equal(state.disposed, 4);
  await api.dispose();
  await api.analyze(pcm);
  assert.equal(state.creates, 2);
  assert.equal(state.released, 1);
});
test('failed session creation retries', async () => {
  const { api, state } = fixture({ create(s) { if (s.creates === 1) throw new Error('create failed'); } });
  await assert.rejects(api.analyze(pcm), /create failed/);
  await api.analyze(pcm);
  assert.equal(state.creates, 2);
});
test('all 24 native keys preserve model order and expose sharp tonic', async () => {
  const native = ['A', 'Bb', 'B', 'C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#',
    'B', 'C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'Bb'];
  for (let i = 0; i < 24; i++) {
    const { api } = fixture({ keyIndex: i });
    const result = await api.analyze(pcm);
    assert.equal(result.keyIndex, i);
    assert.equal(result.tonic, native[i] === 'Bb' ? 'A#' : native[i]);
    assert.equal(result.key, `${native[i]} ${i < 12 ? 'Major' : 'minor'}`);
    assert.equal(result.mode, i < 12 ? 'major' : 'minor');
    assert.equal(result.confidence, 1);
    assert.equal(result.probs.length, 24);
    await api.dispose();
  }
});
test('invalid PCM fails before downloading', async () => {
  const { api, state } = fixture();
  for (const input of [[], new Float64Array(5), new Float32Array(), new Float32Array([NaN]), new Float32Array([Infinity])]) {
    await assert.rejects(api.analyze(input), /Float32Array|finite/);
  }
  assert.equal(state.fetches, 0);
});
test('invalid graph output is rejected and tensors cleaned up', async () => {
  for (const mutate of [o => { o.type = 'float64'; }, o => { o.dims = [24]; },
    o => { o.data = new Float32Array(23); }, o => { o.data[0] = NaN; },
    o => { o.data[1] = -1; }, o => { o.data[1] = 0.5; }]) {
    const { api, state } = fixture({ output: mutate });
    await assert.rejects(api.analyze(pcm), /output|probabilities/);
    assert.equal(state.disposed, 2);
  }
});
test('wrong session IO is released and retryable', async () => {
  const { api, session, state } = fixture();
  session.outputNames = ['other'];
  await assert.rejects(api.analyze(pcm), /audio -> probs/);
  assert.equal(state.released, 1);
  session.outputNames = ['probs'];
  await api.analyze(pcm);
});
test('rejects concurrent analyze and dispose; abort waits for inference cleanup', async () => {
  const gate = deferred();
  const entered = deferred();
  const { api, state } = fixture({ run() { entered.resolve(); return gate.promise; } });
  const controller = new AbortController();
  const pending = api.analyze(pcm, { signal: controller.signal });
  await entered.promise;
  await assert.rejects(api.analyze(pcm), /busy/);
  await assert.rejects(api.dispose(), /busy/);
  controller.abort();
  gate.resolve();
  await assert.rejects(pending, { name: 'AbortError' });
  assert.equal(state.disposed, 2);
  await api.dispose();
});
test('pre-abort avoids download; abort during fetch and create leaves no cached session', async () => {
  const controller = new AbortController();
  controller.abort();
  const first = fixture();
  await assert.rejects(first.api.analyze(pcm, { signal: controller.signal }), { name: 'AbortError' });
  assert.equal(first.state.fetches, 0);
  for (const stage of ['fetch', 'create']) {
    const aborter = new AbortController();
    const f = fixture({ [stage]() { aborter.abort(); } });
    await assert.rejects(f.api.analyze(pcm, { signal: aborter.signal }), { name: 'AbortError' });
    assert.equal(f.state.creates, stage === 'create' ? 1 : 0);
    assert.equal(f.state.released, stage === 'create' ? 1 : 0);
  }
});
test('async disposal guards new analyses and disposal; later calls reload', async () => {
  const gate = deferred();
  const { api, state } = fixture({ release() { return gate.promise; } });
  await api.analyze(pcm);
  const disposing = api.dispose();
  await assert.rejects(api.analyze(pcm), /busy/);
  await assert.rejects(api.dispose(), /busy/);
  gate.resolve();
  await disposing;
  await api.analyze(pcm);
  assert.equal(state.creates, 2);
});
test('results own probabilities after tensor disposal; progress is per analysis', async () => {
  let buffer;
  const f = fixture({ output(o) { buffer = o.data; o.dispose = () => buffer.fill(0); } });
  const progress = [];
  const result = await f.api.analyze(pcm, { onProgress: p => progress.push(p) });
  assert.equal(result.probs[0], 1);
  assert.equal(buffer[0], 0);
  assert.deepEqual(progress.map(p => p.stage), ['model', 'model', 'inference', 'inference']);
});

test('HTTP download failure refuses session creation', async () => {
  const { api, state } = fixture({ status: 403 });
  await assert.rejects(api.analyze(pcm), /HTTP 403/);
  assert.equal(state.creates, 0);
});
test('inference failure disposes input and leaves session reusable', async () => {
  let fail = true;
  const { api, state } = fixture({ run() { if (fail) throw new Error('inference failed'); } });
  await assert.rejects(api.analyze(pcm), /inference failed/);
  assert.equal(state.disposed, 1);
  fail = false;
  await api.analyze(pcm);
  assert.equal(state.creates, 1);
});
test('a progress callback can abort before fetch or inference', async () => {
  for (const stage of ['model', 'inference']) {
    const controller = new AbortController();
    const { api, state } = fixture();
    await assert.rejects(api.analyze(pcm, {
      signal: controller.signal,
      onProgress(p) { if (p.stage === stage && p.fraction === 0) controller.abort(); },
    }), { name: 'AbortError' });
    assert.equal(state.fetches, stage === 'model' ? 0 : 1);
    assert.equal(state.runs, 0);
  }
});
