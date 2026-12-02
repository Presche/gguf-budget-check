import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { compileFunction } from 'node:vm';

const source = await readFile(new URL('./download-verifier-worker.js', import.meta.url), 'utf8');
const initialize = compileFunction(source + '\nreturn padTail;', ['self']);

function harness() {
  const events = [];
  const worker = { postMessage: event => events.push(event) };
  const padTail = initialize(worker);
  async function run(file) {
    events.length = 0;
    await worker.onmessage({ data: { type: 'hash', file } });
    return events.slice();
  }
  return { run, padTail };
}

function reference(bytes) {
  return createHash('sha256').update(bytes).digest('hex');
}

test('empty input, published vectors, and one/two-block padding agree with native SHA-256', async () => {
  const { run } = harness();
  const vectors = [
    [Buffer.alloc(0), 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'],
    [Buffer.from('abc'), 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'],
    [Buffer.alloc(1_000_000, 0x61), 'cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0'],
  ];
  for (const length of [1, 55, 56, 63, 64, 65, 119, 120, 127, 128]) {
    const bytes = Buffer.from(Array.from({ length }, (_, i) => (i * 251 + 37) % 256));
    vectors.push([bytes, reference(bytes)]);
  }
  for (const [data, expected] of vectors) {
    assert.equal(expected, reference(data));
    assert.deepEqual((await run(new Blob([data]))).at(-1), { type: 'done', sha256: expected });
  }
});

test('individually bounded slices cover the whole file and advance progress exactly once per read', async () => {
  const { run } = harness();
  const max = 2 * 1024 * 1024;
  const data = Buffer.alloc(max * 3 + 61);
  for (let i = 0; i < data.length; i++) data[i] = (i + Math.floor(i / 391)) % 251;
  for (const size of [max - 1, max, max + 1, data.length]) {
    const blob = new Blob([data.subarray(0, size)]);
    const ends = [];
    const file = { size, slice(start, end) {
      assert.equal(start, ends.at(-1) ?? 0);
      assert.ok(end > start && end - start <= max);
      ends.push(end);
      return blob.slice(start, end);
    } };
    const events = await run(file);
    assert.equal(ends.at(-1), size);
    assert.deepEqual(events.slice(0, -1), ends.map(bytes => ({ type: 'progress', bytes })));
    assert.deepEqual(events.at(-1), { type: 'done', sha256: reference(data.subarray(0, size)) });
  }
});

test('the final eight bytes preserve bit lengths above the 32-bit rollover and at GGUF sizes', () => {
  const { padTail } = harness();
  for (const size of [2 ** 29 - 1, 2 ** 29, 2 ** 32 + 17, 24 * 2 ** 30 + 56, Number.MAX_SAFE_INTEGER]) {
    const tail = Buffer.alloc(size % 64, 0x5a);
    const view = padTail(tail, size);
    assert.equal(view.byteLength % 64, 0);
    assert.equal(view.getUint8(tail.length), 0x80);
    assert.equal(view.getBigUint64(view.byteLength - 8), BigInt(size) * 8n);
  }
});

test('a short or failed read returns only a generic error and the next hash starts fresh', async () => {
  const { run } = harness();
  for (const arrayBuffer of [async () => new ArrayBuffer(0), async () => { throw new Error('private-filename'); }]) {
    const events = await run({ size: 128, slice: () => ({ arrayBuffer }) });
    assert.deepEqual(events, [{ type: 'error' }]);
  }
  assert.deepEqual(await run({ size: Number.MAX_SAFE_INTEGER + 1 }), [{ type: 'error' }]);
  assert.deepEqual(await run(new Blob([])), [{ type: 'done', sha256: reference('') }]);
});
