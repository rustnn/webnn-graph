import assert from "node:assert/strict";

function archive(header, data) {
  const json = new TextEncoder().encode(JSON.stringify(header));
  const bytes = new Uint8Array(8 + json.length + data.length);
  new DataView(bytes.buffer).setBigUint64(0, BigInt(json.length), true);
  bytes.set(json, 8);
  bytes.set(data, 8 + json.length);
  return bytes.buffer;
}

class MLGraphBuilder {
  input() { return 2; }
  constant(desc, data) { return new Float32Array(data)[0]; }
  add(a, b) { return a + b; }
  softmax(x, axis, options) { assert.equal(axis, 0); assert.deepEqual(options, {}); return x; }
  build(outputs) { return outputs; }
}

const header = {
  __metadata__: {"rustnn.webnn.packed4": "1"},
  "a::b.c": {dtype: "BF16", shape: [1], data_offsets: [2, 4]},
  q: {dtype: "U8", shape: [2], data_offsets: [0, 2]},
};
const data = [0x21, 0x03, 0x80, 0x3f];
const buffer = archive(header, data);
let requests = 0;
globalThis.fetch = async (url) => {
  assert.equal(url, "model.safetensors");
  requests++;
  return {ok: true, arrayBuffer: async () => buffer};
};
const weights = await WeightsFile.load("model.safetensors");
assert.equal(requests, 1);
assert.deepEqual(await buildGraph({}, weights), {y: 3});
for (const dataType of ["int4", "uint4"]) {
  const desc = {dataType, shape: [3]};
  assert.deepEqual([...new Uint8Array(weights.getData("q", desc))], data.slice(0, 2));
  for (const marker of [undefined, "2"]) {
    const bad = new WeightsFile(archive({...header, __metadata__: {"rustnn.webnn.packed4": marker}}, data));
    assert.throws(() => bad.getData("q", desc), /packed/);
  }
}
assert.throws(() => weights.getData("q", {dataType: "uint8", shape: [1]}), /shape/);
assert.throws(() => weights.getData("q", {dataType: "int8", shape: [2]}), /dtype/);
assert.throws(() => weights.getData("missing", {}), /Missing/);
assert.throws(() => new WeightsFile(buffer.slice(0, -1)));
assert.throws(() => new WeightsFile(new ArrayBuffer(7)));
assert.throws(() => new WeightsFile(archive({...header, q: {...header.q, data_offsets: [1,3]}}, data)));
assert.throws(() => new WeightsFile(archive({...header, a__b_c: header.q}, data)), /Ambiguous/);
