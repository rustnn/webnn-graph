// SafeTensors offsets start after the little-endian header length and JSON header.
const storageTypes = new Map([
  ["F32", ["float32", 4]], ["F16", ["float16", 2]], ["BF16", ["float32", 2]],
  ["I8", ["int8", 1]], ["U8", ["uint8", 1]], ["I32", ["int32", 4]],
  ["U32", ["uint32", 4]], ["I64", ["int64", 8]], ["U64", ["uint64", 8]],
]);

function elementCount(shape) {
  if (!Array.isArray(shape) || !shape.every(d => Number.isSafeInteger(d) && d >= 0)) {
    throw new Error("Invalid tensor shape");
  }
  const count = shape.reduce((n, d) => n * d, 1);
  if (!Number.isSafeInteger(count)) throw new Error("Tensor size overflow");
  return count;
}

export class WeightsFile {
  static async load(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Failed to load ${url}: ${response.status}`);
    return new WeightsFile(await response.arrayBuffer());
  }

  constructor(buffer) {
    if (buffer.byteLength < 8) throw new Error("Truncated SafeTensors header");
    const length = Number(new DataView(buffer).getBigUint64(0, true));
    this.start = 8 + length;
    if (length > 100_000_000 || this.start > buffer.byteLength) {
      throw new Error("Invalid SafeTensors header length");
    }
    const header = JSON.parse(new TextDecoder("utf-8", {fatal: true}).decode(new Uint8Array(buffer, 8, length)));
    if (!header || typeof header !== "object" || Array.isArray(header)) throw new Error("Invalid SafeTensors header");
    this.buffer = buffer;
    this.packed4 = header.__metadata__?.["rustnn.webnn.packed4"];
    delete header.__metadata__;
    this.tensors = new Map(Object.entries(header));
    this.aliases = new Map();
    const ranges = [];
    for (const [name, tensor] of this.tensors) {
      const {dtype, shape, data_offsets: offsets} = tensor;
      const type = storageTypes.get(dtype);
      if (!type || !Array.isArray(offsets) || offsets.length !== 2 ||
          !offsets.every(x => Number.isSafeInteger(x) && x >= 0) ||
          offsets[1] > buffer.byteLength - this.start ||
          offsets[1] - offsets[0] !== elementCount(shape) * type[1]) {
        throw new Error(`Invalid SafeTensors tensor: ${name}`);
      }
      ranges.push(offsets);
      const alias = name.replaceAll("::", "__").replaceAll(".", "_");
      if (this.aliases.has(alias)) throw new Error(`Ambiguous tensor name: ${alias}`);
      this.aliases.set(alias, tensor);
    }
    let end = 0;
    for (const [a, b] of ranges.sort(([a,b], [c,d]) => a - c || b - d)) {
      if (a !== end) throw new Error("Noncontiguous SafeTensors offsets");
      end = b;
    }
    if (this.start + end !== buffer.byteLength) throw new Error("Invalid SafeTensors payload length");
  }

  getTensorNames() {
    return [...this.tensors.keys()];
  }

  getData(name, {dataType, shape}) {
    const tensor = this.tensors.get(name) ?? this.aliases.get(name);
    if (!tensor) throw new Error(`Missing tensor: ${name}`);
    const {dtype, data_offsets: [start, end]} = tensor;
    const packed = dataType === "int4" || dataType === "uint4";
    if (packed && (this.packed4 !== "1" || dtype !== "U8")) {
      throw new Error(`Expected packed 4-bit U8 storage for ${name}`);
    }
    if (!packed && storageTypes.get(dtype)[0] !== dataType) throw new Error(`Wrong dtype for ${name}`);
    const expected = packed ? [Math.ceil(elementCount(shape) / 2)] : shape;
    if (expected.length !== tensor.shape.length || expected.some((d, i) => d !== tensor.shape[i])) {
      throw new Error(`Wrong shape for ${name}`);
    }
    if (dtype === "BF16") {
      const input = new DataView(this.buffer, this.start + start, end - start);
      const output = new Uint32Array(input.byteLength / 2);
      for (let i = 0; i < output.length; i++) output[i] = input.getUint16(i * 2, true) << 16;
      return output.buffer;
    }
    return this.buffer.slice(this.start + start, this.start + end);
  }
}
