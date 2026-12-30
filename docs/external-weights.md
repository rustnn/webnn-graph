# External weight format

An AST constant with `ConstInit::Weights { ref }`, rendered in `.webnn` as `@weights("ref")`, obtains
its bytes from a sidecar. The graph declaration remains authoritative for the logical data type and shape.

## Discovery

The resolver reads one SafeTensors archive. An explicit `.safetensors` path is absolute or relative
to the graph. CLI arguments are relative to the working directory. Without an explicit path the
resolver checks `<graph-stem>.safetensors` then `model.safetensors` beside the graph. A missing
explicit path or invalid selected archive is an error. Inline graphs skip filesystem access.

Exact tensor names take precedence. As a compatibility fallback, archive names are normalized by
replacing `::` with `__` and `.` with `_`. Resolution fails when more than one stored name normalizes to the
same requested reference.

## Loading and ownership

File resolution reads the SafeTensors header and one referenced tensor at a time. Each tensor
range is read from the file into its own buffer, converted where the declaration needs it (BF16 to float32), and
stored as the owned `InlineBytes` payload used by AST consumers. The whole archive is never held in
memory, so the peak is the resolved graph plus one tensor. A buffer that cannot be allocated fails with
`ReadFile` and an out-of-memory error instead of aborting.

`resolve_external_weights_with_consumer` passes each tensor to a caller's sink before it is stored, and stores
what the sink returns. A consumer that copies the bytes elsewhere, such as into a backend's own weight file,
can return an empty vector and keep only one tensor in memory at a time; the graph is then metadata for that
consumer, not a standalone resolved graph. The format does not provide decode-time weight streaming.

`resolve_external_weights_from_bytes` uses the same checks on an in-memory archive, including in WASM.

Callers must keep a sidecar immutable while it is being resolved. Producers should complete a temporary file
and rename it into place rather than modifying an installed archive.

## SafeTensors

Ordinary logical types use the corresponding SafeTensors storage type:

| Graph declaration | SafeTensors storage |
| --- | --- |
| `float32` | F32 |
| `float16` | F16 |
| `int32` | I32 |
| `uint32` | U32 |
| `int64` | I64 |
| `uint64` | U64 |
| `int8` | I8 |
| `uint8` | U8 |

A BF16 tensor may satisfy a `float32` declaration. The loader converts its values to F32. Other dtype
mismatches are rejected, and ordinary tensor shapes must match the graph declaration exactly.

### Packed Int4 and Uint4

SafeTensors has no native 4-bit storage type. Logical `int4` and `uint4` declarations use this versioned
extension:

- archive metadata key: `rustnn.webnn.packed4`
- supported metadata value: `1`
- physical SafeTensors type: U8
- physical shape: `[ceil(logical_element_count / 2)]`
- byte layout: the first logical element occupies the low nibble and the second occupies the high nibble

The `.webnn` declaration retains the logical 4-bit dtype and original shape. The loader requires
the marker whenever an archive is used for an external 4-bit declaration. It rejects a missing or unknown
marker, non-U8 storage, an incorrect physical shape or byte count, overflow, and missing references.

Archives containing only ordinary tensors need no packed-4-bit marker and remain compatible with earlier files.

## SafeTensors writer

`write_external_weights_safetensors` accepts a graph AST, bytes keyed by weight reference, and a destination
path. It rejects missing bytes, conflicting declarations, unsupported mappings, shape/length mismatches, and
packed element-count overflow. It adds the packed-4-bit marker only when the graph contains external Int4 or
Uint4 tensors.

The writer calls `safetensors::serialize_to_file` for a uniquely named temporary file in the destination
directory and renames it only after successful serialization. Failed serialization or installation removes the
temporary file and does not install a partial final archive.


## Legacy migration

Prefer re-exporting from the original model with [onnx2webnn](https://github.com/rustnn/onnx2webnn).
If only the old files remain, use the [last pre-removal revision](https://github.com/rustnn/webnn-graph/tree/9450cbca01142fb5e90a1f03d07aa48b05ef8a69)
for a one-time migration. Create a separate Rust project with `cargo new migrate` and add this dependency
under `[dependencies]` in `migrate/Cargo.toml`.

```toml
webnn-graph = { git = "https://github.com/rustnn/webnn-graph", rev = "9450cbca01142fb5e90a1f03d07aa48b05ef8a69", default-features = false }
```

This example handles little-endian ordinary tensors in both headerless and WGWT blobs.
The old resolver reads absolute offsets from the manifest, including any header.
Verify the original graph types and shapes against the source before converting.
For 4-bit inputs, establish the original encoding first. Only pass known low-nibble-first
packed bytes to the writer. Repack byte-per-value tensors and reject ambiguous input.

Save as `migrate/src/main.rs`. Run `cargo run --manifest-path migrate/Cargo.toml -- old/model.webnn model.weights manifest.json converted`
with the actual filenames. The blob and manifest paths are relative to the input graph.
The output directory must be new.

```rust
use std::{collections::HashMap, env, fs, path::Path};
use webnn_graph::{ast::{ConstInit, DataType}, parser::parse_wg_text,
    resolve_external_weights, write_external_weights_safetensors};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().collect();
    let [_, input, blob, manifest, dir] = args.as_slice() else {
        return Err("expected graph, blob, manifest and output directory".into());
    };
    let path = Path::new(input);
    let text = fs::read_to_string(path)?;
    let graph = parse_wg_text(&text)?;
    let mut resolved = graph.clone();
    resolve_external_weights(&mut resolved, path, Some(blob), Some(manifest))?;
    let mut tensors = HashMap::new();
    for (name, c) in &graph.consts {
        let ConstInit::Weights { r#ref: key } = &c.init else { continue };
        if matches!(c.data_type, DataType::Int4 | DataType::Uint4) {
            return Err("verify 4-bit packing separately".into());
        }
        let ConstInit::InlineBytes { bytes } = &resolved.consts[name].init else {
            return Err("unresolved constant".into());
        };
        tensors.insert(key.clone(), bytes.as_slice());
    }
    fs::create_dir(dir)?;
    let out = Path::new(dir).join(path.file_name().unwrap());
    write_external_weights_safetensors(&graph, &tensors, &out.with_extension("safetensors"))?;
    let mut check = graph.clone();
    resolve_external_weights(&mut check, &out, None, None)?;
    assert_eq!(resolved.consts, check.consts);
    fs::write(out, text)?;
    Ok(())
}
```
