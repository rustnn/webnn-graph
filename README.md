# webnn-graph

`webnn-graph` is a Rust library and command-line tool for a WebNN-oriented graph DSL. It parses and
serializes `.webnn` files, validates graph structure, manages external weights, and emits JavaScript
and interactive HTML.

The browser-based graph visualizer is published at
[rustnn.github.io/webnn-graph](https://rustnn.github.io/webnn-graph/).

## File model

A model consists of a graph and, when constants are external, a weight sidecar:

- `.webnn` is the compact, human-readable graph representation.
- `.safetensors` is a self-describing external-weight archive.
- `.weights` plus `.manifest.json` is the raw binary alternative used by the weight utilities.

The canonical contracts are documented in:

- [WebNN graph format](docs/webnn-format.md)
- [External weight format](docs/external-weights.md)

## Install and build

```bash
cargo build
cargo test
```

The only default feature, `cli`, builds the binary with `clap`. To build the library alone, run:

```bash
cargo build --no-default-features
```

## CLI

Graph input and output paths must end in `.webnn`. Run `webnn-graph <command> --help` for options.

| Command | Purpose |
| --- | --- |
| `validate` | Validate a graph and, optionally, a raw-weight manifest. |
| `emit-js` | Emit WebNN builder JavaScript and the raw `.weights` loader. |
| `emit-html` | Emit a standalone interactive graph visualizer. |
| `pack-weights` | Pack tensor files into a `WGWT` `.weights` archive. |
| `unpack-weights` | Extract tensors from a `WGWT` `.weights` archive. |
| `create-manifest` | Create a raw-weight manifest from tensor files. |
| `extract-weights` | Move inline graph constants into a raw-weight archive. |
| `inline-weights` | Copy raw external weights into a `.webnn` graph. |

Examples:

```bash
cargo run -- validate examples/resnet_head.webnn

# Generate JavaScript or a standalone visualizer.
cargo run -- emit-js examples/resnet_head.webnn > /tmp/build_graph.js
cargo run -- emit-html examples/resnet_head.webnn > /tmp/graph.html
```

See [examples/README.md](examples/README.md) for the raw-weight workflow.

## Importing ONNX models

Use [onnx2webnn](https://github.com/rustnn/onnx2webnn#migrating-from-webnn-graph) to convert a model.
Keep the exported `.webnn` file and any sibling `.safetensors` file together.

```bash
onnx2webnn convert --model model.onnx --output model.webnn
webnn-graph validate model.webnn
```

## Rust library

The public library exposes the format AST, parser, serializer, validation helpers, external-weight resolver,
SafeTensors writer, and JavaScript/HTML emitters.

```rust
use std::error::Error;

use webnn_graph::parser::parse_wg_text;
use webnn_graph::serialize::{serialize_graph_to_wg_text, SerializeOptions};

fn main() -> Result<(), Box<dyn Error>> {
let graph = parse_wg_text(r#"
webnn_graph "identity" v1 {
  inputs { x: f32[1]; }
  nodes { y = identity(x); }
  outputs { y; }
}
"#)?;

let text = serialize_graph_to_wg_text(&graph, SerializeOptions::default())?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Development

```bash
make fmt-check
make lint
make test
cargo test --all-features
cargo test --no-default-features
```

The repository keeps prose lines at or below 120 characters.

### Consuming local external weights

`external_weights::resolve_external_weights_with_consumer` resolves validated
SafeTensors or manifest-backed payloads one at a time and transfers ownership to
a caller-provided sink. Replacement bytes become the inline AST payload. An empty
replacement is only valid when the caller retains equivalent external storage;
the resulting AST is then metadata for that consumer, not a standalone graph.
The existing resolver retains its original inline behavior. This setup API does
not execute inference or require a network connection.
