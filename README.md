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
| `validate` | Validate graph structure. Add `--weights file.safetensors` to check external tensors. |
| `emit-js` | Emit WebNN builder JavaScript and a SafeTensors loader. |
| `emit-html` | Emit a standalone interactive graph visualizer. |
| `extract-weights` | Move `@bytes` into SafeTensors. Scalars stay inline. |
| `inline-weights` | Copy SafeTensors payloads into a `.webnn` graph. |

Examples:

```bash
cargo run -- validate examples/resnet_head.webnn

# Generate JavaScript or a standalone visualizer.
cargo run -- emit-js examples/resnet_head.webnn > /tmp/build_graph.js
cargo run -- emit-html examples/resnet_head.webnn > /tmp/graph.html
```

See [examples/README.md](examples/README.md) for the SafeTensors workflow.

## Visualizer

Open the emitted HTML file directly or use the [hosted visualizer](https://rustnn.github.io/webnn-graph/).
The embedded graph renders immediately. Selecting or dropping a `.webnn` file runs the Rust parser and validator
in WebAssembly. The visualizer displays external weight references without reading the SafeTensors archive.
Both pages load Dagre from jsDelivr and need network access for it.

## Importing ONNX models

Use [onnx2webnn](https://github.com/rustnn/onnx2webnn#migrating-from-webnn-graph) to convert a model.
Keep the exported `.webnn` file and any sibling `.safetensors` file together.

```bash
onnx2webnn convert --model model.onnx --output model.webnn
webnn-graph validate model.webnn
```

## Rust library

The parser and serializer share a [typed AST](docs/webnn-format.md#in-memory-representation),
`webnn_graph::ast::Graph`. The library also provides validation, SafeTensors I/O and JavaScript/HTML emitters.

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

### Rebuilding the visualizer

Ordinary Cargo builds use the bundled parser. After changing the parser, AST, validator or
`src/html_template.html`, regenerate `src/visualizer_parser.js` and `docs/index.html` with Python 3.
Install `rust-src` to match the standard library paths embedded in the checked-in WASM.

```bash
rustup target add wasm32-unknown-unknown --toolchain 1.97.0
rustup component add rust-src --toolchain 1.97.0
npm install --prefix visualizer/target --no-save wasm-pack@0.15.2 dagre@0.8.5
PATH="$PWD/visualizer/target/node_modules/.bin:$PATH" make visualizer
```

The hosted page uses the same HTML emitter with `examples/resnet_head.webnn`. Run
`python3 visualizer/test_browser.py` with Playwright and Google Chrome installed to test both pages.

### Consuming local external weights

`external_weights::resolve_external_weights_with_consumer` resolves validated
SafeTensors payloads one at a time and transfers ownership to
a caller-provided sink. Replacement bytes become the inline AST payload. An empty
replacement is only valid when the caller retains equivalent external storage;
the resulting AST is then metadata for that consumer, not a standalone graph.
The existing resolver retains its original inline behavior. This setup API does
not execute inference or require a network connection.
