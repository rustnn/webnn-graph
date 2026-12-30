# Examples

See the [graph syntax](../docs/webnn-format.md) and [external weights](../docs/external-weights.md)
for the file contracts. Run the commands from the repository root.

## SafeTensors and WebNN

```bash
cargo run -- validate examples/format_reference.webnn
./examples/build_example.sh
python3 -m http.server 8000 --directory examples
```

Open [the browser example](http://localhost:8000/browser_example.html) in a WebNN-enabled browser.
The script generates deterministic synthetic weights for `resnet_head.webnn`, validates them and emits
`resnet_head.js`. The page loads the archive with `await WeightsFile.load("resnet_head.safetensors")`
and passes the result to `buildGraph(context, weights)`. Inline graphs use `buildGraph(context)`.

## Inline and external constants

```bash
cargo run -- extract-weights --input inline.webnn --output-graph model.webnn --weights model.safetensors
cargo run -- validate model.webnn --weights model.safetensors
cargo run -- inline-weights --input model.webnn --weights model.safetensors --output restored.webnn
```

Extraction moves `@bytes` into the archive and preserves `@scalar`. Inline existing external references
before extracting again. Plain `validate` checks graph structure without opening weights.

## JavaScript and HTML output

Generate WebNN builder JavaScript:

```bash
cargo run -- emit-js examples/resnet_head.webnn > /tmp/build_graph.js
```

Generate a standalone graph visualization:

```bash
cargo run -- emit-html examples/resnet_head.webnn > /tmp/resnet_head.html
```

Executing the generated builder requires a JavaScript environment that implements the WebNN APIs used by the
graph. The emitters do not provide a WebNN runtime.
