# Changelog

All notable changes to this project will be documented in this file.

The format is based on Keep a Changelog and this project follows Semantic Versioning.

## [Unreleased]

### Changed
- The hosted and emitted HTML visualizers now parse and validate loaded `.webnn` files with the Rust parser
  compiled to WebAssembly. Invalid files display a diagnostic and leave the current graph visible.
- **Breaking** — Replace `ast::GraphJson` and `new_graph_json()` with `ast::Graph` and `Graph::new()`. Remove `format` from Rust struct literals. AST JSON dumps now omit this field. Serde still reads older dumps, but readers that require the marker reject new ones. Validation and serialization report `UnsupportedVersion` for unsupported graph versions.
- Graph file commands and visualizer uploads require `.webnn`. The former `parse` and `serialize` commands are now source-only developer tools. Use `cargo run --example graph_json -- import old.json > model.webnn` to migrate, or `cargo run --example graph_json -- dump model.webnn` to inspect the AST. AST Serde remains available.
- `clap` is optional, behind a new default `cli` feature that also gates the `webnn-graph` binary;
  `--no-default-features` builds the library without it.
- External weights use SafeTensors exclusively. `validate --weights`, `extract-weights`, `inline-weights` and the generated JS loader use one archive. Browser clients can use `resolve_external_weights_from_bytes`.
- Emitted JavaScript passes the softmax axis positionally.

### Removed
- Removed raw weight discovery, manifest arguments and errors, `weights`, `weights_io`, `validate_weights`, `pack-weights`, `unpack-weights` and `create-manifest`. [Migrate legacy archives](docs/external-weights.md#legacy-migration) before upgrading.
- **Breaking** — Removed the `convert-onnx` command, the `onnx` feature, and the `webnn_graph::onnx` and
  `webnn_graph::protos` modules. Use [onnx2webnn](https://github.com/rustnn/onnx2webnn#migrating-from-webnn-graph)
  for ONNX import. Building `webnn-graph` no longer requires `protoc`.

## [0.4.0] - 2026-10-15

### Added
- Packed Int4 and Uint4 external weights in versioned SafeTensors archives: `write_external_weights_safetensors`, `WeightWriteError`, and the `PACKED_4BIT_METADATA_KEY` / `PACKED_4BIT_METADATA_VERSION` markers; the shared resolver reads packed, mixed, manifest-backed and raw weights (#19).
- Format documentation: `docs/webnn-format.md` (graph versions, shapes, initializers, node options, multi-output operations, `GraphJson`) and `docs/external-weights.md` (SafeTensors and manifest layouts, sidecar discovery, packed 4-bit storage, writer behaviour) (#19).
- ONNX converter: `Conv`, pooling, `Reshape` and `Identity` for ResNet-50 (#16); `Softplus` with shape propagation (#21); opset 20, faithful tanh-approximation `Gelu` lowering, and rejection of unsupported GELU approximations (#23).

### Changed
- ONNX conversion is behind the `onnx` Cargo feature, enabled by default; `--no-default-features` builds the parser, serializer, validators and weight tooling without `protoc`. The `onnx` and `protos` modules are only present with the feature (#13).
- `webnn-onnx-utils` is taken from crates.io (0.1.1) instead of a git branch, which is required to publish this crate.
- `publish.yml` fails when the release tag does not match the `Cargo.toml` version.
- The crate package no longer ships `examples/resnet_head.weights` (8 MiB); clone the repository for the ResNet example.

### Fixed
- README link (#14).

### Compatibility
- The default feature set is unchanged. Consumers that build with `default-features = false` must now enable `onnx` to keep the converter.

## [0.3.0] - 2026-05-04

### Added
- Dynamic dimension representation in AST and WG grammar via `dyn("name", maxSize)` input dims.
- ONNX conversion support for preserving unresolved dynamic input dimensions in graph metadata.
- New `convert-onnx` CLI flag: `--experimental-dynamic-inputs` (opt-in dynamic input preservation).
- ONNX converter/operator support improvements:
  - `ScatterND`
  - `Where`, `Equal`, comparison operators, `Cos`, `Sin`, `TriLu`, `Tile`
  - `ConstantOfShape`, `Range`, and additional constant-folding evaluators
- Built-in constant folding in `webnn-graph` (`--optimize`) to reduce dynamic-shape plumbing.
- Global debug switch for converter diagnostics (`--debug`).
- Pre-commit hook setup script and make-based local checks.

### Changed
- ONNX conversion now supports static-lowering + dynamic metadata workflows in one pipeline.
- Graph parser/serializer now support richer values (including object literals in options).
- JS/HTML emitters and visualizer now render mixed static/dynamic shapes.
- Docs expanded and corrected:
  - ONNX lowering behavior
  - Dynamic dimension guidance
  - SmolLM-135M conversion example from Hugging Face

### Fixed
- Multiple ONNX conversion correctness fixes, including:
  - dynamic reshape/expand conversion edge cases
  - shape inflation prevention and post-conversion shape tracking
  - `Unsqueeze` v14 handling
  - identifier sanitization robustness (including `$` prefixes)
  - clippy/robustness cleanup across converter and shape inference

### Compatibility
- Existing static graphs remain supported.
- Validator/serializer support both graph versions `v1` and `v2`.
- Dynamic input metadata is experimental and must be enabled with
  `--experimental-dynamic-inputs`.

## [0.2.1] - 2025-12-28

### Added
- ONNX shape inference and `Expand` conversion support.
- Initial ONNX lowering documentation.

### Fixed
- BERT conversion fixes.
- Identifier sanitization updates.

## [0.2.0] - 2025-12-24

### Added
- Interactive HTML visualizer and `emit-html` command.
- Drag-and-drop `.webnn` loading and parser improvements.
- Graph/weights split workflow improvements and docs refinements.

## [0.1.0] - 2025-12-24

### Added
- Initial release with core DSL parsing/serialization/validation scaffold.
- Binary weights support and foundational CLI commands.
