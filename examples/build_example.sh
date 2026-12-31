#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cargo run --quiet --example resnet_weights
cargo run --quiet -- validate examples/resnet_head.webnn --weights examples/resnet_head.safetensors
cargo run --quiet -- emit-js examples/resnet_head.webnn > examples/resnet_head.js
