pub mod ast;
pub mod debug;
pub mod external_weights;
pub use external_weights::{
    resolve_external_weights, resolve_external_weights_from_bytes,
    write_external_weights_safetensors, WeightResolveError, WeightWriteError,
    PACKED_4BIT_METADATA_KEY, PACKED_4BIT_METADATA_VERSION,
};

// Bootstrap the parser bundle without embedding the visualizer in itself.
#[cfg(not(webnn_visualizer_build))]
pub mod emit_html;
pub mod emit_js;
pub mod parser;
pub mod serialize;
pub mod validate;
