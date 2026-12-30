use wasm_bindgen::prelude::*;
use webnn_graph::{parser::parse_wg_text, validate::validate_graph};

/// Return the validated AST for the HTML renderer.
#[wasm_bindgen]
pub fn parse_webnn(text: &str) -> Result<String, JsError> {
    let graph = parse_wg_text(text)?;
    validate_graph(&graph)?;
    Ok(serde_json::to_string(&graph)?)
}
