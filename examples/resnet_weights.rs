//! Generate deterministic synthetic F32 weights for the ResNet head example.
use std::collections::HashMap;
use std::path::Path;
use webnn_graph::parser::parse_wg_text;
use webnn_graph::write_external_weights_safetensors;

fn main() -> anyhow::Result<()> {
    let graph = parse_wg_text(include_str!("resnet_head.webnn"))?;
    let weights: Vec<u8> = (0..2048 * 1000)
        .flat_map(|i| (((i % 251) as f32 - 125.0) / 1024.0).to_le_bytes())
        .collect();
    let bias = vec![0; 1000 * 4];
    let tensors = HashMap::from([
        ("W".into(), weights.as_slice()),
        ("b".into(), bias.as_slice()),
    ]);
    write_external_weights_safetensors(
        &graph,
        &tensors,
        Path::new("examples/resnet_head.safetensors"),
    )?;
    Ok(())
}
