use clap::{Parser, Subcommand};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::Path;

use webnn_graph::ast::{ConstInit, GraphJson};
use webnn_graph::emit_html::emit_html;
use webnn_graph::emit_js::{emit_builder_js, emit_weights_loader_js};
use webnn_graph::external_weights::resolve_external_weights_with_consumer;
use webnn_graph::parser::parse_wg_text;
use webnn_graph::serialize::serialize_graph_to_wg_text;
use webnn_graph::validate::validate_graph;
use webnn_graph::{resolve_external_weights, write_external_weights_safetensors};

#[derive(Parser)]
#[command(name = "webnn-graph")]
#[command(about = "WebNN graph tools for .webnn files", long_about = None)]
struct Cli {
    /// Enable debug output
    #[arg(long, global = true)]
    debug: bool,

    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Check graph structure and optionally the referenced SafeTensors tensors.
    Validate {
        path: String,
        #[arg(long)]
        weights: Option<String>,
    },
    EmitJs {
        path: String,
    },
    EmitHtml {
        path: String,
    },
    /// Move inline byte constants into one SafeTensors archive.
    ExtractWeights {
        #[arg(long)]
        input: String,
        #[arg(long)]
        weights: String,
        #[arg(long)]
        output_graph: String,
    },
    /// Embed SafeTensors payloads directly into the graph.
    InlineWeights {
        #[arg(long)]
        input: String,
        #[arg(long)]
        weights: String,
        #[arg(long)]
        output: String,
    },
}

fn check_graph_path(path: &str) -> anyhow::Result<()> {
    let file = Path::new(path);
    anyhow::ensure!(
        file.extension().is_some_and(|ext| ext == "webnn") && !file.is_dir(),
        "Expected a .webnn graph file: {path}"
    );
    Ok(())
}

fn load_graph(path: &str) -> anyhow::Result<GraphJson> {
    check_graph_path(path)?;
    Ok(parse_wg_text(&fs::read_to_string(path)?)?)
}

fn stage_graph(path: &str, graph: &GraphJson) -> anyhow::Result<tempfile::NamedTempFile> {
    let text = serialize_graph_to_wg_text(graph, Default::default())?;
    let mut file = tempfile::NamedTempFile::new_in(Path::new(path).parent().unwrap())?;
    file.write_all(text.as_bytes())?;
    Ok(file)
}

// CLI paths are relative to the working directory. Library paths are graph-relative.
fn archive_path(path: &str) -> anyhow::Result<String> {
    let path = std::path::absolute(path)?;
    anyhow::ensure!(
        path.extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors")),
        "Expected a .safetensors archive: {}",
        path.display()
    );
    path.into_os_string()
        .into_string()
        .map_err(|_| anyhow::anyhow!("invalid UTF-8 archive path"))
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    // Enable debug mode if --debug flag is set
    if cli.debug {
        webnn_graph::debug::enable();
    }

    match cli.cmd {
        Command::Validate { path, weights } => {
            let mut g = load_graph(&path)?;
            validate_graph(&g)?;
            if let Some(weights) = weights {
                resolve_external_weights_with_consumer(
                    &mut g,
                    Path::new(&path),
                    Some(&archive_path(&weights)?),
                    &mut |_, _, _| Ok(Vec::new()),
                )?;
            }
            eprintln!("OK");
        }
        Command::EmitJs { path } => {
            let g = load_graph(&path)?;
            validate_graph(&g)?;

            // Emit WeightsFile helper class
            print!("{}", emit_weights_loader_js());
            println!();

            // Emit buildGraph function
            let js = emit_builder_js(&g);
            print!("{js}");
        }
        Command::EmitHtml { path } => {
            let g = load_graph(&path)?;
            validate_graph(&g)?;
            let html = emit_html(&g);
            print!("{html}");
        }
        Command::ExtractWeights {
            input,
            weights,
            output_graph,
        } => {
            check_graph_path(&output_graph)?;
            let mut graph = load_graph(&input)?;
            validate_graph(&graph)?;
            let mut payloads = HashMap::new();
            for (name, decl) in &mut graph.consts {
                match &mut decl.init {
                    ConstInit::Weights { .. } => {
                        anyhow::bail!("inline external weights before extracting `{name}`")
                    }
                    ConstInit::InlineBytes { bytes } => {
                        payloads.insert(name.clone(), std::mem::take(bytes));
                        decl.init = ConstInit::Weights {
                            r#ref: name.clone(),
                        };
                    }
                    ConstInit::Scalar { .. } => {}
                }
            }
            let tensors = payloads
                .iter()
                .map(|(key, bytes)| (key.clone(), bytes.as_slice()))
                .collect();
            let file = stage_graph(&output_graph, &graph)?;
            write_external_weights_safetensors(&graph, &tensors, Path::new(&weights))?;
            file.persist(output_graph)?;
        }
        Command::InlineWeights {
            input,
            weights,
            output,
        } => {
            check_graph_path(&output)?;
            let mut graph = load_graph(&input)?;
            validate_graph(&graph)?;
            resolve_external_weights(
                &mut graph,
                Path::new(&input),
                Some(&archive_path(&weights)?),
            )?;
            stage_graph(&output, &graph)?.persist(output)?;
        }
    }

    Ok(())
}
