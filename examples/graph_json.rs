//! Developer-only JSON interchange for scripts and legacy graph migration.
use clap::{Parser, Subcommand};
use std::fs;
use std::path::PathBuf;
use webnn_graph::ast::GraphJson;
use webnn_graph::parser::parse_wg_text;
use webnn_graph::serialize::{serialize_graph_to_wg_text, SerializeOptions};

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print the AST of a .webnn file as JSON.
    Dump { path: PathBuf },
    /// Print a legacy JSON graph as .webnn text.
    Import {
        path: PathBuf,
        #[arg(long)]
        quantized: bool,
    },
}

fn main() -> anyhow::Result<()> {
    match Cli::parse().command {
        Command::Dump { path } => {
            let graph = parse_wg_text(&fs::read_to_string(path)?)?;
            println!("{}", serde_json::to_string_pretty(&graph)?);
        }
        Command::Import { path, quantized } => {
            let graph: GraphJson = serde_json::from_reader(fs::File::open(path)?)?;
            for (name, operand) in &graph.outputs {
                anyhow::ensure!(
                    name == operand,
                    "Cannot represent output alias {name} for {operand} in .webnn"
                );
            }
            let text = serialize_graph_to_wg_text(&graph, SerializeOptions { quantized })?;
            parse_wg_text(&text)?;
            print!("{text}");
        }
    }
    Ok(())
}
