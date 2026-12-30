#![cfg(feature = "cli")]

use std::fs;
use std::path::Path;
use std::process::{Command, Output};
use webnn_graph::ast::ConstInit;
use webnn_graph::parser::parse_wg_text;

fn cli(dir: &Path, args: &[&str], success: bool) -> Output {
    let output = Command::new(env!("CARGO_BIN_EXE_webnn-graph"))
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap();
    assert_eq!(
        output.status.success(),
        success,
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

#[test]
fn graph_commands_require_webnn_text() {
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path();
    let text = include_str!("../examples/format_reference.webnn");
    let json = serde_json::to_string(&parse_wg_text(text).unwrap()).unwrap();
    fs::write(dir.join("ok.webnn"), text).unwrap();
    fs::write(dir.join("graph.json"), &json).unwrap();
    fs::write(dir.join("fake.webnn"), &json).unwrap();
    fs::write(dir.join("text.json"), text).unwrap();
    fs::write(dir.join("no_extension"), text).unwrap();
    for cmd in ["validate", "emit-js", "emit-html"] {
        cli(dir, &[cmd, "ok.webnn"], true);
        for file in ["graph.json", "fake.webnn", "text.json", "no_extension"] {
            cli(dir, &[cmd, file], false);
        }
    }
    for cmd in ["parse", "serialize"] {
        cli(dir, &[cmd, "--help"], false);
    }
}

#[test]
fn weight_commands_write_webnn_and_check_paths_before_extraction() {
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path();
    fs::write(
        dir.join("in.webnn"),
        r#"webnn_graph "tiny" v2 @quantized {
        inputs { x: u8[2]; }
        consts { w: u8[2] @bytes([7, 42]); }
        nodes { y = add(x, w); }
        outputs { y; }
    }"#,
    )
    .unwrap();
    let extract = |path, ok| {
        cli(
            dir,
            &[
                "extract-weights",
                "--input",
                "in.webnn",
                "--output-dir",
                "tensors",
                "--manifest",
                "m.json",
                "--weights",
                "w.weights",
                "--output-graph",
                path,
            ],
            ok,
        );
    };
    extract("old.json", false);
    fs::create_dir(dir.join("directory.webnn")).unwrap();
    extract("directory.webnn", false);
    for name in ["tensors", "old.json", "w.weights", "m.json"] {
        assert!(!dir.join(name).exists());
    }
    extract("external.webnn", true);
    let inline = |path, ok| {
        cli(
            dir,
            &[
                "inline-weights",
                "--input",
                "external.webnn",
                "--manifest",
                "m.json",
                "--weights",
                "w.weights",
                "--output",
                path,
            ],
            ok,
        );
    };
    fs::write(dir.join("old.json"), "keep").unwrap();
    inline("old.json", false);
    assert_eq!(fs::read(dir.join("old.json")).unwrap(), b"keep");
    inline("out.webnn", true);
    let graph = parse_wg_text(&fs::read_to_string(dir.join("out.webnn")).unwrap()).unwrap();
    assert_eq!(
        graph.consts["w"].init,
        ConstInit::InlineBytes { bytes: vec![7, 42] }
    );
    assert_eq!(graph.outputs["y"], "y");
    assert!(graph.quantized);
}

#[cfg(feature = "onnx")]
#[test]
fn rejects_json_before_converting_onnx() {
    let dir = tempfile::tempdir().unwrap();
    let output = cli(
        dir.path(),
        &[
            "convert-onnx",
            "--input",
            "missing.onnx",
            "--output",
            "bad.json",
        ],
        false,
    );
    assert!(String::from_utf8_lossy(&output.stderr).contains(".webnn"));
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
}
