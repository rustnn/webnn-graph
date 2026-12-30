use std::io::Write;
use std::process::{Command, Stdio};
use webnn_graph::emit_js::emit_builder_js;
use webnn_graph::parser::parse_wg_text;
use webnn_graph::validate::validate_graph;

#[test]
fn emitted_builder_handles_scalar_constants_and_casts() {
    let graph = parse_wg_text(
        r#"webnn_graph "gate" v2 {
        inputs { x: f16[3]; }
        consts { one: f32[] @bytes([0, 0, 128, 63]); }
        nodes {
            wide = cast(x, to="float32");
            t = tanh(wide);
            gate = add(one, t);
            gated = mul(wide, gate);
            y = cast(gated, to="float16");
        }
        outputs { y; }
    }"#,
    )
    .unwrap();
    validate_graph(&graph).unwrap();
    let mut script = include_str!("support/numeric_builder.mjs").to_owned();
    script.push_str(&emit_builder_js(&graph));
    script.push_str(
        r#"
        const x = [-2.707, 0, 2.707];
        const {y} = await buildGraph({x});
        assert.equal(y.type, 'float16');
        assert.deepEqual(y.data, x.map(roundHalf).map(v => roundHalf(v * (1 + Math.tanh(v)))));
    "#,
    );
    let mut child = match Command::new("node")
        .args(["--input-type=module", "-"])
        .stdin(Stdio::piped())
        .spawn()
    {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            eprintln!("Node.js unavailable, skipping JavaScript execution");
            return;
        }
        result => result.unwrap(),
    };
    child
        .stdin
        .take()
        .unwrap()
        .write_all(script.as_bytes())
        .unwrap();
    assert!(child.wait().unwrap().success());
}
