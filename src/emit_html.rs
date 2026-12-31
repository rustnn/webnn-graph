use crate::ast::Graph;

const HTML_TEMPLATE: &str = include_str!("html_template.html");
const PARSER: &str = include_str!("visualizer_parser.js");

/// Embed the graph and the WASM file loader in HTML. Dagre loads from a CDN.
pub fn emit_html(graph: &Graph) -> String {
    // Escape all HTML tag openers, including mixed-case closing script tags.
    let json = serde_json::to_string(graph)
        .unwrap()
        .replace('<', "\\u003c");

    HTML_TEMPLATE
        .replace("{{PARSER}}", PARSER)
        .replace("{{GRAPH_DATA}}", &json)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{to_dimension_vector, DataType, OperandDesc};

    #[test]
    fn test_emit_html_basic_graph() {
        let mut g = Graph::new();
        g.name = Some("test".to_string());
        g.inputs.insert(
            "x".to_string(),
            OperandDesc {
                data_type: DataType::Float32,
                shape: to_dimension_vector(&[1, 10]),
            },
        );

        let html = emit_html(&g);

        assert!(html.contains("<!DOCTYPE html>"));
        assert!(html.contains("WebNN Graph Visualizer"));
        assert!(html.contains(r#"id="graph-data""#));
        assert!(html.contains("const PARSER_GZIP = "));
        assert!(!html.contains("{{PARSER}}"));
        assert!(html.contains("\"name\":\"test\""));
    }

    #[test]
    fn test_html_contains_dagre() {
        let g = Graph::new();
        let html = emit_html(&g);
        assert!(html.contains("dagre"));
    }

    #[test]
    fn test_json_escaping() {
        let mut g = Graph::new();
        g.name = Some("test</ScRiPt><script>alert('xss')".to_string());
        let html = emit_html(&g);

        // Should not contain unescaped closing script tag
        assert!(!html.contains("</ScRiPt><script>alert"));
        // Should contain escaped version
        assert!(html.contains(r"\u003c/ScRiPt>\u003cscript>alert"));
    }
}
