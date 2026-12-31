use std::collections::BTreeSet;

use thiserror::Error;

use crate::ast::GraphJson;

#[derive(Debug, Error)]
pub enum ValidateError {
    #[error("unsupported format/version: {0} v{1}")]
    BadFormat(String, u32),

    #[error("outputs must be non-empty")]
    EmptyOutputs,

    #[error("duplicate node id: {0}")]
    DuplicateNodeId(String),

    #[error("unknown reference '{ref_}' used in node '{node}'")]
    UnknownRef { node: String, ref_: String },

    #[error("output '{out}' references unknown value '{ref_}'")]
    BadOutputRef { out: String, ref_: String },
}

pub fn validate_graph(g: &GraphJson) -> Result<(), ValidateError> {
    if g.format != "webnn-graph-json" || (g.version != 1 && g.version != 2) {
        return Err(ValidateError::BadFormat(g.format.clone(), g.version));
    }
    if g.outputs.is_empty() {
        return Err(ValidateError::EmptyOutputs);
    }

    let mut known: BTreeSet<String> = g.inputs.keys().cloned().collect();
    known.extend(g.consts.keys().cloned());

    let mut ids = BTreeSet::new();

    for n in &g.nodes {
        if !ids.insert(n.id.clone()) {
            return Err(ValidateError::DuplicateNodeId(n.id.clone()));
        }
        for r in &n.inputs {
            if !known.contains(r) {
                return Err(ValidateError::UnknownRef {
                    node: n.id.clone(),
                    ref_: r.clone(),
                });
            }
        }
        known.insert(n.id.clone());
        if let Some(outs) = &n.outputs {
            for o in outs {
                known.insert(o.clone());
            }
        }
    }

    for (out, r) in &g.outputs {
        if !known.contains(r) {
            return Err(ValidateError::BadOutputRef {
                out: out.clone(),
                ref_: r.clone(),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{new_graph_json, to_dimension_vector, DataType, Node, OperandDesc};
    #[test]
    fn test_validate_graph_success() {
        let mut g = new_graph_json();
        g.inputs.insert(
            "x".to_string(),
            OperandDesc {
                data_type: DataType::Float32,
                shape: to_dimension_vector(&[1, 10]),
            },
        );
        g.nodes.push(Node {
            id: "result".to_string(),
            op: "relu".to_string(),
            inputs: vec!["x".to_string()],
            options: serde_json::Map::new(),
            outputs: None,
        });
        g.outputs.insert("result".to_string(), "result".to_string());

        assert!(validate_graph(&g).is_ok());
    }

    #[test]
    fn test_validate_graph_bad_format() {
        let mut g = new_graph_json();
        g.format = "invalid".to_string();
        g.outputs.insert("x".to_string(), "x".to_string());

        let result = validate_graph(&g);
        assert!(matches!(result, Err(ValidateError::BadFormat(_, _))));
    }

    #[test]
    fn test_validate_graph_empty_outputs() {
        let g = new_graph_json();
        let result = validate_graph(&g);
        assert!(matches!(result, Err(ValidateError::EmptyOutputs)));
    }

    #[test]
    fn test_validate_graph_duplicate_node_id() {
        let mut g = new_graph_json();
        g.inputs.insert(
            "x".to_string(),
            OperandDesc {
                data_type: DataType::Float32,
                shape: to_dimension_vector(&[1]),
            },
        );
        g.nodes.push(Node {
            id: "result".to_string(),
            op: "relu".to_string(),
            inputs: vec!["x".to_string()],
            options: serde_json::Map::new(),
            outputs: None,
        });
        g.nodes.push(Node {
            id: "result".to_string(),
            op: "sigmoid".to_string(),
            inputs: vec!["x".to_string()],
            options: serde_json::Map::new(),
            outputs: None,
        });
        g.outputs.insert("result".to_string(), "result".to_string());

        let result = validate_graph(&g);
        assert!(matches!(result, Err(ValidateError::DuplicateNodeId(_))));
    }

    #[test]
    fn test_validate_graph_unknown_ref() {
        let mut g = new_graph_json();
        g.inputs.insert(
            "x".to_string(),
            OperandDesc {
                data_type: DataType::Float32,
                shape: to_dimension_vector(&[1]),
            },
        );
        g.nodes.push(Node {
            id: "result".to_string(),
            op: "add".to_string(),
            inputs: vec!["x".to_string(), "unknown".to_string()],
            options: serde_json::Map::new(),
            outputs: None,
        });
        g.outputs.insert("result".to_string(), "result".to_string());

        let result = validate_graph(&g);
        assert!(matches!(result, Err(ValidateError::UnknownRef { .. })));
    }

    #[test]
    fn test_validate_graph_bad_output_ref() {
        let mut g = new_graph_json();
        g.inputs.insert(
            "x".to_string(),
            OperandDesc {
                data_type: DataType::Float32,
                shape: to_dimension_vector(&[1]),
            },
        );
        g.outputs
            .insert("out".to_string(), "nonexistent".to_string());

        let result = validate_graph(&g);
        assert!(matches!(result, Err(ValidateError::BadOutputRef { .. })));
    }
}
