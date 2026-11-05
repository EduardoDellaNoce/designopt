//! Transport identity and bridge metadata. Numerical operations belong to family owners.

use crate::{Args, BridgeResult, CallContext, Operation, Param, ParamKind, Registry, Value};

static IDENTITY_PARAMS: &[Param] = &[Param {
    name: "value",
    kind: ParamKind::Any,
    required: true,
    keyword_only: false,
    default_doc: None,
}];

/// Register only implemented transport operations. These names are outside numerical coverage.
pub(crate) fn register(registry: &mut Registry) {
    for operation in [
        Operation {
            name: "_bridge_identity",
            family: "foundation",
            doc: "Copy one typed value without changing its numeric representation.",
            params: IDENTITY_PARAMS,
            run: identity,
        },
        Operation {
            name: "_bridge_version",
            family: "foundation",
            doc: "Return the bridge package version as text.",
            params: &[],
            run: version,
        },
        Operation {
            name: "_bridge_schema",
            family: "foundation",
            doc: "Return transport schema and thread rules. This is not a numerical coverage declaration.",
            params: &[],
            run: schema,
        },
    ] {
        registry
            .register_operation(operation)
            .expect("foundation operation names and signatures must be unique");
    }
}

/// Return an owned clone of the supplied value, including None and all real bit patterns.
fn identity(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    Ok(args.required("value")?.clone())
}

/// Return this bridge package's version. No inputs are accepted.
fn version(_args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    Ok(Value::Text(env!("CARGO_PKG_VERSION").into()))
}

/// Return schema identifiers and explicit affinity. No inputs are accepted.
fn schema(_args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    Ok(Value::Record(vec![
        (
            "registry_schema".into(),
            Value::Text("designopt.bridge.registry/1".into()),
        ),
        (
            "value_transport".into(),
            Value::Text("typed_value_tree_not_json".into()),
        ),
        (
            "thread_contract".into(),
            Value::Text("owner_thread_affine_objects_and_callbacks".into()),
        ),
    ]))
}

#[cfg(test)]
#[path = "tests/bridge_contract.rs"]
mod bridge_contract;

#[cfg(test)]
#[path = "tests/error_details_contract.rs"]
mod error_details_contract;

#[cfg(test)]
#[path = "tests/details_and_invoke_order.rs"]
mod details_and_invoke_order;
