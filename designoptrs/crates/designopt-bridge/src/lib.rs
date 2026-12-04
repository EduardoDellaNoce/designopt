//! Safe, typed calls into native DesignOptRs operations for the language bindings.
//!
//! A host language calls a named operation of the [`Registry`] with a [`Value`] tree and reads
//! a [`Value`] tree back. The registered family handlers do all numerical work. The bridge binds
//! the arguments ([`Args`]), keeps result signals unchanged, turns panics into errors
//! ([`BridgeError`]), and controls access to objects and callbacks.
//!
//! # Threads
//!
//! Every object ([`ObjectCell`]) and callback ([`CallbackCell`]) is owner-thread-affine: it
//! works only on the thread that created it, its owner thread. No handle implements `Send` or
//! `Sync`. A [`PlainValue`] tree holds no handle, so it can cross threads. A frozen dynamic region
//! can cross threads too: its host state stays on the owner thread, and a query on another thread
//! fails with an [`ErrorKind::Evaluation`] error and runs no host code.
//!
//! # Examples
//!
//! ```
//! use designopt_bridge::{Registry, Value};
//!
//! let registry = Registry::shared();
//! let output = registry.call("_bridge_version", &Value::Record(Vec::new())).unwrap();
//! assert!(matches!(output.value, Value::Text(_)));
//! assert!(registry.families().contains(&"point"));
//! ```

#![forbid(unsafe_code)]

pub mod args;
pub mod error;
pub mod host;
pub mod object;
pub mod ops;
pub mod registry;
pub mod value;

pub use args::{Args, Param, ParamKind};
pub use error::{
    BridgeError, BridgeResult, ERROR_DETAILS_SCHEMA, ErrorKind, sanitize_error_details,
};
pub use host::{
    CallScope, CallbackCell, CallbackRef, FailureLatch, HostCallback, HostFailure, ScopeServices,
};
pub use object::{ObjectCell, ObjectRef};
pub use registry::{
    CallContext, CallOutput, Class, Getter, Method, ObjectOutput, Operation, Registry, Warning,
};
pub use value::{PlainValue, Value, ValueKind};
