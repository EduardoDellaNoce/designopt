//! Safe, typed calls into native DesignOptRs operations.
//!
//! Numerical work belongs to the registered family handlers. This crate binds
//! arguments, preserves result signals, and controls object and callback access.
//! Every object and callback is owner-thread-affine. No handle implements Send
//! or Sync. Plain trees can cross threads through `PlainValue`.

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
