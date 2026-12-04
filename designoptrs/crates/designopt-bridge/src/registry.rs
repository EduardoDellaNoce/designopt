//! Named native operations, native classes, and their machine-readable description.
//!
//! A [`Registry`] maps public names to handler functions. The handlers own value conversion and
//! every numerical decision. The registry owns argument binding, the precedence of host callback
//! failures, panic isolation, and dispatch of methods by the exact class of an object.
//! [`Registry::describe`] lists only registered handlers; no stub stands for a missing one.
//!
//! # Examples
//!
//! ```
//! use designopt_bridge::{Registry, Value};
//!
//! let registry = Registry::shared();
//! let input = Value::Record(vec![(
//!     "positional".into(),
//!     Value::List(vec![Value::Real(f64::NEG_INFINITY)]),
//! )]);
//! let output = registry.call("_bridge_identity", &input).unwrap();
//! assert!(matches!(output.value, Value::Real(x) if x == f64::NEG_INFINITY));
//! assert!(output.warnings.is_empty());
//! ```

use crate::args::check_params;
use crate::error::merge_details;
use crate::{
    Args, BridgeError, BridgeResult, CallScope, ErrorKind, FailureLatch, ObjectRef, Param,
    PlainValue, ScopeServices, Value,
};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::OnceLock;

/// One warning of a completed call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Warning {
    /// The warning category, for a host warning class.
    pub category: String,
    /// The human-readable message.
    pub message: String,
}

/// The state of one outer call, shared by its callbacks and warnings. Never share it between calls.
#[derive(Default)]
pub struct CallContext {
    /// The first host failure of the call.
    pub failure_latch: FailureLatch,
    /// The warnings of the call, in emission order.
    pub warnings: Vec<Warning>,
}

impl CallContext {
    /// Create a context with an empty failure latch and no warnings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a warning for the foreign caller.
    pub fn warn(&mut self, category: impl Into<String>, message: impl Into<String>) {
        self.warnings.push(Warning {
            category: category.into(),
            message: message.into(),
        });
    }

    /// Create one callback scope with the latch of this call and optional native probe services.
    /// The scope does not borrow the context, so a native callback can keep a clone of the latch.
    pub fn callback_scope<'a>(&self, services: Option<&'a mut dyn ScopeServices>) -> CallScope<'a> {
        CallScope::new(self.failure_latch.clone(), services)
    }
}

/// The result of a completed call.
#[derive(Debug)]
pub struct CallOutput {
    /// The result value. Native status and convergence fields are inside it.
    pub value: Value,
    /// The warnings of the call, in emission order.
    pub warnings: Vec<Warning>,
}

/// The result of a completed constructor call.
#[derive(Debug)]
pub struct ObjectOutput {
    /// The new object.
    pub object: ObjectRef,
    /// The warnings of the call, in emission order.
    pub warnings: Vec<Warning>,
}

/// The handler of a free operation.
pub type OperationFn = fn(&Args, &mut CallContext) -> BridgeResult<Value>;
/// The handler of a method. The handler borrows the object state with
/// [`ObjectCell::with`](crate::ObjectCell::with) or [`ObjectCell::with_mut`](crate::ObjectCell::with_mut).
pub type MethodFn = fn(&ObjectRef, &Args, &mut CallContext) -> BridgeResult<Value>;
/// The handler of a read-only property. It borrows the object state as a method does.
pub type GetterFn = fn(&ObjectRef, &mut CallContext) -> BridgeResult<Value>;

/// A free operation: its public name, documentation, signature, and handler.
#[derive(Clone, Copy)]
pub struct Operation {
    /// The public name, unique among all operations and classes.
    pub name: &'static str,
    /// The operation family, for example `point`.
    pub family: &'static str,
    /// The user documentation, which the language bindings show.
    pub doc: &'static str,
    /// The signature.
    pub params: &'static [Param],
    /// The handler.
    pub run: OperationFn,
}

/// A class method: its public name, documentation, signature, and handler.
#[derive(Clone, Copy)]
pub struct Method {
    /// The name, unique among the methods and getters of the class.
    pub name: &'static str,
    /// The user documentation.
    pub doc: &'static str,
    /// The signature, without the object.
    pub params: &'static [Param],
    /// The handler.
    pub run: MethodFn,
}

/// A read-only property. A foreign caller reads it as a method call with no arguments.
#[derive(Clone, Copy)]
pub struct Getter {
    /// The name, unique among the methods and getters of the class.
    pub name: &'static str,
    /// The user documentation.
    pub doc: &'static str,
    /// The handler.
    pub get: GetterFn,
}

/// A native class: the type of a native object.
///
/// Options and result records are not classes; they are ordinary [`Value::Record`] values.
#[derive(Clone, Copy)]
pub struct Class {
    /// The class name, unique among all operations and classes.
    pub name: &'static str,
    /// The user documentation.
    pub doc: &'static str,
    /// The public constructor, or `None` for a factory-only class. A registered factory
    /// operation, such as `CandidateRegion.fit_box`, creates the objects of such a class.
    pub constructor: Option<Operation>,
    /// The methods.
    pub methods: &'static [Method],
    /// The read-only properties.
    pub getters: &'static [Getter],
}

/// The registered operations and native classes.
#[derive(Default)]
pub struct Registry {
    operations: Vec<Operation>,
    classes: Vec<Class>,
}

impl Registry {
    /// Create an empty registry. A test can register a subset of the operations.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a registry with every operation and class of every family.
    pub fn standard() -> Self {
        let mut registry = Self::new();
        crate::ops::register(&mut registry);
        registry
    }

    /// Borrow the process-wide [`Registry::standard`] registry. The first use builds it.
    ///
    /// One build costs about n*n/2 name comparisons for n registered names, because each
    /// registration checks all earlier names. Native callable objects dispatch through the
    /// registry at every call, so one shared build saves one build per call. The registry holds
    /// only static metadata and function pointers, so all threads can share it.
    pub fn shared() -> &'static Self {
        static SHARED: OnceLock<Registry> = OnceLock::new();
        SHARED.get_or_init(Self::standard)
    }

    /// Return whether the registered class `class` has a method named `method`.
    /// A getter is not a method. An unregistered class has no methods.
    pub fn has_method(&self, class: &str, method: &str) -> bool {
        self.classes
            .iter()
            .find(|entry| entry.name == class)
            .is_some_and(|entry| entry.methods.iter().any(|entry| entry.name == method))
    }

    /// Add one operation.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when an operation or class already has the name, or for a malformed
    /// signature (see [`Args::bind`]).
    pub fn register_operation(&mut self, operation: Operation) -> BridgeResult<()> {
        if self
            .operations
            .iter()
            .any(|entry| entry.name == operation.name)
            || self
                .classes
                .iter()
                .any(|entry| entry.name == operation.name)
        {
            return Err(BridgeError::invalid(format!(
                "duplicate registry name: {}",
                operation.name
            )));
        }
        check_params(operation.params)?;
        self.operations.push(operation);
        Ok(())
    }

    /// Add one class and its handlers.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when an operation or class already has the name, when two members of the
    /// class share a name, or for a malformed constructor or method signature (see [`Args::bind`]).
    pub fn register_class(&mut self, class: Class) -> BridgeResult<()> {
        if self.classes.iter().any(|entry| entry.name == class.name)
            || self.operations.iter().any(|entry| entry.name == class.name)
        {
            return Err(BridgeError::invalid(format!(
                "duplicate registry name: {}",
                class.name
            )));
        }
        if let Some(constructor) = &class.constructor {
            check_params(constructor.params)?;
        }
        for (index, method) in class.methods.iter().enumerate() {
            check_params(method.params)?;
            if class.methods[..index]
                .iter()
                .any(|other| other.name == method.name)
                || class
                    .getters
                    .iter()
                    .any(|getter| getter.name == method.name)
            {
                return Err(BridgeError::invalid(format!(
                    "duplicate class member: {}.{}",
                    class.name, method.name
                )));
            }
        }
        for (index, getter) in class.getters.iter().enumerate() {
            if class.getters[..index]
                .iter()
                .any(|other| other.name == getter.name)
            {
                return Err(BridgeError::invalid(format!(
                    "duplicate class member: {}.{}",
                    class.name, getter.name
                )));
            }
        }
        self.classes.push(class);
        Ok(())
    }

    /// List the families of the operations and public constructors, sorted and without repeats.
    /// A factory-only class adds no family; its factory operations do.
    pub fn families(&self) -> Vec<&'static str> {
        let mut names: Vec<_> = self
            .operations
            .iter()
            .map(|operation| operation.family)
            .chain(self.classes.iter().filter_map(|class| {
                class
                    .constructor
                    .as_ref()
                    .map(|constructor| constructor.family)
            }))
            .collect();
        names.sort_unstable();
        names.dedup();
        names
    }

    /// Check that `family` has a registered handler.
    ///
    /// # Errors
    ///
    /// `Unsupported` when no operation or public constructor has this family.
    pub fn require_family(&self, family: &str) -> BridgeResult<()> {
        if self.families().contains(&family) {
            Ok(())
        } else {
            Err(BridgeError::new(
                ErrorKind::Unsupported,
                format!("native family is not registered: {family}"),
            ))
        }
    }

    /// Bind `input` and run the operation `name`.
    ///
    /// `input` is the call record of [`Args::bind`]. A panic in the handler becomes an error.
    /// Numerical status stays in the result value.
    ///
    /// # Errors
    ///
    /// - `Unsupported` for an unregistered name. The message lists the registered families.
    /// - The binding errors of [`Args::bind`].
    /// - `CallbackFailed` after a host callback failure, with the first host message (see
    ///   [the error module](crate::error)).
    /// - The error of the handler, or `Panic` for a panic in it.
    /// - The errors of [`Value::validate`] for the result.
    pub fn call(&self, name: &str, input: &Value) -> BridgeResult<CallOutput> {
        let operation = self
            .operations
            .iter()
            .find(|operation| operation.name == name)
            .ok_or_else(|| self.unregistered("operation", name))?;
        let args = Args::bind_registered(operation.params, input)?;
        invoke(|context| (operation.run)(&args, context))
    }

    /// Construct an object of the class `name` with its public constructor.
    ///
    /// # Errors
    ///
    /// - `Unsupported` for an unregistered class.
    /// - `InvalidInput` for a factory-only class. Call its factory operation instead.
    /// - The errors of [`Registry::call`] for the constructor call.
    /// - `Type` when the constructor returns no object, or an object of another class.
    pub fn new_object(&self, name: &str, input: &Value) -> BridgeResult<ObjectOutput> {
        let class = self
            .classes
            .iter()
            .find(|class| class.name == name)
            .ok_or_else(|| self.unregistered("class", name))?;
        let constructor = class.constructor.as_ref().ok_or_else(|| {
            BridgeError::invalid("class has no public constructor; use a registered factory")
        })?;
        let args = Args::bind_registered(constructor.params, input)?;
        let output = invoke(|context| (constructor.run)(&args, context))?;
        let object = output.value.as_object()?.clone();
        if object.class() != name {
            return Err(BridgeError::type_error(format!(
                "constructor {name} returned class {}",
                object.class()
            )));
        }
        Ok(ObjectOutput {
            object,
            warnings: output.warnings,
        })
    }

    /// Call the method or getter `name` of `object`. A getter takes no arguments.
    ///
    /// # Errors
    ///
    /// - `WrongThread` outside the owner thread of the object.
    /// - `Unsupported` for an unregistered class or member.
    /// - The errors of [`Registry::call`] for the member call.
    pub fn call_method(
        &self,
        object: &ObjectRef,
        name: &str,
        input: &Value,
    ) -> BridgeResult<CallOutput> {
        object.check_thread()?;
        let class = self
            .classes
            .iter()
            .find(|class| class.name == object.class())
            .ok_or_else(|| self.unregistered("class", object.class()))?;
        if let Some(method) = class.methods.iter().find(|method| method.name == name) {
            let args = Args::bind_registered(method.params, input)?;
            return invoke(|context| (method.run)(object, &args, context));
        }
        if let Some(getter) = class.getters.iter().find(|getter| getter.name == name) {
            Args::bind_registered(&[], input)?;
            return invoke(|context| (getter.get)(object, context));
        }
        Err(BridgeError::new(
            ErrorKind::Unsupported,
            format!("class member is not registered: {}.{name}", class.name),
        ))
    }

    /// Describe the registered operations and classes as a [`Value`] tree.
    ///
    /// The record has the schema `designopt.bridge.registry/1`. It holds the version, the thread
    /// contract, the families, and the operations and classes sorted by name, each with its
    /// documentation and parameters. A factory-only class has `None` for `constructor` and
    /// `family`. The tree holds no object or callback.
    pub fn describe(&self) -> Value {
        let mut operations: Vec<_> = self.operations.iter().collect();
        operations.sort_unstable_by_key(|operation| operation.name);
        let mut classes: Vec<_> = self.classes.iter().collect();
        classes.sort_unstable_by_key(|class| class.name);
        Value::Record(vec![
            (
                "schema".into(),
                Value::Text("designopt.bridge.registry/1".into()),
            ),
            (
                "version".into(),
                Value::Text(env!("CARGO_PKG_VERSION").into()),
            ),
            (
                "thread_contract".into(),
                Value::Text("owner_thread_affine_objects_and_callbacks".into()),
            ),
            (
                "families".into(),
                Value::List(
                    self.families()
                        .into_iter()
                        .map(|name| Value::Text(name.into()))
                        .collect(),
                ),
            ),
            (
                "operations".into(),
                Value::List(operations.into_iter().map(describe_operation).collect()),
            ),
            (
                "classes".into(),
                Value::List(
                    classes
                        .into_iter()
                        .map(|class| {
                            Value::Record(vec![
                                ("name".into(), Value::Text(class.name.into())),
                                ("doc".into(), Value::Text(class.doc.into())),
                                (
                                    "family".into(),
                                    class
                                        .constructor
                                        .as_ref()
                                        .map(|constructor| Value::Text(constructor.family.into()))
                                        .unwrap_or(Value::None),
                                ),
                                (
                                    "constructor".into(),
                                    class
                                        .constructor
                                        .as_ref()
                                        .map(describe_operation)
                                        .unwrap_or(Value::None),
                                ),
                                (
                                    "methods".into(),
                                    Value::List(
                                        class
                                            .methods
                                            .iter()
                                            .map(|method| {
                                                Value::Record(vec![
                                                    (
                                                        "name".into(),
                                                        Value::Text(method.name.into()),
                                                    ),
                                                    ("doc".into(), Value::Text(method.doc.into())),
                                                    (
                                                        "params".into(),
                                                        describe_params(method.params),
                                                    ),
                                                ])
                                            })
                                            .collect(),
                                    ),
                                ),
                                (
                                    "getters".into(),
                                    Value::List(
                                        class
                                            .getters
                                            .iter()
                                            .map(|getter| {
                                                Value::Record(vec![
                                                    (
                                                        "name".into(),
                                                        Value::Text(getter.name.into()),
                                                    ),
                                                    ("doc".into(), Value::Text(getter.doc.into())),
                                                    ("params".into(), Value::List(Vec::new())),
                                                ])
                                            })
                                            .collect(),
                                    ),
                                ),
                            ])
                        })
                        .collect(),
                ),
            ),
        ])
    }

    /// Build the `Unsupported` error of a missing registration. It lists the registered families.
    fn unregistered(&self, kind: &str, name: &str) -> BridgeError {
        BridgeError::new(
            ErrorKind::Unsupported,
            format!(
                "native {kind} is not registered: {name}; registered families: {}",
                self.families().join(", ")
            ),
        )
    }
}

/// Run one handler with a fresh call context, catch its panic, and apply host failure precedence.
/// Host evidence merges before native evidence, so the host fields win and native fields are kept.
/// A native panic after a host failure becomes `native_panic` evidence.
fn invoke(run: impl FnOnce(&mut CallContext) -> BridgeResult<Value>) -> BridgeResult<CallOutput> {
    let mut context = CallContext::new();
    let outcome = catch_unwind(AssertUnwindSafe(|| run(&mut context)));
    let native_panicked = outcome.is_err();
    let result = outcome
        .map_err(BridgeError::from_panic)
        .and_then(|result| result)
        .map_err(BridgeError::into_checked);
    if let Some(first) = context.failure_latch.first() {
        let native_error = result.err();
        let native_details = native_error
            .as_ref()
            .and_then(|error| error.details.as_deref());
        let mut details = merge_details(first.details.as_deref(), native_details)?;
        if native_panicked && let Some(error) = native_error {
            let panic_details = PlainValue::Record(vec![
                (
                    "schema".into(),
                    PlainValue::Text(crate::ERROR_DETAILS_SCHEMA.into()),
                ),
                (
                    "native_panic".into(),
                    PlainValue::Record(vec![("message".into(), PlainValue::Text(error.message))]),
                ),
            ]);
            details = merge_details(details.as_deref(), Some(&panic_details))?;
        }
        return Err(BridgeError {
            kind: ErrorKind::CallbackFailed,
            message: first.message,
            details,
        }
        .into_checked());
    }
    let value = result?;
    value.validate()?;
    Ok(CallOutput {
        value,
        warnings: context.warnings,
    })
}

/// Describe parameters in declaration order. A default appears only as its `default_doc` text.
fn describe_params(params: &[Param]) -> Value {
    Value::List(
        params
            .iter()
            .map(|param| {
                Value::Record(vec![
                    ("name".into(), Value::Text(param.name.into())),
                    ("kind".into(), Value::Text(param.kind.name())),
                    ("required".into(), Value::Bool(param.required)),
                    ("keyword_only".into(), Value::Bool(param.keyword_only)),
                    (
                        "default_doc".into(),
                        param
                            .default_doc
                            .map(|doc| Value::Text(doc.into()))
                            .unwrap_or(Value::None),
                    ),
                ])
            })
            .collect(),
    )
}

/// Describe a free operation or class constructor with the same metadata shape.
fn describe_operation(operation: &Operation) -> Value {
    Value::Record(vec![
        ("name".into(), Value::Text(operation.name.into())),
        ("family".into(), Value::Text(operation.family.into())),
        ("doc".into(), Value::Text(operation.doc.into())),
        ("params".into(), describe_params(operation.params)),
    ])
}
