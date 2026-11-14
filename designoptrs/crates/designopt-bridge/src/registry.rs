//! Named native operations, native classes, and machine-readable descriptions.
//!
//! Handlers own conversion and numerical decisions. The registry owns binding,
//! callback failure precedence, panic isolation, and exact class dispatch.

use crate::args::check_params;
use crate::error::merge_details;
use crate::{
    Args, BridgeError, BridgeResult, CallScope, ErrorKind, FailureLatch, ObjectRef, Param,
    PlainValue, ScopeServices, Value,
};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::OnceLock;

/// One warning emitted during a completed call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Warning {
    pub category: String,
    pub message: String,
}

/// Per-call state shared by all family callbacks and warnings. Never share between outer calls.
#[derive(Default)]
pub struct CallContext {
    pub failure_latch: FailureLatch,
    pub warnings: Vec<Warning>,
}

impl CallContext {
    /// Create a fresh operation context with an empty failure latch and warnings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a warning category and message for the foreign caller.
    pub fn warn(&mut self, category: impl Into<String>, message: impl Into<String>) {
        self.warnings.push(Warning {
            category: category.into(),
            message: message.into(),
        });
    }

    /// Create one callback scope with this call's latch and optional counted native probes.
    /// The returned scope does not borrow the context, so a native callback can retain a latch clone.
    pub fn callback_scope<'a>(&self, services: Option<&'a mut dyn ScopeServices>) -> CallScope<'a> {
        CallScope::new(self.failure_latch.clone(), services)
    }
}

/// A completed call and its ordered warnings. Native convergence fields remain in value.
#[derive(Debug)]
pub struct CallOutput {
    pub value: Value,
    pub warnings: Vec<Warning>,
}

/// A constructed native object and its ordered warnings.
#[derive(Debug)]
pub struct ObjectOutput {
    pub object: ObjectRef,
    pub warnings: Vec<Warning>,
}

/// A free operation handler. Family handlers perform the native call.
pub type OperationFn = fn(&Args, &mut CallContext) -> BridgeResult<Value>;
/// A method handler. The registered type owner performs the checked native state borrow.
pub type MethodFn = fn(&ObjectRef, &Args, &mut CallContext) -> BridgeResult<Value>;
/// A property getter. The registered type owner performs the checked native state borrow.
pub type GetterFn = fn(&ObjectRef, &mut CallContext) -> BridgeResult<Value>;

/// A free operation's exact public name, metadata, signature, and native handler.
#[derive(Clone, Copy)]
pub struct Operation {
    pub name: &'static str,
    pub family: &'static str,
    pub doc: &'static str,
    pub params: &'static [Param],
    pub run: OperationFn,
}

/// A class method's exact public name, metadata, signature, and native handler.
#[derive(Clone, Copy)]
pub struct Method {
    pub name: &'static str,
    pub doc: &'static str,
    pub params: &'static [Param],
    pub run: MethodFn,
}

/// A read-only property. The foreign method API calls it with no arguments.
#[derive(Clone, Copy)]
pub struct Getter {
    pub name: &'static str,
    pub doc: &'static str,
    pub get: GetterFn,
}

/// A registered native class with an optional public constructor.
/// Factory-only classes keep method and getter dispatch without inventing a constructor.
/// Options and result records remain ordinary Value::Record values.
#[derive(Clone, Copy)]
pub struct Class {
    pub name: &'static str,
    pub doc: &'static str,
    pub constructor: Option<Operation>,
    pub methods: &'static [Method],
    pub getters: &'static [Getter],
}

/// A registry of implemented operations and native classes. No unsupported stubs are inserted.
#[derive(Default)]
pub struct Registry {
    operations: Vec<Operation>,
    classes: Vec<Class>,
}

impl Registry {
    /// Create an empty registry. Family owners can register a subset for focused qualification.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register foundation and all compiled native family modules in fixed order.
    pub fn standard() -> Self {
        let mut registry = Self::new();
        crate::ops::register(&mut registry);
        registry
    }

    /// Borrow the process-wide standard registry. The first use builds it; later uses only read it.
    ///
    /// Output: the same registry that `standard` returns, shared by all threads.
    /// Each registration scans all earlier names, so one build costs about n*n/2 name comparisons
    /// for n registered names. Native callable objects dispatch through this registry at every call,
    /// so one shared build replaces one build per call. The registry holds only static metadata and
    /// handler function pointers. It holds no native object, callback, or per-call state.
    pub fn shared() -> &'static Self {
        static SHARED: OnceLock<Registry> = OnceLock::new();
        SHARED.get_or_init(Self::standard)
    }

    /// Return whether the registered class `class` has a method named `method`.
    /// Getters are not methods. An unregistered class has no methods.
    pub fn has_method(&self, class: &str, method: &str) -> bool {
        self.classes
            .iter()
            .find(|entry| entry.name == class)
            .is_some_and(|entry| entry.methods.iter().any(|entry| entry.name == method))
    }

    /// Add one implemented operation. Reject duplicate public names and malformed signatures.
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

    /// Add one native class and its handlers. Reject duplicate names, methods, getters, and parameters.
    /// Validate constructor parameters only when a public constructor is present.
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

    /// List implemented operation and public-constructor families, sorted by name.
    /// Factory-only classes contribute no inferred family; their registered factory operations do.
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

    /// Require an implemented family. Return Unsupported when it has no registered handlers.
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

    /// Bind and run an implemented operation. Catch panics and preserve the first host failure.
    /// The input must use the positional/keywords envelope. Numerical status stays in the result.
    /// Registration already checked every signature, so binding skips that check (`Args::bind_registered`).
    pub fn call(&self, name: &str, input: &Value) -> BridgeResult<CallOutput> {
        let operation = self
            .operations
            .iter()
            .find(|operation| operation.name == name)
            .ok_or_else(|| self.unregistered("operation", name))?;
        let args = Args::bind_registered(operation.params, input)?;
        invoke(|context| (operation.run)(&args, context))
    }

    /// Construct a registered class from bound arguments. Require an object of that exact class.
    /// Return InvalidInput for a factory-only class. Call its registered factory operation instead.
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

    /// Call a method or no-argument getter through the object's registered class.
    /// Handlers borrow exact native types; no method is dispatched by unchecked state casts.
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

    /// Describe only implemented handlers as an ordered Value tree in schema version 1.
    /// Description data contains no objects or callbacks.
    /// Factory-only classes have None for constructor and its derived family metadata.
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

    /// Explain a missing registration without claiming that known scope has been implemented.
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

/// Isolate panic payloads before applying first-host-failure precedence.
/// Merge host evidence before native evidence, so first fields win without losing partial native work.
/// Replace malformed evidence with checked rejection text. Record a later caught native panic as plain evidence.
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

/// Describe parameter metadata in declaration order without materializing runtime defaults.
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
