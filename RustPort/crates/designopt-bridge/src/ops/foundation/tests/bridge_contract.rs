//! Focused behavior checks for the safe bridge. Root runs these after integration.

use crate::{
    Args, BridgeError, BridgeResult, CallContext, CallScope, CallbackCell, Class, ErrorKind,
    FailureLatch, Getter, HostCallback, HostFailure, Method, ObjectCell, ObjectRef, Operation,
    Param, ParamKind, Registry, ScopeServices, Value,
};
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;

/// Form the public positional argument envelope from owned values.
fn positional(values: Vec<Value>) -> Value {
    Value::Record(vec![("positional".into(), Value::List(values))])
}

/// Preserve None, signed zero, infinities, and a NaN payload through identity and plain transfer.
#[test]
fn identity_keeps_absence_and_real_bits() -> BridgeResult<()> {
    let mut registry = Registry::new();
    super::register(&mut registry);
    let absent = registry.call("_bridge_identity", &positional(vec![Value::None]))?;
    assert!(matches!(absent.value, Value::None));
    let bits = [
        0x8000_0000_0000_0000,
        0x7ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
        0x7ff8_0000_0000_1234,
    ];
    for pattern in bits {
        let input = Value::Real(f64::from_bits(pattern));
        let copied = Value::from(input.to_plain()?);
        let result = registry.call("_bridge_identity", &positional(vec![copied]))?;
        assert_eq!(result.value.as_real()?.to_bits(), pattern);
    }
    let array = Value::real_array(vec![2], vec![-0.0, f64::from_bits(bits[3])])?;
    let result = registry.call("_bridge_identity", &positional(vec![array]))?;
    let (shape, values) = result.value.as_real_array()?;
    assert_eq!(shape, &[2]);
    assert_eq!(values[0].to_bits(), bits[0]);
    assert_eq!(values[1].to_bits(), bits[3]);
    Ok(())
}

/// Reject Boolean numeric controls, floating integers, duplicate arguments, and unknown options.
#[test]
fn argument_binding_rejects_lossy_controls() -> BridgeResult<()> {
    static PARAMS: &[Param] = &[
        Param {
            name: "count",
            kind: ParamKind::UInt,
            required: true,
            keyword_only: false,
            default_doc: None,
        },
        Param {
            name: "step",
            kind: ParamKind::Real,
            required: false,
            keyword_only: true,
            default_doc: Some("1.0"),
        },
    ];
    assert_eq!(
        Value::Bool(true).as_real().unwrap_err().kind,
        ErrorKind::Type
    );
    assert_eq!(
        Value::Real(2.0).as_uint().unwrap_err().kind,
        ErrorKind::Type
    );
    assert_eq!(
        Value::Int(-1).as_uint().unwrap_err().kind,
        ErrorKind::InvalidInput
    );
    assert_eq!(
        Value::UInt(u64::MAX).as_int().unwrap_err().kind,
        ErrorKind::InvalidInput
    );
    let args = Args::bind(PARAMS, &positional(vec![Value::UInt(2)]))?;
    assert_eq!(args.unsigned("count")?, 2);
    assert!(args.get("step").is_none());
    let duplicate = Value::Record(vec![
        ("positional".into(), Value::List(vec![Value::UInt(2)])),
        (
            "keywords".into(),
            Value::Record(vec![("count".into(), Value::UInt(3))]),
        ),
    ]);
    assert!(Args::bind(PARAMS, &duplicate).is_err());
    assert!(Args::bind(PARAMS, &positional(vec![Value::UInt(2), Value::Real(1.0)])).is_err());
    let options = Value::Record(vec![("invented".into(), Value::Bool(true))]);
    assert_eq!(
        Args::options(&options, "point", &["max_iterations"])
            .unwrap_err()
            .message,
        "unknown point option: invented"
    );
    assert!(
        Value::record(vec![
            ("same".into(), Value::None),
            ("same".into(), Value::None)
        ])
        .is_err()
    );
    assert!(Value::real_array(vec![2], vec![0.0]).is_err());
    Ok(())
}

/// Count actual host calls while always returning one stable failure message.
struct FailingHost {
    calls: Rc<Cell<usize>>,
}

impl HostCallback for FailingHost {
    /// Count this invocation and fail. No numerical arguments are needed.
    fn call(&self, _args: &Value, _scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        self.calls.set(self.calls.get() + 1);
        Err(HostFailure::new("original host failure"))
    }
    /// Keep this test callback on its owner thread.
    fn thread_safe(&self) -> bool {
        false
    }
}

/// Suppress later host calls and restore the first failure even when a native handler swallows it.
#[test]
fn callback_failure_stays_first_and_stops_host_calls() -> BridgeResult<()> {
    let calls = Rc::new(Cell::new(0));
    let callback = CallbackCell::new(FailingHost {
        calls: calls.clone(),
    });
    let latch = FailureLatch::new();
    let mut first_scope = CallScope::new(latch.clone(), None);
    assert_eq!(
        callback
            .call(&Value::List(vec![]), &mut first_scope)
            .unwrap_err()
            .message,
        "original host failure"
    );
    let mut later_scope = CallScope::new(latch.clone(), None);
    assert_eq!(
        callback
            .call(&Value::List(vec![]), &mut later_scope)
            .unwrap_err()
            .message,
        "host callback already failed"
    );
    assert_eq!(calls.get(), 1);
    assert_eq!(
        latch.capture(HostFailure::new("later failure")).message,
        "original host failure"
    );

    /// Model native error translation without numerical work.
    fn swallowed_failure(_args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
        context
            .failure_latch
            .capture(HostFailure::new("original host failure"));
        Ok(Value::None)
    }
    let mut registry = Registry::new();
    registry.register_operation(Operation {
        name: "swallow",
        family: "test",
        doc: "Exercise callback failure precedence.",
        params: &[],
        run: swallowed_failure,
    })?;
    let error = registry.call("swallow", &positional(vec![])).unwrap_err();
    assert_eq!(error.kind, ErrorKind::CallbackFailed);
    assert_eq!(error.message, "original host failure");
    Ok(())
}

/// Reject same-object reentry and wrong native types; preserve poison after an isolated panic.
#[test]
fn native_object_borrows_reject_reentry_and_poison() -> BridgeResult<()> {
    /// Exercise hostile panic-payload destruction without global state.
    struct PanickingPayload;
    impl Drop for PanickingPayload {
        /// Panic during destruction so bridge panic translation must isolate this second unwind.
        fn drop(&mut self) {
            panic!("panic payload destructor failed");
        }
    }
    let translated = BridgeError::from_panic(Box::new(PanickingPayload));
    assert_eq!(translated.kind, ErrorKind::Panic);
    assert_eq!(translated.message, "Rust panic with a non-text payload");
    let object = ObjectCell::new("test_object", 7u64);
    object.with::<u64, _>(|value| {
        assert_eq!(*value, 7);
        assert_eq!(
            object.with::<u64, _>(|_| Ok(())).unwrap_err().kind,
            ErrorKind::Busy
        );
        Ok(())
    })?;
    assert_eq!(
        object.with::<String, _>(|_| Ok(())).unwrap_err().kind,
        ErrorKind::Type
    );
    let caught = catch_unwind(AssertUnwindSafe(|| {
        let _ = object.with_mut::<u64, ()>(|_| panic!("object panic"));
    }));
    assert!(caught.is_err());
    assert_eq!(
        object.with::<u64, _>(|_| Ok(())).unwrap_err().kind,
        ErrorKind::Panic
    );
    Ok(())
}

/// Keep factory objects usable without inventing constructors or constructor-family metadata.
#[test]
fn factory_only_class_keeps_methods_and_getters() -> BridgeResult<()> {
    /// Create one factory-only text object from its required label.
    fn make_factory_label(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
        Ok(Value::Object(ObjectCell::new(
            "FactoryLabel",
            args.text("label")?.to_owned(),
        )))
    }

    /// Create one publicly constructible text object from its required label.
    fn make_public_label(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
        Ok(Value::Object(ObjectCell::new(
            "PublicLabel",
            args.text("label")?.to_owned(),
        )))
    }

    /// Replace the object's native text state with the required label and return None.
    fn replace_label(
        object: &ObjectRef,
        args: &Args,
        _context: &mut CallContext,
    ) -> BridgeResult<Value> {
        object.with_mut::<String, _>(|label| {
            *label = args.text("label")?.to_owned();
            Ok(Value::None)
        })
    }

    /// Return an owned text copy of the object's checked native state.
    fn read_label(object: &ObjectRef, _context: &mut CallContext) -> BridgeResult<Value> {
        object.with::<String, _>(|label| Ok(Value::Text(label.clone())))
    }

    static LABEL_PARAMS: &[Param] = &[Param {
        name: "label",
        kind: ParamKind::Text,
        required: true,
        keyword_only: false,
        default_doc: None,
    }];
    static METHODS: &[Method] = &[Method {
        name: "replace",
        doc: "Replace the native label.",
        params: LABEL_PARAMS,
        run: replace_label,
    }];
    static GETTERS: &[Getter] = &[Getter {
        name: "label",
        doc: "Return the native label.",
        get: read_label,
    }];

    let mut registry = Registry::new();
    registry.register_class(Class {
        name: "FactoryLabel",
        doc: "A text object returned only by a registered factory.",
        constructor: None,
        methods: METHODS,
        getters: GETTERS,
    })?;
    assert!(registry.families().is_empty());
    let empty = positional(vec![]);
    let error = registry.new_object("FactoryLabel", &empty).unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidInput);
    assert_eq!(
        error.message,
        "class has no public constructor; use a registered factory"
    );

    registry.register_operation(Operation {
        name: "make_factory_label",
        family: "factory_native",
        doc: "Create a factory-only label.",
        params: LABEL_PARAMS,
        run: make_factory_label,
    })?;
    registry.register_class(Class {
        name: "PublicLabel",
        doc: "A text object with a public constructor.",
        constructor: Some(Operation {
            name: "PublicLabel",
            family: "public_native",
            doc: "Construct a public label.",
            params: LABEL_PARAMS,
            run: make_public_label,
        }),
        methods: METHODS,
        getters: GETTERS,
    })?;
    assert_eq!(registry.families(), vec!["factory_native", "public_native"]);
    registry.require_family("factory_native")?;

    let made = registry.call(
        "make_factory_label",
        &positional(vec![Value::Text("initial".into())]),
    )?;
    let factory_object = made.value.as_object()?;
    registry.call_method(
        factory_object,
        "replace",
        &positional(vec![Value::Text("updated".into())]),
    )?;
    assert_eq!(
        registry
            .call_method(factory_object, "label", &empty)?
            .value
            .as_text()?,
        "updated"
    );
    let public = registry.new_object(
        "PublicLabel",
        &positional(vec![Value::Text("public".into())]),
    )?;
    assert_eq!(
        registry
            .call_method(&public.object, "label", &empty)?
            .value
            .as_text()?,
        "public"
    );

    let description = registry.describe();
    let classes = description
        .field("classes")?
        .expect("description contains classes")
        .as_list()?;
    assert_eq!(
        classes[0].field("name")?.expect("class name").as_text()?,
        "FactoryLabel"
    );
    assert!(matches!(
        classes[0].field("constructor")?,
        Some(Value::None)
    ));
    assert!(matches!(classes[0].field("family")?, Some(Value::None)));
    let constructor = classes[1]
        .field("constructor")?
        .expect("public constructor descriptor");
    assert_eq!(
        constructor
            .field("name")?
            .expect("constructor name")
            .as_text()?,
        "PublicLabel"
    );
    Ok(())
}

/// Return the raw input from one explicitly named service.
struct EchoService;

impl ScopeServices for EchoService {
    /// Echo one raw typed input; reject every unknown service.
    fn request(&mut self, service: &str, args: &Value) -> BridgeResult<Value> {
        if service == "echo" {
            Ok(args.clone())
        } else {
            Err(BridgeError::new(
                ErrorKind::Unsupported,
                "unknown test service",
            ))
        }
    }
}

/// Request a raw None value through the active native service adapter.
struct ProbeHost;

impl HostCallback for ProbeHost {
    /// Request one probe and return its typed result; convert test transport errors into host failures.
    fn call(&self, _args: &Value, scope: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        scope
            .request("echo", &Value::None)
            .map_err(|error| HostFailure::new(error.message))
    }
    /// Keep this test callback on its owner thread.
    fn thread_safe(&self) -> bool {
        false
    }
}

/// Permit counted probes only during one invocation, then reject scope use and reuse.
#[test]
fn callback_scope_expires_and_counts_raw_requests() -> BridgeResult<()> {
    let callback = CallbackCell::new(ProbeHost);
    let mut service = EchoService;
    let mut scope = CallScope::new(FailureLatch::new(), Some(&mut service));
    assert_eq!(
        scope.request("echo", &Value::None).unwrap_err().kind,
        ErrorKind::AbiMisuse
    );
    assert!(matches!(
        callback.call(&Value::List(vec![]), &mut scope)?,
        Value::None
    ));
    assert_eq!(scope.request_counts(), &[("echo".into(), 1)]);
    assert!(!scope.is_active());
    assert_eq!(
        scope.request("echo", &Value::None).unwrap_err().kind,
        ErrorKind::AbiMisuse
    );
    assert_eq!(
        callback
            .call(&Value::List(vec![]), &mut scope)
            .unwrap_err()
            .kind,
        ErrorKind::AbiMisuse
    );
    Ok(())
}
