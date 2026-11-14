//! Additional revision-2 behavior fixtures. Root executes after coherent integration.
use super::*;
use designopt_bridge::{
    Args, BridgeError, CallContext, Class, ERROR_DETAILS_SCHEMA, ErrorKind, Method, ObjectRef,
    PlainValue, Registry,
};

struct ObjectProbeState {
    callback: designopt_bridge::CallbackRef,
    earlier_host_failure: bool,
}
struct ObjectPanicService;
impl ScopeServices for ObjectPanicService {
    /// Panic in a native service while an ObjectCell mutable borrow is held.
    fn request(&mut self, _service: &str, _args: &Value) -> BridgeResult<Value> {
        panic!("native object probe panic")
    }
}

/// Borrow the native object during the callback so a deferred panic must poison it.
fn request_through_object(
    object: &ObjectRef,
    _args: &Args,
    context: &mut CallContext,
) -> BridgeResult<Value> {
    object.with_mut::<ObjectProbeState, _>(|state| {
        let mut service = ObjectPanicService;
        let mut scope = context.callback_scope(Some(&mut service));
        if state.earlier_host_failure {
            // Capture an original failure inside the native service, after the
            // outer callback begins. A later native panic must not replace it.
            struct EarlierFailureService {
                latch: FailureLatch,
            }
            impl ScopeServices for EarlierFailureService {
                /// Latch the first host identity, then panic in the same probe.
                fn request(&mut self, _service: &str, _args: &Value) -> BridgeResult<Value> {
                    self.latch.capture(designopt_bridge::HostFailure::new(
                        "earlier original host failure",
                    ));
                    panic!("later native object probe panic")
                }
            }
            let mut service = EarlierFailureService {
                latch: context.failure_latch.clone(),
            };
            let mut scope = context.callback_scope(Some(&mut service));
            return state.callback.call(Value::List(Vec::new()), &mut scope);
        }
        state.callback.call(Value::List(Vec::new()), &mut scope)
    })
}

/// Create a local registry with one genuine object method, without numerical work.
fn object_registry() -> Registry {
    const METHODS: &[Method] = &[Method {
        name: "probe",
        doc: "Call a counted native probe during a host callback.",
        params: &[],
        run: request_through_object,
    }];
    let mut registry = Registry::new();
    registry
        .register_class(Class {
            name: "ObjectProbe",
            doc: "Native state for panic propagation tests.",
            constructor: None,
            methods: METHODS,
            getters: &[],
        })
        .unwrap();
    registry
}

/// A swallowed scope panic crosses the owning native object borrow before conversion.
#[test]
fn swallowed_native_probe_panic_poisoning_survives_object_method_return() {
    let _fixture = Fixture::new();
    let (value, _, _, _) = callback(4);
    let Value::Callback(callback) = Value::clone(&copy_value(value.0).unwrap()) else {
        panic!("expected callback")
    };
    let object = ObjectCell::new(
        "ObjectProbe",
        ObjectProbeState {
            callback,
            earlier_host_failure: false,
        },
    );
    let before = status::PANICS.load(Ordering::Relaxed);
    let registry = object_registry();
    let args = Value::Record(Vec::new());
    let first = registry.call_method(&object, "probe", &args).unwrap_err();
    assert_eq!(first.kind, ErrorKind::Panic);
    assert_eq!(first.message, "native object probe panic");
    assert_eq!(status::PANICS.load(Ordering::Relaxed), before + 1);
    let later = registry.call_method(&object, "probe", &args).unwrap_err();
    assert_eq!(later.kind, ErrorKind::Panic);
    assert!(later.message.contains("poisoned"));
    let _ = adapter::fault(later);
    assert_eq!(status::PANICS.load(Ordering::Relaxed), before + 1);
}

/// Earlier host identity wins, while a later deferred native panic still poisons the object.
#[test]
fn earlier_host_failure_survives_deferred_native_panic_and_object_poisoning() {
    let _fixture = Fixture::new();
    let (value, _, _, _) = callback(4);
    let Value::Callback(callback) = Value::clone(&copy_value(value.0).unwrap()) else {
        panic!("expected callback")
    };
    let object = ObjectCell::new(
        "ObjectProbe",
        ObjectProbeState {
            callback,
            earlier_host_failure: true,
        },
    );
    let error = object_registry()
        .call_method(&object, "probe", &Value::Record(Vec::new()))
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::CallbackFailed);
    assert_eq!(error.message, "earlier original host failure");
    assert_eq!(
        object
            .with::<ObjectProbeState, _>(|_| Ok(()))
            .unwrap_err()
            .kind,
        ErrorKind::Panic
    );
}

/// Identity exhaustion never wraps or reissues an identifier. Use only a local allocator fixture.
#[test]
fn exhausted_identity_space_stays_exhausted() {
    let counter = AtomicUsize::new(usize::MAX - 1);
    assert_eq!(handles::reserve_identity(&counter).unwrap(), usize::MAX - 1);
    assert_eq!(
        handles::reserve_identity(&counter).unwrap_err().kind,
        status::ABI_MISUSE
    );
    assert_eq!(
        handles::reserve_identity(&counter).unwrap_err().kind,
        status::ABI_MISUSE
    );
    assert_eq!(counter.load(Ordering::Relaxed), usize::MAX);
    assert_eq!(
        handles::reserve_identity(&AtomicUsize::new(0))
            .unwrap_err()
            .kind,
        status::ABI_MISUSE
    );
}

/// Invalid UTF-8 still consumes an owned insertion item after key validation returns an error.
#[test]
fn invalid_record_key_consumes_the_owned_item_once() {
    let _fixture = Fixture::new();
    let destination = ValueHandle::native(Value::Record(Vec::new()));
    let (item, _, releases, _) = callback(3);
    let invalid_key = [0xff_u8];
    assert_eq!(
        // SAFETY: invalid_key is one initialized stack byte, live for this call.
        // destination and item own distinct tokens; into_raw transfers item on failure too.
        unsafe {
            dopt_value_record_insert(
                destination.0,
                invalid_key.as_ptr().cast(),
                invalid_key.len(),
                item.into_raw(),
                ptr::null_mut(),
            )
        },
        status::INVALID_INPUT
    );
    assert_eq!(releases.load(Ordering::Relaxed), 1);
}

/// Return checked pure evidence containing unavailable fields and nonfinite real bits.
fn detailed_error() -> BridgeError {
    BridgeError::new(ErrorKind::Evaluation, "native evaluation failed")
        .with_details(PlainValue::Record(vec![
            (
                "schema".into(),
                PlainValue::Text(ERROR_DETAILS_SCHEMA.into()),
            ),
            ("unavailable_field".into(), PlainValue::None),
            ("case_id".into(), PlainValue::UInt(u64::MAX)),
            (
                "sample".into(),
                PlainValue::RealArray {
                    shape: vec![3],
                    data: vec![f64::from_bits(0x7ff8_0000_0000_0042), f64::INFINITY, -0.0],
                },
            ),
        ]))
        .unwrap()
}

/// Error details remain owned after error-free, preserving None and every real bit.
#[test]
fn typed_error_details_are_owned_pure_copies_and_preserve_real_bits() {
    let _fixture = Fixture::new();
    let mut raw_error = ptr::null_mut();
    assert_eq!(
        // SAFETY: raw_error is a writable stack slot without aliases. The
        // closure owns checked plain evidence and transfers no borrowed native state.
        unsafe { boundary(&mut raw_error, || Err(adapter::fault(detailed_error()))) },
        status::EVALUATION_ERROR
    );
    let error = ErrorHandle(raw_error);
    let mut details = ptr::null_mut();
    assert_eq!(
        // SAFETY: error owns the live source on this thread. details is a
        // distinct writable stack slot receiving its own clone before error is freed.
        unsafe { dopt_error_details(error.0, &mut details, ptr::null_mut()) },
        status::OK
    );
    let details = ValueHandle(details);
    drop(error);
    let value = Value::clone(&copy_value(details.0).unwrap());
    assert!(matches!(
        value.field("unavailable_field").unwrap(),
        Some(Value::None)
    ));
    assert!(matches!(
        value.field("case_id").unwrap(),
        Some(Value::UInt(u64::MAX))
    ));
    let Some(Value::RealArray { data, .. }) = value.field("sample").unwrap() else {
        panic!("expected sample")
    };
    assert_eq!(data[0].to_bits(), 0x7ff8_0000_0000_0042);
    assert_eq!(data[1].to_bits(), f64::INFINITY.to_bits());
    assert_eq!(data[2].to_bits(), (-0.0_f64).to_bits());
}

/// An error without evidence returns owned None; wrong-thread details access reads no payload.
#[test]
fn absent_error_details_and_wrong_thread_access_have_distinct_signals() {
    let _fixture = Fixture::new();
    let mut raw_error = ptr::null_mut();
    assert_eq!(
        // SAFETY: raw_error is a writable stack pointer slot. The closure owns
        // its message and holds no host callback, object, or borrowed input storage.
        unsafe { boundary(&mut raw_error, || Err(Fault::input("no evidence"))) },
        status::INVALID_INPUT
    );
    let error = ErrorHandle(raw_error);
    let mut details = ptr::null_mut();
    assert_eq!(
        // SAFETY: error stays live on its owner thread. details is a distinct
        // writable stack slot; the getter returns a separately owned None value.
        unsafe { dopt_error_details(error.0, &mut details, ptr::null_mut()) },
        status::OK
    );
    let details = ValueHandle(details);
    assert!(matches!(
        Value::clone(&copy_value(details.0).unwrap()),
        Value::None
    ));
    let key = error.0 as usize;
    let code = std::thread::spawn(move || {
        let mut output = ptr::null_mut();
        // SAFETY: The owner keeps the error live until join. The worker's
        // output is writable; owner metadata must reject before payload access.
        let code =
            unsafe { dopt_error_details(key as *const DoptError, &mut output, ptr::null_mut()) };
        assert!(output.is_null());
        code
    })
    .join()
    .unwrap();
    assert_eq!(code, status::WRONG_THREAD);
}

/// Detectable error-output alignment failure still clears every valid owned output slot.
#[test]
fn bad_error_output_alignment_does_not_leave_owned_outputs_uninitialized() {
    let _fixture = Fixture::new();
    let mut backing = [0_usize; 2];
    let bad_error = backing
        .as_mut_ptr()
        .cast::<u8>()
        .wrapping_add(1)
        .cast::<*mut DoptError>();
    let mut result = ptr::dangling_mut::<DoptValue>();
    let mut warnings = ptr::dangling_mut::<DoptValue>();
    let args = ValueHandle::native(Value::Record(Vec::new()));
    assert_eq!(
        // SAFETY: backing keeps bad_error's byte storage live. The guard rejects
        // its misalignment before dereference. args owns its live token; result and
        // warnings are distinct writable stack slots whose markers are never read through.
        unsafe {
            dopt_call(
                b"unused".as_ptr().cast(),
                6,
                args.0,
                &mut result,
                &mut warnings,
                bad_error,
            )
        },
        status::ABI_MISUSE
    );
    assert!(result.is_null());
    assert!(warnings.is_null());
}

/// Several retained references share one identity in the leak diagnostic.
#[test]
fn leaked_handles_counts_distinct_identities_not_reference_attempts() {
    let _fixture = Fixture::new();
    let object = adapter::StoredObject::new(ObjectCell::new("RetainedProbe", ()));
    let mut raw = ptr::null_mut();
    // SAFETY: raw is a writable local output that receives one owned object reference.
    unsafe {
        Pending::new(Kind::Object, object)
            .unwrap()
            .publish(&mut raw)
    }
    .unwrap();
    // SAFETY: raw is a live owner-thread object token.
    unsafe {
        assert_eq!(dopt_object_retain(raw), status::OK);
        assert_eq!(dopt_object_retain(raw), status::OK);
    }
    let before = status::LEAKED.load(Ordering::Relaxed);
    let key = raw as usize;
    std::thread::spawn(move || {
        for _ in 0..3 {
            assert_eq!(
                // SAFETY: The owner keeps all three references alive until join.
                // The worker passes only the identity; owner metadata rejects it before
                // reference-count changes or native payload access on this thread.
                unsafe { dopt_object_release(key as *mut DoptObject) },
                status::WRONG_THREAD
            );
        }
    })
    .join()
    .unwrap();
    assert_eq!(status::LEAKED.load(Ordering::Relaxed), before + 1);
    for _ in 0..3 {
        // SAFETY: The owner's three references remain live after rejected worker releases.
        assert_eq!(unsafe { dopt_object_release(raw) }, status::OK);
    }
}

struct ReturnedReleaseProbe {
    scope: usize,
    observed: Arc<AtomicI32>,
    panic_on_release: bool,
}
struct ReturningHost {
    observed: Arc<AtomicI32>,
    panic_on_release: bool,
    request_panic: bool,
}

/// A returned callback is never invoked by these fixtures.
///
/// # Safety
/// args/scope are borrowed for the call, and result is a writable output slot.
unsafe extern "C-unwind" fn unused_returned_invoke(
    _user: *mut c_void,
    _args: *const DoptValue,
    _scope: *mut DoptScope,
    _result: *mut *mut DoptValue,
) -> Status {
    status::OK
}

/// Observe whether the parent frame expired before returned callback storage drops.
///
/// # Safety
/// user identifies the single transferred ReturnedReleaseProbe Box.
unsafe extern "C-unwind" fn release_returned_probe(user: *mut c_void) {
    // SAFETY: Registration transferred this Box once; Host::drop releases it once.
    let probe = unsafe { Box::from_raw(user.cast::<ReturnedReleaseProbe>()) };
    // SAFETY: The token is never dereferenced directly. The guarded operation
    // must reject the expired frame before touching any native scope pointer.
    let code = unsafe {
        dopt_scope_set_message(probe.scope as *mut DoptScope, b"release".as_ptr().cast(), 7)
    };
    probe.observed.store(code, Ordering::Relaxed);
    if probe.panic_on_release {
        panic!("secondary returned-result destructor panic");
    }
}

/// Return a fresh owned callback, optionally after swallowing a native scope panic.
///
/// # Safety
/// user points to a live ReturningHost. scope is live during invoke; result is writable.
unsafe extern "C-unwind" fn return_owned_callback(
    user: *mut c_void,
    _args: *const DoptValue,
    scope: *mut DoptScope,
    result: *mut *mut DoptValue,
) -> Status {
    // SAFETY: The test transfers one ReturningHost Box that lives until release.
    let host = unsafe { &*user.cast::<ReturningHost>() };
    if host.request_panic {
        let arg = ValueHandle::native(Value::None);
        let mut ignored = ptr::null_mut();
        // SAFETY: The callback scope and argument are live, and ignored is writable.
        let code = unsafe {
            dopt_scope_request(
                scope,
                b"probe".as_ptr().cast(),
                5,
                arg.0,
                &mut ignored,
                ptr::null_mut(),
            )
        };
        assert_eq!(code, status::PANIC);
        // SAFETY: The same live but poisoned frame must reject another request.
        let later = unsafe {
            dopt_scope_request(
                scope,
                b"probe".as_ptr().cast(),
                5,
                arg.0,
                &mut ignored,
                ptr::null_mut(),
            )
        };
        assert_eq!(later, status::PANIC);
    }
    let probe = Box::new(ReturnedReleaseProbe {
        scope: scope as usize,
        observed: host.observed.clone(),
        panic_on_release: host.panic_on_release,
    });
    let descriptor = DoptCallback {
        struct_size: std::mem::size_of::<DoptCallback>() as u32,
        flags: 0,
        user_data: Box::into_raw(probe).cast(),
        invoke: Some(unused_returned_invoke),
        release: Some(release_returned_probe),
    };
    // SAFETY: The descriptor and result slot satisfy registration's storage contract.
    let registered = unsafe { dopt_value_new_callback(&descriptor, result, ptr::null_mut()) };
    if registered != status::OK {
        // SAFETY: Registration failure leaves the Box owned by this host trampoline.
        drop(unsafe { Box::from_raw(descriptor.user_data.cast::<ReturnedReleaseProbe>()) });
        return registered;
    }
    if host.request_panic {
        status::OK
    } else {
        status::CALLBACK_FAILED
    }
}

/// Release the one ReturningHost reference transferred by a successful registration.
///
/// # Safety
/// user identifies the sole Box<ReturningHost> transferred to this callback.
unsafe extern "C-unwind" fn release_returning_host(user: *mut c_void) {
    // SAFETY: The fixture transfers this Box exactly once to the C API.
    drop(unsafe { Box::from_raw(user.cast::<ReturningHost>()) });
}

/// Register a host that returns callback-valued storage for ordering and unwind tests.
fn returning_callback(
    panic_on_release: bool,
    request_panic: bool,
) -> (ValueHandle, Arc<AtomicI32>) {
    let observed = Arc::new(AtomicI32::new(-1));
    let host = Box::new(ReturningHost {
        observed: observed.clone(),
        panic_on_release,
        request_panic,
    });
    let descriptor = DoptCallback {
        struct_size: std::mem::size_of::<DoptCallback>() as u32,
        flags: 0,
        user_data: Box::into_raw(host).cast(),
        invoke: Some(return_owned_callback),
        release: Some(release_returning_host),
    };
    let mut output = ptr::null_mut();
    // SAFETY: descriptor is readable and output is a distinct writable slot.
    let code = unsafe { dopt_value_new_callback(&descriptor, &mut output, ptr::null_mut()) };
    if code != status::OK {
        // SAFETY: A failed registration leaves ownership with the host.
        unsafe { release_returning_host(descriptor.user_data) };
    }
    assert_eq!(code, status::OK);
    (ValueHandle(output), observed)
}

/// Returned host storage drops only after its callback scope has expired.
#[test]
fn returned_callback_release_cannot_reenter_the_expired_frame() {
    let _fixture = Fixture::new();
    let (value, observed) = returning_callback(false, false);
    let Value::Callback(callback) = Value::clone(&copy_value(value.0).unwrap()) else {
        panic!("expected callback")
    };
    let error = callback
        .call(
            Value::List(Vec::new()),
            &mut CallScope::new(FailureLatch::new(), None),
        )
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::CallbackFailed);
    assert_eq!(observed.load(Ordering::Relaxed), status::ABI_MISUSE);
}

/// A later returned-result destructor panic cannot replace an earlier native scope panic.
#[test]
fn secondary_result_destructor_panic_keeps_original_native_panic_and_object_poison() {
    let _fixture = Fixture::new();
    let (value, observed) = returning_callback(true, true);
    let Value::Callback(callback) = Value::clone(&copy_value(value.0).unwrap()) else {
        panic!("expected callback")
    };
    let object = ObjectCell::new(
        "ObjectProbe",
        ObjectProbeState {
            callback,
            earlier_host_failure: false,
        },
    );
    let before = status::PANICS.load(Ordering::Relaxed);
    let error = object_registry()
        .call_method(&object, "probe", &Value::Record(Vec::new()))
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::Panic);
    assert_eq!(error.message, "native object probe panic");
    assert_eq!(observed.load(Ordering::Relaxed), status::ABI_MISUSE);
    assert_eq!(status::PANICS.load(Ordering::Relaxed), before + 2);
    assert_eq!(
        object
            .with::<ObjectProbeState, _>(|_| Ok(()))
            .unwrap_err()
            .kind,
        ErrorKind::Panic
    );
}

/// A returned-result destructor panic cannot replace an earlier reported host failure.
#[test]
fn secondary_result_destructor_panic_keeps_first_host_failure_kind() {
    let _fixture = Fixture::new();
    let (value, observed) = returning_callback(true, false);
    let Value::Callback(callback) = Value::clone(&copy_value(value.0).unwrap()) else {
        panic!("expected callback")
    };
    let latch = FailureLatch::new();
    let error = callback
        .call(
            Value::List(Vec::new()),
            &mut CallScope::new(latch.clone(), None),
        )
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::CallbackFailed);
    assert_eq!(latch.first().unwrap().message, "host callback failed");
    assert_eq!(observed.load(Ordering::Relaxed), status::ABI_MISUSE);
}

struct DetailedService;
impl ScopeServices for DetailedService {
    /// Return a checked callback failure with typed partial native evidence.
    fn request(&mut self, _service: &str, _args: &Value) -> BridgeResult<Value> {
        let mut error = detailed_error();
        error.kind = ErrorKind::CallbackFailed;
        Err(error)
    }
}

/// Scope-to-host-to-bridge failure mapping preserves typed native evidence.
#[test]
fn callback_scope_failure_keeps_plain_details_in_the_first_failure_latch() {
    let _fixture = Fixture::new();
    let (value, _, _, _) = callback(2);
    let Value::Callback(callback) = Value::clone(&copy_value(value.0).unwrap()) else {
        panic!("expected callback")
    };
    let mut service = DetailedService;
    let latch = FailureLatch::new();
    let error = callback
        .call(
            Value::List(Vec::new()),
            &mut CallScope::new(latch.clone(), Some(&mut service)),
        )
        .unwrap_err();
    assert_eq!(error.kind, ErrorKind::CallbackFailed);
    assert_eq!(error.message, "native evaluation failed");
    let Some(details) = error.details else {
        panic!("expected typed evidence")
    };
    let value = Value::from(*details);
    assert!(matches!(
        value.field("unavailable_field").unwrap(),
        Some(Value::None)
    ));
    assert!(latch.first().unwrap().details.is_some());
}
