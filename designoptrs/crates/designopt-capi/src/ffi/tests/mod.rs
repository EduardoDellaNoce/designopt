//! Protect C transport lifetimes, error evidence, and truthful completion signals.
//! No fixture performs a numerical algorithm or reads/writes repository files.
use super::*;
use designopt_bridge::{BridgeResult, CallScope, FailureLatch, ObjectCell, ScopeServices, Value};
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
mod callback_panic_and_error_evidence;
mod error_evidence_and_scope_validity;
mod handle_and_scope_lifetimes;

static SERIAL: Mutex<()> = Mutex::new(());

struct Fixture {
    _lock: MutexGuard<'static, ()>,
    counters: [u64; 3],
}
impl Fixture {
    /// Serialize counter-changing tests and snapshot every changed global counter.
    fn new() -> Self {
        let lock = SERIAL
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self {
            _lock: lock,
            counters: [
                status::LEAKED.load(Ordering::Relaxed),
                status::PANICS.load(Ordering::Relaxed),
                status::CALLBACK_FAILURES.load(Ordering::Relaxed),
            ],
        }
    }
}
impl Drop for Fixture {
    /// Restore counters after all handles and callbacks in this test have dropped.
    fn drop(&mut self) {
        status::LEAKED.store(self.counters[0], Ordering::Relaxed);
        status::PANICS.store(self.counters[1], Ordering::Relaxed);
        status::CALLBACK_FAILURES.store(self.counters[2], Ordering::Relaxed);
    }
}

struct ValueHandle(*mut DoptValue);
impl ValueHandle {
    /// Publish a typed fixture value as an owned C value token.
    fn native(value: Value) -> Self {
        let mut output = ptr::null_mut();
        // SAFETY: output is a writable local pointer slot with no aliases.
        unsafe { new_value(&mut output, value) }.expect("fixture value allocation failed");
        Self(output)
    }
    /// Transfer ownership to a consuming C operation and disarm test cleanup.
    fn into_raw(mut self) -> *mut DoptValue {
        let raw = self.0;
        self.0 = ptr::null_mut();
        raw
    }
}
impl Drop for ValueHandle {
    /// Release the owned fixture token on the same thread that created it.
    fn drop(&mut self) {
        // SAFETY: This wrapper owns a live token or NULL, on its owner thread.
        let _ = unsafe { dopt_value_free(self.0) };
    }
}

struct ErrorHandle(*mut DoptError);
impl Drop for ErrorHandle {
    /// Release an owned test error on its creating thread.
    fn drop(&mut self) {
        // SAFETY: The wrapper owns this error or holds NULL.
        unsafe { dopt_error_free(self.0) };
    }
}

/// Empty arrays accept NULL, and rank-zero arrays require one element.
#[test]
fn zero_shapes_and_checked_spans_follow_the_array_contract() {
    let _fixture = Fixture::new();
    let shape = [usize::MAX, 0, usize::MAX];
    let mut value = ptr::null_mut();
    // SAFETY: shape is readable, outputs are local slots, and the zero product
    // permits NULL data. No error output is requested.
    let code = unsafe {
        dopt_value_new_real_array(
            ptr::null(),
            0,
            3,
            shape.as_ptr(),
            ptr::null(),
            &mut value,
            ptr::null_mut(),
        )
    };
    assert_eq!(code, status::OK);
    let value = ValueHandle(value);
    let mut rank = 0;
    let mut dims = ptr::null();
    let mut data = ptr::null();
    assert_eq!(
        // SAFETY: value owns the live array on this thread. rank, dims, and
        // data are distinct writable stack slots; value outlives every returned view.
        unsafe { dopt_value_array(value.0, &mut rank, &mut dims, &mut data) },
        status::OK
    );
    assert_eq!(rank, 3);
    assert!(data.is_null());
    assert!(checked::Layout::new::<f64>(&[], None, 0).is_err());
    assert_eq!(
        checked::Layout::new::<f64>(&[], None, 1)
            .unwrap()
            .gather(&[2.0]),
        vec![2.0]
    );
    assert!(checked::Layout::new::<f64>(&[isize::MAX as usize, 2], None, 1).is_err());
    assert!(checked::bytes::<u64>(isize::MAX as usize).is_err());
    assert!(checked::Layout::new::<u8>(&[1; 33], None, 1).is_err());
}

/// Strided copies keep logical indices and nonfinite real bit patterns.
#[test]
fn strided_arrays_preserve_logical_order_and_real_bits() {
    let _fixture = Fixture::new();
    let nan = f64::from_bits(0x7ff8_0000_0000_0042);
    let input = [0.0, 3.0, nan, 4.0, f64::INFINITY, -0.0];
    let shape = [2, 3];
    let strides = [1, 2];
    let mut output = ptr::null_mut();
    assert_eq!(
        // SAFETY: input, shape, and strides are initialized stack arrays that
        // remain live for the copy. Strides address six input elements; output
        // is a distinct writable stack slot and retains no borrowed input memory.
        unsafe {
            dopt_value_new_real_array(
                input.as_ptr(),
                input.len(),
                2,
                shape.as_ptr(),
                strides.as_ptr(),
                &mut output,
                ptr::null_mut(),
            )
        },
        status::OK
    );
    let value = ValueHandle(output);
    let Value::RealArray { data, .. } = Value::clone(&copy_value(value.0).unwrap()) else {
        panic!("expected array")
    };
    let expected = [0.0, nan, f64::INFINITY, 3.0, 4.0, -0.0];
    assert_eq!(
        data.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert!(checked::Layout::new::<f64>(&[2], Some(&[-1]), 2).is_err());
    assert!(checked::Layout::new::<f64>(&[2, 2], Some(&[3, 1]), 4).is_err());
    assert!(checked::Layout::new::<u64>(&[3], Some(&[isize::MAX]), 3).is_err());
    assert_eq!(
        checked::Layout::new::<u64>(&[2, 2], Some(&[0, 1]), 2)
            .unwrap()
            .gather(&[7, 8]),
        vec![7, 8, 7, 8]
    );
}

/// Boolean bytes and UTF-8 are checked; scalar kinds are never silently coerced.
#[test]
fn boolean_utf8_and_exact_scalar_domains_are_enforced() {
    let _fixture = Fixture::new();
    let mut value = ptr::null_mut();
    let mut error = ptr::null_mut();
    assert_eq!(
        // SAFETY: value and error are distinct writable stack pointer slots.
        // The invalid Boolean byte is an initialized u8 rejected before conversion.
        unsafe { dopt_value_new_bool(2, &mut value, &mut error) },
        status::INVALID_INPUT
    );
    let _error = ErrorHandle(error);
    assert!(value.is_null());
    let invalid_utf8 = [0xff_u8];
    assert_eq!(
        // SAFETY: invalid_utf8 provides one initialized stack byte for this call.
        // value is a distinct writable stack output; invalid UTF-8 is rejected.
        unsafe {
            dopt_value_new_text(invalid_utf8.as_ptr().cast(), 1, &mut value, ptr::null_mut())
        },
        status::INVALID_INPUT
    );
    let boolean_bytes = [0, 2];
    let shape = [2];
    assert_eq!(
        // SAFETY: boolean_bytes and shape are initialized stack arrays, live
        // through the copy. value is a distinct writable stack slot; the byte
        // value 2 is rejected before any Rust Boolean storage is constructed.
        unsafe {
            dopt_value_new_bool_array(
                boolean_bytes.as_ptr(),
                2,
                1,
                shape.as_ptr(),
                ptr::null(),
                &mut value,
                ptr::null_mut(),
            )
        },
        status::INVALID_INPUT
    );
    let none = ValueHandle::native(Value::None);
    let real = ValueHandle::native(Value::Real(f64::NAN));
    let boolean = ValueHandle::native(Value::Bool(true));
    let mut output = 0.0;
    // SAFETY: All handles are live owner-thread tokens; output is writable.
    unsafe {
        assert_eq!(dopt_value_kind(none.0), 0);
        assert_eq!(dopt_value_kind(real.0), 4);
        assert_eq!(
            dopt_value_as_real(boolean.0, &mut output),
            status::TYPE_ERROR
        );
        assert_eq!(dopt_value_as_real(real.0, &mut output), status::OK);
    }
    assert!(output.is_nan());
}

/// Borrowed entries remain readable until mutation; clones own separate handles.
#[test]
fn borrowed_entries_can_be_cloned_but_cannot_be_consumed() {
    let _fixture = Fixture::new();
    let list = ValueHandle::native(Value::List(vec![Value::Text("first".into())]));
    let mut borrowed = ptr::null();
    let mut cloned = ptr::null_mut();
    // SAFETY: Outputs are writable, and list is a live owned value.
    unsafe {
        assert_eq!(dopt_value_list_get(list.0, 0, &mut borrowed), status::OK);
        assert_eq!(
            dopt_value_clone(borrowed, &mut cloned, ptr::null_mut()),
            status::OK
        );
        assert_eq!(
            dopt_value_list_push(list.0, borrowed.cast_mut(), ptr::null_mut()),
            status::ABI_MISUSE
        );
    }
    let cloned = ValueHandle(cloned);
    let second = ValueHandle::native(Value::None).into_raw();
    assert_eq!(
        // SAFETY: list owns its live destination. second is a distinct owned
        // token transferred by into_raw and consumed exactly once by this insertion.
        unsafe { dopt_value_list_push(list.0, second, ptr::null_mut()) },
        status::OK
    );
    assert!(
        matches!(Value::clone(&copy_value(cloned.0).unwrap()), Value::Text(text) if text == "first")
    );
    // Do not use the borrowed token after parent mutation.
}

/// Protect value semantics of shared trees: a clone and its source never see each other's mutations,
/// and a borrowed entry of the source keeps its value after the clone changes.
#[test]
fn cloned_values_keep_value_semantics_under_mutation() {
    let _fixture = Fixture::new();
    let length = |value: *const DoptValue| {
        let mut size = 0;
        // SAFETY: value is a live value token and size is writable local storage.
        assert_eq!(unsafe { dopt_value_list_len(value, &mut size) }, status::OK);
        size
    };
    let source = ValueHandle::native(Value::List(vec![Value::Real(1.0)]));
    let mut cloned = ptr::null_mut();
    let mut entry = ptr::null();
    // SAFETY: source is a live owned value and every output is writable local storage.
    unsafe {
        assert_eq!(
            dopt_value_clone(source.0, &mut cloned, ptr::null_mut()),
            status::OK
        );
        assert_eq!(dopt_value_list_get(source.0, 0, &mut entry), status::OK);
    }
    let cloned = ValueHandle(cloned);
    let item = ValueHandle::native(Value::None).into_raw();
    // SAFETY: cloned owns its destination and item is a distinct owned token consumed once.
    unsafe {
        assert_eq!(
            dopt_value_list_push(cloned.0, item, ptr::null_mut()),
            status::OK
        );
    }
    assert_eq!((length(source.0), length(cloned.0)), (1, 2));
    let mut real = 0.0;
    // SAFETY: entry is a borrowed child of source, which has not mutated.
    assert_eq!(unsafe { dopt_value_as_real(entry, &mut real) }, status::OK);
    assert_eq!(real, 1.0);
    let item = ValueHandle::native(Value::None).into_raw();
    // SAFETY: source owns its destination and item is a distinct owned token consumed once.
    unsafe {
        assert_eq!(
            dopt_value_list_push(source.0, item, ptr::null_mut()),
            status::OK
        );
    }
    let item = ValueHandle::native(Value::None).into_raw();
    // SAFETY: source owns its destination and item is a distinct owned token consumed once.
    unsafe {
        assert_eq!(
            dopt_value_list_push(source.0, item, ptr::null_mut()),
            status::OK
        );
    }
    assert_eq!((length(source.0), length(cloned.0)), (3, 2));
}

struct CallbackState {
    calls: Arc<AtomicUsize>,
    releases: Arc<AtomicUsize>,
    scope: Arc<AtomicUsize>,
    mode: u8,
}

type CallbackFixture = (
    ValueHandle,
    Arc<AtomicUsize>,
    Arc<AtomicUsize>,
    Arc<AtomicUsize>,
);

/// Emulate a host trampoline that contains exceptions and returns owned results.
///
/// # Safety
/// user points to the live CallbackState transferred during registration.
/// args/scope live only for this call; result is writable and initially NULL.
unsafe extern "C-unwind" fn invoke_host(
    user: *mut c_void,
    args: *const DoptValue,
    scope: *mut DoptScope,
    result: *mut *mut DoptValue,
) -> Status {
    // SAFETY: The test transfers a Box<CallbackState> and releases it once.
    let state = unsafe { &*user.cast::<CallbackState>() };
    state.calls.fetch_add(1, Ordering::Relaxed);
    state.scope.store(scope as usize, Ordering::Relaxed);
    match state.mode {
        0 => {
            let message = b"first host failure";
            // SAFETY: The active scope is borrowed for this invocation; the
            // message bytes are readable and have the stated length.
            let _ =
                unsafe { dopt_scope_set_message(scope, message.as_ptr().cast(), message.len()) };
            status::CALLBACK_FAILED
        }
        1 => {
            // SAFETY: result is a writable callback output. This deliberate
            // ownership violation must be rejected without freeing args.
            unsafe { result.write(args.cast_mut()) };
            status::OK
        }
        2 => {
            let arg = ValueHandle::native(Value::None);
            // SAFETY: The active scope and argument are live; result is a
            // writable host-result slot and receives the owned probe result.
            unsafe {
                dopt_scope_request(
                    scope,
                    b"probe".as_ptr().cast(),
                    5,
                    arg.0,
                    result,
                    ptr::null_mut(),
                )
            }
        }
        4 => {
            let arg = ValueHandle::native(Value::None);
            let mut ignored = ptr::null_mut();
            // SAFETY: scope and arg are live for this invocation; ignored is writable.
            let _ = unsafe {
                dopt_scope_request(
                    scope,
                    b"probe".as_ptr().cast(),
                    5,
                    arg.0,
                    &mut ignored,
                    ptr::null_mut(),
                )
            };
            // The host deliberately swallows the inner PANIC status.
            status::OK
        }
        _ => status::OK,
    }
}

/// Release one transferred callback context without unwinding into the ABI.
///
/// # Safety
/// user must be the sole Box pointer transferred during callback registration.
unsafe extern "C-unwind" fn release_host(user: *mut c_void) {
    // SAFETY: Host::drop calls release once after successful ownership transfer.
    let state = unsafe { Box::from_raw(user.cast::<CallbackState>()) };
    state.releases.fetch_add(1, Ordering::Relaxed);
}

/// Register one owned callback fixture and return independent observation counters.
fn callback(mode: u8) -> CallbackFixture {
    let calls = Arc::new(AtomicUsize::new(0));
    let releases = Arc::new(AtomicUsize::new(0));
    let scope = Arc::new(AtomicUsize::new(0));
    let state = Box::new(CallbackState {
        calls: calls.clone(),
        releases: releases.clone(),
        scope: scope.clone(),
        mode,
    });
    let descriptor = callbacks::DoptCallback {
        struct_size: std::mem::size_of::<callbacks::DoptCallback>() as u32,
        flags: 0,
        user_data: Box::into_raw(state).cast(),
        invoke: Some(invoke_host),
        release: Some(release_host),
    };
    let mut output = ptr::null_mut();
    // SAFETY: descriptor is readable for its full size, output is writable,
    // and both host functions use the declared ABI and lifetime contracts.
    let code = unsafe { dopt_value_new_callback(&descriptor, &mut output, ptr::null_mut()) };
    if code != status::OK {
        // SAFETY: Ownership was not transferred on registration failure.
        unsafe { release_host(descriptor.user_data) };
    }
    assert_eq!(code, status::OK);
    (ValueHandle(output), calls, releases, scope)
}

/// Protect the reserved flags field: a nonzero value fails, and ownership stays with the caller.
#[test]
fn nonzero_callback_flags_fail_without_taking_ownership() {
    let _fixture = Fixture::new();
    let releases = Arc::new(AtomicUsize::new(0));
    let state = Box::new(CallbackState {
        calls: Arc::new(AtomicUsize::new(0)),
        releases: releases.clone(),
        scope: Arc::new(AtomicUsize::new(0)),
        mode: 0,
    });
    let descriptor = callbacks::DoptCallback {
        struct_size: std::mem::size_of::<callbacks::DoptCallback>() as u32,
        flags: 1,
        user_data: Box::into_raw(state).cast(),
        invoke: Some(invoke_host),
        release: Some(release_host),
    };
    let mut output = ptr::null_mut();
    // SAFETY: descriptor is readable for its full size and output is writable.
    let code = unsafe { dopt_value_new_callback(&descriptor, &mut output, ptr::null_mut()) };
    assert_ne!(code, status::OK);
    assert!(output.is_null());
    assert_eq!(releases.load(Ordering::SeqCst), 0);
    // SAFETY: Ownership was not transferred on registration failure.
    unsafe { release_host(descriptor.user_data) };
    assert_eq!(releases.load(Ordering::SeqCst), 1);
}

/// Every valid owned item is consumed on insertion failure; release runs once.
#[test]
fn failed_container_insertion_consumes_the_owned_callback_once() {
    let _fixture = Fixture::new();
    let destination = ValueHandle::native(Value::Real(1.0));
    let (item, _, releases, _) = callback(3);
    assert_eq!(
        // SAFETY: destination and item own distinct live tokens on this thread.
        // into_raw transfers item's callback and registered user_data ownership;
        // type rejection consumes that reference and releases its context once.
        unsafe { dopt_value_list_push(destination.0, item.into_raw(), ptr::null_mut()) },
        status::TYPE_ERROR
    );
    assert_eq!(releases.load(Ordering::Relaxed), 1);
    let (item, _, releases, _) = callback(3);
    let record = ValueHandle::native(Value::Record(vec![("key".into(), Value::None)]));
    assert_eq!(
        // SAFETY: record and item own distinct live tokens. The static key
        // supplies three readable bytes. into_raw transfers the callback reference;
        // duplicate rejection consumes it and releases its registered context once.
        unsafe {
            dopt_value_record_insert(
                record.0,
                b"key".as_ptr().cast(),
                3,
                item.into_raw(),
                ptr::null_mut(),
            )
        },
        status::INVALID_INPUT
    );
    assert_eq!(releases.load(Ordering::Relaxed), 1);
}

/// The shared bridge latch stops later host calls and retains the first message.
#[test]
fn callback_failure_is_sticky_and_the_scope_expires() {
    let _fixture = Fixture::new();
    let (value, calls, releases, scope_token) = callback(0);
    let Value::Callback(callback) = Value::clone(&copy_value(value.0).unwrap()) else {
        panic!("expected callback")
    };
    let latch = FailureLatch::new();
    let args = || Value::List(Vec::new());
    let error = callback
        .call(args(), &mut CallScope::new(latch.clone(), None))
        .unwrap_err();
    assert_eq!(error.kind as i32, status::CALLBACK_FAILED);
    assert_eq!(error.message, "first host failure");
    let error = callback
        .call(args(), &mut CallScope::new(latch, None))
        .unwrap_err();
    assert_eq!(error.kind as i32, status::CALLBACK_FAILED);
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    let message = b"expired";
    assert_eq!(
        // SAFETY: invoke has returned, so the scope identity is expired. The
        // guarded API checks that identity before native access. message provides
        // readable static bytes for the full call; no token is dereferenced directly.
        unsafe {
            dopt_scope_set_message(
                scope_token.load(Ordering::Relaxed) as *mut DoptScope,
                message.as_ptr().cast(),
                message.len(),
            )
        },
        status::ABI_MISUSE
    );
    drop(value);
    assert_eq!(releases.load(Ordering::Relaxed), 0);
    drop(callback);
    assert_eq!(releases.load(Ordering::Relaxed), 1);
}

struct CountedProbe {
    scope: Arc<AtomicUsize>,
    reentry: Arc<AtomicI32>,
    calls: usize,
}
impl ScopeServices for CountedProbe {
    /// Return the probe count for raw None input; record rejection of same-scope reentry.
    fn request(&mut self, service: &str, args: &Value) -> BridgeResult<Value> {
        assert_eq!(service, "probe");
        assert!(matches!(args, Value::None));
        self.calls += 1;
        let arg = ValueHandle::native(Value::None);
        let mut output = ptr::null_mut();
        // SAFETY: The token belongs to this active callback. The nested call
        // must return Busy before taking another mutable native scope borrow.
        let code = unsafe {
            dopt_scope_request(
                self.scope.load(Ordering::Relaxed) as *mut DoptScope,
                b"probe".as_ptr().cast(),
                5,
                arg.0,
                &mut output,
                ptr::null_mut(),
            )
        };
        self.reentry.store(code, Ordering::Relaxed);
        assert!(output.is_null());
        Ok(Value::UInt(self.calls as u64))
    }
}

/// Scope requests dispatch raw values once and reject reentry before native access.
#[test]
fn scope_requests_are_counted_and_reentry_returns_busy() {
    let _fixture = Fixture::new();
    let (value, calls, _, scope_token) = callback(2);
    let Value::Callback(callback) = Value::clone(&copy_value(value.0).unwrap()) else {
        panic!("expected callback")
    };
    let reentry = Arc::new(AtomicI32::new(0));
    let mut service = CountedProbe {
        scope: scope_token,
        reentry: reentry.clone(),
        calls: 0,
    };
    let mut scope = CallScope::new(FailureLatch::new(), Some(&mut service));
    assert!(matches!(
        callback.call(Value::List(Vec::new()), &mut scope).unwrap(),
        Value::UInt(1)
    ));
    assert_eq!(scope.request_counts(), &[("probe".to_owned(), 1)]);
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(reentry.load(Ordering::Relaxed), status::BUSY);
}

/// An illegal borrowed callback result cannot acquire ownership or free arguments.
#[test]
fn returning_borrowed_callback_arguments_is_a_callback_failure() {
    let _fixture = Fixture::new();
    let (value, _, _, _) = callback(1);
    let Value::Callback(callback) = Value::clone(&copy_value(value.0).unwrap()) else {
        panic!("expected callback")
    };
    let result = callback.call(
        Value::List(vec![Value::None]),
        &mut CallScope::new(FailureLatch::new(), None),
    );
    assert_eq!(result.unwrap_err().kind as i32, status::CALLBACK_FAILED);
}

/// A nonconverged native result is still a completed binding transport.
#[test]
fn nonconvergence_result_fields_do_not_become_a_binding_error() {
    let _fixture = Fixture::new();
    let native = Value::Record(vec![
        ("status".into(), Value::Text("maximum_iterations".into())),
        ("success".into(), Value::Bool(false)),
        ("feasible".into(), Value::Bool(false)),
        (
            "message".into(),
            Value::Text("native termination message".into()),
        ),
    ]);
    let mut result = ptr::null_mut();
    let mut warnings = ptr::null_mut();
    // SAFETY: Both outputs are writable local slots. No host pointers enter
    // the fixture Value. This exercises transport without running a solver.
    let code = unsafe {
        boundary(ptr::null_mut(), || {
            publish_call(native, Value::List(Vec::new()), &mut result, &mut warnings)
        })
    };
    let result = ValueHandle(result);
    let _warnings = ValueHandle(warnings);
    assert_eq!(code, status::OK);
    let value = Value::clone(&copy_value(result.0).unwrap());
    assert!(matches!(
        value.field("success").unwrap(),
        Some(Value::Bool(false))
    ));
    assert!(matches!(
        value.field("feasible").unwrap(),
        Some(Value::Bool(false))
    ));
    assert!(
        matches!(value.field("status").unwrap(), Some(Value::Text(text)) if text == "maximum_iterations")
    );
}

/// Panic messages remain available through an error, and destructor panics stay inside C.
#[test]
fn panic_and_destructor_panics_return_panic_status() {
    let _fixture = Fixture::new();
    let mut error = ptr::null_mut();
    // SAFETY: error is a writable local slot. The panic is contained by boundary.
    let code = unsafe { boundary(&mut error, || panic!("isolated panic")) };
    let error = ErrorHandle(error);
    assert_eq!(code, status::PANIC);
    // SAFETY: error is a live owner-thread error token.
    assert_eq!(unsafe { dopt_error_kind(error.0) }, status::PANIC);
    let mut text = ptr::null();
    let mut len = 0;
    assert_eq!(
        // SAFETY: error owns the live panic error on this thread. text and
        // len are distinct writable stack slots; the returned message borrows error.
        unsafe { dopt_error_message(error.0, &mut text, &mut len) },
        status::OK
    );
    assert_eq!(
        // SAFETY: error_message returned len readable UTF-8 bytes. error stays
        // live and unchanged while this borrowed byte slice is read.
        unsafe { pointers::read_slice(text.cast::<u8>(), len) }.unwrap(),
        b"isolated panic"
    );
    struct PanicDrop;
    impl Drop for PanicDrop {
        /// Trigger a native destructor panic to test release isolation.
        fn drop(&mut self) {
            panic!("destructor panic");
        }
    }
    let object = adapter::StoredObject::new(ObjectCell::new("PanicDrop", PanicDrop));
    let mut output = ptr::null_mut();
    // SAFETY: output is a writable slot, and then owns exactly one reference.
    unsafe {
        Pending::new(Kind::Object, object)
            .unwrap()
            .publish(&mut output)
            .unwrap();
        assert_eq!(dopt_object_release(output), status::PANIC);
    }
}

/// Wrong-thread release counts a leak and does not run a native destructor.
#[test]
fn wrong_thread_release_leaks_without_touching_affine_state() {
    let _fixture = Fixture::new();
    let value = ValueHandle::native(Value::Real(3.0));
    let key = value.0 as usize;
    let before = status::LEAKED.load(Ordering::Relaxed);
    let code = std::thread::spawn(move || {
        // SAFETY: The token stays live on its owner until the worker joins.
        // The guarded release must check metadata before any payload access.
        unsafe { dopt_value_free(key as *mut DoptValue) }
    })
    .join()
    .unwrap();
    assert_eq!(code, status::WRONG_THREAD);
    assert_eq!(status::LEAKED.load(Ordering::Relaxed), before + 1);
    assert!(matches!(
        Value::clone(&copy_value(value.0).unwrap()),
        Value::Real(3.0)
    ));
    struct NativeState(Arc<AtomicUsize>);
    impl Drop for NativeState {
        /// Record native object destruction without creating any host callback.
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
    let drops = Arc::new(AtomicUsize::new(0));
    let object =
        adapter::StoredObject::new(ObjectCell::new("ThreadProbe", NativeState(drops.clone())));
    let mut raw_object = ptr::null_mut();
    // SAFETY: raw_object is a writable local pointer slot, without aliases.
    unsafe {
        Pending::new(Kind::Object, object)
            .unwrap()
            .publish(&mut raw_object)
    }
    .unwrap();
    let object_key = raw_object as usize;
    let code = std::thread::spawn(move || {
        // SAFETY: The owner keeps the token live until this worker joins. The
        // release must reject the worker before accessing affine native state.
        unsafe { dopt_object_release(object_key as *mut DoptObject) }
    })
    .join()
    .unwrap();
    assert_eq!(code, status::WRONG_THREAD);
    assert_eq!(drops.load(Ordering::Relaxed), 0);
    assert_eq!(status::LEAKED.load(Ordering::Relaxed), before + 2);
    // SAFETY: The owner still holds this deliberately leaked live reference.
    assert_eq!(unsafe { dopt_object_release(raw_object) }, status::OK);
    assert_eq!(drops.load(Ordering::Relaxed), 1);
    // Owner cleanup releases the deliberately leaked reference before teardown.
}

/// Metadata output preserves None and rejects numerical arrays and nonfinite reals.
#[test]
fn metadata_json_cannot_silently_serialize_nonfinite_results() {
    let _fixture = Fixture::new();
    let value = Value::Record(vec![
        ("constructor".into(), Value::None),
        ("text".into(), Value::Text("line\n\"\\\u{0000}".into())),
    ]);
    assert_eq!(
        adapter::encode_metadata(&value).unwrap(),
        "{\"constructor\":null,\"text\":\"line\\n\\\"\\\\\\u0000\"}"
    );
    assert!(adapter::encode_metadata(&Value::Real(f64::NAN)).is_err());
    assert!(adapter::encode_metadata(&Value::Real(f64::INFINITY)).is_err());
    assert!(
        adapter::encode_metadata(&Value::RealArray {
            shape: vec![0],
            data: Vec::new()
        })
        .is_err()
    );
}
