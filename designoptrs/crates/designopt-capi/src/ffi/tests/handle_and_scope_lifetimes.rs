//! Protect handle and scope lifetimes: borrowed keys, freed tokens, borrowed entries,
//! and native probe panics.
use super::*;

/// A record key borrowed from the consumed item is copied before the item is released.
#[test]
fn record_insert_reads_a_key_borrowed_from_the_consumed_item() {
    let _fixture = Fixture::new();
    let name = "borrowed-key".repeat(64);
    let destination = ValueHandle::native(Value::Record(Vec::new()));
    let item = ValueHandle::native(Value::Record(vec![(
        "name".into(),
        Value::Text(name.clone()),
    )]));
    let mut child = ptr::null();
    let mut text = ptr::null();
    let mut len = 0;
    // SAFETY: item is live and owned; all outputs are distinct writable locals.
    // The key span is valid at call entry; record_insert consumes item afterwards.
    unsafe {
        assert_eq!(
            dopt_value_record_get(item.0, b"name".as_ptr().cast(), 4, &mut child),
            status::OK
        );
        assert_eq!(dopt_value_as_text(child, &mut text, &mut len), status::OK);
        assert_eq!(
            dopt_value_record_insert(destination.0, text, len, item.into_raw(), ptr::null_mut()),
            status::OK
        );
    }
    assert!(
        copy_value(destination.0)
            .unwrap()
            .field(&name)
            .unwrap()
            .is_some()
    );
}

struct PanickingProbe;
impl ScopeServices for PanickingProbe {
    /// Panic inside a native probe service.
    fn request(&mut self, _service: &str, _args: &Value) -> BridgeResult<Value> {
        panic!("native probe panic")
    }
}

/// A native probe panic cannot become a successful callback result.
#[test]
fn native_probe_panic_cannot_be_swallowed_by_the_host() {
    let _fixture = Fixture::new();
    let (value, _, _, _) = callback(4);
    let Value::Callback(callback) = Value::clone(&copy_value(value.0).unwrap()) else {
        panic!("expected callback")
    };
    let mut service = PanickingProbe;
    let latch = FailureLatch::new();
    let mut scope = CallScope::new(latch.clone(), Some(&mut service));
    let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| {
        callback.call(Value::List(Vec::new()), &mut scope)
    }));
    match outcome {
        Err(_) => {}
        Ok(result) => {
            assert!(
                result.is_err(),
                "a native panic was reported as a successful callback"
            );
            assert!(latch.first().is_some());
        }
    }
}

/// Freed tokens are never reissued, so stale tokens stay detectable.
#[test]
fn freed_tokens_are_never_reissued_to_new_handles() {
    let _fixture = Fixture::new();
    let first = ValueHandle::native(Value::None);
    let stale = first.0 as usize;
    drop(first);
    let fresh: Vec<ValueHandle> = (0..64).map(|_| ValueHandle::native(Value::None)).collect();
    assert!(fresh.iter().all(|handle| handle.0 as usize != stale));
    assert_eq!(
        // SAFETY: first was freed on this thread. The store checks the expired
        // monotonic identity before payload access; no token address is dereferenced.
        unsafe { dopt_value_free(stale as *mut DoptValue) },
        status::ABI_MISUSE
    );
}

/// Borrowed entries cannot be mutated through a const-cast token.
#[test]
fn borrowed_entries_cannot_be_mutated() {
    let _fixture = Fixture::new();
    let list = ValueHandle::native(Value::List(vec![Value::List(Vec::new())]));
    let mut child = ptr::null();
    let item = ValueHandle::native(Value::None).into_raw();
    // SAFETY: list is live and owned; child is a borrowed token; item is owned.
    unsafe {
        assert_eq!(dopt_value_list_get(list.0, 0, &mut child), status::OK);
        assert_eq!(
            dopt_value_list_push(child.cast_mut(), item, ptr::null_mut()),
            status::ABI_MISUSE
        );
    }
}
