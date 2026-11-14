//! Thread-affine payload storage. Global metadata contains no native state.
//!
//! Never hold a metadata lock or a local-store borrow across a host callback.
use super::status::{ABI_MISUSE, BUSY, Fault, LEAKED, Result, WRONG_THREAD};
use std::any::Any;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::thread::{self, ThreadId};

/// Distinguish opaque C handle domains before touching a payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Value,
    Error,
    Object,
    Scope,
}

struct Meta {
    owner: ThreadId,
    kind: Kind,
    references: AtomicUsize,
    leaked: bool,
}

struct Slot {
    payload: Box<dyn Any>,
    kind: Kind,
    owned: bool,
    children: HashMap<usize, usize>,
}

static META: OnceLock<Mutex<HashMap<usize, Meta>>> = OnceLock::new();
static NEXT_IDENTITY: AtomicUsize = AtomicUsize::new(1);
thread_local! {
    // Exiting a thread intentionally leaks unreleased handles. Native/host
    // destructors cannot safely run during TLS destruction and reenter TLS.
    static LOCAL: Local = Local(RefCell::new(HashMap::new()));
}
struct Local(RefCell<HashMap<usize, Slot>>);

impl Drop for Local {
    /// Leak outstanding payloads during owner-thread teardown, with diagnostics.
    fn drop(&mut self) {
        let slots = std::mem::take(self.0.get_mut());
        for (key, slot) in slots {
            mark_leaked(key);
            std::mem::forget(slot);
        }
    }
}

/// Lock immutable handle metadata. A recovered poison never exposes native state.
fn metadata() -> MutexGuard<'static, HashMap<usize, Meta>> {
    META.get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Mark one handle as leaked once, without reading its owner-thread payload.
pub(crate) fn mark_leaked(key: usize) {
    let mut meta = metadata();
    if let Some(meta) = meta.get_mut(&key)
        && !meta.leaked
    {
        meta.leaked = true;
        LEAKED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Check domain and owner thread before any local payload access.
///
/// A handle in this thread's store proves the owner thread, because each key lives only in the
/// store of the thread that created it. Then only the domain needs a check, without the global lock.
/// Every other case takes the global metadata lock to tell an expired handle from a wrong-thread one.
/// Both paths report the same statuses in the same order: missing handle, wrong thread, wrong domain.
/// A busy or destroyed local store also uses the global path, as before this fast path existed.
pub(crate) fn check(key: usize, kind: Kind) -> Result<()> {
    let local = LOCAL
        .try_with(|local| {
            local
                .0
                .try_borrow()
                .ok()
                .and_then(|slots| slots.get(&key).map(|slot| slot.kind))
        })
        .ok()
        .flatten();
    if let Some(stored) = local {
        return if stored == kind {
            Ok(())
        } else {
            Err(Fault::new(ABI_MISUSE, "handle has the wrong domain"))
        };
    }
    let meta = metadata();
    let meta = meta
        .get(&key)
        .ok_or_else(|| Fault::misuse("invalid or expired handle"))?;
    if meta.owner != thread::current().id() {
        return Err(Fault::new(WRONG_THREAD, "handle belongs to another thread"));
    }
    if meta.kind != kind {
        return Err(Fault::new(ABI_MISUSE, "handle has the wrong domain"));
    }
    Ok(())
}

/// Reserve a never-reused nonzero identity. Exhaustion stays permanent.
/// The maximum usize value is an exhausted sentinel, not a reissued identity.
pub(crate) fn reserve_identity(counter: &AtomicUsize) -> Result<usize> {
    counter
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
            if next == 0 { None } else { next.checked_add(1) }
        })
        .map_err(|_| Fault::misuse("opaque handle identity space exhausted"))
}

/// Reserve an opaque identity and keep a non-Send payload on this thread.
/// The identity is converted to an opaque pointer but is never dereferenced.
pub(crate) fn insert<T: 'static>(kind: Kind, payload: T, owned: bool) -> Result<usize> {
    let key = reserve_identity(&NEXT_IDENTITY)?;
    LOCAL.with(|local| {
        let mut slots = local
            .0
            .try_borrow_mut()
            .map_err(|_| Fault::new(BUSY, "handle store is already borrowed"))?;
        slots.insert(
            key,
            Slot {
                payload: Box::new(payload),
                kind,
                owned,
                children: HashMap::new(),
            },
        );
        metadata().insert(
            key,
            Meta {
                owner: thread::current().id(),
                kind,
                references: AtomicUsize::new(1),
                leaked: false,
            },
        );
        Ok(key)
    })
}

/// Inspect a payload briefly. `read` must not invoke or release host callbacks.
pub(crate) fn with<T: 'static, R>(
    key: usize,
    kind: Kind,
    read: impl FnOnce(&T) -> Result<R>,
) -> Result<R> {
    check(key, kind)?;
    LOCAL.with(|local| {
        let slots = local
            .0
            .try_borrow()
            .map_err(|_| Fault::new(BUSY, "handle store is already mutably borrowed"))?;
        let value = slots
            .get(&key)
            .and_then(|slot| slot.payload.downcast_ref::<T>())
            .ok_or_else(|| Fault::misuse("handle payload does not match its domain"))?;
        read(value)
    })
}

/// Edit a payload briefly. `edit` must not invoke or release host callbacks.
pub(crate) fn with_mut<T: 'static, R>(
    key: usize,
    kind: Kind,
    edit: impl FnOnce(&mut T) -> Result<R>,
) -> Result<R> {
    check(key, kind)?;
    LOCAL.with(|local| {
        let mut slots = local
            .0
            .try_borrow_mut()
            .map_err(|_| Fault::new(BUSY, "handle store is already borrowed"))?;
        let slot = slots
            .get_mut(&key)
            .ok_or_else(|| Fault::misuse("invalid handle"))?;
        if kind == Kind::Value && !slot.owned {
            return Err(Fault::misuse(
                "borrowed values cannot be mutation destinations",
            ));
        }
        let value = slot
            .payload
            .downcast_mut::<T>()
            .ok_or_else(|| Fault::misuse("handle payload does not match its domain"))?;
        edit(value)
    })
}

/// Remove a value and all borrowed descendants without dropping payloads yet.
fn remove_tree(key: usize, slots: &mut HashMap<usize, Slot>, removed: &mut Vec<Box<dyn Any>>) {
    if let Some(slot) = slots.remove(&key) {
        for child in slot.children.into_values() {
            remove_tree(child, slots, removed);
        }
        metadata().remove(&key);
        removed.push(slot.payload);
    }
}

/// Drop detached payloads outside local borrows and catch destructor panics.
/// Return the first panic; later payloads still receive their release attempt.
pub(crate) fn drop_all(payloads: Vec<Box<dyn Any>>) -> Result<()> {
    let mut first = None;
    for payload in payloads {
        if let Err(panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(payload)))
        {
            let fault = Fault::panic(panic);
            if first.is_none() {
                first = Some(fault);
            }
        }
    }
    match first {
        Some(fault) => Err(fault),
        None => Ok(()),
    }
}

/// Invalidate borrowed entries before a parent mutation, then release copies.
pub(crate) fn invalidate_children(key: usize) -> Result<()> {
    check(key, Kind::Value)?;
    let removed = LOCAL.with(|local| {
        let mut slots = local
            .0
            .try_borrow_mut()
            .map_err(|_| Fault::new(BUSY, "handle store is already borrowed"))?;
        let slot = slots
            .get_mut(&key)
            .ok_or_else(|| Fault::misuse("invalid value handle"))?;
        if !slot.owned {
            return Err(Fault::misuse(
                "borrowed values cannot be mutation destinations",
            ));
        }
        let children = std::mem::take(&mut slot.children);
        let mut removed = Vec::new();
        for child in children.into_values() {
            remove_tree(child, &mut slots, &mut removed);
        }
        Ok(removed)
    })?;
    drop_all(removed)
}

/// Cache a borrowed child. The returned token lasts until parent mutation/free.
/// `make` builds the child payload. It runs only when no cached token exists for `index`,
/// so a repeated access copies no entry. It runs with no store borrow held.
pub(crate) fn child<T: 'static>(
    parent: usize,
    index: usize,
    make: impl FnOnce() -> Result<T>,
) -> Result<usize> {
    check(parent, Kind::Value)?;
    let existing = LOCAL.with(|local| {
        let slots = local
            .0
            .try_borrow()
            .map_err(|_| Fault::new(BUSY, "handle store is already borrowed"))?;
        Ok(slots
            .get(&parent)
            .and_then(|slot| slot.children.get(&index))
            .copied())
    })?;
    if let Some(key) = existing {
        return Ok(key);
    }
    let key = insert(Kind::Value, make()?, false)?;
    LOCAL.with(|local| {
        let mut slots = local
            .0
            .try_borrow_mut()
            .map_err(|_| Fault::new(BUSY, "handle store is already borrowed"))?;
        slots
            .get_mut(&parent)
            .ok_or_else(|| Fault::misuse("invalid parent handle"))?
            .children
            .insert(index, key);
        Ok(key)
    })
}

/// Consume an owned payload. Borrowed entries cannot become owned by accident.
pub(crate) fn take<T: 'static>(key: usize, kind: Kind) -> Result<T> {
    if let Err(fault) = check(key, kind) {
        if fault.kind == WRONG_THREAD {
            mark_leaked(key);
        }
        return Err(fault);
    }
    let (payload, descendants) = LOCAL.with(|local| {
        let mut slots = local
            .0
            .try_borrow_mut()
            .map_err(|_| Fault::new(BUSY, "handle store is already borrowed"))?;
        let slot = slots
            .get(&key)
            .ok_or_else(|| Fault::misuse("invalid handle"))?;
        if !slot.owned {
            return Err(Fault::misuse("borrowed values cannot be consumed or freed"));
        }
        if !slot.payload.is::<T>() {
            return Err(Fault::misuse("handle payload type mismatch"));
        }
        let slot = slots
            .remove(&key)
            .ok_or_else(|| Fault::misuse("invalid handle"))?;
        let mut removed = Vec::new();
        for child in slot.children.into_values() {
            remove_tree(child, &mut slots, &mut removed);
        }
        metadata().remove(&key);
        Ok((slot.payload, removed))
    })?;
    let value = *payload
        .downcast::<T>()
        .map_err(|_| Fault::misuse("handle payload type mismatch"))?;
    drop_all(descendants)?;
    Ok(value)
}

/// Retain an object reference atomically after validating owner affinity.
pub(crate) fn retain(key: usize) -> Result<()> {
    check(key, Kind::Object)?;
    let meta = metadata();
    let meta = meta
        .get(&key)
        .ok_or_else(|| Fault::misuse("invalid object handle"))?;
    meta.references
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |count| {
            count.checked_add(1)
        })
        .map_err(|_| Fault::misuse("object reference count overflows"))?;
    Ok(())
}

/// Remove one object reference. Return true when the owner must drop payloads.
pub(crate) fn release_reference(key: usize) -> Result<bool> {
    if let Err(fault) = check(key, Kind::Object) {
        if fault.kind == WRONG_THREAD {
            mark_leaked(key);
        }
        return Err(fault);
    }
    let meta = metadata();
    let meta = meta
        .get(&key)
        .ok_or_else(|| Fault::misuse("invalid object handle"))?;
    let previous = meta
        .references
        .try_update(Ordering::AcqRel, Ordering::Relaxed, |count| {
            count.checked_sub(1)
        })
        .map_err(|_| Fault::misuse("object reference count is already zero"))?;
    Ok(previous == 1)
}

/// Remove a borrowed callback argument or scope when its call frame ends.
pub(crate) fn expire(key: usize, kind: Kind) -> Result<()> {
    check(key, kind)?;
    let removed = LOCAL.with(|local| {
        let mut slots = local
            .0
            .try_borrow_mut()
            .map_err(|_| Fault::new(BUSY, "handle store is already borrowed"))?;
        let mut removed = Vec::new();
        remove_tree(key, &mut slots, &mut removed);
        Ok(removed)
    })?;
    drop_all(removed)
}

/// Count live token domains without examining any native payload.
pub(crate) fn live_counts() -> [u64; 4] {
    let mut counts = [0; 4];
    for meta in metadata().values() {
        let index = match meta.kind {
            Kind::Value => 0,
            Kind::Error => 1,
            Kind::Object => 2,
            Kind::Scope => 3,
        };
        counts[index] += 1;
    }
    counts
}
