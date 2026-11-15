# DesignOptRs C application binary interface

This crate adapts the safe `designopt-bridge` crate to C99.
It contains no numerical algorithm and has no Python dependency.
The public contract is [include/designopt.h](include/designopt.h).
The library name is `designopt_c`. It provides dynamic, static, and Rust libraries.

Use the separate Rust, C++, and Julia qualification commands before distributing a build.

## Values and result signals

The exports implement typed values, arrays, records, objects, callbacks, scopes, dispatch, and error evidence.
`dopt_error_details` returns owned typed error evidence. The unreleased ABI version is 1.0.
Real values retain NaN, infinity, and signed zero. None remains separate.
Integer accessors keep signed and unsigned 64-bit types separate.
Boolean constructors accept only 0 and 1. Scalar accessors require exact kinds.
The bridge owns operation argument coercion and numerical-domain checks.

`DOPT_OK` means the binding call completed.
The C layer preserves native termination, success, feasibility, messages, and diagnostic fields.
Warnings use an ordered list of category/message records.
No ABI status certifies convergence or optimality.

Input arrays use signed element strides. The layer copies them to row-major native storage.
The rank limit is 32. Rank zero needs one element.
A zero dimension gives an empty array, regardless of dimension order.
Empty arrays allow NULL data. Empty text allows a NULL byte pointer.
All products and addressed byte spans must fit `isize::MAX`.
Negative strides cannot address before the supplied allocation start.
Zero strides are valid repeated-element views. Noncontiguous positive strides are supported.
Host pointers must still identify valid, aligned, initialized storage.
Pointer arithmetic checks cannot prove that foreign storage exists.

## Ownership and threads

Every C handle initially belongs to its creating operating-system thread.
Global metadata holds only monotonic identities, kind tags, thread identifiers, and atomic reference counts.
Identities are nonzero opaque pointer tokens. The library never dereferences them.
It never reuses an identity, including after failed allocation or scope expiry.
Checked identity exhaustion returns ABI misuse without wrapping the counter.
Native values, `Box<dyn Any>` object states, callbacks, and active scopes stay in thread-local storage.
There is no custom Send or Sync implementation.
Wrong-thread use returns `DOPT_WRONG_THREAD` before native payload access.
Wrong-thread release marks an intentional leak in diagnostics.
Unreleased handles also leak when their owner thread exits.
This avoids host destructors reentering thread-local storage during its destruction.

A frozen dynamic region (`dynamic_region`, `analytical_region`) is native geometry that native code can move to a worker
thread. Its provider record and callbacks stay in thread-local storage of the creating thread, behind a thread-safe handle.
A query on another thread fails with a callback error that names the owner thread, and no host callback runs there.
Native parallel loops run such regions on the calling thread only, or reject them.

Object retain/release counts are atomic. Owner affinity still applies.
Input handles are borrowed and shared before native work or host calls.
Value handles share their tree through a reference count. A clone or an input share costs O(1).
A list or record mutation copies the tree first when another handle or call still shares it.
This copy-on-write rule keeps value semantics: no handle sees another handle's mutation.
Callback arguments move into their borrowed frame handle without a copy.
Object values copy their reference. Object extraction returns a separately owned reference.
Borrowed list and record entries use cached tokens.
Their lifetime ends when any parent value mutates or is freed.
Clone borrowed entries to keep independent ownership.
Borrowed entries and callback arguments cannot be mutation destinations.

Container insertion consumes a valid owned item on success and failure.
A destination/item alias is rejected without consuming the destination.
Borrowed, invalid, or wrong-thread items cannot be consumed.
Wrong-thread items are marked as leaked.
Record insertion copies the key before consuming the item that may own its byte storage.
An invalid UTF-8 key still consumes a valid owned item before the error returns.
These rules avoid double ownership when a caller passes a parent or borrowed child.

## Typed error evidence

`dopt_error_details(e, out, error)` returns a new owned Value on the error's owner thread.
Absent evidence returns owned None. Present evidence is a checked ordered record.
Its `schema` is Text equal to `designopt.error-details/1`.
Fields that were not measured stay None. Nonfinite real bits remain unchanged.
`Fault` moves valid bridge evidence without serialization or real-bit changes.
Every scope error is sanitized before C publication and callback failure capture.
Every error publication and details getter also checks the evidence schema and nested values.
These guards use the safe bridge helper `sanitize_error_details`.
Malformed evidence becomes a checked record with Text `details_validation_error` and the required schema.
The original error category and message stay unchanged.
The invalid payload is dropped, so inconsistent array shapes cannot reach borrowed C data pointers.
Callback failure mapping also preserves checked HostFailure evidence from the live bridge API.
PlainValue cannot hold Object or Callback, so error-free never releases native state or host user_data.
Host wrappers copy evidence to pure host data before moving or rethrowing exceptions.
They attach evidence without replacing an original callback exception's identity.

## Callbacks and panic isolation

Callback registration transfers `user_data` only after successful output publication.
The final owner-thread reference invokes `release(user_data)` once.
The host trampoline must catch every host exception, including release failures.
Rust imports callbacks with the C-unwind convention for defensive Rust panic isolation.
C++ exceptions, `longjmp`, invalid pointers, and allocator aborts remain outside that guarantee.

Host callbacks receive a borrowed positional list and a callback-frame scope.
Neither token remains valid after the invocation returns.
An owned result is consumed on every callback status.
An OK callback with NULL result returns None.
Returning a borrowed argument as an owned result reports callback failure.
The bridge's operation-wide latch preserves the first failure and prevents later host calls.
Host language wrappers retain and rethrow their original exceptions.

Scope requests pass a raw typed argument to the bridge's counted native service.
The C layer does not create numerical probes or alter native accounting.
A scope lease rejects same-scope reentry with Busy before native state access.
Global metadata locks and local handle-store borrows end before each host call.
Release functions also drop native state after local borrows end.
When a native scope service panics, its frame retains the original Rust payload.
The C request returns Panic; later requests on that frame also return Panic.
After host invocation returns, Rust expires borrowed scope/argument tokens before consuming returned storage.
Rust catches secondary returned-result destructor panics during failure cleanup.
It then resumes the original native panic inside Rust, crossing any owning ObjectCell borrow.
The native object lock becomes poisoned before Registry converts the panic.
An earlier original host failure still wins through the registry's shared failure latch.
A service that returns Panic, including a poisoned-object response, also poisons the callback frame.
After host invoke returns, Rust propagates that signal through the outer object borrow.
This conservative policy can poison the outer object without a newly caught panic.
It does not increment `caught_panics`.

Frame expiry and panic capture currently rely on an owner-thread store invariant.
No handle-store borrow crosses host invocation or payload release.
No other thread or host operation can remove the live scope token.
Under these conditions, frame bookkeeping cannot fail.
Future hardening could separate liveness from the store; this repair does not change that design.

Every C export has a panic guard, including kind, version, error-free, and object-release.
A second guard contains panic translation and error publication failures.
Terminal C API panic payloads are deliberately forgotten.
Deferred scope payloads resume within Rust and use the bridge's isolated payload destruction.
Abandoned deferred payloads are forgotten, so their destructors cannot create a second unwind.
`caught_panics`, `callback_failures`, and `leaked_handles` are monotonic diagnostic counters.
`caught_panics` counts actual C API catch sites only.
Bridge error/status conversions and later poisoned-object responses do not increment it.
`leaked_handles` counts distinct IDs with at least one leaked reference, once per ID.
Several retained references that share an object ID do not become several leaked handles.
`live_values`, `live_errors`, `live_objects`, and `live_scopes` describe currently retained tokens.
These live counters count identities, not references.
Valid owned output slots are cleared before a detectable misaligned error output returns ABI misuse.
Foreign readable/writable allocations remain the caller's responsibility.

## Metadata and qualification handoff

`designopt-describe` writes one JSON registry description to standard output.
It never invokes an operation or serializes numerical results.
Its serializer accepts finite descriptive trees and rejects arrays, objects, callbacks, and nonfinite reals.
Optional constructors remain None in Value and null in JSON.
Factory-only class construction errors pass through unchanged from the bridge.

Tests are under `src/ffi/tests/` so pointer fixtures remain inside the permitted FFI directory.
They cover zero sizes, rank/byte overflow, strides, Boolean bytes, UTF-8, and real bit patterns.
They also cover borrowed ownership, consumption on failure, callback latching, scope reentry,
truthful transport status, caught destructor panics, metadata rejection, and wrong-thread leak counts.
`src/ffi/tests/handle_and_scope_lifetimes.rs` protects borrowed-key ownership, swallowed-panic rejection, stale tokens, and immutable borrowed entries.
`src/ffi/tests/callback_panic_and_error_evidence.rs` covers deferred object poisoning, first host identity, secondary destructor panics,
frame expiry before returned-result release, checked ID exhaustion, typed details, and output clearing.
`src/ffi/tests/error_evidence_and_scope_validity.rs` protects error publication, defensive getter validation, and first-message precedence.
It also protects conservative Panic-status propagation without changing the catch counter.
Test fixtures restore every diagnostic counter they change.
They never reset the production identity allocator, because that would reissue expired IDs.
Tests use no numerical method or repository writes.

Run formatting, behavior tests, lint checks, header compilation, and package qualification separately.
Compare exported symbols with the header from computed inventories.
Confirm the release profile keeps panic unwinding.

Copying host arrays into native storage adds one allocation per array.
Boolean arrays keep one additional byte view for C access. Shared handles share that view.
Borrowed child tokens own a Value copy of their entry until parent mutation or release.
A repeated access to the same entry reuses the cached token and copies nothing.
A shared tree stays allocated until its last handle or call releases it.
These choices preserve data and ownership semantics. Benchmark their cost before adding further caches or borrowed buffers.
