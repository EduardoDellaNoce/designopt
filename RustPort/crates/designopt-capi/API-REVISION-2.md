# C ABI v1.0, unreleased header revision 2

Revision 2 adds exactly one symbol. The original 44 signatures remain unchanged.
`dopt_abi_version()` remains `(1 << 16) | 0` because this ABI is unreleased.

```c
dopt_status dopt_error_details(
    const dopt_error *e,
    dopt_value **out,
    dopt_error **error);
```

`e` is borrowed. `out` receives a new owned Value on the current owner thread.
The caller frees it with `dopt_value_free`.
Absent evidence returns DOPT_OK with an owned NONE value.
Present evidence returns an owned RECORD with TEXT `schema` equal to `designopt.error-details/1`.
Unavailable fields remain NONE. Nonfinite real bits are retained.
Evidence is `PlainValue`: it cannot retain an object or callback.
Freeing an error never releases native object state or host user_data.
Wrong-thread use returns DOPT_WRONG_THREAD before error payload access.

Error mapping keeps kind, message, and valid optional typed evidence losslessly.
Before C publication or callback capture, schema and nested array/record checks validate error evidence.
The details getter revalidates before returning any Value that can expose borrowed array pointers.
Malformed evidence becomes checked `{schema, details_validation_error: Text}` data.
This replacement retains the original error category and message, including the first callback failure.
The implementation uses live `designopt_bridge::sanitize_error_details` at all three error publication boundaries.
The helper takes and returns `Option<Box<PlainValue>>`; it requires no error-category conversion.
It returns None and valid evidence unchanged, retaining every real bit.
Checked `HostFailure.details` keeps the same publication contract.
Original callback exceptions remain first-failure identity in the host wrapper.
Copy native details to pure host data, then attach them to that original exception.
Do not replace the stored exception with a newly constructed native exception.
Do not retain a C Value handle inside a movable host exception.

All opaque identities become monotonic nonzero tokens. Expired IDs are never reused.
Checked identity exhaustion returns DOPT_ABI_MISUSE. Tokens are never dereferenced.
Borrowed entries and callback arguments cannot be mutation destinations.
Owned insertion items remain consumed on failure, including bad UTF-8 keys.
Record insertion copies the key before consuming the item that may own its storage.

Native scope-service panics poison the callback frame. Later requests return PANIC.
An ordinary PANIC service reply, including an existing poisoned-object response, also poisons the frame.
Rust conservatively propagates that signal through the outer object borrow after host invoke returns.
This propagation is not a newly caught CAPI panic.
The C request returns PANIC without unwinding through host code.
After the host returns, Rust expires the frame and cleans the returned result.
Rust then resumes the saved native panic within Rust, poisoning active native object borrows.
The outer call cannot succeed after a swallowed native scope panic.
Earlier original callback exceptions keep first-failure precedence.

`caught_panics` counts actual CAPI catches only.
Bridge-converted errors and repeated poisoned-object responses do not increment it.
`leaked_handles` counts distinct IDs with at least one leaked reference, once per ID.
`live_*` fields count IDs, not retained object references.

Valid owned output slots are cleared before rejecting a misaligned error output.
Foreign readable/writable storage remains the caller's responsibility.
This revision does not attempt operating-system validation of foreign addresses.

Root qualifies each live implementation change against this API contract.
Root owns all builds, RED/GREEN execution, integration, and wrapper qualification.
