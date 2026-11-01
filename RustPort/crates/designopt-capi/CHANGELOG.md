# Change log

## Unreleased

- Reject every nonzero callback `flags` value. Remove `DOPT_CALLBACK_THREAD_SAFE`, which had no effect, and the hand-kept symbol count.
- Add C ABI v1.0 with typed values, checked strided arrays, objects, callbacks, scopes, and diagnostics.
- Expose numerical workflows through the safe operation bridge without requiring Python.
- Add `dopt_error_details` for owned plain evidence, with None distinct from measured zero.
- Preserve nonfinite real bits, ordered warnings, native solver outcomes, and first host failures.
- Copy borrowed record keys before consuming their owner. Reject mutation through borrowed handles.
- Use checked, nonrepeating handle identities. Report owner-thread misuse and distinct leaked identities.
- Expire scopes before returned callback storage is released.
- Resume caught native scope panics inside Rust after foreign invocation returns, preserving object poisoning.
- Isolate secondary destructor panics and retain the first failure and later native panic evidence.
- Sanitize malformed error evidence before publishing values or exposing array pointers.
- Clear valid owned outputs before returning detectable output-alignment errors.
- Add metadata-only `designopt-describe`. Numerical results use typed values, not JSON.
