# Change log

## Unreleased

### One matching rule for choice names

- Choice names in `dopt_call`, `dopt_new`, and `dopt_call_method` arguments follow the choice-name rule of
  `designopt_core::choice_names`: a user-supplied name matches a valid name when both are equal after the ASCII
  letters `A` to `Z` are lowered and `_` is read as `-`; nothing else changes. The rule reaches the C interface through
  the bridge; no C interface code changes. Result signal: none. Every name that was accepted before selects the same
  choice and gives the same result; the rule only accepts more spellings.
- The rule also covers the Gaussian-process `optimize_hyperparameters` selectors and the population enumerations of the
  bridge, and every bridge error for an unknown choice name lists the canonical names (`<option> must be one of '<a>',
  '<b>'; got '<given>'`). The former texts such as `unknown solver: <name>` change for the C interface. Result signal: none.

### Performance work from the audit of 2026-11-11

These changes implement findings of the read-only performance audit of DesignOptRs. Entries marked "result signal" change a counter, a record, a status, or a seeded result; all other entries keep every output bit-identical.

- designopt-capi: Value handles share their tree through a reference count. `dopt_value_clone` and the input copies of `dopt_call`, `dopt_new`, `dopt_call_method`, and `dopt_scope_request` cost O(1); a list or record mutation copies a shared tree first (copy-on-write), so value semantics stay the same.
- designopt-capi: Repeated `dopt_value_list_get`, `dopt_value_record_entry`, and `dopt_value_record_get` calls reuse the cached borrowed token without copying the entry again.
- designopt-capi: Handle checks for the current thread's handles no longer take the global metadata lock, which removes lock contention between host threads. Statuses and their order are unchanged.
- designopt-capi: Array inputs with row-major contiguous strides are copied with one slice copy; other strides use an incremental offset instead of per-element divisions.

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
