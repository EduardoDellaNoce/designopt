#ifndef DESIGNOPT_H_INCLUDED
#define DESIGNOPT_H_INCLUDED

/* DesignOptRs C ABI v1.0, unreleased.
 * This header needs only C99 standard headers.
 *
 * A dopt_status reports only whether a binding call completed. Algorithm status,
 * success, feasibility, and non-convergence remain in the native result fields.
 * None, NaN, and infinity remain distinct. No status certifies optimality.
 *
 * All handles are owner-thread-affine in v1, including plain values and errors.
 * Pass live library handles only. Do not overlap access, mutation, or release
 * to the same handle. Retain an object before transferring an owned reference.
 * Wrong-thread calls return DOPT_WRONG_THREAD before native state access.
 * Wrong-thread release intentionally leaks and increments leaked_handles.
 * Handles that are not released when their owner thread exits also leak.
 * A frozen dynamic region is native geometry that native code can move to a
 * worker thread. Its callbacks stay on the creating thread: a query on another
 * thread fails with a callback error that names the owner thread, and no host
 * callback runs there.
 * Error-free has no return value: inspect diagnostics for a leaked error.
 * Handle identities are nonzero monotonic tokens, never storage addresses.
 * The library never dereferences a handle token or reissues an expired token.
 * Identity exhaustion returns DOPT_ABI_MISUSE without wrapping or reusing IDs.
 *
 * Except for opaque handle tokens, every non-NULL input pointer must have
 * valid, correctly aligned storage for its stated length/type. Every output
 * pointer must refer to writable storage.
 * Pointer validity cannot be checked by this library. Outputs must not alias
 * inputs or each other. NULL output pointers are invalid. Lengths and byte
 * spans must fit PTRDIFF_MAX. No pointer may wrap the address space.
 * Text is length-delimited UTF-8; embedded NUL bytes are allowed.
 * NULL text/data/shape pointers are allowed only for zero-sized spans.
 * Rank is at most 32. Rank zero describes one scalar element.
 * Array strides are signed ELEMENT strides; NULL means row-major contiguous.
 * data points to element zero of a data_len-element allocation. Every addressed
 * offset must lie in [0,data_len). A negative stride cannot address before data.
 * Shape products, stride arithmetic, and addressed byte spans are checked.
 * Boolean scalars and addressed Boolean array elements must be 0 or 1.
 *
 * Returned output handles are owned, except explicitly borrowed accessors.
 * Input values are copied before native work; host buffers are never retained.
 * Value handles share their tree: a clone or an input share costs O(1). A list
 * or record mutation first copies a tree that another handle or call still
 * shares (copy-on-write), so no handle sees the mutation of another handle.
 * Borrowed text/array/list/record pointers last until parent mutation or free.
 * Borrowed list/record entries must never be freed or used as consumed items.
 * Clone a borrowed value to obtain ownership. Object extraction retains it.
 * Borrowed entries and callback arguments cannot be mutation destinations.
 * list_push and record_insert consume a valid owned item even on failure.
 * The destination and item must be different handles. An alias is ABI misuse;
 * it leaves the destination owned and unchanged. Invalid, borrowed, or
 * wrong-thread items cannot be consumed. A wrong-thread item is leaked.
 * Duplicate record keys are rejected. Record order is insertion order.
 *
 * Callback registration transfers user_data ownership only on DOPT_OK.
 * invoke must catch ALL host exceptions and return DOPT_CALLBACK_FAILED.
 * release must catch ALL host exceptions and must not unwind. Rust also catches
 * unwindable callback panics, but cannot contain C++ exceptions or longjmp.
 * release runs once when the last Rust callback reference drops on its owner.
 * A wrong-thread release leaks that reference instead of invoking host code.
 * args and scope are borrowed only during invoke. NULL result with DOPT_OK is
 * None. A non-NULL callback result must be a fresh owned value on this thread.
 * It is consumed on every callback status. Returning args or a borrowed child
 * breaks ownership: the native operation fails with DOPT_CALLBACK_FAILED.
 * Set a failure message through dopt_scope_set_message.
 * The first callback failure stays latched for the native operation. Later
 * callback attempts do not invoke host code. No host exception crosses C.
 * Scope requests are synchronous counted native probes. A scope is invalid
 * after invoke returns. Reentrant use of an active scope returns DOPT_BUSY.
 * A scope-service Rust panic poisons its frame; later requests return PANIC.
 * After invoke returns, Rust resumes that panic inside Rust to poison any
 * active native object borrow. Handling the inner status cannot restore OK.
 * A PANIC status returned by a service, including a poisoned-object response,
 * also poisons the frame and outer object borrow after invoke returns. This
 * conservative propagation does not count as a newly caught CAPI panic.
 * An earlier host exception still takes precedence at the outer boundary.
 *
 * Every export catches Rust unwind panics. Build with panic=unwind.
 * Allocation exhaustion can abort under the Rust allocator contract.
 */

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(DESIGNOPT_C_SHARED)
# if defined(DESIGNOPT_C_BUILD)
#  define DOPT_API __declspec(dllexport)
# else
#  define DOPT_API __declspec(dllimport)
# endif
#else
# define DOPT_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef int32_t dopt_status;
enum {
    DOPT_OK = 0,               /* The binding call completed. */
    DOPT_INVALID_INPUT = 1,    /* An input is outside its domain: size, shape, key, UTF-8, Boolean byte, or argument value. */
    DOPT_TYPE_ERROR = 2,       /* A value has another kind than required. No coercion occurs. */
    DOPT_NUMERICAL_ERROR = 3,  /* A numerical method could not produce its result. */
    DOPT_EVALUATION_ERROR = 4, /* A native model could not evaluate its inputs. */
    DOPT_IO_ERROR = 5,         /* A file or another input/output resource is not accessible. */
    DOPT_CALLBACK_FAILED = 6,  /* A host callback failed or returned an invalid result. */
    DOPT_UNSUPPORTED = 7,      /* The operation, class, member, or feature is not available. */
    DOPT_BUSY = 8,             /* A reentrant call found the object, scope, or handle store in use. */
    DOPT_WRONG_THREAD = 9,     /* A handle or callback is used outside its owner thread. */
    DOPT_ABI_MISUSE = 10,      /* The caller broke the pointer or handle rules of this header. */
    DOPT_PANIC = 11            /* A Rust panic was caught, or an earlier panic poisoned the state. */
};

enum {
    DOPT_NONE = 0, DOPT_BOOL = 1, DOPT_INT = 2, DOPT_UINT = 3,
    DOPT_REAL = 4, DOPT_TEXT = 5, DOPT_LIST = 6, DOPT_RECORD = 7,
    DOPT_REAL_ARRAY = 8, DOPT_BOOL_ARRAY = 9, DOPT_INDEX_ARRAY = 10,
    DOPT_OBJECT = 11, DOPT_CALLBACK = 12
};

typedef struct dopt_value dopt_value;
typedef struct dopt_error dopt_error;
typedef struct dopt_object dopt_object;
typedef struct dopt_scope dopt_scope;

typedef struct dopt_callback {
    uint32_t struct_size; /* Must equal sizeof(dopt_callback). */
    uint32_t flags;       /* Reserved. Must be zero. Every callback stays on its owner thread. */
    void *user_data;
    dopt_status (*invoke)(void *, const dopt_value *, dopt_scope *, dopt_value **);
    void (*release)(void *);
} dopt_callback;

/* Version is (major << 16) | minor. Zero is reserved for a caught panic. */
DOPT_API uint32_t dopt_abi_version(void);
/* Return the registry's descriptive Value tree. It contains no numerical run. */
DOPT_API dopt_status dopt_describe(dopt_value **out, dopt_error **error);
/* kind returns the stored non-OK status, or a handle-access failure. */
DOPT_API dopt_status dopt_error_kind(const dopt_error *e);
DOPT_API dopt_status dopt_error_message(const dopt_error *e, const char **utf8, size_t *len);
/* Return an owned clone of pure typed error evidence.
 * Return owned NONE when details are unavailable. Present details are a RECORD
 * with TEXT schema "designopt.error-details/1". Unavailable fields stay NONE. Error evidence
 * cannot hold OBJECT or CALLBACK, so error_free never releases host/native state.
 * Error publication and this getter check schema, nested records, and array
 * shapes. Malformed evidence becomes a checked schema record with a TEXT
 * details_validation_error field. The original error category/message stay.
 * Copy details to pure host data before moving/rethrowing an exception to another
 * thread; the returned Value handle itself remains owner-thread-affine. */
DOPT_API dopt_status dopt_error_details(const dopt_error *e, dopt_value **out, dopt_error **error);
DOPT_API void dopt_error_free(dopt_error *e);

/* Constructors return owned values. NULL error is allowed; errors are optional.
 * On failure, valid owned output slots are NULL, including when a misaligned
 * error-output slot is rejected. Unreadable/unwritable pointers violate the
 * caller storage contract and are outside this guarantee. Primitive accessors require the
 * exact Value kind; they perform no Boolean, integer, or real coercion. */
DOPT_API dopt_status dopt_value_new_none(dopt_value **out);
DOPT_API dopt_status dopt_value_new_bool(uint8_t v, dopt_value **out, dopt_error **error);
DOPT_API dopt_status dopt_value_new_int(int64_t v, dopt_value **out);
DOPT_API dopt_status dopt_value_new_uint(uint64_t v, dopt_value **out);
DOPT_API dopt_status dopt_value_new_real(double v, dopt_value **out);
DOPT_API dopt_status dopt_value_new_text(const char *utf8, size_t len, dopt_value **out, dopt_error **error);
DOPT_API dopt_status dopt_value_new_real_array(const double *data, size_t data_len, size_t ndim, const size_t *shape, const ptrdiff_t *strides, dopt_value **out, dopt_error **error);
DOPT_API dopt_status dopt_value_new_bool_array(const uint8_t *data, size_t data_len, size_t ndim, const size_t *shape, const ptrdiff_t *strides, dopt_value **out, dopt_error **error);
DOPT_API dopt_status dopt_value_new_index_array(const uint64_t *data, size_t data_len, size_t ndim, const size_t *shape, const ptrdiff_t *strides, dopt_value **out, dopt_error **error);
DOPT_API dopt_status dopt_value_new_list(dopt_value **out);
DOPT_API dopt_status dopt_value_list_push(dopt_value *list, dopt_value *item, dopt_error **error);
DOPT_API dopt_status dopt_value_new_record(dopt_value **out);
DOPT_API dopt_status dopt_value_record_insert(dopt_value *record, const char *key, size_t key_len, dopt_value *item, dopt_error **error);
DOPT_API dopt_status dopt_value_new_object(dopt_object *object, dopt_value **out, dopt_error **error);
DOPT_API dopt_status dopt_value_new_callback(const dopt_callback *callback, dopt_value **out, dopt_error **error);
/* kind returns -DOPT_* on failure; valid kind values are nonnegative. */
DOPT_API int32_t dopt_value_kind(const dopt_value *v);
DOPT_API dopt_status dopt_value_as_bool(const dopt_value *v, uint8_t *out);
DOPT_API dopt_status dopt_value_as_int(const dopt_value *v, int64_t *out);
DOPT_API dopt_status dopt_value_as_uint(const dopt_value *v, uint64_t *out);
DOPT_API dopt_status dopt_value_as_real(const dopt_value *v, double *out);
DOPT_API dopt_status dopt_value_as_text(const dopt_value *v, const char **utf8, size_t *len);
/* shape/data are borrowed. Empty data may be NULL; read no elements in that case. */
DOPT_API dopt_status dopt_value_array(const dopt_value *v, size_t *ndim, const size_t **shape, const void **row_major_data);
DOPT_API dopt_status dopt_value_list_len(const dopt_value *v, size_t *len);
DOPT_API dopt_status dopt_value_list_get(const dopt_value *v, size_t index, const dopt_value **item);
DOPT_API dopt_status dopt_value_record_len(const dopt_value *v, size_t *len);
DOPT_API dopt_status dopt_value_record_entry(const dopt_value *v, size_t index, const char **key, size_t *key_len, const dopt_value **item);
/* Missing keys return DOPT_INVALID_INPUT. No sentinel value replaces None. */
DOPT_API dopt_status dopt_value_record_get(const dopt_value *v, const char *key, size_t key_len, const dopt_value **item);
DOPT_API dopt_status dopt_value_as_object(const dopt_value *v, dopt_object **retained_out);
DOPT_API dopt_status dopt_value_clone(const dopt_value *v, dopt_value **out, dopt_error **error);
/* Free/release accept NULL as a no-op. Borrowed value release is ABI misuse. */
DOPT_API dopt_status dopt_value_free(dopt_value *v);
DOPT_API dopt_status dopt_object_retain(dopt_object *o);
DOPT_API dopt_status dopt_object_release(dopt_object *o);
DOPT_API dopt_status dopt_object_class(const dopt_object *o, const char **utf8, size_t *len);

/* args is RECORD {"positional": LIST, "keywords": RECORD}.
 * result/out and warnings are required. warnings is an owned LIST of records
 * {category: TEXT, message: TEXT}. Both owned outputs are NULL on failure. */
DOPT_API dopt_status dopt_call(const char *op, size_t op_len, const dopt_value *args, dopt_value **result, dopt_value **warnings, dopt_error **error);
DOPT_API dopt_status dopt_new(const char *cls, size_t cls_len, const dopt_value *args, dopt_object **out, dopt_value **warnings, dopt_error **error);
DOPT_API dopt_status dopt_call_method(dopt_object *o, const char *method, size_t len, const dopt_value *args, dopt_value **result, dopt_value **warnings, dopt_error **error);
DOPT_API dopt_status dopt_scope_request(dopt_scope *s, const char *service, size_t len, const dopt_value *args, dopt_value **result, dopt_error **error);
DOPT_API dopt_status dopt_scope_set_message(dopt_scope *s, const char *utf8, size_t len);
/* Snapshot counters as a Value RECORD. No diagnostics reset occurs.
 * leaked_handles counts distinct identities with at least one leaked reference,
 * once per identity. It does not count every retained reference. live_* counts
 * identities. caught_panics counts actual CAPI catches, not bridge poison-status
 * responses or errors already converted by the bridge. */
DOPT_API dopt_status dopt_diagnostics(dopt_value **out, dopt_error **error);

#ifdef __cplusplus
}
#endif
#endif
