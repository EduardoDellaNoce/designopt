//! Small safe adapter to the bridge API. No numerical formulas live here.
use super::{
    handles::{self, Kind},
    status::{Fault, Result},
};
use designopt_bridge::{BridgeError, ObjectRef, Registry, Value, Warning, sanitize_error_details};
use std::fmt::Write;
use std::sync::OnceLock;

static REGISTRY: OnceLock<Registry> = OnceLock::new();

/// Build immutable operation metadata once. No native objects or callbacks are stored here.
fn registry() -> &'static Registry {
    REGISTRY.get_or_init(Registry::standard)
}

/// Preserve status/message and sanitize evidence before scope capture or C publication.
/// Valid evidence retains its bits. Malformed evidence becomes checked diagnostic data.
pub(crate) fn fault(error: BridgeError) -> Fault {
    Fault {
        kind: error.kind as i32,
        message: error.message,
        details: sanitize_error_details(error.details),
    }
}

/// Keep a stable class-name buffer beside a non-Send native object reference.
pub(crate) struct StoredObject {
    pub(crate) object: ObjectRef,
    pub(crate) class: String,
}
impl StoredObject {
    /// Own one bridge reference and copy its registered class name.
    pub(crate) fn new(object: ObjectRef) -> Self {
        let class = object.class().to_owned();
        Self { object, class }
    }
}

/// Clone an object after validating its opaque token and owner thread.
pub(crate) fn copy_object(key: usize) -> Result<ObjectRef> {
    handles::with::<StoredObject, _>(key, Kind::Object, |stored| Ok(stored.object.clone()))
}

/// Return an exact object Value reference; reject every other Value kind.
pub(crate) fn as_object(value: &Value) -> Result<ObjectRef> {
    value.as_object().cloned().map_err(fault)
}

/// Wrap a native object without changing ownership of other handles.
pub(crate) fn object_value(object: ObjectRef) -> Value {
    Value::Object(object)
}

/// Return the ABI's exact variant number without scalar coercion.
pub(crate) fn kind(value: &Value) -> i32 {
    value.kind() as i32
}

/// Make a checked real array, preserving every IEEE 754 real bit pattern.
pub(crate) fn real_array(shape: Vec<usize>, data: Vec<f64>) -> Result<Value> {
    Value::real_array(shape, data).map_err(fault)
}

/// Make a Boolean array from already checked bytes in the domain {0,1}.
pub(crate) fn bool_array(shape: Vec<usize>, data: Vec<u8>) -> Result<Value> {
    Value::bool_array(shape, data.into_iter().map(|v| v != 0).collect()).map_err(fault)
}

/// Make an unsigned-index array without changing integer width.
pub(crate) fn index_array(shape: Vec<usize>, data: Vec<u64>) -> Result<Value> {
    Value::index_array(shape, data).map_err(fault)
}

/// Create an empty ordered record. It contains no duplicate keys.
pub(crate) fn empty_record() -> Value {
    Value::Record(Vec::new())
}

/// Create a checked record from static field names and owned values.
pub(crate) fn record(entries: Vec<(&str, Value)>) -> Result<Value> {
    Value::record(
        entries
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect(),
    )
    .map_err(fault)
}

/// Insert a unique key. Consume `item` only after validation succeeds.
/// The caller keeps a rejected item outside every handle-store borrow.
pub(crate) fn record_insert(
    value: &mut Value,
    key: String,
    item: &mut Option<Value>,
) -> Result<()> {
    match value {
        Value::Record(entries) => {
            if entries.iter().any(|(existing, _)| existing == &key) {
                return Err(Fault::input(format!("duplicate record key: {key}")));
            }
            let item = item
                .take()
                .ok_or_else(|| Fault::misuse("item was already consumed"))?;
            entries.push((key, item));
            Ok(())
        }
        _ => Err(Fault::expected("Record")),
    }
}

/// Return a record's length without materializing its entries.
pub(crate) fn record_len(value: &Value) -> Result<usize> {
    match value {
        Value::Record(entries) => Ok(entries.len()),
        _ => Err(Fault::expected("Record")),
    }
}

/// Borrow one record entry by its checked zero-based index.
pub(crate) fn record_entry(value: &Value, index: usize) -> Result<(&str, &Value)> {
    match value {
        Value::Record(entries) => entries
            .get(index)
            .map(|(key, value)| (key.as_str(), value))
            .ok_or_else(|| Fault::input("record index is out of bounds")),
        _ => Err(Fault::expected("Record")),
    }
}

/// Borrow a unique record entry and its stable insertion index, or report a missing key.
pub(crate) fn record_get<'a>(value: &'a Value, key: &str) -> Result<(usize, &'a Value)> {
    match value {
        Value::Record(entries) => entries
            .iter()
            .enumerate()
            .find(|(_, (name, _))| name == key)
            .map(|(index, (_, value))| (index, value))
            .ok_or_else(|| Fault::input(format!("record key is not present: {key}"))),
        _ => Err(Fault::expected("Record")),
    }
}

/// Copy ordered bridge warnings into the C ABI's documented list of records.
fn warnings(values: Vec<Warning>) -> Result<Value> {
    Ok(Value::List(
        values
            .into_iter()
            .map(|warning| {
                record(vec![
                    ("category", Value::Text(warning.category)),
                    ("message", Value::Text(warning.message)),
                ])
            })
            .collect::<Result<Vec<_>>>()?,
    ))
}

/// Describe registered metadata only. No operation or numerical workload is run.
pub(crate) fn describe() -> Result<Value> {
    let value = registry().describe();
    value.validate().map_err(fault)?;
    Ok(value)
}

/// Run a named bridge operation with copied arguments and ordered warnings.
pub(crate) fn call(name: &str, args: &Value) -> Result<(Value, Value)> {
    let output = registry().call(name, args).map_err(fault)?;
    Ok((output.value, warnings(output.warnings)?))
}

/// Construct a registered native object and preserve its warning order.
pub(crate) fn new_object(name: &str, args: &Value) -> Result<(ObjectRef, Value)> {
    let output = registry().new_object(name, args).map_err(fault)?;
    Ok((output.object, warnings(output.warnings)?))
}

/// Dispatch a method or getter through the safe bridge's native object checks.
pub(crate) fn call_method(object: &ObjectRef, name: &str, args: &Value) -> Result<(Value, Value)> {
    let output = registry().call_method(object, name, args).map_err(fault)?;
    Ok((output.value, warnings(output.warnings)?))
}

/// Produce JSON from registry descriptions only. Reject arrays and runtime handles.
pub(crate) fn metadata_json() -> Result<String> {
    encode_metadata(&describe()?)
}

/// Encode a finite descriptive Value tree. Never map NaN or infinity to null.
pub(crate) fn encode_metadata(value: &Value) -> Result<String> {
    let mut json = String::new();
    append_metadata(value, &mut json)?;
    Ok(json)
}

/// Append a JSON string, including correct escaping for control characters.
fn append_text(text: &str, json: &mut String) {
    json.push('"');
    for ch in text.chars() {
        match ch {
            '"' => json.push_str("\\\""),
            '\\' => json.push_str("\\\\"),
            '\n' => json.push_str("\\n"),
            '\r' => json.push_str("\\r"),
            '\t' => json.push_str("\\t"),
            ch if ch <= '\u{1f}' => {
                let _ = write!(json, "\\u{:04x}", ch as u32);
            }
            ch => json.push(ch),
        }
    }
    json.push('"');
}

/// Append one descriptive node. Reject nonfinite real values and every array/handle.
fn append_metadata(value: &Value, json: &mut String) -> Result<()> {
    match value {
        Value::None => json.push_str("null"),
        Value::Bool(value) => json.push_str(if *value { "true" } else { "false" }),
        Value::Int(value) => json.push_str(&value.to_string()),
        Value::UInt(value) => json.push_str(&value.to_string()),
        Value::Real(value) if value.is_finite() => json.push_str(&value.to_string()),
        Value::Text(text) => append_text(text, json),
        Value::List(values) => {
            json.push('[');
            for (index, value) in values.iter().enumerate() {
                if index > 0 {
                    json.push(',');
                }
                append_metadata(value, json)?;
            }
            json.push(']');
        }
        Value::Record(entries) => {
            json.push('{');
            for (index, (key, value)) in entries.iter().enumerate() {
                if index > 0 {
                    json.push(',');
                }
                append_text(key, json);
                json.push(':');
                append_metadata(value, json)?;
            }
            json.push('}');
        }
        _ => {
            return Err(Fault::input(
                "metadata JSON requires a finite descriptive tree without arrays or handles",
            ));
        }
    }
    Ok(())
}
