//! Strict Python-style positional and keyword argument binding without Python.
//!
//! Defaults remain in the family handler. `default_doc` describes a default;
//! it never inserts, rounds, or changes a runtime argument value.

use crate::{BridgeError, BridgeResult, CallbackRef, ObjectRef, Value, ValueKind};

/// Accepted parameter kinds. Optional accepts explicit None or its inner kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamKind {
    Any,
    None,
    Bool,
    Int,
    UInt,
    Real,
    Text,
    List,
    Record,
    RealArray,
    BoolArray,
    IndexArray,
    Object,
    Callback,
    Optional(&'static ParamKind),
}

/// One public parameter. Missing optional parameters stay absent in Args.
#[derive(Clone, Copy, Debug)]
pub struct Param {
    pub name: &'static str,
    pub kind: ParamKind,
    pub required: bool,
    pub keyword_only: bool,
    pub default_doc: Option<&'static str>,
}

/// Validated arguments bound to parameter names in signature order.
///
/// `Args` borrows each argument from the input tree for the duration of the call.
/// Binding therefore copies no argument data. A handler that keeps a value clones it explicitly.
#[derive(Clone, Debug)]
pub struct Args<'a> {
    values: Vec<(&'static str, &'a Value)>,
}

impl ParamKind {
    /// Return a stable schema name. Optional kinds use the `optional_` prefix.
    pub fn name(&self) -> String {
        match self {
            Self::Optional(inner) => format!("optional_{}", inner.name()),
            Self::Any => "any".into(),
            Self::None => "none".into(),
            Self::Bool => "bool".into(),
            Self::Int => "int".into(),
            Self::UInt => "uint".into(),
            Self::Real => "real".into(),
            Self::Text => "text".into(),
            Self::List => "list".into(),
            Self::Record => "record".into(),
            Self::RealArray => "real_array".into(),
            Self::BoolArray => "bool_array".into(),
            Self::IndexArray => "index_array".into(),
            Self::Object => "object".into(),
            Self::Callback => "callback".into(),
        }
    }

    /// Check one typed value. Scalar checks preserve strict Boolean and integer rules.
    pub fn check(&self, value: &Value) -> BridgeResult<()> {
        let kind = match self {
            Self::Any => return Ok(()),
            Self::Optional(inner) => {
                return if matches!(value, Value::None) {
                    Ok(())
                } else {
                    inner.check(value)
                };
            }
            Self::Real => return value.as_real().map(|_| ()),
            Self::Int => return value.as_int().map(|_| ()),
            Self::UInt => return value.as_uint().map(|_| ()),
            Self::None => ValueKind::None,
            Self::Bool => ValueKind::Bool,
            Self::Text => ValueKind::Text,
            Self::List => ValueKind::List,
            Self::Record => ValueKind::Record,
            Self::RealArray => ValueKind::RealArray,
            Self::BoolArray => ValueKind::BoolArray,
            Self::IndexArray => ValueKind::IndexArray,
            Self::Object => ValueKind::Object,
            Self::Callback => ValueKind::Callback,
        };
        if value.kind() == kind {
            Ok(())
        } else {
            Err(BridgeError::type_error(format!("expected {}", self.name())))
        }
    }
}

impl<'a> Args<'a> {
    /// Bind `{positional: LIST, keywords: RECORD}` to a static parameter signature.
    /// Either envelope field may be omitted. Reject unknown, repeated, or missing required arguments.
    /// Check the signature structure first, because `params` can be any parameter slice.
    /// The returned arguments borrow `input`, so `input` must outlive them.
    pub fn bind(params: &'static [Param], input: &'a Value) -> BridgeResult<Self> {
        check_params(params)?;
        Self::bind_registered(params, input)
    }

    /// Bind arguments to a signature that registration already checked with `check_params`.
    ///
    /// Validate the input tree once. The envelope reads below then use direct pattern matches,
    /// because a second validation of the same tree cannot fail. The errors and their order
    /// are the same as in `bind` for every registered signature.
    pub(crate) fn bind_registered(
        params: &'static [Param],
        input: &'a Value,
    ) -> BridgeResult<Self> {
        input.validate()?;
        let Value::Record(entries) = input else {
            return Err(BridgeError::type_error("expected a record"));
        };
        for (key, _) in entries {
            if key != "positional" && key != "keywords" {
                return Err(BridgeError::invalid(format!(
                    "unknown argument envelope key: {key}"
                )));
            }
        }
        let field = |name: &str| {
            entries
                .iter()
                .find(|(key, _)| key == name)
                .map(|(_, value)| value)
        };
        let positional = field("positional")
            .map(Value::as_list)
            .transpose()?
            .unwrap_or(&[]);
        let keywords: &[(String, Value)] = match field("keywords") {
            None => &[],
            Some(Value::Record(entries)) => entries,
            Some(_) => return Err(BridgeError::type_error("expected a record")),
        };
        let positional_params: Vec<&Param> =
            params.iter().filter(|param| !param.keyword_only).collect();
        if positional.len() > positional_params.len() {
            return Err(BridgeError::invalid("too many positional arguments"));
        }
        for (key, _) in keywords {
            if !params.iter().any(|param| param.name == key) {
                return Err(BridgeError::invalid(format!(
                    "unexpected keyword argument: {key}"
                )));
            }
        }
        let mut values = Vec::new();
        for param in params {
            let positional_value = positional_params
                .iter()
                .position(|item| item.name == param.name)
                .and_then(|index| positional.get(index));
            let keyword_value = keywords
                .iter()
                .find(|(key, _)| key == param.name)
                .map(|(_, value)| value);
            if positional_value.is_some() && keyword_value.is_some() {
                return Err(BridgeError::invalid(format!(
                    "multiple values for argument: {}",
                    param.name
                )));
            }
            if let Some(value) = positional_value.or(keyword_value) {
                param.kind.check(value)?;
                values.push((param.name, value));
            } else if param.required {
                return Err(BridgeError::invalid(format!(
                    "missing required argument: {}",
                    param.name
                )));
            }
        }
        Ok(Self { values })
    }

    /// Borrow a supplied argument. Return None only when the argument was omitted.
    pub fn get(&self, name: &str) -> Option<&Value> {
        self.values
            .iter()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| *value)
    }

    /// Borrow a supplied non-None argument. Both omission and explicit None return None.
    pub fn optional(&self, name: &str) -> Option<&Value> {
        self.get(name).filter(|value| !matches!(value, Value::None))
    }

    /// Borrow a required argument or return a named missing-argument error.
    pub fn required(&self, name: &str) -> BridgeResult<&Value> {
        self.get(name)
            .ok_or_else(|| BridgeError::invalid(format!("missing required argument: {name}")))
    }

    /// Extract a real scalar; accept integers and preserve nonfinite Real values.
    pub fn real(&self, name: &str) -> BridgeResult<f64> {
        self.required(name)?.as_real()
    }
    /// Extract a signed integer; reject Real and Boolean values.
    pub fn integer(&self, name: &str) -> BridgeResult<i64> {
        self.required(name)?.as_int()
    }
    /// Extract an unsigned integer; reject negative, Real, and Boolean values.
    pub fn unsigned(&self, name: &str) -> BridgeResult<u64> {
        self.required(name)?.as_uint()
    }
    /// Extract an integer in the platform's usize range.
    pub fn usize(&self, name: &str) -> BridgeResult<usize> {
        self.required(name)?.as_usize()
    }
    /// Extract an actual Boolean scalar.
    pub fn boolean(&self, name: &str) -> BridgeResult<bool> {
        self.required(name)?.as_bool()
    }
    /// Borrow a text argument.
    pub fn text(&self, name: &str) -> BridgeResult<&str> {
        self.required(name)?.as_text()
    }
    /// Borrow an ordered list argument.
    pub fn list(&self, name: &str) -> BridgeResult<&[Value]> {
        self.required(name)?.as_list()
    }
    /// Borrow a unique ordered record argument.
    pub fn record(&self, name: &str) -> BridgeResult<&[(String, Value)]> {
        self.required(name)?.as_record()
    }
    /// Borrow real array shape and row-major data, including nonfinite data.
    pub fn real_array(&self, name: &str) -> BridgeResult<(&[usize], &[f64])> {
        self.required(name)?.as_real_array()
    }
    /// Borrow Boolean array shape and row-major data.
    pub fn bool_array(&self, name: &str) -> BridgeResult<(&[usize], &[bool])> {
        self.required(name)?.as_bool_array()
    }
    /// Borrow unsigned-index array shape and row-major data.
    pub fn index_array(&self, name: &str) -> BridgeResult<(&[usize], &[u64])> {
        self.required(name)?.as_index_array()
    }
    /// Borrow an owner-thread-checked object reference.
    pub fn object(&self, name: &str) -> BridgeResult<&ObjectRef> {
        self.required(name)?.as_object()
    }
    /// Borrow an owner-thread-checked callback reference.
    pub fn callback(&self, name: &str) -> BridgeResult<&CallbackRef> {
        self.required(name)?.as_callback()
    }

    /// Check an options record against family-owned allowed keys and return its entries.
    /// `family="point"` produces the exact message `unknown point option: <name>`.
    pub fn options<'v>(
        value: &'v Value,
        family: &str,
        allowed: &[&str],
    ) -> BridgeResult<&'v [(String, Value)]> {
        let entries = value.as_record()?;
        for (key, _) in entries {
            if !allowed.contains(&key.as_str()) {
                return Err(BridgeError::invalid(format!(
                    "unknown {family} option: {key}"
                )));
            }
        }
        Ok(entries)
    }
}

/// Validate signature structure so binding never ignores duplicate parameter names.
pub(crate) fn check_params(params: &[Param]) -> BridgeResult<()> {
    let mut keyword_only = false;
    let mut optional_positional = false;
    for (index, param) in params.iter().enumerate() {
        if param.name.is_empty()
            || params[..index]
                .iter()
                .any(|previous| previous.name == param.name)
        {
            return Err(BridgeError::invalid(format!(
                "invalid or duplicate parameter name: {}",
                param.name
            )));
        }
        if keyword_only && !param.keyword_only {
            return Err(BridgeError::invalid(
                "positional parameter follows a keyword-only parameter",
            ));
        }
        keyword_only |= param.keyword_only;
        if !param.keyword_only {
            if optional_positional && param.required {
                return Err(BridgeError::invalid(
                    "required positional parameter follows an optional parameter",
                ));
            }
            optional_positional |= !param.required;
        }
    }
    Ok(())
}
