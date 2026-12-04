//! Strict binding of positional and keyword arguments to an operation signature.
//!
//! A call passes one record `{positional: LIST, keywords: RECORD}`, the two parts of a Python
//! call. [`Args::bind`] matches the parts to a static [`Param`] signature with the rules of a
//! Python call: each parameter gets at most one value, an unknown keyword fails, and a missing
//! required parameter fails. Binding inserts no default. An omitted optional parameter stays
//! absent, and the family handler applies its default.

use crate::{BridgeError, BridgeResult, CallbackRef, ObjectRef, Value, ValueKind};

/// The value kind that a parameter accepts.
///
/// Each kind accepts the [`Value`] variant of the same name, except as stated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamKind {
    /// Any value; the handler checks it.
    Any,
    None,
    Bool,
    /// `Int`, or `UInt` up to `i64::MAX` (see [`Value::as_int`]).
    Int,
    /// `UInt`, or a nonnegative `Int` (see [`Value::as_uint`]).
    UInt,
    /// `Real`, `Int`, or `UInt`, but not a Boolean (see [`Value::as_real`]).
    Real,
    Text,
    List,
    Record,
    RealArray,
    BoolArray,
    IndexArray,
    Object,
    Callback,
    /// An explicit `None`, or a value of the inner kind.
    Optional(&'static ParamKind),
}

/// One public parameter of an operation signature.
#[derive(Clone, Copy, Debug)]
pub struct Param {
    /// The parameter name, unique in its signature and not empty.
    pub name: &'static str,
    /// The accepted value kind.
    pub kind: ParamKind,
    /// Whether a call must supply the parameter. An omitted optional parameter stays absent in [`Args`].
    pub required: bool,
    /// Whether the parameter accepts only a keyword. Keyword-only parameters follow all positional ones.
    pub keyword_only: bool,
    /// A description of the default for [`Registry::describe`](crate::Registry::describe).
    /// It never inserts or changes a runtime value.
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
    /// Return the stable schema name, for example `real_array`. Optional kinds use the `optional_` prefix.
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

    /// Check that `value` has this kind.
    ///
    /// # Errors
    ///
    /// `Type` for a value of another kind. For `Int` and `UInt`, also the range errors of
    /// [`Value::as_int`] and [`Value::as_uint`].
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
    /// Bind the call record `input` to the signature `params`.
    ///
    /// `input` is `{positional: LIST, keywords: RECORD}`; either field can be omitted. The result
    /// borrows `input`.
    ///
    /// # Errors
    ///
    /// - `InvalidInput` for a malformed signature: an empty or repeated name, a positional
    ///   parameter after a keyword-only one, or a required positional parameter after an optional one.
    /// - The errors of [`Value::validate`] for `input`.
    /// - `Type` when `input` is not a record, `positional` is not a list, or `keywords` is not a record.
    /// - `InvalidInput` for another envelope key, too many positional arguments, an unknown
    ///   keyword, two values for one parameter, or a missing required argument.
    /// - The errors of [`ParamKind::check`] for each supplied argument.
    ///
    /// # Examples
    ///
    /// ```
    /// use designopt_bridge::{Args, Param, ParamKind, Value};
    ///
    /// static PARAMS: &[Param] = &[
    ///     Param { name: "x", kind: ParamKind::Real, required: true, keyword_only: false, default_doc: None },
    ///     Param { name: "tol", kind: ParamKind::Real, required: false, keyword_only: true, default_doc: Some("1e-6") },
    /// ];
    /// let input = Value::Record(vec![("positional".into(), Value::List(vec![Value::Int(2)]))]);
    /// let args = Args::bind(PARAMS, &input).unwrap();
    /// assert_eq!(args.real("x").unwrap(), 2.0);
    /// assert!(args.get("tol").is_none());
    /// ```
    pub fn bind(params: &'static [Param], input: &'a Value) -> BridgeResult<Self> {
        check_params(params)?;
        Self::bind_registered(params, input)
    }

    /// Bind arguments to a signature that registration already checked with `check_params`.
    ///
    /// The input tree is validated once, so the envelope reads use direct pattern matches.
    /// The errors and their order are those of `bind` for every registered signature.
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

    /// Borrow a supplied argument. Return `None` only when the argument was omitted.
    pub fn get(&self, name: &str) -> Option<&Value> {
        self.values
            .iter()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| *value)
    }

    /// Borrow a supplied argument that is not `Value::None`. Omission and explicit `None` both return `None`.
    pub fn optional(&self, name: &str) -> Option<&Value> {
        self.get(name).filter(|value| !matches!(value, Value::None))
    }

    /// Borrow a supplied argument.
    ///
    /// # Errors
    ///
    /// `InvalidInput` (`missing required argument: <name>`) when the argument was omitted.
    /// The typed readers below have this error and the error of the matching [`Value`] reader.
    pub fn required(&self, name: &str) -> BridgeResult<&Value> {
        self.get(name)
            .ok_or_else(|| BridgeError::invalid(format!("missing required argument: {name}")))
    }

    /// Read a real scalar with [`Value::as_real`]. Integers are accepted; nonfinite reals stay unchanged.
    pub fn real(&self, name: &str) -> BridgeResult<f64> {
        self.required(name)?.as_real()
    }
    /// Read a signed integer with [`Value::as_int`].
    pub fn integer(&self, name: &str) -> BridgeResult<i64> {
        self.required(name)?.as_int()
    }
    /// Read an unsigned integer with [`Value::as_uint`].
    pub fn unsigned(&self, name: &str) -> BridgeResult<u64> {
        self.required(name)?.as_uint()
    }
    /// Read an integer in the `usize` range with [`Value::as_usize`].
    pub fn usize(&self, name: &str) -> BridgeResult<usize> {
        self.required(name)?.as_usize()
    }
    /// Read a Boolean scalar with [`Value::as_bool`].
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
    /// Borrow an ordered record argument with [`Value::as_record`].
    pub fn record(&self, name: &str) -> BridgeResult<&[(String, Value)]> {
        self.required(name)?.as_record()
    }
    /// Borrow the shape and row-major data of a real array argument. Nonfinite data stays unchanged.
    pub fn real_array(&self, name: &str) -> BridgeResult<(&[usize], &[f64])> {
        self.required(name)?.as_real_array()
    }
    /// Borrow the shape and row-major data of a Boolean array argument.
    pub fn bool_array(&self, name: &str) -> BridgeResult<(&[usize], &[bool])> {
        self.required(name)?.as_bool_array()
    }
    /// Borrow the shape and row-major data of an unsigned-index array argument.
    pub fn index_array(&self, name: &str) -> BridgeResult<(&[usize], &[u64])> {
        self.required(name)?.as_index_array()
    }
    /// Borrow an object handle. It fails outside the owner thread of the object.
    pub fn object(&self, name: &str) -> BridgeResult<&ObjectRef> {
        self.required(name)?.as_object()
    }
    /// Borrow a callback handle. It fails outside the owner thread of the callback.
    pub fn callback(&self, name: &str) -> BridgeResult<&CallbackRef> {
        self.required(name)?.as_callback()
    }

    /// Check the keys of an options record and return its entries.
    ///
    /// # Errors
    ///
    /// The errors of [`Value::as_record`], and `InvalidInput` with the message
    /// `unknown <family> option: <key>` for a key that is not in `allowed`.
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

/// Check the structure of a signature, so that binding never ignores a repeated parameter name.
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
