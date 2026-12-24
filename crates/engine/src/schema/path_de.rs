//! Concrete path-tracking [`serde::Deserializer`] over `&serde_json::Value`.
//!
//! Command contracts validate `&serde_json::Value` directly. Tracking the path on `&Value`
//! itself avoids wrapping every visitor, seed, and map/seq adapter in generic `serde_path_to_error`
//! layers, keeping identical error paths and messages with a fraction of the monomorphized code.
//!
//! Named schema structs derive [`solidcraft_derive::DeserializePath`], which reads fields directly
//! through [`PathObjReader`] without generating per-struct `Visitor`, `FieldVisitor`, `visit_map`,
//! or dead `visit_seq` monomorphizations while preserving exact [`PathError`] paths and messages.

use std::cell::RefCell;
use std::fmt::{self, Write as _};

use serde::de::{
    self, DeserializeOwned, DeserializeSeed, Deserializer, EnumAccess, Expected, IntoDeserializer, MapAccess, SeqAccess, Unexpected, VariantAccess,
    Visitor,
};
use serde_json::{Error, Map, Number, Value};

/// A deserialization error together with the path in the input value where it occurred.
#[derive(Debug)]
pub struct PathError {
    path: String,
    inner: Error,
}

impl PathError {
    /// Path to the failing value (`""` for the root, `a.b`, `a[0].b`, etc.).
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Underlying `serde_json::Error`.
    pub fn inner(&self) -> &Error {
        &self.inner
    }
}

enum Seg {
    Seq(usize),
    Key(String),
}

#[derive(Default)]
struct PathState {
    stack: Vec<Seg>,
    recorded: Option<String>,
}

impl PathState {
    fn format_segments(segs: &[Seg], extra_key: Option<&str>) -> String {
        let mut out = String::new();
        let mut need_dot = false;
        for seg in segs {
            match seg {
                Seg::Seq(index) => {
                    let _ = write!(out, "[{index}]");
                }
                Seg::Key(key) => {
                    if need_dot {
                        out.push('.');
                    }
                    out.push_str(key);
                }
            }
            need_dot = true;
        }
        if let Some(key) = extra_key {
            if need_dot {
                out.push('.');
            }
            out.push_str(key);
        }
        out
    }

    fn record(&mut self) {
        if self.recorded.is_none() {
            self.recorded = Some(Self::format_segments(&self.stack, None));
        }
    }

    fn record_with_key(&mut self, key: &str) {
        if self.recorded.is_none() {
            self.recorded = Some(Self::format_segments(&self.stack, Some(key)));
        }
    }
}

thread_local! {
    static PATH_STACK: RefCell<Vec<PathState>> = const { RefCell::new(Vec::new()) };
}

struct PathScope {
    active: bool,
}

impl PathScope {
    fn enter() -> Self {
        PATH_STACK.with(|s| s.borrow_mut().push(PathState::default()));
        Self { active: true }
    }

    fn finish(mut self) -> PathState {
        self.active = false;
        PATH_STACK.with(|s| s.borrow_mut().pop()).unwrap_or_default()
    }
}

impl Drop for PathScope {
    fn drop(&mut self) {
        if self.active {
            PATH_STACK.with(|s| {
                s.borrow_mut().pop();
            });
        }
    }
}

#[inline(never)]
fn push_key(key: &str) {
    PATH_STACK.with(|s| {
        if let Some(st) = s.borrow_mut().last_mut() {
            st.stack.push(Seg::Key(key.to_owned()));
        }
    });
}

#[inline(never)]
fn push_seq(index: usize) {
    PATH_STACK.with(|s| {
        if let Some(st) = s.borrow_mut().last_mut() {
            st.stack.push(Seg::Seq(index));
        }
    });
}

#[inline(never)]
fn pop_seg(failed: bool) {
    PATH_STACK.with(|s| {
        if let Some(st) = s.borrow_mut().last_mut() {
            if failed {
                st.record();
            }
            st.stack.pop();
        }
    });
}

#[cold]
#[inline(never)]
fn record_path() {
    PATH_STACK.with(|s| {
        if let Some(st) = s.borrow_mut().last_mut() {
            st.record();
        }
    });
}

#[cold]
#[inline(never)]
fn record_path_with_key(key: &str) {
    PATH_STACK.with(|s| {
        if let Some(st) = s.borrow_mut().last_mut() {
            st.record_with_key(key);
        }
    });
}

/// Deserialize `T` from `value`, recording the path to the first deserialization error.
pub fn deserialize_value<T: DeserializeOwned>(value: &Value) -> Result<T, PathError> {
    let scope = PathScope::enter();
    let res = T::deserialize(ValuePathDeserializer { value });
    let state = scope.finish();
    match res {
        Ok(parsed) => Ok(parsed),
        Err(inner) => Err(PathError { path: state.recorded.unwrap_or_default(), inner }),
    }
}

/// Drop-in replacement for `serde_json::from_value` routed through [`ValuePathDeserializer`] so
/// command and UI deserialization shares one concrete `Value` deserializer across the binary.
pub fn from_value<T: DeserializeOwned>(value: Value) -> Result<T, Error> {
    deserialize_value(&value).map_err(|e| e.inner)
}

/// Deserialize `T` from `&serde_json::Value` through [`ValuePathDeserializer`].
pub fn from_value_ref<T: DeserializeOwned>(value: &Value) -> Result<T, Error> {
    deserialize_value(value).map_err(|e| e.inner)
}

/// Direct `serde_json::Map<String, Value>` field reader used by `#[derive(DeserializePath)]` to
/// decode command schema structs with exact [`PathError`] tracking and minimal monomorphized code.
pub(crate) struct PathObjReader {
    map: Map<String, Value>,
}

impl PathObjReader {
    pub(crate) fn deserialize_from<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct UniqueObjVisitor;
        impl<'de> Visitor<'de> for UniqueObjVisitor {
            type Value = PathObjReader;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a map")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<PathObjReader, A::Error> {
                let mut map = Map::new();
                while let Some(key) = access.next_key::<String>()? {
                    if map.contains_key(&key) {
                        record_path_with_key(&key);
                        return Err(de::Error::custom(format!("duplicate field `{key}`")));
                    }
                    let value = access.next_value::<Value>()?;
                    map.insert(key, value);
                }
                Ok(PathObjReader { map })
            }
        }
        deserializer.deserialize_map(UniqueObjVisitor)
    }

    #[inline(never)]
    pub(crate) fn take_tag(&mut self, tag_field: &'static str) -> Result<String, Error> {
        let Some(v) = self.map.remove(tag_field) else {
            return Err(Self::missing(tag_field));
        };
        match v {
            Value::String(s) => Ok(s),
            other => {
                push_key(tag_field);
                let err = invalid_type_err(&other, &"a string");
                pop_seg(false);
                Err(err)
            }
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn unknown_variant(tag: &str, expected: &'static [&'static str]) -> Error {
        record_path();
        de::Error::unknown_variant(tag, expected)
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn missing(key: &'static str) -> Error {
        record_path();
        de::Error::missing_field(key)
    }

    #[inline(never)]
    pub(crate) fn deny_unknown(&self, expected: &'static [&'static str]) -> Result<(), Error> {
        if let Some(k) = self.map.keys().next() {
            record_path_with_key(k);
            return Err(de::Error::unknown_field(k, expected));
        }
        Ok(())
    }

    #[inline(never)]
    fn take_opt_val(&mut self, key: &'static str, aliases: &'static [&'static str]) -> Option<(&'static str, Value)> {
        if let Some(v) = self.map.remove(key) {
            return Some((key, v));
        }
        for &alias in aliases {
            if let Some(v) = self.map.remove(alias) {
                return Some((alias, v));
            }
        }
        None
    }

    #[inline(never)]
    fn take_req_val(&mut self, key: &'static str, aliases: &'static [&'static str]) -> Result<(&'static str, Value), Error> {
        self.take_opt_val(key, aliases).ok_or_else(|| Self::missing(key))
    }

    pub(crate) fn decode_value<T: DeserializeOwned>(val: Value) -> Result<T, Error> {
        let res = T::deserialize(ValuePathDeserializer { value: &val });
        if res.is_err() {
            record_path();
        }
        res
    }

    pub(crate) fn decode_value_with<T, F>(val: &Value, f: F) -> Result<T, Error>
    where
        F: for<'de> FnOnce(ValuePathDeserializer<'de>) -> Result<T, Error>,
    {
        let res = f(ValuePathDeserializer { value: val });
        if res.is_err() {
            record_path();
        }
        res
    }

    fn decode_field<T: DeserializeOwned>(key: &str, val: &Value) -> Result<T, Error> {
        push_key(key);
        let res = T::deserialize(ValuePathDeserializer { value: val });
        pop_seg(res.is_err());
        res
    }

    fn decode_field_with<T, F>(key: &str, val: &Value, f: F) -> Result<T, Error>
    where
        F: for<'de> FnOnce(ValuePathDeserializer<'de>) -> Result<T, Error>,
    {
        push_key(key);
        let res = f(ValuePathDeserializer { value: val });
        pop_seg(res.is_err());
        res
    }

    pub(crate) fn req<T: DeserializeOwned>(&mut self, key: &'static str, aliases: &'static [&'static str]) -> Result<T, Error> {
        let (k, v) = self.take_req_val(key, aliases)?;
        Self::decode_field(k, &v)
    }

    pub(crate) fn def<T: DeserializeOwned + Default>(&mut self, key: &'static str, aliases: &'static [&'static str]) -> Result<T, Error> {
        match self.take_opt_val(key, aliases) {
            Some((k, v)) => Self::decode_field(k, &v),
            None => Ok(T::default()),
        }
    }

    pub(crate) fn def_fn<T: DeserializeOwned>(&mut self, key: &'static str, aliases: &'static [&'static str], f: fn() -> T) -> Result<T, Error> {
        match self.take_opt_val(key, aliases) {
            Some((k, v)) => Self::decode_field(k, &v),
            None => Ok(f()),
        }
    }

    pub(crate) fn opt<T: DeserializeOwned>(&mut self, key: &'static str, aliases: &'static [&'static str]) -> Result<Option<T>, Error> {
        match self.take_opt_val(key, aliases) {
            Some((k, v)) => Self::decode_field(k, &v).map(Some),
            None => Ok(None),
        }
    }

    pub(crate) fn req_with<T, F>(&mut self, key: &'static str, aliases: &'static [&'static str], f: F) -> Result<T, Error>
    where
        F: for<'de> FnOnce(ValuePathDeserializer<'de>) -> Result<T, Error>,
    {
        let (k, v) = self.take_req_val(key, aliases)?;
        Self::decode_field_with(k, &v, f)
    }

    pub(crate) fn def_with<T: Default, F>(&mut self, key: &'static str, aliases: &'static [&'static str], f: F) -> Result<T, Error>
    where
        F: for<'de> FnOnce(ValuePathDeserializer<'de>) -> Result<T, Error>,
    {
        match self.take_opt_val(key, aliases) {
            Some((k, v)) => Self::decode_field_with(k, &v, f),
            None => Ok(T::default()),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn def_fn_with<T, F>(&mut self, key: &'static str, aliases: &'static [&'static str], f: F, def: fn() -> T) -> Result<T, Error>
    where
        F: for<'de> FnOnce(ValuePathDeserializer<'de>) -> Result<T, Error>,
    {
        match self.take_opt_val(key, aliases) {
            Some((k, v)) => Self::decode_field_with(k, &v, f),
            None => Ok(def()),
        }
    }

    pub(crate) fn opt_with<T, F>(&mut self, key: &'static str, aliases: &'static [&'static str], f: F) -> Result<Option<T>, Error>
    where
        F: for<'de> FnOnce(ValuePathDeserializer<'de>) -> Result<T, Error>,
    {
        match self.take_opt_val(key, aliases) {
            Some((k, v)) => Self::decode_field_with(k, &v, f).map(Some),
            None => Ok(None),
        }
    }

    pub(crate) fn into_value(self) -> Value {
        Value::Object(self.map)
    }
}

#[cold]
#[inline(never)]
fn unexpected_of(value: &Value) -> Unexpected<'_> {
    match value {
        Value::Null => Unexpected::Unit,
        Value::Bool(b) => Unexpected::Bool(*b),
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                Unexpected::Unsigned(u)
            } else if let Some(i) = n.as_i64() {
                Unexpected::Signed(i)
            } else {
                Unexpected::Float(n.as_f64().unwrap_or(0.0))
            }
        }
        Value::String(s) => Unexpected::Str(s),
        Value::Array(_) => Unexpected::Seq,
        Value::Object(_) => Unexpected::Map,
    }
}

#[cold]
#[inline(never)]
fn invalid_type_err(value: &Value, exp: &dyn Expected) -> Error {
    record_path();
    de::Error::invalid_type(unexpected_of(value), exp)
}

#[cold]
#[inline(never)]
fn invalid_length_err(len: usize, expected: &'static str) -> Error {
    record_path();
    de::Error::invalid_length(len, &expected)
}

#[cold]
#[inline(never)]
fn invalid_enum_map_err() -> Error {
    record_path();
    de::Error::invalid_value(Unexpected::Map, &"map with a single key")
}

#[cold]
#[inline(never)]
fn invalid_unit_variant_err(expected: &'static str) -> Error {
    record_path();
    de::Error::invalid_type(Unexpected::UnitVariant, &expected)
}

#[cold]
#[inline(never)]
fn missing_map_value_err() -> Error {
    record_path();
    de::Error::custom("value is missing")
}

fn visit_number<'de, V: Visitor<'de>>(n: &Number, visitor: V) -> Result<V::Value, Error> {
    let res = if let Some(u) = n.as_u64() {
        visitor.visit_u64(u)
    } else if let Some(i) = n.as_i64() {
        visitor.visit_i64(i)
    } else if let Some(f) = n.as_f64() {
        visitor.visit_f64(f)
    } else {
        visitor.visit_unit()
    };
    if res.is_err() {
        record_path();
    }
    res
}

#[inline(never)]
fn check_remaining(remaining: usize, total: usize, expected: &'static str) -> Result<(), Error> {
    if remaining == 0 { Ok(()) } else { Err(invalid_length_err(total, expected)) }
}

#[inline(never)]
fn enter_enum<'de>(value: &'de Value) -> Result<(&'de str, Option<&'de Value>), Error> {
    match value {
        Value::Object(map) => {
            let mut iter = map.iter();
            match (iter.next(), iter.next()) {
                (Some((variant, val)), None) => Ok((variant.as_str(), Some(val))),
                _ => Err(invalid_enum_map_err()),
            }
        }
        Value::String(variant) => Ok((variant.as_str(), None)),
        other => Err(invalid_type_err(other, &"string or map")),
    }
}

fn visit_array_path<'de, V: Visitor<'de>>(array: &'de [Value], visitor: V) -> Result<V::Value, Error> {
    let len = array.len();
    let mut seq = SeqPathAccess { iter: array.iter(), index: 0 };
    let out = match visitor.visit_seq(&mut seq) {
        Ok(out) => out,
        Err(err) => {
            record_path();
            return Err(err);
        }
    };
    check_remaining(seq.iter.len(), len, "fewer elements in array")?;
    Ok(out)
}

fn visit_map_path<'de, V: Visitor<'de>>(map: &'de Map<String, Value>, visitor: V) -> Result<V::Value, Error> {
    let len = map.len();
    let mut access = MapPathAccess { iter: map.iter(), value: None };
    let out = match visitor.visit_map(&mut access) {
        Ok(out) => out,
        Err(err) => {
            record_path();
            return Err(err);
        }
    };
    check_remaining(access.iter.len(), len, "fewer elements in map")?;
    Ok(out)
}

pub(crate) struct ValuePathDeserializer<'de> {
    value: &'de Value,
}

macro_rules! deserialize_value_number {
    ($method:ident) => {
        fn $method<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
            match self.value {
                Value::Number(n) => visit_number(n, visitor),
                other => Err(invalid_type_err(other, &visitor)),
            }
        }
    };
}

impl<'de> Deserializer<'de> for ValuePathDeserializer<'de> {
    type Error = Error;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        match self.value {
            Value::Null => visitor.visit_unit().inspect_err(|_| record_path()),
            Value::Bool(v) => visitor.visit_bool(*v).inspect_err(|_| record_path()),
            Value::Number(n) => visit_number(n, visitor),
            Value::String(v) => visitor.visit_borrowed_str(v).inspect_err(|_| record_path()),
            Value::Array(v) => visit_array_path(v, visitor),
            Value::Object(v) => visit_map_path(v, visitor),
        }
    }

    deserialize_value_number!(deserialize_i8);
    deserialize_value_number!(deserialize_i16);
    deserialize_value_number!(deserialize_i32);
    deserialize_value_number!(deserialize_i64);
    deserialize_value_number!(deserialize_i128);
    deserialize_value_number!(deserialize_u8);
    deserialize_value_number!(deserialize_u16);
    deserialize_value_number!(deserialize_u32);
    deserialize_value_number!(deserialize_u64);
    deserialize_value_number!(deserialize_u128);
    deserialize_value_number!(deserialize_f32);
    deserialize_value_number!(deserialize_f64);

    fn deserialize_bool<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        match self.value {
            Value::Bool(v) => visitor.visit_bool(*v).inspect_err(|_| record_path()),
            other => Err(invalid_type_err(other, &visitor)),
        }
    }

    fn deserialize_char<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        self.deserialize_str(visitor)
    }

    fn deserialize_str<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        match self.value {
            Value::String(v) => visitor.visit_borrowed_str(v).inspect_err(|_| record_path()),
            other => Err(invalid_type_err(other, &visitor)),
        }
    }

    fn deserialize_string<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        self.deserialize_str(visitor)
    }

    fn deserialize_bytes<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        match self.value {
            Value::String(v) => visitor.visit_borrowed_str(v).inspect_err(|_| record_path()),
            Value::Array(v) => visit_array_path(v, visitor),
            other => Err(invalid_type_err(other, &visitor)),
        }
    }

    fn deserialize_byte_buf<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        self.deserialize_bytes(visitor)
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        let res = match self.value {
            Value::Null => visitor.visit_none(),
            value => visitor.visit_some(ValuePathDeserializer { value }),
        };
        if res.is_err() {
            record_path();
        }
        res
    }

    fn deserialize_unit<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        match self.value {
            Value::Null => visitor.visit_unit().inspect_err(|_| record_path()),
            other => Err(invalid_type_err(other, &visitor)),
        }
    }

    fn deserialize_unit_struct<V: Visitor<'de>>(self, _name: &'static str, visitor: V) -> Result<V::Value, Error> {
        self.deserialize_unit(visitor)
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(self, _name: &'static str, visitor: V) -> Result<V::Value, Error> {
        let res = visitor.visit_newtype_struct(ValuePathDeserializer { value: self.value });
        if res.is_err() {
            record_path();
        }
        res
    }

    fn deserialize_seq<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        match self.value {
            Value::Array(v) => visit_array_path(v, visitor),
            other => Err(invalid_type_err(other, &visitor)),
        }
    }

    fn deserialize_tuple<V: Visitor<'de>>(self, _len: usize, visitor: V) -> Result<V::Value, Error> {
        self.deserialize_seq(visitor)
    }

    fn deserialize_tuple_struct<V: Visitor<'de>>(self, _name: &'static str, _len: usize, visitor: V) -> Result<V::Value, Error> {
        self.deserialize_seq(visitor)
    }

    fn deserialize_map<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        match self.value {
            Value::Object(v) => visit_map_path(v, visitor),
            other => Err(invalid_type_err(other, &visitor)),
        }
    }

    fn deserialize_struct<V: Visitor<'de>>(self, _name: &'static str, _fields: &'static [&'static str], visitor: V) -> Result<V::Value, Error> {
        match self.value {
            Value::Object(v) => visit_map_path(v, visitor),
            Value::Array(v) => visit_array_path(v, visitor),
            other => Err(invalid_type_err(other, &visitor)),
        }
    }

    fn deserialize_enum<V: Visitor<'de>>(self, _name: &'static str, _variants: &'static [&'static str], visitor: V) -> Result<V::Value, Error> {
        let (variant, payload) = enter_enum(self.value)?;
        let res = visitor.visit_enum(EnumPathAccess { variant, value: payload });
        if res.is_err() {
            record_path();
        }
        res
    }

    fn deserialize_identifier<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        self.deserialize_str(visitor)
    }

    fn deserialize_ignored_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        visitor.visit_unit()
    }
}

struct SeqPathAccess<'de> {
    iter: std::slice::Iter<'de, Value>,
    index: usize,
}

impl<'de> SeqPathAccess<'de> {
    #[inline(never)]
    fn next_value(&mut self) -> Option<&'de Value> {
        let value = self.iter.next()?;
        let index = self.index;
        self.index += 1;
        push_seq(index);
        Some(value)
    }
}

impl<'de> SeqAccess<'de> for SeqPathAccess<'de> {
    type Error = Error;

    fn next_element_seed<T: DeserializeSeed<'de>>(&mut self, seed: T) -> Result<Option<T::Value>, Error> {
        let Some(value) = self.next_value() else {
            return Ok(None);
        };
        let res = seed.deserialize(ValuePathDeserializer { value });
        pop_seg(res.is_err());
        res.map(Some)
    }

    fn size_hint(&self) -> Option<usize> {
        match self.iter.size_hint() {
            (lower, Some(upper)) if lower == upper => Some(upper),
            _ => None,
        }
    }
}

struct MapPathAccess<'de> {
    iter: serde_json::map::Iter<'de>,
    value: Option<(&'de str, &'de Value)>,
}

impl<'de> MapPathAccess<'de> {
    #[inline(never)]
    fn next_key(&mut self) -> Option<&'de str> {
        let (key, value) = self.iter.next()?;
        let key_str = key.as_str();
        self.value = Some((key_str, value));
        Some(key_str)
    }

    #[inline(never)]
    fn take_value(&mut self) -> Result<&'de Value, Error> {
        let Some((key, value)) = self.value.take() else {
            return Err(missing_map_value_err());
        };
        push_key(key);
        Ok(value)
    }
}

impl<'de> MapAccess<'de> for MapPathAccess<'de> {
    type Error = Error;

    fn next_key_seed<K: DeserializeSeed<'de>>(&mut self, seed: K) -> Result<Option<K::Value>, Error> {
        let Some(key_str) = self.next_key() else {
            return Ok(None);
        };
        seed.deserialize(MapKeyDeserializer { key: key_str }).map(Some).inspect_err(|_| {
            record_path_with_key(key_str);
        })
    }

    fn next_value_seed<V: DeserializeSeed<'de>>(&mut self, seed: V) -> Result<V::Value, Error> {
        let value = self.take_value()?;
        let res = seed.deserialize(ValuePathDeserializer { value });
        pop_seg(res.is_err());
        res
    }

    fn size_hint(&self) -> Option<usize> {
        match self.iter.size_hint() {
            (lower, Some(upper)) if lower == upper => Some(upper),
            _ => None,
        }
    }
}

struct EnumPathAccess<'de> {
    variant: &'de str,
    value: Option<&'de Value>,
}

impl<'de> EnumAccess<'de> for EnumPathAccess<'de> {
    type Error = Error;
    type Variant = VariantPathAccess<'de>;

    fn variant_seed<V: DeserializeSeed<'de>>(self, seed: V) -> Result<(V::Value, Self::Variant), Error> {
        let EnumPathAccess { variant, value } = self;
        match seed.deserialize(variant.into_deserializer()) {
            Ok(v) => Ok((v, VariantPathAccess { variant, value })),
            Err(err) => {
                record_path();
                Err(err)
            }
        }
    }
}

struct VariantPathAccess<'de> {
    variant: &'de str,
    value: Option<&'de Value>,
}

impl<'de> VariantAccess<'de> for VariantPathAccess<'de> {
    type Error = Error;

    fn unit_variant(self) -> Result<(), Error> {
        match self.value {
            None | Some(Value::Null) => Ok(()),
            Some(other) => {
                push_key(self.variant);
                let err = invalid_type_err(other, &"unit");
                pop_seg(false);
                Err(err)
            }
        }
    }

    fn newtype_variant_seed<T: DeserializeSeed<'de>>(self, seed: T) -> Result<T::Value, Error> {
        push_key(self.variant);
        let res = match self.value {
            Some(value) => seed.deserialize(ValuePathDeserializer { value }),
            None => Err(invalid_unit_variant_err("newtype variant")),
        };
        pop_seg(res.is_err());
        res
    }

    fn tuple_variant<V: Visitor<'de>>(self, _len: usize, visitor: V) -> Result<V::Value, Error> {
        push_key(self.variant);
        let res = match self.value {
            Some(Value::Array(v)) => {
                if v.is_empty() {
                    visitor.visit_unit().inspect_err(|_| record_path())
                } else {
                    visit_array_path(v, visitor)
                }
            }
            Some(other) => Err(invalid_type_err(other, &"tuple variant")),
            None => Err(invalid_unit_variant_err("tuple variant")),
        };
        pop_seg(false);
        res
    }

    fn struct_variant<V: Visitor<'de>>(self, _fields: &'static [&'static str], visitor: V) -> Result<V::Value, Error> {
        push_key(self.variant);
        let res = match self.value {
            Some(Value::Object(v)) => visit_map_path(v, visitor),
            Some(other) => Err(invalid_type_err(other, &"struct variant")),
            None => Err(invalid_unit_variant_err("struct variant")),
        };
        pop_seg(false);
        res
    }
}

struct MapKeyDeserializer<'de> {
    key: &'de str,
}

enum ParsedKeyNum {
    U64(u64),
    I64(i64),
    F64(f64),
}

fn parse_json_key_number(key: &str) -> Result<ParsedKeyNum, Error> {
    if !matches!(key.as_bytes().first(), Some(b'0'..=b'9' | b'-')) {
        return Err(de::Error::custom("key must be a number"));
    }
    if let Ok(u) = key.parse::<u64>() {
        return Ok(ParsedKeyNum::U64(u));
    }
    if let Ok(i) = key.parse::<i64>() {
        return Ok(ParsedKeyNum::I64(i));
    }
    if let Ok(f) = key.parse::<f64>()
        && f.is_finite()
    {
        return Ok(ParsedKeyNum::F64(f));
    }
    Err(de::Error::custom("key must be a number"))
}

impl<'de> MapKeyDeserializer<'de> {
    fn deserialize_num<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        match parse_json_key_number(self.key)? {
            ParsedKeyNum::U64(u) => visitor.visit_u64(u),
            ParsedKeyNum::I64(i) => visitor.visit_i64(i),
            ParsedKeyNum::F64(f) => visitor.visit_f64(f),
        }
    }
}

macro_rules! deserialize_key_number {
    ($method:ident) => {
        fn $method<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
            self.deserialize_num(visitor)
        }
    };
}

impl<'de> Deserializer<'de> for MapKeyDeserializer<'de> {
    type Error = Error;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        visitor.visit_borrowed_str(self.key)
    }

    deserialize_key_number!(deserialize_i8);
    deserialize_key_number!(deserialize_i16);
    deserialize_key_number!(deserialize_i32);
    deserialize_key_number!(deserialize_i64);
    deserialize_key_number!(deserialize_u8);
    deserialize_key_number!(deserialize_u16);
    deserialize_key_number!(deserialize_u32);
    deserialize_key_number!(deserialize_u64);
    deserialize_key_number!(deserialize_f32);
    deserialize_key_number!(deserialize_f64);

    fn deserialize_i128<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        if !matches!(self.key.as_bytes().first(), Some(b'0'..=b'9' | b'-')) {
            return Err(de::Error::custom("key must be a number"));
        }
        let n = self.key.parse::<i128>().map_err(|_| de::Error::custom("key must be a number"))?;
        visitor.visit_i128(n)
    }

    fn deserialize_u128<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        if !matches!(self.key.as_bytes().first(), Some(b'0'..=b'9')) {
            return Err(de::Error::custom("key must be a number"));
        }
        let n = self.key.parse::<u128>().map_err(|_| de::Error::custom("key must be a number"))?;
        visitor.visit_u128(n)
    }

    fn deserialize_bool<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        match self.key {
            "true" => visitor.visit_bool(true),
            "false" => visitor.visit_bool(false),
            other => Err(de::Error::invalid_type(Unexpected::Str(other), &visitor)),
        }
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Error> {
        visitor.visit_some(self)
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(self, _name: &'static str, visitor: V) -> Result<V::Value, Error> {
        visitor.visit_newtype_struct(self)
    }

    fn deserialize_enum<V: Visitor<'de>>(self, name: &'static str, variants: &'static [&'static str], visitor: V) -> Result<V::Value, Error> {
        self.key.into_deserializer().deserialize_enum(name, variants, visitor)
    }

    serde::forward_to_deserialize_any! {
        char str string bytes byte_buf unit unit_struct seq tuple tuple_struct
        map struct identifier ignored_any
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use std::collections::BTreeMap;

    use serde::Deserialize;
    use serde_json::json;

    use super::*;

    fn assert_parity<T: DeserializeOwned + std::fmt::Debug>(value: &Value) {
        let ours = deserialize_value::<T>(value);
        let theirs = serde_path_to_error::deserialize::<_, T>(value);
        match (ours, theirs) {
            (Ok(_), Ok(_)) => {}
            (Err(a), Err(b)) => {
                let b_path = b.path().to_string();
                let b_path = if b_path == "." { "" } else { b_path.as_str() };
                assert_eq!(a.path(), b_path, "path mismatch for {value}");
                assert_eq!(a.inner().to_string(), b.inner().to_string(), "message mismatch for {value}");
            }
            (a, b) => panic!("result mismatch for {value}: ours={a:?}, theirs={b:?}"),
        }
    }

    #[derive(Debug, Deserialize)]
    #[allow(dead_code)]
    struct Item {
        name: String,
        count: u32,
        flag: Option<bool>,
    }

    #[derive(Debug, Deserialize)]
    #[allow(dead_code)]
    enum Choice {
        Unit,
        Newtype(u32),
        Tuple(u32, String),
        Struct { x: f64 },
    }

    #[derive(Debug, Deserialize)]
    #[serde(untagged)]
    #[allow(dead_code)]
    enum Untagged {
        Num(f64),
        Text(String),
    }

    #[derive(Debug, Deserialize)]
    #[allow(dead_code)]
    struct Root {
        items: Vec<Item>,
        choice: Choice,
        untagged: Untagged,
        by_id: BTreeMap<u32, String>,
    }

    #[test]
    fn matches_serde_path_to_error_across_paths_and_types() {
        let cases = [
            json!("not an object"),
            json!({"items": [{"name": "ok", "count": "bad"}], "choice": "Unit", "untagged": 1.0, "by_id": {}}),
            json!({"items": [{"name": "ok"}], "choice": "Unit", "untagged": 1.0, "by_id": {}}),
            json!({"items": [], "choice": "Bogus", "untagged": 1.0, "by_id": {}}),
            json!({"items": [], "choice": {"Newtype": "bad"}, "untagged": 1.0, "by_id": {}}),
            json!({"items": [], "choice": {"Tuple": [1, 2]}, "untagged": 1.0, "by_id": {}}),
            json!({"items": [], "choice": {"Struct": {"x": "bad"}}, "untagged": 1.0, "by_id": {}}),
            json!({"items": [], "choice": {"Unit": 123}, "untagged": 1.0, "by_id": {}}),
            json!({"items": [], "choice": {"A": 1, "B": 2}, "untagged": 1.0, "by_id": {}}),
            json!({"items": [], "choice": "Unit", "untagged": [1, 2], "by_id": {}}),
            json!({"items": [], "choice": "Unit", "untagged": 1.0, "by_id": {"42": 99}}),
            json!({"items": [{"name": "ok", "count": 1, "flag": null}], "choice": "Unit", "untagged": "hi", "by_id": {"7": "v"}}),
        ];
        for case in &cases {
            assert_parity::<Root>(case);
        }
        let bad_key = json!({"items": [], "choice": "Unit", "untagged": 1.0, "by_id": {"notnum": "ok"}});
        let err = deserialize_value::<Root>(&bad_key).unwrap_err();
        assert_eq!(err.path(), "by_id.notnum");
        assert_eq!(err.inner().to_string(), "key must be a number");
    }
}
