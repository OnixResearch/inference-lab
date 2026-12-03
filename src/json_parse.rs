//! Dependency-free, bounded, fail-closed JSON parser (`#![forbid(unsafe_code)]`, zero panics).
//!
//! Used by CLI input-validation modes to ingest structured JSON payloads from external
//! harnesses and sibling lab bridges without adding third-party crate dependencies.

use std::collections::BTreeMap;

/// Maximum JSON input payload size accepted by the parser (16 MiB).
pub const MAX_JSON_INPUT_BYTES: usize = 16 * 1024 * 1024;
/// Maximum nested container depth accepted by the parser.
pub const MAX_JSON_DEPTH: usize = 32;

/// Parsed JSON value representation.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn as_object(&self) -> Result<&BTreeMap<String, JsonValue>, String> {
        match self {
            Self::Object(map) => Ok(map),
            _ => Err("expected JSON object".into()),
        }
    }

    pub fn as_array(&self) -> Result<&[JsonValue], String> {
        match self {
            Self::Array(items) => Ok(items.as_slice()),
            _ => Err("expected JSON array".into()),
        }
    }

    pub fn as_str(&self) -> Result<&str, String> {
        match self {
            Self::String(s) => Ok(s.as_str()),
            _ => Err("expected JSON string".into()),
        }
    }

    pub fn as_bool(&self) -> Result<bool, String> {
        match self {
            Self::Bool(b) => Ok(*b),
            _ => Err("expected JSON boolean".into()),
        }
    }

    pub fn as_f64(&self) -> Result<f64, String> {
        match self {
            Self::Number(n) if n.is_finite() => Ok(*n),
            Self::Number(_) => Err("non-finite JSON number".into()),
            _ => Err("expected JSON number".into()),
        }
    }

    pub fn as_usize(&self) -> Result<usize, String> {
        let n = self.as_f64()?;
        if n < 0.0 || n.fract() != 0.0 || n > (usize::MAX as f64) {
            return Err(format!("expected non-negative integer, got {n}"));
        }
        Ok(n as usize)
    }

    pub fn as_u64(&self) -> Result<u64, String> {
        let n = self.as_f64()?;
        if n < 0.0 || n.fract() != 0.0 || n > (u64::MAX as f64) {
            return Err(format!("expected non-negative u64 integer, got {n}"));
        }
        Ok(n as u64)
    }
}

pub fn get_required<'a>(
    obj: &'a BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<&'a JsonValue, String> {
    obj.get(key)
        .ok_or_else(|| format!("missing required JSON field `{key}`"))
}

pub fn get_str<'a>(obj: &'a BTreeMap<String, JsonValue>, key: &str) -> Result<&'a str, String> {
    get_required(obj, key)?
        .as_str()
        .map_err(|e| format!("field `{key}`: {e}"))
}

pub fn get_bool(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<bool, String> {
    get_required(obj, key)?
        .as_bool()
        .map_err(|e| format!("field `{key}`: {e}"))
}

pub fn get_f64(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<f64, String> {
    get_required(obj, key)?
        .as_f64()
        .map_err(|e| format!("field `{key}`: {e}"))
}

pub fn get_usize(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<usize, String> {
    get_required(obj, key)?
        .as_usize()
        .map_err(|e| format!("field `{key}`: {e}"))
}

pub fn get_u64(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<u64, String> {
    get_required(obj, key)?
        .as_u64()
        .map_err(|e| format!("field `{key}`: {e}"))
}

pub fn get_opt_usize(
    obj: &BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<Option<usize>, String> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(val) => val
            .as_usize()
            .map(Some)
            .map_err(|e| format!("field `{key}`: {e}")),
    }
}

pub fn get_opt_f64(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<Option<f64>, String> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(val) => val
            .as_f64()
            .map(Some)
            .map_err(|e| format!("field `{key}`: {e}")),
    }
}

pub fn get_opt_bool(obj: &BTreeMap<String, JsonValue>, key: &str) -> Result<Option<bool>, String> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(val) => val
            .as_bool()
            .map(Some)
            .map_err(|e| format!("field `{key}`: {e}")),
    }
}

pub fn get_opt_str<'a>(
    obj: &'a BTreeMap<String, JsonValue>,
    key: &str,
) -> Result<Option<&'a str>, String> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(val) => val
            .as_str()
            .map(Some)
            .map_err(|e| format!("field `{key}`: {e}")),
    }
}

/// Parse a strict UTF-8 JSON document into a [`JsonValue`].
pub fn parse_json(input: &str) -> Result<JsonValue, String> {
    if input.len() > MAX_JSON_INPUT_BYTES {
        return Err(format!(
            "JSON input size {} exceeds bound {MAX_JSON_INPUT_BYTES}",
            input.len()
        ));
    }
    let mut parser = Parser {
        bytes: input.as_bytes(),
        pos: 0,
    };
    parser.skip_ws();
    let value = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!(
            "trailing bytes after JSON value at byte {}",
            parser.pos
        ));
    }
    Ok(value)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next_byte(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, String> {
        if depth > MAX_JSON_DEPTH {
            return Err(format!("JSON nesting depth exceeded {MAX_JSON_DEPTH}"));
        }
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| format!("unexpected EOF at byte {}", self.pos))?;
        match b {
            b'{' => self.parse_object(depth + 1),
            b'[' => self.parse_array(depth + 1),
            b'"' => self.parse_string().map(JsonValue::String),
            b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number().map(JsonValue::Number),
            other => Err(format!(
                "unexpected byte 0x{other:02x} at position {}",
                self.pos
            )),
        }
    }

    fn parse_literal(&mut self, expected: &[u8], value: JsonValue) -> Result<JsonValue, String> {
        let end = self.pos.saturating_add(expected.len());
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| format!("truncated JSON literal at byte {}", self.pos))?;
        if slice != expected {
            return Err(format!("invalid JSON literal at byte {}", self.pos));
        }
        self.pos = end;
        Ok(value)
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, String> {
        let open = self.next_byte();
        if open != Some(b'{') {
            return Err("internal parser state mismatch on object".into());
        }
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.next_byte() != Some(b':') {
                return Err(format!(
                    "expected `:` after object key at byte {}",
                    self.pos
                ));
            }
            let val = self.parse_value(depth)?;
            if map.insert(key.clone(), val).is_some() {
                return Err(format!("duplicate JSON object key `{key}`"));
            }
            self.skip_ws();
            match self.next_byte() {
                Some(b',') => continue,
                Some(b'}') => break,
                _ => return Err(format!("expected `,` or `}}` at byte {}", self.pos)),
            }
        }
        Ok(JsonValue::Object(map))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, String> {
        let open = self.next_byte();
        if open != Some(b'[') {
            return Err("internal parser state mismatch on array".into());
        }
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            let val = self.parse_value(depth)?;
            items.push(val);
            self.skip_ws();
            match self.next_byte() {
                Some(b',') => continue,
                Some(b']') => break,
                _ => return Err(format!("expected `,` or `]` at byte {}", self.pos)),
            }
        }
        Ok(JsonValue::Array(items))
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let end = self.pos.saturating_add(4);
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| format!("truncated \\u escape at byte {}", self.pos))?;
        let text = std::str::from_utf8(slice)
            .map_err(|_| format!("non-UTF8 \\u escape at byte {}", self.pos))?;
        let code = u16::from_str_radix(text, 16)
            .map_err(|_| format!("invalid hex escape `\\u{text}` at byte {}", self.pos))?;
        self.pos = end;
        Ok(code)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.next_byte() != Some(b'"') {
            return Err(format!("expected `\"` at byte {}", self.pos));
        }
        let mut out = String::new();
        while let Some(b) = self.next_byte() {
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self
                        .next_byte()
                        .ok_or_else(|| format!("unterminated escape at byte {}", self.pos))?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.next_byte() != Some(b'\\') || self.next_byte() != Some(b'u')
                                {
                                    return Err(
                                        "unpaired UTF-16 high surrogate in JSON string".into()
                                    );
                                }
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(
                                        "invalid UTF-16 low surrogate in JSON string".into()
                                    );
                                }
                                let combined = 0x10000
                                    + ((((code as u32) - 0xD800) << 10) | ((low as u32) - 0xDC00));
                                let ch = char::from_u32(combined)
                                    .ok_or_else(|| "invalid Unicode scalar value".to_string())?;
                                out.push(ch);
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err("unpaired UTF-16 low surrogate in JSON string".into());
                            } else {
                                let ch = char::from_u32(code as u32)
                                    .ok_or_else(|| "invalid Unicode code point".to_string())?;
                                out.push(ch);
                            }
                        }
                        other => {
                            return Err(format!(
                                "invalid escape sequence `\\{}` at byte {}",
                                other as char, self.pos
                            ));
                        }
                    }
                }
                c if c < 0x20 => {
                    return Err(format!("unescaped control byte 0x{c:02x} in JSON string"));
                }
                c if c < 0x80 => out.push(c as char),
                _ => {
                    // Decode multibyte UTF-8 sequence starting at self.pos - 1.
                    let start = self.pos - 1;
                    let tail = std::str::from_utf8(&self.bytes[start..])
                        .map_err(|_| format!("invalid UTF-8 sequence at byte {start}"))?;
                    let ch = tail
                        .chars()
                        .next()
                        .ok_or_else(|| format!("empty UTF-8 tail at byte {start}"))?;
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        Err("unterminated JSON string".into())
    }

    fn parse_number(&mut self) -> Result<f64, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("invalid JSON number at byte {start}")),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("missing fractional digits at byte {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("missing exponent digits at byte {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| format!("non-UTF8 number at byte {start}"))?;
        let val = slice
            .parse::<f64>()
            .map_err(|_| format!("cannot parse JSON number `{slice}`"))?;
        if !val.is_finite() {
            return Err(format!("non-finite JSON number `{slice}`"));
        }
        Ok(val)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_objects_arrays_strings_and_numbers() {
        let raw = r#"{"a": 1, "b": -2.5e1, "c": [true, false, null, "hi\n\"\\"]}"#;
        let parsed = parse_json(raw).expect("valid json");
        let obj = parsed.as_object().expect("object");
        assert_eq!(get_usize(obj, "a").expect("a"), 1);
        assert_eq!(get_f64(obj, "b").expect("b"), -25.0);
        let arr = get_required(obj, "c")
            .expect("c")
            .as_array()
            .expect("array");
        assert_eq!(arr.len(), 4);
        assert_eq!(arr[3].as_str().expect("str"), "hi\n\"\\");
    }

    #[test]
    fn rejects_trailing_garbage_duplicate_keys_and_excess_depth() {
        assert!(parse_json("{\"a\":1} trailing").is_err());
        assert!(parse_json("{\"a\":1,\"a\":2}").is_err());
        assert!(parse_json("{\"a\": 1,}").is_err());
        let deep = format!(
            "{}{}",
            "[".repeat(MAX_JSON_DEPTH + 2),
            "]".repeat(MAX_JSON_DEPTH + 2)
        );
        assert!(parse_json(&deep).is_err());
    }
}
