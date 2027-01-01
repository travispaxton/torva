//! Text as Python has it: what programs do with it, apart from their memory.

use unicode_normalization::char::is_combining_mark;

/// Whether Python's `str.isspace` holds for `c`.
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// The parts of `text` that Python's `str.split` gives, at whitespace if there's
/// no separator. One that's empty is an error, which isn't found here.
pub(crate) fn split<'a>(
    text: &'a str,
    separator: Option<&'a str>,
) -> impl Iterator<Item = &'a str> {
    let at = separator.map(|separator| text.split(separator));
    let words = separator.is_none().then(|| text.split(is_space));
    let words = words.into_iter().flatten().filter(|word| !word.is_empty());
    at.into_iter().flatten().chain(words)
}

/// Writes a str as Python's `repr` does, stopping once `out` is over `most`
/// bytes.
pub fn str_repr(s: &str, out: &mut String, most: usize) {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    out.push(quote);
    for c in s.chars() {
        if out.len() > most {
            return;
        }
        match c {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\\' => out.push_str("\\\\"),
            c if c == quote => out.extend(['\\', c]),
            ' '..='~' => out.push(c),
            c => {
                // `escape_debug` escapes what Python thinks unprintable, and
                // also marks that combine with the character before
                let printable =
                    c.escape_debug().len() == 1 || c.is_alphanumeric() || is_combining_mark(c);
                let code = c as u32;
                if printable {
                    out.push(c);
                } else if code < 0x100 {
                    out.push_str(&format!("\\x{code:02x}"));
                } else if code < 0x10000 {
                    out.push_str(&format!("\\u{code:04x}"));
                } else {
                    out.push_str(&format!("\\U{code:08x}"));
                }
            }
        }
    }
    out.push(quote);
}

/// Writes bytes as Python's `repr` does, stopping once `out` is over `most`
/// bytes.
pub fn bytes_repr(bytes: &[u8], out: &mut String, most: usize) {
    let quote = if bytes.contains(&b'\'') && !bytes.contains(&b'"') {
        b'"'
    } else {
        b'\''
    };
    out.push('b');
    out.push(quote as char);
    for &byte in bytes {
        if out.len() > most {
            return;
        }
        match byte {
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            b'\\' => out.push_str("\\\\"),
            byte if byte == quote => out.extend(['\\', byte as char]),
            b' '..=b'~' => out.push(byte as char),
            byte => out.push_str(&format!("\\x{byte:02x}")),
        }
    }
    out.push(quote as char);
}

/// The text that `bytes` are as UTF-8, or the message of Python's error.
pub(crate) fn decode(bytes: &[u8]) -> Result<&str, String> {
    std::str::from_utf8(bytes).map_err(|e| {
        let start = e.valid_up_to();
        let end = e.error_len().map_or(bytes.len(), |len| start + len);
        let why = match e.error_len() {
            None => "unexpected end of data",
            Some(_) if (0xc2..=0xf4).contains(&bytes[start]) => "invalid continuation byte",
            Some(_) => "invalid start byte",
        };
        let what = if end - start == 1 {
            format!("byte 0x{:02x} in position {start}", bytes[start])
        } else {
            format!("bytes in position {start}-{}", end - 1)
        };
        format!("'utf-8' codec can't decode {what}: {why}")
    })
}

/// The digits of `bytes`, as Python's `bytes.hex` gives them.
pub fn hex(bytes: &[u8]) -> String {
    let digit = |n: u8| char::from_digit(n as u32, 16).expect("4 bits");
    let digits = bytes.iter().flat_map(|b| [digit(b >> 4), digit(b & 15)]);
    digits.collect()
}

/// The bytes that `text` has the digits of, or the message of Python's error.
pub fn from_hex(text: &str) -> Result<Vec<u8>, String> {
    let wrong = |at: usize| {
        Err(format!(
            "non-hexadecimal number found in fromhex() arg at position {at}"
        ))
    };
    // Python looks for these first
    if let Some(at) = text.bytes().position(|b| !b.is_ascii()) {
        return wrong(at);
    }
    let digit = |b: u8| (b as char).to_digit(16).map(|n| n as u8);
    let mut made = Vec::with_capacity(text.len() / 2);
    let mut left = text.bytes().enumerate();
    while let Some((at, byte)) = left.next() {
        if matches!(byte, b' ' | b'\t'..=b'\r') {
            continue;
        }
        let Some(high) = digit(byte) else {
            return wrong(at);
        };
        let Some((at, byte)) = left.next() else {
            return Err("fromhex() arg must contain an even number of hexadecimal digits".into());
        };
        let Some(low) = digit(byte) else {
            return wrong(at);
        };
        made.push(high << 4 | low);
    }
    Ok(made)
}

/// The message of Python's error for an int that isn't a byte.
pub(crate) const NOT_A_BYTE: &str = "bytes must be in range(0, 256)";

/// Formats a float as Python's `repr` does.
pub fn float_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.into();
    }
    // the shortest digits, as Python has them, perhaps with a dot and exponent
    let mut buffer = zmij::Buffer::new();
    let text = buffer.format_finite(x);
    let (sign, text) = match text.strip_prefix('-') {
        Some(text) => ("-", text),
        None => ("", text),
    };
    let (mantissa, exponent) = text.split_once('e').unwrap_or((text, "0"));
    let exponent: i32 = exponent.parse().expect("an integer exponent");
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    if exponent == 0 && !fraction.is_empty() && whole.len() <= 16 && x.abs() >= 1e-4 {
        return [sign, text].concat();
    }
    let digits = [whole, fraction].concat();
    let leading = digits.len() - digits.trim_start_matches('0').len();
    let digits = digits.trim_matches('0');
    if digits.is_empty() {
        return [sign, "0.0"].concat();
    }
    // the first digit's exponent
    let exponent = exponent + whole.len() as i32 - 1 - leading as i32;
    let count = digits.len() as i32;
    if !(-4..16).contains(&exponent) {
        let (first, rest) = digits.split_at(1);
        let dot = if rest.is_empty() { "" } else { "." };
        let way = if exponent < 0 { '-' } else { '+' };
        return format!("{sign}{first}{dot}{rest}e{way}{:02}", exponent.abs());
    }
    let zeros = |n: i32| "0".repeat(n as usize);
    if exponent < 0 {
        [sign, "0.", &zeros(-exponent - 1), digits].concat()
    } else if count <= exponent + 1 {
        [sign, digits, &zeros(exponent + 1 - count), ".0"].concat()
    } else {
        let (whole, rest) = digits.split_at(exponent as usize + 1);
        [sign, whole, ".", rest].concat()
    }
}
