//! The compact program format. Integers are LEB128 varints; signed ones are
//! zigzag-encoded first. Floats are 8 little-endian bytes.
//!
//! ```text
//! magic "TVM\0", format version
//! library count, then per library: path length, path bytes, name length,
//!               name bytes
//! string count, then per string: byte length, UTF-8 bytes
//! record count, then each record's name (length, bytes), then per record:
//!               1 if the host declared it or else 0, field count, and per
//!               field: name length, name bytes, type
//! type count, then per type: the type
//! import count, then per import: name length, name bytes, param count,
//!               param types, return type
//! function count
//! per function: name length, name bytes, param count, param types, default
//!               count, defaults (each a tag: 0 nil, 1 false, 2 true, 3 int
//!               then the int, 4 float then the float, 5 string then its
//!               length and bytes, 6 empty list, 7 empty map), return type,
//!               registers, instruction count,
//!               then per instruction: opcode byte, operands in table order,
//!               then handler count and per handler: start, end, target, reg,
//!               then line count and per line: start, line
//! ```

use std::sync::Arc;

use crate::program::{
    Arg, FORMAT, Function, Handler, Import, Kind, Library, Line, Module, Op, RecordDef, Type,
    check_format,
};
use crate::value::{ErrorKind, Value};

pub const MAGIC: &[u8; 4] = b"TVM\0";

pub fn encode(program: &Module) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    uint(&mut out, FORMAT);
    uint(&mut out, program.libraries.len() as u64);
    for (path, library) in &program.libraries {
        for text in [path.as_str(), library.name()] {
            uint(&mut out, text.len() as u64);
            out.extend_from_slice(text.as_bytes());
        }
    }
    uint(&mut out, program.strings.len() as u64);
    for s in &program.strings {
        uint(&mut out, s.len() as u64);
        out.extend_from_slice(s.as_bytes());
    }
    uint(&mut out, program.records.len() as u64);
    for record in &program.records {
        uint(&mut out, record.name.len() as u64);
        out.extend_from_slice(record.name.as_bytes());
    }
    for record in &program.records {
        uint(&mut out, record.host.into());
        uint(&mut out, record.fields.len() as u64);
        for (name, t) in &record.fields {
            uint(&mut out, name.len() as u64);
            out.extend_from_slice(name.as_bytes());
            write_type(&mut out, t);
        }
    }
    uint(&mut out, program.types.len() as u64);
    for t in &program.types {
        write_type(&mut out, t);
    }
    uint(&mut out, program.imports.len() as u64);
    for import in &program.imports {
        uint(&mut out, import.name.len() as u64);
        out.extend_from_slice(import.name.as_bytes());
        uint(&mut out, import.params.len() as u64);
        for param in &import.params {
            write_type(&mut out, param);
        }
        write_type(&mut out, &import.returns);
    }
    uint(&mut out, program.functions.len() as u64);
    for function in &program.functions {
        uint(&mut out, function.name.len() as u64);
        out.extend_from_slice(function.name.as_bytes());
        uint(&mut out, function.params.len() as u64);
        for param in &function.params {
            write_type(&mut out, param);
        }
        uint(&mut out, function.defaults.len() as u64);
        for value in &function.defaults {
            write_default(&mut out, value);
        }
        write_type(&mut out, &function.returns);
        uint(&mut out, function.registers.into());
        uint(&mut out, function.code.len() as u64);
        for op in &function.code {
            out.push(op.code());
            for arg in op.args() {
                match arg {
                    Arg::Reg(r) | Arg::Count(r) => uint(&mut out, r.into()),
                    Arg::Int(i) => uint(&mut out, ((i << 1) ^ (i >> 63)) as u64),
                    Arg::Bool(b) => out.push(b.into()),
                    Arg::Label(n)
                    | Arg::Func(n)
                    | Arg::Str(n)
                    | Arg::Host(n)
                    | Arg::Type(n)
                    | Arg::Record(n) => uint(&mut out, n.into()),
                    Arg::Float(x) => out.extend_from_slice(&x.to_le_bytes()),
                    Arg::Error(kind) => out.push(kind.code()),
                }
            }
        }
        uint(&mut out, function.handlers.len() as u64);
        for h in &function.handlers {
            for n in [h.start, h.end, h.target, h.reg.into()] {
                uint(&mut out, n.into());
            }
        }
        uint(&mut out, function.lines.len() as u64);
        for l in &function.lines {
            uint(&mut out, l.start.into());
            uint(&mut out, l.line.into());
        }
    }
    out
}

/// One byte per type, followed by the types it contains, or a record's index.
fn write_type(out: &mut Vec<u8>, t: &Type) {
    match t {
        Type::Any => out.push(0),
        Type::Nil => out.push(1),
        Type::Bool => out.push(2),
        Type::Int => out.push(3),
        Type::Float => out.push(4),
        Type::Str => out.push(5),
        Type::Error => out.push(6),
        Type::Task(result) => {
            out.push(7);
            write_type(out, result);
        }
        Type::List(item) => {
            out.push(8);
            write_type(out, item);
        }
        Type::Map(key, value) => {
            out.push(9);
            write_type(out, key);
            write_type(out, value);
        }
        Type::Record(index, _) => {
            out.push(10);
            uint(out, (*index).into());
        }
        Type::Optional(value) => {
            out.push(11);
            write_type(out, value);
        }
    }
}

/// A parameter's default: a tag, then any payload.
fn write_default(out: &mut Vec<u8>, value: &Value) {
    match value {
        Value::Nil => out.push(0),
        Value::Bool(false) => out.push(1),
        Value::Bool(true) => out.push(2),
        Value::Int(i) => {
            out.push(3);
            uint(out, ((i << 1) ^ (i >> 63)) as u64);
        }
        Value::Float(x) => {
            out.push(4);
            out.extend_from_slice(&x.to_le_bytes());
        }
        Value::Str(s) => {
            out.push(5);
            uint(out, s.len() as u64);
            out.extend_from_slice(s.as_bytes());
        }
        Value::List(_) => out.push(6),
        // The verifier allows nothing else.
        _ => out.push(7),
    }
}

fn uint(out: &mut Vec<u8>, mut n: u64) {
    loop {
        let byte = (n & 0x7f) as u8;
        n >>= 7;
        if n == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

pub fn decode(bytes: &[u8]) -> Result<Module, String> {
    let mut reader = Reader { bytes, pos: 0 };
    decode_program(&mut reader).map_err(|e| format!("byte {}: {e}", reader.pos))
}

fn decode_program(r: &mut Reader) -> Result<Module, String> {
    match r.take(MAGIC.len())? {
        magic if magic == MAGIC => {}
        // Torva 0.3 and earlier wrote this, before modules had versions.
        b"TRVB" => return Err("a module from before format versions; compile it again".into()),
        _ => return Err("not a torva binary program".into()),
    }
    check_format(r.uint()?)?;
    let mut libraries = Vec::new();
    for _ in 0..r.uint()? {
        let path = r.text()?;
        let name = r.text()?;
        let library = Library::from_name(&name).ok_or_else(|| format!("no library {name}"))?;
        libraries.push((path, library));
    }
    let mut strings = Vec::new();
    for _ in 0..r.uint()? {
        strings.push(Arc::new(r.text()?));
    }
    let mut names = Vec::new();
    for _ in 0..r.uint()? {
        names.push(r.text()?);
    }
    let mut records = Vec::new();
    for name in &names {
        let host = match r.uint()? {
            0 => false,
            1 => true,
            other => return Err(format!("invalid host flag {other} for record {name}")),
        };
        let mut fields = Vec::new();
        for _ in 0..r.uint()? {
            fields.push((r.text()?, r.type_(&names)?));
        }
        records.push(RecordDef {
            name: name.clone(),
            fields,
            host,
        });
    }
    let mut types = Vec::new();
    for _ in 0..r.uint()? {
        types.push(r.type_(&names)?);
    }
    let mut imports = Vec::new();
    for _ in 0..r.uint()? {
        let name = r.text()?;
        let mut params = Vec::new();
        for _ in 0..r.uint()? {
            params.push(r.type_(&names)?);
        }
        imports.push(Import {
            name,
            params,
            returns: r.type_(&names)?,
        });
    }
    let mut functions = Vec::new();
    for _ in 0..r.uint()? {
        let name = r.text()?;
        let mut params = Vec::new();
        for _ in 0..r.uint()? {
            params.push(r.type_(&names)?);
        }
        let mut defaults = Vec::new();
        for _ in 0..r.uint()? {
            defaults.push(r.default()?);
        }
        let returns = r.type_(&names)?;
        let registers = r.small()?;
        let mut code = Vec::new();
        for _ in 0..r.uint()? {
            let opcode = r.byte()?;
            let kinds = Op::kinds(opcode).ok_or_else(|| format!("unknown opcode {opcode}"))?;
            let args = kinds
                .iter()
                .map(|kind| {
                    Ok(match kind {
                        Kind::Reg => Arg::Reg(r.small()?),
                        Kind::Int => {
                            let n = r.uint()?;
                            Arg::Int((n >> 1) as i64 ^ -((n & 1) as i64))
                        }
                        Kind::Bool => match r.byte()? {
                            0 => Arg::Bool(false),
                            1 => Arg::Bool(true),
                            b => return Err(format!("invalid bool {b}")),
                        },
                        Kind::Count => Arg::Count(r.small()?),
                        Kind::Label => Arg::Label(r.small()?),
                        Kind::Func => Arg::Func(r.small()?),
                        Kind::Str => Arg::Str(r.small()?),
                        Kind::Host => Arg::Host(r.small()?),
                        Kind::Type => Arg::Type(r.small()?),
                        Kind::Record => Arg::Record(r.small()?),
                        Kind::Float => Arg::Float(f64::from_le_bytes(
                            r.take(8)?.try_into().expect("took 8 bytes"),
                        )),
                        Kind::Error => {
                            let code = r.byte()?;
                            Arg::Error(
                                ErrorKind::from_code(code)
                                    .ok_or_else(|| format!("unknown error kind {code}"))?,
                            )
                        }
                    })
                })
                .collect::<Result<Vec<_>, String>>()?;
            code.push(Op::build(opcode, &args).expect("operands match the opcode's kinds"));
        }
        let mut handlers = Vec::new();
        for _ in 0..r.uint()? {
            handlers.push(Handler {
                start: r.small()?,
                end: r.small()?,
                target: r.small()?,
                reg: r.small()?,
            });
        }
        let mut lines = Vec::new();
        for _ in 0..r.uint()? {
            lines.push(Line {
                start: r.small()?,
                line: r.small()?,
            });
        }
        functions.push(Function {
            name,
            params,
            defaults,
            returns,
            registers,
            code,
            handlers,
            lines,
        });
    }
    if r.pos != r.bytes.len() {
        return Err("trailing bytes".into());
    }
    Module::new(libraries, records, types, imports, functions, strings)
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&end| end <= self.bytes.len());
        let slice = &self.bytes[self.pos..end.ok_or("unexpected end of input")?];
        self.pos += n;
        Ok(slice)
    }

    fn default(&mut self) -> Result<Value, String> {
        Ok(match self.byte()? {
            0 => Value::Nil,
            1 => Value::Bool(false),
            2 => Value::Bool(true),
            3 => {
                let n = self.uint()?;
                Value::Int((n >> 1) as i64 ^ -((n & 1) as i64))
            }
            4 => Value::Float(f64::from_le_bytes(
                self.take(8)?.try_into().expect("took 8 bytes"),
            )),
            5 => Value::from(self.text()?.as_str()),
            6 => Value::List(Arc::new(Vec::new())),
            7 => Value::Map(Arc::new(Vec::new())),
            tag => return Err(format!("unknown default tag {tag}")),
        })
    }

    fn text(&mut self) -> Result<String, String> {
        let len = self.small()?;
        String::from_utf8(self.take(len)?.to_vec()).map_err(|_| "string is not UTF-8".into())
    }

    /// A type; `records` are the record names, by index.
    fn type_(&mut self, records: &[String]) -> Result<Type, String> {
        self.type_at(records, 0)
    }

    fn type_at(&mut self, records: &[String], depth: usize) -> Result<Type, String> {
        if depth == 32 {
            return Err("type nested too deeply".into());
        }
        Ok(match self.byte()? {
            0 => Type::Any,
            1 => Type::Nil,
            2 => Type::Bool,
            3 => Type::Int,
            4 => Type::Float,
            5 => Type::Str,
            6 => Type::Error,
            7 => Type::Task(Box::new(self.type_at(records, depth + 1)?)),
            8 => Type::List(Box::new(self.type_at(records, depth + 1)?)),
            9 => {
                let key = Box::new(self.type_at(records, depth + 1)?);
                Type::Map(key, Box::new(self.type_at(records, depth + 1)?))
            }
            10 => {
                let index: u32 = self.small()?;
                let name = records
                    .get(index as usize)
                    .ok_or_else(|| format!("no record {index}"))?;
                Type::Record(index, name.as_str().into())
            }
            11 => Type::optional(self.type_at(records, depth + 1)?)
                .ok_or("an optional type of nil, any or an optional")?,
            b => return Err(format!("unknown type {b}")),
        })
    }

    fn byte(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn uint(&mut self) -> Result<u64, String> {
        let mut n = 0u64;
        for shift in (0..64).step_by(7) {
            let byte = self.byte()?;
            n |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return Ok(n);
            }
        }
        Err("integer too long".into())
    }

    fn small<T: TryFrom<u64>>(&mut self) -> Result<T, String> {
        let n = self.uint()?;
        T::try_from(n).map_err(|_| format!("{n} out of range"))
    }
}
