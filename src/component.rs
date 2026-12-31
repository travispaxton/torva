//! Makes programs into components: WebAssembly that any runtime with the
//! component model can use, with the functions that a WIT world exports.
//!
//! Joined into one module are the program, with its memory, `support.wasm`, which
//! does what the runtime otherwise does for it and has a memory of its own, and
//! what's between them, which is made here. Only the functions that something
//! uses are kept.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::convert::Infallible;

use wasm_encoder::reencode::{self, Reencode};
use wasm_encoder::{
    BlockType, Catch, CodeSection, DataCountSection, DataSection, ElementSection, Elements,
    EntityType, ExportKind, ExportSection, Function, FunctionSection, GlobalSection, ImportSection,
    Instruction as I, MemArg, MemArgTarget, MemorySection, Module, TableSection, TagKind,
    TagSection, TagType, TypeSection, ValType,
};
use wasmparser::{ElementItems, ExternalKind, FunctionBody, Operator, Payload, TypeRef};
use wit_component::{ComponentEncoder, StringEncoding, embed_component_metadata};
use wit_parser::abi::{AbiVariant, WasmSignature, WasmType};
use wit_parser::{InterfaceId, Resolve, TypeDefKind, TypeId, WorldId, WorldItem, WorldKey};

use crate::compile::{self, Call, Record, Records, Sig, Signatures, Type};
use crate::constants::{BLOCKS, JOINED};
use crate::heap;
use crate::host::{Function as HostFunction, Param};

const SUPPORT: &[u8] = include_bytes!("support.wasm");

/// The WIT is wrong, or the program doesn't fit it.
pub(crate) enum Error {
    Wit(String),
    Program(String),
}

type Result<T, E = Error> = std::result::Result<T, E>;

fn broken(e: impl std::fmt::Display) -> Error {
    Error::Program(format!("the component can't be made: {e}"))
}

/// The WIT's world that a component is for.
pub(crate) struct World {
    resolve: Resolve,
    id: WorldId,
    /// The types of text that the host has for the WIT's types of these names.
    types: Vec<(String, Type)>,
}

impl World {
    /// Reads `world` of `wit`, which can have only one if that isn't given.
    pub fn read(wit: &str, world: Option<&str>, types: Vec<(String, Type)>) -> Result<Self> {
        let bad = |e: &dyn std::fmt::Display| Error::Wit(format!("the WIT is wrong: {e}"));
        if let Some((name, ty)) = types.iter().find(|(_, ty)| text_kind(ty).is_none()) {
            let message = "is for text, and so can be a str, Decimal, date or datetime";
            return Err(Error::Wit(format!(
                "the type of `{name}` {message}, not {ty}"
            )));
        }
        let mut resolve = Resolve::default();
        let package = resolve
            .push_str("world.wit", wit)
            .map_err(|e| bad(&format!("{e:#}")))?;
        let id = resolve
            .select_world(&[package], world)
            .map_err(|e| bad(&format!("{e:#}")))?;
        Ok(World { resolve, id, types })
    }

    /// The interface that the world imports by its name, or the full one.
    fn imported(&self, name: &str) -> Result<(String, InterfaceId), String> {
        let mut found = Vec::new();
        for (key, item) in &self.resolve.worlds[self.id].imports {
            let WorldItem::Interface { id, .. } = item else {
                continue;
            };
            if self.is_named(key, *id, name) {
                found.push((self.resolve.name_world_key(key), *id));
            }
        }
        let problem = match found.len() {
            1 => return Ok(found.remove(0)),
            0 => "the WIT's world doesn't import the interface",
            _ => "the WIT's world imports more than one interface",
        };
        Err(format!("{problem} `{name}`"))
    }

    fn is_named(&self, key: &WorldKey, id: InterfaceId, name: &str) -> bool {
        let short = self.resolve.interfaces[id].name.as_deref();
        short.is_some_and(|short| plain(short) == plain(name))
            || self.resolve.name_world_key(key) == name
    }

    /// The functions of an interface that the world imports, as static methods of
    /// `class`, and what each is in the WIT.
    pub fn functions(
        &self,
        interface: &str,
        class: &str,
    ) -> Result<Vec<(HostFunction, String)>, String> {
        let (full, id) = self.imported(interface)?;
        let mut found = Vec::new();
        for function in self.resolve.interfaces[id].functions.values() {
            let name = format!("{class}.{}", python_name(&function.name));
            let made = self.function(&name, function).unwrap_or_else(|why| {
                let mut refused = HostFunction::import(&name, Vec::new(), Type::None);
                refused.refused = Some(why);
                refused
            });
            found.push((made, format!("{full}.{}", function.name)));
        }
        Ok(found)
    }

    fn function(
        &self,
        name: &str,
        function: &wit_parser::Function,
    ) -> Result<HostFunction, String> {
        let mut params = Vec::new();
        for param in &function.params {
            params.push(Param {
                name: python_name(&param.name),
                ty: self.python(&param.ty)?,
                others: Vec::new(),
                default: None,
            });
        }
        let ret = match self.raised(function.result)?.0 {
            Some(result) => self.python(&result)?,
            None => Type::None,
        };
        Ok(HostFunction::import(name, params, ret))
    }

    /// What an imported function returns, and whether it's in a `result`, whose
    /// error the program raises.
    fn raised(
        &self,
        result: Option<wit_parser::Type>,
    ) -> Result<(Option<wit_parser::Type>, bool), String> {
        let Some(wit_parser::Type::Id(id)) = result else {
            return Ok((result, false));
        };
        let TypeDefKind::Result(wit) = &self.resolve.types[self.aliased(id)].kind else {
            return Ok((result, false));
        };
        if !wit.err.is_some_and(|err| self.is_string(&err)) {
            return Err("the WIT's result needs a string as its error".into());
        }
        Ok((wit.ok, true))
    }

    /// What a type is another name of.
    fn aliased(&self, mut id: TypeId) -> TypeId {
        while let TypeDefKind::Type(wit_parser::Type::Id(of)) = self.resolve.types[id].kind {
            id = of;
        }
        id
    }

    fn is_string(&self, ty: &wit_parser::Type) -> bool {
        match ty {
            wit_parser::Type::String => true,
            wit_parser::Type::Id(id) => matches!(
                self.resolve.types[self.aliased(*id)].kind,
                TypeDefKind::Type(wit_parser::Type::String)
            ),
            _ => false,
        }
    }

    fn is_byte(&self, ty: &wit_parser::Type) -> bool {
        match ty {
            wit_parser::Type::U8 => true,
            wit_parser::Type::Id(id) => matches!(
                self.resolve.types[self.aliased(*id)].kind,
                TypeDefKind::Type(wit_parser::Type::U8)
            ),
            _ => false,
        }
    }

    /// The type that the host has for one of the WIT's: a string, or a record that
    /// has only that.
    fn text(&self, mut id: TypeId) -> Result<Option<&Type>, String> {
        let found = loop {
            let def = &self.resolve.types[id];
            let name = def.name.as_deref().unwrap_or_default();
            if let Some((name, ty)) = self.types.iter().find(|(known, _)| known == name) {
                break (name, ty);
            }
            match def.kind {
                TypeDefKind::Type(wit_parser::Type::Id(of)) => id = of,
                _ => return Ok(None),
            }
        };
        let (name, ty) = found;
        let is_text = match &self.resolve.types[self.aliased(id)].kind {
            TypeDefKind::Record(record) => match &record.fields[..] {
                [field] => self.is_string(&field.ty),
                _ => false,
            },
            _ => self.is_string(&wit_parser::Type::Id(id)),
        };
        if is_text {
            Ok(Some(ty))
        } else {
            let message = "isn't a string or a record with only one";
            Err(format!(
                "the WIT's `{name}` {message}, and so can't be {ty}"
            ))
        }
    }

    /// The type that a program has for one of the WIT's that it imports.
    fn python(&self, ty: &wit_parser::Type) -> Result<Type, String> {
        use wit_parser::Type as W;
        Ok(match ty {
            W::Bool => Type::Bool,
            W::U8 | W::U16 | W::U32 | W::U64 | W::S8 | W::S16 | W::S32 | W::S64 => Type::Int,
            W::F32 | W::F64 => Type::Float,
            W::String => Type::Str,
            W::Id(id) => {
                if let Some(ty) = self.text(*id)? {
                    return Ok(ty.clone());
                }
                match &self.resolve.types[*id].kind {
                    TypeDefKind::Type(ty) => self.python(ty)?,
                    TypeDefKind::Enum(_) => Type::Str,
                    TypeDefKind::List(item) if self.is_byte(item) => Type::Bytes,
                    TypeDefKind::List(item) => Type::List(Box::new(self.python(item)?)),
                    TypeDefKind::Option(some) => match self.python(some)? {
                        Type::Optional(_) => {
                            return Err("a program can't have the WIT's option of an option".into());
                        }
                        some => Type::Optional(Box::new(some)),
                    },
                    TypeDefKind::Record(_) => {
                        return Err("it uses a record, which needs a protocol to declare it".into());
                    }
                    other => {
                        return Err(format!("a program can't have the WIT's {}", other.as_str()));
                    }
                }
            }
            other => return Err(format!("a program can't have the WIT's {other:?}")),
        })
    }
}

/// A WIT name as Python has it: `is-free` is `is_free`, and `from` is `from_`.
fn python_name(name: &str) -> String {
    const KEYWORDS: [&str; 35] = [
        "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class",
        "continue", "def", "del", "elif", "else", "except", "finally", "for", "from", "global",
        "if", "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return",
        "try", "while", "with", "yield",
    ];
    let mut name = name.replace('-', "_");
    if KEYWORDS.contains(&&*name) {
        name.push('_');
    }
    name
}

/// How `support/src/shape.rs` has a type whose values the WIT has as text.
fn text_kind(ty: &Type) -> Option<u8> {
    match ty {
        Type::Str => Some(4),
        Type::Decimal => Some(5),
        Type::Date => Some(6),
        Type::DateTime => Some(7),
        _ => None,
    }
}

/// Makes `wasm`, a compiled program, a component for `world`. `named` has the WIT's
/// functions for some that the program calls, and `classes` the WIT's interfaces for
/// some of its classes.
pub(crate) fn encode(
    wasm: &[u8],
    world: &World,
    named: &[(String, String)],
    classes: &[(String, String)],
) -> Result<Vec<u8>> {
    let World { resolve, id, .. } = world;
    let id = *id;
    let program = compile::signatures(wasm).map_err(|e| Error::Program(e.to_string()))?;
    if !program.templates.is_empty() {
        let message = "a component can't have t-strings, as they're for a host's functions";
        return Err(Error::Program(message.into()));
    }
    let records: Records = program
        .records
        .iter()
        .map(|r| (r.name.clone(), r.clone()))
        .collect();
    let shapes = Shapes {
        world,
        records: &records,
    };
    let mut exports = Vec::new();
    for (key, item) in &resolve.worlds[id].exports {
        match item {
            WorldItem::Function(function) => {
                let name = python_name(&function.name);
                exports.push(shapes.export(&program, function, function.name.clone(), name)?);
            }
            WorldItem::Interface { id, .. } => {
                let full = resolve.name_world_key(key);
                let chosen = classes
                    .iter()
                    .find(|(_, name)| world.is_named(key, *id, name))
                    .map(|(class, _)| class.clone());
                let same = |class: &&Record| world.is_named(key, *id, &class.name);
                let class = chosen.or_else(|| {
                    let mut classes = program.records.iter().map(|r| &**r);
                    Some(classes.find(same)?.name.clone())
                });
                let class = class.ok_or_else(|| {
                    Error::Program(format!("the WIT needs a class for the interface `{full}`"))
                })?;
                for function in resolve.interfaces[*id].functions.values() {
                    let name = format!("{class}.{}", python_name(&function.name));
                    let symbol = format!("{full}#{}", function.name);
                    exports.push(shapes.export(&program, function, symbol, name)?);
                }
            }
            WorldItem::Type { .. } => {}
        }
    }
    if exports.is_empty() {
        return Err(Error::Wit("the WIT's world exports nothing".into()));
    }
    let mut imports = Vec::new();
    for (call, sig) in &program.calls {
        let types: Vec<_> = call.params.iter().map(Type::to_string).collect();
        let full = format!("{}({})", call.name, types.join(", "));
        let name = [&full, &call.name].into_iter().find_map(|key| {
            let found = named.iter().find(|(name, _)| name == key);
            found.map(|(_, name)| name.as_str())
        });
        let imported = shapes.import(call, &sig.ret, name);
        imports.push(imported.map_err(|e| Error::Program(format!("`{}`: {e}", call.name)))?);
    }
    let shapes = describe(&exports, &imports, &program.records);
    let mut module = join(wasm, &exports, &imports, shapes)?;
    embed_component_metadata(&mut module, resolve, id, StringEncoding::UTF8, false)
        .map_err(|e| broken(format!("{e:#}")))?;
    ComponentEncoder::default()
        .validate(true)
        .module(&module)
        .and_then(|encoder| encoder.encode())
        .map_err(|e| broken(format!("{e:#}")))
}

/// A function that the world exports.
struct Export {
    /// What the component model has it as in a module, and its name in the program.
    name: String,
    function: String,
    params: Vec<ValType>,
    result: ValType,
    abi: WasmSignature,
    /// Its parameters and result as `support` reads them.
    shapes: Vec<Vec<u8>>,
    returns: Option<Vec<u8>>,
}

/// A function that the program calls and the world imports.
struct Import {
    /// The interface that it's in.
    module: String,
    name: String,
    abi: WasmSignature,
    shapes: Vec<Vec<u8>>,
    returns: Option<Vec<u8>>,
    /// Whether it returns a WIT `result`, whose error the program raises.
    raises: bool,
}

struct Shapes<'a> {
    world: &'a World,
    records: &'a Records,
}

fn put(n: usize, out: &mut Vec<u8>) {
    out.extend((n as u32).to_le_bytes());
}

fn put_str(text: &str, out: &mut Vec<u8>) {
    put(text.len(), out);
    out.extend(text.as_bytes());
}

/// A name as WIT and Python both might have it.
fn plain(name: &str) -> String {
    name.replace(['-', '_'], "").to_lowercase()
}

impl Shapes<'_> {
    /// Finds the function that the WIT has the world export: `name` of the program's.
    fn export(
        &self,
        program: &Signatures,
        function: &wit_parser::Function,
        symbol: String,
        name: String,
    ) -> Result<Export> {
        let sig: &Sig = program
            .functions
            .get(&name)
            .ok_or_else(|| Error::Program(format!("the WIT needs a function `{name}`")))?;
        let wrong = |what: &str, e: String| Error::Program(format!("{what} of `{name}`: {e}"));
        if sig.params.len() != function.params.len() {
            let wants = function.params.len();
            return Err(Error::Program(format!(
                "the WIT has `{name}` take {wants} parameter{}, not {}",
                if wants == 1 { "" } else { "s" },
                sig.params.len()
            )));
        }
        let mut params = Vec::new();
        for (param, ty) in function.params.iter().zip(&sig.params) {
            let mut out = Vec::new();
            let what = format!("parameter `{}`", param.name);
            self.shape(&param.ty, ty, false, &mut out)
                .map_err(|e| wrong(&what, e))?;
            params.push(out);
        }
        let returns = match &function.result {
            Some(result) => {
                let mut out = Vec::new();
                self.shape(result, &sig.ret, true, &mut out)
                    .map_err(|e| wrong("the result", e))?;
                Some(out)
            }
            None if sig.ret == Type::None => None,
            None => {
                let message = format!("the WIT has none, but it's {}", sig.ret);
                return Err(wrong("the result", message));
            }
        };
        Ok(Export {
            name: symbol,
            function: name,
            params: sig.params.iter().map(Type::val).collect(),
            result: sig.ret.val(),
            abi: self.world.resolve.wasm_signature(
                self.world.id,
                AbiVariant::GuestExport,
                function,
            ),
            shapes: params,
            returns,
        })
    }

    /// Finds what the program calls in the WIT: `name`, as in `orders.insert`, or
    /// else what has the name of the call.
    fn import(&self, call: &Call, ret: &Type, name: Option<&str>) -> Result<Import, String> {
        let wanted = name.unwrap_or(&call.name);
        // the version in a full name has dots too
        let (interface, method) = wanted.rsplit_once('.').unwrap_or_default();
        let (module, id) = self.world.imported(interface)?;
        let functions = &self.world.resolve.interfaces[id].functions;
        let function = functions.values().find(|f| plain(&f.name) == plain(method));
        let function = function.ok_or(format!("the WIT's `{module}` has no `{method}`"))?;
        if function.params.len() != call.params.len() {
            let wants = function.params.len();
            return Err(format!(
                "the WIT has it take {wants} parameter{}, not {}",
                if wants == 1 { "" } else { "s" },
                call.params.len()
            ));
        }
        let mut shapes = Vec::new();
        for (param, ty) in function.params.iter().zip(&call.params) {
            let mut out = Vec::new();
            self.shape(&param.ty, ty, false, &mut out)
                .map_err(|e| format!("parameter `{}`: {e}", param.name))?;
            shapes.push(out);
        }
        let (result, raises) = self.world.raised(function.result)?;
        let returns = match result {
            Some(result) => {
                let mut out = Vec::new();
                self.shape(&result, ret, false, &mut out)
                    .map_err(|e| format!("the result: {e}"))?;
                Some(out)
            }
            None if *ret == Type::None => None,
            None => return Err(format!("the result: the WIT has none, but it's {ret}")),
        };
        Ok(Import {
            module,
            name: function.name.clone(),
            abi: self.world.resolve.wasm_signature(
                self.world.id,
                AbiVariant::GuestImport,
                function,
            ),
            shapes,
            returns,
            raises,
        })
    }

    /// Writes how a value of the WIT's `wit` becomes the program's `ty`, as
    /// `support/src/shape.rs` reads it.
    fn shape(
        &self,
        wit: &wit_parser::Type,
        ty: &Type,
        result: bool,
        out: &mut Vec<u8>,
    ) -> Result<(), String> {
        use wit_parser::Type as W;
        let is = |wants: &Type| {
            if ty == wants {
                Ok(())
            } else {
                Err(format!("the WIT has {wants}, not {ty}"))
            }
        };
        let mut int = |bytes: u8, signed: bool| {
            out.extend([1, bytes, signed as u8]);
            is(&Type::Int)
        };
        match wit {
            W::Bool => {
                out.push(0);
                is(&Type::Bool)
            }
            W::U8 => int(1, false),
            W::U16 => int(2, false),
            W::U32 => int(4, false),
            W::U64 => int(8, false),
            W::S8 => int(1, true),
            W::S16 => int(2, true),
            W::S32 => int(4, true),
            W::S64 => int(8, true),
            W::F32 => {
                out.push(2);
                is(&Type::Float)
            }
            W::F64 => {
                out.push(3);
                is(&Type::Float)
            }
            W::String => {
                out.push(text_kind(ty).ok_or_else(|| {
                    format!(
                        "the WIT has a string, which can be a str, Decimal, date or datetime, not {ty}"
                    )
                })?);
                Ok(())
            }
            W::Id(id) => {
                if let Some(wants) = self.world.text(*id)? {
                    out.extend(text_kind(wants));
                    return is(wants);
                }
                self.defined(&self.world.resolve.types[*id].kind, ty, result, out)
            }
            other => Err(format!("a program can't have the WIT's {other:?}")),
        }
    }

    fn defined(
        &self,
        kind: &TypeDefKind,
        ty: &Type,
        result: bool,
        out: &mut Vec<u8>,
    ) -> Result<(), String> {
        let not = |what: &str| Err(format!("the WIT has {what}, not {ty}"));
        match kind {
            TypeDefKind::Type(wit) => self.shape(wit, ty, result, out),
            TypeDefKind::Enum(e) => {
                if *ty != Type::Str {
                    return not("an enum, which is a str");
                }
                out.push(8);
                put(e.cases.len(), out);
                e.cases.iter().for_each(|case| put_str(&case.name, out));
                Ok(())
            }
            TypeDefKind::List(item) if *ty == Type::Bytes => {
                if !self.world.is_byte(item) {
                    return not("a list");
                }
                out.push(14);
                Ok(())
            }
            TypeDefKind::List(item) => {
                let Type::List(elem) = ty else {
                    return not("a list");
                };
                out.push(9);
                put(heap::kind(ty, self.records) as usize, out);
                self.shape(item, elem, false, out)
            }
            TypeDefKind::Option(some) => {
                let Type::Optional(t) = ty else {
                    return not("an option, which is `T | None`");
                };
                out.push(10);
                self.shape(some, t, false, out)
            }
            TypeDefKind::Record(record) => {
                let class = self.class(ty).ok_or_else(|| {
                    format!("the WIT has a record, which is a dataclass, not {ty}")
                })?;
                out.push(11);
                put(heap::fields(class) as usize, out);
                put(record.fields.len(), out);
                let mut slots = Vec::new();
                for field in &record.fields {
                    let slot = self.slot(class, &field.name)?;
                    if slots.contains(&slot) {
                        let message = "needs a field for the WIT's";
                        return Err(format!("`{}` {message} `{}`", class.name, field.name));
                    }
                    slots.push(slot);
                    put(slot, out);
                    self.shape(&field.ty, &class.fields[slot].1, false, out)
                        .map_err(|e| format!("`{}.{}`: {e}", class.name, class.fields[slot].0))?;
                }
                if let Some(i) = (0..class.fields.len()).find(|i| !slots.contains(i)) {
                    let (name, _) = &class.fields[i];
                    return Err(format!("the WIT has no `{}.{name}`", class.name));
                }
                Ok(())
            }
            TypeDefKind::Result(wit) if result => {
                let Some(err) = &wit.err else {
                    return Err("a program can't have a result without an error type".into());
                };
                let Some(ok) = &wit.ok else {
                    let Type::Optional(t) = ty else {
                        return not("a result with only an error, which is `T | None`");
                    };
                    out.push(13);
                    return self.shape(err, t, false, out);
                };
                let wants = "a result, which is a dataclass with a field `ok` and then `err`, \
                             each `T | None`";
                let class = self.class(ty);
                let Some([(good, Type::Optional(value)), (bad, Type::Optional(error))]) =
                    class.map(|class| &class.fields[..])
                else {
                    return not(wants);
                };
                if good != "ok" || bad != "err" {
                    return not(wants);
                }
                out.push(12);
                let is_option = matches!(ok, wit_parser::Type::Id(id)
                    if matches!(self.world.resolve.types[*id].kind, TypeDefKind::Option(_)));
                let ok_type = if is_option {
                    &class.unwrap().fields[0].1
                } else {
                    &**value
                };
                self.shape(ok, ok_type, false, out)?;
                self.shape(err, error, false, out)
            }
            TypeDefKind::Result(_) => Err("a program can only have a result as a result".into()),
            other => Err(format!("a program can't have the WIT's {}", other.as_str())),
        }
    }

    fn class(&self, ty: &Type) -> Option<&Record> {
        match ty {
            Type::Record(name) => self.records.get(name).map(|r| &**r),
            _ => None,
        }
    }

    /// Where the class has the WIT's field: the one with its name in Python, as
    /// `user_id` is for `user-id`, or `userId`, or anything as close.
    fn slot(&self, class: &Record, field: &str) -> Result<usize, String> {
        let python = field.replace('-', "_");
        let mut words = field.split('-');
        let mut camel = words.next().unwrap_or_default().to_string();
        for word in words {
            let (first, rest) = word.split_at(word.len().min(1));
            camel.push_str(&first.to_uppercase());
            camel.push_str(rest);
        }
        let ways: [&dyn Fn(&str) -> bool; 3] =
            [&|name| name == python, &|name| name == camel, &|name| {
                plain(name) == plain(field)
            }];
        for way in ways {
            if let Some(slot) = class.fields.iter().position(|(name, _)| way(name)) {
                return Ok(slot);
            }
        }
        Err(format!("`{}` needs the WIT's `{field}`", class.name))
    }
}

/// What `support` reads as it starts.
fn describe(exports: &[Export], imports: &[Import], records: &[std::sync::Arc<Record>]) -> Vec<u8> {
    let mut out = Vec::new();
    let strs = Type::List(Box::new(Type::Str));
    put(heap::kind(&strs, &Records::new()) as usize, &mut out);
    put(records.len(), &mut out);
    for record in records {
        put_str(&record.name, &mut out);
        put(record.fields.len(), &mut out);
        for (name, ty) in &record.fields {
            put_str(name, &mut out);
            put_str(&ty.to_string(), &mut out);
        }
    }
    let function =
        |abi: &WasmSignature, shapes: &[Vec<u8>], returns: &Option<Vec<u8>>, out: &mut Vec<u8>| {
            out.push(abi.indirect_params as u8);
            put(shapes.len(), out);
            shapes.iter().for_each(|shape| out.extend(shape));
            out.push(returns.is_some() as u8);
            out.extend(returns.iter().flatten());
        };
    put(exports.len(), &mut out);
    for export in exports {
        function(&export.abi, &export.shapes, &export.returns, &mut out);
    }
    put(imports.len(), &mut out);
    for import in imports {
        out.push(import.raises as u8);
        function(&import.abi, &import.shapes, &import.returns, &mut out);
    }
    out
}

/// A module that's joined with others.
#[derive(Default)]
struct Part<'a> {
    types: Vec<wasmparser::RecGroup>,
    imports: Vec<(&'a str, &'a str)>,
    /// The type of each function, the imported ones first.
    functions: Vec<u32>,
    memories: Vec<wasmparser::MemoryType>,
    tables: Vec<wasmparser::Table<'a>>,
    globals: Vec<wasmparser::Global<'a>>,
    exports: HashMap<&'a str, u32>,
    elements: Vec<wasmparser::Element<'a>>,
    bodies: Vec<FunctionBody<'a>>,
    data: Vec<wasmparser::Data<'a>>,
}

impl<'a> Part<'a> {
    fn read(wasm: &'a [u8]) -> Result<Self, wasmparser::BinaryReaderError> {
        let mut part = Part::default();
        for payload in wasmparser::Parser::new(0).parse_all(wasm) {
            match payload? {
                Payload::TypeSection(s) => part.types = s.into_iter().collect::<Result<_, _>>()?,
                Payload::ImportSection(s) => {
                    for import in s.into_imports() {
                        let import = import?;
                        if let TypeRef::Func(ty) = import.ty {
                            part.imports.push((import.module, import.name));
                            part.functions.push(ty);
                        }
                    }
                }
                Payload::FunctionSection(s) => {
                    for ty in s {
                        part.functions.push(ty?);
                    }
                }
                Payload::MemorySection(s) => {
                    part.memories = s.into_iter().collect::<Result<_, _>>()?;
                }
                Payload::TableSection(s) => {
                    part.tables = s.into_iter().collect::<Result<_, _>>()?;
                }
                Payload::GlobalSection(s) => {
                    part.globals = s.into_iter().collect::<Result<_, _>>()?;
                }
                Payload::ExportSection(s) => {
                    for export in s {
                        let export = export?;
                        if export.kind == ExternalKind::Func {
                            part.exports.insert(export.name, export.index);
                        }
                    }
                }
                Payload::ElementSection(s) => {
                    part.elements = s.into_iter().collect::<Result<_, _>>()?;
                }
                Payload::CodeSectionEntry(body) => part.bodies.push(body),
                Payload::DataSection(s) => part.data = s.into_iter().collect::<Result<_, _>>()?,
                _ => {}
            }
        }
        Ok(part)
    }
}

/// The parts, by the order they're in.
const PROGRAM: usize = 0;
const HELPERS: usize = 1;
/// The memories in the module. The canonical ABI uses the first.
const HELPERS_MEMORY: u32 = 0;
const PROGRAM_MEMORY: u32 = 1;

/// A function in the joined module.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
enum Node {
    /// One that the world imports, which come first.
    Imported(usize),
    /// One of a part's own.
    Own(usize, u32),
    /// One of `between`.
    Between(usize),
}

/// Gives a part's indices as they are in the joined module.
struct Joiner<'a> {
    part: usize,
    types: u32,
    globals: u32,
    memory: u32,
    /// What each of the part's functions is, with the imported ones first.
    functions: &'a [Option<Node>],
    places: &'a HashMap<Node, u32>,
}

impl Reencode for Joiner<'_> {
    type Error = Infallible;

    fn type_index(&mut self, ty: u32) -> Result<u32, reencode::Error> {
        Ok(self.types + ty)
    }

    fn global_index(&mut self, global: u32) -> Result<u32, reencode::Error> {
        Ok(self.globals + global)
    }

    fn memory_index(&mut self, _: u32) -> Result<u32, reencode::Error> {
        Ok(self.memory)
    }

    fn function_index(&mut self, function: u32) -> Result<u32, reencode::Error> {
        let place = self.functions[function as usize].and_then(|node| self.places.get(&node));
        // all that's used has a place, as `join` checks
        Ok(*place.unwrap_or_else(|| panic!("part {} uses {function}", self.part)))
    }
}

/// What a program can't use in a component, by the name of what it imports.
fn unsupported(import: &str) -> String {
    let what = match import {
        "fd_write" => "`print`",
        "clock_time_get" | "wall_time" => "the time",
        other => other,
    };
    format!("a component can't use {what}")
}

fn at(offset: u64, align: u32, memory: u32) -> MemArg {
    MemArg {
        offset,
        align,
        target: MemArgTarget::Memory(memory),
        ordering: None,
    }
}

/// Joins the program with `support.wasm`.
fn join(wasm: &[u8], exports: &[Export], imports: &[Import], shapes: Vec<u8>) -> Result<Vec<u8>> {
    let program = Part::read(wasm).map_err(broken)?;
    let helpers = Part::read(SUPPORT).map_err(broken)?;
    let parts = [&program, &helpers];

    let between = [
        "read",
        "write",
        "copy",
        "size",
        "grow",
        "heap",
        "set_heap",
        "end",
        "set_end",
        "reset",
        "shapes_size",
        "shapes",
        "call",
        "import",
    ];
    // two calls can be of one function, with other types
    let same = |a: &Import, b: &Import| (&a.module, &a.name) == (&b.module, &b.name);
    let source = |import: &Import| {
        let first = imports.iter().position(|other| same(other, import));
        Node::Imported(first.expect("it's one of them"))
    };
    // then two for each export: itself, and what its caller calls after it
    let entries = between.len();

    let mut functions: [Vec<Option<Node>>; 2] = Default::default();
    for (part, found) in parts.iter().zip(&mut functions) {
        for (module, name) in &part.imports {
            found.push(match *module {
                "program" => between.iter().position(|n| n == name).map(Node::Between),
                "torva" => {
                    let helper = helpers.exports.get(&*format!("torva.{name}"));
                    helper.map(|f| Node::Own(HELPERS, *f))
                }
                _ => None,
            });
        }
    }
    for (i, (part, found)) in parts.iter().zip(&mut functions).enumerate() {
        let first = part.imports.len() as u32;
        found.extend((first..part.functions.len() as u32).map(|f| Some(Node::Own(i, f))));
    }

    let helper = |name: &str| Node::Own(HELPERS, helpers.exports[name]);
    let called = |e: &Export| Node::Own(PROGRAM, program.exports[e.function.as_str()]);
    let mut places: BTreeMap<Node, u32> = BTreeMap::new();
    let mut left: Vec<Node> = (0..2 * exports.len())
        .map(|i| Node::Between(entries + i))
        .chain([helper("cabi_realloc")])
        .collect();
    let used = |part: usize, f: u32| {
        functions[part][f as usize].ok_or_else(|| {
            let (_, name) = parts[part].imports[f as usize];
            Error::Program(unsupported(name))
        })
    };
    // what a table holds can be called from anywhere
    for element in &helpers.elements {
        for f in items(&element.items).map_err(broken)? {
            left.push(used(HELPERS, f)?);
        }
    }
    while let Some(node) = left.pop() {
        if places.insert(node, 0).is_some() {
            continue;
        }
        match node {
            Node::Own(part, f) => {
                let body = &parts[part].bodies[f as usize - parts[part].imports.len()];
                for operator in body.get_operators_reader().map_err(broken)? {
                    if let Operator::Call { function_index: f }
                    | Operator::ReturnCall { function_index: f }
                    | Operator::RefFunc { function_index: f } = operator.map_err(broken)?
                    {
                        left.push(used(part, f)?);
                    }
                }
            }
            Node::Between(i) if i >= entries => {
                left.extend(["flat", "enter", "leave"].map(helper));
            }
            Node::Between(i) if between[i] == "call" => left.extend(exports.iter().map(called)),
            Node::Between(i) if between[i] == "import" => left.extend(imports.iter().map(source)),
            Node::Between(_) | Node::Imported(_) => {}
        }
    }
    for (i, place) in places.values_mut().enumerate() {
        *place = i as u32;
    }
    let order: Vec<Node> = places.keys().copied().collect();
    let places: HashMap<Node, u32> = places.into_iter().collect();

    let count = |part: &Part| -> u32 {
        part.types
            .iter()
            .map(|group| group.types().len() as u32)
            .sum()
    };
    let types_after = [0, count(&program)];
    let globals_after = [0, program.globals.len() as u32];
    let mut joiners = [PROGRAM, HELPERS].map(|part| Joiner {
        part,
        types: types_after[part],
        globals: globals_after[part],
        memory: [PROGRAM_MEMORY, HELPERS_MEMORY][part],
        functions: &functions[part],
        places: &places,
    });

    let mut types = TypeSection::new();
    for (part, joiner) in parts.iter().zip(&mut joiners) {
        for group in &part.types {
            joiner
                .parse_recursive_type_group(types.ty(), group.clone())
                .map_err(broken)?;
        }
    }
    let glue = Glue {
        exports,
        program: &program,
        called: exports.iter().map(|e| places[&called(e)]).collect(),
        imports,
        sources: imports
            .iter()
            .map(|i| places.get(&source(i)).copied())
            .collect(),
        helpers: ["flat", "enter", "leave"].map(|name| places[&helper(name)]),
        shapes: shapes.len(),
    };
    let caught = types.len();
    types.ty().function([], [ValType::I32, ValType::I32]);

    let mut imported = ImportSection::new();
    let mut declared = FunctionSection::new();
    let mut code = CodeSection::new();
    for node in &order {
        match *node {
            Node::Imported(i) => {
                let Import {
                    module, name, abi, ..
                } = &imports[i];
                imported.import(module, name, EntityType::Function(types.len()));
                let (params, results) = (abi.params.iter(), abi.results.iter());
                types.ty().function(params.map(core), results.map(core));
            }
            Node::Own(part, f) => {
                let part_of = parts[part];
                declared.function(types_after[part] + part_of.functions[f as usize]);
                let body = part_of.bodies[f as usize - part_of.imports.len()].clone();
                joiners[part]
                    .parse_function_body(&mut code, body)
                    .map_err(broken)?;
            }
            Node::Between(i) => {
                let (params, results, function) = match i.checked_sub(entries) {
                    None => glue.between(between[i], caught)?,
                    Some(i) if i % 2 == 0 => glue.entry(i / 2),
                    Some(i) => glue.after(i / 2),
                };
                declared.function(types.len());
                types.ty().function(params, results);
                code.function(&function);
            }
        }
    }

    let mut memories = MemorySection::new();
    for (part, joiner) in [(&helpers, HELPERS), (&program, PROGRAM)] {
        for memory in &part.memories {
            memories.memory(joiners[joiner].memory_type(*memory).map_err(broken)?);
        }
    }
    let mut tables = TableSection::new();
    for table in &helpers.tables {
        let ty = joiners[HELPERS].table_type(table.ty).map_err(broken)?;
        tables.table(ty);
    }
    let mut globals = GlobalSection::new();
    for (part, joiner) in parts.iter().zip(&mut joiners) {
        for global in &part.globals {
            joiner
                .parse_global(&mut globals, global.clone())
                .map_err(broken)?;
        }
    }
    // the only tag is the one that the program raises errors with
    let mut tags = TagSection::new();
    tags.tag(TagType {
        kind: TagKind::Exception,
        func_type_idx: 0,
    });
    let mut elements = ElementSection::new();
    for element in &helpers.elements {
        joiners[HELPERS]
            .parse_element(&mut elements, element.clone())
            .map_err(broken)?;
    }
    for element in &program.elements {
        // what `ref.func` is for has to be declared
        let named = items(&element.items).map_err(broken)?;
        let named = named
            .iter()
            .filter_map(|f| places.get(&functions[PROGRAM][*f as usize]?));
        let named: Vec<u32> = named.copied().collect();
        if !named.is_empty() {
            elements.declared(Elements::Functions(Cow::Owned(named)));
        }
    }
    let mut data = DataSection::new();
    data.passive(shapes);
    for (part, joiner) in parts.iter().zip(&mut joiners) {
        for segment in &part.data {
            joiner
                .parse_data(&mut data, segment.clone())
                .map_err(broken)?;
        }
    }
    let mut exported = ExportSection::new();
    exported.export("memory", ExportKind::Memory, HELPERS_MEMORY);
    let place = places[&helper("cabi_realloc")];
    exported.export("cabi_realloc", ExportKind::Func, place);
    for (i, export) in exports.iter().enumerate() {
        let place = |after: usize| places[&Node::Between(entries + 2 * i + after)];
        exported.export(&export.name, ExportKind::Func, place(0));
        exported.export(
            &format!("cabi_post_{}", export.name),
            ExportKind::Func,
            place(1),
        );
    }

    let mut module = Module::new();
    module
        .section(&types)
        .section(&imported)
        .section(&declared)
        .section(&tables)
        .section(&memories)
        .section(&tags)
        .section(&globals)
        .section(&exported)
        .section(&elements)
        .section(&DataCountSection { count: data.len() })
        .section(&code)
        .section(&data);
    Ok(module.finish())
}

/// The functions in a segment.
fn items(items: &ElementItems) -> Result<Vec<u32>, wasmparser::BinaryReaderError> {
    match items {
        ElementItems::Functions(functions) => functions.clone().into_iter().collect(),
        ElementItems::Expressions(..) => Ok(Vec::new()),
    }
}

type Made = (Vec<ValType>, Vec<ValType>, Function);

/// Makes the functions between the program and `support.wasm`.
struct Glue<'a> {
    exports: &'a [Export],
    program: &'a Part<'a>,
    /// Where each export's own function is.
    called: Vec<u32>,
    imports: &'a [Import],
    /// Where each of those is, if any is called.
    sources: Vec<Option<u32>>,
    helpers: [u32; 3],
    /// The size of what `describe` gave, which is the first data segment.
    shapes: usize,
}

fn core(ty: &WasmType) -> ValType {
    match ty {
        WasmType::I32 | WasmType::Pointer | WasmType::Length => ValType::I32,
        WasmType::I64 | WasmType::PointerOrI64 => ValType::I64,
        WasmType::F32 => ValType::F32,
        WasmType::F64 => ValType::F64,
    }
}

/// Makes the value on the stack its bits in an i64.
fn to_bits(ty: ValType, f: &mut Function) {
    match ty {
        ValType::I32 => f.instruction(&I::I64ExtendI32U),
        ValType::F32 => f
            .instruction(&I::I32ReinterpretF32)
            .instruction(&I::I64ExtendI32U),
        ValType::F64 => f.instruction(&I::I64ReinterpretF64),
        _ => f,
    };
}

fn from_bits(ty: ValType, f: &mut Function) {
    match ty {
        ValType::I32 => f.instruction(&I::I32WrapI64),
        ValType::F32 => f
            .instruction(&I::I32WrapI64)
            .instruction(&I::F32ReinterpretI32),
        ValType::F64 => f.instruction(&I::F64ReinterpretI64),
        _ => f,
    };
}

impl Glue<'_> {
    /// What the component's caller calls for an export.
    fn entry(&self, i: usize) -> Made {
        let [flat, enter, _] = self.helpers;
        let abi = &self.exports[i].abi;
        let params: Vec<_> = abi.params.iter().map(core).collect();
        let results: Vec<_> = abi.results.iter().map(core).collect();
        let mut f = Function::new([]);
        for (n, ty) in params.iter().enumerate() {
            f.instruction(&I::Call(flat));
            f.instruction(&I::LocalGet(n as u32));
            to_bits(*ty, &mut f);
            f.instruction(&I::I64Store(at(8 * n as u64, 3, HELPERS_MEMORY)));
        }
        f.instruction(&I::I32Const(i as i32));
        f.instruction(&I::Call(enter));
        match results.first() {
            Some(ty) => from_bits(*ty, &mut f),
            None => {
                f.instruction(&I::Drop);
            }
        }
        f.instruction(&I::End);
        (params, results, f)
    }

    /// What's called once an export's result has been read.
    fn after(&self, i: usize) -> Made {
        let [_, _, leave] = self.helpers;
        let params = self.exports[i].abi.results.iter().map(core).collect();
        let mut f = Function::new([]);
        f.instruction(&I::Call(leave)).instruction(&I::End);
        (params, Vec::new(), f)
    }

    /// One of the functions that `support/src/lib.rs` imports.
    fn between(&self, name: &str, caught: u32) -> Result<Made> {
        use ValType::{I32, I64};
        let copy = |to, from| {
            let copy = I::MemoryCopy {
                src_mem: from,
                dst_mem: to,
            };
            let mut f = Function::new([]);
            for i in 0..3 {
                f.instruction(&I::LocalGet(i));
            }
            f.instruction(&copy).instruction(&I::End);
            (vec![I32; 3], vec![], f)
        };
        let simple = |params: &[ValType], results: &[ValType], body: &[I]| {
            let mut f = Function::new([]);
            for i in body {
                f.instruction(i);
            }
            f.instruction(&I::End);
            (params.to_vec(), results.to_vec(), f)
        };
        Ok(match name {
            "read" => copy(HELPERS_MEMORY, PROGRAM_MEMORY),
            "write" => copy(PROGRAM_MEMORY, HELPERS_MEMORY),
            "copy" => copy(PROGRAM_MEMORY, PROGRAM_MEMORY),
            "size" => simple(&[], &[I32], &[I::MemorySize(PROGRAM_MEMORY)]),
            "grow" => {
                let body = [I::LocalGet(0), I::MemoryGrow(PROGRAM_MEMORY)];
                simple(&[I32], &[I32], &body)
            }
            "heap" => simple(&[], &[I64], &[I::GlobalGet(compile::HEAP)]),
            "end" => simple(&[], &[I64], &[I::GlobalGet(compile::END)]),
            "set_heap" => {
                let body = [I::LocalGet(0), I::GlobalSet(compile::HEAP)];
                simple(&[I64], &[], &body)
            }
            "set_end" => {
                let body = [I::LocalGet(0), I::GlobalSet(compile::END)];
                simple(&[I64], &[], &body)
            }
            "shapes_size" => simple(&[], &[I32], &[I::I32Const(self.shapes as i32)]),
            "shapes" => {
                let body = [
                    I::LocalGet(0),
                    I::I32Const(0),
                    I::I32Const(self.shapes as i32),
                    I::MemoryInit {
                        mem: HELPERS_MEMORY,
                        data_index: 0,
                    },
                ];
                simple(&[I32], &[], &body)
            }
            "reset" => {
                let mut body = Vec::new();
                for (i, global) in self.program.globals.iter().enumerate() {
                    let start = global.init_expr.get_operators_reader().read();
                    body.push(match start.map_err(broken)? {
                        Operator::I32Const { value } => I::I32Const(value),
                        Operator::I64Const { value } => I::I64Const(value),
                        other => return Err(broken(format!("{other:?}"))),
                    });
                    body.push(I::GlobalSet(i as u32));
                }
                body.extend([
                    // the memory may have grown
                    I::MemorySize(PROGRAM_MEMORY),
                    I::I64ExtendI32U,
                    I::I64Const(16),
                    I::I64Shl,
                    I::GlobalSet(compile::END),
                    I::I32Const(BLOCKS),
                    I::I32Const(0),
                    I::I32Const((JOINED / 8 * 4) as i32),
                    I::MemoryFill(PROGRAM_MEMORY),
                ]);
                simple(&[], &[], &body)
            }
            "import" => self.import(),
            _ => self.call(caught),
        })
    }

    /// Calls the import with the number given, with its flat parameters of 8 bytes
    /// each at an address, giving its flat result.
    fn import(&self) -> Made {
        use ValType::{I32, I64};
        let (function, arguments) = (0, 1);
        let mut f = Function::new([]);
        for (i, (import, source)) in self.imports.iter().zip(&self.sources).enumerate() {
            let Some(source) = source else {
                continue;
            };
            f.instruction(&I::LocalGet(function));
            f.instruction(&I::I32Const(i as i32));
            f.instruction(&I::I32Eq);
            f.instruction(&I::If(BlockType::Empty));
            for (n, ty) in import.abi.params.iter().enumerate() {
                f.instruction(&I::LocalGet(arguments));
                f.instruction(&I::I64Load(at(8 * n as u64, 3, HELPERS_MEMORY)));
                from_bits(core(ty), &mut f);
            }
            f.instruction(&I::Call(*source));
            match import.abi.results.first() {
                Some(ty) => to_bits(core(ty), &mut f),
                None => {
                    f.instruction(&I::I64Const(0));
                }
            }
            f.instruction(&I::Return);
            f.instruction(&I::End);
        }
        f.instruction(&I::Unreachable).instruction(&I::End);
        (vec![I32; 2], vec![I64], f)
    }

    /// Calls the export with the number given, with arguments and for a result of
    /// 8 bytes each at addresses, giving 1 if it raises an error.
    fn call(&self, caught: u32) -> Made {
        use ValType::{I32, I64};
        let (function, arguments, to, bits) = (0, 1, 2, 3);
        let mut f = Function::new([(1, I64)]);
        f.instruction(&I::Block(BlockType::FunctionType(caught)));
        f.instruction(&I::TryTable(
            BlockType::Empty,
            Cow::Borrowed(&[Catch::One { tag: 0, label: 0 }]),
        ));
        for (i, export) in self.exports.iter().enumerate() {
            f.instruction(&I::LocalGet(function));
            f.instruction(&I::I32Const(i as i32));
            f.instruction(&I::I32Eq);
            f.instruction(&I::If(BlockType::Empty));
            for (n, ty) in export.params.iter().enumerate() {
                f.instruction(&I::LocalGet(arguments));
                f.instruction(&I::I64Load(at(8 * n as u64, 3, HELPERS_MEMORY)));
                from_bits(*ty, &mut f);
            }
            f.instruction(&I::Call(self.called[i]));
            to_bits(export.result, &mut f);
            f.instruction(&I::LocalSet(bits));
            f.instruction(&I::LocalGet(to));
            f.instruction(&I::LocalGet(bits));
            f.instruction(&I::I64Store(at(0, 3, HELPERS_MEMORY)));
            f.instruction(&I::I32Const(0));
            f.instruction(&I::Return);
            f.instruction(&I::End);
        }
        f.instruction(&I::End);
        f.instruction(&I::Unreachable);
        f.instruction(&I::End);
        for i in [I::Drop, I::Drop, I::I32Const(1), I::End] {
            f.instruction(&i);
        }
        (vec![I32; 3], vec![I32], f)
    }
}
