//! How a value is held by the canonical ABI, and by the program. `component.rs`
//! writes these.

use crate::{fail, program};

pub enum Shape {
    Bool,
    Int {
        bytes: u32,
        signed: bool,
    },
    F32,
    F64,
    Str,
    /// A list of `u8`.
    Bytes,
    /// Text for the caller that the program has as something else.
    Decimal,
    Date,
    DateTime,
    /// Its cases' names, as the program has a str.
    Enum(Vec<String>),
    List {
        item: Box<Shape>,
        kind: u32,
    },
    Option(Box<Shape>),
    /// Each field with where the program's class has it.
    Record {
        fields: Vec<(u32, Shape)>,
        kind: u32,
    },
    /// A class with an `ok` and an `err`, either of which can be missing, or
    /// for one without an `ok`, the program's optional `err`.
    Result {
        ok: Option<Box<Shape>>,
        err: Box<Shape>,
    },
}

/// One that the component exports or imports.
pub struct Function {
    pub params: Params,
    pub result: Option<Shape>,
}

pub struct Import {
    /// Whether the WIT has its result in a `result`, whose error is raised.
    pub raises: bool,
    pub function: Function,
}

pub struct Params {
    pub shapes: Vec<Shape>,
    /// Whether there are too many to pass but by a pointer to them.
    pub indirect: bool,
}

/// A class of the program's: its fields' names and types.
pub struct Class {
    pub name: String,
    pub fields: Vec<(String, String)>,
}

pub struct Shapes {
    pub exports: Vec<Function>,
    /// By the numbers that the program calls them by.
    pub imports: Vec<Import>,
    pub classes: Vec<Class>,
    /// The kind of block that a list of strs is.
    pub strs: u32,
}

struct Reader {
    bytes: std::vec::IntoIter<u8>,
}

impl Reader {
    fn byte(&mut self) -> u8 {
        self.bytes.next().unwrap_or_else(|| fail())
    }

    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(std::array::from_fn(|_| self.byte()))
    }

    fn str(&mut self) -> String {
        let bytes = (0..self.u32()).map(|_| self.byte()).collect();
        String::from_utf8(bytes).unwrap_or_else(|_| fail())
    }

    fn many<T>(&mut self, mut one: impl FnMut(&mut Self) -> T) -> Vec<T> {
        (0..self.u32()).map(|_| one(self)).collect()
    }

    fn shape(&mut self) -> Shape {
        match self.byte() {
            0 => Shape::Bool,
            1 => Shape::Int {
                bytes: self.byte() as u32,
                signed: self.byte() != 0,
            },
            2 => Shape::F32,
            3 => Shape::F64,
            4 => Shape::Str,
            5 => Shape::Decimal,
            6 => Shape::Date,
            7 => Shape::DateTime,
            8 => Shape::Enum(self.many(Self::str)),
            9 => Shape::List {
                kind: self.u32(),
                item: Box::new(self.shape()),
            },
            10 => Shape::Option(Box::new(self.shape())),
            11 => Shape::Record {
                kind: self.u32(),
                fields: self.many(|r| (r.u32(), r.shape())),
            },
            12 => Shape::Result {
                ok: Some(Box::new(self.shape())),
                err: Box::new(self.shape()),
            },
            13 => Shape::Result {
                ok: None,
                err: Box::new(self.shape()),
            },
            14 => Shape::Bytes,
            _ => fail(),
        }
    }
}

impl Reader {
    fn function(&mut self) -> Function {
        Function {
            params: Params {
                indirect: self.byte() != 0,
                shapes: self.many(Self::shape),
            },
            result: (self.byte() != 0).then(|| self.shape()),
        }
    }
}

impl Shapes {
    pub fn load() -> Self {
        let mut bytes = vec![0; unsafe { program::shapes_size() }];
        unsafe { program::shapes(bytes.as_mut_ptr()) };
        let mut r = Reader {
            bytes: bytes.into_iter(),
        };
        Shapes {
            strs: r.u32(),
            classes: r.many(|r| Class {
                name: r.str(),
                fields: r.many(|r| (r.str(), r.str())),
            }),
            exports: r.many(Reader::function),
            imports: r.many(|r| Import {
                raises: r.byte() != 0,
                function: r.function(),
            }),
        }
    }
}

/// How many bytes say which case of an enum, option or result it is.
pub fn tag_size(cases: usize) -> u32 {
    match cases {
        0..=0x100 => 1,
        0x101..=0x1_0000 => 2,
        _ => 4,
    }
}

impl Shape {
    /// The canonical ABI's size and alignment.
    pub fn layout(&self) -> (u32, u32) {
        match self {
            Shape::Bool => (1, 1),
            Shape::Int { bytes, .. } => (*bytes, *bytes),
            Shape::F32 => (4, 4),
            Shape::F64 => (8, 8),
            Shape::Str
            | Shape::Bytes
            | Shape::Decimal
            | Shape::Date
            | Shape::DateTime
            | Shape::List { .. } => (8, 4),
            Shape::Enum(names) => (tag_size(names.len()), tag_size(names.len())),
            Shape::Option(some) => cases([Some(&**some), None]),
            Shape::Result { ok, err } => cases([ok.as_deref(), Some(err)]),
            Shape::Record { fields, .. } => {
                let (_, size, align) = offsets(fields.iter().map(|(_, shape)| shape));
                (size, align)
            }
        }
    }

    /// How many values it's passed as, if it's a parameter.
    pub fn flat(&self) -> usize {
        match self {
            Shape::Str
            | Shape::Bytes
            | Shape::Decimal
            | Shape::Date
            | Shape::DateTime
            | Shape::List { .. } => 2,
            Shape::Option(some) => 1 + some.flat(),
            Shape::Result { ok, err } => 1 + ok.as_ref().map_or(0, |ok| ok.flat()).max(err.flat()),
            Shape::Record { fields, .. } => fields.iter().map(|(_, shape)| shape.flat()).sum(),
            _ => 1,
        }
    }

    /// Whether the program has it in an i64 or f64, so that its optional is a
    /// pointer to that, as one to a bool is.
    pub fn boxed(&self) -> bool {
        self.size() != 4
    }

    /// The bytes it takes in one of the program's lists.
    pub fn size(&self) -> u32 {
        match self {
            Shape::Bool => 1,
            Shape::Int { .. } | Shape::F32 | Shape::F64 | Shape::Date | Shape::DateTime => 8,
            _ => 4,
        }
    }
}

/// The size and alignment of one of two cases, after a byte that says which.
pub fn cases(of: [Option<&Shape>; 2]) -> (u32, u32) {
    let layouts = of.map(|shape| shape.map_or((0, 1), Shape::layout));
    let align = layouts[0].1.max(layouts[1].1);
    let size = align + layouts[0].0.max(layouts[1].0);
    (size.next_multiple_of(align), align)
}

/// Where each is if they follow each other, and the size and alignment of all.
pub fn offsets<'a>(shapes: impl Iterator<Item = &'a Shape>) -> (Vec<u32>, u32, u32) {
    let (mut found, mut size, mut most) = (Vec::new(), 0_u32, 1);
    for shape in shapes {
        let (takes, align) = shape.layout();
        size = size.next_multiple_of(align);
        found.push(size);
        size += takes;
        most = most.max(align);
    }
    (found, size.next_multiple_of(most), most)
}
