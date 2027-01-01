//! The classes of errors: those built in, the host's, and a program's own.

use std::collections::HashMap;

/// The errors built in that a program can raise, numbered by their kind. The
/// classes besides these follow them.
pub(crate) const EXCEPTIONS: [&str; 10] = [
    "Exception",
    "ZeroDivisionError",
    "IndexError",
    "KeyError",
    "OverflowError",
    "ValueError",
    "TypeError",
    "InvalidOperation",
    "UnboundLocalError",
    "RuntimeError",
];

/// What some of those are based on, which only `except` and classes can name.
const GROUPS: [(&str, &[&str]); 3] = [
    (
        "ArithmeticError",
        &["ZeroDivisionError", "OverflowError", "InvalidOperation"],
    ),
    ("LookupError", &["IndexError", "KeyError"]),
    ("NameError", &["UnboundLocalError"]),
];

/// Whether an error's class is built in.
pub(crate) fn built_in(name: &str) -> bool {
    EXCEPTIONS.contains(&name) || GROUPS.iter().any(|(group, _)| *group == name)
}

/// What a class that's built in is based on.
fn built_in_base(name: &str) -> Option<&'static str> {
    let group = GROUPS.iter().find(|(_, of)| of.contains(&name));
    match group {
        Some((group, _)) => Some(group),
        None => (name != "Exception" && built_in(name)).then_some("Exception"),
    }
}

/// An error's class that isn't built in.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ExceptionClass {
    pub name: String,
    /// One that's built in, such as `ValueError` or `LookupError`, or another of
    /// these.
    pub base: String,
    /// Whether the program defines it, rather than the host.
    pub own: bool,
}

/// The classes that aren't built in, each after what it's based on.
#[derive(Clone, Debug, Default)]
pub(crate) struct Exceptions {
    classes: Vec<ExceptionClass>,
    /// Where each is in `classes`, by its name.
    places: HashMap<String, usize>,
}

impl Exceptions {
    pub fn all(&self) -> &[ExceptionClass] {
        &self.classes
    }

    /// Adds one, or if its name is taken, only lists it.
    pub fn add(&mut self, class: ExceptionClass) {
        let place = self.classes.len();
        self.places.entry(class.name.clone()).or_insert(place);
        self.classes.push(class);
    }

    pub fn get(&self, name: &str) -> Option<&ExceptionClass> {
        Some(&self.classes[*self.places.get(name)?])
    }

    /// Whether `except` can name this class, and others be based on it.
    pub fn known(&self, name: &str) -> bool {
        built_in(name) || self.places.contains_key(name)
    }

    /// The number of a class that can be raised.
    pub fn kind(&self, name: &str) -> Option<usize> {
        let added = || Some(EXCEPTIONS.len() + self.places.get(name)?);
        EXCEPTIONS.iter().position(|e| *e == name).or_else(added)
    }

    /// The name of the class with a number.
    pub fn name(&self, kind: usize) -> Option<&str> {
        match kind.checked_sub(EXCEPTIONS.len()) {
            None => Some(EXCEPTIONS[kind]),
            Some(place) => Some(&self.classes.get(place)?.name),
        }
    }

    /// The one that's built in which a class is, or is based on first.
    pub fn root<'a>(&'a self, name: &'a str) -> &'a str {
        let mut name = name;
        while let Some(class) = self.get(name) {
            name = &class.base;
        }
        name
    }

    /// The numbers of those that an `except` clause naming `name` catches, in
    /// order.
    pub fn caught(&self, name: &str) -> Option<Vec<usize>> {
        if !self.known(name) {
            return None;
        }
        let under = |of: &str| {
            let mut of = Some(of);
            while let Some(class) = of.filter(|of| *of != name) {
                of = built_in_base(class);
            }
            of.is_some()
        };
        let mut found: Vec<_> = (0..EXCEPTIONS.len())
            .filter(|kind| under(EXCEPTIONS[*kind]))
            .collect();
        // what each is based on comes before it
        let mut caught = vec![false; self.classes.len()];
        for (i, class) in self.classes.iter().enumerate() {
            caught[i] = class.name == name
                || match self.places.get(&class.base) {
                    Some(base) => caught[*base],
                    None => under(&class.base),
                };
            if caught[i] {
                found.push(EXCEPTIONS.len() + i);
            }
        }
        Some(found)
    }
}
