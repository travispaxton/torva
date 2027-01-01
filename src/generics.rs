//! Generic classes, as in `class Box[T]`. Each `Box[int]` becomes a class of its
//! own by that name, before a program is compiled, so that nothing after this
//! has to know of type parameters.

use std::cell::RefCell;
use std::collections::HashMap;

use ruff_python_ast::visitor::transformer::{Transformer, walk_expr, walk_stmt};
use ruff_python_ast::{Expr, ExprName, ModModule, Stmt, StmtClassDef, TypeParam};
use ruff_text_size::{Ranged, TextRange};

type Error = (String, TextRange);

/// A class's name without its type arguments, as Python's `repr` has it.
pub(crate) fn bare(name: &str) -> &str {
    name.split('[').next().unwrap_or(name)
}

/// The name of a class that's written with `arguments`.
pub(crate) fn full<'a>(name: &str, arguments: impl Iterator<Item = &'a str>) -> String {
    let arguments: Vec<_> = arguments.collect();
    if arguments.is_empty() {
        return name.into();
    }
    format!("{name}[{}]", arguments.join(", "))
}

/// The name of a class in the `torva` section, where `Box[int]` is written as if
/// `int` were its parameter.
pub(crate) fn stubbed(class: &StmtClassDef) -> String {
    let params = class.type_params.iter().flat_map(|p| p.iter());
    full(&class.name, params.map(|p| p.name().as_str()))
}

/// A use of a generic class.
struct Use {
    name: String,
    class: String,
    arguments: Vec<String>,
}

struct Expander<'a> {
    generics: &'a HashMap<&'a str, &'a StmtClassDef>,
    /// What the parameters of the class being expanded stand for.
    arguments: HashMap<String, String>,
    uses: &'a RefCell<Vec<Use>>,
    error: &'a RefCell<Option<Error>>,
}

impl Expander<'_> {
    fn fail(&self, message: String, at: TextRange) {
        self.error.borrow_mut().get_or_insert((message, at));
    }

    /// Replaces what's in a type.
    fn ty(&self, e: &mut Expr) {
        match e {
            Expr::Name(n) => {
                if let Some(argument) = self.arguments.get(n.id.as_str()) {
                    n.id = argument.as_str().into();
                } else if self.generics.contains_key(n.id.as_str()) {
                    let message = format!("`{0}` needs its type arguments: write `{0}[...]`", n.id);
                    self.fail(message, n.range);
                }
            }
            Expr::Subscript(s) => {
                let generic = match &*s.value {
                    Expr::Name(n) => self.generics.get(n.id.as_str()),
                    _ => None,
                };
                if let Some(class) = generic {
                    self.apply(class, e);
                    return;
                }
                self.ty(&mut s.slice);
            }
            Expr::Tuple(t) => t.elts.iter_mut().for_each(|e| self.ty(e)),
            Expr::BinOp(b) => {
                self.ty(&mut b.left);
                self.ty(&mut b.right);
            }
            _ => {}
        }
    }

    /// Replaces `Box[int]` with the name of the class that it is.
    fn apply(&self, class: &StmtClassDef, e: &mut Expr) {
        let Expr::Subscript(s) = &mut *e else {
            return;
        };
        let given = match &mut *s.slice {
            Expr::Tuple(t) if !t.elts.is_empty() => &mut t.elts[..],
            one => std::slice::from_mut(one),
        };
        let mut arguments = Vec::new();
        for argument in given {
            self.ty(argument);
            match argument {
                Expr::Name(n) if !n.id.contains('[') => arguments.push(n.id.to_string()),
                other => {
                    let message = "a type argument has to be a class or a type that's one name";
                    return self.fail(message.into(), other.range());
                }
            }
        }
        let params = class.type_params.as_ref().map_or(0, |p| p.len());
        if arguments.len() != params {
            let message = format!(
                "`{}` takes {params} type argument{}, not {}",
                class.name,
                if params == 1 { "" } else { "s" },
                arguments.len()
            );
            return self.fail(message, s.range);
        }
        let name = full(&class.name, arguments.iter().map(String::as_str));
        let replaced = ExprName {
            node_index: s.node_index.clone(),
            range: s.range,
            id: name.as_str().into(),
            ctx: s.ctx,
        };
        let class = class.name.to_string();
        self.uses.borrow_mut().push(Use {
            name,
            class,
            arguments,
        });
        *e = Expr::Name(replaced);
    }
}

impl Transformer for Expander<'_> {
    fn visit_annotation(&self, e: &mut Expr) {
        self.ty(e);
    }

    fn visit_expr(&self, e: &mut Expr) {
        match e {
            Expr::Subscript(s) => {
                if let Expr::Name(n) = &*s.value
                    && let Some(class) = self.generics.get(n.id.as_str())
                {
                    self.apply(class, e);
                    return;
                }
            }
            Expr::Name(n) => {
                if self.arguments.contains_key(n.id.as_str()) {
                    self.fail(format!("`{}` is only a type here", n.id), n.range);
                } else if self.generics.contains_key(n.id.as_str()) {
                    self.ty(e);
                }
                return;
            }
            _ => {}
        }
        walk_expr(self, e);
    }
}

/// Makes a class of each use of a generic one, or gives nothing if there are
/// none.
pub(crate) fn expand(module: &ModModule) -> Result<Option<ModModule>, Error> {
    let mut generics = HashMap::new();
    for stmt in &module.body {
        let Stmt::ClassDef(class) = stmt else {
            continue;
        };
        let Some(params) = &class.type_params else {
            continue;
        };
        for param in params.iter() {
            match param {
                TypeParam::TypeVar(t) if t.bound.is_none() && t.default.is_none() => {}
                _ => {
                    let message = "a type parameter can only be a name, as `T` in `class Box[T]`";
                    return Err((message.into(), param.range()));
                }
            }
        }
        generics.insert(class.name.as_str(), class);
    }
    if generics.is_empty() {
        return Ok(None);
    }
    for stmt in &module.body {
        let name = match stmt {
            Stmt::ClassDef(c) => &c.name,
            Stmt::FunctionDef(f) => &f.name,
            _ => continue,
        };
        let found = generics.get(name.as_str());
        if found.is_some_and(|class| class.name.range != name.range) {
            return Err((format!("`{name}` is defined twice"), name.range));
        }
    }

    let (uses, error) = (RefCell::new(Vec::new()), RefCell::new(None));
    let expander = |arguments| Expander {
        generics: &generics,
        arguments,
        uses: &uses,
        error: &error,
    };
    let mut body: Vec<_> = module.body.iter().cloned().collect();
    let is_generic = |s: &Stmt| matches!(s, Stmt::ClassDef(c) if c.type_params.is_some());
    for stmt in body.iter_mut().filter(|s| !is_generic(s)) {
        walk_stmt(&expander(HashMap::new()), stmt);
    }
    // a class can use others, or itself with other arguments
    let mut made: Vec<(String, Stmt)> = Vec::new();
    loop {
        if let Some(error) = error.take() {
            return Err(error);
        }
        let Some(used) = uses.borrow_mut().pop() else {
            break;
        };
        if made
            .iter()
            .any(|(_, s)| matches!(s, Stmt::ClassDef(c) if c.name.as_str() == used.name))
        {
            continue;
        }
        let mut class = generics[used.class.as_str()].clone();
        let params = class.type_params.take().expect("a generic class");
        let mut arguments = HashMap::new();
        for (param, argument) in params.iter().zip(used.arguments) {
            arguments.insert(param.name().to_string(), argument);
        }
        class.name.id = used.name.as_str().into();
        for stmt in &class.body {
            if let Stmt::FunctionDef(f) = stmt
                && f.decorator_list.iter().any(
                    |d| matches!(&d.expression, Expr::Name(n) if n.id.as_str() == "staticmethod"),
                )
            {
                let message = "a generic class can't have a static method";
                return Err((message.into(), f.name.range));
            }
        }
        let mut stmt = Stmt::ClassDef(class);
        walk_stmt(&expander(arguments), &mut stmt);
        made.push((used.class, stmt));
    }
    let mut expanded = module.clone();
    expanded.body = body
        .into_iter()
        .flat_map(|stmt| match &stmt {
            Stmt::ClassDef(c) if c.type_params.is_some() => made
                .iter()
                .filter(|(class, _)| *class == c.name.as_str())
                .map(|(_, stmt)| stmt.clone())
                .collect(),
            _ => vec![stmt],
        })
        .collect();
    Ok(Some(expanded))
}
