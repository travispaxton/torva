//! Links the modules a program imports into it: `from sales.pricing import
//! discount` brings in function `discount` of the module `sales.pricing`,
//! whose source the host gives by its path, and `from sales import pricing`
//! the module itself, whose functions are then called as `pricing.discount(x)`.
//! Records come in by name too: `from sales.pricing import Quote`.
//!
//! The host's libraries come first: a library the host or Torva provides,
//! like `torva`, `host` or `db`, is never asked for as a module, nor is any
//! path under one, so a module can't take the host's names.
//!
//! Each module compiles on its own, and then into each program that imports
//! it: its functions, records and imports are merged into the program's, as
//! if one source had defined them all, so the result is one ordinary module.
//! A module's functions and records get names of their own,
//! `sales__pricing__discount`, so they can't clash with the program's or be
//! taken for its exports, and errors show them by path:
//! `sales.pricing.discount`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::syntax::{
    Catch, Expr, Function, Import, Imported, Param, Parser, RecordDecl, Source, Span, Stmt, lex,
    lexed,
};
use super::{CompileError, Result, Signature, error};
use crate::program::Type;

/// Asks the host for a module's source by its path, like `sales.pricing`:
/// `Ok(None)` if there's no such module, or `Err` to fail the compile.
pub type Modules<'a> = dyn FnMut(&str) -> std::result::Result<Option<String>, String> + 'a;

/// Whether `library` is one the host or Torva provides, which a module can't
/// be, nor any path under it.
pub(super) fn hosts_library(library: &str, signatures: &HashMap<String, Signature>) -> bool {
    let root = library.split('.').next().unwrap_or(library);
    root == "torva"
        || root == "host"
        || signatures
            .keys()
            .any(|key| key.split_once('.').is_some_and(|(l, _)| l == root))
}

/// `error`, about module `path`: its message starts with the path, and it's
/// about no place in the program's source. The program's own, `""`, as is.
pub(super) fn in_module(path: &str, error: CompileError) -> CompileError {
    if path.is_empty() {
        return error;
    }
    CompileError::new(format!("{path}: {}", error.message))
}

/// What a name a module imports from another is.
#[derive(Clone, Debug)]
enum Target {
    /// A function of module `.0`.
    Function(usize, String),
    /// A record of module `.0`.
    Record(usize, String),
    /// Module `.0` itself: `pricing` in `from sales import pricing`.
    Module(usize),
}

/// A module, parsed, with what it imports from others by the names it uses.
struct Loaded {
    /// `sales.pricing`, or for the program, `""`.
    path: String,
    parsed: Source,
    targets: HashMap<String, Target>,
}

/// A program and the modules it imports, merged into one source.
pub(super) struct Linked {
    pub source: Source,
    /// The functions that came from modules, by their names in `source`.
    pub from_modules: HashSet<String>,
    /// What to call each in errors: `sales.pricing.discount` for
    /// `sales__pricing__discount`.
    pub shown: Vec<(String, String)>,
    /// The functions and records the root imports from modules, by the
    /// names it uses: `sales__pricing__discount` for `discount`.
    pub local: HashMap<String, String>,
    /// The modules the root imports whole, by the names it uses: `pricing`
    /// for `sales.pricing` in `from sales import pricing`.
    pub modules: HashMap<String, String>,
}

/// `error`, naming the modules' functions as their paths do: `shown` is a
/// linked program's.
pub(super) fn shown(shown: &[(String, String)], mut error: CompileError) -> CompileError {
    for (name, path) in shown {
        error.message = error.message.replace(name.as_str(), path);
    }
    error
}

/// The program, loaded for analyzing: see `Linker::analyzed_program`.
pub(super) struct AnalyzedProgram {
    pub index: usize,
    pub tree: super::cst::SyntaxNode,
    pub errors: Vec<CompileError>,
    pub poisoned: Vec<String>,
}

pub(super) struct Linker<'a, 'm> {
    modules: &'a mut Modules<'m>,
    signatures: &'a HashMap<String, Signature>,
    host_records: Vec<String>,
    /// What `modules` said of each path asked about.
    sources: HashMap<String, Option<String>>,
    /// Every module loaded, each after those it imports.
    loaded: Vec<Loaded>,
    index: HashMap<String, usize>,
    /// The modules being loaded, outermost first, to find cycles.
    stack: Vec<String>,
}

impl<'a, 'm> Linker<'a, 'm> {
    pub fn new(
        modules: &'a mut Modules<'m>,
        signatures: &'a HashMap<String, Signature>,
        host_records: Vec<String>,
    ) -> Self {
        Linker {
            modules,
            signatures,
            host_records,
            sources: HashMap::new(),
            loaded: Vec::new(),
            index: HashMap::new(),
            stack: Vec::new(),
        }
    }

    /// The modules loaded, other than the program: their indices and paths,
    /// each after those it imports.
    pub fn libraries(&self) -> Vec<(usize, String)> {
        self.loaded
            .iter()
            .enumerate()
            .filter(|(_, m)| !m.path.is_empty())
            .map(|(i, m)| (i, m.path.clone()))
            .collect()
    }

    /// The source of each module loaded, by its path.
    pub fn sources(&self) -> HashMap<String, String> {
        self.loaded
            .iter()
            .filter(|m| !m.path.is_empty())
            .filter_map(|m| Some((m.path.clone(), self.sources.get(&m.path)?.clone()?)))
            .collect()
    }

    fn source(&mut self, path: &str) -> Result<Option<String>> {
        if let Some(found) = self.sources.get(path) {
            return Ok(found.clone());
        }
        let found = (self.modules)(path).map_err(CompileError::new)?;
        self.sources.insert(path.to_string(), found.clone());
        Ok(found)
    }

    /// Loads the program, `source`, and every module it imports.
    pub fn program(&mut self, source: &str) -> Result<usize> {
        self.load("", source.to_string())
    }

    fn load(&mut self, path: &str, source: String) -> Result<usize> {
        if let Some(&index) = self.index.get(path) {
            return Ok(index);
        }
        if let Some(at) = self.stack.iter().position(|p| p == path) {
            let mut cycle = self.stack[at..].to_vec();
            cycle.push(path.to_string());
            return Err(CompileError::new(format!(
                "modules import each other: {}",
                cycle.join(" -> ")
            )));
        }
        self.stack.push(path.to_string());
        let loaded = self.parse(path, &source);
        self.stack.pop();
        self.loaded.push(loaded?);
        let index = self.loaded.len() - 1;
        self.index.insert(path.to_string(), index);
        Ok(index)
    }

    /// For analyzing: the program, `source`, which may be mid-edit, parsed
    /// as far as it parses, with the modules it imports loaded as far as
    /// they can be. Its index, its syntax tree, and what's wrong with it,
    /// each import that can't be loaded among them; and the names of those
    /// imports, whose uses would only repeat their errors.
    pub fn analyzed_program(&mut self, source: &str) -> AnalyzedProgram {
        let first = Parser::new(lex(source), &self.host_records)
            .recovering()
            .source()
            .unwrap_or_default();
        let mut errors = Vec::new();
        let mut poisoned = Vec::new();
        let mut targets = HashMap::new();
        let mut records = Vec::new();
        for import in &first.imports {
            if hosts_library(&import.library, self.signatures) {
                if import.library.contains('.') {
                    let root = import.library.split('.').next().unwrap_or_default();
                    let message = format!(
                        "{} is the host's: its libraries are one level, like {root}",
                        import.library
                    );
                    errors.push(error(import.line, message));
                    poisoned.extend(import.names.iter().map(|entry| entry.local.clone()));
                }
                continue;
            }
            for entry in &import.names {
                let failed = if entry.signature.is_some() {
                    "only host functions declare a signature".to_string()
                } else {
                    match self.target(&import.library, &entry.name) {
                        Ok(Ok(target)) => {
                            if let Target::Record(..) = target {
                                records.push(entry.local.clone());
                            }
                            if targets.insert(entry.local.clone(), target).is_some() {
                                let message = format!("{} is already imported", entry.local);
                                errors.push(error(entry.local_span, message));
                            }
                            continue;
                        }
                        Ok(Err(message)) => message,
                        // A module that doesn't load, said where it's imported.
                        Err(failed) => failed.message,
                    }
                };
                errors.push(error(entry.span, failed));
                poisoned.push(entry.local.clone());
            }
        }
        let mut known = self.host_records.clone();
        known.extend(records);
        let mut parser = Parser::new(lex(source), &known).recovering();
        let parsed = parser.source().unwrap_or_default();
        let tree = parser.tree();
        errors.append(&mut parser.errors);
        self.loaded.push(Loaded {
            path: String::new(),
            parsed,
            targets,
        });
        let index = self.loaded.len() - 1;
        self.index.insert(String::new(), index);
        AnalyzedProgram {
            index,
            tree,
            errors,
            poisoned,
        }
    }

    /// Parses module `path` once what it imports is loaded, knowing the
    /// records it imports.
    fn parse(&mut self, path: &str, source: &str) -> Result<Loaded> {
        let wrap = |e: CompileError| in_module(path, e);
        // Its imports parse without knowing its records.
        let first = Parser::new(lex(source), &self.host_records)
            .recovering()
            .source()
            .unwrap_or_default();
        let mut targets = HashMap::new();
        let mut records = Vec::new();
        for import in &first.imports {
            if hosts_library(&import.library, self.signatures) {
                if import.library.contains('.') {
                    let root = import.library.split('.').next().unwrap_or_default();
                    let message = format!(
                        "{} is the host's: its libraries are one level, like {root}",
                        import.library
                    );
                    return Err(wrap(error(import.line, message)));
                }
                continue;
            }
            for entry in &import.names {
                if entry.signature.is_some() {
                    let message = "only host functions declare a signature";
                    return Err(wrap(error(entry.span, message)));
                }
                let target = match self.target(&import.library, &entry.name)? {
                    Ok(target) => target,
                    Err(message) => return Err(wrap(error(entry.span, message))),
                };
                if let Target::Record(..) = target {
                    records.push(entry.local.clone());
                }
                if targets.insert(entry.local.clone(), target).is_some() {
                    let message = format!("{} is already imported", entry.local);
                    return Err(wrap(error(entry.local_span, message)));
                }
            }
        }
        let mut known = self.host_records.clone();
        known.extend(records);
        let parsed = Parser::new(lexed(source).map_err(wrap)?, &known)
            .source()
            .map_err(wrap)?;
        Ok(Loaded {
            path: path.to_string(),
            parsed,
            targets,
        })
    }

    /// What `name` in `from library import name` is: a function or record of
    /// module `library`, or module `library.name`. `Err` inside says why it's
    /// none of them.
    fn target(&mut self, library: &str, name: &str) -> Result<std::result::Result<Target, String>> {
        let module = match self.source(library)? {
            Some(source) => Some(self.load(library, source)?),
            None => None,
        };
        let declared = module.and_then(|index| {
            let parsed = &self.loaded[index].parsed;
            if parsed.functions.iter().any(|f| f.name == name) {
                Some(Target::Function(index, name.to_string()))
            } else if parsed.records.iter().any(|r| r.name == name) {
                Some(Target::Record(index, name.to_string()))
            } else {
                None
            }
        });
        let path = format!("{library}.{name}");
        let submodule = self.source(&path)?;
        Ok(match (declared, submodule) {
            (Some(_), Some(_)) => Err(format!(
                "{path} is ambiguous: module {library} defines {name}, and {path} is a module"
            )),
            (Some(target), None) => Ok(target),
            (None, Some(source)) => Ok(Target::Module(self.load(&path, source)?)),
            (None, None) if module.is_some() => Err(format!("module {library} has no {name}")),
            (None, None) => Err(format!("unknown library {library}")),
        })
    }

    /// Module `root`, the program or a module compiled on its own, with
    /// every module it imports merged into it.
    pub fn link(&self, root: usize) -> Result<Linked> {
        // Those it needs: what it imports, and what they import.
        let mut needed = vec![root];
        let mut seen = HashSet::from([root]);
        let mut i = 0;
        while let Some(&module) = needed.get(i) {
            // In order of loading, so the same modules always link the same way.
            let mut targets: Vec<usize> = self.loaded[module]
                .targets
                .values()
                .map(|target| {
                    let (Target::Function(m, _) | Target::Record(m, _) | Target::Module(m)) =
                        target;
                    *m
                })
                .collect();
            targets.sort_unstable();
            for m in targets {
                if seen.insert(m) {
                    needed.push(m);
                }
            }
            i += 1;
        }
        let mut names = Naming::new(&self.host_records);
        for &module in &needed {
            names.name(module, &self.loaded[module], module == root);
        }
        let mut source = Source::default();
        let mut from_modules = HashSet::new();
        let mut shown = Vec::new();
        let mut local = HashMap::new();
        let mut modules = HashMap::new();
        for (name, target) in &self.loaded[root].targets {
            let global = match target {
                Target::Function(m, f) => &names.functions[&(*m, f.clone())],
                Target::Record(m, r) => &names.records[&(*m, r.clone())],
                Target::Module(m) => {
                    modules.insert(name.clone(), self.loaded[*m].path.clone());
                    continue;
                }
            };
            local.insert(name.clone(), global.clone());
        }
        for &module in &needed {
            let loaded = &self.loaded[module];
            let scope = names.scope(module, loaded)?;
            let library = module != root;
            for record in &loaded.parsed.records {
                let name = scope.records[&record.name].1.to_string();
                if library {
                    shown.push((name.clone(), format!("{}.{}", loaded.path, record.name)));
                }
                source.records.push(RecordDecl {
                    name,
                    fields: record
                        .fields
                        .iter()
                        .map(|(name, t)| (name.clone(), scope.ty(t)))
                        .collect(),
                });
            }
            for import in &loaded.parsed.imports {
                if !hosts_library(&import.library, self.signatures) {
                    continue;
                }
                let mut entries = Vec::new();
                for entry in &import.names {
                    let Some(local) = names.import_local(module, &entry.local) else {
                        // Another module imports it by this name already.
                        continue;
                    };
                    entries.push(Imported {
                        name: entry.name.clone(),
                        span: scope.span(entry.span),
                        signature: entry.signature.as_ref().map(|(params, ret)| {
                            (
                                params.iter().map(|p| scope.param(p)).collect(),
                                scope.ty(ret),
                            )
                        }),
                        local,
                        local_span: scope.span(entry.local_span),
                    });
                }
                if !entries.is_empty() {
                    source.imports.push(Import {
                        library: import.library.clone(),
                        names: entries,
                        line: import.line,
                    });
                }
            }
            for function in &loaded.parsed.functions {
                let original = function.name.clone();
                let function = scope.function(function)?;
                if library {
                    from_modules.insert(function.name.clone());
                    shown.push((function.name.clone(), format!("{}.{original}", loaded.path)));
                }
                source.functions.push(function);
            }
            for (base, record, line) in &loaded.parsed.instances {
                let base = scope.imports.get(base).cloned().unwrap_or(base.clone());
                let record = scope
                    .records
                    .get(record)
                    .map_or(record.clone(), |(_, name)| name.to_string());
                source.instances.push((base, record, *line));
            }
        }
        // The program's records come first, then the modules', in the order
        // their indices were given.
        let order: HashMap<String, u32> = names
            .record_order
            .iter()
            .enumerate()
            .map(|(i, name)| (name.clone(), i as u32))
            .collect();
        source.records.sort_by_key(|r| order[&r.name]);
        // Longest first, so no name is replaced inside another.
        shown.sort_by_key(|(name, _): &(String, String)| std::cmp::Reverse(name.len()));
        Ok(Linked {
            source,
            from_modules,
            shown,
            local,
            modules,
        })
    }
}

/// The names a linked program gives what each of its modules defines and
/// imports.
struct Naming {
    host_records: Vec<String>,
    /// Each module's functions, by (module, name).
    functions: HashMap<(usize, String), String>,
    records: HashMap<(usize, String), String>,
    /// Every record the modules define, by its name in the program, in order.
    record_order: Vec<String>,
    /// Each module's host and Torva imports, by (module, local name): the
    /// name the program knows it by, and whether this module brings it in,
    /// or another did already.
    imports: HashMap<(usize, String), (String, bool)>,
    /// What each local name of the program's host and Torva imports is:
    /// (library, name).
    import_owners: HashMap<String, (String, String)>,
    taken_functions: HashSet<String>,
    taken_records: HashSet<String>,
}

/// `sales__pricing__discount`
fn mangle(path: &str, name: &str) -> String {
    format!("{}__{name}", path.replace('.', "__"))
}

/// `base`, or if it's taken, `base_2`, `base_3` and on: a name not in
/// `taken`, which it's added to.
fn fresh(base: String, taken: &mut HashSet<String>) -> String {
    let mut name = base.clone();
    let mut n = 2;
    while taken.contains(&name) {
        name = format!("{base}_{n}");
        n += 1;
    }
    taken.insert(name.clone());
    name
}

impl Naming {
    fn new(host_records: &[String]) -> Naming {
        Naming {
            host_records: host_records.to_vec(),
            functions: HashMap::new(),
            records: HashMap::new(),
            record_order: Vec::new(),
            imports: HashMap::new(),
            import_owners: HashMap::new(),
            taken_functions: HashSet::new(),
            taken_records: host_records.iter().cloned().collect(),
        }
    }

    /// Names what `module` defines and imports from the host: the root's as
    /// it does, the rest as they can.
    fn name(&mut self, index: usize, module: &Loaded, root: bool) {
        for function in &module.parsed.functions {
            let name = if root {
                self.taken_functions.insert(function.name.clone());
                function.name.clone()
            } else {
                fresh(
                    mangle(&module.path, &function.name),
                    &mut self.taken_functions,
                )
            };
            self.functions.insert((index, function.name.clone()), name);
        }
        for record in &module.parsed.records {
            let name = if root {
                self.taken_records.insert(record.name.clone());
                record.name.clone()
            } else {
                fresh(mangle(&module.path, &record.name), &mut self.taken_records)
            };
            self.record_order.push(name.clone());
            self.records.insert((index, record.name.clone()), name);
        }
        for import in &module.parsed.imports {
            for entry in &import.names {
                let what = (import.library.clone(), entry.name.clone());
                let local = &entry.local;
                let named = match self.import_owners.get(local) {
                    // The program's own, as it has them.
                    _ if root => {
                        self.taken_functions.insert(local.clone());
                        (local.clone(), true)
                    }
                    // Another module imports the same by the same name.
                    Some(owner) if *owner == what => (local.clone(), false),
                    None if !self.taken_functions.contains(local) => {
                        self.taken_functions.insert(local.clone());
                        (local.clone(), true)
                    }
                    _ => (
                        fresh(mangle(&module.path, local), &mut self.taken_functions),
                        true,
                    ),
                };
                self.import_owners.insert(named.0.clone(), what);
                self.imports.insert((index, local.clone()), named);
            }
        }
    }

    /// The name the program knows an import of `module` by, if the module
    /// brings it in: None if another module imports it by that name.
    fn import_local(&self, module: usize, local: &str) -> Option<String> {
        let (name, brings) = &self.imports[&(module, local.to_string())];
        brings.then(|| name.clone())
    }

    /// What each name `module` uses is in the program.
    fn scope(&self, index: usize, module: &Loaded) -> Result<Scope> {
        let mut scope = Scope {
            functions: HashMap::new(),
            modules: HashMap::new(),
            imports: HashMap::new(),
            records: HashMap::new(),
            library: !module.path.is_empty(),
            module_functions: HashMap::new(),
        };
        let order: HashMap<&String, u32> = self
            .host_records
            .iter()
            .chain(&self.record_order)
            .enumerate()
            .map(|(i, name)| (name, i as u32))
            .collect();
        let record = |name: &String| (order[name], Arc::<str>::from(name.as_str()));
        for name in &self.host_records {
            scope.records.insert(name.clone(), record(name));
        }
        for ((m, name), global) in &self.functions {
            if *m == index {
                scope.functions.insert(name.clone(), global.clone());
            }
            scope
                .module_functions
                .insert((*m, name.clone()), global.clone());
        }
        for ((m, name), global) in &self.records {
            if *m == index {
                scope.records.insert(name.clone(), record(global));
            }
        }
        for ((m, local), (global, _)) in &self.imports {
            if *m == index {
                scope.imports.insert(local.clone(), global.clone());
            }
        }
        for (local, target) in &module.targets {
            match target {
                Target::Function(m, name) => {
                    let global = &self.functions[&(*m, name.clone())];
                    scope.functions.insert(local.clone(), global.clone());
                }
                Target::Record(m, name) => {
                    let global = &self.records[&(*m, name.clone())];
                    scope.records.insert(local.clone(), record(global));
                }
                Target::Module(m) => {
                    scope.modules.insert(local.clone(), *m);
                }
            }
        }
        Ok(scope)
    }
}

/// What the names one module uses are in the linked program.
struct Scope {
    /// Its functions and those it imports, by the names it uses.
    functions: HashMap<String, String>,
    /// The modules it imports whole: `pricing` in `from sales import pricing`.
    modules: HashMap<String, usize>,
    /// Its host and Torva imports.
    imports: HashMap<String, String>,
    /// The records it can use: (index, name) in the program.
    records: HashMap<String, (u32, Arc<str>)>,
    /// Whether it's a module the program imports, whose places in its own
    /// source mean nothing in the program's.
    library: bool,
    /// Every module's functions, for calls through a module it imports.
    module_functions: HashMap<(usize, String), String>,
}

/// The variables `body` binds in blocks of their own: loop and catch
/// variables.
fn block_variables(body: &[Stmt], found: &mut HashSet<String>) {
    for stmt in body {
        match stmt {
            Stmt::If {
                then, otherwise, ..
            } => {
                block_variables(then, found);
                block_variables(otherwise, found);
            }
            Stmt::While { body, .. } => block_variables(body, found),
            Stmt::For {
                index, item, body, ..
            } => {
                found.extend(index.iter().cloned());
                found.insert(item.clone());
                block_variables(body, found);
            }
            Stmt::Try {
                body,
                catches,
                finally,
                ..
            } => {
                block_variables(body, found);
                for catch in catches {
                    found.extend(catch.name.iter().cloned());
                    block_variables(&catch.body, found);
                }
                if let Some(finally) = finally {
                    block_variables(finally, found);
                }
            }
            _ => {}
        }
    }
}

impl Scope {
    fn span(&self, span: Span) -> Span {
        if self.library {
            Span::at(span.line)
        } else {
            span
        }
    }

    fn ty(&self, t: &Type) -> Type {
        match t {
            Type::Record(index, name) => match self.records.get(&**name) {
                Some((index, name)) => Type::Record(*index, name.clone()),
                None => Type::Record(*index, name.clone()),
            },
            Type::List(item) => Type::List(Box::new(self.ty(item))),
            Type::Task(result) => Type::Task(Box::new(self.ty(result))),
            Type::Optional(value) => Type::Optional(Box::new(self.ty(value))),
            Type::Map(key, value) => Type::Map(Box::new(self.ty(key)), Box::new(self.ty(value))),
            other => other.clone(),
        }
    }

    fn param(&self, param: &Param) -> Param {
        Param {
            name: param.name.clone(),
            ty: self.ty(&param.ty),
            default: param.default.as_ref().map(|d| self.span_only(d)),
        }
    }

    /// A default's literal, placed in the program.
    fn span_only(&self, expr: &Expr) -> Expr {
        let bound = HashSet::new();
        self.expr(expr, &bound).unwrap_or_else(|_| expr.clone())
    }

    fn function(&self, function: &Function) -> Result<Function> {
        let mut bound: HashSet<String> = function.bindings.iter().map(|(n, _)| n.clone()).collect();
        bound.extend(function.params.iter().map(|p| p.name.clone()));
        block_variables(&function.body, &mut bound);
        Ok(Function {
            name: self
                .functions
                .get(&function.name)
                .cloned()
                .unwrap_or(function.name.clone()),
            params: function.params.iter().map(|p| self.param(p)).collect(),
            ret: function.ret.as_ref().map(|t| self.ty(t)),
            body: self.body(&function.body, &bound)?,
            line: function.line,
            span: self.span(function.span),
            named: function.named,
            bindings: function
                .bindings
                .iter()
                .map(|(name, span)| (name.clone(), self.span(*span)))
                .collect(),
        })
    }

    fn body(&self, body: &[Stmt], bound: &HashSet<String>) -> Result<Vec<Stmt>> {
        body.iter().map(|s| self.stmt(s, bound)).collect()
    }

    fn stmt(&self, stmt: &Stmt, bound: &HashSet<String>) -> Result<Stmt> {
        let e = |expr: &Expr| self.expr(expr, bound);
        Ok(match stmt {
            Stmt::Assign {
                name,
                value,
                line,
                annotation,
            } => Stmt::Assign {
                name: name.clone(),
                value: e(value)?,
                line: *line,
                annotation: annotation.as_ref().map(|t| self.ty(t)),
            },
            Stmt::SetIndex {
                object,
                key,
                op,
                value,
                line,
            } => Stmt::SetIndex {
                object: e(object)?,
                key: e(key)?,
                op: op.clone(),
                value: e(value)?,
                line: *line,
            },
            Stmt::SetField {
                object,
                field,
                op,
                value,
                line,
            } => Stmt::SetField {
                object: e(object)?,
                field: field.clone(),
                op: op.clone(),
                value: e(value)?,
                line: *line,
            },
            Stmt::If {
                cond,
                then,
                otherwise,
                line,
            } => Stmt::If {
                cond: e(cond)?,
                then: self.body(then, bound)?,
                otherwise: self.body(otherwise, bound)?,
                line: *line,
            },
            Stmt::While { cond, body, line } => Stmt::While {
                cond: e(cond)?,
                body: self.body(body, bound)?,
                line: *line,
            },
            Stmt::For {
                index,
                item,
                index_at,
                item_at,
                list,
                body,
                line,
            } => Stmt::For {
                index: index.clone(),
                item: item.clone(),
                index_at: index_at.map(|s| self.span(s)),
                item_at: self.span(*item_at),
                list: e(list)?,
                body: self.body(body, bound)?,
                line: *line,
            },
            Stmt::Return { value, line } => Stmt::Return {
                value: value.as_ref().map(e).transpose()?,
                line: *line,
            },
            Stmt::Expr(expr, line) => Stmt::Expr(e(expr)?, *line),
            Stmt::Try {
                body,
                catches,
                finally,
                line,
            } => Stmt::Try {
                body: self.body(body, bound)?,
                catches: catches
                    .iter()
                    .map(|c| {
                        Ok(Catch {
                            kind: c.kind.clone(),
                            name: c.name.clone(),
                            name_at: c.name_at.map(|s| self.span(s)),
                            body: self.body(&c.body, bound)?,
                            line: c.line,
                        })
                    })
                    .collect::<Result<_>>()?,
                finally: finally.as_ref().map(|f| self.body(f, bound)).transpose()?,
                line: *line,
            },
            Stmt::Throw { value, line } => Stmt::Throw {
                value: e(value)?,
                line: *line,
            },
            Stmt::Break(line) => Stmt::Break(*line),
            Stmt::Continue(line) => Stmt::Continue(*line),
            Stmt::Partial {
                exprs,
                assigns,
                line,
            } => Stmt::Partial {
                exprs: exprs.iter().map(e).collect::<Result<_>>()?,
                assigns: assigns.clone(),
                line: *line,
            },
        })
    }

    /// What a name, not a variable, refers to as a value: a function, for
    /// `task.start(f)`, or a Torva library.
    fn name(&self, name: &str, bound: &HashSet<String>) -> String {
        if bound.contains(name) {
            return name.to_string();
        }
        self.functions
            .get(name)
            .or_else(|| self.imports.get(name))
            .cloned()
            .unwrap_or(name.to_string())
    }

    fn expr(&self, expr: &Expr, bound: &HashSet<String>) -> Result<Expr> {
        let e = |expr: &Expr| self.expr(expr, bound);
        let all = |exprs: &[Expr]| exprs.iter().map(e).collect::<Result<Vec<_>>>();
        Ok(match expr {
            Expr::Int(n, s) => Expr::Int(*n, self.span(*s)),
            Expr::Float(x, s) => Expr::Float(*x, self.span(*s)),
            Expr::Str(text, s) => Expr::Str(text.clone(), self.span(*s)),
            Expr::Bool(b, s) => Expr::Bool(*b, self.span(*s)),
            Expr::Nil(s) => Expr::Nil(self.span(*s)),
            Expr::Name(name, s) => Expr::Name(self.name(name, bound), self.span(*s)),
            Expr::Unary(op, operand, s) => {
                Expr::Unary(op.clone(), Box::new(e(operand)?), self.span(*s))
            }
            Expr::Binary(op, left, right, s) => Expr::Binary(
                op.clone(),
                Box::new(e(left)?),
                Box::new(e(right)?),
                self.span(*s),
            ),
            Expr::Call(name, args, s) => {
                let mut args = all(args)?;
                let name = match name.split_once('.') {
                    // `query[Router](...)`: the host's generic function, with
                    // the record, whose name it's also given first.
                    Some((base, record)) => {
                        let base = self.imports.get(base).map_or(base, String::as_str);
                        let record = self.records.get(record).map_or(record, |(_, n)| &**n);
                        if let Some(Expr::Str(_, at)) = args.first() {
                            args[0] = Expr::Str(record.to_string(), *at);
                        }
                        format!("{base}.{record}")
                    }
                    None => self
                        .functions
                        .get(name)
                        .or_else(|| self.imports.get(name))
                        .cloned()
                        .unwrap_or(name.clone()),
                };
                Expr::Call(name, args, self.span(*s))
            }
            Expr::Method(receiver, method, args, s) => {
                if let Expr::Name(name, at) = &**receiver
                    && !bound.contains(name)
                    && let Some(module) = self.modules.get(name)
                {
                    // `pricing.discount(x)`: a function of a module it imports.
                    let Some(function) = self.module_functions.get(&(*module, method.clone()))
                    else {
                        return Err(error(
                            *at,
                            format!("module {name} has no function {method}"),
                        ));
                    };
                    return Ok(Expr::Call(function.clone(), all(args)?, self.span(*s)));
                }
                Expr::Method(
                    Box::new(e(receiver)?),
                    method.clone(),
                    all(args)?,
                    self.span(*s),
                )
            }
            Expr::List(items, s) => Expr::List(all(items)?, self.span(*s)),
            Expr::Map(entries, s) => Expr::Map(
                entries
                    .iter()
                    .map(|(k, v)| Ok((e(k)?, e(v)?)))
                    .collect::<Result<_>>()?,
                self.span(*s),
            ),
            Expr::Record(name, fields, s) => Expr::Record(
                self.records
                    .get(name)
                    .map_or(name.clone(), |(_, n)| n.to_string()),
                fields
                    .iter()
                    .map(|(f, v)| Ok((f.clone(), e(v)?)))
                    .collect::<Result<_>>()?,
                self.span(*s),
            ),
            Expr::Index(object, key, s) => {
                Expr::Index(Box::new(e(object)?), Box::new(e(key)?), self.span(*s))
            }
            Expr::Field(object, field, s) => {
                Expr::Field(Box::new(e(object)?), field.clone(), self.span(*s))
            }
            Expr::Named(name, value, s) => {
                Expr::Named(name.clone(), Box::new(e(value)?), self.span(*s))
            }
            Expr::Evaluated(register, t) => Expr::Evaluated(*register, self.ty(t)),
        })
    }
}
