//! A virtual machine that runs programs as lightweight fibers across all cores.
//!
//! ```
//! use torva::{Module, Value, VirtualMachine};
//!
//! let program = Module::from_text(r#"
//!     (version 1)
//!     (import shout (params str) (returns str))
//!     (func main (params str) (returns str) (registers 2)
//!       (call_host r1 shout r0 1)
//!       (ret r1))
//! "#)?;
//! let vm = VirtualMachine::builder()
//!     .function("shout", |_, args| match &args[0] {
//!         Value::Str(s) => Ok(Value::from(s.to_uppercase())),
//!         _ => unreachable!("the verifier checked the argument type"),
//!     })
//!     .build()?;
//! // A VM runs any number of modules: `run` calls one's function once, and
//! // `vm.function(&program, "main")` binds one to call many times.
//! assert_eq!(vm.run(&program, "main", vec![Value::from("hi")])?.wait(), Ok(Value::from("HI")));
//! # Ok::<(), String>(())
//! ```

mod binary;
mod compiler;
mod fiber;
mod heap;
mod interp;
mod limits;
mod program;
mod scheduler;
mod text;
mod value;
mod verify;
mod vm;

#[cfg(feature = "python")]
mod python;

pub use compiler::{
    Analysis, Arg, Check, CompileError, Completion, HostCall, Hover, Member, Modules, NamedArg,
    Signature, StringArg, Strings, TYPE_PARAM, analyze, compile, compile_checked, compile_modules,
    compile_to_text, compile_with, complete, cst, format, string_args, syntax_tree, wanted_records,
};
pub use limits::{FuelMode, Limits};
pub use program::{Module, RecordDef, Type};
pub use scheduler::{Caller, Level, Reply};
pub use value::{ErrorKind, Exception, RecordValue, Value};
pub use vm::{Builder, Call, Function, VirtualMachine};
