//! A virtual machine that runs programs as lightweight fibers across all cores.
//!
//! ```
//! use torva::{HostModule, Module, Signature, Type, Value, VirtualMachine};
//!
//! let program = Module::from_text(r#"
//!     (version 3)
//!     (import host.shout (params str) (returns str))
//!     (func main (params str) (returns str) (registers 2)
//!       (call_host r1 host.shout r0 1)
//!       (ret r1))
//! "#)?;
//! // The host gives each function its signature, which the VM checks the
//! // program's imports against when it loads it.
//! let shout = Signature::new([("s", Type::Str)], Type::Str);
//! let host = HostModule::new().function("shout", shout, |_, args| match &args[0] {
//!     Value::Str(s) => Ok(Value::from(s.to_uppercase())),
//!     _ => unreachable!("the verifier checked the argument type"),
//! });
//! let vm = VirtualMachine::builder().bind("host", host).build()?;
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
pub use program::{Library, Module, RecordDef, Type};
pub use scheduler::{Caller, Level, Reply};
pub use value::{ErrorKind, Exception, RecordValue, Value};
pub use vm::{Binding, Builder, Call, Function, HostModule, VirtualMachine};
