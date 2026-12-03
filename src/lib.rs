//! A virtual machine that runs programs as lightweight fibers across all cores.
//!
//! ```
//! use torva::{Module, Value, VirtualMachine};
//!
//! let program = Module::from_text(r#"
//!     (import shout (params str) (returns str))
//!     (func main (params str) (returns str) (registers 2)
//!       (call_host r1 shout r0 1)
//!       (ret r1))
//! "#)?;
//! let vm = VirtualMachine::builder(program)
//!     .function("shout", |args| match &args[0] {
//!         Value::Str(s) => Ok(Value::from(s.to_uppercase())),
//!         _ => unreachable!("the verifier checked the argument type"),
//!     })
//!     .build()?;
//! assert_eq!(vm.run("main", vec![Value::from("hi")])?.wait(), Ok(Value::from("HI")));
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

pub use compiler::{CompileError, Signature, compile, compile_to_text, compile_with};
pub use limits::Limits;
pub use program::{Module, Type};
pub use scheduler::Reply;
pub use value::{ErrorKind, Exception, RecordValue, Value};
pub use vm::{Builder, Call, VirtualMachine};
