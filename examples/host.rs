//! Compiles and runs examples/host.tv, which calls the Rust functions below.
//!
//! cargo run --example host

use std::collections::HashMap;
use std::error::Error;
use std::thread;
use std::time::Duration;

use torva::{HostModule, Library, Signature, Type, Value, VirtualMachine};

fn main() -> Result<(), Box<dyn Error>> {
    // The functions host.tv imports from host, each with its signature,
    // which the compiler checks host.tv's calls against, and the VM checks
    // its imports against when it loads it.
    let host = HostModule::new()
        // Runs on the worker thread that calls it.
        .function(
            "log",
            Signature::new([("message", Type::Str)], Type::Nil),
            |_, args| {
                if let [Value::Str(message)] = args {
                    println!("[torva] {message}");
                }
                Ok(Value::Nil)
            },
        )
        // Answers later from another thread, as an async runtime would.
        .function_async(
            "fetch_price",
            Signature::new([("item", Type::Str)], Type::Float),
            |args, reply| {
                thread::spawn(move || {
                    thread::sleep(Duration::from_millis(100));
                    let price = match &args[..] {
                        [Value::Str(item)] if item.as_str() == "apple" => 0.5,
                        [Value::Str(item)] if item.as_str() == "bread" => 2.25,
                        _ => 1.0,
                    };
                    reply.send(Ok(Value::Float(price)));
                });
            },
        );
    // What host.tv imports: those functions at host, and Torva's task
    // library at task. The same bindings compile it and run it.
    let bind = HostModule::new()
        .bind("host", host)
        .bind("task", Library::Task);
    let program = torva::compile_with(include_str!("host.tv"), &bind, &HashMap::new(), &[])?;
    let vm = VirtualMachine::builder().bind_all(bind).build()?;
    // One VM runs any number of modules.
    let total = vm.run(
        &program,
        "total",
        vec![Value::from("apple"), Value::from("bread")],
    )?;
    println!("{}", total.wait()?);
    Ok(())
}
