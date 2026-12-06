//! Compiles and runs examples/host.tv, which calls the Rust functions below.
//!
//! cargo run --example host

use std::error::Error;
use std::thread;
use std::time::Duration;

use torva::{Value, VirtualMachine};

fn main() -> Result<(), Box<dyn Error>> {
    let program = torva::compile(include_str!("host.tv"))?;
    let vm = VirtualMachine::builder()
        // Runs on the worker thread that calls it.
        .function("log", |_, args| {
            if let [Value::Str(message)] = args {
                println!("[torva] {message}");
            }
            Ok(Value::Nil)
        })
        // Answers later from another thread, as an async runtime would.
        .function_async("fetch_price", |args, reply| {
            thread::spawn(move || {
                thread::sleep(Duration::from_millis(100));
                let price = match &args[..] {
                    [Value::Str(item)] if item.as_str() == "apple" => 0.5,
                    [Value::Str(item)] if item.as_str() == "bread" => 2.25,
                    _ => 1.0,
                };
                reply.send(Ok(Value::Float(price)));
            });
        })
        .build()?;
    // One VM runs any number of modules.
    let total = vm.run(
        &program,
        "total",
        vec![Value::from("apple"), Value::from("bread")],
    )?;
    println!("{}", total.wait()?);
    Ok(())
}
