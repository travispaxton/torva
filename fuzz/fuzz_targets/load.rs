//! Arbitrary bytes, as either module format: loading must fail cleanly or
//! give a module that survives a round trip through both formats.

#![no_main]

use libfuzzer_sys::fuzz_target;
use torva::Module;

fuzz_target!(|data: &[u8]| {
    let loaded = Module::from_bytes(data)
        .ok()
        .or_else(|| Module::from_text(std::str::from_utf8(data).ok()?).ok());
    let Some(module) = loaded else {
        return;
    };
    let binary = module.to_bytes();
    let again = Module::from_bytes(&binary).expect("a module's binary form loads");
    assert_eq!(again.to_bytes(), binary);
    Module::from_text(&module.to_text()).expect("a module's text form loads");
});
