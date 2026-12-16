//! Cargo runs this file's test by itself, as the load of others would delay it.

use std::time::Duration;

use torva::{Limits, Runtime};

#[test]
fn timeouts_are_on_time() {
    let runtime = Runtime::new(Limits {
        timeout: Duration::from_secs(1),
        ..Limits::default()
    })
    .unwrap();
    let source = "def spin() -> None:\n    while True:\n        pass\n";
    let program = runtime.load(source).unwrap();
    // a busy machine can delay one
    let on_time = (0..5).any(|_| {
        let start = std::time::Instant::now();
        runtime.call(&program, "spin", &[]).unwrap_err();
        let took = start.elapsed();
        assert!(took >= Duration::from_millis(980), "{took:?}");
        took < Duration::from_millis(1100)
    });
    assert!(on_time);
}
