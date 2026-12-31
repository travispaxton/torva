#!/bin/sh
# Builds src/support.wasm, which components include, and notes what it's from.
set -e
cd "$(dirname "$0")/.."

target=${CARGO_TARGET_DIR:-support/target}
cargo build --release --locked --target wasm32-unknown-unknown \
    --manifest-path support/Cargo.toml --target-dir "$target"
cp "$target/wasm32-unknown-unknown/release/torva_support.wasm" src/support.wasm
shasum -a 256 support/Cargo.toml support/Cargo.lock support/src/*.rs \
    src/constants.rs src/decimal.rs src/format.rs src/text.rs src/time.rs \
    src/support.wasm > support/built.sha256
