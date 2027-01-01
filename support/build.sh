#!/bin/sh
# Builds src/support.wasm, which components include, and notes what it's from.
set -e
cd "$(dirname "$0")/.."

target=${CARGO_TARGET_DIR:-support/target}
# Rust stores source locations for panics in the data copied into each component.
sysroot=$("${RUSTC:-rustc}" --print sysroot)
commit=$("${RUSTC:-rustc}" -vV | sed -n "s/^commit-hash: //p")
registry=${CARGO_HOME:-"$HOME/.cargo"}/registry
sep=$(printf '\037')
flags=${CARGO_ENCODED_RUSTFLAGS:-$(printf '%s' "${RUSTFLAGS:-}" | tr ' ' '\037')}
CARGO_ENCODED_RUSTFLAGS="${flags:+$flags$sep}--remap-path-prefix=$sysroot/lib/rustlib/src/rust=/rustc/$commit$sep--remap-path-prefix=$registry=/cargo/registry" \
cargo build --release --locked --target wasm32-unknown-unknown \
    --manifest-path support/Cargo.toml --target-dir "$target"
cp "$target/wasm32-unknown-unknown/release/torva_support.wasm" src/support.wasm
shasum -a 256 support/build.sh support/Cargo.toml support/Cargo.lock support/src/*.rs \
    base/src/text.rs base/src/time.rs src/constants.rs src/decimal.rs src/format.rs \
    src/support.wasm > support/built.sha256
