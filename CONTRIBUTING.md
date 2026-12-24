# Contributing to Hermes-Net

Thank you for contributing to **Hermes-Net**!

## Core Architectural Principles

1. **Preserve `SPEC-v1` Wire Compatibility**: Any change touching wire formats in `hermes-net-guard`, `hermes-net-transport`, or `hermes-net-core` must preserve 100% compatibility with [`docs/SPEC-v1.md`](docs/SPEC-v1.md) and pass [`tests/v100_conformance_vectors_test.rs`](tests/v100_conformance_vectors_test.rs).
2. **Strict Mechanism / Policy Separation**: Keep scenario-specific AI/MARL heuristics in user space (`hermes-py` adapters or external crates), while keeping core crates lean, deterministic, and dependency-minimal.
3. **Acyclic Crate DAG**: `hermes-net-guard` and `hermes-net-transport` must remain independent leaf crates with zero mutual dependencies.
4. **Zero-Plaintext Typestate Invariant**: All data, fragment, FEC parity, telemetry, and control frames must cross the AEAD Typestate boundary before transport emission.

## Local Verification Checklist

Before opening a pull request, run:

```bash
# 1. Strict Clippy across default, QUIC, and Python bindings
cargo clippy --workspace --exclude hermes-py --all-targets -- -D warnings
cargo clippy --workspace --exclude hermes-py --features hermes-net-transport/quic --all-targets -- -D warnings
cargo clippy -p hermes-py --features extension-module -- -D warnings

# 2. Strict Rustdoc (0 warnings, 0 missing docs)
RUSTDOCFLAGS="-D warnings -D missing-docs" cargo doc --workspace --exclude hermes-py --no-deps
RUSTDOCFLAGS="-D warnings -D missing-docs" cargo doc -p hermes-net-transport --features quic --no-deps

# 3. Full Rust + QUIC + Conformance test suites
cargo test --workspace --exclude hermes-py
cargo test --workspace --exclude hermes-py --features hermes-net-transport/quic

# 4. Audit crates.io packaging hygiene
for pkg in hermes-net-guard hermes-net-transport hermes-net-core hermes-net; do
  cargo package --list --allow-dirty -p "$pkg"
done
```
