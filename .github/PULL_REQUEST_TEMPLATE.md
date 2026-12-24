## Summary

<!-- Briefly describe what this PR changes and why. -->

## Compatibility & Architecture Checklist

- [ ] Preserves 100% `SPEC-v1` wire compatibility (`tests/v100_conformance_vectors_test.rs` passes without modifying frozen vectors).
- [ ] Preserves strict mechanism/policy separation and acyclic crate DAG (`hermes-net-guard` & `hermes-net-transport` remain leaf crates).
- [ ] Passes strict Clippy (`--all-targets -- -D warnings`) across default, `--features quic`, and `--features serde`.
- [ ] Passes strict Rustdoc (`RUSTDOCFLAGS="-D warnings -D missing-docs"`).
- [ ] Added or updated unit/integration tests covering the change.
