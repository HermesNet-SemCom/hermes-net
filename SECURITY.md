# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `1.x` | Yes (LTS protocol-frozen `SPEC-v1`) |
| `0.x` | Security fixes only by upgrading to `1.x` |

## Security Architecture Summary

Hermes-Net enforces an AEAD-first zero-plaintext boundary across all transports:
- **Authentication & PFS**: Ed25519 identity signatures + ephemeral X25519 ECDH + HKDF-SHA256 (`zeroize` on key drop), rejecting non-contributory low-order curve points.
- **Confidentiality & Integrity**: Compile-time Typestate ChaCha20-Poly1305 AEAD (`GuardedPacket<Plain>` → `GuardedPacket<Encrypted>` / `SealedWireFrame`) covering all data, fragments, FEC parity shards, telemetry probes, and control-plane frames with 56-byte header AAD.
- **Anti-Replay & Anti-DoS**: Per-peer 64-bit sliding-window replay filter mutated strictly *after* Poly1305 verification, `16 MiB` post-AEAD decompression & fragment caps, `32 MiB` aggregate per-peer reassembly byte budget, and deterministic parser fuzzing (`12,000+` adversarial inputs).

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for suspected security vulnerabilities (cryptographic flaws, memory safety / OOM amplification, authentication bypass, or replay bugs).

Instead, report vulnerabilities privately via GitHub Security Advisories on `HermesNet-SemCom/hermes-net` with:
1. Affected crate(s) and version(s)
2. Minimal reproduction steps or wire bytes
3. Potential security impact

We aim to acknowledge reports within 72 hours and coordinate disclosure once a fix is released.
