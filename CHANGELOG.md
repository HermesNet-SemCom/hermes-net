# Changelog

All notable changes to **Hermes-Net** are documented in this file.  
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.1.1] — 2026-12-29

### Performance
- **Zero-Intermediate-Alloc Direct AEAD Sealing & Zero-Alloc In-Place Decryption (`hermes-net-guard`, `hermes-net-core`)**: Added `GuardedPacket::seal_aad_to_wire_with` (stack-packed 84-byte wire prefix + 14-byte payload prefix via `SemanticPayload::encoded_len` / `encode_into_unchecked`) and `GuardedPacket::decrypt_wire_bytes` (zero-allocation in-place ChaCha20-Poly1305 decryption via `Bytes::try_into_mut()` on uniquely owned receive buffers, with automatic shared-buffer fallback), eliminating intermediate payload copies on both transmit and steady-state receive hot paths.
- **Branchless GF(2⁸) Reed-Solomon 256×256 LUT (`hermes-net-core::fec`)**: Replaced dual `log`/`exp` table lookups and per-byte branches in `gf_mul_add_slice` with a cache-friendly 64 KiB direct multiplication lookup table (`dst[i] ^= row[src[i]]`), accelerating Prefix UEP-FEC encoding & erasure recovery.
- **Fast-Path Numeric UDP Send & Cached Peer Address Formatting (`hermes-net-transport::udp`)**: Bypassed Tokio's `ToSocketAddrs` adapter for numeric `SocketAddr` targets and cached the most recent peer's formatted `SocketAddr` string on `recv_packet()`.
- **Pre-Allocated Quantization Loops & Buffer-Reusing AoIS Gate (`hermes-net-core`)**: Replaced per-element `BytesMut::put_slice` calls with slice-zipped pre-allocated `Vec<u8>` loops in `quantize.rs`, and reused `SemanticGate::last_sent` in-place to eliminate steady-state allocations.
- **Expanded Criterion Benchmarks**: Added `fec_cauchy_rs_32kb` (`k=16, m=8`) and `quantize_4096_fp32` (`fp16` / `qint8`) benchmarks to `benches/latency_throughput.rs`.

### Fixed & Hardened
- **QINT8 Non-Finite Input & Scale Hardening**: Sanitized `NaN` / `±Inf` tensor inputs during `quantize_fp32_to_qint8` and rejected non-finite `scale` headers in `dequantize_qint8_to_fp32`.
- **Fragment Offset Spoofing Guard**: Enforced `frag_idx == 0 ⇔ frag_offset == 0` in `FragmentHeader::decode_chunk` so spoofed overlapping offset-0 fragments cannot corrupt `contiguous_prefix_bytes`.
- **Bounded `pending_dials` Cap**: Added `MAX_PENDING_DIALS = 1024` oldest-entry eviction in `PortDriver::start_dial_with_task` to keep memory strictly bounded even when `peer_timeout` is disabled.
- **O(1) Long-Idle Jump Guard for `ExogenousChannelTransport::MarkovV1`**: Capped synchronous slot catch-up at `250,000` slots with deterministic seeded jump-to-stationarity so long-idle processes never stall async worker threads.

---

## [1.1.0] — 2026-12-29

### Added
- **End-to-End Unified Monotonic Stage Attribution (`hermes-net-core::observability`)**: Added process-wide monotonic microsecond clock (`monotonic_now_us`, `monotonic_us_of`), send-side `SendStageRecord` + `SendStageHook` + bounded `RingSendStageRecorder` (`enqueue → fragment → wire_tx_start → wire_tx_end`), and receive-side `RecvStageTimestamps` embedded in `DeliveryMeta::stages` (`first_wire_rx → last_wire_rx → reassemble_done → deliver`) with exact `sequence_id` / `msg_id` correlation and zero steady-state overhead when unhooked.
- **Online Burst-Loss & Queueing-Delay Estimation (`hermes-net-core::telemetry`)**: Added reorder-tolerant `BurstLossEstimator` & `BurstLossSnapshot` estimating marginal loss $\hat{p}_{\text{loss}}$, conditional burst continuation $\hat{p}_{B \mid B}$, mean burst length $\hat{L}_{\text{burst}}$, and lag-1 autocorrelation $\hat{\rho}_1$, plus BBR-style 10 s windowed `min_rtt_ms` and `queueing_delay_ms = (srtt_ms - min_rtt_ms).max(0.0)` on `LinkMetrics` and Prometheus/OpenMetrics (`hermes_peer_min_rtt_ms`, `hermes_peer_queueing_delay_ms`, `hermes_peer_rx_mean_burst_len`, `hermes_peer_rx_burst_continuation_prob`).
- **Theory-Verified Deterministic Channel Library (`hermes-net-transport::channel_sim`)**: Unified `MarkovKernel` transition semantics across `ChannelSimTransport`, `ExogenousChannelTransport`, and built-in `LossModel::analytics()` / `LossModel::self_check()` (closed-form stationary loss & lag-1 autocorrelation verification); added collision-resistant `derive_channel_seed` and native exogenous time-indexed replay (`ExogenousChannelTransport` supporting `iid_packet_v2`, `iid_slot_v2`, and `markov_v1` with isolated jitter PRNG).
- **Pluggable Core Policy Traits (`hermes-net-core::policy`)**: Abstracted `FecPolicy`, `PacingPolicy`, and `RecoveryPolicy` traits (with zero-overhead defaults `StaticFecPolicy`, `BurstPacingPolicy`, `DefaultRecoveryPolicy`), bundled into `PortPolicies` and activated via `HermesPort::spawn_with_policies` and `HermesPort::bind_udp_with_policies`.
- **Python SDK (`hermes-py`) Parity**: Exposed `monotonic_now_us()`, `PyHermesPort(..., record_send_stages=N)` + `drain_send_stage_records()`, `delivery_meta["stages"]`, and burst/queueing fields in `link_metrics()` / `link_advice()`.
- **Documentation**: Added [`docs/v1.1.0-plan.md`](docs/v1.1.0-plan.md) and [`docs/ROADMAP.md`](docs/ROADMAP.md).

### Fixed
- **Hitless PFS Key Rotation & Codebook Evolution Grace Window**: Retained up to 2 preceding receive epochs (`KEY_ROTATION_GRACE_WINDOW = 5s`, each preserving its own `ReplayFilter`) during hot re-handshakes in `PortDriver`, eliminating spurious `packets_dropped_crypto` drops for legitimate in-flight packets during simultaneous multi-node re-keying while actively expiring old receive keys to preserve forward secrecy.

---

## [1.0.0] — 2026-12-23

### Added
- **Formal Frozen Wire Specification**: Added normative RFC-style [`docs/SPEC-v1.md`](docs/SPEC-v1.md) freezing `CURRENT_VERSION = 1` wire layouts, cryptographic transcripts, replay rules, fragmentation/FEC headers, telemetry, control-plane frames, LAN discovery beacons, zero-knowledge relay envelopes, and SHM ring IPC layouts with explicit `1.x` backward-compatibility guarantees.
- **Cross-Language Deterministic Conformance Vectors**: Added [`docs/conformance/v1_test_vectors.json`](docs/conformance/v1_test_vectors.json), Rust conformance verification suite [`tests/v100_conformance_vectors_test.rs`](tests/v100_conformance_vectors_test.rs), and Python cross-language verification script [`examples/python_v100_conformance_demo.py`](examples/python_v100_conformance_demo.py).
- **Optional `serde` Feature**: Added zero-default-cost `--features serde` across `hermes-net-guard`, `hermes-net-transport`, `hermes-net-core`, and `hermes-net` covering 24 public telemetry, policy, profile, and event DTOs (`SemanticProfile`, `AlignmentStatus`, `HermesPortStatsSnapshot`, `PeerInfo`, `PeerEvent`, `DeliveryMeta`, `LinkMetrics`, `LinkAdvice`, `RelayServerStats`, `MultiPathStats`, `ChannelSimStats`, etc.).
- **Rust Ecosystem Governance & CI Matrix**: Declared workspace MSRV `rust-version = "1.88"`, centralized `[workspace.lints]`, `[package.metadata.docs.rs]` (`all-features = true`), `deny.toml`, `rustfmt.toml`, `SECURITY.md`, `CONTRIBUTING.md`, `.github/dependabot.yml`, `.github/PULL_REQUEST_TEMPLATE.md`, and [`.github/workflows/ci.yml`](.github/workflows/ci.yml) testing Linux + macOS, default + `--all-features` (`quic` + `serde`), MSRV `1.88`, `cargo-deny`, `cargo-semver-checks`, strict Clippy/Rustdoc, `cargo package --list`, and `hermes-py`.
- **Hot-Path Allocation Optimization**: Introduced `SealedWireFrame` (`GuardedPacket::seal_aad_to_wire`), zero-header-alloc `GuardedPacket::decrypt_from_wire`, and broadcast-once fragmentation + GF(2⁸) RS parity computation, cutting Criterion UDP loopback RTT by **`-27.5%`** (`50.0 µs`, `+38.0%` throughput).
- **Release Documentation**: Added [`docs/v1.0.0-plan.md`](docs/v1.0.0-plan.md) and full `CHANGELOG.md`.

### Changed
- **SemVer 1.0 API Audit**: Marked `MultiPathPolicy` `#[non_exhaustive]` alongside all other extensible public enums and telemetry snapshots across `hermes-net-guard`, `hermes-net-transport`, `hermes-net-core`, and `hermes-net`.

---

## [0.9.0] — 2026-12-22

### Added
- **Deadline-Aware Pre-Encryption Eviction**: Added `SendOptions::deadline` (`with_deadline`, `with_ttl`), `OutboundScheduler` pre-encryption expiry pruning, `packets_dropped_expired` counter, and OpenMetrics `hermes_packets_dropped_total{reason="expired"}` (inspired by *CAPS-TDPC*, arXiv:2604.11849).
- **Progressive Prefix Delivery**: Added `DeliveryPolicy::ProgressivePrefix { min_prefix_ratio, step_ratio, assembly_timeout }` emitting monotonic intermediate `LatentTensor` snapshots before complete reassembly with zero wire change (inspired by *ProSemComVLM*, arXiv:2604.26508).
- **PyPI Wheel CI, GPU-Aware DLPack Staging & `hermes-cli`**: Added [`.github/workflows/pypi.yml`](.github/workflows/pypi.yml) (`maturin` Linux `manylinux` + macOS `arm64` `abi3-py39` wheels + `sdist`), `torch_bridge.py` (`stage_tensor_for_send`, `restore_tensor_to_device` supporting CPU/CUDA/MPS), and standalone `crates/hermes-cli` (`relay` with zero-dep HTTP `/metrics`, passive `discover`, and `bench`).
- **Pre-1.0 Adversarial Fuzzing & 16-Node Chaos Suite**: Added 12,000-iteration deterministic parser fuzz suite across all wire & SHM decoders and 16-node mixed mesh chaos benchmark (`tests/v090_deadline_progressive_fuzz_chaos_test.rs`, `examples/v090_chaos_mesh_bench.rs`).
- **Literature Notes**: Added deep-reading notes #21–#23 (*ProSemComVLM*, *CAPS-TDPC*, *GOSC Agentic Teams*).

### Fixed
- **Large-Tensor `send_seq` Replay-Window Ordering**: Fixed a concurrency race where encrypted control/telemetry frames could jump ahead of paced multi-fragment (>64 fragments) `WireBatch::Many` bursts and advance the peer's 64-bit `ReplayFilter` window past in-flight fragments.
- **Fragment / FEC Anti-OOM Hardening**: Enforced `16 MiB` `MAX_FRAGMENTED_PAYLOAD_LEN` and `32 MiB` aggregate per-peer `ReassemblyBuffer` memory budgets, plus exact single-count `fec_fragments_recovered` accounting under `ProgressivePrefix`.

---

## [0.8.0] — 2026-12-21

### Added
- **Automatic UDP NAT Hole-Punching & Relay-to-Direct P2P Upgrade**: Reflexive public `SocketAddr` echo in `RelayServer` `RegisterAck`, encrypted `ControlFrame::EndpointOffer` + `DirectProbe`, automatic relay→direct upgrade (`direct_upgrades_completed`), and relay fallback on direct blackhole (inspired by *LLM-MHPSC*, arXiv:2607.15297).
- **`MultiPathTransport`**: Composable multi-link transport with `ActiveStandby` / `RoundRobin` scheduling, automatic failover, and selective `FLAG_CRITICAL_CONTROL` duplication with zero-cost `ReplayFilter` deduplication (inspired by *DuoMind*, arXiv:2610.02161).
- **Zero-Dependency OpenMetrics Observability**: Added `HermesPort::render_openmetrics()` and `RelayServer::render_openmetrics()` (inspired by *Embodied SemCom Tutorial*, arXiv:2609.35936).
- **Optional RFC 9221 QUIC Datagram Transport**: Added feature-gated `--features quic` `QuicTransport` (`quinn` + `rustls-ring`).

---

## [0.7.0] — 2026-12-19

### Added
- **Zero-Knowledge Authenticated UDP Relay & Peer Address Roaming**: `RelayServer` + `RelayTransport` forwarding opaque AEAD frames strictly by Ed25519 `NodeId` + post-AEAD authenticated peer address migration (`PeerEvent::AddressMigrated`) (inspired by *Relay SemCom Security*, arXiv:2611.08155).
- **Queue-Aware & Multicast Coverage-Quantile ABR**: `QueueAwareAbrConfig`, continuous `congestion_score`, and `HermesPort::multicast_link_advice()` (inspired by *Queue-Aware SemCom*, arXiv:2605.05514).
- **Erasure-Aware Partial Delivery Metadata**: Zero-wire-cost `DeliveryMeta` & `ReceivedPacket` (`recv_with_meta()`) exposing prefix byte boundaries, FEC recoveries, and `missing_fragment_indices` (inspired by *LGSemCom*, arXiv:2609.06989).
- **Shared-Memory Lock-Free Ring IPC (`ShmTransport`)**: Unix `mmap` multi-process transport supporting multi-megabyte single datagrams with automatic `.shm` cleanup.

---

## [0.6.0] — 2026-12-17

### Added
- **Pure-Rust DLPack Zero-Copy & `SemanticAgentBus`**: Standard DLPack C ABI (`DlpackTensor`, `__dlpack__` / `__dlpack_device__`) in `hermes-py` + Python MARL/VLA `SemanticAgentBus` adapter (inspired by *ComVLA*, *ISC3*, *RQ-NAC*, *ESC*).
- **`Hermes-Bench` Evaluation Suite**: Side-by-side comparison of Hermes-Net vs. TCP-ARQ (HOL) vs. Raw UDP across ResiGLC burst presets (`examples/hermes_bench.rs`, inspired by *SPAT*).
- **Lifecycle Events, Fragment Pacing & Optional PFS Key Rotation**: `PeerEvent` broadcast stream, `FragmentPacingConfig`, `UdpTransport::bind_with_buffers`, and `KeyRotationPolicy` (inspired by *DA-AoM*).
- **Local IPC Transports**: `UnixDatagramTransport` (`#[cfg(unix)]`) and cross-platform `LocalBus` / `InProcessTransport`.

---

## [0.5.0] – [0.5.2] — 2026-12-14

### Added
- **Encrypted Control-Plane Multiplexing (`FLAG_CONTROL_PLANE`)**: `ControlFrame` (`SubscriptionSync`, `PeerHeartbeat`, `OpaqueControl`), dedicated control receiver, and split data/control byte accounting.
- **Subscription- & Alignment-Aware Broadcast Routing**: `RoutingPolicy::SubscriptionAware`, `skip_misaligned_broadcast`, multi-level `SendOptions::priority`, runtime `set_fec_config` / `set_routing_policy`, and lock-free `queue_backlog()`.
- **Peer Liveness & Asymmetric Re-Handshake Hardening (`v0.5.1`–`v0.5.2`)**: Automatic `peer_timeout` eviction + derived heartbeats, anti-entropy `SubscriptionSync` convergence retries, `handshake_task_id` preservation on asymmetric multi-task hot re-handshakes, `pending_dials` exponential backoff, and initial `crates.io` publication (`hermes-net-guard`, `hermes-net-transport`, `hermes-net-core`, `hermes-net`).

---

## [0.4.0] — 2026-12-13

### Added
- **Authenticated Knowledge-Base / Codebook Alignment**: 42-byte `SemanticProfile` in v2 handshakes (`147 B`), `AlignmentStatus` / `AlignmentPolicy` enforcement gates, and hot forward-secret `update_semantic_profile()` re-handshake (inspired by *MetaCom* & *Semantic Channel Theory*).
- **Reproducible Wireless Channel Simulator (`ChannelSimTransport`)**: Seeded memoryless, 2-state Gilbert-Elliott, and exact ResiGLC 3-state Markov presets (`EP1_WLAN`, `EP2_GSM`, `EP3_GSM`) with token-bucket shaping and jitter.
- **Signed LAN Peer Discovery (`LanDiscovery`)**: Zero-dependency Ed25519-signed UDP multicast/unicast peer discovery (`239.255.72.78:48480`).

---

## [0.3.0] — 2026-12-09

### Added
- **AoIS Semantic Gating & Freshness-First Scheduling**: `SemanticGate` (cosine drift + Lyapunov virtual-queue budget) and `OutboundQueuePolicy::FreshnessLatestPerTask` pre-encryption staleness overwriting (inspired by *AoIS*, arXiv:2508.12248).
- **Pure-Rust GF(2⁸) Prefix UEP-FEC**: Systematic Cauchy Reed-Solomon parity protection over leading fragments (`FLAG_FEC_PARITY`) with zero-RTT recovery and model-agnostic ISFR prefix truncation (`DTYPE_FP32_PREFIX`, `DTYPE_FP16_PREFIX`).
- **Encrypted Cross-Layer Telemetry & Semantic ABR**: `FLAG_TELEMETRY` probes/echoes driving `LinkMetrics`, `LinkAdvice`, and Python `auto_adapt=True` (inspired by *GoAgentNet*).

---

## [0.2.0] — 2026-12-07

### Added
- **Multi-Peer Session Table & Task-Domain Pub/Sub**: Upgraded `HermesPort` to `HashMap<NodeId, PeerSession>` with concurrent multi-task Pub/Sub, targeted unicast, and full-duplex `PortDriver` + dedicated wire writer task.
- **Semantic Fragmentation, ISFR Prefix-Partial Delivery, LZ4 & Quantization**: `FragmentHeader`, `DeliveryPolicy::PrefixPartial`, post-AEAD `16 MiB`-capped LZ4 compression (`FLAG_COMPRESSED`), and `FP16` / `QINT8` online quantization.

---

## [0.1.0] — 2026-12-06

### Added
- Initial Hermes-Net minimum viable runtime: Ed25519 `NodeIdentity`, X25519 + HKDF-SHA256 `HandshakeSession`, compile-time Typestate `GuardedPacket<Plain>` → `GuardedPacket<Encrypted>` ChaCha20-Poly1305 AEAD, 64-bit sliding-window `ReplayFilter`, 56-byte big-endian `PacketHeader`, `SemanticPayload`, async `UdpTransport`, `HermesPort`, and PyO3 `hermes-py` bindings.
