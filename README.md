# Hermes-Net (`v1.1.1`)

[![Crates.io](https://img.shields.io/crates/v/hermes-net.svg)](https://crates.io/crates/hermes-net)
[![docs.rs](https://docs.rs/hermes-net/badge.svg)](https://docs.rs/hermes-net)
[![Crates.io Downloads](https://img.shields.io/crates/d/hermes-net.svg)](https://crates.io/crates/hermes-net)
[![PyPI](https://img.shields.io/pypi/v/hermes-net.svg)](https://pypi.org/project/hermes-net/)
[![Python Versions](https://img.shields.io/pypi/pyversions/hermes-net.svg)](https://pypi.org/project/hermes-net/)
[![CI](https://github.com/HermesNet-SemCom/hermes-net/actions/workflows/ci.yml/badge.svg)](https://github.com/HermesNet-SemCom/hermes-net/actions/workflows/ci.yml)
[![Publish CI](https://github.com/HermesNet-SemCom/hermes-net/actions/workflows/publish.yml/badge.svg)](https://github.com/HermesNet-SemCom/hermes-net/actions/workflows/publish.yml)
[![PyPI CI](https://github.com/HermesNet-SemCom/hermes-net/actions/workflows/pypi.yml/badge.svg)](https://github.com/HermesNet-SemCom/hermes-net/actions/workflows/pypi.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/crates/l/hermes-net.svg)](LICENSE-MIT)

> **A lightweight, hot-pluggable semantic networking stack in Rust for distributed multi-agent systems (MAS) and edge intelligence.**

Hermes-Net provides a high-performance, cryptographically authenticated, replay-resistant semantic transmission control runtime for exchanging high-dimensional latent tensors and discrete semantic tokens across lossy, untrusted public networks, with zero-friction Python bindings for MARL and AI research workflows.

---

## Core Design Principles

1. **Dynamic Envelope over Deep Generics** — All payloads travel inside a uniform binary `SemanticPacket` (`LatentTensor`, `DiscreteTokens`, `RawBytes`) with compact big-endian headers, optional LZ4 compression, online `FP16`/`INT8` quantization, model-agnostic ISFR prefix truncation, and zero-copy `Bytes::slice` decoding—keeping neural encoders cleanly decoupled in user space.
2. **High-Cohesion Black-Box Encapsulation & Mechanism/Policy Separation** — Multi-peer session handshakes, authenticated KB/codebook alignment & hot re-handshake, optional automatic PFS key rotation, authenticated peer address roaming (`PeerEvent::AddressMigrated`) with automatic UDP NAT hole-punching & relay-to-direct P2P upgrades (`EndpointOffer` + `DirectProbe`), event-driven `PeerEvent` lifecycle streams, encrypted control-plane multiplexing (`FLAG_CONTROL_PLANE`), peer liveness/eviction, subscription- & alignment-aware routing, multi-level priority & deadline/TTL pre-encryption scheduling (`SendOptions::with_ttl`), configurable large-tensor fragment pacing, runtime policy hooks, zero-dependency OpenMetrics / Prometheus observability (`render_openmetrics()`), AEAD encryption, replay defense, MTU fragmentation, GF(2⁸) Prefix UEP-FEC, `DeliveryPolicy::ProgressivePrefix` monotonic incremental prefix delivery, erasure-aware `DeliveryMeta`, AoIS scheduling, queue-aware & multicast coverage-quantile Semantic ABR, signed LAN peer discovery, standalone `hermes-cli` (`relay` + HTTP `/metrics`, `discover`, `bench`), and a full 6-tier transport matrix (`LocalBus` / `ShmTransport` / `UnixDatagramTransport` / `UdpTransport` / zero-knowledge `RelayTransport` / composable `MultiPathTransport` + optional `--features quic` RFC 9221 QUIC Datagram transport) are encapsulated cleanly around `HermesPort`—without embedding scenario-specific optimization heuristics in core crates.
3. **Serious Cryptography + Typestate Enforcement** — Zero plaintext data or control bypasses:
   - **Ed25519** mutual node identity authentication (`NodeIdentity`) covering handshakes, `SemanticProfile` alignment metadata, and LAN discovery beacons
   - **X25519 ECDH + HKDF-SHA256** ephemeral key exchange for Perfect Forward Secrecy (`HandshakeSession`) with backward-compatible v1 (`105 B`) / v2 (`147 B`) domain separation
   - **ChaCha20-Poly1305 AEAD** with compile-time Typestate (`GuardedPacket<Plain>` → `GuardedPacket<Encrypted>`) covering all data, fragments, FEC parity shards (`FLAG_FEC_PARITY`), link telemetry (`FLAG_TELEMETRY`), and control-plane multiplexing frames (`FLAG_CONTROL_PLANE`)
   - **Per-Peer 64-bit Sliding-Window Bitmap + Clock-Drift Filter** (`ReplayFilter`) silently dropping tampered and replayed frames
4. **Zero-Friction Python Bindings, Automated PyPI Wheels & GPU-Aware DLPack Staging** — Compiled via **PyO3 + Maturin (`abi3-py39`, automated Linux `manylinux` + macOS `arm64` wheels + `sdist` via `.github/workflows/pypi.yml`)** on a shared process-wide Tokio runtime with pure-Rust standard **DLPack C ABI** (`__dlpack__` / `__dlpack_device__`, `DlpackTensor`) zero-copy tensor import/export across CPU `torch.Tensor`, `numpy.ndarray`, and `jax.Array` (zero C++/PyTorch compile dependency), plus `torch_bridge.py` (`stage_tensor_for_send` / `restore_tensor_to_device` for CPU/CUDA/MPS) and a lightweight Python `SemanticAgentBus` MARL/VLA adapter, releasing the Python GIL on network I/O.

---

## Research Ideas Incorporated

Hermes-Net bridges frontier semantic communication research into clean, low-overhead systems primitives while staying strictly faithful to a lightweight digital overlay architecture:

| Research Paper | Adopted Idea | Hermes-Net Implementation |
| :--- | :--- | :--- |
| **ProSemComVLM** — *Progressive Semantic Communication for Vision-Language Models* (*IEEE GLOBECOM 2026*; [arXiv:2604.26508](https://arxiv.org/abs/2604.26508), [note](docs/papers/21-progressive-vlm-2604.26508.md)) | Progressive prefix-ordered latent refinement ($O(K)$ vs. $O(K^2)$) cuts edge-cloud VLM transmission latency by `75%` at `< 5%` consistency loss by letting receivers consume intact leading feature chunks incrementally. | `DeliveryPolicy::ProgressivePrefix { min_prefix_ratio, step_ratio, assembly_timeout }` in [fragment.rs](crates/hermes-core/src/fragment.rs) & Python `progressive_step_ratio` emitting monotonic intermediate `LatentTensor` snapshots before full reassembly with zero wire change. |
| **CAPS-TDPC** — *Channel-Aware Preemptive Semantic Communication* ([arXiv:2604.11849](https://arxiv.org/abs/2604.11849), [note](docs/papers/22-preemptive-semcom-2604.11849.md)) | Refusing to wait on stale slow rounds and preempting expired transmissions cuts median semantic latency by `72%` (`-74.4%` mean). | Deadline-aware pre-encryption outbound eviction (`SendOptions::with_ttl` / `with_deadline`, `OutboundScheduler::pop_ready_at` / `purge_expired`) in [scheduler.rs](crates/hermes-core/src/port/scheduler.rs) & [driver.rs](crates/hermes-core/src/port/driver.rs) + OpenMetrics `hermes_packets_dropped_total{reason="expired"}`. |
| **GOSC Agentic Teams** — Rezazadeh, Chergui, Liu & Debbah, *Goal-Oriented Semantic Communications for Agentic Teams* ([arXiv:2609.39477](https://arxiv.org/abs/2609.39477), [note](docs/papers/23-gosc-agentic-2609.39477.md)) | Training-free closed-loop value/deadline co-design across heterogeneous planner and LLM agent teams saves `1.2–16.6×` channel uses without retraining neural codecs. | Validates Hermes-Net's orthogonal coarse-priority + TTL + AoIS + progressive prefix control plane; stress-tested in 16-node mixed mesh chaos suite [v090_deadline_progressive_fuzz_chaos_test.rs](tests/v090_deadline_progressive_fuzz_chaos_test.rs) & [v090_chaos_mesh_bench.rs](examples/v090_chaos_mesh_bench.rs). |
| **LLM-MHPSC** — Xie, Park, Wu, Zhang et al., *Large Language Model-Enhanced Multi-hop Parallel Image Semantic Communication* (*IEEE ICC* / arXiv, Jul 2026; [arXiv:2607.15297](https://arxiv.org/abs/2607.15297), [note](docs/papers/18-llm-mhpsc-2607.15297.md)) | Multi-hop forwarding compounds distortion/loss while selective dual-link activation (`2.41/20` hops) captures `+1.86 dB` PSNR at `-31.7%` extra CBR. | Automatic UDP NAT hole-punching & relay-to-direct P2P upgrade (`EndpointOffer` + `DirectProbe` collapsing relay hops into direct P2P) in [port/driver.rs](crates/hermes-core/src/port/driver.rs) + selective dual-link `MultiPathTransport` in [multipath.rs](crates/hermes-transport/src/multipath.rs). |
| **DuoMind** — Zhou, Zhang et al., *DuoMind: Enabling Distributed Multi-Robot Coordination with Semantic Communication* ([arXiv:2610.02161](https://arxiv.org/abs/2610.02161), [note](docs/papers/19-duomind-2610.02161.md)) | Distributed VLM-orchestrator + VLA-executor multi-robot teams (`39×` gain on *Cook Pot*) rely on low-rate, safety-critical coordination messages (`Intention`/`Subgoals`/`Belief`) whose loss causes collisions. | `MultiPathTransport` `duplicate_critical_control` in [multipath.rs](crates/hermes-transport/src/multipath.rs) duplicating `FLAG_CRITICAL_CONTROL` frames across parallel links with zero-cost receiver `ReplayFilter` deduplication. |
| **ESC Tutorial** — Huang, Lin, Han et al., *Embodied Semantic Communication for Collective Autonomous Agents* ([arXiv:2609.35936](https://arxiv.org/abs/2609.35936), [note](docs/papers/20-embodied-semcom-2609.35936.md)) | Identifies online-measurable, calibratable semantic reliability (Section VI-A) and closed-loop heterogeneous link handoff as primary embodied deployment bottlenecks. | Zero-dependency Prometheus / OpenMetrics 1.0 renderer (`render_openmetrics()`) in [observability.rs](crates/hermes-core/src/observability.rs) & [relay.rs](crates/hermes-transport/src/relay.rs) exporting live per-peer RTT, jitter, loss, congestion score, ABR tier, KB alignment, FEC & upgrade counters. |
| **Relay SemCom Security** — Sagduyu, Erpek & Yener, *AI-Native Task-Oriented Semantic Communications over a Relay: Benefits and Vulnerabilities* ([arXiv:2611.08155](https://arxiv.org/abs/2611.08155), [note](docs/papers/15-relay-semcom-2611.08155.md); companion [arXiv:2606.31973](https://arxiv.org/abs/2606.31973)) | Untrusted semantic relays operating on plaintext latents expose semantic privacy leakage and `-89.4%` Byzantine accuracy collapse, motivating zero-knowledge ciphertext-only relaying. | Zero-knowledge Ed25519-registered `RelayServer` & `RelayTransport` in [relay.rs](crates/hermes-transport/src/relay.rs) (forwarding opaque ChaCha20-Poly1305 frames strictly by `NodeId` with direct P2P bypass) + post-AEAD authenticated peer address roaming in [port/driver.rs](crates/hermes-core/src/port/driver.rs). |
| **Queue-Aware SemCom** — Sagduyu & Erpek, *When Semantic Communication Meets Queueing: Cross-Layer Latency and Task Fidelity Optimization* ([arXiv:2605.05514](https://arxiv.org/abs/2605.05514), [note](docs/papers/16-queue-semcom-2605.05514.md)) | Latent size linearly inflates service time and queueing delay while task accuracy saturates; Lyapunov drift-plus-penalty queue-aware rate control expands the stable load region. | `QueueAwareAbrConfig`, continuous `congestion_score`, `compute_link_advice_with_config`, and kernel-level `compute_multicast_link_advice` in [telemetry.rs](crates/hermes-core/src/telemetry.rs) & `HermesPort::multicast_link_advice()`. |
| **LGSemCom** — Bo, Tao et al., *Lightweight Generative Image Semantic Communication over Packet Erasure Channels* ([arXiv:2609.06989](https://arxiv.org/abs/2609.06989), [note](docs/papers/17-lgsemcom-2609.06989.md)) | Erasure-Aware Weighting ($M = 1 + \omega E$) outperforms FEC baselines under 32.3% burst loss when the transport exposes exact receiver-detected missing-packet masks. | Zero-wire-cost `DeliveryMeta` & `ReceivedPacket` (`recv_with_meta()`, Python `recv_packet()["delivery_meta"]`) in [fragment.rs](crates/hermes-core/src/fragment.rs) & [port/mod.rs](crates/hermes-core/src/port/mod.rs) exposing exact prefix byte boundaries, FEC recoveries, and `missing_fragment_indices`. |
| **SPAT** — *A Semantic Port-Aware Adaptive-Rate Transmission Protocol for Semantic Communication* ([arXiv:2605.00897](https://arxiv.org/abs/2605.00897), [note](docs/papers/09-spat-2605.00897.md)) | Transport-level benchmark methodology comparing SemCom against HOL-blocking reliable ARQ/TCP and unprotected UDP on end-to-end `p50`/`p95`/`p99` tail latency and semantic reconstruction fidelity. | Reproducible `Hermes-Bench` evaluation suite in [examples/hermes_bench.rs](examples/hermes_bench.rs) comparing Hermes-Net vs. TCP-ARQ (HOL) vs. Raw UDP across ResiGLC wireless burst presets with Markdown & JSON reporting. |
| **ComVLA** — *Communication-Aware Split Inference for VLA Models in 6G-Connected Robotics* (*IEEE GLOBECOM*, 2026; [arXiv:2609.07838](https://arxiv.org/abs/2609.07838), [note](docs/papers/10-comvla-2609.07838.md)) | Embodied robotics split inference (`68–272 KB/step` at 20 Hz, INT8/FP16 quantization halving/quartering payload with minimal task loss) demands zero-copy tensor handoff and unthrottled large-tensor bursts. | Pure-Rust DLPack zero-copy bridge (`DlpackTensor`) in [dlpack.rs](crates/hermes-py/src/dlpack.rs), configurable `FragmentPacingConfig` in [port/mod.rs](crates/hermes-core/src/port/mod.rs), `UdpTransport::bind_with_buffers` in [udp.rs](crates/hermes-transport/src/udp.rs), and channel-budget ABR in [bus.py](crates/hermes-py/python/hermes_net/bus.py). |
| **ISC3** — Li, Chang et al., *Integrated Sensing, Computing, Communication, and Control for Time-Sequence-Based Semantic Communications* ([arXiv:2505.03127](https://arxiv.org/abs/2505.03127), [note](docs/papers/11-isc3-2505.03127.md)) | Time-sequence semantic gating (up to `-85%` duty cycle) paired with receiver-side state continuity / prediction during silence over standard IP/WLAN stacks without custom PHY radios. | Python `SemanticAgentBus` adapter in [bus.py](crates/hermes-py/python/hermes_net/bus.py) combining `PySemanticGate` duty-cycle telemetry with per-peer non-blocking state cache and optional user `predictor(prev_state, silence_ms)` hooks. |
| **RQ-NAC** — Luo, Liu et al., *Adaptive Semantic Communication with Residual Quantization for Resilient Vehicular Networks* ([arXiv:2610.10886](https://arxiv.org/abs/2610.10886), [note](docs/papers/12-rq-nac-2610.10886.md)) | Decoupling offline semantic representation from online channel-aware bitrate adaptation plus coverage-quantile multicast bottleneck selection ($\gamma_\eta = \mathrm{Quantile}_{1-\eta}$). | Validates Hermes-Net's decoupled overlay ABR architecture; informs `coverage_quantile` multicast tier selection in [bus.py](crates/hermes-py/python/hermes_net/bus.py) and codebook version pinning via `SemanticProfile`. |
| **DA-AoM** — Wang, Xu et al., *Drift-Aware Adaptive Semantic Codec Update Strategy for Dynamic Semantic Communications* ([arXiv:2611.23722](https://arxiv.org/abs/2611.23722), [note](docs/papers/13-da-aom-2611.23722.md)) | Continuous distribution drift requires stability-bounded paced codec updates rather than frozen models or update storms. | Event-driven `PeerEvent::ProfileUpdated` / `Rehandshaken` notifications and non-disruptive hot re-handshake + optional `KeyRotationPolicy` in [port/driver.rs](crates/hermes-core/src/port/driver.rs). |
| **ESC** — Yu, Wu et al., *Implicit-Reasoning-Enabled Elastic Semantic Communications for AI-Agent Networks* ([arXiv:2611.20399](https://arxiv.org/abs/2611.20399), [note](docs/papers/14-esc-agent-2611.20399.md)) | Elastic AI-agent vertical/horizontal capability orchestration and cross-node intermediate latent-state continuation (`-62.7%` transfer overhead) require interoperable, zero-copy device–edge interfaces. | Zero-copy `DlpackTensor` intermediate state handoff ([dlpack.rs](crates/hermes-py/src/dlpack.rs)), `PeerEvent` capability/lifecycle notifications, and co-located host IPC via `UnixDatagramTransport` ([unix.rs](crates/hermes-transport/src/unix.rs)) & `LocalBus` ([inproc.rs](crates/hermes-transport/src/inproc.rs)). |
| **MetaCom** — *MetaCom: Online Evolving Codebook Semantic Communication for V2X* (*IEEE Comm. Letters*, Nov 2026; [arXiv:2611.15359](https://arxiv.org/abs/2611.15359), [note](docs/papers/06-metacom-2611.15359.md)) | Online EMA + Reptile evolution of discrete semantic codebooks $\mathcal{C}^{(t)}$ requires synchronized codebook versions across collaborating peers without dropping ongoing sessions. | Ed25519-authenticated 42-byte `SemanticProfile` (`kb_hash`, `codebook_version`, `ontology_id`, `feature_dim`) in [handshake.rs](crates/hermes-guard/src/handshake.rs) + hot forward-secret `update_semantic_profile()` re-handshake in [port/driver.rs](crates/hermes-core/src/port/driver.rs). |
| **Semantic Channel Theory** — *Semantic Channel Theory: Algebraic Fidelity and Broadcast Bottlenecks* ([arXiv:2604.16471](https://arxiv.org/abs/2604.16471), [note](docs/papers/08-semantic-channel-theory-2604.16471.md)) | **Broadcast Semantic Bottleneck Theorem (Prop. 5.9)**: vocabulary/KB mismatch imposes an irreducible fidelity ceiling $F_{\mathrm{Cn}} < 1$ even over noiseless channels, unfixable by FEC. | Handshake-time `AlignmentStatus` (`Aligned`, `VersionDrift`, `OntologyMismatch`, `LegacyUnadvertised`) and enforceable `AlignmentPolicy` gates (`WarnAndAllow`, `OntologyMatchOnly`, `StrictMatch`) in [handshake.rs](crates/hermes-guard/src/handshake.rs) & [port/driver.rs](crates/hermes-core/src/port/driver.rs). |
| **ResiGLC** — Yao, Dai et al., *Loss-Resilient Semantic Communication over Packet-Loss Networks at Extreme-Low Bandwidth* (*IEEE TMC*, Aug 2026; [arXiv:2608.19590](https://arxiv.org/abs/2608.19590), [note](docs/papers/07-resiglc-2608.19590.md)) | Memoryless i.i.d. packet drops hide FEC cliff failures under correlated wireless bursts; rigorous evaluation requires standardized **3-state Markov** burst channels (`EP1_WLAN`, `EP2_GSM`, `EP3_GSM`). | Seeded `ChannelSimTransport` in [channel_sim.rs](crates/hermes-transport/src/channel_sim.rs) implementing exact ResiGLC Table I 3-state Markov presets, 2-state Gilbert-Elliott, token-bucket bandwidth shaping, and propagation jitter + [v040_burst_channel_ablation.rs](examples/v040_burst_channel_ablation.rs). |
| **ISFR + SI-UEP** — Zhan et al., *Toward Robust Semantic Communications: Proactive Importance-Ordered Restructuring for Enhanced Unequal Error Protection* ([arXiv:2604.00595](https://arxiv.org/abs/2604.00595), [note](docs/papers/03-isfr-uep-2604.00595.md)) | Prefix-ordered neural representations (e.g., trained with Nested Dropout) concentrate >80% of semantic utility into leading channels, enabling resilient transmission, packet-level UEP, and monotonic truncation without per-packet task feedback. | Pure-Rust GF(2⁸) Cauchy RS Prefix UEP-FEC in [fec.rs](crates/hermes-core/src/fec.rs) + zero-RTT prefix recovery & `DeliveryPolicy::PrefixPartial` in [fragment.rs](crates/hermes-core/src/fragment.rs) + `DTYPE_FP32_PREFIX`/`DTYPE_FP16_PREFIX` truncation in [quantize.rs](crates/hermes-core/src/quantize.rs). |
| **AoIS** — *Age of Semantic Information-Aware Wireless Transmission for Remote Monitoring Systems* (*IEEE Trans. Wireless Commun.*, 2025; [arXiv:2508.12248](https://arxiv.org/abs/2508.12248), [note](docs/papers/04-aois-2508.12248.md)) | Freshness-first state scheduling, exponential age-weighted cosine-drift gating ($\Delta_{\mathrm{AoIS}} = e^{b\Delta t}(1-\mathrm{Sim})$), and lightweight Lyapunov virtual-queue bandwidth budgeting cut redundant traffic >50% at identical semantic freshness. | `SemanticGate` / `PySemanticGate` + `OutboundQueuePolicy::FreshnessLatestPerTask` in [aois.rs](crates/hermes-core/src/aois.rs) & [port/driver.rs](crates/hermes-core/src/port/driver.rs) (pre-encryption staleness overwriting preserving critical control frames and contiguous RX sequences). |
| **GoAgentNet** — Chen et al., *Goal-Oriented Multi-Agent Semantic Networking: Unifying Intents, Semantics, and Intelligence* ([arXiv:2512.01035](https://arxiv.org/abs/2512.01035), [note](docs/papers/01-goagentnet-2512.01035.md)) | Decoupling task-domain semantic routing from opaque pipes and closing the cross-layer telemetry loop (`Network -> Semantic Encoder` representation-tier switching). | Multi-peer session mesh + multi-task Pub/Sub in [port/mod.rs](crates/hermes-core/src/port/mod.rs) + encrypted `FLAG_TELEMETRY` RTT/loss estimation & Semantic ABR (`LinkMetrics`, `LinkAdvice`, `auto_adapt=True`) in [telemetry.rs](crates/hermes-core/src/telemetry.rs). |
| **Secure SemCom Survey** — Meng, Zhang et al., *A Survey of Secure Semantic Communications* (*JNCA*, 2025; [arXiv:2501.00842](https://arxiv.org/abs/2501.00842), [note](docs/papers/05-secure-semcom-survey-2501.00842.md)) | Placing semantic compression *above* authenticated encryption and digital transport *below* it avoids the analog avalanche conflict while defeating eavesdropping, injection, and forged control downgrade attacks. | Strict AEAD-first security boundary in [hermes-guard](crates/hermes-guard/src/cipher.rs), [packet.rs](crates/hermes-core/src/packet.rs), [discovery.rs](crates/hermes-core/src/discovery.rs), and [port/driver.rs](crates/hermes-core/src/port/driver.rs): all data, fragments, FEC parity shards, telemetry probes, and LAN beacons undergo cryptographic authentication before state mutation or `16 MiB`-capped decompression. |

---

## Workspace Architecture

```text
hermes-net/
├── Cargo.toml                  # Workspace manifest & facade crate (`hermes-net` v1.1.1; MSRV 1.88; `[workspace.lints]`; optional `quic` & `serde`)
├── CHANGELOG.md                # Full Keep-a-Changelog release history (v0.1.0 – v1.1.1)
├── CONTRIBUTING.md             # Contributor architecture & local verification checklist
├── SECURITY.md                 # Security policy, threat-model summary & vulnerability disclosure
├── deny.toml                   # `cargo-deny` supply-chain, license & RustSec advisory policy
├── rustfmt.toml                # Canonical Rust formatting configuration
├── crates/
│   ├── hermes-guard/           # Ed25519 identity, X25519+HKDF handshake, SemanticProfile alignment, AEAD, ReplayFilter
│   ├── hermes-transport/       # `Transport`, `UdpTransport`, `MultiPathTransport`, `RelayServer`/`RelayTransport`, `ShmTransport`, `UnixDatagramTransport`, `LocalBus`, optional `QuicTransport`, `ChannelSimTransport` & `ExogenousChannelTransport` (Markov self-check + exogenous time-indexed replay)
│   ├── hermes-core/            # `packet`, `control` (`EndpointOffer`/`DirectProbe`), `observability` (OpenMetrics + monotonic stage timestamps & `SendStageHook`), `policy` (pluggable `FecPolicy`/`PacingPolicy`/`RecoveryPolicy`), `quantize`, `fec`, `fragment` (`ProgressivePrefix`), `aois`, `telemetry` (`BurstLossEstimator` + `min_rtt` queueing delay), `discovery`, `port`
│   ├── hermes-py/              # PyO3 + pure-Rust DLPack C ABI (`DlpackTensor`, `PyHermesPort`, `PyRelayServer`, `PyPeerEventStream`, stage recorders) + `SemanticAgentBus` + `torch_bridge.py` (CPU/CUDA/MPS)
│   └── hermes-cli/             # Standalone operations CLI (`relay` + zero-dep HTTP `/metrics`, `discover`, `bench`)
├── examples/
│   ├── hermes_bench.rs                     # v0.6.0 Hermes-Bench: Hermes-Net vs. TCP-ARQ (HOL) vs. Raw UDP across EP1/EP2/EP3
│   ├── rust_p2p.rs                         # Pure-Rust two-node encrypted P2P tensor echo
│   ├── v030_semantic_control_bench.rs      # 15% loss ablation: Baseline FIFO vs. Hermes v0.3.0
│   ├── v040_burst_channel_ablation.rs      # ResiGLC 3-state Markov (EP1/EP2/EP3) burst-loss ablation
│   ├── v090_chaos_mesh_bench.rs            # v0.9.0 Progressive Prefix + Deadline TTL + 16-node mixed mesh chaos benchmark
│   ├── python_marl_demo.py                 # Two-process Python MARL latent tensor exchange & latency check
│   ├── python_mesh_v020_demo.py            # 3-agent mesh, 128KB fragmentation, LZ4 & FP16/INT8 Python demo
│   ├── python_semantic_abr_demo.py         # v0.3.0 AoIS SemanticGate, prefix truncation & Semantic ABR Python demo
│   ├── python_v040_kb_alignment_demo.py    # v0.4.0 KB alignment, hot codebook evolution & signed LAN discovery demo
│   ├── python_v050_control_plane_demo.py   # v0.5.0 control plane, subscription/alignment routing & runtime hooks demo
│   ├── python_v060_dlpack_bus_demo.py      # v0.6.0 DLPack zero-copy, SemanticAgentBus, PeerEvent stream & Unix IPC demo
│   ├── python_v070_relay_shm_erasure_demo.py        # v0.7.0 Zero-Knowledge Relay, 1 MiB SHM ring IPC, Multicast ABR & DeliveryMeta demo
│   ├── python_v080_direct_upgrade_openmetrics_demo.py # v0.8.0 Auto NAT Hole-Punching Relay->Direct P2P Upgrade & OpenMetrics demo
│   ├── python_v090_deadline_progressive_demo.py     # v0.9.0 Deadline TTL, Progressive Prefix & CPU/CUDA/MPS GPU DLPack bridge demo
│   └── python_v100_conformance_demo.py              # v1.0.0 Cross-language SPEC-v1 golden vector conformance check
├── tests/
│   ├── crypto_pipeline_test.rs                      # End-to-end AEAD, tamper, and 1,000-packet replay stress tests
│   ├── integration_loopback_test.rs                 # Live UDP loopback, MITM injection, hot-reconnect & lossy WAN tests
│   ├── v020_mesh_and_semantic_test.rs               # Multi-peer mesh, task Pub/Sub, 128KB frag, concurrency & ISFR partial delivery
│   ├── v030_semantic_control_test.rs                # Prefix UEP-FEC recovery, AoIS freshness queue, encrypted telemetry & forgery tests
│   ├── v040_alignment_channel_discovery_test.rs     # KB alignment gates, hot re-handshake, ResiGLC bursts & signed LAN discovery
│   ├── v050_control_plane_routing_test.rs           # Control-plane multiplexing, liveness eviction, subscription/alignment routing & priority
│   ├── v060_ecosystem_events_ipc_test.rs            # PeerEvent lifecycle stream, PFS key rotation, 256KB pacing, Unix IPC & LocalBus
│   ├── v070_relay_roaming_abr_erasure_shm_test.rs   # Zero-knowledge relay, roaming + spoof defense, queue/multicast ABR, erasure meta & 1.5 MiB SHM
│   ├── v080_hole_punch_multipath_openmetrics_test.rs # Auto NAT hole-punching, MultiPath failover/critical redundancy, OpenMetrics & QUIC
│   ├── v090_deadline_progressive_fuzz_chaos_test.rs  # Deadline TTL pruning, ProgressivePrefix, 12k adversarial parser fuzz & 16-node chaos mesh
│   ├── v100_conformance_vectors_test.rs              # Frozen SPEC-v1 byte-exact golden test vectors & SemVer 1.0 API surface check
│   └── v110_observability_channel_policy_test.rs     # Monotonic stage attribution, burst/queueing telemetry, Markov self-check, policies & v1.1.1 hardening regressions
├── benches/
│   └── latency_throughput.rs   # Criterion benchmarks: 1x128 FP32 crypto, UDP loopback RTT, GF(2⁸) RS FEC & FP16/QINT8 quantization
├── docs/
│   ├── SPEC-v1.md              # Frozen normative RFC-style Wire Protocol v1 specification (1.x compatibility guarantee)
│   ├── ROADMAP.md              # Post-v1.0.0 technical roadmap & literature tracking workflow
│   ├── conformance/
│   │   └── v1_test_vectors.json # Deterministic cross-language golden wire & crypto test vectors
│   ├── v0.1.0-plan.md … v1.1.0-plan.md # Milestone baseline plans (v0.1.0 – v1.1.0)
│   └── papers/                 # Frontier semantic communication paper reading notes (01–23)
├── LICENSE-MIT
└── LICENSE-APACHE
```

Dependency DAG is strictly acyclic (`crates.io` packages: `hermes-net-guard`, `hermes-net-transport`, `hermes-net-core`, and facade `hermes-net`):

```text
hermes-net-guard ──┐
                   ├──▶ hermes-net-core ──▶ hermes-net / hermes-py
hermes-net-transport ┘
```

---

## Wire Protocol Layout (Big-Endian)

Every encrypted data frame follows a compact byte-aligned layout where the entire 56-byte plaintext header is bound as AEAD Additional Authenticated Data (AAD):

| Byte Offset | Field | Type | Size | Description |
| :--- | :--- | :--- | :--- | :--- |
| `0..2` | `magic` | `u16` | 2 B | Fixed `0x484E` (ASCII `"HN"`) |
| `2..3` | `version` | `u8` | 1 B | Protocol version (`1`) |
| `3..4` | `flags` | `u8` | 1 B | Bit 0: LZ4 compressed, Bit 1: critical control, Bit 2: handshake, Bit 3: fragmented, Bit 4: FEC parity, Bit 5: link telemetry, Bit 6: control plane |
| `4..8` | `task_id` | `u32` | 4 B | Semantic task domain identifier |
| `8..16` | `sequence_id` | `u64` | 8 B | Per-peer monotonic sequence number (AEAD nonce source + replay defense) |
| `16..24` | `timestamp_ms` | `u64` | 8 B | Sender UNIX timestamp in ms (clock-drift filtering) |
| `24..56` | `source_node` | `[u8; 32]` | 32 B | Sender Ed25519 public key (Node ID) |
| `56..68` | `nonce` | `[u8; 12]` | 12 B | ChaCha20-Poly1305 nonce derived from `sequence_id` |
| `68..84` | `tag` | `[u8; 16]` | 16 B | Poly1305 authentication tag over Header (AAD) + Ciphertext |
| `84..N` | `ciphertext` | `[u8]` | Var | Encrypted `SemanticPayload`, 16B `FragmentHeader` + chunk, 16B `FecParityHeader` + RS shard, 24B `TelemetryFrame`, or `ControlFrame` |

---

## Quick Start

### 0. Install from crates.io (Rust) & PyPI (Python)

**Rust (`crates.io`)**:

```bash
cargo add hermes-net
```

Or add directly to your `Cargo.toml`:

```toml
[dependencies]
hermes-net = "1.1.1"
# Optional features: RFC 9221 QUIC Datagram transport and/or Serde DTO serialization:
# hermes-net = { version = "1.1.1", features = ["quic", "serde"] }
```

**Python (`PyPI`, prebuilt `abi3-py39` wheels for Linux `x86_64`/`aarch64` & macOS `arm64`)**:

```bash
pip install hermes-net
```

### 1. Rust Core: Build, Test & Run Examples

Requirements: Rust 2021 Edition toolchain (`rustc >= 1.88.0`, MSRV enforced in CI).

```bash
# Static check & strict Clippy lint gate
cargo check --workspace --exclude hermes-py --all-targets
cargo clippy --workspace --exclude hermes-py --all-targets -- -D warnings

# Run all 141 default unit, integration, conformance, mesh, concurrency, FEC, AoIS, telemetry, KB alignment, control-plane, events, IPC, relay, NAT upgrade, multipath, OpenMetrics, deadline TTL, progressive prefix, 12k fuzz, 16-node chaos, observability & policy suites (145 with --features quic,serde)
cargo test --workspace --exclude hermes-py --features quic,serde

# Run standalone operations CLI (relay + HTTP /metrics, LAN discovery, loopback bench)
cargo run -p hermes-cli -- bench --frames 200 --bytes 4096
cargo run -p hermes-cli -- relay --listen 0.0.0.0:9000 --metrics 127.0.0.1:9100

# Run v0.9.0 Progressive Prefix + Deadline TTL + 16-node mixed mesh chaos benchmark
cargo run --release --example v090_chaos_mesh_bench

# Run the pure-Rust two-node encrypted UDP echo example
cargo run --release --example rust_p2p

# Run the v0.3.0 15% packet-loss semantic control ablation benchmark
cargo run --release --example v030_semantic_control_bench

# Run the v0.4.0 ResiGLC 3-state Markov wireless burst-channel ablation
cargo run --release --example v040_burst_channel_ablation

# Run v0.6.0 Hermes-Bench (Hermes-Net vs. TCP-ARQ HOL vs. Raw UDP across EP1/EP2/EP3)
cargo run --release --example hermes_bench -- --frames 40 --interval-ms 50 --delay-ms 2 --presets ep1,ep2,ep3
```

#### Rust Multi-Peer & Quantization Example

```rust
use std::time::Duration;
use bytes::Bytes;
use hermes_net::core::{
    quantize_fp32_to_fp16, DeliveryPolicy, HermesPort, HermesPortConfig, SendOptions, DTYPE_FP16,
};
use hermes_net::transport::UdpTransport;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut worker_a = HermesPort::bind_udp("127.0.0.1:0", 101, None).await?;
    let mut worker_b = HermesPort::bind_udp("127.0.0.1:0", 101, None).await?;

    let coordinator = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await?,
        HermesPortConfig::new(101)
            .with_peer_addrs([worker_a.local_addr(), worker_b.local_addr()])
            .with_delivery_policy(DeliveryPolicy::PrefixPartial {
                min_prefix_ratio: 0.5,
                assembly_timeout: Duration::from_millis(50),
            }),
    )?;

    coordinator.wait_peers(2, Duration::from_secs(2)).await?;

    // Broadcast FP16-quantized latent vector (2x bandwidth reduction, AEAD encrypted per peer)
    let fp16_bytes = quantize_fp32_to_fp16(&vec![0u8; 128 * 4])?;
    coordinator
        .send_latent_with_options(
            [1, 128, 0, 0],
            DTYPE_FP16,
            fp16_bytes,
            SendOptions { compress: true, ..Default::default() },
        )
        .await?;

    let _pkt_a = worker_a.recv().await;
    let _pkt_b = worker_b.recv().await;
    Ok(())
}
```

### 2. Python Bindings (`hermes_net`): Install, Build & Run MARL / Mesh Demos

Requirements: Python 3.9+, `numpy` (prebuilt wheels via PyPI require **no** Rust toolchain; building from source requires `maturin` and Rust >= 1.88).

```bash
# Option A (Recommended): Install prebuilt abi3-py39 wheel directly from PyPI
pip install hermes-net

# Option B (Contributors / From source): Build locally with maturin
python3 -m venv .venv
source .venv/bin/activate
pip install maturin numpy
maturin develop --release --manifest-path crates/hermes-py/Cargo.toml

# Run 2-process MARL latency verification (200 rounds of 1x128 FP32)
python examples/python_marl_demo.py --role both --rounds 200

# Run v0.2.0 3-agent mesh + 128KB fragmentation + LZ4 + FP16/INT8 demo
python examples/python_mesh_v020_demo.py

# Run v0.3.0 AoIS SemanticGate + Prefix Truncation + Semantic ABR demo
python examples/python_semantic_abr_demo.py

# Run v0.4.0 KB Alignment + Hot Codebook Evolution + Signed LAN Discovery demo
python examples/python_v040_kb_alignment_demo.py

# Run v0.5.0 Encrypted Control Plane + Subscription/Alignment Routing + Runtime Hooks demo
python examples/python_v050_control_plane_demo.py

# Run v0.6.0 DLPack Zero-Copy + SemanticAgentBus + PeerEvent Stream + Unix IPC demo
python examples/python_v060_dlpack_bus_demo.py

# Run v0.7.0 Zero-Knowledge Relay + 1 MiB SHM Ring IPC + Multicast ABR + Erasure Metadata demo
python examples/python_v070_relay_shm_erasure_demo.py

# Run v0.8.0 Auto NAT Hole-Punching Relay->Direct P2P Upgrade & OpenMetrics Observability demo
python examples/python_v080_direct_upgrade_openmetrics_demo.py

# Run v0.9.0 Deadline TTL + Progressive Prefix + CPU/CUDA/MPS GPU DLPack bridge demo
python examples/python_v090_deadline_progressive_demo.py

# Run v1.0.0 SPEC-v1 cross-language golden conformance vector check
python examples/python_v100_conformance_demo.py
```

#### Python API Example (`v0.4.0`)

```python
import numpy as np
from hermes_net import PyHermesPort, PySemanticGate, compute_kb_hash

# Authenticate codebook/KB version during handshake + enforce alignment policy
kb_v1 = compute_kb_hash(b"metacom-codebook-epoch-1")
port = PyHermesPort(
    node_name="coordinator",
    task_id=101,
    listen_addr="0.0.0.0:8001",
    kb_hash=kb_v1,
    codebook_version=1,
    ontology_id=7001,
    feature_dim=128,
    alignment_policy="strict",   # "warn" | "ontology" | "strict"
    partial_delivery_ratio=0.5,  # ISFR prefix partial delivery on lossy links
    freshness_queue=True,        # AoIS latest-wins overwriting for stale state updates
    fec_prefix_ratio=0.5,        # Pure-Rust GF(2^8) RS protection on leading 50% fragments
    fec_parity_ratio=0.5,        # 50% parity redundancy on the protected prefix
)

# Zero-config Ed25519-signed LAN peer discovery (UDP multicast 239.255.72.78:48480)
discovery = port.start_lan_discovery()
port.wait_peers(1, timeout_ms=5000)

# Hot codebook evolution triggers authenticated forward-secret re-handshake across peers
kb_v2 = compute_kb_hash(b"metacom-codebook-epoch-2")
port.update_semantic_profile(kb_hash=kb_v2, codebook_version=2, ontology_id=7001, feature_dim=128)

# AoIS event-triggered gate suppressing redundant updates under a Lyapunov bandwidth budget
gate = PySemanticGate(budget_bytes_per_sec=64_000.0, min_aois_threshold=0.05)

latent = np.random.randn(1, 128).astype(np.float32)
if gate.evaluate(latent)["should_send"]:
    # Auto-adapt quantization & prefix truncation from real-time encrypted link_advice()
    port.send_tensor(latent, auto_adapt=True, compress=True)

# Receive automatically FEC-recovered, reassembled, expanded & dequantized float32 NumPy array
received = port.recv_tensor(timeout_ms=5000)
discovery.stop()
```

---

## Performance Benchmarks

Measured on Apple Silicon (`arm64` macOS, `rustc 1.98.1`, `--release`):

```bash
cargo bench --bench latency_throughput
```

| Benchmark | Metric | Notes |
| :--- | :--- | :--- |
| `semantic_crypto_1x128_fp32/seal_to_wire` (`512 B`) | **`1.50 µs`** (`325.1 MiB/s`) | Zero-intermediate-alloc `GuardedPacket::seal_aad_to_wire_with` + stack-packed 84B/14B headers |
| `semantic_crypto_1x128_fp32/seal_and_open_from_wire` (`512 B`) | **`3.02 µs`** (`161.6 MiB/s`) | Zero-alloc in-place `GuardedPacket::decrypt_wire_bytes` + 64-bit replay check |
| `udp_loopback_e2e_1x128_fp32/encrypted_udp_echo_rtt` (`512 B`) | **`55.5 µs`** (`0.056 ms`, `17.60 MiB/s`) | Rust Criterion live encrypted UDP echo RTT (includes `v1.1.0` monotonic stage attribution & burst-loss telemetry) |
| `fec_cauchy_rs_32kb/rs_encode_k16_m8_2kb` (`32 KiB`, `k=16, m=8`) | **`91.4 µs`** (`342.0 MiB/s`) | Pure-Rust branchless GF(2⁸) 256×256 LUT Cauchy Reed-Solomon parity encoding |
| `quantize_4096_fp32/fp16_roundtrip` (`16 KiB` FP32) | **`2.87 µs`** (`5.32 GiB/s`) | Pre-allocated slice-chunked FP32 ↔ FP16 roundtrip |
| `quantize_4096_fp32/qint8_roundtrip` (`16 KiB` FP32) | **`13.49 µs`** (`1.13 GiB/s`) | Pre-allocated FP32 ↔ QINT8 symmetric quantization roundtrip (with non-finite input/scale guard) |
| `examples/v030_semantic_control_bench.rs` (`8 KiB` ISFR latent, **15% UDP loss**) | **Baseline: `54.2%` delivered (`24/24` sent)**<br>**Hermes v0.3.0: `100.0%` delivered (`6/24` sent)** | `75%` traffic reduction via AoIS `SemanticGate`, `4` zero-RTT FEC recoveries, `mean_cos = 0.9982` |
| `examples/hermes_bench.rs` (`8 KiB` ISFR latent, 20 Hz, **ResiGLC EP1/EP2/EP3**, `seed=42`) | **`EP1_WLAN`**: TCP-ARQ `p99=230.2 ms` (`AoIS=0.0351`) vs. **Hermes FP32+UEP `p99=47.6 ms` (`AoIS=0.0014`, `Cos=0.9987`)**<br>**`EP3_GSM`**: TCP-ARQ `p99=2583.0 ms` (`12.5%` deliv., `AoIS=1.4032`) vs. **Hermes FP32+UEP `p99=47.6 ms` (`62.5%` deliv., `AoIS=0.0096`, `Cos=0.9918`)** | **54× lower p99 tail latency** & **146× better AoIS** vs. HOL-blocking TCP-ARQ on harsh cellular bursts; `AoIS+FP16+UEP` cuts wire rate **-80%** (`31.3 KB/s`, `30%` duty cycle) |
| `examples/v040_burst_channel_ablation.rs` (`4096-dim`, **ResiGLC 3-State Markov**, `seed=2026`) | **`EP2 (GSM ~8%)`**: Baseline `20.0%` → **Hermes `100.0%`**<br>**`EP1 (WLAN ~14%)`**: Baseline `13.3%` → **Hermes `100.0%`**<br>**`EP3 (GSM ~32%)`**: Baseline `6.7%` → **Hermes `86.7%`** | **13× delivery gain** on harsh cellular bursts via `FP16` + Prefix UEP-FEC + `PrefixPartial` (`12–18` zero-RTT FEC recoveries) |
| `examples/python_marl_demo.py` (2 independent Python processes, 200 rounds) | **Median RTT `0.108 ms`** (~`0.054 ms` one-way) | Shared process-wide Tokio runtime; bit-exact verified (`< 1.5 ms` target by >13×) |
| `examples/python_mesh_v020_demo.py` (`128 KB` `1×128×256 FP32` over encrypted UDP) | **`~1.5–1.7 ms`** end-to-end | ~110 MTU-safe AEAD fragments, bit-exact |
| Online `FP16` / `INT8` quantization (`(1, 128)` FP32) | **`FP16 max_err = 0.00094`** (2× smaller)<br>**`INT8 max_err = 0.01233`** (~4× smaller) | Auto-dequantized back to `float32` on receive |

---

## Security & Verification Summary

- **Compile-time Typestate**: Verified via `compile_fail` doctest in `hermes-guard` that `GuardedPacket<Plain>` cannot be passed to encrypted transmit boundaries—enforced uniformly across data, fragments, FEC parity shards, and telemetry probes.
- **Full-Duplex Concurrency**: `PortDriver` decouples inbound UDP polling from outbound transmission via a dedicated writer task with a high-priority control lane (handshakes + telemetry) and a bounded `WireBatch` data lane, while `hermes-py` shares a single process-wide Tokio runtime (`OnceLock`).
- **Key Hygiene & Nonce Safety**: Raw 256-bit `SessionKeys` are wiped via `zeroize` on `Drop`; per-peer `send_seq` enforces checked monotonic increment (never wrapping nonces), and AoIS staleness overwriting executes *prior* to sequence allocation.
- **Tamper, Replay, Forgery, Relay & Misalignment Defense**: 100% of random single-byte bit-flips and forged `FLAG_TELEMETRY` / `FLAG_FEC_PARITY` / `FLAG_CONTROL_PLANE` / `DiscoveryBeacon` / relay `Register` / spoofed address-roaming injections are silently dropped without poisoning `ReplayFilter`, `LinkMetrics`, peer addresses, peer subscriptions, or discovery tables; `AlignmentPolicy` blocks KB/ontology mismatches at handshake time; LZ4 decompression enforces a `16 MiB` ceiling strictly post-AEAD; `v1.1.1` additionally enforces QINT8 non-finite input/scale sanitization, `(frag_idx == 0) == (frag_offset == 0)` fragment offset validation, bounded `pending_dials` (`MAX_PENDING_DIALS = 1024`), and O(1) long-idle catch-up clamping for `ExogenousChannelTransport::MarkovV1`.
- **Test, Doc, Conformance & Packaging Coverage**: **141 / 141** default Rust workspace tests & doctests passing (**145 / 145** with `--features quic,serde`, including **25 frozen `SPEC-v1` byte-exact golden conformance vectors**, **12,000** deterministic adversarial parser fuzz iterations across wire & SHM decoders, anti-OOM `16 MiB` fragment/`32 MiB` aggregate reassembly budget enforcement, Markov stationary/autocorrelation mathematical self-checks, and a **16-node** mixed mesh chaos test, plus end-to-end Python DLPack / CPU-CUDA-MPS `torch_bridge` / `SemanticAgentBus` / Unix IPC / Zero-Knowledge Relay / Auto NAT Direct Upgrade / OpenMetrics / Deadline TTL / Progressive Prefix / 1 MiB SHM Ring / `SPEC-v1` cross-language conformance verification), MSRV `1.88`, centralized `[workspace.lints]`, `deny.toml` + `cargo-semver-checks` CI, zero Clippy warnings (default + `quic` + `serde` + `hermes-py`), zero missing rustdocs (`RUSTDOCFLAGS="-D warnings -D missing-docs"`), and audited `cargo package --list` + signed PyPI wheels (with Full Provenance) across all publishable packages.

---

## Documentation & Research Notes

- **Frozen Wire Specification, Roadmap & Changelog**: [docs/SPEC-v1.md](docs/SPEC-v1.md) | [docs/ROADMAP.md](docs/ROADMAP.md) | [docs/conformance/v1_test_vectors.json](docs/conformance/v1_test_vectors.json) | [CHANGELOG.md](CHANGELOG.md)
- **Release Plans & Baselines**: [docs/v0.1.0-plan.md](docs/v0.1.0-plan.md) | [docs/v0.2.0-plan.md](docs/v0.2.0-plan.md) | [docs/v0.3.0-plan.md](docs/v0.3.0-plan.md) | [docs/v0.4.0-plan.md](docs/v0.4.0-plan.md) | [docs/v0.5.0-plan.md](docs/v0.5.0-plan.md) | [docs/v0.6.0-plan.md](docs/v0.6.0-plan.md) | [docs/v0.7.0-plan.md](docs/v0.7.0-plan.md) | [docs/v0.8.0-plan.md](docs/v0.8.0-plan.md) | [docs/v0.9.0-plan.md](docs/v0.9.0-plan.md) | [docs/v1.0.0-plan.md](docs/v1.0.0-plan.md) | [docs/v1.1.0-plan.md](docs/v1.1.0-plan.md)
- **Semantic Communication Literature Notes**: [docs/papers/README.md](docs/papers/README.md) — paper-by-paper engineering reading notes (01–23) covering *GoAgentNet*, *DeKAP*, *ISFR*, *AoIS*, *JNCA 2025 Security Survey*, *MetaCom*, *ResiGLC*, *Semantic Channel Theory*, *SPAT*, *ComVLA*, *ISC3*, *RQ-NAC*, *DA-AoM*, *ESC*, *Relay SemCom Security*, *Queue-Aware SemCom*, *LGSemCom*, *LLM-MHPSC*, *DuoMind*, *Embodied SemCom (ESC) Tutorial*, *ProSemComVLM*, *CAPS-TDPC*, and *GOSC Agentic Teams*.

---

## License

Dual-licensed under either of the following, at your option:

- **MIT License** ([LICENSE-MIT](LICENSE-MIT))
- **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE))

This dual-licensing model follows the standard Rust ecosystem convention, combining Apache-2.0's explicit patent grant with MIT's permissive compatibility.
