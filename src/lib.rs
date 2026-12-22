//! **Hermes-Net**: A lightweight, hot-pluggable semantic networking stack in Rust for
//! distributed multi-agent systems (MAS) and edge intelligence.
//!
//! This facade crate re-exports the three layered workspace crates in a strictly acyclic DAG:
//!
//! - [`guard`] (`hermes-net-guard`): Ed25519 node identities, X25519+HKDF forward-secret handshakes
//!   with authenticated [`guard::SemanticProfile`] KB/codebook negotiation, compile-time typestate
//!   ChaCha20-Poly1305 AEAD (`GuardedPacket<Plain>` -> `GuardedPacket<Encrypted>`), and 64-bit
//!   sliding-window replay defense.
//! - [`transport`] (`hermes-net-transport`): Async [`transport::Transport`] trait, Tokio
//!   [`transport::UdpTransport`] (with optional OS buffer sizing), composable
//!   [`transport::MultiPathTransport`] (automatic failover & selective `FLAG_CRITICAL_CONTROL`
//!   redundancy), zero-knowledge Ed25519 NAT-traversing [`transport::RelayServer`] /
//!   [`transport::RelayTransport`] (with reflexive public address discovery), lock-free
//!   multi-process `ShmTransport` *(Unix)*, `UnixDatagramTransport` *(Unix)*, cross-platform
//!   [`transport::LocalBus`] / [`transport::InProcessTransport`], optional RFC 9221 QUIC Datagram
//!   transport (`--features quic`), [`transport::LossyTransport`], and seeded
//!   [`transport::ChannelSimTransport`] (Gilbert-Elliott + ResiGLC 3-state Markov presets).
//! - [`core`] (`hermes-net-core`): Dynamic [`core::SemanticPacket`] binary envelope, LZ4 compression,
//!   `FP16`/`QINT8`/prefix-truncation codecs, pure-Rust GF(2⁸) Prefix UEP-FEC, AoIS freshness
//!   scheduling & semantic gating, queue-aware & multicast coverage-quantile Semantic ABR,
//!   erasure-aware [`core::DeliveryMeta`] (`recv_with_meta`), encrypted control-plane
//!   multiplexing ([`core::ControlFrame`]), automatic UDP NAT hole-punching & relay-to-direct P2P
//!   upgrades, zero-dependency OpenMetrics observability (`render_openmetrics`), Ed25519-signed
//!   LAN peer discovery ([`core::LanDiscovery`]), and the black-box multi-peer [`core::HermesPort`]
//!   runtime with subscription/alignment routing, peer liveness eviction, authenticated peer address
//!   roaming, event-driven [`core::PeerEvent`] streams, configurable fragment pacing, optional PFS
//!   [`core::KeyRotationPolicy`], and multi-level priority scheduling.
//!
//! # Quick Start
//!
//! ```rust,no_run
//! use std::time::Duration;
//! use bytes::Bytes;
//! use hermes_net::core::{HermesPort, DTYPE_FP32};
//!
//! # async fn demo() -> Result<(), Box<dyn std::error::Error>> {
//! let mut beta = HermesPort::bind_udp("127.0.0.1:0", 101, None).await?;
//! let alpha = HermesPort::bind_udp("127.0.0.1:0", 101, Some(beta.local_addr().to_string())).await?;
//!
//! alpha.wait_ready(Duration::from_secs(2)).await?;
//! beta.wait_ready(Duration::from_secs(2)).await?;
//!
//! // Send an AEAD-encrypted 1x128 FP32 latent vector
//! alpha.send_latent([1, 128, 0, 0], DTYPE_FP32, Bytes::from(vec![0u8; 512])).await?;
//! let received = beta.recv_timeout(Duration::from_secs(2)).await?;
//! assert_eq!(received.header.task_id, 101);
//! # Ok(())
//! # }
//! ```

#![warn(missing_docs)]

pub use hermes_net_core as core;
pub use hermes_net_guard as guard;
pub use hermes_net_transport as transport;
