//! Hardware-agnostic asynchronous transport abstraction, UDP/IPC/SHM drivers, zero-knowledge NAT
//! relay, and wireless channel simulators for **Hermes-Net**.
//!
//! `hermes-net-transport` decouples the semantic networking runtime from concrete physical links:
//!
//! - [`traits::Transport`]: Minimal async datagram trait (`send_packet`, `recv_packet`, `local_addr`).
//! - [`udp::UdpTransport`]: High-performance Tokio async UDP driver reusing a single 64 KiB
//!   receive buffer, with optional OS `SO_RCVBUF` / `SO_SNDBUF` sizing via
//!   [`udp::UdpTransport::bind_with_buffers`].
//! - [`relay::RelayServer`] & [`relay::RelayTransport`]: Zero-knowledge Ed25519-authenticated
//!   NAT-traversing UDP relay forwarding opaque AEAD frames strictly by `NodeId` with direct P2P
//!   bypass support.
//! - [`shm::ShmTransport`] *(Unix targets)*: Multi-process lock-free `MAP_SHARED` memory-mapped
//!   ring buffer supporting multi-megabyte single datagrams with zero kernel socket copies.
//! - [`unix::UnixDatagramTransport`] *(Unix targets)*: Low-latency co-located host IPC driver
//!   backed by `AF_UNIX` `SOCK_DGRAM` with automatic RAII socket-file cleanup.
//! - [`inproc::LocalBus`] / [`inproc::InProcessTransport`]: Cross-platform zero-syscall in-memory
//!   datagram hub for single-process MARL simulations and deterministic benchmarks.
//! - [`udp::LossyTransport`]: Lightweight i.i.d. packet-loss and propagation-delay wrapper.
//! - [`channel_sim::ChannelSimTransport`]: Deterministic, seeded wireless channel simulator
//!   supporting 2-state Gilbert-Elliott, **ResiGLC** 3-state Markov burst presets
//!   (`EP1_WLAN`, `EP2_GSM`, `EP3_GSM`), token-bucket bandwidth shaping, and jitter.

#![warn(missing_docs)]

pub mod channel_sim;
pub mod error;
pub mod inproc;
pub mod relay;
#[cfg(unix)]
pub mod shm;
pub mod traits;
pub mod udp;
#[cfg(unix)]
pub mod unix;

pub use channel_sim::{
    BandwidthMode, ChannelSimConfig, ChannelSimStats, ChannelSimStatsHandle, ChannelSimTransport,
    LossModel, DEFAULT_BUCKET_BURST_BYTES,
};
pub use error::{TransportError, TransportResult};
pub use inproc::{InProcessTransport, LocalBus, DEFAULT_INPROC_CHANNEL_CAPACITY};
pub use relay::{
    format_relay_addr, parse_relay_addr, RelayServer, RelayServerConfig, RelayServerStats,
    RelayTransport, RelayTransportConfig, MAX_RELAY_PAYLOAD_LEN, RELAY_ENVELOPE_HEADER_LEN,
    RELAY_MAGIC, RELAY_VERSION,
};
#[cfg(unix)]
pub use shm::{
    strip_shm_prefix, ShmTransport, DEFAULT_SHM_RING_CAPACITY, MIN_SHM_RING_CAPACITY,
};
pub use traits::Transport;
pub use udp::{LossyConfig, LossyTransport, UdpTransport, MAX_UDP_DATAGRAM_LEN};
#[cfg(unix)]
pub use unix::{strip_unix_prefix, UnixDatagramTransport, MAX_UNIX_DATAGRAM_LEN};
