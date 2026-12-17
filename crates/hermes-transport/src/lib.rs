//! Hardware-agnostic asynchronous transport abstraction, UDP/IPC drivers, and wireless channel
//! simulators for **Hermes-Net**.
//!
//! `hermes-net-transport` decouples the semantic networking runtime from concrete physical links:
//!
//! - [`traits::Transport`]: Minimal async datagram trait (`send_packet`, `recv_packet`, `local_addr`).
//! - [`udp::UdpTransport`]: High-performance Tokio async UDP driver reusing a single 64 KiB
//!   receive buffer, with optional OS `SO_RCVBUF` / `SO_SNDBUF` sizing via
//!   [`udp::UdpTransport::bind_with_buffers`].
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
pub use traits::Transport;
pub use udp::{LossyConfig, LossyTransport, UdpTransport, MAX_UDP_DATAGRAM_LEN};
#[cfg(unix)]
pub use unix::{strip_unix_prefix, UnixDatagramTransport, MAX_UNIX_DATAGRAM_LEN};
