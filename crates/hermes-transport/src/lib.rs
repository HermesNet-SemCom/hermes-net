//! Hardware-agnostic asynchronous transport abstraction and UDP drivers for **Hermes-Net**.
//!
//! `hermes-net-transport` decouples the semantic networking runtime from concrete physical links:
//!
//! - [`traits::Transport`]: Minimal async datagram trait (`send_packet`, `recv_packet`, `local_addr`).
//! - [`udp::UdpTransport`]: High-performance Tokio async UDP driver reusing a single 64 KiB
//!   receive buffer to eliminate per-datagram heap allocation overhead.
//! - [`udp::LossyTransport`]: Lightweight i.i.d. packet-loss and propagation-delay wrapper.
//! - [`channel_sim::ChannelSimTransport`]: Deterministic, seeded wireless channel simulator
//!   supporting 2-state Gilbert-Elliott, **ResiGLC** 3-state Markov burst presets
//!   (`EP1_WLAN`, `EP2_GSM`, `EP3_GSM`), token-bucket bandwidth shaping, and jitter.

#![warn(missing_docs)]

pub mod channel_sim;
pub mod error;
pub mod traits;
pub mod udp;

pub use channel_sim::{
    BandwidthMode, ChannelSimConfig, ChannelSimStats, ChannelSimStatsHandle, ChannelSimTransport,
    LossModel, DEFAULT_BUCKET_BURST_BYTES,
};
pub use error::{TransportError, TransportResult};
pub use traits::Transport;
pub use udp::{LossyConfig, LossyTransport, UdpTransport, MAX_UDP_DATAGRAM_LEN};
