//! Encrypted control-plane multiplexing codec (`FLAG_CONTROL_PLANE`, wire bit 6).
//!
//! Every [`ControlFrame`] is encrypted inside [`hermes_net_guard::GuardedPacket<Encrypted>`]
//! (ChaCha20-Poly1305 AEAD + 64-bit sliding-window [`hermes_net_guard::ReplayFilter`]) and
//! transmitted over `PortDriver`'s high-priority control writer lane:
//!
//! - [`ControlFrame::SubscriptionSync`] (`0x01`): Advertises the sender's subscribed semantic
//!   `task_id` list (capped at [`MAX_SUBSCRIBED_TASKS`]) for subscription-aware routing.
//! - [`ControlFrame::PeerHeartbeat`] (`0x02`): Lightweight authenticated liveness keepalive.
//! - [`ControlFrame::OpaqueControl`] (`0x03`): Authenticated, channel-multiplexed application
//!   control payload (capped at [`MAX_OPAQUE_CONTROL_PAYLOAD`]) delivered via
//!   [`crate::HermesPort::recv_control`] without imposing scenario-specific policies in core.

use bytes::{BufMut, Bytes, BytesMut};

use crate::error::{HermesError, HermesResult};

/// Maximum number of `task_id` entries allowed in a single [`ControlFrame::SubscriptionSync`]
/// (`1 + 2 + 256 * 4 = 1027` bytes, safely within a single Ethernet/UDP MTU).
pub const MAX_SUBSCRIBED_TASKS: usize = 256;

/// Maximum opaque control payload size in bytes (`1 + 2 + 2 + 1152 = 1157` bytes, single-MTU safe).
pub const MAX_OPAQUE_CONTROL_PAYLOAD: usize = 1152;

/// Maximum number of direct candidate addresses advertised in a single [`ControlFrame::EndpointOffer`].
pub const MAX_ENDPOINT_CANDIDATES: usize = 8;

/// Maximum UTF-8 byte length of a single candidate address string in [`ControlFrame::EndpointOffer`].
pub const MAX_ENDPOINT_CANDIDATE_LEN: usize = 96;

/// Wire subtype discriminant for encrypted [`ControlFrame`] messages.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ControlSubType {
    /// Subscribed semantic task-ID synchronization (`0x01`).
    SubscriptionSync = 0x01,
    /// Authenticated peer liveness keepalive (`0x02`).
    PeerHeartbeat = 0x02,
    /// Authenticated opaque application control channel (`0x03`).
    OpaqueControl = 0x03,
    /// Direct-routable endpoint candidate advertisement for UDP NAT hole-punching (`0x04`).
    EndpointOffer = 0x04,
    /// Direct P2P reachability probe / acknowledgement (`0x05`).
    DirectProbe = 0x05,
}

impl ControlSubType {
    /// Parses a wire subtype byte into [`ControlSubType`].
    pub fn from_u8(val: u8) -> HermesResult<Self> {
        match val {
            0x01 => Ok(Self::SubscriptionSync),
            0x02 => Ok(Self::PeerHeartbeat),
            0x03 => Ok(Self::OpaqueControl),
            0x04 => Ok(Self::EndpointOffer),
            0x05 => Ok(Self::DirectProbe),
            other => Err(HermesError::MalformedPacket(format!(
                "unknown control frame subtype: 0x{other:02X}"
            ))),
        }
    }
}

/// Compact big-endian control-plane frame transmitted under `FLAG_CONTROL_PLANE`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ControlFrame {
    /// Synchronizes the sender's active subscribed `task_id` set (`0x01`).
    SubscriptionSync {
        /// Deduplicated list of subscribed semantic task IDs (at most [`MAX_SUBSCRIBED_TASKS`]).
        task_ids: Vec<u32>,
    },
    /// Lightweight authenticated keepalive refreshing peer liveness (`0x02`).
    PeerHeartbeat {
        /// Sender UNIX timestamp in milliseconds when the heartbeat was generated.
        sent_at_ms: u64,
    },
    /// Opaque authenticated control-plane payload multiplexed by `channel_id` (`0x03`).
    OpaqueControl {
        /// Application-defined control channel identifier.
        channel_id: u16,
        /// Opaque binary control payload (at most [`MAX_OPAQUE_CONTROL_PAYLOAD`] bytes).
        payload: Bytes,
    },
    /// Advertises direct-routable UDP candidate addresses (`IP:port`) over an encrypted relay link
    /// so peers can punch NAT pinholes and upgrade to direct P2P (`0x04`).
    EndpointOffer {
        /// Candidate `"IP:port"` addresses (at most [`MAX_ENDPOINT_CANDIDATES`]).
        candidates: Vec<String>,
    },
    /// Authenticated direct P2P probe/acknowledgement used to punch NAT pinholes and confirm
    /// bidirectional direct reachability (`0x05`).
    DirectProbe {
        /// Caller-selected probe nonce echoed in the acknowledgement.
        probe_nonce: u64,
        /// `false` for an outbound hole-punch probe, `true` for the direct acknowledgement reply.
        is_ack: bool,
    },
}

impl ControlFrame {
    /// Returns the wire [`ControlSubType`] discriminant for this frame.
    #[inline]
    pub const fn subtype(&self) -> ControlSubType {
        match self {
            Self::SubscriptionSync { .. } => ControlSubType::SubscriptionSync,
            Self::PeerHeartbeat { .. } => ControlSubType::PeerHeartbeat,
            Self::OpaqueControl { .. } => ControlSubType::OpaqueControl,
            Self::EndpointOffer { .. } => ControlSubType::EndpointOffer,
            Self::DirectProbe { .. } => ControlSubType::DirectProbe,
        }
    }

    /// Encodes the [`ControlFrame`] into compact big-endian bytes, enforcing MTU safety caps.
    pub fn encode(&self) -> HermesResult<Bytes> {
        match self {
            Self::SubscriptionSync { task_ids } => {
                if task_ids.len() > MAX_SUBSCRIBED_TASKS {
                    return Err(HermesError::MalformedPacket(format!(
                        "SubscriptionSync task count {} exceeds cap {MAX_SUBSCRIBED_TASKS}",
                        task_ids.len()
                    )));
                }
                let mut buf = BytesMut::with_capacity(1 + 2 + task_ids.len() * 4);
                buf.put_u8(ControlSubType::SubscriptionSync as u8);
                buf.put_u16(task_ids.len() as u16);
                for &tid in task_ids {
                    buf.put_u32(tid);
                }
                Ok(buf.freeze())
            }
            Self::PeerHeartbeat { sent_at_ms } => {
                let mut buf = BytesMut::with_capacity(1 + 8);
                buf.put_u8(ControlSubType::PeerHeartbeat as u8);
                buf.put_u64(*sent_at_ms);
                Ok(buf.freeze())
            }
            Self::OpaqueControl {
                channel_id,
                payload,
            } => {
                if payload.len() > MAX_OPAQUE_CONTROL_PAYLOAD {
                    return Err(HermesError::MalformedPacket(format!(
                        "OpaqueControl payload {} bytes exceeds cap {MAX_OPAQUE_CONTROL_PAYLOAD}",
                        payload.len()
                    )));
                }
                let mut buf = BytesMut::with_capacity(1 + 2 + 2 + payload.len());
                buf.put_u8(ControlSubType::OpaqueControl as u8);
                buf.put_u16(*channel_id);
                buf.put_u16(payload.len() as u16);
                buf.put_slice(payload);
                Ok(buf.freeze())
            }
            Self::EndpointOffer { candidates } => {
                if candidates.len() > MAX_ENDPOINT_CANDIDATES {
                    return Err(HermesError::MalformedPacket(format!(
                        "EndpointOffer candidate count {} exceeds cap {MAX_ENDPOINT_CANDIDATES}",
                        candidates.len()
                    )));
                }
                let total_len: usize = 2 + candidates.iter().map(|c| 1 + c.len()).sum::<usize>();
                let mut buf = BytesMut::with_capacity(total_len);
                buf.put_u8(ControlSubType::EndpointOffer as u8);
                buf.put_u8(candidates.len() as u8);
                for cand in candidates {
                    if cand.is_empty() || cand.len() > MAX_ENDPOINT_CANDIDATE_LEN {
                        return Err(HermesError::MalformedPacket(format!(
                            "EndpointOffer candidate length {} out of bounds (1..={MAX_ENDPOINT_CANDIDATE_LEN})",
                            cand.len()
                        )));
                    }
                    buf.put_u8(cand.len() as u8);
                    buf.put_slice(cand.as_bytes());
                }
                Ok(buf.freeze())
            }
            Self::DirectProbe {
                probe_nonce,
                is_ack,
            } => {
                let mut buf = BytesMut::with_capacity(10);
                buf.put_u8(ControlSubType::DirectProbe as u8);
                buf.put_u8(u8::from(*is_ack));
                buf.put_u64(*probe_nonce);
                Ok(buf.freeze())
            }
        }
    }

    /// Decodes a big-endian [`ControlFrame`], strictly rejecting truncated, oversized, or
    /// trailing-byte frames.
    pub fn decode(bytes: Bytes) -> HermesResult<Self> {
        if bytes.is_empty() {
            return Err(HermesError::BufferTooShort {
                expected: 1,
                actual: 0,
            });
        }
        let subtype = ControlSubType::from_u8(bytes[0])?;
        match subtype {
            ControlSubType::SubscriptionSync => {
                if bytes.len() < 3 {
                    return Err(HermesError::BufferTooShort {
                        expected: 3,
                        actual: bytes.len(),
                    });
                }
                let count = u16::from_be_bytes([bytes[1], bytes[2]]) as usize;
                if count > MAX_SUBSCRIBED_TASKS {
                    return Err(HermesError::MalformedPacket(format!(
                        "SubscriptionSync count {count} exceeds cap {MAX_SUBSCRIBED_TASKS}"
                    )));
                }
                let expected = 3 + count * 4;
                if bytes.len() != expected {
                    return Err(HermesError::MalformedPacket(format!(
                        "SubscriptionSync length mismatch: expected {expected}, got {}",
                        bytes.len()
                    )));
                }
                let mut task_ids = Vec::with_capacity(count);
                for i in 0..count {
                    let off = 3 + i * 4;
                    let tid = u32::from_be_bytes([
                        bytes[off],
                        bytes[off + 1],
                        bytes[off + 2],
                        bytes[off + 3],
                    ]);
                    task_ids.push(tid);
                }
                Ok(Self::SubscriptionSync { task_ids })
            }
            ControlSubType::PeerHeartbeat => {
                const HEARTBEAT_LEN: usize = 1 + 8;
                if bytes.len() != HEARTBEAT_LEN {
                    return Err(HermesError::MalformedPacket(format!(
                        "PeerHeartbeat length mismatch: expected {HEARTBEAT_LEN}, got {}",
                        bytes.len()
                    )));
                }
                let sent_at_ms = u64::from_be_bytes(bytes[1..9].try_into().expect("8 bytes"));
                Ok(Self::PeerHeartbeat { sent_at_ms })
            }
            ControlSubType::OpaqueControl => {
                if bytes.len() < 5 {
                    return Err(HermesError::BufferTooShort {
                        expected: 5,
                        actual: bytes.len(),
                    });
                }
                let channel_id = u16::from_be_bytes([bytes[1], bytes[2]]);
                let payload_len = u16::from_be_bytes([bytes[3], bytes[4]]) as usize;
                if payload_len > MAX_OPAQUE_CONTROL_PAYLOAD {
                    return Err(HermesError::MalformedPacket(format!(
                        "OpaqueControl payload_len {payload_len} exceeds cap {MAX_OPAQUE_CONTROL_PAYLOAD}"
                    )));
                }
                let expected = 5 + payload_len;
                if bytes.len() != expected {
                    return Err(HermesError::MalformedPacket(format!(
                        "OpaqueControl length mismatch: expected {expected}, got {}",
                        bytes.len()
                    )));
                }
                Ok(Self::OpaqueControl {
                    channel_id,
                    payload: bytes.slice(5..expected),
                })
            }
            ControlSubType::EndpointOffer => {
                if bytes.len() < 2 {
                    return Err(HermesError::BufferTooShort {
                        expected: 2,
                        actual: bytes.len(),
                    });
                }
                let count = bytes[1] as usize;
                if count > MAX_ENDPOINT_CANDIDATES {
                    return Err(HermesError::MalformedPacket(format!(
                        "EndpointOffer count {count} exceeds cap {MAX_ENDPOINT_CANDIDATES}"
                    )));
                }
                let mut offset = 2usize;
                let mut candidates = Vec::with_capacity(count);
                for _ in 0..count {
                    if offset >= bytes.len() {
                        return Err(HermesError::BufferTooShort {
                            expected: offset + 1,
                            actual: bytes.len(),
                        });
                    }
                    let clen = bytes[offset] as usize;
                    offset += 1;
                    if clen == 0 || clen > MAX_ENDPOINT_CANDIDATE_LEN {
                        return Err(HermesError::MalformedPacket(format!(
                            "EndpointOffer candidate length {clen} out of bounds"
                        )));
                    }
                    if offset + clen > bytes.len() {
                        return Err(HermesError::BufferTooShort {
                            expected: offset + clen,
                            actual: bytes.len(),
                        });
                    }
                    let s = std::str::from_utf8(&bytes[offset..offset + clen]).map_err(|err| {
                        HermesError::MalformedPacket(format!("EndpointOffer invalid UTF-8: {err}"))
                    })?;
                    candidates.push(s.to_string());
                    offset += clen;
                }
                if offset != bytes.len() {
                    return Err(HermesError::MalformedPacket(format!(
                        "EndpointOffer trailing bytes: expected {offset}, got {}",
                        bytes.len()
                    )));
                }
                Ok(Self::EndpointOffer { candidates })
            }
            ControlSubType::DirectProbe => {
                const PROBE_LEN: usize = 10;
                if bytes.len() != PROBE_LEN {
                    return Err(HermesError::MalformedPacket(format!(
                        "DirectProbe length mismatch: expected {PROBE_LEN}, got {}",
                        bytes.len()
                    )));
                }
                let is_ack = match bytes[1] {
                    0 => false,
                    1 => true,
                    other => {
                        return Err(HermesError::MalformedPacket(format!(
                            "DirectProbe invalid is_ack byte {other}"
                        )));
                    }
                };
                let probe_nonce = u64::from_be_bytes(bytes[2..10].try_into().expect("8 bytes"));
                Ok(Self::DirectProbe {
                    probe_nonce,
                    is_ack,
                })
            }
        }
    }
}

/// Authenticated opaque control message delivered to upper-layer controllers via
/// [`crate::HermesPort::recv_control`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ControlMessage {
    /// Authenticated 32-byte Ed25519 Node ID of the peer that sent this control frame.
    pub source_node: [u8; 32],
    /// Application-defined control channel identifier.
    pub channel_id: u16,
    /// Authenticated header timestamp in UNIX milliseconds.
    pub timestamp_ms: u64,
    /// Decrypted opaque control payload bytes.
    pub payload: Bytes,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subscription_sync_roundtrip_and_bounds() {
        let frame = ControlFrame::SubscriptionSync {
            task_ids: vec![101, 202, 303],
        };
        let wire = frame.encode().expect("encode");
        assert_eq!(wire.len(), 1 + 2 + 3 * 4);
        assert_eq!(ControlFrame::decode(wire).expect("decode"), frame);

        // Oversized subscription list rejected on encode
        let too_many = ControlFrame::SubscriptionSync {
            task_ids: (0..=(MAX_SUBSCRIBED_TASKS as u32)).collect(),
        };
        assert!(too_many.encode().is_err());

        // Trailing bytes rejected on decode
        let mut bad = frame.encode().unwrap().to_vec();
        bad.push(0xFF);
        assert!(ControlFrame::decode(Bytes::from(bad)).is_err());
    }

    #[test]
    fn heartbeat_and_opaque_control_roundtrip_and_bounds() {
        let hb = ControlFrame::PeerHeartbeat {
            sent_at_ms: 1_700_000_123_456,
        };
        let hb_wire = hb.encode().expect("encode hb");
        assert_eq!(hb_wire.len(), 9);
        assert_eq!(ControlFrame::decode(hb_wire).expect("decode hb"), hb);

        let opaque = ControlFrame::OpaqueControl {
            channel_id: 42,
            payload: Bytes::from_static(b"rate-hint:64000"),
        };
        let op_wire = opaque.encode().expect("encode opaque");
        assert_eq!(ControlFrame::decode(op_wire).expect("decode opaque"), opaque);

        // Exact max cap succeeds
        let max_ok = ControlFrame::OpaqueControl {
            channel_id: 7,
            payload: Bytes::from(vec![0xAB; MAX_OPAQUE_CONTROL_PAYLOAD]),
        };
        let max_wire = max_ok.encode().expect("encode max");
        assert_eq!(ControlFrame::decode(max_wire).expect("decode max"), max_ok);

        // Exceeding max cap fails on encode and decode
        let oversized = ControlFrame::OpaqueControl {
            channel_id: 7,
            payload: Bytes::from(vec![0xAB; MAX_OPAQUE_CONTROL_PAYLOAD + 1]),
        };
        assert!(oversized.encode().is_err());

        // Unknown subtype rejected
        assert!(ControlFrame::decode(Bytes::from_static(&[0x99, 0x00, 0x00])).is_err());
    }

    #[test]
    fn endpoint_offer_and_direct_probe_roundtrip_and_bounds() {
        let offer = ControlFrame::EndpointOffer {
            candidates: vec![
                "203.0.113.5:51422".to_string(),
                "192.168.1.12:51422".to_string(),
            ],
        };
        let encoded = offer.encode().expect("encode offer");
        assert_eq!(ControlFrame::decode(encoded).expect("decode offer"), offer);

        let too_many = ControlFrame::EndpointOffer {
            candidates: (0..=MAX_ENDPOINT_CANDIDATES)
                .map(|i| format!("127.0.0.1:{}", 5000 + i))
                .collect(),
        };
        assert!(too_many.encode().is_err());

        let probe = ControlFrame::DirectProbe {
            probe_nonce: 0xDEAD_BEEF_CAFE_0001,
            is_ack: true,
        };
        let pwire = probe.encode().expect("encode probe");
        assert_eq!(pwire.len(), 10);
        assert_eq!(ControlFrame::decode(pwire).expect("decode probe"), probe);
    }
}
