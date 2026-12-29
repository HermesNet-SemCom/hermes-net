//! Semantic-aware fragmentation and ISFR-inspired prefix-ordered partial reassembly.
//!
//! Inspired by ISFR (*arXiv:2604.00595*, Zhan et al., 2026), where neural encoders trained with
//! nested dropout concentrate >80% of semantic utility into leading feature channels:
//! - Small payloads (`<= max_fragment_payload`) bypass fragmentation completely (zero overhead).
//! - Large payloads are split into individually AEAD-encrypted, replay-protected UDP fragments.
//! - Under lossy channels, `DeliveryPolicy::PrefixPartial` allows delivering a partially received
//!   `LatentTensor` once its leading contiguous prefix meets `min_prefix_ratio` and the assembly
//!   deadline elapses, zero-filling missing trailing dimensions rather than stalling on HOL loss.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::{BufMut, Bytes, BytesMut};

use crate::error::{HermesError, HermesResult};
use crate::fec::{rs_recover_data, FecParityHeader};
use crate::observability::{monotonic_now_us, monotonic_us_of, RecvStageTimestamps};
use crate::packet::{
    PacketHeader, SemanticPacket, SemanticPayload, FLAG_CRITICAL_CONTROL, FLAG_FEC_PARITY,
    FLAG_FRAGMENTED, MAX_DECOMPRESSED_PAYLOAD_LEN,
};
use crate::policy::{DefaultRecoveryPolicy, RecoveryAction, RecoveryContext, RecoveryPolicy};

/// Size of the per-fragment metadata prefix placed inside the AEAD-encrypted body (`16` bytes).
pub const FRAGMENT_HEADER_LEN: usize = 16;
/// Maximum allowed number of fragments per semantic message (prevents memory exhaustion).
pub const MAX_FRAGMENTS_PER_MESSAGE: u16 = 4096;
/// Maximum allowed total serialized payload size for a fragmented message (`16 MiB`, matching
/// [`MAX_DECOMPRESSED_PAYLOAD_LEN`]) to prevent single-packet memory-amplification DoS.
pub const MAX_FRAGMENTED_PAYLOAD_LEN: usize = MAX_DECOMPRESSED_PAYLOAD_LEN;
/// Default aggregate per-peer byte budget across all in-flight incomplete fragmented messages (`32 MiB`).
pub const DEFAULT_MAX_INFLIGHT_BYTES: usize = 32 * 1024 * 1024;
/// Default maximum single-datagram payload bytes before fragmentation kicks in (WAN MTU-safe).
pub const DEFAULT_MAX_FRAGMENT_PAYLOAD: usize = 1200;

/// Policy governing how fragmented semantic messages are delivered under packet loss.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum DeliveryPolicy {
    /// Require 100% of fragments to arrive before delivering (drops message on timeout).
    CompleteOnly {
        /// Maximum time to wait for all fragments before evicting the incomplete message.
        assembly_timeout: Duration,
    },
    /// ISFR-inspired prefix-ordered partial delivery for non-critical `LatentTensor` payloads:
    /// if the assembly deadline expires and at least `min_prefix_ratio` (`0.0..=1.0`) of leading
    /// contiguous fragments arrived, deliver the prefix with missing trailing bytes zero-filled.
    /// Critical control frames (`FLAG_CRITICAL_CONTROL`) always enforce complete delivery.
    PrefixPartial {
        /// Minimum ratio (`0.0..=1.0`) of leading contiguous fragments required for partial delivery.
        min_prefix_ratio: f32,
        /// Deadline after receiving the first fragment before flushing partial delivery.
        assembly_timeout: Duration,
    },
    /// ProSemComVLM-inspired progressive prefix delivery (*arXiv:2604.26508*): emits intermediate
    /// intact-prefix `LatentTensor` snapshots (`is_partial = true`) immediately as fragments arrive
    /// without waiting for `assembly_timeout` and without removing the in-flight reassembly entry.
    ///
    /// First emits once the contiguous leading prefix reaches `min_prefix_ratio`, then emits each
    /// time the intact prefix grows by at least `step_ratio`, and finally emits the complete packet
    /// (`is_partial = false`) once all fragments arrive (or a final deduplicated snapshot on
    /// `assembly_timeout` if further leading fragments arrived since the last emission).
    /// Critical control frames (`FLAG_CRITICAL_CONTROL`) always enforce complete delivery.
    ProgressivePrefix {
        /// Minimum contiguous leading prefix ratio (`0.0..=1.0`) required for the first snapshot.
        min_prefix_ratio: f32,
        /// Minimum incremental prefix growth ratio (`0.0..=1.0`) between successive partial snapshots.
        step_ratio: f32,
        /// Maximum time to keep the in-flight message before evicting (and flushing any unemitted prefix).
        assembly_timeout: Duration,
    },
}

impl Default for DeliveryPolicy {
    fn default() -> Self {
        Self::CompleteOnly {
            assembly_timeout: Duration::from_millis(200),
        }
    }
}

/// Compact 16-byte big-endian fragment header encrypted inside each `FLAG_FRAGMENTED` frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FragmentHeader {
    /// Per-sender unique message identifier grouping fragments of one semantic packet.
    pub msg_id: u32,
    /// Zero-based index of this fragment (`0..frag_total`).
    pub frag_idx: u16,
    /// Total number of fragments comprising the complete serialized payload.
    pub frag_total: u16,
    /// Total uncompressed byte length of the serialized [`SemanticPayload`].
    pub total_payload_len: u32,
    /// Exact byte offset where this fragment's bytes begin in the reassembly buffer.
    pub frag_offset: u32,
}

impl FragmentHeader {
    /// Encodes the fragment header + slice chunk into an owned [`Bytes`] buffer ready for AEAD.
    pub fn encode_chunk(&self, chunk: &[u8]) -> Bytes {
        let mut buf = BytesMut::with_capacity(FRAGMENT_HEADER_LEN + chunk.len());
        buf.put_u32(self.msg_id);
        buf.put_u16(self.frag_idx);
        buf.put_u16(self.frag_total);
        buf.put_u32(self.total_payload_len);
        buf.put_u32(self.frag_offset);
        buf.put_slice(chunk);
        buf.freeze()
    }

    /// Decodes a fragment header and zero-copy chunk slice from a decrypted fragment body.
    pub fn decode_chunk(body: Bytes) -> HermesResult<(Self, Bytes)> {
        if body.len() < FRAGMENT_HEADER_LEN {
            return Err(HermesError::BufferTooShort {
                expected: FRAGMENT_HEADER_LEN,
                actual: body.len(),
            });
        }
        let msg_id = u32::from_be_bytes(body[0..4].try_into().expect("4 bytes"));
        let frag_idx = u16::from_be_bytes(body[4..6].try_into().expect("2 bytes"));
        let frag_total = u16::from_be_bytes(body[6..8].try_into().expect("2 bytes"));
        let total_payload_len = u32::from_be_bytes(body[8..12].try_into().expect("4 bytes"));
        let frag_offset = u32::from_be_bytes(body[12..16].try_into().expect("4 bytes"));

        if frag_total == 0 || frag_total > MAX_FRAGMENTS_PER_MESSAGE {
            return Err(HermesError::MalformedPacket(format!(
                "invalid frag_total={frag_total} (must be 1..={MAX_FRAGMENTS_PER_MESSAGE})"
            )));
        }
        if frag_idx >= frag_total {
            return Err(HermesError::MalformedPacket(format!(
                "frag_idx={frag_idx} out of bounds for frag_total={frag_total}"
            )));
        }
        if total_payload_len == 0 || (total_payload_len as usize) > MAX_FRAGMENTED_PAYLOAD_LEN {
            return Err(HermesError::MalformedPacket(format!(
                "invalid total_payload_len={total_payload_len} (must be 1..={MAX_FRAGMENTED_PAYLOAD_LEN})"
            )));
        }

        let chunk = body.slice(FRAGMENT_HEADER_LEN..);
        if (frag_idx == 0 && frag_offset != 0) || (frag_idx > 0 && frag_offset == 0) {
            return Err(HermesError::MalformedPacket(format!(
                "invalid fragment offset {frag_offset} for frag_idx={frag_idx}"
            )));
        }
        let end_offset = (frag_offset as usize)
            .checked_add(chunk.len())
            .ok_or_else(|| HermesError::MalformedPacket("fragment offset overflow".to_string()))?;
        if end_offset > total_payload_len as usize {
            return Err(HermesError::MalformedPacket(format!(
                "fragment slice [{frag_offset}..{end_offset}] exceeds total_payload_len={total_payload_len}"
            )));
        }

        Ok((
            Self {
                msg_id,
                frag_idx,
                frag_total,
                total_payload_len,
                frag_offset,
            },
            chunk,
        ))
    }
}

/// Splits a serialized payload into encrypted-body-ready fragment chunks if it exceeds
/// `max_fragment_payload`.
pub fn split_payload_into_fragments(
    msg_id: u32,
    payload: &[u8],
    max_fragment_payload: usize,
) -> HermesResult<Vec<Bytes>> {
    let chunk_size = max_fragment_payload.saturating_sub(FRAGMENT_HEADER_LEN).max(64);
    let total_len = u32::try_from(payload.len()).map_err(|_| {
        HermesError::MalformedPacket("payload exceeds u32::MAX bytes for fragmentation".to_string())
    })?;
    if payload.is_empty() || payload.len() > MAX_FRAGMENTED_PAYLOAD_LEN {
        return Err(HermesError::MalformedPacket(format!(
            "payload length {} out of fragmentation bounds (1..={MAX_FRAGMENTED_PAYLOAD_LEN})",
            payload.len()
        )));
    }

    let frag_count = payload.len().div_ceil(chunk_size).max(1);
    let frag_total = u16::try_from(frag_count).map_err(|_| {
        HermesError::MalformedPacket(format!(
            "fragment count {frag_count} exceeds u16::MAX"
        ))
    })?;
    if frag_total > MAX_FRAGMENTS_PER_MESSAGE {
        return Err(HermesError::MalformedPacket(format!(
            "fragment count {frag_total} exceeds MAX_FRAGMENTS_PER_MESSAGE ({MAX_FRAGMENTS_PER_MESSAGE})"
        )));
    }

    let mut out = Vec::with_capacity(frag_count);
    for (idx, chunk) in payload.chunks(chunk_size).enumerate() {
        let header = FragmentHeader {
            msg_id,
            frag_idx: idx as u16,
            frag_total,
            total_payload_len: total_len,
            frag_offset: (idx * chunk_size) as u32,
        };
        out.push(header.encode_chunk(chunk));
    }
    Ok(out)
}

/// Outcome of reassembling a fragmented [`SemanticPacket`], including erasure-aware byte
/// boundaries, missing fragment indices, and FEC recovery telemetry.
#[derive(Debug, Clone)]
pub struct ReassembledPacket {
    /// Reconstructed semantic packet (complete or zero-filled tail when `is_partial` is `true`).
    pub packet: SemanticPacket,
    /// Total number of distinct fragments available for this message (received + FEC recovered).
    pub received_fragments: u16,
    /// Total number of fragments originally transmitted.
    pub total_fragments: u16,
    /// Length of the contiguous leading fragment prefix (`0..k`) intact at delivery time.
    pub contiguous_prefix_fragments: u16,
    /// Exact byte length of the intact contiguous leading prefix in the serialized payload.
    pub received_prefix_bytes: usize,
    /// Total serialized payload byte length expected by the sender.
    pub total_payload_bytes: usize,
    /// Number of missing prefix fragments reconstructed via Prefix UEP-FEC without retransmission.
    pub fec_recovered_fragments: u16,
    /// Exact sorted indices of fragments missing at delivery time (empty when complete).
    pub missing_fragment_indices: Vec<u16>,
    /// `true` if delivered via [`DeliveryPolicy::PrefixPartial`] with missing trailing fragments.
    pub is_partial: bool,
}

struct FecGroupState {
    protected_data_shards: u16,
    parity_shards: Vec<Option<Bytes>>,
    parity_count: u16,
    chunk_size: usize,
}

/// Sentinel value in `InFlightMessage::frag_slots` denoting a not-yet-received fragment.
const FRAG_MISSING: u32 = u32::MAX;

struct InFlightMessage {
    msg_id: u32,
    first_header: PacketHeader,
    first_sequence_id: u64,
    last_sequence_id: u64,
    first_wire_rx_us: u64,
    last_wire_rx_us: u64,
    frag_total: u16,
    received_count: u16,
    /// Compact per-fragment presence + byte-length table (`FRAG_MISSING` = absent; otherwise len).
    frag_slots: Vec<u32>,
    buffer: Vec<u8>,
    created_at: Instant,
    fec: Option<FecGroupState>,
    fec_recovered_fragments: u16,
    /// Leading contiguous fragment count of the most recent [`DeliveryPolicy::ProgressivePrefix`]
    /// snapshot emitted for this message (`0` if none emitted yet).
    last_progressive_emitted_prefix: u16,
}

impl InFlightMessage {
    #[inline]
    fn is_present(&self, idx: usize) -> bool {
        self.frag_slots[idx] != FRAG_MISSING
    }

    fn contiguous_prefix_len(&self) -> u16 {
        self.frag_slots
            .iter()
            .take_while(|&&slot| slot != FRAG_MISSING)
            .count() as u16
    }

    fn contiguous_prefix_bytes(&self, prefix_frags: u16) -> usize {
        self.frag_slots[..prefix_frags as usize]
            .iter()
            .map(|&n| n as usize)
            .sum::<usize>()
            .min(self.buffer.len())
    }

    fn missing_indices(&self) -> Vec<u16> {
        self.frag_slots
            .iter()
            .enumerate()
            .filter_map(|(idx, &slot)| (slot == FRAG_MISSING).then_some(idx as u16))
            .collect()
    }

    /// Attempts systematic GF(2⁸) Reed-Solomon recovery over the protected leading prefix `0..k`.
    fn try_fec_recover(&mut self) -> HermesResult<u16> {
        let Some(fec) = self.fec.as_ref() else {
            return Ok(0);
        };
        let k = fec.protected_data_shards as usize;
        let present_data = self.frag_slots[..k]
            .iter()
            .filter(|&&slot| slot != FRAG_MISSING)
            .count();
        if present_data == k {
            // Protected prefix is already completely intact; free parity storage early.
            self.fec = None;
            return Ok(0);
        }
        if present_data + (fec.parity_count as usize) < k {
            return Ok(0);
        }

        let chunk_size = fec.chunk_size;
        let total_len = self.buffer.len();
        let mut data_shards: Vec<Option<Vec<u8>>> = Vec::with_capacity(k);
        for d in 0..k {
            let start = d.saturating_mul(chunk_size);
            if start >= total_len {
                return Err(HermesError::MalformedPacket(
                    "FEC shard offset exceeds reassembly buffer length".to_string(),
                ));
            }
            if self.is_present(d) {
                let end = start.saturating_add(chunk_size).min(total_len);
                let mut padded = vec![0u8; chunk_size];
                let slice = &self.buffer[start..end];
                padded[..slice.len()].copy_from_slice(slice);
                data_shards.push(Some(padded));
            } else {
                data_shards.push(None);
            }
        }

        let parity_refs: Vec<(usize, &[u8])> = fec
            .parity_shards
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| slot.as_deref().map(|bytes| (idx, bytes)))
            .collect();

        let recovered_count = rs_recover_data(&mut data_shards, &parity_refs, chunk_size)?;
        let mut newly_written = 0u16;
        for (d, shard_opt) in data_shards.into_iter().enumerate() {
            if !self.is_present(d) {
                let shard = shard_opt.expect("recovered by RS");
                let start = d * chunk_size;
                let end = (start + chunk_size).min(total_len);
                let valid_len = end - start;
                self.buffer[start..end].copy_from_slice(&shard[..valid_len]);
                self.frag_slots[d] = valid_len as u32;
                self.received_count += 1;
                self.fec_recovered_fragments += 1;
                newly_written += 1;
            }
        }
        debug_assert_eq!(newly_written as usize, recovered_count);
        self.fec = None;
        Ok(newly_written)
    }
}

/// Per-peer bounded fragment reassembly table supporting complete, ISFR prefix-partial,
/// progressive prefix refinement, pluggable [`RecoveryPolicy`], and Prefix UEP-FEC recovery.
pub struct ReassemblyBuffer {
    policy: DeliveryPolicy,
    recovery_policy: Option<Arc<dyn RecoveryPolicy>>,
    max_inflight: usize,
    max_inflight_bytes: usize,
    inflight_bytes: usize,
    newly_recovered_fec_fragments: u64,
    inflight: HashMap<u32, InFlightMessage>,
}

impl ReassemblyBuffer {
    /// Creates a new bounded reassembly table with the given [`DeliveryPolicy`] and default
    /// `32 MiB` aggregate memory budget ([`DEFAULT_MAX_INFLIGHT_BYTES`]).
    pub fn new(policy: DeliveryPolicy, max_inflight: usize) -> Self {
        Self::with_byte_budget(policy, max_inflight, DEFAULT_MAX_INFLIGHT_BYTES)
    }

    /// Creates a new bounded reassembly table with an optional custom [`RecoveryPolicy`].
    pub fn with_recovery_policy(
        policy: DeliveryPolicy,
        recovery_policy: Option<Arc<dyn RecoveryPolicy>>,
        max_inflight: usize,
    ) -> Self {
        Self {
            policy,
            recovery_policy,
            max_inflight: max_inflight.max(8),
            max_inflight_bytes: DEFAULT_MAX_INFLIGHT_BYTES,
            inflight_bytes: 0,
            newly_recovered_fec_fragments: 0,
            inflight: HashMap::new(),
        }
    }

    /// Creates a new bounded reassembly table with explicit entry-count and aggregate byte limits.
    pub fn with_byte_budget(
        policy: DeliveryPolicy,
        max_inflight: usize,
        max_inflight_bytes: usize,
    ) -> Self {
        Self {
            policy,
            recovery_policy: None,
            max_inflight: max_inflight.max(8),
            max_inflight_bytes: max_inflight_bytes.max(MAX_FRAGMENTED_PAYLOAD_LEN),
            inflight_bytes: 0,
            newly_recovered_fec_fragments: 0,
            inflight: HashMap::new(),
        }
    }

    /// Returns the number of currently tracked incomplete messages.
    pub fn inflight_len(&self) -> usize {
        self.inflight.len()
    }

    /// Returns the total buffer bytes currently allocated across in-flight incomplete messages.
    pub fn inflight_bytes(&self) -> usize {
        self.inflight_bytes
    }

    /// Drains and returns the exact number of fragments newly reconstructed by Prefix UEP-FEC
    /// since the previous call (preventing double-counting under [`DeliveryPolicy::ProgressivePrefix`]).
    pub(crate) fn take_newly_recovered_fec_fragments(&mut self) -> u64 {
        std::mem::take(&mut self.newly_recovered_fec_fragments)
    }

    fn remove_inflight(&mut self, msg_id: u32) -> Option<InFlightMessage> {
        let removed = self.inflight.remove(&msg_id)?;
        self.inflight_bytes = self.inflight_bytes.saturating_sub(removed.buffer.len());
        Some(removed)
    }

    fn evict_for_new_entry(&mut self, msg_id: u32, incoming_bytes: usize) {
        if self.inflight.contains_key(&msg_id) {
            return;
        }
        while !self.inflight.is_empty()
            && (self.inflight.len() >= self.max_inflight
                || self.inflight_bytes.saturating_add(incoming_bytes) > self.max_inflight_bytes)
        {
            if let Some((&oldest_id, _)) = self
                .inflight
                .iter()
                .min_by_key(|(_, entry)| entry.created_at)
            {
                let _ = self.remove_inflight(oldest_id);
            } else {
                break;
            }
        }
    }

    fn finalize_if_complete(
        &mut self,
        msg_id: u32,
    ) -> HermesResult<Option<(ReassembledPacket, RecvStageTimestamps)>> {
        let is_complete = self
            .inflight
            .get(&msg_id)
            .is_some_and(|entry| entry.received_count == entry.frag_total);
        if !is_complete {
            return Ok(None);
        }

        let completed = self.remove_inflight(msg_id).expect("present");
        let total_payload_bytes = completed.buffer.len();
        let payload = SemanticPayload::decode(Bytes::from(completed.buffer))?;
        let reassemble_done_us = monotonic_now_us();
        let mut header = completed.first_header;
        // Strip internal wire-framing bits before handing the reassembled packet upstream.
        header.flags &= !(FLAG_FRAGMENTED | FLAG_FEC_PARITY);
        let stages = RecvStageTimestamps {
            first_sequence_id: completed.first_sequence_id,
            last_sequence_id: completed.last_sequence_id,
            msg_id: Some(completed.msg_id),
            first_wire_rx_us: completed.first_wire_rx_us,
            last_wire_rx_us: completed.last_wire_rx_us,
            reassemble_done_us,
            deliver_us: reassemble_done_us,
        };
        Ok(Some((
            ReassembledPacket {
                packet: SemanticPacket { header, payload },
                received_fragments: completed.received_count,
                total_fragments: completed.frag_total,
                contiguous_prefix_fragments: completed.frag_total,
                received_prefix_bytes: total_payload_bytes,
                total_payload_bytes,
                fec_recovered_fragments: completed.fec_recovered_fragments,
                missing_fragment_indices: Vec::new(),
                is_partial: false,
            },
            stages,
        )))
    }

    fn evaluate_recovery(&self, ctx: &RecoveryContext) -> RecoveryAction {
        if let Some(custom) = &self.recovery_policy {
            let action = custom.decide_recovery(ctx);
            if ctx.is_critical
                && matches!(
                    action,
                    RecoveryAction::EmitPartialKeep | RecoveryAction::EmitPartialAndEvict
                )
            {
                return if ctx.timed_out {
                    RecoveryAction::DropEvict
                } else {
                    RecoveryAction::Wait
                };
            }
            action
        } else {
            DefaultRecoveryPolicy(self.policy).decide_recovery(ctx)
        }
    }

    fn maybe_emit_incremental(
        &mut self,
        msg_id: u32,
        now: Instant,
    ) -> Option<(ReassembledPacket, RecvStageTimestamps)> {
        if self.recovery_policy.is_none()
            && !matches!(self.policy, DeliveryPolicy::ProgressivePrefix { .. })
        {
            return None;
        }
        let ctx = {
            let entry = self.inflight.get(&msg_id)?;
            let is_critical = (entry.first_header.flags & FLAG_CRITICAL_CONTROL) != 0;
            let prefix_len = entry.contiguous_prefix_len();
            RecoveryContext {
                task_id: entry.first_header.task_id,
                is_critical,
                received_fragments: entry.received_count,
                total_fragments: entry.frag_total,
                contiguous_prefix_fragments: prefix_len,
                fec_recovered_fragments: entry.fec_recovered_fragments,
                last_emitted_prefix_fragments: entry.last_progressive_emitted_prefix,
                elapsed: now.saturating_duration_since(entry.created_at),
                timed_out: false,
            }
        };

        let action = self.evaluate_recovery(&ctx);
        match action {
            RecoveryAction::Wait => None,
            RecoveryAction::DropEvict => {
                let _ = self.remove_inflight(msg_id);
                None
            }
            RecoveryAction::EmitPartialKeep => {
                let entry = self.inflight.get_mut(&msg_id)?;
                if ctx.is_critical || ctx.contiguous_prefix_fragments == 0 {
                    return None;
                }
                let payload = match SemanticPayload::decode(Bytes::copy_from_slice(&entry.buffer)) {
                    Ok(p @ SemanticPayload::LatentTensor { .. }) => p,
                    _ => return None,
                };
                let prefix_len = ctx.contiguous_prefix_fragments;
                entry.last_progressive_emitted_prefix = prefix_len;
                let received_prefix_bytes = entry.contiguous_prefix_bytes(prefix_len);
                let total_payload_bytes = entry.buffer.len();
                let missing_fragment_indices = entry.missing_indices();
                let reassemble_done_us = monotonic_now_us();
                let mut header = entry.first_header.clone();
                header.flags &= !(FLAG_FRAGMENTED | FLAG_FEC_PARITY);
                let stages = RecvStageTimestamps {
                    first_sequence_id: entry.first_sequence_id,
                    last_sequence_id: entry.last_sequence_id,
                    msg_id: Some(entry.msg_id),
                    first_wire_rx_us: entry.first_wire_rx_us,
                    last_wire_rx_us: entry.last_wire_rx_us,
                    reassemble_done_us,
                    deliver_us: reassemble_done_us,
                };
                Some((
                    ReassembledPacket {
                        packet: SemanticPacket { header, payload },
                        received_fragments: entry.received_count,
                        total_fragments: entry.frag_total,
                        contiguous_prefix_fragments: prefix_len,
                        received_prefix_bytes,
                        total_payload_bytes,
                        fec_recovered_fragments: entry.fec_recovered_fragments,
                        missing_fragment_indices,
                        is_partial: true,
                    },
                    stages,
                ))
            }
            RecoveryAction::EmitPartialAndEvict => {
                let entry = self.remove_inflight(msg_id)?;
                if ctx.is_critical || ctx.contiguous_prefix_fragments == 0 {
                    return None;
                }
                let prefix_len = ctx.contiguous_prefix_fragments;
                let received_prefix_bytes = entry.contiguous_prefix_bytes(prefix_len);
                let total_payload_bytes = entry.buffer.len();
                let missing_fragment_indices = entry.missing_indices();
                let payload = match SemanticPayload::decode(Bytes::from(entry.buffer)) {
                    Ok(p @ SemanticPayload::LatentTensor { .. }) => p,
                    _ => return None,
                };
                let reassemble_done_us = monotonic_now_us();
                let mut header = entry.first_header;
                header.flags &= !(FLAG_FRAGMENTED | FLAG_FEC_PARITY);
                let stages = RecvStageTimestamps {
                    first_sequence_id: entry.first_sequence_id,
                    last_sequence_id: entry.last_sequence_id,
                    msg_id: Some(entry.msg_id),
                    first_wire_rx_us: entry.first_wire_rx_us,
                    last_wire_rx_us: entry.last_wire_rx_us,
                    reassemble_done_us,
                    deliver_us: reassemble_done_us,
                };
                Some((
                    ReassembledPacket {
                        packet: SemanticPacket { header, payload },
                        received_fragments: entry.received_count,
                        total_fragments: entry.frag_total,
                        contiguous_prefix_fragments: prefix_len,
                        received_prefix_bytes,
                        total_payload_bytes,
                        fec_recovered_fragments: entry.fec_recovered_fragments,
                        missing_fragment_indices,
                        is_partial: true,
                    },
                    stages,
                ))
            }
        }
    }

    /// Inserts an authenticated, decrypted data fragment into the reassembly table.
    ///
    /// Returns `Ok(Some(ReassembledPacket))` immediately once all `frag_total` fragments are
    /// available (either received directly or reconstructed via Prefix UEP-FEC).
    pub fn insert(
        &mut self,
        wire_header: &PacketHeader,
        frag_body: Bytes,
        now: Instant,
    ) -> HermesResult<Option<ReassembledPacket>> {
        self.insert_with_stages(wire_header, frag_body, now, monotonic_us_of(now))
            .map(|opt| opt.map(|(pkt, _)| pkt))
    }

    /// Internal variant of [`Self::insert`] preserving unified monotonic microsecond stage timestamps.
    pub(crate) fn insert_with_stages(
        &mut self,
        wire_header: &PacketHeader,
        frag_body: Bytes,
        now: Instant,
        wire_rx_us: u64,
    ) -> HermesResult<Option<(ReassembledPacket, RecvStageTimestamps)>> {
        let (fh, chunk) = FragmentHeader::decode_chunk(frag_body)?;
        let total_len = fh.total_payload_len as usize;

        self.evict_for_new_entry(fh.msg_id, total_len);
        let is_new = !self.inflight.contains_key(&fh.msg_id);

        let entry = self.inflight.entry(fh.msg_id).or_insert_with(|| InFlightMessage {
            msg_id: fh.msg_id,
            first_header: wire_header.clone(),
            first_sequence_id: wire_header.sequence_id,
            last_sequence_id: wire_header.sequence_id,
            first_wire_rx_us: wire_rx_us,
            last_wire_rx_us: wire_rx_us,
            frag_total: fh.frag_total,
            received_count: 0,
            frag_slots: vec![FRAG_MISSING; fh.frag_total as usize],
            buffer: vec![0u8; total_len],
            created_at: now,
            fec: None,
            fec_recovered_fragments: 0,
            last_progressive_emitted_prefix: 0,
        });
        if is_new {
            self.inflight_bytes = self.inflight_bytes.saturating_add(total_len);
        }

        // Consistency check against conflicting metadata for the same msg_id
        if entry.frag_total != fh.frag_total || entry.buffer.len() != total_len {
            return Err(HermesError::MalformedPacket(format!(
                "inconsistent fragment metadata for msg_id={}",
                fh.msg_id
            )));
        }

        entry.last_sequence_id = wire_header.sequence_id;
        entry.last_wire_rx_us = wire_rx_us;

        let idx = fh.frag_idx as usize;
        if !entry.is_present(idx) {
            let start = fh.frag_offset as usize;
            let end = start + chunk.len();
            entry.buffer[start..end].copy_from_slice(&chunk);
            entry.frag_slots[idx] = chunk.len() as u32;
            entry.received_count += 1;
        }

        if entry.fec.is_some() {
            let recovered = entry.try_fec_recover()?;
            self.newly_recovered_fec_fragments += recovered as u64;
        }

        if let Some(complete) = self.finalize_if_complete(fh.msg_id)? {
            return Ok(Some(complete));
        }
        Ok(self.maybe_emit_incremental(fh.msg_id, now))
    }

    /// Inserts an authenticated, decrypted `FLAG_FEC_PARITY` Reed-Solomon shard into the
    /// reassembly table and immediately attempts prefix erasure recovery when enough shards exist.
    pub fn insert_fec_parity(
        &mut self,
        wire_header: &PacketHeader,
        parity_body: Bytes,
        now: Instant,
    ) -> HermesResult<Option<ReassembledPacket>> {
        self.insert_fec_parity_with_stages(wire_header, parity_body, now, monotonic_us_of(now))
            .map(|opt| opt.map(|(pkt, _)| pkt))
    }

    /// Internal variant of [`Self::insert_fec_parity`] preserving monotonic stage timestamps.
    pub(crate) fn insert_fec_parity_with_stages(
        &mut self,
        wire_header: &PacketHeader,
        parity_body: Bytes,
        now: Instant,
        wire_rx_us: u64,
    ) -> HermesResult<Option<(ReassembledPacket, RecvStageTimestamps)>> {
        let (ph, shard) = FecParityHeader::decode_shard(parity_body)?;
        let total_len = ph.total_payload_len as usize;
        let chunk_size = shard.len();

        self.evict_for_new_entry(ph.msg_id, total_len);
        let is_new = !self.inflight.contains_key(&ph.msg_id);

        let entry = self.inflight.entry(ph.msg_id).or_insert_with(|| InFlightMessage {
            msg_id: ph.msg_id,
            first_header: wire_header.clone(),
            first_sequence_id: wire_header.sequence_id,
            last_sequence_id: wire_header.sequence_id,
            first_wire_rx_us: wire_rx_us,
            last_wire_rx_us: wire_rx_us,
            frag_total: ph.frag_total,
            received_count: 0,
            frag_slots: vec![FRAG_MISSING; ph.frag_total as usize],
            buffer: vec![0u8; total_len],
            created_at: now,
            fec: None,
            fec_recovered_fragments: 0,
            last_progressive_emitted_prefix: 0,
        });
        if is_new {
            self.inflight_bytes = self.inflight_bytes.saturating_add(total_len);
        }

        if entry.frag_total != ph.frag_total || entry.buffer.len() != total_len {
            return Err(HermesError::MalformedPacket(format!(
                "inconsistent FEC parity metadata for msg_id={}",
                ph.msg_id
            )));
        }

        entry.last_sequence_id = wire_header.sequence_id;
        entry.last_wire_rx_us = wire_rx_us;

        let k = ph.protected_data_shards as usize;
        // If protected prefix is already completely received, no parity work is needed.
        if entry.frag_slots[..k]
            .iter()
            .all(|&slot| slot != FRAG_MISSING)
        {
            return self.finalize_if_complete(ph.msg_id);
        }

        let fec = entry.fec.get_or_insert_with(|| FecGroupState {
            protected_data_shards: ph.protected_data_shards,
            parity_shards: vec![None; ph.parity_shards as usize],
            parity_count: 0,
            chunk_size,
        });

        if fec.protected_data_shards != ph.protected_data_shards
            || fec.parity_shards.len() != ph.parity_shards as usize
            || fec.chunk_size != chunk_size
        {
            return Err(HermesError::MalformedPacket(format!(
                "conflicting FEC parameters for msg_id={}",
                ph.msg_id
            )));
        }

        let p_idx = ph.parity_idx as usize;
        if fec.parity_shards[p_idx].is_none() {
            fec.parity_shards[p_idx] = Some(shard);
            fec.parity_count += 1;
        }

        let recovered = entry.try_fec_recover()?;
        self.newly_recovered_fec_fragments += recovered as u64;
        if let Some(complete) = self.finalize_if_complete(ph.msg_id)? {
            return Ok(Some(complete));
        }
        Ok(self.maybe_emit_incremental(ph.msg_id, now))
    }

    /// Expires timed-out incomplete messages. Under [`DeliveryPolicy::PrefixPartial`] or a custom
    /// [`RecoveryPolicy`], non-critical `LatentTensor` messages whose leading contiguous prefix
    /// meets the recovery policy are delivered with missing trailing bytes zero-filled.
    pub fn flush_expired(&mut self, now: Instant) -> Vec<ReassembledPacket> {
        self.flush_expired_with_stages(now)
            .into_iter()
            .map(|(pkt, _)| pkt)
            .collect()
    }

    /// Internal variant of [`Self::flush_expired`] preserving unified monotonic stage timestamps.
    pub(crate) fn flush_expired_with_stages(
        &mut self,
        now: Instant,
    ) -> Vec<(ReassembledPacket, RecvStageTimestamps)> {
        if self.inflight.is_empty() {
            return Vec::new();
        }
        let timeout = match self.policy {
            DeliveryPolicy::CompleteOnly { assembly_timeout }
            | DeliveryPolicy::PrefixPartial {
                assembly_timeout, ..
            }
            | DeliveryPolicy::ProgressivePrefix {
                assembly_timeout, ..
            } => assembly_timeout,
        };

        let expired_ids: Vec<u32> = self
            .inflight
            .iter()
            .filter(|(_, entry)| now.duration_since(entry.created_at) >= timeout)
            .map(|(&id, _)| id)
            .collect();

        let mut delivered = Vec::new();
        for id in expired_ids {
            let Some(entry) = self.remove_inflight(id) else {
                continue;
            };
            let is_critical = (entry.first_header.flags & FLAG_CRITICAL_CONTROL) != 0;
            let prefix_len = entry.contiguous_prefix_len();
            let ctx = RecoveryContext {
                task_id: entry.first_header.task_id,
                is_critical,
                received_fragments: entry.received_count,
                total_fragments: entry.frag_total,
                contiguous_prefix_fragments: prefix_len,
                fec_recovered_fragments: entry.fec_recovered_fragments,
                last_emitted_prefix_fragments: entry.last_progressive_emitted_prefix,
                elapsed: now.saturating_duration_since(entry.created_at),
                timed_out: true,
            };
            let action = self.evaluate_recovery(&ctx);
            if matches!(
                action,
                RecoveryAction::EmitPartialAndEvict | RecoveryAction::EmitPartialKeep
            ) && !is_critical
                && prefix_len >= 1
            {
                let received_prefix_bytes = entry.contiguous_prefix_bytes(prefix_len);
                let total_payload_bytes = entry.buffer.len();
                let missing_fragment_indices = entry.missing_indices();
                // Attempt decoding the buffer (leading fragment 0 contains the 14-byte
                // LatentTensor header; missing trailing fragments remain zero-filled).
                if let Ok(payload @ SemanticPayload::LatentTensor { .. }) =
                    SemanticPayload::decode(Bytes::from(entry.buffer))
                {
                    let reassemble_done_us = monotonic_now_us();
                    let mut header = entry.first_header;
                    header.flags &= !(FLAG_FRAGMENTED | FLAG_FEC_PARITY);
                    let stages = RecvStageTimestamps {
                        first_sequence_id: entry.first_sequence_id,
                        last_sequence_id: entry.last_sequence_id,
                        msg_id: Some(entry.msg_id),
                        first_wire_rx_us: entry.first_wire_rx_us,
                        last_wire_rx_us: entry.last_wire_rx_us,
                        reassemble_done_us,
                        deliver_us: reassemble_done_us,
                    };
                    delivered.push((
                        ReassembledPacket {
                            packet: SemanticPacket { header, payload },
                            received_fragments: entry.received_count,
                            total_fragments: entry.frag_total,
                            contiguous_prefix_fragments: prefix_len,
                            received_prefix_bytes,
                            total_payload_bytes,
                            fec_recovered_fragments: entry.fec_recovered_fragments,
                            missing_fragment_indices,
                            is_partial: true,
                        },
                        stages,
                    ));
                }
            }
        }
        delivered
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packet::{DTYPE_FP32, FLAG_FRAGMENTED};

    #[test]
    fn full_fragment_split_and_out_of_order_reassembly() {
        let raw_tensor: Vec<u8> = (0..1024u32)
            .flat_map(|i| (i as f32).to_le_bytes())
            .collect();
        let payload = SemanticPayload::LatentTensor {
            dims: [1, 1024, 0, 0],
            dtype: DTYPE_FP32,
            raw_bytes: Bytes::from(raw_tensor.clone()),
        };
        let encoded = payload.encode().expect("encode");
        let frags = split_payload_into_fragments(7, &encoded, 512).expect("split");
        assert!(frags.len() >= 8);

        let hdr = PacketHeader::new(FLAG_FRAGMENTED, 101, 1, 1_700_000_000_000, [0xAA; 32]);
        let mut reasm = ReassemblyBuffer::new(DeliveryPolicy::default(), 32);
        let now = Instant::now();

        // Deliver in reverse order to verify out-of-order reassembly
        let mut result = None;
        for frag in frags.into_iter().rev() {
            result = reasm.insert(&hdr, frag, now).expect("insert");
        }

        let delivered = result.expect("completed");
        assert!(!delivered.is_partial);
        assert_eq!(delivered.received_fragments, delivered.total_fragments);
        assert_eq!(delivered.packet.payload, payload);
        assert_eq!(reasm.inflight_len(), 0);
    }

    #[test]
    fn isfr_prefix_partial_delivery_recovers_leading_features_under_tail_loss() {
        // 8 channels × 64 FP32 = 2048 bytes tensor
        let raw_tensor: Vec<u8> = (0..512u32)
            .flat_map(|i| ((i + 1) as f32).to_le_bytes())
            .collect();
        let payload = SemanticPayload::LatentTensor {
            dims: [8, 64, 0, 0],
            dtype: DTYPE_FP32,
            raw_bytes: Bytes::from(raw_tensor.clone()),
        };
        let encoded = payload.encode().expect("encode");
        let frags = split_payload_into_fragments(99, &encoded, 300).expect("split");
        let total = frags.len();
        assert!(total >= 6);

        let hdr = PacketHeader::new(FLAG_FRAGMENTED, 101, 1, 1_700_000_000_000, [0xBB; 32]);
        let mut reasm = ReassemblyBuffer::new(
            DeliveryPolicy::PrefixPartial {
                min_prefix_ratio: 0.5,
                assembly_timeout: Duration::from_millis(50),
            },
            16,
        );
        let t0 = Instant::now();

        // Drop the last 2 trailing fragments (simulating harsh WAN tail packet loss)
        for frag in frags.into_iter().take(total - 2) {
            assert!(reasm.insert(&hdr, frag, t0).expect("insert").is_none());
        }

        // Before deadline: nothing delivered yet
        assert!(reasm.flush_expired(t0 + Duration::from_millis(10)).is_empty());

        // After deadline: leading prefix delivered intact, missing tail zero-filled!
        let expired = reasm.flush_expired(t0 + Duration::from_millis(60));
        assert_eq!(expired.len(), 1);
        let delivered = &expired[0];
        assert!(delivered.is_partial);
        assert_eq!(delivered.contiguous_prefix_fragments as usize, total - 2);

        let SemanticPayload::LatentTensor {
            dims,
            dtype,
            raw_bytes,
        } = &delivered.packet.payload
        else {
            panic!("expected LatentTensor");
        };
        assert_eq!(*dims, [8, 64, 0, 0]);
        assert_eq!(*dtype, DTYPE_FP32);
        assert_eq!(raw_bytes.len(), raw_tensor.len());
        // Leading prefix bytes match bit-for-bit; missing tail bytes are zero-filled
        assert_eq!(&raw_bytes[..512], &raw_tensor[..512]);
        assert!(raw_bytes[raw_bytes.len() - 64..].iter().all(|&b| b == 0));
    }

    #[test]
    fn critical_control_frame_never_partially_delivered() {
        let payload = SemanticPayload::LatentTensor {
            dims: [1, 256, 0, 0],
            dtype: DTYPE_FP32,
            raw_bytes: Bytes::from(vec![1u8; 1024]),
        };
        let encoded = payload.encode().expect("encode");
        let frags = split_payload_into_fragments(5, &encoded, 300).expect("split");
        let total = frags.len();

        let hdr = PacketHeader::new(
            FLAG_FRAGMENTED | FLAG_CRITICAL_CONTROL,
            101,
            1,
            1_700_000_000_000,
            [0xCC; 32],
        );
        let mut reasm = ReassemblyBuffer::new(
            DeliveryPolicy::PrefixPartial {
                min_prefix_ratio: 0.25,
                assembly_timeout: Duration::from_millis(20),
            },
            16,
        );
        let t0 = Instant::now();
        for frag in frags.into_iter().take(total - 1) {
            let _ = reasm.insert(&hdr, frag, t0).expect("insert");
        }
        assert!(reasm.flush_expired(t0 + Duration::from_millis(30)).is_empty());
    }

    #[test]
    fn prefix_uep_fec_recovers_dropped_fragment_zero_and_delivers_with_tail_loss() {
        use crate::fec::{generate_prefix_fec_shards, FecConfig};
        use crate::packet::FLAG_FEC_PARITY;

        let raw_tensor: Vec<u8> = (1..=512u32)
            .flat_map(|i| (i as f32).to_le_bytes())
            .collect();
        let payload = SemanticPayload::LatentTensor {
            dims: [8, 64, 0, 0],
            dtype: DTYPE_FP32,
            raw_bytes: Bytes::from(raw_tensor.clone()),
        };
        let encoded = payload.encode().expect("encode");
        let frags = split_payload_into_fragments(77, &encoded, 300).expect("split");
        let parities =
            generate_prefix_fec_shards(77, &encoded, 300, FecConfig::new(0.5, 0.5)).expect("fec");
        assert!(frags.len() >= 8);
        assert!(parities.len() >= 2);

        let hdr = PacketHeader::new(FLAG_FRAGMENTED, 101, 1, 1_700_000_000_000, [0xDD; 32]);
        let fec_hdr = PacketHeader::new(FLAG_FEC_PARITY, 101, 2, 1_700_000_000_000, [0xDD; 32]);
        let mut reasm = ReassemblyBuffer::new(
            DeliveryPolicy::PrefixPartial {
                min_prefix_ratio: 0.5,
                assembly_timeout: Duration::from_millis(40),
            },
            16,
        );
        let t0 = Instant::now();

        // Drop leading fragments 0 and 1 AND the final tail fragment!
        for (idx, frag) in frags.iter().enumerate() {
            if idx == 0 || idx == 1 || idx == frags.len() - 1 {
                continue;
            }
            assert!(reasm.insert(&hdr, frag.clone(), t0).expect("insert").is_none());
        }
        // Deliver parity shards -> should reconstruct fragments 0 and 1 without retransmission!
        for p in &parities {
            assert!(reasm
                .insert_fec_parity(&fec_hdr, p.clone(), t0)
                .expect("parity")
                .is_none());
        }

        // After deadline, PrefixPartial delivers the recovered leading prefix cleanly!
        let delivered = reasm.flush_expired(t0 + Duration::from_millis(50));
        assert_eq!(delivered.len(), 1);
        let item = &delivered[0];
        assert!(item.is_partial);
        assert_eq!(item.fec_recovered_fragments, 2);
        assert_eq!(item.contiguous_prefix_fragments as usize, frags.len() - 1);

        let SemanticPayload::LatentTensor { raw_bytes, .. } = &item.packet.payload else {
            panic!("expected LatentTensor");
        };
        assert_eq!(&raw_bytes[..1024], &raw_tensor[..1024]);
    }

    #[test]
    fn progressive_prefix_emits_monotonic_refinements_then_complete() {
        let raw_tensor: Vec<u8> = (1..=512u32)
            .flat_map(|i| (i as f32).to_le_bytes())
            .collect();
        let payload = SemanticPayload::LatentTensor {
            dims: [8, 64, 0, 0],
            dtype: DTYPE_FP32,
            raw_bytes: Bytes::from(raw_tensor.clone()),
        };
        let encoded = payload.encode().expect("encode");
        let frags = split_payload_into_fragments(123, &encoded, 300).expect("split");
        let total = frags.len();
        assert!(total >= 8);

        let hdr = PacketHeader::new(FLAG_FRAGMENTED, 101, 1, 1_700_000_000_000, [0xEE; 32]);
        let mut reasm = ReassemblyBuffer::new(
            DeliveryPolicy::ProgressivePrefix {
                min_prefix_ratio: 0.25,
                step_ratio: 0.25,
                assembly_timeout: Duration::from_millis(100),
            },
            16,
        );
        let t0 = Instant::now();

        let mut snapshots = Vec::new();
        for frag in frags {
            if let Some(pkt) = reasm.insert(&hdr, frag, t0).expect("insert") {
                snapshots.push(pkt);
            }
        }

        // Expect >=2 intermediate partial snapshots + 1 final complete packet.
        assert!(
            snapshots.len() >= 3,
            "expected monotonic progressive snapshots + complete, got {}",
            snapshots.len()
        );
        for pair in snapshots.windows(2) {
            assert!(pair[0].is_partial);
            assert!(
                pair[1].contiguous_prefix_fragments > pair[0].contiguous_prefix_fragments,
                "prefix must grow monotonically"
            );
            assert!(pair[1].received_prefix_bytes > pair[0].received_prefix_bytes);
        }
        let final_pkt = snapshots.last().expect("final");
        assert!(!final_pkt.is_partial);
        assert_eq!(final_pkt.received_fragments, final_pkt.total_fragments);
        assert_eq!(final_pkt.packet.payload, payload);
        assert_eq!(reasm.inflight_len(), 0);
        assert_eq!(reasm.inflight_bytes(), 0);
    }

    #[test]
    fn rejects_memory_amplification_fragments_and_enforces_byte_budget() {
        let hdr = PacketHeader::new(FLAG_FRAGMENTED, 101, 1, 1_700_000_000_000, [0xFA; 32]);
        let mut reasm = ReassemblyBuffer::with_byte_budget(
            DeliveryPolicy::default(),
            64,
            MAX_FRAGMENTED_PAYLOAD_LEN,
        );
        let now = Instant::now();

        // Crafted 20-byte fragment claiming 4 GiB total_payload_len must be rejected with 0 alloc.
        let bomb = FragmentHeader {
            msg_id: 1,
            frag_idx: 0,
            frag_total: 2,
            total_payload_len: u32::MAX,
            frag_offset: 0,
        }
        .encode_chunk(b"tiny");
        assert!(reasm.insert(&hdr, bomb, now).is_err());
        assert_eq!(reasm.inflight_len(), 0);
        assert_eq!(reasm.inflight_bytes(), 0);

        // Zero total_payload_len must also be rejected.
        let zero_len = FragmentHeader {
            msg_id: 2,
            frag_idx: 0,
            frag_total: 2,
            total_payload_len: 0,
            frag_offset: 0,
        }
        .encode_chunk(b"");
        assert!(reasm.insert(&hdr, zero_len, now).is_err());

        // Aggregate byte-budget eviction: two 10 MiB partial messages cannot exceed 16 MiB budget.
        let ten_mib = 10 * 1024 * 1024u32;
        let m1 = FragmentHeader {
            msg_id: 10,
            frag_idx: 0,
            frag_total: 100,
            total_payload_len: ten_mib,
            frag_offset: 0,
        }
        .encode_chunk(b"aaaa");
        let m2 = FragmentHeader {
            msg_id: 11,
            frag_idx: 0,
            frag_total: 100,
            total_payload_len: ten_mib,
            frag_offset: 0,
        }
        .encode_chunk(b"bbbb");
        assert!(reasm.insert(&hdr, m1, now).expect("m1").is_none());
        assert_eq!(reasm.inflight_bytes(), ten_mib as usize);
        assert!(reasm
            .insert(&hdr, m2, now + Duration::from_millis(1))
            .expect("m2")
            .is_none());
        assert_eq!(reasm.inflight_len(), 1);
        assert_eq!(reasm.inflight_bytes(), ten_mib as usize);
    }
}
