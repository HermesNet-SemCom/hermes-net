//! Typestate ChaCha20-Poly1305 AEAD encryption pipeline preventing plaintext leakage.
//!
//! Wire layout strictly follows Section 3.1 of the Hermes-Net v0.1.0 specification:
//! - `0..56`   : Plaintext header (56 bytes, authenticated as AEAD AAD)
//! - `56..68`  : ChaCha20-Poly1305 nonce (12 bytes)
//! - `68..84`  : Poly1305 authentication tag (16 bytes)
//! - `84..N`   : Ciphertext (variable length)

use std::marker::PhantomData;

use bytes::{BufMut, Bytes, BytesMut};
use chacha20poly1305::aead::AeadInPlace;
use chacha20poly1305::{ChaCha20Poly1305, KeyInit, Nonce, Tag};

use crate::error::{GuardError, GuardResult};

/// Fixed size of the plaintext AAD header on the wire (`0..56`).
pub const WIRE_HEADER_LEN: usize = 56;
/// Fixed size of the ChaCha20-Poly1305 nonce (`56..68`).
pub const NONCE_LEN: usize = 12;
/// Fixed size of the Poly1305 authentication tag (`68..84`).
pub const TAG_LEN: usize = 16;
/// Minimum wire size for an encrypted packet (`header + nonce + tag = 84` bytes).
pub const MIN_ENCRYPTED_WIRE_LEN: usize = WIRE_HEADER_LEN + NONCE_LEN + TAG_LEN;

/// Marker type representing an unencrypted (plaintext) packet state.
#[derive(Debug)]
pub struct Plain;

/// Marker type representing an AEAD-encrypted and authenticated packet state.
#[derive(Debug)]
pub struct Encrypted;

/// Builds a deterministic 12-byte ChaCha20-Poly1305 nonce from a monotonic `u64` sequence number.
#[inline]
pub fn make_nonce(nonce_u64: u64) -> [u8; NONCE_LEN] {
    let mut nonce_bytes = [0u8; NONCE_LEN];
    nonce_bytes[4..12].copy_from_slice(&nonce_u64.to_be_bytes());
    nonce_bytes
}

/// Constructs a [`ChaCha20Poly1305`] cipher instance from a 32-byte symmetric key.
#[inline]
pub fn cipher_from_key(key: &[u8; 32]) -> ChaCha20Poly1305 {
    ChaCha20Poly1305::new(key.into())
}

/// Typestate-guarded packet container.
///
/// Only [`GuardedPacket<Encrypted>`] exposes wire serialization, preventing plaintext packets
/// from entering the transport layer at compile time:
///
/// ```compile_fail
/// use bytes::Bytes;
/// use hermes_net_guard::cipher::{Encrypted, GuardedPacket};
///
/// fn transmit(_pkt: GuardedPacket<Encrypted>) {}
///
/// let plain = GuardedPacket::new(vec![0u8; 56], Bytes::from_static(b"secret"));
/// transmit(plain); // Compile error: expected GuardedPacket<Encrypted>, found GuardedPacket<Plain>
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardedPacket<State> {
    /// Fixed 56-byte plaintext wire header authenticated as AEAD Additional Authenticated Data (AAD).
    pub header_bytes: Vec<u8>,
    /// 12-byte ChaCha20-Poly1305 nonce derived from `sequence_id` (populated in [`Encrypted`] state).
    pub nonce: [u8; NONCE_LEN],
    /// 16-byte Poly1305 authentication tag (populated in [`Encrypted`] state).
    pub tag: [u8; TAG_LEN],
    /// Plaintext payload in [`Plain`] state, or raw ciphertext bytes in [`Encrypted`] state.
    pub body: Bytes,
    _marker: PhantomData<State>,
}

/// Opaque compile-time Typestate wrapper around a finalized Section 3.1 encrypted wire datagram
/// (`header (56B) || nonce (12B) || tag (16B) || ciphertext`).
///
/// Can only be constructed by [`GuardedPacket::seal_aad_to_wire`], guaranteeing that plaintext
/// bytes can never enter a transport transmit boundary while requiring only **one** heap
/// allocation and zero intermediate copies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SealedWireFrame(Bytes);

impl SealedWireFrame {
    /// Consumes the frame and returns its finalized wire [`Bytes`].
    #[inline]
    pub fn into_bytes(self) -> Bytes {
        self.0
    }

    /// Borrows the finalized wire bytes.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    /// Returns the total wire length in bytes (`>= 84`).
    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` if empty (always `false` for valid frames).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl GuardedPacket<Plain> {
    /// Zero-intermediate-allocation AEAD seal directly from a stack-allocated 56-byte AAD header
    /// and payload slice into a Typestate-guaranteed [`SealedWireFrame`].
    pub fn seal_aad_to_wire(
        header_aad: &[u8; WIRE_HEADER_LEN],
        plaintext_body: &[u8],
        cipher: &ChaCha20Poly1305,
        nonce_u64: u64,
    ) -> GuardResult<SealedWireFrame> {
        Self::seal_aad_to_wire_with(
            header_aad,
            plaintext_body.len(),
            |buf| buf.put_slice(plaintext_body),
            cipher,
            nonce_u64,
        )
    }

    /// Single-allocation AEAD seal invoking `write_body` to serialize plaintext directly into the
    /// final Section 3.1 wire buffer immediately after the 84-byte `(header || nonce || tag)`
    /// prefix, then encrypting in place with ChaCha20-Poly1305.
    #[inline]
    pub fn seal_aad_to_wire_with<F>(
        header_aad: &[u8; WIRE_HEADER_LEN],
        body_len: usize,
        write_body: F,
        cipher: &ChaCha20Poly1305,
        nonce_u64: u64,
    ) -> GuardResult<SealedWireFrame>
    where
        F: FnOnce(&mut BytesMut),
    {
        let nonce_bytes = make_nonce(nonce_u64);
        let nonce = Nonce::from_slice(&nonce_bytes);

        let mut prefix = [0u8; MIN_ENCRYPTED_WIRE_LEN];
        prefix[0..WIRE_HEADER_LEN].copy_from_slice(header_aad);
        prefix[WIRE_HEADER_LEN..WIRE_HEADER_LEN + NONCE_LEN].copy_from_slice(&nonce_bytes);

        let total = MIN_ENCRYPTED_WIRE_LEN + body_len;
        let mut wire = BytesMut::with_capacity(total);
        wire.put_slice(&prefix);
        write_body(&mut wire);

        let tag_raw = cipher
            .encrypt_in_place_detached(nonce, header_aad, &mut wire[MIN_ENCRYPTED_WIRE_LEN..])
            .map_err(|e| GuardError::CryptoError(e.to_string()))?;
        wire[WIRE_HEADER_LEN + NONCE_LEN..MIN_ENCRYPTED_WIRE_LEN].copy_from_slice(&tag_raw);

        Ok(SealedWireFrame(wire.freeze()))
    }

    /// Wraps a plaintext header (AAD) and serialized payload into a `Plain` guarded packet.
    pub fn new(header_bytes: Vec<u8>, plaintext_payload: Bytes) -> Self {
        Self {
            header_bytes,
            nonce: [0u8; NONCE_LEN],
            tag: [0u8; TAG_LEN],
            body: plaintext_payload,
            _marker: PhantomData,
        }
    }

    /// Encrypts the plaintext payload in-place with ChaCha20-Poly1305 using `header_bytes` as AAD,
    /// transitioning the typestate from [`Plain`] to [`Encrypted`] with detached Poly1305 tag
    /// generation (avoiding append-and-truncate buffer copies).
    pub fn encrypt(
        self,
        cipher: &ChaCha20Poly1305,
        nonce_u64: u64,
    ) -> GuardResult<GuardedPacket<Encrypted>> {
        let nonce_bytes = make_nonce(nonce_u64);
        let nonce = Nonce::from_slice(&nonce_bytes);

        let mut ct = self.body.to_vec();
        let tag_raw = cipher
            .encrypt_in_place_detached(nonce, &self.header_bytes, &mut ct)
            .map_err(|e| GuardError::CryptoError(e.to_string()))?;

        let mut tag = [0u8; TAG_LEN];
        tag.copy_from_slice(&tag_raw);

        Ok(GuardedPacket {
            header_bytes: self.header_bytes,
            nonce: nonce_bytes,
            tag,
            body: Bytes::from(ct),
            _marker: PhantomData,
        })
    }

    /// Fast-path single-allocation seal: encrypts in-place directly into the exact Section 3.1
    /// wire layout (`header (56B) || nonce (12B) || tag (16B) || ciphertext`), eliminating the
    /// intermediate ciphertext allocation otherwise required before [`GuardedPacket::to_wire_bytes`].
    pub fn encrypt_to_wire(
        self,
        cipher: &ChaCha20Poly1305,
        nonce_u64: u64,
    ) -> GuardResult<Bytes> {
        if self.header_bytes.len() != WIRE_HEADER_LEN {
            return Err(GuardError::InvalidFrame(format!(
                "expected {WIRE_HEADER_LEN}-byte header, got {}",
                self.header_bytes.len()
            )));
        }

        let nonce_bytes = make_nonce(nonce_u64);
        let nonce = Nonce::from_slice(&nonce_bytes);

        let total = MIN_ENCRYPTED_WIRE_LEN + self.body.len();
        let mut wire = BytesMut::with_capacity(total);
        wire.put_slice(&self.header_bytes);
        wire.put_slice(&nonce_bytes);
        wire.put_slice(&[0u8; TAG_LEN]); // placeholder for detached Poly1305 tag
        wire.put_slice(&self.body);

        let tag_raw = cipher
            .encrypt_in_place_detached(
                nonce,
                &self.header_bytes,
                &mut wire[MIN_ENCRYPTED_WIRE_LEN..],
            )
            .map_err(|e| GuardError::CryptoError(e.to_string()))?;
        wire[WIRE_HEADER_LEN + NONCE_LEN..MIN_ENCRYPTED_WIRE_LEN].copy_from_slice(&tag_raw);

        Ok(wire.freeze())
    }
}

impl GuardedPacket<Encrypted> {
    /// Zero-allocation in-place AEAD verification and decryption when `wire` is uniquely owned
    /// (the common path on live UDP/QUIC/SHM receives), transparently falling back to
    /// [`Self::decrypt_from_wire`] if `wire` has additional shared references.
    pub fn decrypt_wire_bytes(
        wire: Bytes,
        cipher: &ChaCha20Poly1305,
        nonce_u64: u64,
    ) -> GuardResult<Bytes> {
        if wire.len() < MIN_ENCRYPTED_WIRE_LEN {
            return Err(GuardError::InvalidFrame(format!(
                "wire packet too short: expected >= {MIN_ENCRYPTED_WIRE_LEN} bytes, got {}",
                wire.len()
            )));
        }
        let expected_nonce = make_nonce(nonce_u64);
        if &wire[WIRE_HEADER_LEN..WIRE_HEADER_LEN + NONCE_LEN] != expected_nonce.as_slice() {
            return Err(GuardError::CryptoError(
                "nonce mismatch against header sequence_id".to_string(),
            ));
        }

        match wire.try_into_mut() {
            Ok(mut buf) => {
                let (meta, ciphertext) = buf.split_at_mut(MIN_ENCRYPTED_WIRE_LEN);
                let header_aad = &meta[0..WIRE_HEADER_LEN];
                let nonce = Nonce::from_slice(&meta[WIRE_HEADER_LEN..WIRE_HEADER_LEN + NONCE_LEN]);
                let tag = Tag::from_slice(
                    &meta[WIRE_HEADER_LEN + NONCE_LEN..WIRE_HEADER_LEN + NONCE_LEN + TAG_LEN],
                );
                cipher
                    .decrypt_in_place_detached(nonce, header_aad, ciphertext, tag)
                    .map_err(|e| GuardError::CryptoError(e.to_string()))?;
                Ok(buf.freeze().slice(MIN_ENCRYPTED_WIRE_LEN..))
            }
            Err(shared) => Self::decrypt_from_wire(&shared, cipher, nonce_u64),
        }
    }

    /// Single-allocation fast-path AEAD verification and decryption directly from a raw Section 3.1
    /// wire buffer (`header (56B) || nonce (12B) || tag (16B) || ciphertext`), avoiding allocating
    /// a separate header `Vec<u8>`.
    pub fn decrypt_from_wire(
        wire: &[u8],
        cipher: &ChaCha20Poly1305,
        nonce_u64: u64,
    ) -> GuardResult<Bytes> {
        if wire.len() < MIN_ENCRYPTED_WIRE_LEN {
            return Err(GuardError::InvalidFrame(format!(
                "wire packet too short: expected >= {MIN_ENCRYPTED_WIRE_LEN} bytes, got {}",
                wire.len()
            )));
        }
        let expected_nonce = make_nonce(nonce_u64);
        let wire_nonce = &wire[WIRE_HEADER_LEN..WIRE_HEADER_LEN + NONCE_LEN];
        if wire_nonce != expected_nonce {
            return Err(GuardError::CryptoError(
                "nonce mismatch against header sequence_id".to_string(),
            ));
        }

        let header_aad = &wire[0..WIRE_HEADER_LEN];
        let nonce = Nonce::from_slice(wire_nonce);
        let tag = Tag::from_slice(
            &wire[WIRE_HEADER_LEN + NONCE_LEN..WIRE_HEADER_LEN + NONCE_LEN + TAG_LEN],
        );

        let mut plaintext = wire[MIN_ENCRYPTED_WIRE_LEN..].to_vec();
        cipher
            .decrypt_in_place_detached(nonce, header_aad, &mut plaintext, tag)
            .map_err(|e| GuardError::CryptoError(e.to_string()))?;
        Ok(Bytes::from(plaintext))
    }

    /// Authenticates and decrypts the ciphertext + detached Poly1305 tag in-place using
    /// `header_bytes` as AAD, transitioning the typestate from [`Encrypted`] to [`Plain`].
    pub fn decrypt(
        self,
        cipher: &ChaCha20Poly1305,
        nonce_u64: u64,
    ) -> GuardResult<GuardedPacket<Plain>> {
        let expected_nonce = make_nonce(nonce_u64);
        if self.nonce != expected_nonce {
            return Err(GuardError::CryptoError(
                "nonce mismatch against header sequence_id".to_string(),
            ));
        }
        let nonce = Nonce::from_slice(&self.nonce);
        let tag = Tag::from_slice(&self.tag);

        let mut plaintext = self.body.to_vec();
        cipher
            .decrypt_in_place_detached(nonce, &self.header_bytes, &mut plaintext, tag)
            .map_err(|e| GuardError::CryptoError(e.to_string()))?;

        Ok(GuardedPacket {
            header_bytes: self.header_bytes,
            nonce: [0u8; NONCE_LEN],
            tag: [0u8; TAG_LEN],
            body: Bytes::from(plaintext),
            _marker: PhantomData,
        })
    }

    /// Serializes this encrypted packet into the exact Section 3.1 wire format:
    /// `header (56B) || nonce (12B) || tag (16B) || ciphertext (N-84B)`.
    pub fn to_wire_bytes(&self) -> GuardResult<Bytes> {
        if self.header_bytes.len() != WIRE_HEADER_LEN {
            return Err(GuardError::InvalidFrame(format!(
                "expected {WIRE_HEADER_LEN}-byte header, got {}",
                self.header_bytes.len()
            )));
        }

        let total = MIN_ENCRYPTED_WIRE_LEN + self.body.len();
        let mut buf = BytesMut::with_capacity(total);
        buf.put_slice(&self.header_bytes);
        buf.put_slice(&self.nonce);
        buf.put_slice(&self.tag);
        buf.put_slice(&self.body);
        Ok(buf.freeze())
    }

    /// Parses an encrypted packet from raw wire bytes following the Section 3.1 layout.
    ///
    /// Note: authenticity is not verified until [`Self::decrypt`] succeeds.
    pub fn from_wire_bytes(raw: Bytes) -> GuardResult<Self> {
        if raw.len() < MIN_ENCRYPTED_WIRE_LEN {
            return Err(GuardError::InvalidFrame(format!(
                "wire packet too short: expected >= {MIN_ENCRYPTED_WIRE_LEN} bytes, got {}",
                raw.len()
            )));
        }

        let header_bytes = raw[0..WIRE_HEADER_LEN].to_vec();

        let mut nonce = [0u8; NONCE_LEN];
        nonce.copy_from_slice(&raw[WIRE_HEADER_LEN..WIRE_HEADER_LEN + NONCE_LEN]);

        let mut tag = [0u8; TAG_LEN];
        tag.copy_from_slice(
            &raw[WIRE_HEADER_LEN + NONCE_LEN..WIRE_HEADER_LEN + NONCE_LEN + TAG_LEN],
        );

        let body = raw.slice(MIN_ENCRYPTED_WIRE_LEN..);

        Ok(Self {
            header_bytes,
            nonce,
            tag,
            body,
            _marker: PhantomData,
        })
    }
}

#[cfg(test)]
mod tests {
    use rand::Rng;

    use super::*;

    fn sample_cipher() -> ChaCha20Poly1305 {
        cipher_from_key(&[0x42u8; 32])
    }

    #[test]
    fn encrypt_decrypt_roundtrip_and_wire_offsets() {
        let cipher = sample_cipher();
        let header = vec![0xAAu8; WIRE_HEADER_LEN];
        let payload = Bytes::from_static(b"semantic-latent-vector-payload");
        let seq = 7u64;

        let plain = GuardedPacket::new(header.clone(), payload.clone());
        let encrypted = plain.encrypt(&cipher, seq).expect("encrypt");

        assert_eq!(encrypted.nonce, make_nonce(seq));
        assert_eq!(encrypted.body.len(), payload.len());
        assert_ne!(encrypted.body, payload);

        let wire = encrypted.to_wire_bytes().expect("wire encode");
        assert_eq!(wire.len(), MIN_ENCRYPTED_WIRE_LEN + payload.len());
        assert_eq!(&wire[0..56], header.as_slice());
        assert_eq!(&wire[56..68], &make_nonce(seq));
        assert_eq!(&wire[68..84], &encrypted.tag);
        assert_eq!(&wire[84..], encrypted.body.as_ref());

        let parsed = GuardedPacket::<Encrypted>::from_wire_bytes(wire).expect("wire decode");
        let decrypted = parsed.decrypt(&cipher, seq).expect("decrypt");
        assert_eq!(decrypted.header_bytes, header);
        assert_eq!(decrypted.body, payload);
    }

    #[test]
    fn random_single_byte_tampering_is_intercepted_by_poly1305() {
        let cipher = sample_cipher();
        let header = vec![0x11u8; WIRE_HEADER_LEN];
        let payload = Bytes::from(vec![0x55u8; 512]);
        let seq = 12345u64;

        let encrypted = GuardedPacket::new(header, payload)
            .encrypt(&cipher, seq)
            .expect("encrypt");
        let wire = encrypted.to_wire_bytes().expect("wire");

        let mut rng = rand::thread_rng();
        // Test 100 random single-byte bit-flips across header (AAD), nonce, tag, and ciphertext
        for _ in 0..100 {
            let mut corrupted = wire.to_vec();
            let pos = rng.gen_range(0..corrupted.len());
            let mask = 1u8 << rng.gen_range(0..8);
            corrupted[pos] ^= mask;

            let parsed =
                GuardedPacket::<Encrypted>::from_wire_bytes(Bytes::from(corrupted)).expect("parse");
            assert!(
                parsed.decrypt(&cipher, seq).is_err(),
                "tampering at byte {pos} was NOT rejected"
            );
        }
    }
}
