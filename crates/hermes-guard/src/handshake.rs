//! Forward-secret X25519 ECDH + HKDF-SHA256 session negotiation, Ed25519-authenticated
//! handshake messages, and semantic knowledge-base / codebook alignment verification.

use hkdf::Hkdf;
use rand::rngs::OsRng;
use sha2::{Digest, Sha256};
use x25519_dalek::{EphemeralSecret, PublicKey};
use zeroize::Zeroize;

use crate::error::{GuardError, GuardResult};
use crate::identity::{NodeIdentity, PUBLIC_KEY_LEN, SIGNATURE_LEN};

/// Domain separation label for legacy v1 Ed25519 signatures over handshake key shares (105 bytes).
const HANDSHAKE_SIG_DOMAIN_V1: &[u8] = b"hermes-net-handshake-v1";
/// Domain separation label for extended v2 Ed25519 signatures binding a [`SemanticProfile`] (147 bytes).
const HANDSHAKE_SIG_DOMAIN_V2: &[u8] = b"hermes-net-handshake-v2";
/// HKDF info label for the initiator-to-responder symmetric key.
const HKDF_SEND_INFO: &[u8] = b"hermes-send-key";
/// HKDF info label for the responder-to-initiator symmetric key.
const HKDF_RECV_INFO: &[u8] = b"hermes-recv-key";

/// Compact serialized size of [`SemanticProfile`]:
/// `kb_hash (32) + codebook_version (4) + ontology_id (4) + feature_dim (2) = 42 bytes`.
pub const SEMANTIC_PROFILE_LEN: usize = 32 + 4 + 4 + 2;

/// Compact serialized size of a legacy v1 [`SignedHandshakeMessage`] without a [`SemanticProfile`]:
/// `ephemeral_pubkey (32) + timestamp_ms (8) + is_initiator (1) + signature (64) = 105 bytes`.
pub const HANDSHAKE_MSG_LEN: usize = 32 + 8 + 1 + SIGNATURE_LEN;

/// Compact serialized size of an extended v2 [`SignedHandshakeMessage`] with a [`SemanticProfile`]:
/// `105 + 42 = 147 bytes`.
pub const HANDSHAKE_EXT_MSG_LEN: usize = HANDSHAKE_MSG_LEN + SEMANTIC_PROFILE_LEN;

/// Authenticated semantic knowledge-base / codebook metadata advertised during handshake.
///
/// Inspired by **MetaCom** (online evolving discrete codebooks $\mathcal{C}^{(t)}$) and
/// **Semantic Channel Theory** (Broadcast Semantic Bottleneck Theorem: KB/vocabulary mismatch
/// caps semantic fidelity even over noiseless links), this compact 42-byte descriptor lets
/// peers detect version drift or ontology incompatibility before exchanging latent tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SemanticProfile {
    /// SHA-256 digest of the node's shared knowledge base, discrete codebook, or encoder checkpoint.
    pub kb_hash: [u8; 32],
    /// Monotonically increasing codebook or knowledge-base epoch version.
    pub codebook_version: u32,
    /// Semantic ontology / encoder architecture family identifier.
    pub ontology_id: u32,
    /// Expected latent/token feature dimension (`0` means dynamic/unspecified).
    pub feature_dim: u16,
}

impl SemanticProfile {
    /// Creates a [`SemanticProfile`] from an explicit 32-byte knowledge-base hash and metadata.
    pub const fn new(
        kb_hash: [u8; 32],
        codebook_version: u32,
        ontology_id: u32,
        feature_dim: u16,
    ) -> Self {
        Self {
            kb_hash,
            codebook_version,
            ontology_id,
            feature_dim,
        }
    }

    /// Computes a deterministic SHA-256 `kb_hash` directly from raw codebook / knowledge-base bytes.
    pub fn from_codebook_bytes(
        codebook_bytes: &[u8],
        codebook_version: u32,
        ontology_id: u32,
        feature_dim: u16,
    ) -> Self {
        let digest = Sha256::digest(codebook_bytes);
        let mut kb_hash = [0u8; 32];
        kb_hash.copy_from_slice(&digest);
        Self {
            kb_hash,
            codebook_version,
            ontology_id,
            feature_dim,
        }
    }

    /// Encodes the profile into a compact 42-byte big-endian buffer.
    pub fn encode(&self) -> [u8; SEMANTIC_PROFILE_LEN] {
        let mut out = [0u8; SEMANTIC_PROFILE_LEN];
        out[0..32].copy_from_slice(&self.kb_hash);
        out[32..36].copy_from_slice(&self.codebook_version.to_be_bytes());
        out[36..40].copy_from_slice(&self.ontology_id.to_be_bytes());
        out[40..42].copy_from_slice(&self.feature_dim.to_be_bytes());
        out
    }

    /// Decodes a 42-byte big-endian [`SemanticProfile`].
    pub fn decode(bytes: &[u8]) -> GuardResult<Self> {
        if bytes.len() != SEMANTIC_PROFILE_LEN {
            return Err(GuardError::InvalidFrame(format!(
                "expected {SEMANTIC_PROFILE_LEN} semantic profile bytes, got {}",
                bytes.len()
            )));
        }
        let mut kb_hash = [0u8; 32];
        kb_hash.copy_from_slice(&bytes[0..32]);
        let codebook_version = u32::from_be_bytes(bytes[32..36].try_into().expect("4 bytes"));
        let ontology_id = u32::from_be_bytes(bytes[36..40].try_into().expect("4 bytes"));
        let feature_dim = u16::from_be_bytes(bytes[40..42].try_into().expect("2 bytes"));
        Ok(Self {
            kb_hash,
            codebook_version,
            ontology_id,
            feature_dim,
        })
    }
}

/// Result of comparing local and remote [`SemanticProfile`] metadata during handshake.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum AlignmentStatus {
    /// Both peers advertised compatible ontologies, identical `kb_hash`, identical
    /// `codebook_version`, and compatible `feature_dim` (equal or either is `0`).
    Aligned,
    /// Both peers share the same `ontology_id` and compatible `feature_dim`, but their
    /// `codebook_version` or `kb_hash` has drifted (e.g., mid-evolution MetaCom codebook).
    VersionDrift {
        /// Local node's advertised `codebook_version`.
        local_version: u32,
        /// Remote peer's advertised `codebook_version`.
        remote_version: u32,
    },
    /// Peers advertise incompatible `ontology_id` or conflicting non-zero `feature_dim` values.
    OntologyMismatch {
        /// Local node's advertised `ontology_id`.
        local_ontology: u32,
        /// Remote peer's advertised `ontology_id`.
        remote_ontology: u32,
    },
    /// At least one peer did not advertise a [`SemanticProfile`] (e.g., legacy `v0.1`–`v0.3` peer).
    LegacyUnadvertised,
}

impl AlignmentStatus {
    /// Evaluates semantic alignment between an optional local profile and optional remote profile.
    pub fn evaluate(local: Option<&SemanticProfile>, remote: Option<&SemanticProfile>) -> Self {
        let (Some(l), Some(r)) = (local, remote) else {
            return Self::LegacyUnadvertised;
        };

        let dim_compatible = l.feature_dim == 0 || r.feature_dim == 0 || l.feature_dim == r.feature_dim;
        if l.ontology_id != r.ontology_id || !dim_compatible {
            return Self::OntologyMismatch {
                local_ontology: l.ontology_id,
                remote_ontology: r.ontology_id,
            };
        }

        if l.kb_hash == r.kb_hash && l.codebook_version == r.codebook_version {
            Self::Aligned
        } else {
            Self::VersionDrift {
                local_version: l.codebook_version,
                remote_version: r.codebook_version,
            }
        }
    }

    /// Returns `true` if the peers are fully aligned (`AlignmentStatus::Aligned`).
    #[inline]
    pub const fn is_aligned(self) -> bool {
        matches!(self, Self::Aligned)
    }
}

/// Configurable handshake gate governing how a node handles semantic alignment outcomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum AlignmentPolicy {
    /// Accept all cryptographically authenticated peers, logging drift/mismatch and exposing
    /// [`AlignmentStatus`] for upper-layer inspection (default; preserves full backward compatibility).
    #[default]
    WarnAndAllow,
    /// Accept [`AlignmentStatus::Aligned`] and [`AlignmentStatus::VersionDrift`]; reject
    /// [`AlignmentStatus::OntologyMismatch`] and [`AlignmentStatus::LegacyUnadvertised`].
    OntologyMatchOnly,
    /// Accept only [`AlignmentStatus::Aligned`]; reject any version drift, ontology mismatch,
    /// or unadvertised legacy peer.
    StrictMatch,
}

impl AlignmentPolicy {
    /// Returns `true` if `status` is permitted to establish or retain a session under this policy.
    #[inline]
    pub const fn allows(self, status: AlignmentStatus) -> bool {
        match self {
            Self::WarnAndAllow => true,
            Self::OntologyMatchOnly => matches!(
                status,
                AlignmentStatus::Aligned | AlignmentStatus::VersionDrift { .. }
            ),
            Self::StrictMatch => matches!(status, AlignmentStatus::Aligned),
        }
    }
}

/// Directional ChaCha20-Poly1305 session keys derived from an X25519 handshake.
///
/// Raw symmetric key bytes are automatically zeroized from memory on [`Drop`].
#[derive(Clone, PartialEq, Eq)]
pub struct SessionKeys {
    /// 256-bit symmetric AEAD key used for encrypting outbound packets to this peer.
    pub send_key: [u8; 32],
    /// 256-bit symmetric AEAD key used for decrypting inbound packets from this peer.
    pub recv_key: [u8; 32],
}

impl Drop for SessionKeys {
    fn drop(&mut self) {
        self.send_key.zeroize();
        self.recv_key.zeroize();
    }
}

impl std::fmt::Debug for SessionKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionKeys").finish_non_exhaustive()
    }
}

/// Ephemeral X25519 key exchange state providing Perfect Forward Secrecy (PFS).
pub struct HandshakeSession {
    secret: EphemeralSecret,
    /// Ephemeral 32-byte X25519 public key advertised to the peer during handshake.
    pub public_key: PublicKey,
}

impl Default for HandshakeSession {
    fn default() -> Self {
        Self::new()
    }
}

impl HandshakeSession {
    /// Creates a new ephemeral X25519 handshake session using OS randomness.
    pub fn new() -> Self {
        let secret = EphemeralSecret::random_from_rng(OsRng);
        let public_key = PublicKey::from(&secret);
        Self { secret, public_key }
    }

    /// Returns the 32-byte raw X25519 ephemeral public key.
    pub fn public_key_bytes(&self) -> [u8; 32] {
        *self.public_key.as_bytes()
    }

    /// Produces a legacy 105-byte Ed25519-authenticated handshake payload binding this ephemeral
    /// X25519 public key to the node's long-term identity.
    pub fn create_signed_message(
        &self,
        identity: &NodeIdentity,
        timestamp_ms: u64,
        is_initiator: bool,
    ) -> SignedHandshakeMessage {
        SignedHandshakeMessage::sign(
            identity,
            self.public_key_bytes(),
            timestamp_ms,
            is_initiator,
        )
    }

    /// Produces an Ed25519-authenticated handshake payload optionally binding a
    /// [`SemanticProfile`] (147 bytes when `Some`, legacy 105 bytes when `None`).
    pub fn create_signed_message_with_profile(
        &self,
        identity: &NodeIdentity,
        timestamp_ms: u64,
        is_initiator: bool,
        semantic_profile: Option<SemanticProfile>,
    ) -> SignedHandshakeMessage {
        SignedHandshakeMessage::sign_with_profile(
            identity,
            self.public_key_bytes(),
            timestamp_ms,
            is_initiator,
            semantic_profile,
        )
    }

    /// Derives directional `(send_key, recv_key)` using X25519 ECDH and HKDF-SHA256.
    pub fn derive_keys(self, peer_public: &PublicKey, is_initiator: bool) -> ([u8; 32], [u8; 32]) {
        let keys = self
            .try_derive_keys(peer_public, is_initiator)
            .expect("valid contributory X25519 peer public key and 32-byte HKDF expansion");
        (keys.send_key, keys.recv_key)
    }

    /// Fallible variant of [`Self::derive_keys`] that rejects non-contributory / low-order points.
    pub fn try_derive_keys(
        self,
        peer_public: &PublicKey,
        is_initiator: bool,
    ) -> GuardResult<SessionKeys> {
        let shared_secret = self.secret.diffie_hellman(peer_public);
        if !shared_secret.was_contributory() {
            return Err(GuardError::KeyDerivationError(
                "non-contributory X25519 shared secret".to_string(),
            ));
        }

        let hk = Hkdf::<Sha256>::new(None, shared_secret.as_bytes());

        let mut send_key = [0u8; 32];
        let mut recv_key = [0u8; 32];

        if is_initiator {
            hk.expand(HKDF_SEND_INFO, &mut send_key)
                .map_err(|e| GuardError::KeyDerivationError(e.to_string()))?;
            hk.expand(HKDF_RECV_INFO, &mut recv_key)
                .map_err(|e| GuardError::KeyDerivationError(e.to_string()))?;
        } else {
            hk.expand(HKDF_RECV_INFO, &mut send_key)
                .map_err(|e| GuardError::KeyDerivationError(e.to_string()))?;
            hk.expand(HKDF_SEND_INFO, &mut recv_key)
                .map_err(|e| GuardError::KeyDerivationError(e.to_string()))?;
        }

        Ok(SessionKeys { send_key, recv_key })
    }
}

/// Authenticated handshake key-share message signed by the sender's Ed25519 identity.
///
/// Supports both legacy `v0.1`–`v0.3` 105-byte frames (`semantic_profile: None`) and extended
/// `v0.4+` 147-byte frames (`semantic_profile: Some(...)`) with cryptographic domain separation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignedHandshakeMessage {
    /// Sender's ephemeral 32-byte X25519 public key for this session.
    pub ephemeral_pubkey: [u8; 32],
    /// Handshake creation timestamp in UNIX milliseconds (bound under the signature).
    pub timestamp_ms: u64,
    /// Advisory role hint indicating whether the sender initiated the dial.
    pub is_initiator: bool,
    /// Optional authenticated semantic knowledge-base / codebook profile (`v0.4+` extension).
    pub semantic_profile: Option<SemanticProfile>,
    /// 64-byte Ed25519 signature covering the domain-separated handshake transcript.
    pub signature: [u8; SIGNATURE_LEN],
}

impl SignedHandshakeMessage {
    fn build_transcript(
        node_id: &[u8; PUBLIC_KEY_LEN],
        ephemeral_pubkey: &[u8; 32],
        timestamp_ms: u64,
        is_initiator: bool,
        semantic_profile: Option<&SemanticProfile>,
    ) -> Vec<u8> {
        match semantic_profile {
            None => {
                let mut buf =
                    Vec::with_capacity(HANDSHAKE_SIG_DOMAIN_V1.len() + 32 + 32 + 8 + 1);
                buf.extend_from_slice(HANDSHAKE_SIG_DOMAIN_V1);
                buf.extend_from_slice(node_id);
                buf.extend_from_slice(ephemeral_pubkey);
                buf.extend_from_slice(&timestamp_ms.to_be_bytes());
                buf.push(u8::from(is_initiator));
                buf
            }
            Some(profile) => {
                let mut buf = Vec::with_capacity(
                    HANDSHAKE_SIG_DOMAIN_V2.len() + 32 + 32 + 8 + 1 + SEMANTIC_PROFILE_LEN,
                );
                buf.extend_from_slice(HANDSHAKE_SIG_DOMAIN_V2);
                buf.extend_from_slice(node_id);
                buf.extend_from_slice(ephemeral_pubkey);
                buf.extend_from_slice(&timestamp_ms.to_be_bytes());
                buf.push(u8::from(is_initiator));
                buf.extend_from_slice(&profile.encode());
                buf
            }
        }
    }

    /// Creates and signs a legacy 105-byte handshake message with `identity`.
    pub fn sign(
        identity: &NodeIdentity,
        ephemeral_pubkey: [u8; 32],
        timestamp_ms: u64,
        is_initiator: bool,
    ) -> Self {
        Self::sign_with_profile(identity, ephemeral_pubkey, timestamp_ms, is_initiator, None)
    }

    /// Creates and signs a handshake message optionally binding a [`SemanticProfile`].
    pub fn sign_with_profile(
        identity: &NodeIdentity,
        ephemeral_pubkey: [u8; 32],
        timestamp_ms: u64,
        is_initiator: bool,
        semantic_profile: Option<SemanticProfile>,
    ) -> Self {
        let transcript = Self::build_transcript(
            &identity.node_id(),
            &ephemeral_pubkey,
            timestamp_ms,
            is_initiator,
            semantic_profile.as_ref(),
        );
        let sig = identity.sign(&transcript);
        Self {
            ephemeral_pubkey,
            timestamp_ms,
            is_initiator,
            semantic_profile,
            signature: sig.to_bytes(),
        }
    }

    /// Verifies the Ed25519 signature against `peer_node_id` and returns the peer's X25519 key.
    pub fn verify(&self, peer_node_id: &[u8; PUBLIC_KEY_LEN]) -> GuardResult<PublicKey> {
        let transcript = Self::build_transcript(
            peer_node_id,
            &self.ephemeral_pubkey,
            self.timestamp_ms,
            self.is_initiator,
            self.semantic_profile.as_ref(),
        );
        if !NodeIdentity::verify_bytes(peer_node_id, &transcript, &self.signature) {
            return Err(GuardError::InvalidSignature);
        }
        Ok(PublicKey::from(self.ephemeral_pubkey))
    }

    /// Encodes the handshake message into a compact big-endian buffer (`105` bytes for legacy
    /// messages without a profile, or `147` bytes when `semantic_profile` is present).
    pub fn encode(&self) -> Vec<u8> {
        match &self.semantic_profile {
            None => {
                let mut out = Vec::with_capacity(HANDSHAKE_MSG_LEN);
                out.extend_from_slice(&self.ephemeral_pubkey);
                out.extend_from_slice(&self.timestamp_ms.to_be_bytes());
                out.push(u8::from(self.is_initiator));
                out.extend_from_slice(&self.signature);
                out
            }
            Some(profile) => {
                let mut out = Vec::with_capacity(HANDSHAKE_EXT_MSG_LEN);
                out.extend_from_slice(&self.ephemeral_pubkey);
                out.extend_from_slice(&self.timestamp_ms.to_be_bytes());
                out.push(u8::from(self.is_initiator));
                out.extend_from_slice(&profile.encode());
                out.extend_from_slice(&self.signature);
                out
            }
        }
    }

    /// Decodes either a legacy 105-byte or extended 147-byte big-endian handshake message.
    pub fn decode(bytes: &[u8]) -> GuardResult<Self> {
        if bytes.len() != HANDSHAKE_MSG_LEN && bytes.len() != HANDSHAKE_EXT_MSG_LEN {
            return Err(GuardError::InvalidFrame(format!(
                "expected {HANDSHAKE_MSG_LEN} or {HANDSHAKE_EXT_MSG_LEN} handshake bytes, got {}",
                bytes.len()
            )));
        }
        let mut ephemeral_pubkey = [0u8; 32];
        ephemeral_pubkey.copy_from_slice(&bytes[0..32]);

        let timestamp_ms = u64::from_be_bytes(bytes[32..40].try_into().expect("8 bytes"));
        let is_initiator = match bytes[40] {
            0 => false,
            1 => true,
            other => {
                return Err(GuardError::InvalidFrame(format!(
                    "invalid initiator role byte: {other}"
                )))
            }
        };

        let (semantic_profile, sig_offset) = if bytes.len() == HANDSHAKE_EXT_MSG_LEN {
            let profile = SemanticProfile::decode(&bytes[41..41 + SEMANTIC_PROFILE_LEN])?;
            (Some(profile), 41 + SEMANTIC_PROFILE_LEN)
        } else {
            (None, 41)
        };

        let mut signature = [0u8; SIGNATURE_LEN];
        signature.copy_from_slice(&bytes[sig_offset..sig_offset + SIGNATURE_LEN]);

        Ok(Self {
            ephemeral_pubkey,
            timestamp_ms,
            is_initiator,
            semantic_profile,
            signature,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initiator_and_responder_derive_matching_directional_keys() {
        let alice = HandshakeSession::new();
        let bob = HandshakeSession::new();

        let alice_pub = alice.public_key;
        let bob_pub = bob.public_key;

        let (alice_send, alice_recv) = alice.derive_keys(&bob_pub, true);
        let (bob_send, bob_recv) = bob.derive_keys(&alice_pub, false);

        assert_eq!(alice_send, bob_recv);
        assert_eq!(alice_recv, bob_send);
        assert_ne!(alice_send, alice_recv);
    }

    #[test]
    fn forward_secrecy_produces_distinct_session_keys() {
        let s1_a = HandshakeSession::new();
        let s1_b = HandshakeSession::new();
        let p1_b = s1_b.public_key;
        let (k1_send, _) = s1_a.derive_keys(&p1_b, true);

        let s2_a = HandshakeSession::new();
        let s2_b = HandshakeSession::new();
        let p2_b = s2_b.public_key;
        let (k2_send, _) = s2_a.derive_keys(&p2_b, true);

        assert_ne!(k1_send, k2_send);
    }

    #[test]
    fn rejects_low_order_point() {
        let session = HandshakeSession::new();
        let zero_pub = PublicKey::from([0u8; 32]);
        let err = session.try_derive_keys(&zero_pub, true).unwrap_err();
        assert!(matches!(err, GuardError::KeyDerivationError(_)));
    }

    #[test]
    fn signed_handshake_message_roundtrip_and_mitm_rejection() {
        let alice_id = NodeIdentity::generate();
        let alice_hs = HandshakeSession::new();

        let msg = alice_hs.create_signed_message(&alice_id, 1_700_000_000_000, true);
        let encoded = msg.encode();
        let decoded = SignedHandshakeMessage::decode(&encoded).expect("decode");

        let verified_pub = decoded.verify(&alice_id.node_id()).expect("valid sig");
        assert_eq!(verified_pub.as_bytes(), alice_hs.public_key.as_bytes());

        // MITM substitutes the ephemeral public key without Alice's private Ed25519 key
        let mut tampered = decoded.clone();
        tampered.ephemeral_pubkey[0] ^= 0xFF;
        assert!(matches!(
            tampered.verify(&alice_id.node_id()),
            Err(GuardError::InvalidSignature)
        ));

        // Wrong peer identity fails verification
        let mallory_id = NodeIdentity::generate();
        assert!(matches!(
            decoded.verify(&mallory_id.node_id()),
            Err(GuardError::InvalidSignature)
        ));
    }

    #[test]
    fn extended_handshake_with_semantic_profile_roundtrip_and_tamper_rejection() {
        let alice_id = NodeIdentity::generate();
        let alice_hs = HandshakeSession::new();
        let profile = SemanticProfile::from_codebook_bytes(b"metacom-codebook-v3", 3, 7001, 512);

        let msg = alice_hs.create_signed_message_with_profile(
            &alice_id,
            1_700_000_000_123,
            true,
            Some(profile),
        );
        let encoded = msg.encode();
        assert_eq!(encoded.len(), HANDSHAKE_EXT_MSG_LEN);

        let decoded = SignedHandshakeMessage::decode(&encoded).expect("decode v2");
        assert_eq!(decoded.semantic_profile, Some(profile));
        let verified_pub = decoded.verify(&alice_id.node_id()).expect("valid v2 sig");
        assert_eq!(verified_pub.as_bytes(), alice_hs.public_key.as_bytes());

        // Tampering with codebook_version breaks Ed25519 signature verification
        let mut tampered_ver = decoded.clone();
        tampered_ver.semantic_profile.as_mut().unwrap().codebook_version += 1;
        assert!(matches!(
            tampered_ver.verify(&alice_id.node_id()),
            Err(GuardError::InvalidSignature)
        ));

        // Tampering with kb_hash breaks Ed25519 signature verification
        let mut tampered_hash = decoded.clone();
        tampered_hash.semantic_profile.as_mut().unwrap().kb_hash[0] ^= 0x01;
        assert!(matches!(
            tampered_hash.verify(&alice_id.node_id()),
            Err(GuardError::InvalidSignature)
        ));

        // Stripping the semantic profile (downgrade attack) fails domain separation
        let mut stripped = decoded;
        stripped.semantic_profile = None;
        assert!(matches!(
            stripped.verify(&alice_id.node_id()),
            Err(GuardError::InvalidSignature)
        ));
    }

    #[test]
    fn alignment_status_and_policy_matrix() {
        let p_v1 = SemanticProfile::from_codebook_bytes(b"cb-v1", 1, 42, 256);
        let p_v1_dyn = SemanticProfile::from_codebook_bytes(b"cb-v1", 1, 42, 0);
        let p_v2 = SemanticProfile::from_codebook_bytes(b"cb-v2", 2, 42, 256);
        let p_other_ont = SemanticProfile::from_codebook_bytes(b"cb-v1", 1, 99, 256);
        let p_other_dim = SemanticProfile::from_codebook_bytes(b"cb-v1", 1, 42, 512);

        assert_eq!(
            AlignmentStatus::evaluate(Some(&p_v1), Some(&p_v1)),
            AlignmentStatus::Aligned
        );
        assert_eq!(
            AlignmentStatus::evaluate(Some(&p_v1), Some(&p_v1_dyn)),
            AlignmentStatus::Aligned
        );
        assert_eq!(
            AlignmentStatus::evaluate(Some(&p_v1), Some(&p_v2)),
            AlignmentStatus::VersionDrift {
                local_version: 1,
                remote_version: 2,
            }
        );
        assert_eq!(
            AlignmentStatus::evaluate(Some(&p_v1), Some(&p_other_ont)),
            AlignmentStatus::OntologyMismatch {
                local_ontology: 42,
                remote_ontology: 99,
            }
        );
        assert_eq!(
            AlignmentStatus::evaluate(Some(&p_v1), Some(&p_other_dim)),
            AlignmentStatus::OntologyMismatch {
                local_ontology: 42,
                remote_ontology: 42,
            }
        );
        assert_eq!(
            AlignmentStatus::evaluate(Some(&p_v1), None),
            AlignmentStatus::LegacyUnadvertised
        );

        let drift = AlignmentStatus::VersionDrift {
            local_version: 1,
            remote_version: 2,
        };
        let mismatch = AlignmentStatus::OntologyMismatch {
            local_ontology: 42,
            remote_ontology: 99,
        };

        assert!(AlignmentPolicy::WarnAndAllow.allows(AlignmentStatus::Aligned));
        assert!(AlignmentPolicy::WarnAndAllow.allows(drift));
        assert!(AlignmentPolicy::WarnAndAllow.allows(mismatch));
        assert!(AlignmentPolicy::WarnAndAllow.allows(AlignmentStatus::LegacyUnadvertised));

        assert!(AlignmentPolicy::OntologyMatchOnly.allows(AlignmentStatus::Aligned));
        assert!(AlignmentPolicy::OntologyMatchOnly.allows(drift));
        assert!(!AlignmentPolicy::OntologyMatchOnly.allows(mismatch));
        assert!(!AlignmentPolicy::OntologyMatchOnly.allows(AlignmentStatus::LegacyUnadvertised));

        assert!(AlignmentPolicy::StrictMatch.allows(AlignmentStatus::Aligned));
        assert!(!AlignmentPolicy::StrictMatch.allows(drift));
        assert!(!AlignmentPolicy::StrictMatch.allows(mismatch));
        assert!(!AlignmentPolicy::StrictMatch.allows(AlignmentStatus::LegacyUnadvertised));
    }
}
