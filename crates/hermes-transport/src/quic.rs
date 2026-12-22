//! Optional RFC 9221 QUIC Datagram [`Transport`] (`--features quic`).
//!
//! Designed for strict enterprise firewalls that block raw UDP traffic while permitting TLS/QUIC
//! (e.g. port 443), carrying Hermes-Net's end-to-end AEAD frames inside **unreliable QUIC
//! datagrams** (zero head-of-line blocking).
//!
//! # Security Architecture
//!
//! QUIC here uses ephemeral self-signed TLS 1.3 transport certificates solely to establish the
//! QUIC carrier tunnel. **All** peer identity authentication, forward-secret key exchange, replay
//! defense, and payload integrity are enforced strictly end-to-end by `hermes-net-guard`
//! (Ed25519 + X25519 + HKDF-SHA256 + ChaCha20-Poly1305) inside every datagram.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use quinn::crypto::rustls::{QuicClientConfig, QuicServerConfig};
use quinn::{ClientConfig, Connection, Endpoint, ServerConfig, TransportConfig};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName, UnixTime};
use rustls::{DigitallySignedStruct, SignatureScheme};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tracing::{debug, trace};

use crate::error::{TransportError, TransportResult};
use crate::traits::Transport;

/// Default maximum QUIC datagram size hint (`1200` bytes safe path MTU; negotiated up per peer).
pub const DEFAULT_QUIC_MAX_DATAGRAM_LEN: usize = 1200;

/// Configuration for [`QuicTransport`].
#[derive(Debug, Clone)]
pub struct QuicTransportConfig {
    /// Maximum idle timeout before an inactive QUIC connection is closed (`30s` default).
    pub max_idle_timeout: Duration,
    /// Periodic QUIC keepalive interval (`10s` default).
    pub keep_alive_interval: Duration,
    /// QUIC datagram receive buffer size in bytes (`2 MiB` default).
    pub datagram_recv_buffer_bytes: usize,
    /// QUIC datagram send buffer size in bytes (`2 MiB` default).
    pub datagram_send_buffer_bytes: usize,
    /// Bounded inbound datagram channel capacity (`1024` default).
    pub inbound_channel_capacity: usize,
}

impl Default for QuicTransportConfig {
    fn default() -> Self {
        Self {
            max_idle_timeout: Duration::from_secs(30),
            keep_alive_interval: Duration::from_secs(10),
            datagram_recv_buffer_bytes: 2 * 1024 * 1024,
            datagram_send_buffer_bytes: 2 * 1024 * 1024,
            inbound_channel_capacity: 1024,
        }
    }
}

#[allow(deprecated)]
#[inline]
fn ring_crypto_provider() -> rustls::crypto::CryptoProvider {
    rustls::crypto::ring::default_provider()
}

#[derive(Debug)]
struct HermesOverlayCertVerifier;

impl ServerCertVerifier for HermesOverlayCertVerifier {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        // Carrier-layer self-signed cert accepted because `hermes-net-guard` enforces full
        // Ed25519 mutual authentication and E2E ChaCha20-Poly1305 AEAD on every inner frame.
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn verify_tls13_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Ok(HandshakeSignatureValid::assertion())
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        ring_crypto_provider()
            .signature_verification_algorithms
            .supported_schemes()
    }
}

fn build_quic_configs(
    cfg: &QuicTransportConfig,
) -> TransportResult<(ServerConfig, ClientConfig)> {
    let certified = rcgen::generate_simple_self_signed(vec!["hermes-net.local".to_string()])
        .map_err(|err| TransportError::InvalidAddress {
            addr: "quic".to_string(),
            reason: format!("self-signed certificate generation failed: {err}"),
        })?;
    let cert_der = CertificateDer::from(certified.cert.der().to_vec());
    let key_der = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(
        certified.key_pair.serialize_der(),
    ));

    let provider = Arc::new(ring_crypto_provider());

    let mut server_tls = rustls::ServerConfig::builder_with_provider(Arc::clone(&provider))
        .with_safe_default_protocol_versions()
        .map_err(|e| TransportError::InvalidAddress {
            addr: "quic".to_string(),
            reason: format!("rustls server config error: {e}"),
        })?
        .with_no_client_auth()
        .with_single_cert(vec![cert_der], key_der)
        .map_err(|e| TransportError::InvalidAddress {
            addr: "quic".to_string(),
            reason: format!("rustls server cert error: {e}"),
        })?;
    server_tls.alpn_protocols = vec![b"hermes-net-v1".to_vec()];

    let mut client_tls = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| TransportError::InvalidAddress {
            addr: "quic".to_string(),
            reason: format!("rustls client config error: {e}"),
        })?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(HermesOverlayCertVerifier))
        .with_no_client_auth();
    client_tls.alpn_protocols = vec![b"hermes-net-v1".to_vec()];

    let mut transport_cfg = TransportConfig::default();
    if let Ok(idle) = cfg.max_idle_timeout.try_into() {
        transport_cfg.max_idle_timeout(Some(idle));
    }
    transport_cfg.keep_alive_interval(Some(cfg.keep_alive_interval));
    transport_cfg.datagram_receive_buffer_size(Some(cfg.datagram_recv_buffer_bytes));
    transport_cfg.datagram_send_buffer_size(cfg.datagram_send_buffer_bytes);
    let transport_cfg = Arc::new(transport_cfg);

    let quic_server_crypto =
        QuicServerConfig::try_from(server_tls).map_err(|e| TransportError::InvalidAddress {
            addr: "quic".to_string(),
            reason: format!("quinn server crypto error: {e}"),
        })?;
    let mut server_config = ServerConfig::with_crypto(Arc::new(quic_server_crypto));
    server_config.transport_config(Arc::clone(&transport_cfg));

    let quic_client_crypto =
        QuicClientConfig::try_from(client_tls).map_err(|e| TransportError::InvalidAddress {
            addr: "quic".to_string(),
            reason: format!("quinn client crypto error: {e}"),
        })?;
    let mut client_config = ClientConfig::new(Arc::new(quic_client_crypto));
    client_config.transport_config(transport_cfg);

    Ok((server_config, client_config))
}

struct AcceptGuard {
    endpoint: Endpoint,
    handle: JoinHandle<()>,
}

impl Drop for AcceptGuard {
    fn drop(&mut self) {
        self.endpoint.close(0u32.into(), b"hermes-quic-shutdown");
        self.handle.abort();
    }
}

/// Optional RFC 9221 unreliable QUIC Datagram [`Transport`] backed by `quinn`.
#[derive(Clone)]
pub struct QuicTransport {
    endpoint: Endpoint,
    local_addr: String,
    connections: Arc<RwLock<HashMap<SocketAddr, Connection>>>,
    inbound_tx: mpsc::Sender<(String, Bytes)>,
    inbound_rx: Arc<tokio::sync::Mutex<mpsc::Receiver<(String, Bytes)>>>,
    _accept_guard: Arc<AcceptGuard>,
}

impl std::fmt::Debug for QuicTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QuicTransport")
            .field("local_addr", &self.local_addr)
            .finish()
    }
}

fn spawn_datagram_reader(
    conn: Connection,
    peer_addr: SocketAddr,
    inbound_tx: mpsc::Sender<(String, Bytes)>,
    connections: Arc<RwLock<HashMap<SocketAddr, Connection>>>,
) {
    let peer_str = peer_addr.to_string();
    tokio::spawn(async move {
        loop {
            match conn.read_datagram().await {
                Ok(data) => {
                    if inbound_tx.send((peer_str.clone(), data)).await.is_err() {
                        break;
                    }
                }
                Err(err) => {
                    trace!(%peer_addr, %err, "QUIC datagram reader closed");
                    break;
                }
            }
        }
        if let Ok(mut guard) = connections.write() {
            if let Some(existing) = guard.get(&peer_addr) {
                if existing.stable_id() == conn.stable_id() {
                    guard.remove(&peer_addr);
                }
            }
        }
    });
}

impl QuicTransport {
    /// Binds a dual client/server QUIC Datagram endpoint on `listen_addr` (e.g. `"127.0.0.1:0"`).
    pub async fn bind(listen_addr: &str, config: QuicTransportConfig) -> TransportResult<Self> {
        let bind_sa: SocketAddr = listen_addr.parse().map_err(|err| {
            TransportError::InvalidAddress {
                addr: listen_addr.to_string(),
                reason: format!("invalid QUIC bind SocketAddr: {err}"),
            }
        })?;
        let (server_cfg, client_cfg) = build_quic_configs(&config)?;
        let mut endpoint =
            Endpoint::server(server_cfg, bind_sa).map_err(|source| TransportError::BindFailed {
                addr: listen_addr.to_string(),
                source,
            })?;
        endpoint.set_default_client_config(client_cfg);
        let local_addr = endpoint.local_addr()?.to_string();

        let (inbound_tx, inbound_rx) = mpsc::channel(config.inbound_channel_capacity.max(16));
        let connections: Arc<RwLock<HashMap<SocketAddr, Connection>>> =
            Arc::new(RwLock::new(HashMap::new()));

        let accept_ep = endpoint.clone();
        let accept_tx = inbound_tx.clone();
        let accept_conns = Arc::clone(&connections);
        let accept_handle = tokio::spawn(async move {
            while let Some(incoming) = accept_ep.accept().await {
                let tx = accept_tx.clone();
                let conns = Arc::clone(&accept_conns);
                tokio::spawn(async move {
                    match incoming.await {
                        Ok(conn) => {
                            let remote = conn.remote_address();
                            if let Ok(mut guard) = conns.write() {
                                guard.insert(remote, conn.clone());
                            }
                            spawn_datagram_reader(conn, remote, tx, conns);
                        }
                        Err(err) => {
                            debug!(%err, "QUIC incoming handshake failed");
                        }
                    }
                });
            }
        });

        Ok(Self {
            endpoint: endpoint.clone(),
            local_addr,
            connections,
            inbound_tx,
            inbound_rx: Arc::new(tokio::sync::Mutex::new(inbound_rx)),
            _accept_guard: Arc::new(AcceptGuard {
                endpoint,
                handle: accept_handle,
            }),
        })
    }

    async fn get_or_connect(&self, remote: SocketAddr) -> TransportResult<Connection> {
        if let Ok(guard) = self.connections.read() {
            if let Some(conn) = guard.get(&remote) {
                if conn.close_reason().is_none() {
                    return Ok(conn.clone());
                }
            }
        }
        let connecting = self
            .endpoint
            .connect(remote, "hermes-net.local")
            .map_err(|err| TransportError::SendFailed {
                peer_addr: remote.to_string(),
                source: std::io::Error::other(err.to_string()),
            })?;
        let conn = connecting.await.map_err(|err| TransportError::SendFailed {
            peer_addr: remote.to_string(),
            source: std::io::Error::other(err.to_string()),
        })?;
        if let Ok(mut guard) = self.connections.write() {
            guard.insert(remote, conn.clone());
        }
        spawn_datagram_reader(
            conn.clone(),
            remote,
            self.inbound_tx.clone(),
            Arc::clone(&self.connections),
        );
        Ok(conn)
    }
}

#[async_trait]
impl Transport for QuicTransport {
    async fn send_packet(&self, peer_addr: &str, data: Bytes) -> TransportResult<()> {
        // Fast-path numeric IP:port parsing avoids per-packet blocking DNS threadpool hops.
        let remote = match peer_addr.parse::<SocketAddr>() {
            Ok(sa) => sa,
            Err(_) => tokio::net::lookup_host(peer_addr)
                .await
                .map_err(|err| TransportError::InvalidAddress {
                    addr: peer_addr.to_string(),
                    reason: err.to_string(),
                })?
                .next()
                .ok_or_else(|| TransportError::InvalidAddress {
                    addr: peer_addr.to_string(),
                    reason: "QUIC peer resolved to no socket addresses".to_string(),
                })?,
        };

        let conn = self.get_or_connect(remote).await?;
        let max_len = conn
            .max_datagram_size()
            .unwrap_or(DEFAULT_QUIC_MAX_DATAGRAM_LEN);
        if data.len() > max_len {
            return Err(TransportError::PacketTooLarge {
                len: data.len(),
                max: max_len,
            });
        }
        conn.send_datagram(data)
            .map_err(|err| TransportError::SendFailed {
                peer_addr: peer_addr.to_string(),
                source: std::io::Error::other(err.to_string()),
            })?;
        Ok(())
    }

    async fn recv_packet(&self) -> TransportResult<(String, Bytes)> {
        let mut rx = self.inbound_rx.lock().await;
        rx.recv().await.ok_or_else(|| {
            TransportError::RecvFailed(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "QuicTransport inbound channel closed",
            ))
        })
    }

    fn local_addr(&self) -> TransportResult<String> {
        Ok(self.local_addr.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn quic_datagram_loopback_roundtrip() {
        let a = QuicTransport::bind("127.0.0.1:0", QuicTransportConfig::default())
            .await
            .expect("bind quic a");
        let b = QuicTransport::bind("127.0.0.1:0", QuicTransportConfig::default())
            .await
            .expect("bind quic b");

        let msg = Bytes::from_static(b"hello-quic-datagram-rfc9221");
        a.send_packet(&b.local_addr().unwrap(), msg.clone())
            .await
            .expect("send a->b");
        let (src, got) = b.recv_packet().await.expect("recv b");
        assert_eq!(got, msg);

        let reply = Bytes::from_static(b"reply-over-same-quic-conn");
        b.send_packet(&src, reply.clone())
            .await
            .expect("send b->a");
        let (_, got_reply) = a.recv_packet().await.expect("recv a");
        assert_eq!(got_reply, reply);
    }
}
