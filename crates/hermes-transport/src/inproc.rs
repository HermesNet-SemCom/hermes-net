//! Zero-syscall cross-platform in-process datagram bus ([`LocalBus`] & [`InProcessTransport`]).
//!
//! Enables deterministic single-process multi-agent simulations, high-speed MARL training loops,
//! and zero-OS-jitter benchmarks while executing the full Hermes-Net cryptographic handshake,
//! AEAD encryption, fragmentation, Prefix UEP-FEC, and AoIS scheduling stack.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use async_trait::async_trait;
use bytes::Bytes;
use tokio::sync::{mpsc, Mutex};

use crate::error::{TransportError, TransportResult};
use crate::traits::Transport;

/// Default bounded per-endpoint inbound datagram queue capacity on a [`LocalBus`].
pub const DEFAULT_INPROC_CHANNEL_CAPACITY: usize = 1024;

type EndpointTx = mpsc::Sender<(String, Bytes)>;

/// Shared in-memory datagram switch connecting multiple [`InProcessTransport`] endpoints.
#[derive(Debug, Clone, Default)]
pub struct LocalBus {
    endpoints: Arc<RwLock<HashMap<String, EndpointTx>>>,
}

impl LocalBus {
    /// Creates a new empty [`LocalBus`] switch.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers and binds a new [`InProcessTransport`] endpoint with the default queue capacity.
    ///
    /// Returns [`TransportError::BindFailed`] if `addr` is already registered on this bus.
    pub fn bind(&self, addr: impl Into<String>) -> TransportResult<InProcessTransport> {
        self.bind_with_capacity(addr, DEFAULT_INPROC_CHANNEL_CAPACITY)
    }

    /// Registers and binds a new [`InProcessTransport`] endpoint with an explicit bounded inbound
    /// queue capacity.
    pub fn bind_with_capacity(
        &self,
        addr: impl Into<String>,
        capacity: usize,
    ) -> TransportResult<InProcessTransport> {
        let addr = addr.into();
        let (tx, rx) = mpsc::channel(capacity.max(16));
        let mut table = self.endpoints.write().map_err(|_| {
            TransportError::Io(std::io::Error::other("LocalBus endpoint table lock poisoned"))
        })?;
        if table.contains_key(&addr) {
            return Err(TransportError::BindFailed {
                addr,
                source: std::io::Error::new(
                    std::io::ErrorKind::AddrInUse,
                    "in-process endpoint address already bound on LocalBus",
                ),
            });
        }
        table.insert(addr.clone(), tx);
        Ok(InProcessTransport {
            inner: Arc::new(InProcessInner {
                bus: self.clone(),
                local_addr: addr,
            }),
            rx: Arc::new(Mutex::new(rx)),
        })
    }

    /// Returns the number of currently registered endpoints on this bus.
    pub fn endpoint_count(&self) -> usize {
        self.endpoints.read().map(|g| g.len()).unwrap_or(0)
    }
}

#[derive(Debug)]
struct InProcessInner {
    bus: LocalBus,
    local_addr: String,
}

impl Drop for InProcessInner {
    fn drop(&mut self) {
        if let Ok(mut table) = self.bus.endpoints.write() {
            table.remove(&self.local_addr);
        }
    }
}

/// Zero-syscall in-memory [`Transport`] endpoint attached to a [`LocalBus`].
///
/// Preserves datagram (UDP-like) non-blocking semantics: sending to a full receiver queue or
/// disconnected address drops the datagram silently rather than deadlocking full-duplex loops.
#[derive(Debug, Clone)]
pub struct InProcessTransport {
    inner: Arc<InProcessInner>,
    rx: Arc<Mutex<mpsc::Receiver<(String, Bytes)>>>,
}

#[async_trait]
impl Transport for InProcessTransport {
    async fn send_packet(&self, peer_addr: &str, data: Bytes) -> TransportResult<()> {
        let target_tx = self
            .inner
            .bus
            .endpoints
            .read()
            .ok()
            .and_then(|table| table.get(peer_addr).cloned());

        if let Some(tx) = target_tx {
            // Non-blocking datagram delivery (mirrors UDP drop-on-overflow semantics).
            let _ = tx.try_send((self.inner.local_addr.clone(), data));
        }
        Ok(())
    }

    async fn recv_packet(&self) -> TransportResult<(String, Bytes)> {
        let mut rx = self.rx.lock().await;
        rx.recv().await.ok_or_else(|| {
            TransportError::RecvFailed(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "InProcessTransport receiver closed",
            ))
        })
    }

    fn local_addr(&self) -> TransportResult<String> {
        Ok(self.inner.local_addr.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn inproc_local_bus_roundtrip_and_auto_deregister() {
        let bus = LocalBus::new();
        {
            let a = bus.bind("inproc://alpha").expect("bind alpha");
            let b = bus.bind("inproc://beta").expect("bind beta");
            assert_eq!(bus.endpoint_count(), 2);

            // Duplicate address is rejected.
            assert!(bus.bind("inproc://alpha").is_err());

            a.send_packet("inproc://beta", Bytes::from_static(b"hello-inproc"))
                .await
                .expect("send");
            let (src, payload) = b.recv_packet().await.expect("recv");
            assert_eq!(src, "inproc://alpha");
            assert_eq!(payload, Bytes::from_static(b"hello-inproc"));
        }
        assert_eq!(bus.endpoint_count(), 0);
    }
}
