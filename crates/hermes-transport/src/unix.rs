//! Low-latency Unix Domain Datagram IPC transport (`AF_UNIX` `SOCK_DGRAM`).
//!
//! Designed for co-located multi-process AI agents, split VLA inference (**ComVLA**), and
//! implicit-reasoning edge continuation (**ESC**) running on the same Linux/macOS host.
//! Reuses the exact same [`crate::Transport`] trait as UDP and wireless channel simulators
//! while bypassing the TCP/IP stack completely.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use socket2::SockRef;
use tokio::net::UnixDatagram;

use crate::error::{TransportError, TransportResult};
use crate::traits::Transport;

/// Maximum datagram size supported by [`UnixDatagramTransport`] (`65,507` bytes).
///
/// Note that macOS defaults `net.local.dgram.maxdgram` to `2048` bytes unless raised via sysctl;
/// Hermes-Net's default `1200`-byte fragment payload fits comfortably within that limit.
pub const MAX_UNIX_DATAGRAM_LEN: usize = 65_507;

/// High-throughput, low-latency Unix Domain Datagram (`SOCK_DGRAM`) [`Transport`] driver.
///
/// When `remove_on_drop` is enabled (the default for [`Self::bind`]), dropping the last clone of
/// this transport automatically removes the bound socket file from the filesystem.
#[derive(Debug, Clone)]
pub struct UnixDatagramTransport {
    inner: Arc<UnixSocketInner>,
    local_addr: String,
    recv_buf: Arc<tokio::sync::Mutex<Vec<u8>>>,
}

#[derive(Debug)]
struct UnixSocketInner {
    socket: UnixDatagram,
    path: PathBuf,
    remove_on_drop: bool,
}

impl Drop for UnixSocketInner {
    fn drop(&mut self) {
        if self.remove_on_drop {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Strips an optional `"unix://"` URI scheme prefix so callers may pass either raw filesystem
/// paths (`/tmp/agent.sock`) or URI-prefixed endpoints (`unix:///tmp/agent.sock`).
#[inline]
pub fn strip_unix_prefix(addr: &str) -> &str {
    addr.strip_prefix("unix://").unwrap_or(addr)
}

impl UnixDatagramTransport {
    /// Binds a new Unix Domain Datagram socket at `path`.
    ///
    /// If a stale socket file already exists at `path`, it is removed before binding. The socket
    /// file is automatically removed when the transport is dropped.
    pub fn bind(path: impl AsRef<Path>) -> TransportResult<Self> {
        Self::bind_with_options(path, true)
    }

    /// Binds a Unix Domain Datagram socket at `path` with explicit control over automatic
    /// filesystem cleanup on drop.
    pub fn bind_with_options(path: impl AsRef<Path>, remove_on_drop: bool) -> TransportResult<Self> {
        let raw_str = path.as_ref().to_string_lossy();
        let clean_path = PathBuf::from(strip_unix_prefix(&raw_str));

        if clean_path.exists() {
            let _ = std::fs::remove_file(&clean_path);
        }

        let socket =
            UnixDatagram::bind(&clean_path).map_err(|source| TransportError::BindFailed {
                addr: clean_path.display().to_string(),
                source,
            })?;
        // Raise OS Unix-datagram socket buffers (macOS defaults `net.local.dgram.recvspace`
        // to just 4 KiB, which overflows on multi-fragment tensors without larger buffers).
        let sock_ref = SockRef::from(&socket);
        let _ = sock_ref.set_recv_buffer_size(512 * 1024);
        let _ = sock_ref.set_send_buffer_size(64 * 1024);
        let local_addr = clean_path.display().to_string();

        Ok(Self {
            inner: Arc::new(UnixSocketInner {
                socket,
                path: clean_path,
                remove_on_drop,
            }),
            local_addr,
            recv_buf: Arc::new(tokio::sync::Mutex::new(vec![0u8; MAX_UNIX_DATAGRAM_LEN])),
        })
    }

    /// Returns the filesystem path of the bound Unix Domain Datagram socket.
    pub fn path(&self) -> &Path {
        &self.inner.path
    }
}

#[async_trait]
impl Transport for UnixDatagramTransport {
    async fn send_packet(&self, peer_addr: &str, data: Bytes) -> TransportResult<()> {
        if data.len() > MAX_UNIX_DATAGRAM_LEN {
            return Err(TransportError::PacketTooLarge {
                len: data.len(),
                max: MAX_UNIX_DATAGRAM_LEN,
            });
        }
        let target_path = strip_unix_prefix(peer_addr);
        // On macOS/BSD, `AF_UNIX` `SOCK_DGRAM` returns `ENOBUFS` (55) when the peer's kernel
        // receive buffer is momentarily full during large unpaced bursts; retry briefly after
        // yielding so the peer task can drain the socket.
        const ENOBUFS_RETRIES: usize = 8;
        let mut attempt = 0usize;
        loop {
            match self.inner.socket.send_to(&data, target_path).await {
                Ok(_) => return Ok(()),
                Err(err)
                    if attempt < ENOBUFS_RETRIES
                        && (err.raw_os_error() == Some(55)
                            || err.raw_os_error() == Some(105)
                            || err.kind() == std::io::ErrorKind::WouldBlock) =>
                {
                    attempt += 1;
                    tokio::time::sleep(std::time::Duration::from_micros(250 * attempt as u64)).await;
                }
                Err(source) => {
                    return Err(TransportError::SendFailed {
                        peer_addr: peer_addr.to_string(),
                        source,
                    });
                }
            }
        }
    }

    async fn recv_packet(&self) -> TransportResult<(String, Bytes)> {
        let mut buf = self.recv_buf.lock().await;
        let (n, src) = self
            .inner
            .socket
            .recv_from(&mut buf)
            .await
            .map_err(TransportError::RecvFailed)?;
        let src_str = src
            .as_pathname()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        Ok((src_str, Bytes::copy_from_slice(&buf[..n])))
    }

    fn local_addr(&self) -> TransportResult<String> {
        Ok(self.local_addr.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_sock_path(tag: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("hermes-uds-{}-{}-{tag}.sock", std::process::id(), id))
    }

    #[tokio::test]
    async fn unix_datagram_roundtrip_and_raii_cleanup() {
        let path_a = temp_sock_path("a");
        let path_b = temp_sock_path("b");
        {
            let a = UnixDatagramTransport::bind(&path_a).expect("bind a");
            let b = UnixDatagramTransport::bind(&path_b).expect("bind b");

            let payload = Bytes::from_static(b"hermes-unix-dgram-hello");
            a.send_packet(&b.local_addr().unwrap(), payload.clone())
                .await
                .expect("send a->b");

            let (src, received) = b.recv_packet().await.expect("recv b");
            assert_eq!(src, a.local_addr().unwrap());
            assert_eq!(received, payload);

            // Also verify `unix://` URI prefix stripping works seamlessly.
            let uri_target = format!("unix://{}", a.local_addr().unwrap());
            b.send_packet(&uri_target, Bytes::from_static(b"reply"))
                .await
                .expect("send b->a via unix://");
            let (src2, received2) = a.recv_packet().await.expect("recv a");
            assert_eq!(src2, b.local_addr().unwrap());
            assert_eq!(received2, Bytes::from_static(b"reply"));
        }

        assert!(!path_a.exists(), "socket file a should be cleaned up on drop");
        assert!(!path_b.exists(), "socket file b should be cleaned up on drop");
    }
}
