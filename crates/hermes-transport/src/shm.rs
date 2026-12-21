//! Multi-process lock-free Shared-Memory Ring IPC transport (`ShmTransport`, Unix `mmap`).
//!
//! Designed for co-located multi-process AI agents exchanging large (`> 1 MiB`) multimodal or VLA
//! latent tensors on the same Linux/macOS host without kernel socket buffer copies:
//! - Uses a file-backed `MAP_SHARED` memory region (`libc::mmap` / `libc::munmap`, zero external
//!   dependencies beyond `libc`).
//! - Implements a lock-free MPSC variable-length 16-byte-aligned ring buffer with a strict
//!   consumer-side zeroing invariant guaranteeing zero stale-header collisions across wrap-around.
//! - Automatically unmaps memory and removes the bound `.shm` file on `Drop` (`remove_on_drop`).

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;

use crate::error::{TransportError, TransportResult};
use crate::traits::Transport;

/// Magic signature (`"HSHMRING"`) validating mapped shared-memory ring headers.
const SHM_MAGIC: u64 = 0x4853_484D_5249_4E47;
const SHM_VERSION: u32 = 1;
/// Cache-line isolated ring control header size in bytes (3 × 64-byte cache lines:
/// metadata+closed, producer `write_reserve`, consumer `read_pos`).
const SHM_HEADER_SIZE: usize = 192;
/// 16-byte alignment guarantees any non-zero wrap remainder fits the 16-byte `SKIP` header.
const SHM_RECORD_ALIGN: usize = 16;
const SHM_RECORD_HEADER_LEN: usize = 16;

const SLOT_EMPTY: u32 = 0;
const SLOT_READY: u32 = 1;
const SLOT_SKIP: u32 = 2;

/// Default shared-memory ring data capacity (`8 MiB`), supporting single datagrams up to `2 MiB`.
pub const DEFAULT_SHM_RING_CAPACITY: usize = 8 * 1024 * 1024;
/// Minimum allowed shared-memory ring data capacity (`64 KiB`).
pub const MIN_SHM_RING_CAPACITY: usize = 64 * 1024;

/// Strips an optional `"shm://"` URI prefix so callers can pass either filesystem paths
/// (`/tmp/agent.shm`) or URI-prefixed endpoints (`shm:///tmp/agent.shm`).
#[inline]
pub fn strip_shm_prefix(addr: &str) -> &str {
    addr.strip_prefix("shm://").unwrap_or(addr)
}

#[repr(C, align(64))]
struct ShmRingHeader {
    // Cache line 0: immutable geometry + lifecycle closed flag
    magic: u64,
    version: u32,
    capacity: u32,
    closed: AtomicU32,
    _pad0: [u8; 44],
    // Cache line 1: producer MPSC reservation cursor (isolated from consumer writes)
    write_reserve: AtomicU64,
    _pad1: [u8; 56],
    // Cache line 2: single-consumer read cursor (isolated from producer CAS traffic)
    read_pos: AtomicU64,
    _pad2: [u8; 56],
}

const _: () = assert!(std::mem::size_of::<ShmRingHeader>() == SHM_HEADER_SIZE);

enum PopOutcome {
    Ready((String, Bytes)),
    Empty,
    InProgress,
}

#[repr(C)]
struct RecordHeader {
    state: AtomicU32,
    reserved_len: u32,
    src_len: u32,
    payload_len: u32,
}

#[inline]
const fn align_up_16(val: usize) -> usize {
    (val + (SHM_RECORD_ALIGN - 1)) & !(SHM_RECORD_ALIGN - 1)
}

struct MappedShmRing {
    base: NonNull<u8>,
    total_len: usize,
    capacity: usize,
    path: PathBuf,
    remove_on_drop: bool,
}

// SAFETY: `MappedShmRing` points to a valid `MAP_SHARED` region whose synchronization is handled
// strictly through atomic acquire/release operations inside `ShmRingHeader` and `RecordHeader`.
unsafe impl Send for MappedShmRing {}
unsafe impl Sync for MappedShmRing {}

impl Drop for MappedShmRing {
    fn drop(&mut self) {
        if self.remove_on_drop {
            // Signal remote senders holding a cached mmap that this ring is shutting down so they
            // evict the stale mapping and seamlessly reconnect if a restarted peer recreates `path`.
            self.header().closed.store(1, Ordering::Release);
        }
        // SAFETY: `self.base` was returned by `libc::mmap` with length `self.total_len`.
        unsafe {
            libc::munmap(self.base.as_ptr().cast::<libc::c_void>(), self.total_len);
        }
        if self.remove_on_drop {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

impl MappedShmRing {
    fn create(path: PathBuf, requested_capacity: usize, remove_on_drop: bool) -> TransportResult<Self> {
        let capacity = requested_capacity
            .max(MIN_SHM_RING_CAPACITY)
            .next_power_of_two()
            .min(u32::MAX as usize / 2);
        let total_len = SHM_HEADER_SIZE + capacity;

        if path.exists() {
            let _ = std::fs::remove_file(&path);
        }

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .map_err(|source| TransportError::BindFailed {
                addr: path.display().to_string(),
                source,
            })?;
        file.set_len(total_len as u64)
            .map_err(|source| TransportError::BindFailed {
                addr: path.display().to_string(),
                source,
            })?;

        let base = mmap_file(&file, total_len, &path)?;
        // SAFETY: Exclusive initialization before publishing file to peers; zeroed by `set_len`.
        unsafe {
            let hdr = base.as_ptr().cast::<ShmRingHeader>();
            (*hdr).magic = SHM_MAGIC;
            (*hdr).version = SHM_VERSION;
            (*hdr).capacity = capacity as u32;
            (*hdr).closed = AtomicU32::new(0);
            (*hdr).write_reserve = AtomicU64::new(0);
            (*hdr).read_pos = AtomicU64::new(0);
        }

        Ok(Self {
            base,
            total_len,
            capacity,
            path,
            remove_on_drop,
        })
    }

    fn open_existing(path: PathBuf) -> TransportResult<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|source| TransportError::SendFailed {
                peer_addr: path.display().to_string(),
                source,
            })?;
        let meta = file.metadata()?;
        let total_len = meta.len() as usize;
        if total_len < SHM_HEADER_SIZE + MIN_SHM_RING_CAPACITY {
            return Err(TransportError::InvalidAddress {
                addr: path.display().to_string(),
                reason: format!("shared-memory ring file too small ({total_len} bytes)"),
            });
        }

        let base = mmap_file(&file, total_len, &path)?;
        let (magic, version, capacity) = unsafe {
            let hdr = &*base.as_ptr().cast::<ShmRingHeader>();
            (hdr.magic, hdr.version, hdr.capacity as usize)
        };
        if magic != SHM_MAGIC
            || version != SHM_VERSION
            || capacity < MIN_SHM_RING_CAPACITY
            || !capacity.is_power_of_two()
            || SHM_HEADER_SIZE + capacity > total_len
        {
            unsafe {
                libc::munmap(base.as_ptr().cast::<libc::c_void>(), total_len);
            }
            return Err(TransportError::InvalidAddress {
                addr: path.display().to_string(),
                reason: "invalid shared-memory ring header".to_string(),
            });
        }

        Ok(Self {
            base,
            total_len,
            capacity,
            path,
            remove_on_drop: false,
        })
    }

    #[inline]
    fn header(&self) -> &ShmRingHeader {
        // SAFETY: `self.base` is valid and 4096-byte page aligned (exceeds 64-byte alignment).
        unsafe { &*self.base.as_ptr().cast::<ShmRingHeader>() }
    }

    #[inline]
    fn data_ptr(&self) -> *mut u8 {
        // SAFETY: `SHM_HEADER_SIZE` lies strictly inside `self.total_len`.
        unsafe { self.base.as_ptr().add(SHM_HEADER_SIZE) }
    }

    #[inline]
    fn is_closed(&self) -> bool {
        self.header().closed.load(Ordering::Acquire) != 0
    }

    #[inline]
    fn max_datagram_len(&self) -> usize {
        (self.capacity / 4).saturating_sub(SHM_RECORD_HEADER_LEN + 256)
    }

    /// Lock-free MPSC push into the shared ring buffer. Returns `true` if enqueued, `false` if full.
    fn try_push(&self, src_addr: &[u8], payload: &[u8]) -> bool {
        let total_need = align_up_16(SHM_RECORD_HEADER_LEN + src_addr.len() + payload.len());
        let mask = (self.capacity - 1) as u64;
        let hdr = self.header();

        loop {
            let write_pos = hdr.write_reserve.load(Ordering::Acquire);
            let read_pos = hdr.read_pos.load(Ordering::Acquire);
            let used = write_pos.saturating_sub(read_pos) as usize;
            let offset = (write_pos & mask) as usize;
            let tail = self.capacity - offset;

            if total_need > tail {
                // Need to place a SKIP wrap record spanning `[offset..capacity]` first.
                if used + tail > self.capacity {
                    return false;
                }
                if hdr
                    .write_reserve
                    .compare_exchange_weak(
                        write_pos,
                        write_pos + tail as u64,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_ok()
                {
                    // SAFETY: Exclusive ownership of `[offset..offset+tail]`, `tail >= 16` by alignment.
                    unsafe {
                        let rec = self.data_ptr().add(offset).cast::<RecordHeader>();
                        (*rec).reserved_len = tail as u32;
                        (*rec).src_len = 0;
                        (*rec).payload_len = 0;
                        (*rec).state.store(SLOT_SKIP, Ordering::Release);
                    }
                    // Loop immediately to reserve the real record at offset 0.
                }
                continue;
            }

            if used + total_need > self.capacity {
                return false;
            }

            if hdr
                .write_reserve
                .compare_exchange_weak(
                    write_pos,
                    write_pos + total_need as u64,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
            {
                // SAFETY: Exclusive ownership of `[offset..offset+total_need]`.
                unsafe {
                    let slot = self.data_ptr().add(offset);
                    let rec = slot.cast::<RecordHeader>();
                    (*rec).reserved_len = total_need as u32;
                    (*rec).src_len = src_addr.len() as u32;
                    (*rec).payload_len = payload.len() as u32;
                    let body = slot.add(SHM_RECORD_HEADER_LEN);
                    std::ptr::copy_nonoverlapping(src_addr.as_ptr(), body, src_addr.len());
                    std::ptr::copy_nonoverlapping(
                        payload.as_ptr(),
                        body.add(src_addr.len()),
                        payload.len(),
                    );
                    (*rec).state.store(SLOT_READY, Ordering::Release);
                }
                return true;
            }
        }
    }

    /// Single-consumer pop from the local inbound ring.
    ///
    /// Distinguishes an idle ring (`PopOutcome::Empty`) from an active mid-memcpy producer
    /// (`PopOutcome::InProgress`) so the receiver never enters long sleeps while a commit is
    /// microseconds away, and validates all untrusted cross-process record lengths before reading.
    fn try_pop(&self) -> PopOutcome {
        let mask = (self.capacity - 1) as u64;
        let hdr = self.header();

        loop {
            let read_pos = hdr.read_pos.load(Ordering::Relaxed);
            let write_pos = hdr.write_reserve.load(Ordering::Acquire);
            if read_pos == write_pos {
                return PopOutcome::Empty;
            }

            let offset = (read_pos & mask) as usize;
            let max_avail = self.capacity - offset;
            // SAFETY: Single consumer exclusively owns `read_pos` slot once producer commits `state`.
            unsafe {
                let slot = self.data_ptr().add(offset);
                let rec = &*slot.cast::<RecordHeader>();
                let state = rec.state.load(Ordering::Acquire);
                match state {
                    SLOT_EMPTY => {
                        // Producer reserved space and is mid-memcpy; spin/yield immediately.
                        return PopOutcome::InProgress;
                    }
                    SLOT_SKIP => {
                        let skip_len = rec.reserved_len as usize;
                        if skip_len < SHM_RECORD_HEADER_LEN
                            || skip_len > max_avail
                            || !skip_len.is_multiple_of(SHM_RECORD_ALIGN)
                        {
                            return PopOutcome::Empty;
                        }
                        std::ptr::write_bytes(slot, 0, skip_len);
                        hdr.read_pos
                            .store(read_pos + skip_len as u64, Ordering::Release);
                        continue;
                    }
                    SLOT_READY => {
                        let reserved_len = rec.reserved_len as usize;
                        let src_len = rec.src_len as usize;
                        let payload_len = rec.payload_len as usize;
                        let valid_bounds = reserved_len >= SHM_RECORD_HEADER_LEN
                            && reserved_len <= max_avail
                            && reserved_len.is_multiple_of(SHM_RECORD_ALIGN)
                            && SHM_RECORD_HEADER_LEN
                                .checked_add(src_len)
                                .and_then(|v| v.checked_add(payload_len))
                                .is_some_and(|need| need <= reserved_len);
                        if !valid_bounds {
                            return PopOutcome::Empty;
                        }

                        let body = slot.add(SHM_RECORD_HEADER_LEN);
                        let src_slice = std::slice::from_raw_parts(body, src_len);
                        let payload_slice =
                            std::slice::from_raw_parts(body.add(src_len), payload_len);
                        let src_str = String::from_utf8_lossy(src_slice).into_owned();
                        let payload = Bytes::copy_from_slice(payload_slice);

                        // Zero consumed region BEFORE releasing `read_pos` so every free byte stays 0.
                        std::ptr::write_bytes(slot, 0, reserved_len);
                        hdr.read_pos
                            .store(read_pos + reserved_len as u64, Ordering::Release);
                        return PopOutcome::Ready((src_str, payload));
                    }
                    _ => {
                        return PopOutcome::Empty;
                    }
                }
            }
        }
    }
}

fn mmap_file(file: &File, total_len: usize, path: &Path) -> TransportResult<NonNull<u8>> {
    // SAFETY: Valid open file descriptor and non-zero `total_len`.
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            total_len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            file.as_raw_fd(),
            0,
        )
    };
    if ptr == libc::MAP_FAILED || ptr.is_null() {
        return Err(TransportError::BindFailed {
            addr: path.display().to_string(),
            source: std::io::Error::last_os_error(),
        });
    }
    Ok(NonNull::new(ptr.cast::<u8>()).expect("non-null mmap"))
}

/// High-throughput co-located multi-process Shared-Memory Ring [`Transport`] (`MAP_SHARED`).
///
/// Supports multi-megabyte single datagrams (default `2 MiB` max payload on an `8 MiB` ring)
/// across independent OS processes with lock-free MPSC atomics and automatic `.shm` file cleanup.
#[derive(Clone)]
pub struct ShmTransport {
    inbound: Arc<MappedShmRing>,
    local_addr: String,
    peer_cache: Arc<Mutex<HashMap<String, Arc<MappedShmRing>>>>,
    recv_lock: Arc<tokio::sync::Mutex<()>>,
}

impl std::fmt::Debug for ShmTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShmTransport")
            .field("local_addr", &self.local_addr)
            .field("ring_capacity", &self.inbound.capacity)
            .finish()
    }
}

impl ShmTransport {
    /// Creates and maps a new shared-memory inbound ring file at `path` with the default `8 MiB`
    /// capacity and automatic RAII cleanup on drop.
    pub fn bind(path: impl AsRef<Path>) -> TransportResult<Self> {
        Self::bind_with_capacity(path, DEFAULT_SHM_RING_CAPACITY, true)
    }

    /// Creates and maps a new shared-memory inbound ring file at `path` with explicit ring
    /// capacity (rounded up to a power of two, minimum `64 KiB`) and cleanup policy.
    pub fn bind_with_capacity(
        path: impl AsRef<Path>,
        ring_capacity_bytes: usize,
        remove_on_drop: bool,
    ) -> TransportResult<Self> {
        let raw = path.as_ref().to_string_lossy();
        let clean = PathBuf::from(strip_shm_prefix(&raw));
        let local_addr = clean.display().to_string();
        let inbound = Arc::new(MappedShmRing::create(
            clean,
            ring_capacity_bytes,
            remove_on_drop,
        )?);
        Ok(Self {
            inbound,
            local_addr,
            peer_cache: Arc::new(Mutex::new(HashMap::new())),
            recv_lock: Arc::new(tokio::sync::Mutex::new(())),
        })
    }

    /// Returns the filesystem path of this endpoint's mapped shared-memory ring.
    pub fn path(&self) -> &Path {
        &self.inbound.path
    }

    /// Returns the configured ring buffer capacity in bytes.
    pub fn ring_capacity(&self) -> usize {
        self.inbound.capacity
    }

    /// Returns the maximum single datagram size accepted by this ring.
    pub fn max_datagram_len(&self) -> usize {
        self.inbound.max_datagram_len()
    }

    fn resolve_peer_ring(&self, peer_addr: &str) -> TransportResult<Arc<MappedShmRing>> {
        let clean = strip_shm_prefix(peer_addr);
        if let Ok(mut guard) = self.peer_cache.lock() {
            if let Some(existing) = guard.get(clean) {
                if !existing.is_closed() {
                    return Ok(Arc::clone(existing));
                }
                guard.remove(clean);
            }
        }
        let mapped = Arc::new(MappedShmRing::open_existing(PathBuf::from(clean))?);
        if mapped.is_closed() {
            return Err(TransportError::SendFailed {
                peer_addr: clean.to_string(),
                source: std::io::Error::new(
                    std::io::ErrorKind::ConnectionReset,
                    "peer shared-memory ring is closed",
                ),
            });
        }
        if let Ok(mut guard) = self.peer_cache.lock() {
            guard.insert(clean.to_string(), Arc::clone(&mapped));
        }
        Ok(mapped)
    }
}

#[async_trait]
impl Transport for ShmTransport {
    async fn send_packet(&self, peer_addr: &str, data: Bytes) -> TransportResult<()> {
        let ring = self.resolve_peer_ring(peer_addr)?;
        let max = ring.max_datagram_len();
        let src_bytes = self.local_addr.as_bytes();
        let total_record = align_up_16(SHM_RECORD_HEADER_LEN + src_bytes.len() + data.len());
        if data.len() > max || total_record > ring.capacity / 2 {
            return Err(TransportError::PacketTooLarge {
                len: data.len(),
                max,
            });
        }
        // Brief adaptive retry on full ring before dropping (datagram semantics).
        for attempt in 0..8u64 {
            if ring.try_push(src_bytes, &data) {
                return Ok(());
            }
            if attempt < 3 {
                tokio::task::yield_now().await;
            } else {
                tokio::time::sleep(Duration::from_micros(200 * attempt)).await;
            }
        }
        Ok(())
    }

    async fn recv_packet(&self) -> TransportResult<(String, Bytes)> {
        let _guard = self.recv_lock.lock().await;
        let mut idle_polls: u32 = 0;
        let mut in_progress_spins: u32 = 0;
        loop {
            match self.inbound.try_pop() {
                PopOutcome::Ready(item) => return Ok(item),
                PopOutcome::InProgress => {
                    // Producer has reserved the slot and is actively copying; stay hot.
                    idle_polls = 0;
                    in_progress_spins = in_progress_spins.saturating_add(1);
                    if in_progress_spins <= 64 {
                        std::hint::spin_loop();
                    } else {
                        tokio::task::yield_now().await;
                    }
                }
                PopOutcome::Empty => {
                    in_progress_spins = 0;
                    idle_polls = idle_polls.saturating_add(1);
                    if idle_polls <= 16 {
                        tokio::task::yield_now().await;
                    } else if idle_polls <= 64 {
                        tokio::time::sleep(Duration::from_micros(50)).await;
                    } else {
                        tokio::time::sleep(Duration::from_micros(500)).await;
                    }
                }
            }
        }
    }

    fn local_addr(&self) -> TransportResult<String> {
        Ok(self.local_addr.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SHM_TEST_ID: AtomicU64 = AtomicU64::new(0);

    fn temp_shm_path(tag: &str) -> PathBuf {
        let id = SHM_TEST_ID.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("hermes-shm-{}-{}-{tag}.shm", std::process::id(), id))
    }

    #[tokio::test]
    async fn shm_ring_variable_payloads_wraparound_and_cleanup() {
        let path_a = temp_shm_path("a");
        let path_b = temp_shm_path("b");
        {
            // Small 64 KiB ring forces multiple wrap-arounds across 30 messages.
            let a = ShmTransport::bind_with_capacity(&path_a, 64 * 1024, true).expect("bind a");
            let b = ShmTransport::bind_with_capacity(&path_b, 64 * 1024, true).expect("bind b");
            let b_addr = b.local_addr().expect("b addr");
            let a_addr = a.local_addr().expect("a addr");

            for i in 0..30usize {
                let len = 1000 + (i * 317) % 6000;
                let payload = Bytes::from(vec![(i as u8).wrapping_mul(13); len]);
                a.send_packet(&b_addr, payload.clone())
                    .await
                    .expect("send shm");
                let (src, got) = b.recv_packet().await.expect("recv shm");
                assert_eq!(src, a_addr);
                assert_eq!(got, payload);
            }

            // Also verify `shm://` URI prefix works seamlessly.
            let uri_a = format!("shm://{a_addr}");
            b.send_packet(&uri_a, Bytes::from_static(b"reply-via-shm-uri"))
                .await
                .expect("send b->a");
            let (src, got) = a.recv_packet().await.expect("recv a");
            assert_eq!(src, b_addr);
            assert_eq!(got, Bytes::from_static(b"reply-via-shm-uri"));
        }

        assert!(!path_a.exists(), "shm file a should be cleaned up on drop");
        assert!(!path_b.exists(), "shm file b should be cleaned up on drop");
    }

    #[tokio::test]
    async fn shm_sender_seamlessly_recovers_after_peer_restart() {
        let path_a = temp_shm_path("restart-a");
        let path_b = temp_shm_path("restart-b");

        let a = ShmTransport::bind_with_capacity(&path_a, 64 * 1024, true).expect("bind a");
        let b_addr = path_b.display().to_string();

        // Generation 1 of peer B.
        {
            let b1 = ShmTransport::bind_with_capacity(&path_b, 64 * 1024, true).expect("bind b1");
            a.send_packet(&b_addr, Bytes::from_static(b"gen-1"))
                .await
                .expect("send gen1");
            let (_, got) = b1.recv_packet().await.expect("recv b1");
            assert_eq!(got, Bytes::from_static(b"gen-1"));
        } // b1 drops -> sets `closed = 1` and removes path_b

        // Generation 2 of peer B rebinds the exact same path -> A must evict stale cache & deliver!
        {
            let b2 = ShmTransport::bind_with_capacity(&path_b, 64 * 1024, true).expect("bind b2");
            a.send_packet(&b_addr, Bytes::from_static(b"gen-2"))
                .await
                .expect("send gen2");
            let (_, got) = b2.recv_packet().await.expect("recv b2");
            assert_eq!(got, Bytes::from_static(b"gen-2"));
        }
        drop(a);
    }
}
