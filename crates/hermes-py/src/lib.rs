//! `hermes-py`: PyO3 Python bindings exposing [`PyHermesPort`] as the `hermes_net` module.

// PyO3 0.22 `#[pymethods]` macro expansions emit `PyErr::from(err)` on `PyResult` returns.
#![allow(clippy::useless_conversion)]

mod conversion;
mod dlpack;

use std::net::{Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use bytes::Bytes;
use hermes_net_core::{
    monotonic_now_us as core_monotonic_now_us, AlignmentPolicy, AlignmentStatus, ControlMessage,
    DeliveryMeta, DeliveryPolicy, FecConfig, FragmentPacingConfig, HermesError, HermesPort,
    HermesPortConfig, HermesSender, KeyRotationPolicy, LanDiscovery, LanDiscoveryConfig,
    LinkAdvice, OutboundQueuePolicy, PeerEvent, PortPolicies, RingSendStageRecorder,
    RoutingPolicy, SemanticGate, SemanticGateConfig, SemanticProfile, SendOptions,
    DEFAULT_DISCOVERY_PORT, DEFAULT_MAX_FRAGMENT_PAYLOAD, DEFAULT_SEND_PRIORITY,
};
use hermes_net_guard::NodeIdentity;
#[cfg(unix)]
use hermes_net_transport::{
    strip_shm_prefix, strip_unix_prefix, ShmTransport, UnixDatagramTransport,
    DEFAULT_SHM_RING_CAPACITY,
};
use hermes_net_transport::{
    RelayServer, RelayServerConfig, RelayTransport, RelayTransportConfig, UdpTransport,
};
use pyo3::exceptions::{PyRuntimeError, PyTimeoutError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use tokio::sync::{broadcast, mpsc};

use crate::conversion::{payload_to_py, py_tensor_to_f32_vec, py_tensor_to_latent};
use crate::dlpack::DlpackTensor;

/// Process-wide shared Tokio runtime so creating dozens of `PyHermesPort` agents in a single
/// Python MARL process reuses one lightweight thread pool instead of spawning 2N OS threads.
static SHARED_RUNTIME: OnceLock<Result<tokio::runtime::Runtime, String>> = OnceLock::new();

fn shared_runtime() -> PyResult<&'static tokio::runtime::Runtime> {
    let init = SHARED_RUNTIME.get_or_init(|| {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 8))
            .unwrap_or(2);
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(workers)
            .thread_name("hermes-net-rt")
            .enable_all()
            .build()
            .map_err(|e| e.to_string())
    });
    match init {
        Ok(rt) => Ok(rt),
        Err(msg) => Err(PyRuntimeError::new_err(format!(
            "failed initializing shared Hermes-Net Tokio runtime: {msg}"
        ))),
    }
}

fn map_hermes_err(err: HermesError) -> PyErr {
    match err {
        HermesError::Timeout => PyTimeoutError::new_err(err.to_string()),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

fn parse_node_id(bytes: &[u8]) -> PyResult<[u8; 32]> {
    bytes.try_into().map_err(|_| {
        PyValueError::new_err(format!(
            "peer_node_id must be exactly 32 bytes, got {}",
            bytes.len()
        ))
    })
}

fn parse_kb_hash(bytes: &[u8]) -> PyResult<[u8; 32]> {
    bytes.try_into().map_err(|_| {
        PyValueError::new_err(format!(
            "kb_hash must be exactly 32 bytes, got {}",
            bytes.len()
        ))
    })
}

fn parse_alignment_policy(policy: &str) -> PyResult<AlignmentPolicy> {
    match policy {
        "warn" | "warn_and_allow" => Ok(AlignmentPolicy::WarnAndAllow),
        "ontology" | "ontology_match_only" => Ok(AlignmentPolicy::OntologyMatchOnly),
        "strict" | "strict_match" => Ok(AlignmentPolicy::StrictMatch),
        other => Err(PyValueError::new_err(format!(
            "unknown alignment_policy '{other}' (expected 'warn', 'ontology', or 'strict')"
        ))),
    }
}

fn alignment_status_str(status: AlignmentStatus) -> &'static str {
    match status {
        AlignmentStatus::Aligned => "aligned",
        AlignmentStatus::VersionDrift { .. } => "version_drift",
        AlignmentStatus::OntologyMismatch { .. } => "ontology_mismatch",
        AlignmentStatus::LegacyUnadvertised => "legacy_unadvertised",
        _ => "unknown",
    }
}

fn build_optional_profile(
    kb_hash: Option<Vec<u8>>,
    codebook_version: u32,
    ontology_id: u32,
    feature_dim: u16,
) -> PyResult<Option<SemanticProfile>> {
    if kb_hash.is_none() && codebook_version == 0 && ontology_id == 0 && feature_dim == 0 {
        return Ok(None);
    }
    let hash = match kb_hash {
        Some(bytes) => parse_kb_hash(&bytes)?,
        None => [0u8; 32],
    };
    Ok(Some(SemanticProfile::new(
        hash,
        codebook_version,
        ontology_id,
        feature_dim,
    )))
}

fn profile_to_py_dict<'py>(
    py: Python<'py>,
    profile: Option<SemanticProfile>,
) -> PyResult<PyObject> {
    match profile {
        None => Ok(py.None()),
        Some(p) => {
            let d = PyDict::new_bound(py);
            d.set_item("kb_hash", PyBytes::new_bound(py, &p.kb_hash))?;
            d.set_item("codebook_version", p.codebook_version)?;
            d.set_item("ontology_id", p.ontology_id)?;
            d.set_item("feature_dim", p.feature_dim)?;
            Ok(d.into_py(py))
        }
    }
}

fn parse_routing_policy(policy: &str, include_legacy_peers: bool) -> PyResult<RoutingPolicy> {
    match policy {
        "broadcast" | "broadcast_all" => Ok(RoutingPolicy::BroadcastAll),
        "subscription" | "subscription_aware" => Ok(RoutingPolicy::SubscriptionAware {
            include_legacy_peers,
        }),
        other => Err(PyValueError::new_err(format!(
            "unknown routing_policy '{other}' (expected 'broadcast' or 'subscription')"
        ))),
    }
}

/// Computes a deterministic 32-byte SHA-256 `kb_hash` from arbitrary codebook or checkpoint bytes.
#[pyfunction]
pub fn compute_kb_hash<'py>(py: Python<'py>, data: &[u8]) -> Bound<'py, PyBytes> {
    let profile = SemanticProfile::from_codebook_bytes(data, 0, 0, 0);
    PyBytes::new_bound(py, &profile.kb_hash)
}

/// Returns the current timestamp in microseconds on Hermes-Net's unified process-wide monotonic clock
/// (matching `delivery_meta["stages"]` and `drain_send_stage_records()`).
#[pyfunction]
pub fn monotonic_now_us() -> u64 {
    core_monotonic_now_us()
}

/// High-performance, multi-peer, forward-secret semantic networking port exposed to Python MARL agents.
#[pyclass]
pub struct PyHermesPort {
    node_name: String,
    compress_by_default: bool,
    identity: NodeIdentity,
    alignment_policy: AlignmentPolicy,
    semantic_profile: Mutex<Option<SemanticProfile>>,
    send_stage_recorder: Option<Arc<RingSendStageRecorder>>,
    sender: HermesSender,
    receiver: Arc<tokio::sync::Mutex<HermesPort>>,
    control_receiver: Arc<tokio::sync::Mutex<mpsc::Receiver<ControlMessage>>>,
}

#[pymethods]
impl PyHermesPort {
    /// Creates a new `PyHermesPort`, binds its asynchronous UDP socket, and launches the
    /// background multi-peer cryptographic handshake & AEAD I/O runtime on the shared thread pool.
    #[new]
    #[pyo3(signature = (
        node_name,
        task_id,
        listen_addr,
        peer_addr=None,
        peer_addrs=None,
        compress=false,
        partial_delivery_ratio=None,
        progressive_step_ratio=None,
        assembly_timeout_ms=200,
        max_fragment_payload=DEFAULT_MAX_FRAGMENT_PAYLOAD,
        freshness_queue=false,
        fec_prefix_ratio=None,
        fec_parity_ratio=0.5,
        telemetry_interval_ms=Some(250),
        kb_hash=None,
        codebook_version=0,
        ontology_id=0,
        feature_dim=0,
        alignment_policy="warn",
        routing_policy="broadcast",
        skip_misaligned_broadcast=false,
        peer_timeout_ms=None,
        subscription_sync_interval_ms=Some(2000),
        fragment_pacing_burst=Some(24),
        fragment_pacing_delay_ms=1,
        key_rotation_max_age_ms=None,
        key_rotation_max_packets=None,
        recv_buf_bytes=None,
        send_buf_bytes=None,
        relay_addr=None,
        shm_ring_capacity=None,
        direct_upgrade_interval_ms=Some(2000),
        direct_fallback_timeout_ms=Some(4000),
        record_send_stages=0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        node_name: &str,
        task_id: u32,
        listen_addr: &str,
        peer_addr: Option<String>,
        peer_addrs: Option<Vec<String>>,
        compress: bool,
        partial_delivery_ratio: Option<f32>,
        progressive_step_ratio: Option<f32>,
        assembly_timeout_ms: u64,
        max_fragment_payload: usize,
        freshness_queue: bool,
        fec_prefix_ratio: Option<f32>,
        fec_parity_ratio: f32,
        telemetry_interval_ms: Option<u64>,
        kb_hash: Option<Vec<u8>>,
        codebook_version: u32,
        ontology_id: u32,
        feature_dim: u16,
        alignment_policy: &str,
        routing_policy: &str,
        skip_misaligned_broadcast: bool,
        peer_timeout_ms: Option<u64>,
        subscription_sync_interval_ms: Option<u64>,
        fragment_pacing_burst: Option<usize>,
        fragment_pacing_delay_ms: u64,
        key_rotation_max_age_ms: Option<u64>,
        key_rotation_max_packets: Option<u64>,
        recv_buf_bytes: Option<usize>,
        send_buf_bytes: Option<usize>,
        relay_addr: Option<String>,
        shm_ring_capacity: Option<usize>,
        direct_upgrade_interval_ms: Option<u64>,
        direct_fallback_timeout_ms: Option<u64>,
        record_send_stages: usize,
    ) -> PyResult<Self> {
        let rt = shared_runtime()?;
        let identity = NodeIdentity::generate();
        let policy_enum = parse_alignment_policy(alignment_policy)?;
        let routing_enum = parse_routing_policy(routing_policy, true)?;
        let profile = build_optional_profile(kb_hash, codebook_version, ontology_id, feature_dim)?;

        let is_unix = listen_addr.starts_with("unix://");
        let is_shm = listen_addr.starts_with("shm://");
        let pacing = match fragment_pacing_burst {
            Some(burst) if burst > 0 && fragment_pacing_delay_ms > 0 && !is_unix && !is_shm => {
                Some(FragmentPacingConfig::new(
                    burst,
                    Duration::from_millis(fragment_pacing_delay_ms),
                ))
            }
            _ => None,
        };
        let eff_max_frag = if is_shm && max_fragment_payload == DEFAULT_MAX_FRAGMENT_PAYLOAD {
            1024 * 1024
        } else {
            max_fragment_payload
        };

        let key_rotation = if key_rotation_max_age_ms.is_some()
            || key_rotation_max_packets.is_some()
        {
            Some(KeyRotationPolicy::new(
                key_rotation_max_age_ms.map(Duration::from_millis),
                key_rotation_max_packets,
            ))
        } else {
            None
        };

        let mut config = HermesPortConfig::new(task_id)
            .with_identity(identity.clone())
            .with_compression(compress)
            .with_max_fragment_payload(eff_max_frag)
            .with_queue_policy(if freshness_queue {
                OutboundQueuePolicy::FreshnessLatestPerTask
            } else {
                OutboundQueuePolicy::Fifo
            })
            .with_telemetry_interval(telemetry_interval_ms.map(Duration::from_millis))
            .with_semantic_profile(profile)
            .with_alignment_policy(policy_enum)
            .with_routing_policy(routing_enum)
            .with_skip_misaligned_broadcast(skip_misaligned_broadcast)
            .with_peer_timeout(peer_timeout_ms.map(Duration::from_millis))
            .with_subscription_sync_interval(
                subscription_sync_interval_ms.map(Duration::from_millis),
            )
            .with_fragment_pacing(pacing)
            .with_key_rotation(key_rotation)
            .with_direct_upgrade_interval(direct_upgrade_interval_ms.map(Duration::from_millis))
            .with_direct_fallback_timeout(direct_fallback_timeout_ms.map(Duration::from_millis));

        if let Some(prefix_ratio) = fec_prefix_ratio {
            config = config.with_fec(Some(FecConfig::new(prefix_ratio, fec_parity_ratio)));
        }

        let normalize_peer = |addr: String| -> String {
            #[cfg(unix)]
            if is_unix {
                return strip_unix_prefix(&addr).to_string();
            }
            #[cfg(unix)]
            if is_shm {
                return strip_shm_prefix(&addr).to_string();
            }
            addr
        };
        if let Some(peer) = peer_addr {
            config = config.with_peer_addr(normalize_peer(peer));
        }
        if let Some(peers) = peer_addrs {
            config = config.with_peer_addrs(peers.into_iter().map(normalize_peer));
        }

        let assembly_timeout = Duration::from_millis(assembly_timeout_ms);
        let policy = match (progressive_step_ratio, partial_delivery_ratio) {
            (Some(step), min_opt) => DeliveryPolicy::ProgressivePrefix {
                min_prefix_ratio: min_opt.unwrap_or(0.25).clamp(0.0, 1.0),
                step_ratio: step.clamp(0.0, 1.0),
                assembly_timeout,
            },
            (None, Some(ratio)) => DeliveryPolicy::PrefixPartial {
                min_prefix_ratio: ratio.clamp(0.0, 1.0),
                assembly_timeout,
            },
            (None, None) => DeliveryPolicy::CompleteOnly { assembly_timeout },
        };
        config = config.with_delivery_policy(policy);

        let (send_stage_recorder, policies) = if record_send_stages > 0 {
            let rec = Arc::new(RingSendStageRecorder::new(record_send_stages));
            let hook: Arc<dyn hermes_net_core::SendStageHook> = rec.clone();
            (Some(rec), PortPolicies::new().with_send_stage_hook(hook))
        } else {
            (None, PortPolicies::default())
        };

        let mut secret = identity.to_secret_bytes();
        let mut port = rt
            .block_on(async {
                if is_shm {
                    #[cfg(unix)]
                    {
                        let cap = shm_ring_capacity.unwrap_or(DEFAULT_SHM_RING_CAPACITY);
                        let transport = ShmTransport::bind_with_capacity(listen_addr, cap, true)
                            .map_err(HermesError::from)?;
                        return HermesPort::spawn_with_policies(transport, config, policies);
                    }
                    #[cfg(not(unix))]
                    {
                        let _ = shm_ring_capacity;
                        return Err(HermesError::MalformedPacket(
                            "shm:// transport is only supported on Unix platforms".to_string(),
                        ));
                    }
                }
                if is_unix {
                    #[cfg(unix)]
                    {
                        let transport = UnixDatagramTransport::bind(listen_addr)
                            .map_err(HermesError::from)?;
                        return HermesPort::spawn_with_policies(transport, config, policies);
                    }
                    #[cfg(not(unix))]
                    {
                        return Err(HermesError::MalformedPacket(
                            "unix:// transport is only supported on Unix platforms".to_string(),
                        ));
                    }
                }
                if let Some(relay) = relay_addr {
                    let transport = RelayTransport::bind(
                        listen_addr,
                        relay,
                        secret,
                        RelayTransportConfig::default(),
                    )
                    .await
                    .map_err(HermesError::from);
                    secret.fill(0);
                    return HermesPort::spawn_with_policies(transport?, config, policies);
                }
                secret.fill(0);
                let transport = if recv_buf_bytes.is_some() || send_buf_bytes.is_some() {
                    UdpTransport::bind_with_buffers(listen_addr, recv_buf_bytes, send_buf_bytes)
                        .await
                        .map_err(HermesError::from)?
                } else {
                    UdpTransport::bind(listen_addr)
                        .await
                        .map_err(HermesError::from)?
                };
                HermesPort::spawn_with_policies(transport, config, policies)
            })
            .map_err(map_hermes_err)?;
        let sender = port.sender();
        let control_rx = port
            .take_control_rx()
            .ok_or_else(|| PyRuntimeError::new_err("missing control receiver"))?;

        Ok(Self {
            node_name: node_name.to_string(),
            compress_by_default: compress,
            identity,
            alignment_policy: policy_enum,
            semantic_profile: Mutex::new(profile),
            send_stage_recorder,
            sender,
            receiver: Arc::new(tokio::sync::Mutex::new(port)),
            control_receiver: Arc::new(tokio::sync::Mutex::new(control_rx)),
        })
    }

    /// Logical agent name assigned at construction.
    #[getter]
    pub fn node_name(&self) -> &str {
        &self.node_name
    }

    /// Bound local UDP socket address string (e.g. `"127.0.0.1:8001"`).
    #[getter]
    pub fn local_addr(&self) -> &str {
        self.sender.local_addr()
    }

    /// Primary semantic task domain identifier.
    #[getter]
    pub fn task_id(&self) -> u32 {
        self.sender.task_id()
    }

    /// 32-byte Ed25519 public key serving as the globally unique Node ID.
    #[getter]
    pub fn node_id(&self) -> Vec<u8> {
        self.sender.node_id().to_vec()
    }

    /// Connects or adds a peer address, initiating a forward-secret authenticated handshake.
    pub fn connect(&self, py: Python<'_>, peer_addr: &str) -> PyResult<()> {
        self.add_peer(py, peer_addr)
    }

    /// Adds a peer address to this port's multi-peer session mesh.
    pub fn add_peer(&self, py: Python<'_>, peer_addr: &str) -> PyResult<()> {
        let rt = shared_runtime()?;
        let sender = self.sender.clone();
        let peer = peer_addr.to_string();
        py.allow_threads(|| rt.block_on(sender.add_peer(peer)))
            .map_err(map_hermes_err)
    }

    /// Removes an authenticated peer session by its 32-byte `peer_node_id`.
    pub fn remove_peer(&self, py: Python<'_>, peer_node_id: Vec<u8>) -> PyResult<()> {
        let rt = shared_runtime()?;
        let node_id = parse_node_id(&peer_node_id)?;
        let sender = self.sender.clone();
        py.allow_threads(|| rt.block_on(sender.remove_peer(node_id)))
            .map_err(map_hermes_err)
    }

    /// Subscribes this port to receive packets on an additional semantic `task_id`.
    pub fn subscribe_task(&self, py: Python<'_>, task_id: u32) -> PyResult<()> {
        let rt = shared_runtime()?;
        let sender = self.sender.clone();
        py.allow_threads(|| rt.block_on(sender.subscribe_task(task_id)))
            .map_err(map_hermes_err)
    }

    /// Unsubscribes this port from `task_id`.
    pub fn unsubscribe_task(&self, py: Python<'_>, task_id: u32) -> PyResult<()> {
        let rt = shared_runtime()?;
        let sender = self.sender.clone();
        py.allow_threads(|| rt.block_on(sender.unsubscribe_task(task_id)))
            .map_err(map_hermes_err)
    }

    /// Updates this port's semantic knowledge-base / codebook profile and triggers authenticated
    /// forward-secret hot re-handshakes with all connected peers.
    #[pyo3(signature = (kb_hash=None, codebook_version=0, ontology_id=0, feature_dim=0))]
    pub fn update_semantic_profile(
        &self,
        py: Python<'_>,
        kb_hash: Option<Vec<u8>>,
        codebook_version: u32,
        ontology_id: u32,
        feature_dim: u16,
    ) -> PyResult<()> {
        let rt = shared_runtime()?;
        let profile = build_optional_profile(kb_hash, codebook_version, ontology_id, feature_dim)?;
        if let Ok(mut guard) = self.semantic_profile.lock() {
            *guard = profile;
        }
        let sender = self.sender.clone();
        py.allow_threads(|| rt.block_on(sender.update_semantic_profile(profile)))
            .map_err(map_hermes_err)
    }

    /// Starts Ed25519-signed LAN peer discovery bound to this port's identity and task domain.
    #[pyo3(signature = (
        bind_addr=None,
        multicast_group=Some("239.255.72.78"),
        announce_targets=None,
        filter_task_ids=None,
        announce_interval_ms=500,
        peer_ttl_ms=10000,
        auto_dial=true
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn start_lan_discovery(
        &self,
        py: Python<'_>,
        bind_addr: Option<String>,
        multicast_group: Option<&str>,
        announce_targets: Option<Vec<String>>,
        filter_task_ids: Option<Vec<u32>>,
        announce_interval_ms: u64,
        peer_ttl_ms: u64,
        auto_dial: bool,
    ) -> PyResult<PyLanDiscovery> {
        let rt = shared_runtime()?;
        let advertise_addr: SocketAddr = self.sender.local_addr().parse().map_err(|e| {
            PyValueError::new_err(format!("invalid local_addr for discovery: {e}"))
        })?;
        let profile = self
            .semantic_profile
            .lock()
            .map(|g| *g)
            .unwrap_or(None);

        let mut cfg = LanDiscoveryConfig::new(
            self.identity.clone(),
            advertise_addr,
            self.sender.task_id(),
        )
        .with_semantic_profile(profile)
        .with_alignment_policy(self.alignment_policy)
        .with_announce_interval(Duration::from_millis(announce_interval_ms))
        .with_peer_ttl(Duration::from_millis(peer_ttl_ms));

        if let Some(addr) = bind_addr {
            cfg = cfg.with_bind_addr(addr);
        } else {
            cfg = cfg.with_bind_addr(format!("0.0.0.0:{DEFAULT_DISCOVERY_PORT}"));
        }

        let default_targets = match multicast_group {
            Some(group_str) => {
                let ip: Ipv4Addr = group_str.parse().map_err(|e| {
                    PyValueError::new_err(format!("invalid multicast_group IPv4 '{group_str}': {e}"))
                })?;
                cfg = cfg.with_multicast_group(Some(ip));
                vec![format!("{ip}:{DEFAULT_DISCOVERY_PORT}")]
            }
            None => {
                cfg = cfg.with_multicast_group(None);
                Vec::new()
            }
        };
        cfg = cfg.with_announce_targets(announce_targets.unwrap_or(default_targets));

        if let Some(tasks) = filter_task_ids {
            cfg = cfg.with_filter_task_ids(Some(tasks));
        }

        let sender = self.sender.clone();
        let disc = py
            .allow_threads(|| {
                rt.block_on(async move {
                    if auto_dial {
                        LanDiscovery::spawn_with_sender(cfg, sender).await
                    } else {
                        LanDiscovery::spawn(cfg).await
                    }
                })
            })
            .map_err(map_hermes_err)?;

        Ok(PyLanDiscovery {
            local_addr: disc.local_addr().to_string(),
            inner: Mutex::new(Some(disc)),
        })
    }

    /// Sends an AEAD-encrypted opaque control-plane frame (`FLAG_CONTROL_PLANE`) to a specific
    /// peer (`peer_node_id`) or broadcasts it to all authenticated peers when `peer_node_id` is `None`.
    #[pyo3(signature = (channel_id, payload, peer_node_id=None))]
    pub fn send_control_frame(
        &self,
        py: Python<'_>,
        channel_id: u16,
        payload: &[u8],
        peer_node_id: Option<Vec<u8>>,
    ) -> PyResult<()> {
        let rt = shared_runtime()?;
        let target = match peer_node_id {
            Some(bytes) => Some(parse_node_id(&bytes)?),
            None => None,
        };
        let payload_bytes = Bytes::copy_from_slice(payload);
        let sender = self.sender.clone();
        py.allow_threads(|| {
            rt.block_on(async move {
                match target {
                    Some(node_id) => {
                        sender
                            .send_control_frame(node_id, channel_id, payload_bytes)
                            .await
                    }
                    None => sender.broadcast_control_frame(channel_id, payload_bytes).await,
                }
            })
        })
        .map_err(map_hermes_err)
    }

    /// Receives the next authenticated opaque control-plane frame (`FLAG_CONTROL_PLANE`),
    /// releasing the GIL while waiting.
    #[pyo3(signature = (timeout_ms=None))]
    pub fn recv_control_frame<'py>(
        &self,
        py: Python<'py>,
        timeout_ms: Option<u64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rt = shared_runtime()?;
        let ctrl_rx = Arc::clone(&self.control_receiver);
        let msg = py
            .allow_threads(|| {
                rt.block_on(async move {
                    let mut guard = ctrl_rx.lock().await;
                    match timeout_ms {
                        Some(ms) => match tokio::time::timeout(
                            Duration::from_millis(ms),
                            guard.recv(),
                        )
                        .await
                        {
                            Ok(Some(m)) => Ok(m),
                            Ok(None) => Err(HermesError::ChannelClosed),
                            Err(_) => Err(HermesError::Timeout),
                        },
                        None => guard.recv().await.ok_or(HermesError::ChannelClosed),
                    }
                })
            })
            .map_err(map_hermes_err)?;

        let d = PyDict::new_bound(py);
        d.set_item("source_node", PyBytes::new_bound(py, &msg.source_node))?;
        d.set_item("channel_id", msg.channel_id)?;
        d.set_item("timestamp_ms", msg.timestamp_ms)?;
        d.set_item("payload", PyBytes::new_bound(py, &msg.payload))?;
        Ok(d)
    }

    /// Dynamically updates Prefix UEP-FEC parameters at runtime (`prefix_ratio=None` disables FEC).
    #[pyo3(signature = (prefix_ratio=None, parity_ratio=0.5))]
    pub fn set_fec_config(
        &self,
        py: Python<'_>,
        prefix_ratio: Option<f32>,
        parity_ratio: f32,
    ) -> PyResult<()> {
        let rt = shared_runtime()?;
        let cfg = prefix_ratio.map(|p| FecConfig::new(p, parity_ratio));
        let sender = self.sender.clone();
        py.allow_threads(|| rt.block_on(sender.set_fec_config(cfg)))
            .map_err(map_hermes_err)
    }

    /// Dynamically updates the broadcast routing policy (`"broadcast"` or `"subscription"`).
    #[pyo3(signature = (policy, include_legacy_peers=true))]
    pub fn set_routing_policy(
        &self,
        py: Python<'_>,
        policy: &str,
        include_legacy_peers: bool,
    ) -> PyResult<()> {
        let rt = shared_runtime()?;
        let routing = parse_routing_policy(policy, include_legacy_peers)?;
        let sender = self.sender.clone();
        py.allow_threads(|| rt.block_on(sender.set_routing_policy(routing)))
            .map_err(map_hermes_err)
    }

    /// Returns a lock-free snapshot of the current pre-encryption outbound scheduler backlog.
    pub fn queue_backlog(&self) -> usize {
        self.sender.queue_backlog()
    }

    /// Returns a list of dicts describing currently connected authenticated peers.
    pub fn peers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let items = self.sender.peers();
        let list = PyList::empty_bound(py);
        for info in items {
            let d = PyDict::new_bound(py);
            d.set_item("node_id", info.node_id.to_vec())?;
            d.set_item("peer_addr", info.peer_addr)?;
            d.set_item("established_at_ms", info.established_at_ms)?;
            d.set_item("last_seen_ms", info.last_seen_ms)?;
            d.set_item("alignment", alignment_status_str(info.alignment))?;
            d.set_item(
                "semantic_profile",
                profile_to_py_dict(py, info.semantic_profile)?,
            )?;
            d.set_item("subscribed_tasks", info.subscribed_tasks)?;
            list.append(d)?;
        }
        Ok(list)
    }

    /// Returns `True` once at least one authenticated X25519 + Ed25519 session is established.
    pub fn is_ready(&self) -> bool {
        self.sender.is_ready()
    }

    /// Blocks (releasing the GIL) until at least one peer handshake completes or `timeout_ms` elapses.
    #[pyo3(signature = (timeout_ms=5000))]
    pub fn wait_ready(&self, py: Python<'_>, timeout_ms: u64) -> PyResult<()> {
        self.wait_peers(py, 1, timeout_ms)
    }

    /// Blocks (releasing the GIL) until at least `min_peers` authenticated peers are ready.
    #[pyo3(signature = (min_peers, timeout_ms=5000))]
    pub fn wait_peers(&self, py: Python<'_>, min_peers: usize, timeout_ms: u64) -> PyResult<()> {
        let rt = shared_runtime()?;
        let sender = self.sender.clone();
        py.allow_threads(|| {
            rt.block_on(sender.wait_peers(min_peers, Duration::from_millis(timeout_ms)))
        })
        .map_err(map_hermes_err)
    }

    /// Sends a C-contiguous `float32` NumPy array (or PyTorch Tensor) over the AEAD-encrypted link.
    ///
    /// Supports optional targeted unicast (`peer_node_id`), task domain override (`task_id`),
    /// LZ4 compression (`compress=True`), online quantization (`quantize="fp16" | "int8"`),
    /// ISFR prefix truncation (`prefix_ratio=0.5`), Semantic ABR (`auto_adapt=True`),
    /// and critical control framing (`critical=True`).
    #[pyo3(signature = (
        tensor,
        task_id=None,
        compress=None,
        quantize=None,
        critical=false,
        peer_node_id=None,
        prefix_ratio=None,
        auto_adapt=false,
        priority=DEFAULT_SEND_PRIORITY,
        ttl_ms=None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn send_tensor(
        &self,
        py: Python<'_>,
        tensor: &Bound<'_, PyAny>,
        task_id: Option<u32>,
        compress: Option<bool>,
        quantize: Option<&str>,
        critical: bool,
        peer_node_id: Option<Vec<u8>>,
        prefix_ratio: Option<f32>,
        auto_adapt: bool,
        priority: u8,
        ttl_ms: Option<u64>,
    ) -> PyResult<()> {
        let rt = shared_runtime()?;
        let target_node = match peer_node_id {
            Some(bytes) => Some(parse_node_id(&bytes)?),
            None => None,
        };

        let mut effective_quantize = quantize;
        let mut effective_prefix = prefix_ratio;
        if auto_adapt && !critical {
            let advices = self.sender.link_advice();
            let chosen = match target_node {
                Some(id) => advices.into_iter().find(|a| a.peer_node_id == id),
                None => advices.into_iter().max_by(|a, b| {
                    a.metrics
                        .loss_rate
                        .total_cmp(&b.metrics.loss_rate)
                        .then_with(|| a.metrics.srtt_ms.total_cmp(&b.metrics.srtt_ms))
                }),
            };
            if let Some(advice) = chosen {
                if effective_quantize.is_none() {
                    effective_quantize = Some(advice.quantize.as_str());
                }
                if effective_prefix.is_none() && advice.prefix_ratio < 1.0 {
                    effective_prefix = Some(advice.prefix_ratio);
                }
            }
        }

        let (dims, dtype, raw_bytes) =
            py_tensor_to_latent(tensor, effective_quantize, effective_prefix)?;
        let options = SendOptions {
            task_id,
            compress: compress.unwrap_or(self.compress_by_default),
            critical,
            priority,
            deadline: ttl_ms.and_then(|ms| Instant::now().checked_add(Duration::from_millis(ms))),
        };
        let sender = self.sender.clone();
        py.allow_threads(|| {
            rt.block_on(async move {
                match target_node {
                    Some(node_id) => {
                        sender
                            .send_latent_to(node_id, dims, dtype, raw_bytes, options)
                            .await
                    }
                    None => {
                        sender
                            .send_latent_with_options(dims, dtype, raw_bytes, options)
                            .await
                    }
                }
            })
        })
        .map_err(map_hermes_err)
    }

    /// Sends a discrete semantic token sequence (`list[int]`) over the AEAD-encrypted link.
    #[pyo3(signature = (
        tokens,
        task_id=None,
        compress=None,
        critical=false,
        peer_node_id=None,
        priority=DEFAULT_SEND_PRIORITY,
        ttl_ms=None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn send_tokens(
        &self,
        py: Python<'_>,
        tokens: Vec<u32>,
        task_id: Option<u32>,
        compress: Option<bool>,
        critical: bool,
        peer_node_id: Option<Vec<u8>>,
        priority: u8,
        ttl_ms: Option<u64>,
    ) -> PyResult<()> {
        let rt = shared_runtime()?;
        let options = SendOptions {
            task_id,
            compress: compress.unwrap_or(self.compress_by_default),
            critical,
            priority,
            deadline: ttl_ms.and_then(|ms| Instant::now().checked_add(Duration::from_millis(ms))),
        };
        let target_node = match peer_node_id {
            Some(bytes) => Some(parse_node_id(&bytes)?),
            None => None,
        };
        let sender = self.sender.clone();
        py.allow_threads(|| {
            rt.block_on(async move {
                match target_node {
                    Some(node_id) => sender.send_tokens_to(node_id, tokens, options).await,
                    None => sender.send_tokens_with_options(tokens, options).await,
                }
            })
        })
        .map_err(map_hermes_err)
    }

    /// Sends raw binary bytes over the AEAD-encrypted link with optional task routing and priority.
    #[pyo3(signature = (
        data,
        task_id=None,
        compress=None,
        critical=false,
        peer_node_id=None,
        priority=DEFAULT_SEND_PRIORITY,
        ttl_ms=None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn send_raw(
        &self,
        py: Python<'_>,
        data: &[u8],
        task_id: Option<u32>,
        compress: Option<bool>,
        critical: bool,
        peer_node_id: Option<Vec<u8>>,
        priority: u8,
        ttl_ms: Option<u64>,
    ) -> PyResult<()> {
        let rt = shared_runtime()?;
        let options = SendOptions {
            task_id,
            compress: compress.unwrap_or(self.compress_by_default),
            critical,
            priority,
            deadline: ttl_ms.and_then(|ms| Instant::now().checked_add(Duration::from_millis(ms))),
        };
        let target_node = match peer_node_id {
            Some(bytes) => Some(parse_node_id(&bytes)?),
            None => None,
        };
        let raw = Bytes::copy_from_slice(data);
        let sender = self.sender.clone();
        py.allow_threads(|| {
            rt.block_on(async move {
                match target_node {
                    Some(node_id) => sender.send_raw_to(node_id, raw, options).await,
                    None => sender.send_raw_with_options(raw, options).await,
                }
            })
        })
        .map_err(map_hermes_err)
    }

    /// Subscribes to asynchronous peer lifecycle events (`connected`, `rehandshaken`,
    /// `profile_updated`, `subscriptions_changed`, `evicted_timeout`, `removed`).
    pub fn subscribe_events(&self) -> PyPeerEventStream {
        PyPeerEventStream {
            rx: Arc::new(tokio::sync::Mutex::new(self.sender.subscribe_events())),
        }
    }

    /// Waits for the next authenticated & decrypted semantic packet (releasing the GIL while waiting)
    /// and returns a NumPy `ndarray` (default) or zero-copy [`DlpackTensor`] (`as_dlpack=True`),
    /// `list[int]`, or `bytes`.
    #[pyo3(signature = (timeout_ms=None, as_dlpack=false))]
    pub fn recv_tensor<'py>(
        &self,
        py: Python<'py>,
        timeout_ms: Option<u64>,
        as_dlpack: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let rt = shared_runtime()?;
        let receiver = Arc::clone(&self.receiver);
        let packet = py
            .allow_threads(|| {
                rt.block_on(async move {
                    let mut guard = receiver.lock().await;
                    match timeout_ms {
                        Some(ms) => guard.recv_timeout(Duration::from_millis(ms)).await,
                        None => guard.recv().await.ok_or(HermesError::ChannelClosed),
                    }
                })
            })
            .map_err(map_hermes_err)?;

        payload_to_py(py, packet.payload, as_dlpack)
    }

    /// Waits for the next authenticated & decrypted semantic packet (releasing the GIL while waiting)
    /// and returns a dict with header metadata (`source_node`, `task_id`, `sequence_id`,
    /// `timestamp_ms`, `flags`), erasure-aware `delivery_meta`, and decoded `payload` (NumPy
    /// `ndarray` or zero-copy [`DlpackTensor`] when `as_dlpack=True`).
    #[pyo3(signature = (timeout_ms=None, as_dlpack=false))]
    pub fn recv_packet<'py>(
        &self,
        py: Python<'py>,
        timeout_ms: Option<u64>,
        as_dlpack: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rt = shared_runtime()?;
        let receiver = Arc::clone(&self.receiver);
        let received = py
            .allow_threads(|| {
                rt.block_on(async move {
                    let mut guard = receiver.lock().await;
                    match timeout_ms {
                        Some(ms) => guard.recv_with_meta_timeout(Duration::from_millis(ms)).await,
                        None => guard
                            .recv_with_meta()
                            .await
                            .ok_or(HermesError::ChannelClosed),
                    }
                })
            })
            .map_err(map_hermes_err)?;

        let payload = payload_to_py(py, received.packet.payload, as_dlpack)?;
        let d = PyDict::new_bound(py);
        d.set_item(
            "source_node",
            PyBytes::new_bound(py, &received.packet.header.source_node),
        )?;
        d.set_item("task_id", received.packet.header.task_id)?;
        d.set_item("sequence_id", received.packet.header.sequence_id)?;
        d.set_item("timestamp_ms", received.packet.header.timestamp_ms)?;
        d.set_item("flags", received.packet.header.flags)?;
        d.set_item("delivery_meta", delivery_meta_to_py(py, &received.meta)?)?;
        d.set_item("payload", payload)?;
        Ok(d)
    }

    /// Returns a list of per-peer real-time network telemetry dicts (EWMA RTT, min RTT,
    /// queueing delay, jitter, loss, burst-loss structure, and backlog).
    pub fn link_metrics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty_bound(py);
        for m in self.sender.link_metrics() {
            let d = PyDict::new_bound(py);
            d.set_item("peer_node_id", m.peer_node_id.to_vec())?;
            d.set_item("srtt_ms", m.srtt_ms)?;
            d.set_item("min_rtt_ms", m.min_rtt_ms)?;
            d.set_item("queueing_delay_ms", m.queueing_delay_ms)?;
            d.set_item("jitter_ms", m.jitter_ms)?;
            d.set_item("loss_rate", m.loss_rate)?;
            d.set_item("rx_mean_burst_len", m.rx_mean_burst_len)?;
            d.set_item("rx_burst_continuation_prob", m.rx_burst_continuation_prob)?;
            d.set_item("rx_lag1_autocorr", m.rx_lag1_autocorr)?;
            d.set_item("outbound_backlog", m.outbound_backlog)?;
            d.set_item("samples", m.samples)?;
            list.append(d)?;
        }
        Ok(list)
    }

    /// Drains recorded send-side monotonic microsecond stage records (populated when constructed
    /// with `record_send_stages > 0`).
    pub fn drain_send_stage_records<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty_bound(py);
        let Some(rec) = &self.send_stage_recorder else {
            return Ok(list);
        };
        for r in rec.drain() {
            let d = PyDict::new_bound(py);
            d.set_item("target_node", PyBytes::new_bound(py, &r.target_node))?;
            d.set_item("task_id", r.task_id)?;
            d.set_item("sequence_id", r.sequence_id)?;
            d.set_item("msg_id", r.msg_id)?;
            d.set_item("data_fragments", r.data_fragments)?;
            d.set_item("fec_parity_shards", r.fec_parity_shards)?;
            d.set_item("payload_bytes", r.payload_bytes)?;
            d.set_item("wire_bytes", r.wire_bytes)?;
            d.set_item("enqueue_us", r.enqueue_us)?;
            d.set_item("fragment_us", r.fragment_us)?;
            d.set_item("wire_tx_start_us", r.wire_tx_start_us)?;
            d.set_item("wire_tx_end_us", r.wire_tx_end_us)?;
            d.set_item("queue_and_encode_latency_us", r.queue_and_encode_latency_us())?;
            d.set_item("wire_tx_duration_us", r.wire_tx_duration_us())?;
            d.set_item("total_send_latency_us", r.total_send_latency_us())?;
            list.append(d)?;
        }
        Ok(list)
    }

    /// Returns a list of actionable queue- and congestion-aware Semantic ABR advice dicts per peer.
    pub fn link_advice<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty_bound(py);
        for a in self.sender.link_advice() {
            list.append(link_advice_to_py(py, a)?)?;
        }
        Ok(list)
    }

    /// Hot-updates queue- and congestion-aware Semantic ABR thresholds & weights at runtime.
    #[pyo3(signature = (
        moderate_loss=None,
        severe_loss=None,
        moderate_rtt_ms=None,
        severe_rtt_ms=None,
        moderate_backlog=None,
        severe_backlog=None,
        backlog_weight=None,
        loss_weight=None,
        rtt_weight=None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_abr_config(
        &self,
        moderate_loss: Option<f32>,
        severe_loss: Option<f32>,
        moderate_rtt_ms: Option<f32>,
        severe_rtt_ms: Option<f32>,
        moderate_backlog: Option<usize>,
        severe_backlog: Option<usize>,
        backlog_weight: Option<f32>,
        loss_weight: Option<f32>,
        rtt_weight: Option<f32>,
    ) {
        let mut cfg = self.sender.abr_config();
        if let Some(v) = moderate_loss {
            cfg.moderate_loss = v;
        }
        if let Some(v) = severe_loss {
            cfg.severe_loss = v;
        }
        if let Some(v) = moderate_rtt_ms {
            cfg.moderate_rtt_ms = v;
        }
        if let Some(v) = severe_rtt_ms {
            cfg.severe_rtt_ms = v;
        }
        if let Some(v) = moderate_backlog {
            cfg.moderate_backlog = v;
        }
        if let Some(v) = severe_backlog {
            cfg.severe_backlog = v;
        }
        if let Some(v) = backlog_weight {
            cfg.backlog_weight = v;
        }
        if let Some(v) = loss_weight {
            cfg.loss_weight = v;
        }
        if let Some(v) = rtt_weight {
            cfg.rtt_weight = v;
        }
        self.sender.set_abr_config(cfg);
    }

    /// Computes a single **RQ-NAC** coverage-quantile multicast Semantic ABR advice dict across
    /// all connected peers (`coverage_quantile` in `(0.0, 1.0]`, default `0.9`), or `None` if no
    /// peers are connected.
    #[pyo3(signature = (coverage_quantile=0.9))]
    pub fn multicast_link_advice<'py>(
        &self,
        py: Python<'py>,
        coverage_quantile: f32,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        match self.sender.multicast_link_advice(coverage_quantile) {
            Some(a) => Ok(Some(link_advice_to_py(py, a)?)),
            None => Ok(None),
        }
    }

    /// Returns a dictionary of packet throughput, active peers, and security drop counters.
    pub fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let snap = self.sender.stats();
        let dict = PyDict::new_bound(py);
        dict.set_item("packets_sent", snap.packets_sent)?;
        dict.set_item("packets_received", snap.packets_received)?;
        dict.set_item("packets_dropped_crypto", snap.packets_dropped_crypto)?;
        dict.set_item("packets_dropped_replay", snap.packets_dropped_replay)?;
        dict.set_item("packets_dropped_malformed", snap.packets_dropped_malformed)?;
        dict.set_item("packets_dropped_alignment", snap.packets_dropped_alignment)?;
        dict.set_item("handshakes_completed", snap.handshakes_completed)?;
        dict.set_item("partial_packets_delivered", snap.partial_packets_delivered)?;
        dict.set_item("packets_superseded_stale", snap.packets_superseded_stale)?;
        dict.set_item("fec_fragments_recovered", snap.fec_fragments_recovered)?;
        dict.set_item("active_peers", snap.active_peers)?;
        dict.set_item("data_bytes_sent", snap.data_bytes_sent)?;
        dict.set_item("data_bytes_recv", snap.data_bytes_recv)?;
        dict.set_item("control_bytes_sent", snap.control_bytes_sent)?;
        dict.set_item("control_bytes_recv", snap.control_bytes_recv)?;
        dict.set_item("control_frames_sent", snap.control_frames_sent)?;
        dict.set_item("control_frames_recv", snap.control_frames_recv)?;
        dict.set_item("peers_evicted_timeout", snap.peers_evicted_timeout)?;
        dict.set_item("packets_skipped_routing", snap.packets_skipped_routing)?;
        dict.set_item("key_rotations_completed", snap.key_rotations_completed)?;
        dict.set_item("peer_migrations", snap.peer_migrations)?;
        dict.set_item("direct_upgrades_completed", snap.direct_upgrades_completed)?;
        dict.set_item("packets_dropped_expired", snap.packets_dropped_expired)?;
        Ok(dict)
    }

    /// Renders live port counters, queue backlog, and per-peer telemetry in zero-dependency
    /// Prometheus / OpenMetrics 1.0 text exposition format.
    pub fn render_openmetrics(&self) -> String {
        self.sender.render_openmetrics()
    }
}

fn link_advice_to_py<'py>(py: Python<'py>, a: LinkAdvice) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("peer_node_id", a.peer_node_id.to_vec())?;
    d.set_item("quantize", a.quantize.as_str())?;
    d.set_item("prefix_ratio", a.prefix_ratio)?;
    d.set_item("fec_parity_ratio", a.fec_parity_ratio)?;
    d.set_item("congestion_score", a.congestion_score)?;
    d.set_item("srtt_ms", a.metrics.srtt_ms)?;
    d.set_item("min_rtt_ms", a.metrics.min_rtt_ms)?;
    d.set_item("queueing_delay_ms", a.metrics.queueing_delay_ms)?;
    d.set_item("jitter_ms", a.metrics.jitter_ms)?;
    d.set_item("loss_rate", a.metrics.loss_rate)?;
    d.set_item("rx_mean_burst_len", a.metrics.rx_mean_burst_len)?;
    d.set_item(
        "rx_burst_continuation_prob",
        a.metrics.rx_burst_continuation_prob,
    )?;
    d.set_item("rx_lag1_autocorr", a.metrics.rx_lag1_autocorr)?;
    d.set_item("outbound_backlog", a.metrics.outbound_backlog)?;
    d.set_item("samples", a.metrics.samples)?;
    Ok(d)
}

fn delivery_meta_to_py<'py>(py: Python<'py>, meta: &DeliveryMeta) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("is_partial", meta.is_partial)?;
    d.set_item("received_prefix_bytes", meta.received_prefix_bytes)?;
    d.set_item("total_payload_bytes", meta.total_payload_bytes)?;
    d.set_item("received_prefix_ratio", meta.received_prefix_ratio())?;
    d.set_item("received_fragments", meta.received_fragments)?;
    d.set_item("total_fragments", meta.total_fragments)?;
    d.set_item(
        "contiguous_prefix_fragments",
        meta.contiguous_prefix_fragments,
    )?;
    d.set_item("fec_recovered_fragments", meta.fec_recovered_fragments)?;
    d.set_item(
        "missing_fragment_indices",
        meta.missing_fragment_indices.clone(),
    )?;
    let s = PyDict::new_bound(py);
    s.set_item("first_sequence_id", meta.stages.first_sequence_id)?;
    s.set_item("last_sequence_id", meta.stages.last_sequence_id)?;
    s.set_item("msg_id", meta.stages.msg_id)?;
    s.set_item("first_wire_rx_us", meta.stages.first_wire_rx_us)?;
    s.set_item("last_wire_rx_us", meta.stages.last_wire_rx_us)?;
    s.set_item("reassemble_done_us", meta.stages.reassemble_done_us)?;
    s.set_item("deliver_us", meta.stages.deliver_us)?;
    s.set_item("reassemble_latency_us", meta.stages.reassemble_latency_us())?;
    s.set_item("deliver_latency_us", meta.stages.deliver_latency_us())?;
    d.set_item("stages", s)?;
    Ok(d)
}

fn peer_event_to_py<'py>(py: Python<'py>, event: PeerEvent) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    match event {
        PeerEvent::Connected {
            node_id,
            peer_addr,
            semantic_profile,
            alignment,
        } => {
            d.set_item("kind", "connected")?;
            d.set_item("node_id", PyBytes::new_bound(py, &node_id))?;
            d.set_item("peer_addr", peer_addr)?;
            d.set_item("semantic_profile", profile_to_py_dict(py, semantic_profile)?)?;
            d.set_item("alignment", alignment_status_str(alignment))?;
        }
        PeerEvent::Rehandshaken {
            node_id,
            peer_addr,
            semantic_profile,
            alignment,
        } => {
            d.set_item("kind", "rehandshaken")?;
            d.set_item("node_id", PyBytes::new_bound(py, &node_id))?;
            d.set_item("peer_addr", peer_addr)?;
            d.set_item("semantic_profile", profile_to_py_dict(py, semantic_profile)?)?;
            d.set_item("alignment", alignment_status_str(alignment))?;
        }
        PeerEvent::ProfileUpdated {
            node_id,
            peer_addr,
            semantic_profile,
            alignment,
        } => {
            d.set_item("kind", "profile_updated")?;
            d.set_item("node_id", PyBytes::new_bound(py, &node_id))?;
            d.set_item("peer_addr", peer_addr)?;
            d.set_item("semantic_profile", profile_to_py_dict(py, semantic_profile)?)?;
            d.set_item("alignment", alignment_status_str(alignment))?;
        }
        PeerEvent::SubscriptionsChanged {
            node_id,
            subscribed_tasks,
        } => {
            d.set_item("kind", "subscriptions_changed")?;
            d.set_item("node_id", PyBytes::new_bound(py, &node_id))?;
            d.set_item("subscribed_tasks", subscribed_tasks)?;
        }
        PeerEvent::EvictedTimeout { node_id, peer_addr } => {
            d.set_item("kind", "evicted_timeout")?;
            d.set_item("node_id", PyBytes::new_bound(py, &node_id))?;
            d.set_item("peer_addr", peer_addr)?;
        }
        PeerEvent::Removed { node_id, peer_addr } => {
            d.set_item("kind", "removed")?;
            d.set_item("node_id", PyBytes::new_bound(py, &node_id))?;
            d.set_item("peer_addr", peer_addr)?;
        }
        PeerEvent::AddressMigrated {
            node_id,
            old_addr,
            new_addr,
        } => {
            d.set_item("kind", "address_migrated")?;
            d.set_item("node_id", PyBytes::new_bound(py, &node_id))?;
            d.set_item("old_addr", old_addr)?;
            d.set_item("new_addr", new_addr)?;
        }
        _ => {
            d.set_item("kind", "unknown")?;
        }
    }
    Ok(d)
}

/// Event-driven subscription stream of [`PeerEvent`] notifications returned by
/// `PyHermesPort.subscribe_events()`.
#[pyclass(name = "PyPeerEventStream")]
pub struct PyPeerEventStream {
    rx: Arc<tokio::sync::Mutex<broadcast::Receiver<PeerEvent>>>,
}

#[pymethods]
impl PyPeerEventStream {
    /// Waits for the next lifecycle event (releasing the GIL while waiting) and returns a dict.
    #[pyo3(signature = (timeout_ms=None))]
    pub fn recv<'py>(
        &self,
        py: Python<'py>,
        timeout_ms: Option<u64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rt = shared_runtime()?;
        let rx = Arc::clone(&self.rx);
        let event = py
            .allow_threads(|| {
                rt.block_on(async move {
                    let mut guard = rx.lock().await;
                    let fut = async {
                        loop {
                            match guard.recv().await {
                                Ok(ev) => return Ok(ev),
                                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                                Err(broadcast::error::RecvError::Closed) => {
                                    return Err(HermesError::ChannelClosed)
                                }
                            }
                        }
                    };
                    match timeout_ms {
                        Some(ms) => tokio::time::timeout(Duration::from_millis(ms), fut)
                            .await
                            .map_err(|_| HermesError::Timeout)?,
                        None => fut.await,
                    }
                })
            })
            .map_err(map_hermes_err)?;

        peer_event_to_py(py, event)
    }

    /// Non-blocking poll for the next lifecycle event; returns `None` when no event is queued.
    pub fn try_recv<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let mut guard = self
            .rx
            .try_lock()
            .map_err(|_| PyRuntimeError::new_err("PyPeerEventStream is currently locked"))?;
        loop {
            match guard.try_recv() {
                Ok(ev) => return Ok(Some(peer_event_to_py(py, ev)?)),
                Err(broadcast::error::TryRecvError::Lagged(_)) => continue,
                Err(broadcast::error::TryRecvError::Empty) => return Ok(None),
                Err(broadcast::error::TryRecvError::Closed) => {
                    return Err(PyRuntimeError::new_err("event stream closed"))
                }
            }
        }
    }
}

/// AoIS event-triggered semantic transmission gate combining cosine drift with a Lyapunov
/// virtual-queue bandwidth budgeter.
#[pyclass(name = "PySemanticGate")]
pub struct PySemanticGate {
    inner: Mutex<SemanticGate>,
}

#[pymethods]
impl PySemanticGate {
    /// Creates a new `PySemanticGate` with configurable aging, threshold, and byte budget.
    #[new]
    #[pyo3(signature = (
        budget_bytes_per_sec=64000.0,
        aging_rate=1.0,
        min_aois_threshold=0.05,
        lyapunov_v=0.5,
        max_silence_ms=2000
    ))]
    pub fn new(
        budget_bytes_per_sec: f64,
        aging_rate: f32,
        min_aois_threshold: f32,
        lyapunov_v: f64,
        max_silence_ms: u64,
    ) -> Self {
        let cfg = SemanticGateConfig::with_budget(budget_bytes_per_sec)
            .with_aging_rate(aging_rate)
            .with_min_aois_threshold(min_aois_threshold)
            .with_lyapunov_v(lyapunov_v)
            .with_max_silence(Duration::from_millis(max_silence_ms));
        Self {
            inner: Mutex::new(SemanticGate::new(cfg)),
        }
    }

    /// Evaluates whether `tensor` should be transmitted now and returns a decision dict.
    #[pyo3(signature = (tensor, cost_bytes=None))]
    pub fn evaluate<'py>(
        &self,
        py: Python<'py>,
        tensor: &Bound<'_, PyAny>,
        cost_bytes: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let vec = py_tensor_to_f32_vec(tensor)?;
        let cost = cost_bytes.unwrap_or_else(|| vec.len() * 4);
        let decision = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("SemanticGate lock poisoned"))?
            .evaluate(&vec, cost);

        let d = PyDict::new_bound(py);
        d.set_item("should_send", decision.should_send)?;
        d.set_item("aois_score", decision.aois_score)?;
        d.set_item("cosine_similarity", decision.cosine_similarity)?;
        d.set_item("virtual_queue_bytes", decision.virtual_queue_bytes)?;
        Ok(d)
    }

    /// Updates the long-term bandwidth budget (bytes/sec) at runtime without resetting state.
    pub fn set_budget_bytes_per_sec(&self, budget: f64) -> PyResult<()> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("SemanticGate lock poisoned"))?
            .set_budget_bytes_per_sec(budget);
        Ok(())
    }

    /// Updates the minimum AoIS urgency threshold at runtime without resetting state.
    pub fn set_min_aois_threshold(&self, threshold: f32) -> PyResult<()> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("SemanticGate lock poisoned"))?
            .set_min_aois_threshold(threshold);
        Ok(())
    }

    /// Updates the exponential time-aging factor `b >= 0` at runtime without resetting state.
    pub fn set_aging_rate(&self, rate: f32) -> PyResult<()> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("SemanticGate lock poisoned"))?
            .set_aging_rate(rate);
        Ok(())
    }

    /// Updates the Lyapunov drift-plus-penalty weight `V > 0` at runtime without resetting state.
    pub fn set_lyapunov_v(&self, v: f64) -> PyResult<()> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("SemanticGate lock poisoned"))?
            .set_lyapunov_v(v);
        Ok(())
    }

    /// Returns the current Lyapunov virtual queue depth in bytes.
    pub fn virtual_queue_depth(&self) -> PyResult<f64> {
        Ok(self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("SemanticGate lock poisoned"))?
            .virtual_queue_depth())
    }

    /// Resets the gate's last-sent latent vector and drains its Lyapunov virtual queue.
    pub fn reset(&self) -> PyResult<()> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("SemanticGate lock poisoned"))?
            .reset();
        Ok(())
    }
}

/// Ed25519-signed LAN peer discovery service handle exposed to Python agents.
#[pyclass(name = "PyLanDiscovery")]
pub struct PyLanDiscovery {
    local_addr: String,
    inner: Mutex<Option<LanDiscovery>>,
}

#[pymethods]
impl PyLanDiscovery {
    /// Local UDP address bound by this discovery listener.
    #[getter]
    pub fn local_addr(&self) -> &str {
        &self.local_addr
    }

    /// Returns a list of dicts describing currently discovered, cryptographically verified peers.
    pub fn discovered_peers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let peers = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("LanDiscovery lock poisoned"))?
            .as_ref()
            .map(LanDiscovery::discovered_peers)
            .unwrap_or_default();

        let list = PyList::empty_bound(py);
        for p in peers {
            let d = PyDict::new_bound(py);
            d.set_item("node_id", p.node_id.to_vec())?;
            d.set_item("listen_addr", p.listen_addr)?;
            d.set_item("task_id", p.task_id)?;
            d.set_item("alignment", alignment_status_str(p.alignment))?;
            d.set_item(
                "semantic_profile",
                profile_to_py_dict(py, p.semantic_profile)?,
            )?;
            d.set_item("last_seen_ms", p.last_seen_ms)?;
            list.append(d)?;
        }
        Ok(list)
    }

    /// Returns a dictionary of beacon transmission and security filtering counters.
    pub fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let snap = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("LanDiscovery lock poisoned"))?
            .as_ref()
            .map(LanDiscovery::stats)
            .unwrap_or_default();
        let d = PyDict::new_bound(py);
        d.set_item("beacons_sent", snap.beacons_sent)?;
        d.set_item("beacons_accepted", snap.beacons_accepted)?;
        d.set_item("beacons_dropped_invalid", snap.beacons_dropped_invalid)?;
        d.set_item("beacons_dropped_filtered", snap.beacons_dropped_filtered)?;
        d.set_item("peers_auto_dialed", snap.peers_auto_dialed)?;
        Ok(d)
    }

    /// Updates the semantic profile advertised in future signed LAN beacons.
    #[pyo3(signature = (kb_hash=None, codebook_version=0, ontology_id=0, feature_dim=0))]
    pub fn update_semantic_profile(
        &self,
        kb_hash: Option<Vec<u8>>,
        codebook_version: u32,
        ontology_id: u32,
        feature_dim: u16,
    ) -> PyResult<()> {
        let profile = build_optional_profile(kb_hash, codebook_version, ontology_id, feature_dim)?;
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("LanDiscovery lock poisoned"))?;
        if let Some(disc) = guard.as_ref() {
            disc.update_semantic_profile(profile);
        }
        Ok(())
    }

    /// Stops the background LAN discovery beacon/listener task immediately.
    pub fn stop(&self) -> PyResult<()> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("LanDiscovery lock poisoned"))?;
        *guard = None;
        Ok(())
    }
}

/// Lightweight zero-knowledge Ed25519-authenticated UDP relay server exposed to Python.
#[pyclass(name = "PyRelayServer")]
pub struct PyRelayServer {
    local_addr: String,
    inner: Mutex<Option<RelayServer>>,
}

#[pymethods]
impl PyRelayServer {
    /// Binds and starts a zero-knowledge UDP relay server on `listen_addr` (e.g. `"127.0.0.1:0"`).
    #[new]
    #[pyo3(signature = (listen_addr="127.0.0.1:0", registration_ttl_ms=60000, max_clock_drift_ms=30000))]
    pub fn new(
        listen_addr: &str,
        registration_ttl_ms: u64,
        max_clock_drift_ms: u64,
    ) -> PyResult<Self> {
        let rt = shared_runtime()?;
        let cfg = RelayServerConfig {
            max_clock_drift_ms,
            registration_ttl: Duration::from_millis(registration_ttl_ms),
            ..RelayServerConfig::default()
        };
        let server = rt
            .block_on(RelayServer::bind(listen_addr, cfg))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self {
            local_addr: server.local_addr().to_string(),
            inner: Mutex::new(Some(server)),
        })
    }

    /// Local bound UDP address of this relay server.
    #[getter]
    pub fn local_addr(&self) -> &str {
        &self.local_addr
    }

    /// Returns a dictionary of relay registration and ciphertext forwarding counters.
    pub fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let snap = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("RelayServer lock poisoned"))?
            .as_ref()
            .map(RelayServer::stats)
            .unwrap_or_default();
        let d = PyDict::new_bound(py);
        d.set_item("registrations_accepted", snap.registrations_accepted)?;
        d.set_item("registrations_rejected", snap.registrations_rejected)?;
        d.set_item("frames_forwarded", snap.frames_forwarded)?;
        d.set_item("frames_dropped_unroutable", snap.frames_dropped_unroutable)?;
        d.set_item("active_peers", snap.active_peers)?;
        Ok(d)
    }

    /// Returns a list of currently registered 32-byte Ed25519 peer `NodeId` bytes.
    pub fn registered_peers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let peers = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("RelayServer lock poisoned"))?
            .as_ref()
            .map(RelayServer::registered_peers)
            .unwrap_or_default();
        let list = PyList::empty_bound(py);
        for id in peers {
            list.append(PyBytes::new_bound(py, &id))?;
        }
        Ok(list)
    }

    /// Renders relay counters in Prometheus / OpenMetrics 1.0 text exposition format.
    pub fn render_openmetrics(&self) -> PyResult<String> {
        let text = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("RelayServer lock poisoned"))?
            .as_ref()
            .map(RelayServer::render_openmetrics)
            .unwrap_or_default();
        Ok(text)
    }

    /// Stops the background relay server immediately.
    pub fn stop(&self) -> PyResult<()> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("RelayServer lock poisoned"))?;
        *guard = None;
        Ok(())
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyHermesPort>()?;
    m.add_class::<PySemanticGate>()?;
    m.add_class::<PyLanDiscovery>()?;
    m.add_class::<PyRelayServer>()?;
    m.add_class::<DlpackTensor>()?;
    m.add_class::<PyPeerEventStream>()?;
    m.add_function(wrap_pyfunction!(compute_kb_hash, m)?)?;
    m.add_function(wrap_pyfunction!(monotonic_now_us, m)?)?;
    Ok(())
}
