//! Standalone operations CLI (`hermes-cli`) for Hermes-Net deployments.
//!
//! Provides three zero-external-dependency operational subcommands built directly on the
//! `hermes-net` facade:
//! - `relay`: runs a stateless E2E-opaque UDP [`RelayServer`] with an optional zero-dependency
//!   HTTP/1.1 `/metrics` OpenMetrics exposition endpoint.
//! - `discover`: listens for Ed25519-signed LAN discovery beacons and prints authenticated peers.
//! - `bench`: executes a live encrypted loopback `LatentTensor` latency & throughput diagnostic.

use std::net::{Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use hermes_net::core::{
    DeliveryPolicy, FecConfig, HermesPort, HermesPortConfig, LanDiscovery, LanDiscoveryConfig,
    SendOptions, DEFAULT_DISCOVERY_PORT, DTYPE_FP32,
};
use hermes_net::guard::NodeIdentity;
use hermes_net::transport::{RelayServer, RelayServerConfig};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::Semaphore;

/// Upper bound on concurrent HTTP `/metrics` connections to prevent FD / task exhaustion.
const MAX_CONCURRENT_METRICS_CONNS: usize = 64;

const USAGE: &str = "\
hermes-cli - Hermes-Net Operations & Diagnostics CLI

USAGE:
    hermes-cli <COMMAND> [OPTIONS]

COMMANDS:
    relay       Run a stateless E2E-opaque UDP relay server (+ optional HTTP /metrics endpoint)
    discover    Scan LAN for Ed25519-signed Hermes-Net peers
    bench       Run a live AEAD-encrypted UDP loopback latency & throughput benchmark

OPTIONS (relay):
    --listen <ADDR>       UDP bind address (default: 0.0.0.0:9000)
    --metrics <ADDR>      Optional HTTP OpenMetrics bind address (e.g. 127.0.0.1:9100)
    --ttl-secs <N>        Client registration TTL in seconds (default: 60)
    --max-clients <N>     Maximum concurrent registered Node IDs (default: 4096)

OPTIONS (discover):
    --task <ID>           Semantic task domain ID to filter/announce (default: 101)
    --timeout-ms <MS>     Discovery scan duration in milliseconds (default: 3000)
    --bind <ADDR>         Discovery UDP bind address (default: 0.0.0.0:38400)
    --multicast <IPV4>    IPv4 multicast group (default: 239.255.72.78)

OPTIONS (bench):
    --frames <N>          Number of encrypted LatentTensor frames to stream (default: 200)
    --bytes <N>           Payload byte size per tensor frame (default: 4096)
    --compress            Enable LZ4 compression
    --fec                 Enable Prefix UEP-FEC (0.5 prefix, 0.5 parity)
";

#[derive(Debug, PartialEq, Eq)]
enum Command {
    Help,
    Version,
    Relay {
        listen: String,
        metrics: Option<String>,
        ttl_secs: u64,
        max_clients: usize,
    },
    Discover {
        task_id: u32,
        timeout_ms: u64,
        bind_addr: String,
        multicast: Ipv4Addr,
    },
    Bench {
        frames: usize,
        payload_bytes: usize,
        compress: bool,
        fec: bool,
    },
}

fn parse_args<I>(mut args: I) -> Result<Command, String>
where
    I: Iterator<Item = String>,
{
    let Some(sub) = args.next() else {
        return Ok(Command::Help);
    };
    match sub.as_str() {
        "-h" | "--help" | "help" => Ok(Command::Help),
        "-V" | "--version" | "version" => Ok(Command::Version),
        "relay" => {
            let mut listen = "0.0.0.0:9000".to_string();
            let mut metrics: Option<String> = None;
            let mut ttl_secs = 60u64;
            let mut max_clients = 4096usize;
            while let Some(flag) = args.next() {
                match flag.as_str() {
                    "--listen" => {
                        listen = args
                            .next()
                            .ok_or_else(|| "--listen requires an address".to_string())?;
                    }
                    "--metrics" => {
                        metrics = Some(
                            args.next()
                                .ok_or_else(|| "--metrics requires an address".to_string())?,
                        );
                    }
                    "--ttl-secs" => {
                        let v = args
                            .next()
                            .ok_or_else(|| "--ttl-secs requires a value".to_string())?;
                        ttl_secs = v
                            .parse()
                            .map_err(|e| format!("invalid --ttl-secs '{v}': {e}"))?;
                    }
                    "--max-clients" => {
                        let v = args
                            .next()
                            .ok_or_else(|| "--max-clients requires a value".to_string())?;
                        max_clients = v
                            .parse()
                            .map_err(|e| format!("invalid --max-clients '{v}': {e}"))?;
                    }
                    "-h" | "--help" => return Ok(Command::Help),
                    other => return Err(format!("unknown relay option '{other}'")),
                }
            }
            Ok(Command::Relay {
                listen,
                metrics,
                ttl_secs,
                max_clients,
            })
        }
        "discover" => {
            let mut task_id = 101u32;
            let mut timeout_ms = 3000u64;
            let mut bind_addr = format!("0.0.0.0:{DEFAULT_DISCOVERY_PORT}");
            let mut multicast = Ipv4Addr::new(239, 255, 72, 78);
            while let Some(flag) = args.next() {
                match flag.as_str() {
                    "--task" => {
                        let v = args
                            .next()
                            .ok_or_else(|| "--task requires a u32 task_id".to_string())?;
                        task_id = v.parse().map_err(|e| format!("invalid --task '{v}': {e}"))?;
                    }
                    "--timeout-ms" => {
                        let v = args
                            .next()
                            .ok_or_else(|| "--timeout-ms requires milliseconds".to_string())?;
                        timeout_ms = v
                            .parse()
                            .map_err(|e| format!("invalid --timeout-ms '{v}': {e}"))?;
                    }
                    "--bind" => {
                        bind_addr = args
                            .next()
                            .ok_or_else(|| "--bind requires an address".to_string())?;
                    }
                    "--multicast" => {
                        let v = args
                            .next()
                            .ok_or_else(|| "--multicast requires an IPv4 address".to_string())?;
                        multicast = v
                            .parse()
                            .map_err(|e| format!("invalid --multicast '{v}': {e}"))?;
                    }
                    "-h" | "--help" => return Ok(Command::Help),
                    other => return Err(format!("unknown discover option '{other}'")),
                }
            }
            Ok(Command::Discover {
                task_id,
                timeout_ms,
                bind_addr,
                multicast,
            })
        }
        "bench" => {
            let mut frames = 200usize;
            let mut payload_bytes = 4096usize;
            let mut compress = false;
            let mut fec = false;
            while let Some(flag) = args.next() {
                match flag.as_str() {
                    "--frames" => {
                        let v = args
                            .next()
                            .ok_or_else(|| "--frames requires a positive count".to_string())?;
                        frames = v
                            .parse()
                            .map_err(|e| format!("invalid --frames '{v}': {e}"))?;
                    }
                    "--bytes" => {
                        let v = args
                            .next()
                            .ok_or_else(|| "--bytes requires a positive byte count".to_string())?;
                        payload_bytes = v
                            .parse()
                            .map_err(|e| format!("invalid --bytes '{v}': {e}"))?;
                    }
                    "--compress" => compress = true,
                    "--fec" => fec = true,
                    "-h" | "--help" => return Ok(Command::Help),
                    other => return Err(format!("unknown bench option '{other}'")),
                }
            }
            if frames == 0 {
                return Err("--frames must be >= 1".to_string());
            }
            if payload_bytes < 4 {
                return Err("--bytes must be >= 4".to_string());
            }
            Ok(Command::Bench {
                frames,
                payload_bytes,
                compress,
                fec,
            })
        }
        other => Err(format!("unknown command '{other}' (run with --help)")),
    }
}

fn format_hex_prefix(node_id: &[u8; 32]) -> String {
    let mut s = String::with_capacity(16);
    for b in &node_id[..8] {
        use std::fmt::Write;
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// Formats a minimal HTTP/1.1 response for a zero-dependency OpenMetrics `/metrics` endpoint.
fn format_http_metrics_response(request_line: &str, body: &str) -> Vec<u8> {
    let is_metrics = request_line.starts_with("GET /metrics ")
        || request_line.starts_with("GET /metrics?")
        || request_line == "GET /metrics";
    if is_metrics {
        let header = format!(
            "HTTP/1.1 200 OK\r\n\
             Content-Type: text/plain; version=0.0.4; charset=utf-8\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\r\n",
            body.len()
        );
        let mut out = Vec::with_capacity(header.len() + body.len());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(body.as_bytes());
        out
    } else {
        b"HTTP/1.1 404 Not Found\r\nContent-Length: 10\r\nConnection: close\r\n\r\nNot Found\n"
            .to_vec()
    }
}

async fn serve_metrics_http(listener: TcpListener, relay: Arc<RelayServer>) {
    let conn_limit = Arc::new(Semaphore::new(MAX_CONCURRENT_METRICS_CONNS));
    loop {
        let Ok((mut stream, _)) = listener.accept().await else {
            continue;
        };
        let Ok(permit) = Arc::clone(&conn_limit).try_acquire_owned() else {
            drop(stream);
            continue;
        };
        let relay = Arc::clone(&relay);
        tokio::spawn(async move {
            let _permit = permit;
            let mut req_buf = [0u8; 1024];
            let Ok(Ok(n)) =
                tokio::time::timeout(Duration::from_secs(2), stream.read(&mut req_buf)).await
            else {
                return;
            };
            let req_text = std::str::from_utf8(&req_buf[..n]).unwrap_or("");
            let first_line = req_text.lines().next().unwrap_or("");
            let metrics = relay.render_openmetrics();
            let resp = format_http_metrics_response(first_line, &metrics);
            let _ = stream.write_all(&resp).await;
            let _ = stream.shutdown().await;
        });
    }
}

async fn run_relay(
    listen: String,
    metrics: Option<String>,
    ttl_secs: u64,
    max_clients: usize,
) -> Result<(), String> {
    let cfg = RelayServerConfig {
        registration_ttl: Duration::from_secs(ttl_secs.max(5)),
        max_registrations: max_clients.max(16),
        ..Default::default()
    };
    let relay = Arc::new(
        RelayServer::bind(&listen, cfg)
            .await
            .map_err(|e| format!("failed starting relay on {listen}: {e}"))?,
    );
    println!(
        "[hermes-cli] RelayServer listening on {} (ttl={}s, max_clients={})",
        relay.local_addr(),
        ttl_secs.max(5),
        max_clients.max(16)
    );

    let _metrics_task = if let Some(metrics_addr) = metrics {
        let listener = TcpListener::bind(&metrics_addr)
            .await
            .map_err(|e| format!("failed binding metrics HTTP on {metrics_addr}: {e}"))?;
        let bound = listener
            .local_addr()
            .map(|a| a.to_string())
            .unwrap_or(metrics_addr);
        println!("[hermes-cli] OpenMetrics endpoint serving http://{bound}/metrics");
        let relay_clone = Arc::clone(&relay);
        Some(tokio::spawn(serve_metrics_http(listener, relay_clone)))
    } else {
        None
    };

    tokio::signal::ctrl_c()
        .await
        .map_err(|e| format!("failed waiting for Ctrl-C: {e}"))?;
    let stats = relay.stats();
    println!(
        "[hermes-cli] Shutting down relay (active_peers={}, forwarded={}, dropped_unroutable={})",
        stats.active_peers, stats.frames_forwarded, stats.frames_dropped_unroutable
    );
    Ok(())
}

async fn run_discover(
    task_id: u32,
    timeout_ms: u64,
    bind_addr: String,
    multicast: Ipv4Addr,
) -> Result<(), String> {
    let id = NodeIdentity::generate();
    let probe_addr: SocketAddr = "127.0.0.1:0".parse().expect("valid loopback addr");
    let cfg = LanDiscoveryConfig::new(id, probe_addr, task_id)
        .with_bind_addr(bind_addr.clone())
        .with_multicast_group(Some(multicast))
        // Pure passive LAN observer: do not broadcast a dummy `127.0.0.1:0` peer entry.
        .with_announce_targets(Vec::<String>::new())
        .with_filter_task_ids(Some(vec![task_id]));

    let disc = LanDiscovery::spawn(cfg)
        .await
        .map_err(|e| format!("failed starting LAN discovery on {bind_addr}: {e}"))?;
    println!(
        "[hermes-cli] Scanning LAN on {} (group={}, task_id={}) for {} ms...",
        disc.local_addr(),
        multicast,
        task_id,
        timeout_ms
    );
    tokio::time::sleep(Duration::from_millis(timeout_ms)).await;
    let peers = disc.discovered_peers();
    if peers.is_empty() {
        println!("[hermes-cli] No authenticated peers discovered.");
    } else {
        println!("[hermes-cli] Discovered {} authenticated peer(s):", peers.len());
        for p in peers {
            println!(
                "  - node={}.. addr={} task_id={} alignment={:?}",
                format_hex_prefix(&p.node_id),
                p.listen_addr,
                p.task_id,
                p.alignment
            );
        }
    }
    Ok(())
}

/// Packs an arbitrary element count into valid Hermes-Net `[u16; 4]` tensor dimensions so
/// large benchmarks (e.g. `512 KiB` / `1 MiB` tensors) always satisfy exact shape-length checks.
fn factor_tensor_dims(requested_elems: usize) -> ([u16; 4], usize) {
    let elems = requested_elems.max(1);
    if elems <= u16::MAX as usize {
        return ([1, elems as u16, 0, 0], elems);
    }
    let cols = 1024usize;
    let rows = elems.div_ceil(cols).min(u16::MAX as usize);
    ([rows as u16, cols as u16, 0, 0], rows * cols)
}

async fn run_bench(
    frames: usize,
    payload_bytes: usize,
    compress: bool,
    fec: bool,
) -> Result<(), String> {
    let (dims, elems) = factor_tensor_dims((payload_bytes / 4).max(1));
    let actual_bytes = elems * 4;

    let sock_buf = Some((actual_bytes * 4).clamp(512 * 1024, 4 * 1024 * 1024));
    let mut cfg_b = HermesPortConfig::new(101)
        .with_compression(compress)
        .with_delivery_policy(DeliveryPolicy::CompleteOnly {
            assembly_timeout: Duration::from_secs(2),
        });
    if actual_bytes <= 64 * 1024 {
        cfg_b = cfg_b.with_fragment_pacing(None);
    }
    if fec {
        cfg_b = cfg_b.with_fec(Some(FecConfig::new(0.5, 0.5)));
    }
    let mut port_b = HermesPort::bind_udp_with_buffers("127.0.0.1:0", sock_buf, sock_buf, cfg_b)
        .await
        .map_err(|e| format!("failed binding receiver port: {e}"))?;

    let mut cfg_a = HermesPortConfig::new(101)
        .with_peer_addr(port_b.local_addr().to_string())
        .with_compression(compress);
    if actual_bytes <= 64 * 1024 {
        cfg_a = cfg_a.with_fragment_pacing(None);
    }
    if fec {
        cfg_a = cfg_a.with_fec(Some(FecConfig::new(0.5, 0.5)));
    }
    let port_a = HermesPort::bind_udp_with_buffers("127.0.0.1:0", sock_buf, sock_buf, cfg_a)
        .await
        .map_err(|e| format!("failed binding sender port: {e}"))?;

    port_a
        .wait_ready(Duration::from_secs(3))
        .await
        .map_err(|e| format!("handshake timeout: {e}"))?;
    port_b
        .wait_ready(Duration::from_secs(3))
        .await
        .map_err(|e| format!("peer handshake timeout: {e}"))?;

    let raw_data: Vec<u8> = (0..elems)
        .flat_map(|i| ((i as f32) * 0.01).to_le_bytes())
        .collect();
    let payload = Bytes::from(raw_data);

    let mut latencies_us = Vec::with_capacity(frames);
    let wall_start = Instant::now();
    for _ in 0..frames {
        let t0 = Instant::now();
        port_a
            .send_latent_with_options(
                dims,
                DTYPE_FP32,
                payload.clone(),
                SendOptions::new().with_compress(compress),
            )
            .await
            .map_err(|e| format!("send error: {e}"))?;
        let _ = port_b
            .recv_timeout(Duration::from_secs(3))
            .await
            .map_err(|e| format!("recv error: {e}"))?;
        latencies_us.push(t0.elapsed().as_micros() as u64);
    }
    let wall_elapsed = wall_start.elapsed();
    latencies_us.sort_unstable();
    let p50 = latencies_us[latencies_us.len() / 2];
    let p99 = latencies_us[(latencies_us.len() * 99) / 100];
    let mean = latencies_us.iter().sum::<u64>() as f64 / latencies_us.len() as f64;
    let mib_s = ((frames * actual_bytes) as f64 / (1024.0 * 1024.0)) / wall_elapsed.as_secs_f64();

    let stats_a = port_a.stats();
    let stats_b = port_b.stats();
    println!(
        "[hermes-cli] Bench complete: frames={frames} bytes={actual_bytes} compress={compress} fec={fec}"
    );
    println!(
        "  latency_us: mean={mean:.1} p50={p50} p99={p99} | throughput={mib_s:.2} MiB/s | wall={:.2} ms",
        wall_elapsed.as_secs_f64() * 1000.0
    );
    println!(
        "  wire_stats: sent_pkts={} recv_pkts={} data_bytes_sent={} dropped_crypto={} dropped_replay={}",
        stats_a.packets_sent,
        stats_b.packets_received,
        stats_a.data_bytes_sent,
        stats_b.packets_dropped_crypto,
        stats_b.packets_dropped_replay
    );
    Ok(())
}

#[tokio::main]
async fn main() {
    let cmd = match parse_args(std::env::args().skip(1)) {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("error: {msg}\n\n{USAGE}");
            std::process::exit(2);
        }
    };

    let res = match cmd {
        Command::Help => {
            print!("{USAGE}");
            Ok(())
        }
        Command::Version => {
            println!("hermes-cli {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Command::Relay {
            listen,
            metrics,
            ttl_secs,
            max_clients,
        } => run_relay(listen, metrics, ttl_secs, max_clients).await,
        Command::Discover {
            task_id,
            timeout_ms,
            bind_addr,
            multicast,
        } => run_discover(task_id, timeout_ms, bind_addr, multicast).await,
        Command::Bench {
            frames,
            payload_bytes,
            compress,
            fec,
        } => run_bench(frames, payload_bytes, compress, fec).await,
    };

    if let Err(msg) = res {
        eprintln!("error: {msg}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_relay_discover_and_bench_args() {
        let relay = parse_args(
            [
                "relay",
                "--listen",
                "127.0.0.1:9000",
                "--metrics",
                "127.0.0.1:9100",
                "--ttl-secs",
                "30",
                "--max-clients",
                "128",
            ]
            .into_iter()
            .map(String::from),
        )
        .expect("parse relay");
        assert_eq!(
            relay,
            Command::Relay {
                listen: "127.0.0.1:9000".to_string(),
                metrics: Some("127.0.0.1:9100".to_string()),
                ttl_secs: 30,
                max_clients: 128,
            }
        );

        let bench = parse_args(
            ["bench", "--frames", "50", "--bytes", "2048", "--compress", "--fec"]
                .into_iter()
                .map(String::from),
        )
        .expect("parse bench");
        assert_eq!(
            bench,
            Command::Bench {
                frames: 50,
                payload_bytes: 2048,
                compress: true,
                fec: true,
            }
        );

        let disc = parse_args(
            ["discover", "--task", "202", "--timeout-ms", "500"]
                .into_iter()
                .map(String::from),
        )
        .expect("parse discover");
        assert_eq!(
            disc,
            Command::Discover {
                task_id: 202,
                timeout_ms: 500,
                bind_addr: format!("0.0.0.0:{DEFAULT_DISCOVERY_PORT}"),
                multicast: Ipv4Addr::new(239, 255, 72, 78),
            }
        );
    }

    #[test]
    fn http_metrics_formatter_serves_200_and_404() {
        let ok = String::from_utf8(format_http_metrics_response(
            "GET /metrics HTTP/1.1",
            "hermes_relay_registered_clients 2\n",
        ))
        .expect("utf8");
        assert!(ok.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(ok.contains("text/plain; version=0.0.4"));
        assert!(ok.ends_with("hermes_relay_registered_clients 2\n"));

        let not_found = String::from_utf8(format_http_metrics_response(
            "GET /healthz HTTP/1.1",
            "ignored",
        ))
        .expect("utf8");
        assert!(not_found.starts_with("HTTP/1.1 404 Not Found\r\n"));
    }

    #[test]
    fn factor_tensor_dims_handles_small_and_megabyte_tensors() {
        let (d_small, n_small) = factor_tensor_dims(1024);
        assert_eq!(d_small, [1, 1024, 0, 0]);
        assert_eq!(n_small, 1024);

        let (d_large, n_large) = factor_tensor_dims(131_072); // 512 KiB FP32
        assert_eq!(d_large, [128, 1024, 0, 0]);
        assert_eq!(n_large, 131_072);
    }
}
