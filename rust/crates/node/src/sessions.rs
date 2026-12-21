//! ShardMesh sessions — real host/volunteer networking over the wire protocol.
//!
//! Topology is hub-first (matches docs/ARCHITECTURE.md): volunteers dial the
//! host, the host orchestrates the layer-wise pipeline stage by stage and runs
//! the LM head itself (it created the model, so it holds every weight).
//! std::thread + std::net only — no async runtime, runs on Android as-is.

use std::collections::HashMap;
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use engine::{make_model, ShardWeights, Tensor};
use protocol::{decode, encode, frame, Caps, Message, Role, ShardAssignment};

use crate::token;

const MODEL_SHA: &str = "demo-tiny-4L-32d-v1";
const VOCAB: usize = 64;
const D_MODEL: usize = 32;
const N_HEADS: usize = 4;
const N_LAYERS: usize = 4;

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

// ------------------------------------------------------------------ host side

pub struct PeerConn {
    pub token: String,
    pub part: usize, // 1-based shard part this peer runs
    pub out: Mutex<TcpStream>,
}

pub struct HostSession {
    pub session: String,
    pub port: u16,
    pub peers: Mutex<Vec<Arc<PeerConn>>>,
    pub pending: Mutex<HashMap<u64, Tensor>>,
    pub cv: Condvar,
    pub model: Mutex<Option<ShardWeights>>,
    pub samples: AtomicU64,
}

static HOST: Mutex<Option<Arc<HostSession>>> = Mutex::new(None);

/// Start the host hub on `port`. The permanent token lives at `token_path`.
/// `{"ok":true,"session":..,"port":..,"token":..}` / `{"ok":false,"error":..}`
pub fn host_start(port: u16, token_path: &str) -> String {
    if let Some(h) = HOST.lock().unwrap().as_ref() {
        return format!(
            "{{\"ok\":true,\"session\":\"{}\",\"port\":{},\"already\":true}}",
            json_escape(&h.session), h.port
        );
    }
    let token = token::load_or_create(Path::new(token_path));
    let listener = match TcpListener::bind(("0.0.0.0", port)) {
        Ok(l) => l,
        Err(e) => return format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(&e.to_string())),
    };
    let session = format!("sh-{:06}", (token.bytes().map(|b| b as u64).sum::<u64>() % 1_000_000));
    let host = Arc::new(HostSession {
        session: session.clone(),
        port,
        peers: Mutex::new(Vec::new()),
        pending: Mutex::new(HashMap::new()),
        cv: Condvar::new(),
        model: Mutex::new(None),
        samples: AtomicU64::new(0),
    });
    *HOST.lock().unwrap() = Some(host.clone());

    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(stream) = stream else { continue };
            let h = host.clone();
            thread::spawn(move || host_peer_loop(h, stream));
        }
    });

    format!(
        "{{\"ok\":true,\"session\":\"{}\",\"port\":{},\"token\":\"{}\"}}",
        json_escape(&session), port, json_escape(&token)
    )
}

fn send_msg(stream: &mut TcpStream, msg: &Message) -> bool {
    frame::write(stream, &encode(msg)).is_ok()
}

fn host_peer_loop(host: Arc<HostSession>, mut stream: TcpStream) {
    stream.set_read_timeout(Some(Duration::from_secs(3600))).ok();
    let mut my_part: usize = 0;
    loop {
        let payload = match frame::read(&mut stream) {
            Ok(p) => p,
            Err(_) => break,
        };
        match decode(&payload) {
            Ok(Message::Hello { device_token, .. }) => {
                let mut peers = host.peers.lock().unwrap();
                my_part = peers.len() + 1;
                let n_parts = my_part + 1;
                let total_layers = N_LAYERS as u32;
                let per = total_layers / n_parts as u32;
                let shard_map = vec![ShardAssignment {
                    device_token: device_token.clone(),
                    shard_id: my_part as u32,
                    layer_start: (my_part as u32 - 1) * per,
                    layer_end: if my_part == n_parts - 1 {
                        total_layers
                    } else {
                        my_part as u32 * per
                    },
                }];
                peers.push(Arc::new(PeerConn {
                    token: device_token,
                    part: my_part,
                    out: Mutex::new(stream.try_clone().expect("clone peer stream")),
                }));
                drop(peers);
                send_msg(
                    &mut stream,
                    &Message::HelloAck { session_id: host.session.clone(), shard_map },
                );
            }
            Ok(Message::InferResp { sample_id, activations, .. }) => {
                host.pending.lock().unwrap().insert(sample_id, activations);
                host.cv.notify_all();
            }
            Ok(Message::Stats { .. }) => {} // recorded later; not needed for the pipeline
            Ok(Message::Bye) | Ok(Message::Error { .. }) | Err(_) => break,
            Ok(_) => {}
        }
    }
    if my_part != 0 {
        host.peers.lock().unwrap().retain(|p| p.part != my_part);
    }
    let _ = stream.shutdown(Shutdown::Both);
}

/// Partition a fresh demo model across the connected peers and ship shards.
pub fn host_distribute() -> String {
    let Some(host) = HOST.lock().unwrap().clone() else {
        return "{\"ok\":false,\"error\":\"host not started\"}".into();
    };
    let peers = host.peers.lock().unwrap().clone();
    if peers.is_empty() {
        return "{\"ok\":false,\"error\":\"no volunteers connected\"}".into();
    }
    let n_parts = peers.len() + 1;
    let model = make_model(0x5EED, VOCAB, D_MODEL, N_HEADS, N_LAYERS);
    let shards = model.split(n_parts);
    let mut detail = String::new();
    for (i, peer) in peers.iter().enumerate() {
        let chunk = Message::WeightChunk {
            model_sha: MODEL_SHA.into(),
            index: 0,
            total: 1,
            weights: shards[i + 1].clone(),
        };
        let mut out = peer.out.lock().unwrap();
        if !send_msg(&mut out, &chunk) {
            return format!("{{\"ok\":false,\"error\":\"peer {} write failed\"}}", peer.part);
        }
        if i > 0 {
            detail.push_str(" / ");
        }
        detail.push_str(&format!(
            "shard {} (layers {}..{}) -> {}",
            peer.part,
            peer.part,
            peer.part + shards[i + 1].layers.len(),
            &peer.token[..8.min(peer.token.len())]
        ));
    }
    *host.model.lock().unwrap() = Some(model);
    format!(
        "{{\"ok\":true,\"detail\":\"{}\",\"parts\":{}}}",
        json_escape(&detail), n_parts
    )
}

/// Distributed forward for `tokens`. Host runs embed + shard 0; peers run
/// their shard stage by stage; the host finishes with the LM head. Falls
/// back to honest single-device math when alone. `host_run_logits` is the
/// testable core; `host_run` wraps it as JSON for the UI/bridge.
pub fn host_run_logits(tokens: &[usize]) -> Result<Tensor, String> {
    let Some(host) = HOST.lock().unwrap().clone() else {
        return Err("host not started".into());
    };
    // Solo host runs honest single-device math over the same shard code path.
    let model = host
        .model
        .lock()
        .unwrap()
        .clone()
        .unwrap_or_else(|| make_model(0x5EED, VOCAB, D_MODEL, N_HEADS, N_LAYERS));
    let peers = host.peers.lock().unwrap().clone();
    let n_parts = peers.len() + 1;
    let shards = model.split(n_parts);
    let sample_id = host.samples.fetch_add(1, Ordering::SeqCst) + 1;

    let mut x = shards[0].embed_tokens(tokens);
    shards[0].run_shard(&mut x);
    for (k, peer) in peers.iter().enumerate() {
        let req = Message::InferReq {
            sample_id,
            shard_id: (k + 1) as u32,
            pos: 0,
            activations: x.clone(),
        };
        {
            let mut out = peer.out.lock().unwrap();
            if !send_msg(&mut out, &req) {
                return Err("peer write failed".into());
            }
        }
        x = wait_activations(&host, sample_id, Duration::from_secs(30))?;
    }
    Ok(model.head(&x))
}

fn wait_activations(
    host: &Arc<HostSession>,
    sample_id: u64,
    timeout: Duration,
) -> Result<Tensor, String> {
    let deadline = Instant::now() + timeout;
    let mut guard = host.pending.lock().unwrap();
    loop {
        if let Some(t) = guard.remove(&sample_id) {
            return Ok(t);
        }
        let now = Instant::now();
        if now >= deadline {
            return Err("peer timeout".into());
        }
        let (g, _) = host.cv.wait_timeout(guard, deadline - now).unwrap();
        guard = g;
    }
}

pub fn host_run(tokens: &[usize]) -> String {
    let start = Instant::now();
    let logits = match host_run_logits(tokens) {
        Ok(t) => t,
        Err(e) => return format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(&e)),
    };
    let last = logits.row(logits.rows - 1);
    let mut ranked: Vec<(usize, f32)> = last.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let top: Vec<String> = ranked
        .iter()
        .take(5)
        .map(|(i, v)| format!("tok{} ({:.2})", i, v))
        .collect();
    let next = ranked[0].0;
    let peers = HOST.lock().unwrap().as_ref().map(|h| h.peers.lock().unwrap().len()).unwrap_or(0);
    format!(
        "{{\"ok\":true,\"latency_ms\":{},\"next_tokens\":[{}],\"summary\":\"top-5 next: {}\",\"device\":\"{}\"}}",
        start.elapsed().as_millis(),
        next,
        json_escape(&top.join(", ")),
        if peers > 0 { "distributed" } else { "single-device" }
    )
}

/// `{"ok":true,"role":"host","session":..,"peers":[..],"samples":..}`
pub fn node_status() -> String {
    if let Some(h) = HOST.lock().unwrap().as_ref() {
        let peers: Vec<String> = h
            .peers
            .lock()
            .unwrap()
            .iter()
            .map(|p| {
                format!(
                    "{{\"token\":\"{}\",\"part\":{}}}",
                    json_escape(&p.token), p.part
                )
            })
            .collect();
        return format!(
            "{{\"ok\":true,\"role\":\"host\",\"session\":\"{}\",\"port\":{},\"peers\":[{}],\"samples\":{}}}",
            json_escape(&h.session),
            h.port,
            peers.join(","),
            h.samples.load(Ordering::SeqCst)
        );
    }
    if let Some(v) = VOL.lock().unwrap().as_ref() {
        let shard = v.shard.lock().unwrap();
        return format!(
            "{{\"ok\":true,\"role\":\"volunteer\",\"addr\":\"{}\",\"status\":\"{}\",\"shard\":{},\"samples\":{}}}",
            json_escape(&v.addr),
            json_escape(&v.status.lock().unwrap()),
            shard.as_ref().map(|s| s.layers.len()).unwrap_or(0),
            v.samples.load(Ordering::SeqCst)
        );
    }
    "{\"ok\":true,\"role\":\"none\"}".into()
}

// -------------------------------------------------------------- volunteer side

pub struct VolSession {
    pub token: String,
    pub addr: String,
    pub status: Mutex<String>,
    pub shard: Mutex<Option<ShardWeights>>,
    pub samples: AtomicU64,
}

static VOL: Mutex<Option<Arc<VolSession>>> = Mutex::new(None);

/// Standalone volunteer: connect to `addr`, run the shard-serving loop on a
/// background thread. Returns the volunteer's token. Used for multi-volunteer
/// setups (and the session test) where several workers live in one process.
pub fn spawn_volunteer(addr: &str, token_path: &str) -> Result<String, String> {
    let token = token::load_or_create(Path::new(token_path));
    let stream = TcpStream::connect(addr).map_err(|e| e.to_string())?;
    stream.set_read_timeout(Some(Duration::from_secs(3600))).ok();
    let vol = Arc::new(VolSession {
        token: token.clone(),
        addr: addr.to_string(),
        status: Mutex::new("connected".into()),
        shard: Mutex::new(None),
        samples: AtomicU64::new(0),
    });
    thread::spawn(move || volunteer_loop(vol, stream));
    Ok(token)
}

/// Dial the host, announce the permanent token, then serve the assigned shard.
/// Registers the session in the node registry (one role per device).
pub fn volunteer_start(addr: &str, token_path: &str) -> String {
    if VOL.lock().unwrap().is_some() {
        return "{\"ok\":true,\"already\":true}".into();
    }
    let token = token::load_or_create(Path::new(token_path));
    let candidates: Vec<String> = match addr {
        "auto-hotspot" => vec![
            "192.168.43.1:7780".into(), // Android hotspot gateway
            "192.168.49.1:7780".into(),
            "127.0.0.1:7780".into(),
        ],
        "auto-relay" => vec!["127.0.0.1:7780".into()], // RemoteLink lands here later
        other => vec![other.to_string()],
    };
    let vol = Arc::new(VolSession {
        token: token.clone(),
        addr: addr.to_string(),
        status: Mutex::new("dialing".into()),
        shard: Mutex::new(None),
        samples: AtomicU64::new(0),
    });
    *VOL.lock().unwrap() = Some(vol.clone());

    thread::spawn(move || {
        for cand in candidates {
            if let Ok(stream) = TcpStream::connect(&cand) {
                stream.set_read_timeout(Some(Duration::from_secs(3600))).ok();
                *vol.status.lock().unwrap() = format!("connected:{cand}");
                volunteer_loop(vol.clone(), stream);
                return;
            }
        }
        *vol.status.lock().unwrap() = "no host reachable".into();
    });

    format!(
        "{{\"ok\":true,\"token\":\"{}\",\"addr\":\"{}\"}}",
        json_escape(&token), json_escape(addr)
    )
}

fn volunteer_loop(vol: Arc<VolSession>, mut stream: TcpStream) {
    send_msg(
        &mut stream,
        &Message::Hello {
            device_token: vol.token.clone(),
            role: Role::Volunteer,
            caps: Caps {
                mem_mb: 2048,
                abi: "arm64-v8a".into(),
                throughput_hint: 100,
            },
        },
    );
    loop {
        let payload = match frame::read(&mut stream) {
            Ok(p) => p,
            Err(_) => break,
        };
        match decode(&payload) {
            Ok(Message::HelloAck { session_id, shard_map }) => {
                let range = shard_map
                    .first()
                    .map(|a| format!("layers {}..{}", a.layer_start, a.layer_end))
                    .unwrap_or_default();
                *vol.status.lock().unwrap() = format!("session:{session_id}:{range}");
            }
            Ok(Message::WeightChunk { weights, .. }) => {
                *vol.shard.lock().unwrap() = Some(weights);
                *vol.status.lock().unwrap() = "shard loaded".into();
            }
            Ok(Message::InferReq { sample_id, shard_id, activations, .. }) => {
                let guard = vol.shard.lock().unwrap();
                let mut x = activations;
                if let Some(w) = guard.as_ref() {
                    w.run_shard(&mut x);
                    vol.samples.fetch_add(1, Ordering::SeqCst);
                }
                drop(guard);
                if !send_msg(
                    &mut stream,
                    &Message::InferResp {
                        sample_id,
                        shard_id,
                        activations: x,
                    },
                ) {
                    break;
                }
            }
            Ok(Message::Bye) | Ok(Message::Error { .. }) | Err(_) => break,
            Ok(_) => {}
        }
    }
    *vol.status.lock().unwrap() = "disconnected".into();
    let _ = stream.shutdown(Shutdown::Both);
}

/// Test helper — clear both registries.
pub fn reset_sessions_for_test() {
    *HOST.lock().unwrap() = None;
    *VOL.lock().unwrap() = None;
}

/// Test helper — number of connected volunteers.
pub fn peer_count() -> usize {
    HOST.lock()
        .unwrap()
        .as_ref()
        .map(|h| h.peers.lock().unwrap().len())
        .unwrap_or(0)
}
