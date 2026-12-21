//! Real model sessions — distribute a loaded GGUF model's layers across
//! devices over TCP and run inference as a pipeline.
//!
//! The host loads the model, keeps the embedding + layer shard 0 + LM head,
//! and ships each peer its layer range as raw quantized tensors
//! (`Message::ModelChunk`). Generation streams activations shard-by-shard;
//! each owner keeps its own KV cache. std::thread + std::net only.

use std::collections::HashMap;
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use engine::llama::{load_gguf, sample_token, LlamaConfig, LlamaLayer, LlamaShard, QTensor, ShardCache};
use engine::Tensor;
use protocol::{decode, encode, frame, Caps, Message, Role, ShardAssignment};

use crate::token;

fn jesc(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
        .replace('\t', "\\t")
}

pub fn device_token() -> String {
    token::load_or_create(&token_path())
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Per-device token file (each node keeps its own permanent identity).
static TOKEN_FILE: Mutex<String> = Mutex::new(String::new());
pub fn set_token_file(path: &str) {
    *TOKEN_FILE.lock().unwrap() = path.to_string();
}
fn token_path() -> std::path::PathBuf {
    let t = TOKEN_FILE.lock().unwrap();
    std::path::PathBuf::from(if t.is_empty() { "shardmesh-device.token" } else { &t })
}

// ================= orchestrator pairing: permanent-token allowlist =================
// The orchestrator adds a volunteer's permanent token; volunteers run in the
// background and join automatically (offline LAN discovery or internet relay).
// mesh.json holds the allowlist — empty means open mesh (first-run convenience).

const MESH_FILE: &str = "mesh.json";

fn allow_get() -> Vec<String> {
    std::fs::read(MESH_FILE)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}
fn allow_set(v: &[String]) {
    if let Ok(b) = serde_json::to_vec(v) {
        std::fs::write(MESH_FILE, b).ok();
    }
}
pub fn mesh_add(token: &str) -> String {
    let mut a = allow_get();
    if !a.iter().any(|t| t == token) {
        a.push(token.to_string());
        allow_set(&a);
    }
    format!("{{\"ok\":true,\"allowlist\":{}}}", serde_json::to_string(&a).unwrap())
}
pub fn mesh_remove(token: &str) -> String {
    let mut a = allow_get();
    a.retain(|t| t != token);
    allow_set(&a);
    format!("{{\"ok\":true,\"allowlist\":{}}}", serde_json::to_string(&a).unwrap())
}
pub fn mesh_list() -> String {
    let a = allow_get();
    let now = now_ms();
    let mut rows: Vec<String> = Vec::new();
    {
        let host = HOST.lock().unwrap().clone();
        let mut seen: Vec<String> = Vec::new();
        if let Some(h) = host {
            for p in h.peers.lock().unwrap().iter() {
                seen.push(p.token.clone());
                let (tot, calls) = p.stage_ms.lock().map(|v| *v).unwrap_or((0, 0));
                let last_seen = p.last_seen.load(std::sync::atomic::Ordering::Relaxed);
                let last_infer = p.last_infer.load(std::sync::atomic::Ordering::Relaxed);
                let status = if last_infer > 0 && now.saturating_sub(last_infer) < 15_000 {
                    "working"
                } else if now.saturating_sub(last_seen) > 45_000 {
                    "stale"
                } else {
                    "idle"
                };
                rows.push(format!(
                    "{{\"token\":\"{}\",\"shard\":{},\"avg_ms\":{},\"connected\":true,\"status\":\"{}\"}}",
                    jesc(&p.token),
                    p.shard,
                    if calls > 0 { tot / calls as u128 } else { 0 },
                    status
                ));
            }
        }
        // paired but not connected right now
        for t in &a {
            if !seen.contains(t) {
                rows.push(format!(
                    "{{\"token\":\"{}\",\"shard\":0,\"avg_ms\":0,\"connected\":false,\"status\":\"offline\"}}",
                    jesc(t)
                ));
            }
        }
    }
    format!(
        "{{\"ok\":true,\"allowlist\":{},\"peers\":[{}],\"session\":\"{}\"}}",
        serde_json::to_string(&a).unwrap(),
        rows.join(","),
        jesc(&SESSION.lock().unwrap().0)
    )
}

/// Helper-side live status: is this device in the mesh, and is it doing work?
pub fn volunteer_status() -> String {
    let v = { VOL.lock().unwrap().clone() };
    match v {
        Some(vs) => {
            let status = vs.status.lock().unwrap().clone();
            let (has_shard, n_layers) = {
                let s = vs.shard.lock().unwrap();
                match s.as_ref() {
                    Some(sh) => (true, sh.layers.len()),
                    None => (false, 0),
                }
            };
            let steps = vs.steps.load(std::sync::atomic::Ordering::Relaxed);
            let connected = vs.connected.load(std::sync::atomic::Ordering::Relaxed);
            format!(
                "{{\"ok\":true,\"status\":\"{}\",\"token\":\"{}\",\"connected\":{},\"has_shard\":{},\"layers\":{},\"steps\":{}}}",
                jesc(&status),
                jesc(&vs.token),
                connected,
                has_shard,
                n_layers,
                steps
            )
        }
        None => {
            let t = token::load_or_create(&token_path());
            format!(
                "{{\"ok\":true,\"status\":\"service idle — listening\",\"token\":\"{}\",\"connected\":false,\"has_shard\":false,\"layers\":0,\"steps\":0}}",
                jesc(&t)
            )
        }
    }
}

/// Free the loaded model from memory (conductor can hot-swap models).
pub fn model_unload() -> String {
    let h = { HOST.lock().unwrap().clone() };
    match h {
        Some(hs) => {
            *hs.model.lock().unwrap() = None;
            *hs.tokenizer.lock().unwrap() = None;
            *hs.model_name.lock().unwrap() = String::new();
            "{\"ok\":true,\"note\":\"model freed from memory\"}".into()
        }
        None => "{\"ok\":true,\"note\":\"no model loaded\"}".into(),
    }
}

// ================= LAN auto-discovery (no commands on volunteer devices) =================
// Host: UDP broadcast beacon "SMH1|<tcp_port>|<session>" every 2 s.
// Volunteer: listens on the discovery port and auto-dials any beacon it hears.

pub const DISCOVERY_PORT: u16 = 7789;

static BEACON_ON: Mutex<bool> = Mutex::new(false);

pub fn discovery_start(host_port: u16) -> String {
    let mut on = BEACON_ON.lock().unwrap();
    if *on {
        return "{\"ok\":true,\"beacon\":\"already running\"}".into();
    }
    *on = true;
    drop(on);
    thread::spawn(move || {
        let sock = std::net::UdpSocket::bind("0.0.0.0:0").expect("beacon socket");
        sock.set_broadcast(true).ok();
        let msg = format!("SMH1|{}|{}", host_port, SESSION.lock().unwrap().0);
        let dest = format!("255.255.255.255:{}", DISCOVERY_PORT);
        loop {
            sock.send_to(msg.as_bytes(), &dest).ok();
            thread::sleep(std::time::Duration::from_secs(2));
        }
    });
    "{\"ok\":true,\"beacon\":\"broadcasting\"}".into()
}

static DIALED: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn start_redial(addr: String) {
    {
        let mut d = DIALED.lock().unwrap();
        if d.contains(&addr) {
            return;
        }
        d.push(addr.clone());
    }
    let vol = volunteer_state();
    thread::spawn(move || {
        loop {
            match TcpStream::connect(&addr) {
                Ok(stream) => {
                    stream.set_read_timeout(Some(Duration::from_secs(7200))).ok();
                    *vol.status.lock().unwrap() = format!("connected:{addr}");
                    volunteer_loop(vol.clone(), stream);
                    // connection ended (host restart, rejection, drop): allow
                    // re-dial when the next beacon arrives.
                    DIALED.lock().unwrap().retain(|a| a != &addr);
                    return;
                }
                Err(e) => {
                    *vol.status.lock().unwrap() = format!("dialing {addr}: {e}");
                    thread::sleep(std::time::Duration::from_secs(2));
                }
            }
        }
    });
}

/// Volunteer background service: listen for host beacons and join automatically.
pub fn volunteer_discover() -> String {
    let vol = volunteer_state();
    *vol.status.lock().unwrap() = format!("listening for host beacons on udp :{}", DISCOVERY_PORT);
    thread::spawn(move || {
        let sock = match std::net::UdpSocket::bind(("0.0.0.0", DISCOVERY_PORT)) {
            Ok(s) => s,
            Err(e) => {
                *vol.status.lock().unwrap() = format!("discovery bind failed: {e}");
                return;
            }
        };
        let mut buf = [0u8; 256];
        loop {
            if let Ok((n, src)) = sock.recv_from(&mut buf) {
                let msg = String::from_utf8_lossy(&buf[..n]).to_string();
                let mut parts = msg.split('|');
                if parts.next() == Some("SMH1") {
                    if let Some(port) = parts.next().and_then(|p| p.parse::<u16>().ok()) {
                        let addr = format!("{}:{}", src.ip(), port);
                        start_redial(addr);
                    }
                }
            }
        }
    });
    "{\"ok\":true,\"mode\":\"discovery\"}".into()
}

// ================= automated multi-step connect =================
pub fn auto_connect() -> String {
    let t0 = std::time::Instant::now();
    let mut steps: Vec<String> = Vec::new();
    let mut step = |name: &str, ok: bool, detail: String, ms: u128| {
        steps.push(format!(
            "{{\"step\":\"{}\",\"ok\":{},\"detail\":\"{}\",\"ms\":{}}}",
            name,
            ok,
            jesc(&detail),
            ms
        ));
    };

    // step 1: host link (listener + beacon) — started on demand
    let s = std::time::Instant::now();
    let st = status();
    let listening = st.contains("\"port\":7780");
    let r1 = if listening {
        "{\"ok\":true}".to_string()
    } else {
        host_start(7780)
    };
    let ok1 = r1.contains("\"ok\":true");
    step("host-link", ok1, if ok1 { "tcp :7780 open, beacon on".into() } else { r1.clone() }, s.elapsed().as_millis());

    // step 2: wait for volunteers (discovery + redial is automatic)
    let s = std::time::Instant::now();
    let mut n = 0;
    for _ in 0..50 {
        n = peer_count();
        if n > 0 {
            break;
        }
        thread::sleep(std::time::Duration::from_millis(200));
    }
    step("discover", n > 0, format!("{n} volunteer(s) joined"), s.elapsed().as_millis());

    // step 3: distribute layers
    let s = std::time::Instant::now();
    let r3 = if n > 0 { distribute() } else { "{\"ok\":false,\"error\":\"no devices connected\"}".to_string() };
    let ok3 = r3.contains("\"ok\":true");
    step("distribute", ok3, if ok3 { "layer shards streamed".into() } else { r3.clone() }, s.elapsed().as_millis());

    // step 4: verify
    let s = std::time::Instant::now();
    let st = status();
    let ok4 = ok3 && st.contains("peers");
    step("verify", ok4, format!("mesh state captured, total {} ms", t0.elapsed().as_millis()), s.elapsed().as_millis());

    format!(
        "{{\"ok\":{},\"steps\":[{}],\"mesh\":{}}}",
        ok3,
        steps.join(","),
        st
    )
}

// ================= deterministic LLM in the loop =================
// The loaded model (greedy, temperature 0) plans the orchestration steps.
// Same mesh state -> same plan text.
pub fn planner_plan(goal: &str) -> String {
    let (loaded, model_name, n_layer) = {
        let h = HOST.lock().unwrap().clone();
        match h {
            Some(hs) => {
                let m = hs.model.lock().unwrap();
                (
                    m.is_some(),
                    hs.model_name.lock().unwrap().clone(),
                    m.as_ref().map(|m| m.cfg.n_layer).unwrap_or(0),
                )
            }
            None => (false, String::new(), 0),
        }
    };
    if !loaded {
        return "{\"ok\":false,\"error\":\"no model loaded — load a GGUF first\"}".into();
    }
    let peers = peer_count();
    // plain-text prompt (this model's GGUF has no special chat tokens);
    // deterministic: greedy decode at temperature 0.
    let prompt = format!(
        "A plan for splitting an AI model's layers across devices.\n\
         Model: {} with {} layers. Helpers online: {}. Goal: {}.\n\
         Plan:\n1.",
        model_name, n_layer, peers, goal
    );
    match run(&prompt, 56, 0.0) {
        run_json if run_json.contains("\"ok\":true") => {
            let mut v: serde_json::Value = serde_json::from_str(&run_json).unwrap_or_default();
            if let Some(obj) = v.as_object_mut() {
                obj.insert("model".into(), serde_json::Value::String(model_name));
            }
            format!(
                "{{\"ok\":true,\"deterministic\":true,\"temperature\":0,\"plan\":{}}}",
                v
            )
        }
        e => format!("{{\"ok\":false,\"error\":\"planner failed: {}\"}}", jesc(&e)),
    }
}

// ------------------------------------------------------------------ host side

pub struct Peer {
    pub token: String,
    pub shard: usize, // 1-based: this peer runs shard `shard`
    pub out: Mutex<TcpStream>,
    pub stage_ms: Mutex<(u128, u64)>, // total ms, calls
    pub last_seen: AtomicU64,         // epoch ms — any frame
    pub last_infer: AtomicU64,        // epoch ms — inference work done
}

pub struct HostState {
    pub session: String,
    pub port: u16,
    pub peers: Mutex<Vec<Arc<Peer>>>,
    pub pending: Mutex<HashMap<u64, Tensor>>,
    pub cv: Condvar,
    pub model: Mutex<Option<engine::llama::LlamaModel>>,
    pub tokenizer: Mutex<Option<engine::tok::Tokenizer>>,
    pub model_name: Mutex<String>,
    pub model_license: Mutex<String>,
    pub model_load_ms: Mutex<u128>,
    pub local_ms: Mutex<(u128, u64)>,
    pub head_ms: Mutex<(u128, u64)>,
    pub runs: AtomicU64,
    pub sample: AtomicU64,
}

static HOST: Mutex<Option<Arc<HostState>>> = Mutex::new(None);
static VOL: Mutex<Option<Arc<VolState>>> = Mutex::new(None);

pub fn load_model(path: &str) -> String {
    match load_gguf(path) {
        Ok(l) => {
            let name = jesc(&l.meta_name);
            let lic = jesc(&l.meta_license);
            let ms = l.load_ms;
            let (n_layer, n_embd, n_head, n_head_kv, n_ffn, vocab, ctx) = (
                l.model.cfg.n_layer, l.model.cfg.n_embd, l.model.cfg.n_head,
                l.model.cfg.n_head_kv, l.model.cfg.n_ffn, l.model.cfg.n_vocab, l.model.cfg.ctx,
            );
            let bytes = l.model.param_bytes;
            let existing: Option<Arc<HostState>> = { HOST.lock().unwrap().clone() };
            let state = match existing {
                Some(h) => h,
                None => {
                    let s = Arc::new(new_host_state(0));
                    *HOST.lock().unwrap() = Some(s.clone());
                    s
                }
            };
            *state.model.lock().unwrap() = Some(l.model);
            *state.tokenizer.lock().unwrap() = Some(l.tokenizer);
            *state.model_name.lock().unwrap() = name.clone();
            *state.model_license.lock().unwrap() = lic.clone();
            *state.model_load_ms.lock().unwrap() = ms;
            format!(
                "{{\"ok\":true,\"name\":\"{name}\",\"license\":\"{lic}\",\"load_ms\":{ms},\
                 \"layers\":{n_layer},\"d_model\":{n_embd},\"heads\":{n_head},\"kv_heads\":{n_head_kv},\
                 \"ffn\":{n_ffn},\"vocab\":{vocab},\"ctx\":{ctx},\"param_bytes\":{bytes}}}"
            )
        }
        Err(e) => format!("{{\"ok\":false,\"error\":\"{}\"}}", jesc(&e)),
    }
}

fn new_host_state(port: u16) -> HostState {
    HostState {
        session: String::new(),
        port,
        peers: Mutex::new(Vec::new()),
        pending: Mutex::new(HashMap::new()),
        cv: Condvar::new(),
        model: Mutex::new(None),
        tokenizer: Mutex::new(None),
        model_name: Mutex::new(String::new()),
        model_license: Mutex::new(String::new()),
        model_load_ms: Mutex::new(0),
        local_ms: Mutex::new((0, 0)),
        head_ms: Mutex::new((0, 0)),
        runs: AtomicU64::new(0),
        sample: AtomicU64::new(0),
    }
}

pub fn host_start(port: u16) -> String {
    if let Some(h) = HOST.lock().unwrap().as_ref() {
        if h.port != 0 {
            return format!("{{\"ok\":true,\"session\":\"{}\",\"port\":{},\"already\":true}}", jesc(&h.session), h.port);
        }
        // registry exists from load_model: start the listener on it
        let h = h.clone();
        return start_listener(h, port);
    }
    let state = Arc::new(new_host_state(0));
    *HOST.lock().unwrap() = Some(state.clone());
    start_listener(state, port)
}

fn start_listener(host: Arc<HostState>, port: u16) -> String {
    let token = token::load_or_create(&token_path());
    let listener = match TcpListener::bind(("0.0.0.0", port)) {
        Ok(l) => l,
        Err(e) => return format!("{{\"ok\":false,\"error\":\"{}\"}}", jesc(&e.to_string())),
    };
    let session = format!("sm-{:06}", token.bytes().map(|b| b as u64).sum::<u64>() % 1_000_000);
    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(stream) = stream else { continue };
            let h = host.clone();
            thread::spawn(move || peer_loop(h, stream));
        }
    });
    *SESSION.lock().unwrap() = (session.clone(), port);
    discovery_start(port); // background devices find us automatically
    format!("{{\"ok\":true,\"session\":\"{session}\",\"port\":{port},\"token\":\"{}\"}}", jesc(&token))
}

static SESSION: Mutex<(String, u16)> = Mutex::new((String::new(), 0));

fn peer_loop(host: Arc<HostState>, mut stream: TcpStream) {
    stream.set_read_timeout(Some(Duration::from_secs(7200))).ok();
    let mut my_shard: usize = 0;
    let mut my_peer: Option<Arc<Peer>> = None;
    loop {
        let payload = match frame::read(&mut stream) {
            Ok(p) => p,
            Err(_) => break,
        };
        match decode(&payload) {
            Ok(Message::Hello { device_token, .. }) => {
                // orchestrator pairing: only added tokens join (open mesh if list empty)
                let allowed = allow_get();
                if !allowed.is_empty() && !allowed.contains(&device_token) {
                    let _ = frame::write(
                        &mut stream,
                        &encode(&Message::Error { message: "not paired with this orchestrator".into() }),
                    );
                    break;
                }
                let mut peers = host.peers.lock().unwrap();
                my_shard = peers.len() + 1;
                let n_parts = my_shard + 1;
                let n_layer = host
                    .model
                    .lock()
                    .unwrap()
                    .as_ref()
                    .map(|m| m.cfg.n_layer)
                    .unwrap_or(32);
                let per = n_layer / n_parts;
                let lo = (my_shard - 1) * per;
                let hi = if my_shard == n_parts - 1 { n_layer } else { my_shard * per } ;
                let map = vec![ShardAssignment {
                    device_token: device_token.clone(),
                    shard_id: my_shard as u32,
                    layer_start: lo as u32,
                    layer_end: hi as u32,
                }];
                let peer = Arc::new(Peer {
                    token: device_token,
                    shard: my_shard,
                    out: Mutex::new(stream.try_clone().expect("clone peer stream")),
                    stage_ms: Mutex::new((0, 0)),
                    last_seen: AtomicU64::new(now_ms()),
                    last_infer: AtomicU64::new(0),
                });
                peers.push(peer.clone());
                my_peer = Some(peer);
                drop(peers);
                let _ = frame::write(&mut stream, &encode(&Message::HelloAck {
                    session_id: SESSION.lock().unwrap().0.clone(),
                    shard_map: map,
                }));
            }
            Ok(Message::InferResp { sample_id, activations, .. }) => {
                if let Some(p) = &my_peer {
                    p.last_seen.store(now_ms(), std::sync::atomic::Ordering::Relaxed);
                    p.last_infer.store(now_ms(), std::sync::atomic::Ordering::Relaxed);
                }
                host.pending.lock().unwrap().insert(sample_id, activations);
                host.cv.notify_all();
            }
            Ok(Message::Stats { .. }) | Ok(Message::Error { .. }) => {
                if let Some(p) = &my_peer {
                    p.last_seen.store(now_ms(), std::sync::atomic::Ordering::Relaxed);
                }
            }
            Ok(Message::Bye) | Err(_) => break,
            Ok(_) => {
                if let Some(p) = &my_peer {
                    p.last_seen.store(now_ms(), std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
    }
    if my_shard != 0 {
        host.peers.lock().unwrap().retain(|p| p.shard != my_shard);
    }
    let _ = stream.shutdown(Shutdown::Both);
}

/// Ship every peer its layer range as raw quantized tensors.
static DISTRIBUTED: AtomicU64 = AtomicU64::new(0); // transferred bytes on last distribute

pub fn distribute() -> String {
    let Some(host) = HOST.lock().unwrap().clone() else {
        return "{\"ok\":false,\"error\":\"load a model first\"}".into();
    };
    let Some(model) = host.model.lock().unwrap().clone() else {
        return "{\"ok\":false,\"error\":\"load a model first\"}".into();
    };
    let peers = host.peers.lock().unwrap().clone();
    if peers.is_empty() {
        return "{\"ok\":false,\"error\":\"no devices connected\"}".into();
    }
    let n_parts = peers.len() + 1;
    let shards = model.split(n_parts);
    let model_id = format!("{}-{}", jesc(&host.model_name.lock().unwrap()), model.cfg.n_layer);
    let mut total_bytes = 0usize;
    let t0 = Instant::now();
    for (i, peer) in peers.iter().enumerate() {
        let shard = &shards[i + 1];
        let cfg_bytes = postcard_cfg(&shard.cfg);
        let mut out = peer.out.lock().unwrap();
        if frame::write(&mut *out, &encode(&Message::ModelChunk {
            model_id: model_id.clone(),
            name: "__cfg__".into(),
            dtype: 0,
            rows: shard.layer_start as u32,
            cols: shard.layers.len() as u32,
            data: cfg_bytes.clone(),
        })).is_err() {
            return format!("{{\"ok\":false,\"error\":\"peer {} write failed\"}}", peer.shard);
        }
        total_bytes += cfg_bytes.len();
        for (li, layer) in shard.layers.iter().enumerate() {
            let n = shard.layer_start + li;
            for (suffix, t) in [
                ("attn_norm", None),
                ("attn_q", Some(&layer.wq)),
                ("attn_k", Some(&layer.wk)),
                ("attn_v", Some(&layer.wv)),
                ("attn_output", Some(&layer.wo)),
                ("ffn_norm", None),
                ("ffn_gate", Some(&layer.w_gate)),
                ("ffn_up", Some(&layer.w_up)),
                ("ffn_down", Some(&layer.w_down)),
            ] {
                let (dtype, rows, cols, data): (u32, u32, u32, Vec<u8>) = match suffix {
                    "attn_norm" => (0, layer.attn_norm.len() as u32, 1, f32_bytes(&layer.attn_norm)),
                    "ffn_norm" => (0, layer.ffn_norm.len() as u32, 1, f32_bytes(&layer.ffn_norm)),
                    _ => {
                        let t = t.unwrap();
                        (t.dtype, t.rows as u32, t.cols as u32, t.bytes.clone())
                    }
                };
                total_bytes += data.len();
                if frame::write(&mut *out, &encode(&Message::ModelChunk {
                    model_id: model_id.clone(),
                    name: format!("blk.{n}.{suffix}"),
                    dtype,
                    rows,
                    cols,
                    data,
                })).is_err() {
                    return format!("{{\"ok\":false,\"error\":\"peer {} write failed\"}}", peer.shard);
                }
            }
        }
    }
    DISTRIBUTED.store(total_bytes as u64, Ordering::SeqCst);
    format!(
        "{{\"ok\":true,\"parts\":{n_parts},\"transferred_bytes\":{total_bytes},\"transfer_ms\":{},\"detail\":\"{}\"}}",
        t0.elapsed().as_millis(),
        jesc(&format!("{n_parts} devices (1 host + {} peers) share {} layers", peers.len(), model.cfg.n_layer))
    )
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn postcard_cfg(cfg: &LlamaConfig) -> Vec<u8> {
    // LlamaConfig is serde-serializable; protocol uses postcard
    postcard::to_allocvec(cfg).expect("cfg encode")
}

/// Real inference: tokenize the prompt, run the distributed pipeline
/// (prefill + autoregressive decode), return real text + real timings.
pub fn run(prompt: &str, max_new: usize, temperature: f32) -> String {
    let Some(host) = HOST.lock().unwrap().clone() else {
        return "{\"ok\":false,\"error\":\"load a model first\"}".into();
    };
    let Some(model) = host.model.lock().unwrap().clone() else {
        return "{\"ok\":false,\"error\":\"load a model first\"}".into();
    };
    let Some(tok) = host.tokenizer.lock().unwrap().clone() else {
        return "{\"ok\":false,\"error\":\"load a model first\"}".into();
    };
    let peers = host.peers.lock().unwrap().clone();
    let n_parts = peers.len() + 1;
    let shards = model.split(n_parts);
    let local = &shards[0];
    let mut cache = ShardCache::new(model.cfg.n_layer, model.cfg.n_head_kv * model.cfg.head_dim);
    let sample_id = host.sample.fetch_add(1, Ordering::SeqCst) + 1;
    let mut rng: u64 = sample_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;

    let mut tokens = tok.encode(prompt);
    if tokens.is_empty() {
        tokens.push(tok.bos_id);
    }
    let t0 = Instant::now();
    let mut stage_ms: Vec<(String, u128)> = Vec::new();

    // ---- run the chain for one chunk of tokens, returning logits ----
    let chain = |tokens: &[usize], pos: usize,
                     cache: &mut ShardCache,
                     stage_ms: &mut Vec<(String, u128)>| -> Result<Vec<f32>, String> {
        let d = model.cfg.n_embd;
        let mut x = Tensor::new(tokens.len(), d);
        for (r, &t) in tokens.iter().enumerate() {
            let row = model.embed_row(t);
            x.data[r * d..(r + 1) * d].copy_from_slice(&row);
        }
        let ts = Instant::now();
        let mut y = local.step(cache, &x, pos);
        stage_ms.push(("host".into(), ts.elapsed().as_millis()));
        for (i, peer) in peers.iter().enumerate() {
            let ts = Instant::now();
            let req = Message::InferReq {
                sample_id,
                shard_id: (i + 1) as u32,
                pos: pos as u32,
                activations: y.clone(),
            };
            {
                let mut out = peer.out.lock().unwrap();
                if frame::write(&mut *out, &encode(&req)).is_err() {
                    return Err("peer write failed".into());
                }
            }
            y = wait_tensor(&host, sample_id, Duration::from_secs(120))?;
            let ms = ts.elapsed().as_millis();
            let mut st = peer.stage_ms.lock().unwrap();
            st.0 += ms;
            st.1 += 1;
            stage_ms.push((format!("device-{}", i + 1), ms));
        }
        let ts = Instant::now();
        let logits = model.head(&y);
        stage_ms.push(("head".into(), ts.elapsed().as_millis()));
        Ok(logits)
    };

    // prefill the whole prompt
    let mut logits = match chain(&tokens, 0, &mut cache, &mut stage_ms) {
        Ok(l) => l,
        Err(e) => return format!("{{\"ok\":false,\"error\":\"{}\"}}", jesc(&e)),
    };
    let mut generated: Vec<usize> = Vec::new();
    for _ in 0..max_new {
        let next = sample_token(&logits, temperature, &mut rng);
        generated.push(next);
        if next == tok.eos_id {
            break;
        }
        let pos = tokens.len() + generated.len() - 1;
        logits = match chain(&[next], pos, &mut cache, &mut stage_ms) {
            Ok(l) => l,
            Err(e) => return format!("{{\"ok\":false,\"error\":\"{}\"}}", jesc(&e)),
        };
    }
    let dt = t0.elapsed();
    host.runs.fetch_add(1, Ordering::SeqCst);
    {
        let mut l = host.local_ms.lock().unwrap();
        l.0 += dt.as_millis();
    }

    let text = tok.decode(&generated);
    let prompt_tokens = tokens.len();
    let n_gen = generated.len();
    // real per-stage averages
    let mut agg: HashMap<String, (u128, u64)> = HashMap::new();
    for (name, ms) in &stage_ms {
        let e = agg.entry(name.clone()).or_insert((0, 0));
        e.0 += ms;
        e.1 += 1;
    }
    let stages: Vec<String> = agg
        .iter()
        .map(|(n, (tot, c))| format!("{{\"stage\":\"{}\",\"ms\":{},\"calls\":{}}}", jesc(n), *tot / (*c).max(1) as u128, *c))
        .collect();
    let device = if peers.is_empty() {
        "single-node".to_string()
    } else {
        format!("distributed ({} nodes)", n_parts)
    };
    format!(
        "{{\"ok\":true,\"text\":\"{}\",\"prompt_tokens\":{prompt_tokens},\"generated_tokens\":{n_gen},\
         \"latency_ms\":{},\"ms_per_token\":{:.0},\"device\":\"{}\",\"stages\":[{}]}}",
        jesc(&text),
        dt.as_millis(),
        dt.as_millis() as f64 / n_gen.max(1) as f64,
        jesc(&device),
        stages.join(",")
    )
}

fn wait_tensor(host: &Arc<HostState>, sample_id: u64, timeout: Duration) -> Result<Tensor, String> {
    let deadline = Instant::now() + timeout;
    let mut guard = host.pending.lock().unwrap();
    loop {
        if let Some(t) = guard.remove(&sample_id) {
            return Ok(t);
        }
        if Instant::now() >= deadline {
            return Err("peer timeout".into());
        }
        let (g, _) = host.cv.wait_timeout(guard, deadline - Instant::now()).unwrap();
        guard = g;
    }
}

pub fn status() -> String {
    if let Some(h) = HOST.lock().unwrap().as_ref() {
        let peers: Vec<String> = h
            .peers
            .lock()
            .unwrap()
            .iter()
            .map(|p| {
                let ms = p.stage_ms.lock().unwrap();
                format!(
                    "{{\"token\":\"{}\",\"shard\":{},\"avg_ms\":{}}}",
                    jesc(&p.token),
                    p.shard,
                    if ms.1 > 0 { ms.0 / ms.1 as u128 } else { 0 }
                )
            })
            .collect();
        let has_model = h.model.lock().unwrap().is_some();
        let arch = {
            let m = h.model.lock().unwrap();
            match m.as_ref() {
                Some(mm) => format!(
                    "\"layers\":{},\"d_model\":{},\"heads\":{},\"kv_heads\":{},\"ffn\":{},\"vocab\":{},\"ctx\":{},\"param_bytes\":{}",
                    mm.cfg.n_layer, mm.cfg.n_embd, mm.cfg.n_head, mm.cfg.n_head_kv,
                    mm.cfg.n_ffn, mm.cfg.n_vocab, mm.cfg.ctx, mm.param_bytes
                ),
                None => "\"layers\":0,\"d_model\":0,\"heads\":0,\"kv_heads\":0,\"ffn\":0,\"vocab\":0,\"ctx\":0,\"param_bytes\":0".into(),
            }
        };
        let load_ms = h.model_load_ms.lock().unwrap();
        let (session, port) = SESSION.lock().unwrap().clone();
        let distributed = DISTRIBUTED.load(Ordering::SeqCst) > 0;
        return format!(
            "{{\"ok\":true,\"role\":\"host\",\"session\":\"{}\",\"port\":{port},\"model_loaded\":{has_model},\
             \"model\":\"{}\",\"license\":\"{}\",{arch},\"load_ms\":{load_ms},\"distributed\":{distributed},\"runs\":{},\"peers\":[{}]}}",
            jesc(&session),
            jesc(&h.model_name.lock().unwrap()),
            jesc(&h.model_license.lock().unwrap()),
            h.runs.load(Ordering::SeqCst),
            peers.join(",")
        );
    }
    "{\"ok\":true,\"role\":\"none\"}".into()
}

// ------------------------------------------------------------- volunteer side

pub struct VolState {
    pub token: String,
    pub status: Mutex<String>,
    pub shard: Mutex<Option<LlamaShard>>,
    pub cache: Mutex<ShardCache>,
    pub last_sample: AtomicU64,
    pub steps: AtomicU64,
    pub connected: std::sync::atomic::AtomicBool,
}

fn volunteer_state() -> Arc<VolState> {
    let existing = { VOL.lock().unwrap().clone() };
    if let Some(v) = existing {
        return v;
    }
    let token = token::load_or_create(&token_path());
    let vol = Arc::new(VolState {
        token,
        status: Mutex::new("idle".into()),
        shard: Mutex::new(None),
        cache: Mutex::new(ShardCache::new(0, 1)),
        last_sample: AtomicU64::new(0),
        steps: AtomicU64::new(0),
        connected: std::sync::atomic::AtomicBool::new(false),
    });
    *VOL.lock().unwrap() = Some(vol.clone());
    vol
}

/// Dial a host, receive a real layer shard, and serve it. The cache resets
/// whenever the host starts a new sample.
pub fn volunteer_start(addr: &str) -> String {
    let vol = volunteer_state();
    let token = vol.token.clone();
    start_redial(addr.to_string());
    format!("{{\"ok\":true,\"token\":\"{}\",\"addr\":\"{}\"}}", jesc(&token), jesc(addr))
}

fn volunteer_loop(vol: Arc<VolState>, mut stream: TcpStream) {
    let _ = frame::write(&mut stream, &encode(&Message::Hello {
        device_token: vol.token.clone(),
        role: Role::Volunteer,
        caps: Caps { mem_mb: 4096, abi: "arm64-v8a".into(), throughput_hint: 100 },
    }));
    // staging area for incoming tensors until the shard is complete
    let mut cfg: Option<LlamaConfig> = None;
    let mut layer_start = 0usize;
    let mut tensors: Vec<(String, QTensor)> = Vec::new();
    let mut layer_count = 0usize;
    loop {
        let payload = match frame::read(&mut stream) {
            Ok(p) => p,
            Err(_) => break,
        };
        match decode(&payload) {
            Ok(Message::HelloAck { session_id, shard_map }) => {
                vol.connected.store(true, std::sync::atomic::Ordering::Relaxed);
                let range = shard_map.first().map(|a| format!("layers {}..{}", a.layer_start, a.layer_end)).unwrap_or_default();
                *vol.status.lock().unwrap() = format!("session:{session_id}:{range}");
            }
            Ok(Message::ModelChunk { name, dtype, rows, cols, data, .. }) => {
                if name == "__cfg__" {
                    cfg = postcard::from_bytes(&data).ok();
                    layer_start = rows as usize;
                    layer_count = cols as usize;
                } else {
                    tensors.push((name, QTensor { rows: rows as usize, cols: cols as usize, dtype, bytes: data }));
                }
                // complete when all 9 tensors per layer arrived
                if let Some(cfg) = cfg.as_ref() {
                    if layer_count > 0 && tensors.len() == layer_count * 9 {
                        let shard = assemble(cfg, layer_start, &tensors);
                        {
                            let mut c = vol.cache.lock().unwrap();
                            *c = ShardCache::new(cfg.n_layer, cfg.n_head_kv * cfg.head_dim);
                        }
                        *vol.shard.lock().unwrap() = Some(shard);
                        tensors.clear();
                        *vol.status.lock().unwrap() = format!("shard ready: layers {}..{}", layer_start, layer_start + layer_count);
                    }
                }
            }
            Ok(Message::InferReq { sample_id, pos, activations, .. }) => {
                let mut resp = activations.clone();
                if vol.last_sample.load(Ordering::SeqCst) != sample_id {
                    vol.cache.lock().unwrap().reset();
                    vol.last_sample.store(sample_id, Ordering::SeqCst);
                }
                let done = {
                    let shard_guard = vol.shard.lock().unwrap();
                    if let Some(shard) = shard_guard.as_ref() {
                        let mut cache = vol.cache.lock().unwrap();
                        resp = shard.step(&mut cache, &activations, pos as usize);
                        true
                    } else {
                        false
                    }
                };
                if done {
                    vol.steps.fetch_add(1, Ordering::SeqCst);
                }
                let _ = frame::write(&mut stream, &encode(&Message::InferResp {
                    sample_id,
                    shard_id: 0,
                    activations: resp,
                }));
            }
            Ok(Message::Bye) | Err(_) => break,
            Ok(_) => {}
        }
    }
    vol.connected.store(false, std::sync::atomic::Ordering::Relaxed);
    *vol.status.lock().unwrap() = "disconnected".into();
    let _ = stream.shutdown(Shutdown::Both);
}

fn assemble(cfg: &LlamaConfig, layer_start: usize, tensors: &[(String, QTensor)]) -> LlamaShard {
    let mut by_name: HashMap<&str, &QTensor> = HashMap::new();
    let mut norms: HashMap<&str, &[u8]> = HashMap::new();
    for (n, t) in tensors {
        if n.ends_with("_norm") {
            norms.insert(n, &t.bytes);
        } else {
            by_name.insert(n, t);
        }
    }
    let get = |n: &str| -> QTensor {
        by_name.get(n).map(|t| QTensor::clone(*t)).expect("shard tensor")
    };
    let get_norm = |n: &str| -> Vec<f32> {
        norms
            .get(n)
            .map(|b| b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
            .unwrap_or_default()
    };
    let n = tensors.len() / 9;
    let layers = (0..n).map(|i| LlamaLayer {
        attn_norm: get_norm(&format!("blk.{}.attn_norm", layer_start + i)),
        wq: get(&format!("blk.{}.attn_q", layer_start + i)),
        wk: get(&format!("blk.{}.attn_k", layer_start + i)),
        wv: get(&format!("blk.{}.attn_v", layer_start + i)),
        wo: get(&format!("blk.{}.attn_output", layer_start + i)),
        ffn_norm: get_norm(&format!("blk.{}.ffn_norm", layer_start + i)),
        w_gate: get(&format!("blk.{}.ffn_gate", layer_start + i)),
        w_up: get(&format!("blk.{}.ffn_up", layer_start + i)),
        w_down: get(&format!("blk.{}.ffn_down", layer_start + i)),
    }).collect();
    LlamaShard { cfg: cfg.clone(), layer_start, layers }
}

pub fn vol_status() -> Option<String> {
    VOL.lock().unwrap().as_ref().map(|v| {
        format!(
            "{{\"ok\":true,\"role\":\"volunteer\",\"status\":\"{}\",\"steps\":{}}}",
            jesc(&v.status.lock().unwrap()),
            v.steps.load(Ordering::SeqCst)
        )
    })
}

pub fn reset_for_test() {
    *HOST.lock().unwrap() = None;
    *VOL.lock().unwrap() = None;
    *SESSION.lock().unwrap() = (String::new(), 0);
}

pub fn peer_count() -> usize {
    HOST.lock().unwrap().as_ref().map(|h| h.peers.lock().unwrap().len()).unwrap_or(0)
}
