//! shardmesh-server — the ShardMesh node. Serves the Material You UI and a
//! real JSON API over the GGUF engine + session layer. Every endpoint does
//! real work: load open-weight GGUF models, split their layers across
//! connected devices over TCP, run real inference.
//!
//! Usage:
//!   shardmesh-server [--port 8877] [--ui DIR] [--model FILE.gguf]
//!                    [--volunteer HOST:PORT]

use std::fs;
use std::io::{BufRead, BufReader, Read};
use std::net::UdpSocket;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::thread;

use serde_json::{json, Value};

fn jesc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn main() {
    let mut port: u16 = 8877;
    let mut ui_dir = PathBuf::from("web/ui");
    let mut model: Option<String> = None;
    let mut volunteer: Option<String> = None;
    let mut service = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--port" => port = args.next().and_then(|v| v.parse().ok()).unwrap_or(8877),
            "--ui" => ui_dir = PathBuf::from(args.next().unwrap_or("web/ui".into())),
            "--model" => model = args.next(),
            "--volunteer" => volunteer = args.next(),
            "--service" => service = true,
            "--token-file" => {
                if let Some(f) = args.next() {
                    node::model_sessions::set_token_file(&f);
                }
            }
            "--help" => {
                eprintln!("shardmesh-server [--port N] [--ui DIR] [--model F.gguf] [--volunteer HOST:PORT] [--service] [--token-file F]");
                return;
            }
            other => eprintln!("unknown arg {other}"),
        }
    }
    if let Some(m) = &model {
        let r = node::model_sessions::load_model(m);
        eprintln!("model.load -> {r}");
        // with a model loaded, open the mesh link automatically — the backend
        // does all the connecting; devices discover this node by beacon.
        let r = node::model_sessions::host_start(7780);
        eprintln!("host.start -> {r}");
    }
    if service {
        // background volunteer service: no address needed — discovers hosts
        // automatically on the local network (and via relay in internet mode).
        let r = node::model_sessions::volunteer_discover();
        eprintln!("volunteer.service -> {r}");
    }
    if let Some(addr) = &volunteer {
        let r = node::model_sessions::volunteer_start(addr);
        eprintln!("volunteer.start -> {r}");
    }
    let server = tiny_http::Server::http(("0.0.0.0", port)).expect("bind http");
    eprintln!("shardmesh-server listening on 0.0.0.0:{port} (ui: {})", ui_dir.display());
    for mut req in server.incoming_requests() {
        let url = req.url().to_string();
        if url == "/api/invoke" && req.method() == &tiny_http::Method::Post {
            let mut body = String::new();
            req.as_reader().read_to_string(&mut body).ok();
            let resp = invoke(&body);
            let _ = req.respond(json_response(&resp));
        } else if url == "/api/health" {
            let _ = req.respond(json_response("{\"ok\":true}"));
        } else {
            let _ = req.respond(static_file(&ui_dir, &url));
        }
    }
}

fn json_response(body: &str) -> tiny_http::Response<std::io::Cursor<Vec<u8>>> {
    tiny_http::Response::from_data(body.as_bytes().to_vec())
        .with_header(tiny_http::Header::from_bytes("Content-Type", "application/json").unwrap())
        .with_header(tiny_http::Header::from_bytes("Access-Control-Allow-Origin", "*").unwrap())
}

fn static_file(ui_dir: &Path, url: &str) -> tiny_http::Response<std::io::Cursor<Vec<u8>>> {
    let path = url.split('?').next().unwrap_or("/");
    let rel = if path == "/" { "index.html" } else { path.trim_start_matches('/') };
    if rel.contains("..") {
        return tiny_http::Response::from_string("bad path").with_status_code(400);
    }
    let full = ui_dir.join(rel);
    let data = fs::read(&full).or_else(|_| fs::read(ui_dir.join("index.html")));
    match data {
        Ok(d) => {
            let ct = match full.extension().and_then(|e| e.to_str()) {
                Some("html") => "text/html; charset=utf-8",
                Some("js") => "application/javascript",
                Some("css") => "text/css",
                Some("woff2") => "font/woff2",
                Some("svg") => "image/svg+xml",
                Some("png") => "image/png",
                Some("json") => "application/json",
                _ => "application/octet-stream",
            };
            tiny_http::Response::from_data(d).with_header(tiny_http::Header::from_bytes("Content-Type", ct).unwrap())
        }
        Err(_) => tiny_http::Response::from_string("not found").with_status_code(404),
    }
}

/// The real dispatch — every method touches the engine/session layer.
fn invoke(body: &str) -> String {
    let v: Value = match serde_json::from_str(body) {
        Ok(v) => v,
        Err(e) => return format!("{{\"ok\":false,\"error\":\"bad json: {e}\"}}"),
    };
    let method = v.get("method").and_then(|m| m.as_str()).unwrap_or("");
    let args = v.get("args").cloned().unwrap_or(json!({}));
    let a = |k: &str| args.get(k).cloned().unwrap_or(Value::Null);
    match method {
        "device.token" => json!({"ok": true, "value": node::model_sessions::device_token()}).to_string(),
        "engine.version" => json!({"ok": true, "value": "shardmesh 0.6.0 (gguf/llama inference engine)"}).to_string(),
        "model.load" => {
            let path = a("path").as_str().unwrap_or("").to_string();
            node::model_sessions::load_model(&path)
        }
        "model.unload" => node::model_sessions::model_unload(),
        "volunteer.status" => node::model_sessions::volunteer_status(),
        "engine.list" => engine_list(),
        "engine.select" => engine_select(a("id").as_str().unwrap_or("shardmesh")),
        "host.run" => {
            let prompt = a("prompt").as_str().unwrap_or("").to_string();
            let max_new = a("max_new_tokens").as_u64().unwrap_or(24) as usize;
            let temperature = a("temperature").as_f64().unwrap_or(0.0) as f32;
            match ENGINE.lock().unwrap().as_str() {
                "ollama" => external_run_ollama(&prompt, max_new, temperature),
                "llamacpp" => external_run_llamacpp(&prompt, max_new, temperature),
                _ => node::model_sessions::run(&prompt, max_new, temperature),
            }
        }
        "node.status" | "model.info" => node::model_sessions::status(),
        "host.start" => {
            let port = a("port").as_u64().unwrap_or(7780) as u16;
            node::model_sessions::host_start(port)
        }
        "host.distribute" => node::model_sessions::distribute(),
        "volunteer.start" => {
            let addr = a("addr").as_str().unwrap_or("").to_string();
            if addr.is_empty() {
                node::model_sessions::volunteer_discover()
            } else {
                node::model_sessions::volunteer_start(&addr)
            }
        }
        "mesh.add" => node::model_sessions::mesh_add(a("token").as_str().unwrap_or("")),
        "mesh.remove" => node::model_sessions::mesh_remove(a("token").as_str().unwrap_or("")),
        "mesh.list" => node::model_sessions::mesh_list(),
        "auto.connect" => node::model_sessions::auto_connect(),
        "planner.plan" => {
            let goal = a("goal").as_str().unwrap_or("pair volunteers, split layers across devices, and verify the mesh").to_string();
            node::model_sessions::planner_plan(&goal)
        }
        "models.search" => models_search(a("q").as_str().unwrap_or("")),
        "models.files" => models_files(a("repo").as_str().unwrap_or("")),
        "models.download" => models_download(
            a("repo").as_str().unwrap_or(""),
            a("file").as_str().unwrap_or(""),
            a("size").as_u64().unwrap_or(0),
        ),
        "models.download_status" => dl_status(),
        "tunnel.start" => tunnel_start(a("provider").as_str().unwrap_or("cloudflared")),
        "tunnel.stop" => tunnel_stop(),
        "tunnel.status" => tunnel_status(),
        "net.status" => net_status(),
        "engine.demoInfer" => json!({"ok": false, "error": "removed: use model.load + host.run with a real GGUF model"}).to_string(),
        other => format!("{{\"ok\":false,\"error\":\"unknown method: {other}\"}}"),
    }
}

// ================= HTTP helpers (curl-backed; the backend does all networking) =================

fn urlencode(q: &str) -> String {
    let mut out = String::new();
    for b in q.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn curl_json(url: &str) -> Result<Value, String> {
    let out = std::process::Command::new("curl")
        .args(["-sL", "--max-time", "25", "-H", "User-Agent: shardmesh-research/0.6", url])
        .output()
        .map_err(|e| format!("curl failed: {e}"))?;
    if !out.status.success() {
        return Err(format!("http exit {}", out.status));
    }
    serde_json::from_slice(&out.stdout).map_err(|e| format!("bad json: {e}"))
}

fn models_search(q: &str) -> String {
    if q.trim().is_empty() {
        return "{\"ok\":false,\"error\":\"empty query\"}".into();
    }
    let url = format!(
        "https://huggingface.co/api/models?search={}&filter=gguf&sort=downloads&direction=-1&limit=15",
        urlencode(q.trim())
    );
    match curl_json(&url) {
        Ok(Value::Array(items)) => {
            let rows: Vec<String> = items
                .iter()
                .filter_map(|m| {
                    let id = m.get("id")?.as_str()?;
                    Some(format!(
                        "{{\"repo\":\"{}\",\"downloads\":{},\"likes\":{}}}",
                        id.replace('\\', "\\\\").replace('"', "\\\""),
                        m.get("downloads").and_then(|d| d.as_i64()).unwrap_or(0),
                        m.get("likes").and_then(|d| d.as_i64()).unwrap_or(0)
                    ))
                })
                .collect();
            format!("{{\"ok\":true,\"results\":[{}]}}", rows.join(","))
        }
        Ok(_) => "{\"ok\":true,\"results\":[]}".into(),
        Err(e) => format!("{{\"ok\":false,\"error\":\"{}\"}}", e.replace('"', "'")),
    }
}

fn models_files(repo: &str) -> String {
    if repo.is_empty() || !repo.contains('/') {
        return "{\"ok\":false,\"error\":\"repo must be owner/name\"}".into();
    }
    let url = format!(
        "https://huggingface.co/api/models/{}/tree/main",
        repo.trim_matches('/')
    );
    match curl_json(&url) {
        Ok(Value::Array(items)) => {
            let rows: Vec<String> = items
                .iter()
                .filter_map(|f| {
                    let path = f.get("path")?.as_str()?;
                    if !path.to_lowercase().ends_with(".gguf") {
                        return None;
                    }
                    if f.get("type").and_then(|t| t.as_str()) != Some("file") {
                        return None;
                    }
                    Some(format!(
                        "{{\"file\":\"{}\",\"size\":{}}}",
                        path.replace('\\', "\\\\").replace('"', "\\\""),
                        f.get("size").and_then(|s| s.as_i64()).unwrap_or(0)
                    ))
                })
                .collect();
            format!("{{\"ok\":true,\"repo\":\"{}\",\"files\":[{}]}}", repo, rows.join(","))
        }
        Ok(_) => format!("{{\"ok\":true,\"repo\":\"{}\",\"files\":[]}}", repo),
        Err(e) => format!("{{\"ok\":false,\"error\":\"{}\"}}", e.replace('"', "'")),
    }
}

// ---- model download: background thread + progress polling ----
static DL: LazyLock<Mutex<DlState>> = LazyLock::new(|| {
    Mutex::new(DlState {
        state: "idle".into(),
        repo: String::new(),
        file: String::new(),
        path: String::new(),
        total: 0,
        got: 0,
        err: String::new(),
    })
});

struct DlState {
    state: String, // idle | downloading | done | error
    repo: String,
    file: String,
    path: String,
    total: u64,
    got: u64,
    err: String,
}

fn dl_status() -> String {
    let d = DL.lock().unwrap();
    format!(
        "{{\"ok\":true,\"state\":\"{}\",\"repo\":\"{}\",\"file\":\"{}\",\"path\":\"{}\",\"total\":{},\"got\":{},\"err\":\"{}\"}}",
        d.state, d.repo, d.file, d.path, d.total, d.got, d.err
    )
}

fn models_download(repo: &str, file: &str, size: u64) -> String {
    if repo.is_empty() || !file.to_lowercase().ends_with(".gguf") {
        return "{\"ok\":false,\"error\":\"need repo and a .gguf file\"}".into();
    }
    {
        let d = DL.lock().unwrap();
        if d.state == "downloading" {
            return "{\"ok\":false,\"error\":\"a download is already running\"}".into();
        }
    }
    let name = file.rsplit('/').next().unwrap_or(file).to_string();
    let path = format!("models/{name}");
    std::fs::create_dir_all("models").ok();
    {
        let mut d = DL.lock().unwrap();
        *d = DlState {
            state: "downloading".into(),
            repo: repo.into(),
            file: file.into(),
            path: path.clone(),
            total: size,
            got: 0,
            err: String::new(),
        };
    }
    let url = format!("https://huggingface.co/{}/resolve/main/{}", repo.trim_matches('/'), file);
    let path2 = path.clone();
    let file2 = file.to_string();
    let repo2 = repo.to_string();
    thread::spawn(move || {
        let res = std::process::Command::new("curl")
            .args([
                "-sL", "-C", "-", "--max-time", "3600",
                "--output", &path2, &url,
            ])
            .status();
        let mut d = DL.lock().unwrap();
        match res {
            Ok(s) if s.success() => {
                d.state = "done".into();
                d.got = std::fs::metadata(&path2).map(|m| m.len()).unwrap_or(d.total);
            }
            Ok(s) => {
                d.state = "error".into();
                d.err = format!("curl exit {s}");
            }
            Err(e) => {
                d.state = "error".into();
                d.err = e.to_string();
            }
        }
        let _ = (file2, repo2);
    });
    "{\"ok\":true,\"state\":\"downloading\"}".into()
}

// ================= tunnels (Cloudflare, ngrok) — run on the host, backend-managed =================

struct TunnelState {
    provider: String,
    url: String,
    state: String,
    log: String,
    child: Option<std::process::Child>,
}

static TUN: Mutex<Option<TunnelState>> = Mutex::new(None);

fn tunnel_status() -> String {
    let t = TUN.lock().unwrap();
    match t.as_ref() {
        Some(t) => format!(
            "{{\"ok\":true,\"provider\":\"{}\",\"url\":\"{}\",\"state\":\"{}\",\"log\":\"{}\"}}",
            t.provider, t.url, t.state, jesc(&t.log)
        ),
        None => "{\"ok\":true,\"provider\":\"none\",\"url\":\"\",\"state\":\"off\"}".into(),
    }
}

fn tunnel_stop() -> String {
    let mut t = TUN.lock().unwrap();
    if let Some(mut ts) = t.take() {
        if let Some(c) = ts.child.as_mut() {
            c.kill().ok();
        }
    }
    "{\"ok\":true,\"state\":\"off\"}".into()
}

fn tunnel_start(provider: &str) -> String {
    {
        let t = TUN.lock().unwrap();
        if t.is_some() {
            return "{\"ok\":false,\"error\":\"a tunnel is already running — stop it first\"}".into();
        }
    }
    let (bin, args): (&str, Vec<String>) = match provider {
        "cloudflared" => {
            let local = "tools/cloudflared";
            let bin = if std::path::Path::new(local).exists() { local } else { "cloudflared" };
            (
                bin,
                vec!["tunnel".into(), "--url".into(), "http://127.0.0.1:8877".into()],
            )
        }
        "ngrok" => (
            "ngrok",
            vec!["http".into(), "8877".into(), "--log".into(), "stdout".into()],
        ),
        other => return format!("{{\"ok\":false,\"error\":\"unknown provider: {other} (cloudflared | ngrok)\"}}"),
    };
    if which_missing(bin) {
        return format!(
            "{{\"ok\":false,\"error\":\"{bin} binary not found — install it or place it at tools/{bin}\"}}"
        );
    }
    let mut child = match std::process::Command::new(bin)
        .args(&args)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return format!("{{\"ok\":false,\"error\":\"spawn failed: {e}\"}}"),
    };
    // scan the tunnel process output for the public URL
    fn scan<R: Read + Send + 'static>(stream: R) -> std::thread::JoinHandle<()> {
        std::thread::spawn(move || {
            let reader = BufReader::new(stream);
            for line in reader.lines().map_while(Result::ok) {
                let mut t = TUN.lock().unwrap();
                if let Some(ts) = t.as_mut() {
                    ts.log.push_str(&line);
                    ts.log.push('\n');
                    if ts.log.len() > 4000 {
                        ts.log = ts.log[ts.log.len() - 4000..].to_string();
                    }
                    if ts.url.is_empty() {
                        if let Some(idx) = line.find("https://") {
                            let rest = &line[idx..];
                            let url: String = rest
                                .chars()
                                .take_while(|c| !c.is_whitespace() && *c != '"' && *c != '\'')
                                .collect();
                            if url.contains("trycloudflare.com") || url.contains("ngrok") {
                                ts.url = url;
                                ts.state = "up".into();
                            }
                        }
                    }
                }
            }
        })
    }
    if let Some(e) = child.stderr.take() {
        scan(e);
    }
    if let Some(o) = child.stdout.take() {
        scan(o);
    }
    *TUN.lock().unwrap() = Some(TunnelState {
        provider: provider.into(),
        url: String::new(),
        state: "starting".into(),
        log: String::new(),
        child: Some(child),
    });
    // wait briefly for the URL to appear
    for _ in 0..40 {
        std::thread::sleep(std::time::Duration::from_millis(250));
        let t = TUN.lock().unwrap();
        if let Some(ts) = t.as_ref() {
            if !ts.url.is_empty() {
                return format!(
                    "{{\"ok\":true,\"provider\":\"{}\",\"url\":\"{}\",\"state\":\"up\"}}",
                    ts.provider, ts.url
                );
            }
        }
    }
    let t = TUN.lock().unwrap();
    let ts = t.as_ref().unwrap();
    if ts.state == "starting" {
        format!(
            "{{\"ok\":true,\"provider\":\"{}\",\"state\":\"starting\",\"note\":\"still connecting — check tunnel.status shortly\",\"log\":\"{}\"}}",
            ts.provider,
            jesc(&ts.log.chars().rev().take(300).collect::<String>().chars().rev().collect::<String>())
        )
    } else {
        format!("{{\"ok\":true,\"provider\":\"{}\",\"url\":\"{}\",\"state\":\"{}\"}}", ts.provider, ts.url, ts.state)
    }
}

fn which_missing(bin: &str) -> bool {
    if bin.contains('/') {
        return !std::path::Path::new(bin).exists();
    }
    std::env::var_os("PATH")
        .map(|p| {
            std::env::split_paths(&p).all(|d| !d.join(bin).exists())
        })
        .unwrap_or(true)
}

// ================= inference engines =================
// shardmesh = built-in llama.cpp-style engine (distributed layer pipeline);
// ollama / llamacpp = real local servers people already run — delegated honestly.

static ENGINE: Mutex<String> = Mutex::new(String::new()); // "" or "shardmesh" | "ollama" | "llamacpp"

fn http_ok(url: &str) -> bool {
    std::process::Command::new("curl")
        .args(["-s", "--max-time", "1", "-o", "/dev/null", "-w", "%{http_code}", url])
        .output()
        .map(|o| o.stdout.starts_with(b"2") || o.stdout.starts_with(b"4"))
        .unwrap_or(false)
}

fn engine_list() -> String {
    let ollama_up = http_ok("http://127.0.0.1:11434/api/tags");
    let llamacpp_up = http_ok("http://127.0.0.1:8080/health");
    let selected = { ENGINE.lock().unwrap().clone() };
    let sel = if selected.is_empty() { "shardmesh" } else { selected.as_str() };
    format!(
        "{{\"ok\":true,\"selected\":\"{sel}\",\"engines\":[\
         {{\"id\":\"shardmesh\",\"name\":\"ShardMesh (built-in, distributed)\",\"available\":true}},\
         {{\"id\":\"ollama\",\"name\":\"Ollama\",\"available\":{ollama_up}}},\
         {{\"id\":\"llamacpp\",\"name\":\"llama.cpp server\",\"available\":{llamacpp_up}}}]}}"
    )
}

fn engine_select(id: &str) -> String {
    let known = matches!(id, "shardmesh" | "ollama" | "llamacpp");
    if !known {
        return format!("{{\"ok\":false,\"error\":\"unknown engine: {id}\"}}");
    }
    if id == "ollama" && !http_ok("http://127.0.0.1:11434/api/tags") {
        return "{\"ok\":false,\"error\":\"Ollama is not running on this machine (port 11434)\"}".into();
    }
    if id == "llamacpp" && !http_ok("http://127.0.0.1:8080/health") {
        return "{\"ok\":false,\"error\":\"llama.cpp server is not running on this machine (port 8080)\"}".into();
    }
    *ENGINE.lock().unwrap() = id.to_string();
    format!("{{\"ok\":true,\"selected\":\"{id}\"}}")
}

fn external_run_ollama(prompt: &str, max_new: usize, temperature: f32) -> String {
    let body = serde_json::json!({
        "model": "smollm2:135m",
        "prompt": prompt,
        "stream": false,
        "options": { "num_predict": max_new, "temperature": temperature }
    });
    let out = std::process::Command::new("curl")
        .args(["-s", "--max-time", "300", "-X", "POST", "http://127.0.0.1:11434/api/generate", "-d", &body.to_string()])
        .output();
    match out {
        Ok(o) if o.status.success() => {
            let v: Value = serde_json::from_slice(&o.stdout).unwrap_or_default();
            let text = v.get("response").and_then(|t| t.as_str()).unwrap_or("");
            let evals = v.get("eval_count").and_then(|t| t.as_u64()).unwrap_or(0);
            let ms = v.get("total_duration").and_then(|t| t.as_u64()).unwrap_or(0) / 1_000_000;
            format!(
                "{{\"ok\":true,\"text\":\"{}\",\"prompt_tokens\":0,\"generated_tokens\":{},\"latency_ms\":{},\"ms_per_token\":{},\"device\":\"ollama (single-node)\",\"stages\":[]}}",
                text.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n"),
                evals,
                ms,
                if evals > 0 { ms / evals } else { 0 }
            )
        }
        Ok(o) => format!("{{\"ok\":false,\"error\":\"ollama error: {}\"}}", String::from_utf8_lossy(&o.stdout).replace('"', "'")),
        Err(e) => format!("{{\"ok\":false,\"error\":\"{e}\"}}"),
    }
}

fn external_run_llamacpp(prompt: &str, max_new: usize, temperature: f32) -> String {
    let body = serde_json::json!({
        "prompt": prompt,
        "n_predict": max_new,
        "temperature": temperature
    });
    let out = std::process::Command::new("curl")
        .args(["-s", "--max-time", "300", "-X", "POST", "http://127.0.0.1:8080/completion", "-d", &body.to_string()])
        .output();
    match out {
        Ok(o) if o.status.success() => {
            let v: Value = serde_json::from_slice(&o.stdout).unwrap_or_default();
            let text = v.get("content").and_then(|t| t.as_str()).unwrap_or("");
            let ms = v.get("timings").and_then(|t| t.get("prompt_ms")).and_then(|t| t.as_u64()).unwrap_or(0)
                + v.get("timings").and_then(|t| t.get("predicted_ms")).and_then(|t| t.as_u64()).unwrap_or(0);
            format!(
                "{{\"ok\":true,\"text\":\"{}\",\"prompt_tokens\":0,\"generated_tokens\":0,\"latency_ms\":{},\"ms_per_token\":0,\"device\":\"llama.cpp server (single-node)\",\"stages\":[]}}",
                text.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n"),
                ms
            )
        }
        Ok(o) => format!("{{\"ok\":false,\"error\":\"llama.cpp error: {}\"}}", String::from_utf8_lossy(&o.stdout).replace('"', "'")),
        Err(e) => format!("{{\"ok\":false,\"error\":\"{e}\"}}"),
    }
}

/// Real network state — interfaces, IP, wireless presence.
fn net_status() -> String {
    let ip = UdpSocket::bind("0.0.0.0:0")
        .and_then(|s| {
            s.connect("8.8.8.8:80")?;
            Ok(s.local_addr()?.ip().to_string())
        })
        .unwrap_or_else(|_| "offline".into());
    let wireless = std::fs::read_to_string("/proc/net/wireless")
        .map(|s| s.lines().count() > 2)
        .unwrap_or(false);
    let mut ifaces = Vec::new();
    if let Ok(rd) = std::fs::read_dir("/sys/class/net") {
        for e in rd.flatten() {
            ifaces.push(e.file_name().to_string_lossy().to_string());
        }
    }
    ifaces.sort();
    json!({
        "ok": true,
        "ip": ip,
        "wifi": wireless,
        "interfaces": ifaces,
    })
    .to_string()
}
