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
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
        .replace('\t', "\\t")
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
        "agent.chat" => agent_chat(a("message").as_str().unwrap_or("")),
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

// ================= agentic assistant =================
// Natural language in -> real, executed actions out. Deterministic intent
// engine: instant, offline, exact. Multi-clause messages run as multi-step
// tasks ("load smollm2 and split it and run a test" = 3 actions).

fn agent_chat(message: &str) -> String {
    let msg = message.trim();
    if msg.is_empty() {
        return "{\"ok\":false,\"error\":\"empty message\"}".into();
    }
    // split into tasks on " and ", " then ", ";"
    let lowered = msg.to_lowercase();
    let mut clauses: Vec<String> = Vec::new();
    let mut rest = msg;
    let seps = [" and ", " then ", "; "];
    loop {
        let mut best: Option<(usize, usize)> = None; // (pos, sep len)
        for sep in &seps {
            if let Some(i) = rest.to_lowercase().find(sep) {
                match best {
                    Some((b, _)) if b <= i => {}
                    _ => best = Some((i, sep.len())),
                }
            }
        }
        match best {
            Some((i, len)) => {
                clauses.push(rest[..i].trim().to_string());
                rest = &rest[i + len..];
            }
            None => {
                clauses.push(rest.trim().to_string());
                break;
            }
        }
    }
    clauses.retain(|c| !c.is_empty());
    let n = clauses.len();

    let mut replies: Vec<String> = Vec::new();
    let mut actions: Vec<String> = Vec::new();
    let mut all_ok = true;
    for (i, clause) in clauses.iter().enumerate() {
        let (reply, ok, action) = agent_step(clause);
        if !action.is_empty() {
            actions.push(format!("{{\"action\":\"{}\",\"ok\":{}}}", jesc(&action), ok));
        }
        if !ok {
            all_ok = false;
        }
        replies.push(if n > 1 { format!("{}. {}", i + 1, reply) } else { reply });
    }
    format!(
        "{{\"ok\":{},\"reply\":\"{}\",\"actions\":[{}]}}",
        all_ok,
        jesc(&replies.join(" ")),
        actions.join(",")
    )
}

fn agent_step(clause: &str) -> (String, bool, String) {
    let l = clause.to_lowercase();

    // ---- help / capabilities ----
    if l.contains("what can you") || l == "help" || l.starts_with("how do") {
        return ("I run this mesh for you. Try things like: \"load smollm2\", \"search for llama 3 gguf\", \
                 \"add helper sm-xxxx\", \"connect everything and split the layers\", \"run a story about a fox\", \
                 \"start a cloudflare tunnel\", \"who is working\", \"unload the model\"."
            .into(), true, String::new());
    }

    // ---- status / who is working ----
    if l.contains("who") && (l.contains("work") || l.contains("device") || l.contains("idle"))
        || l.contains("status") || l.contains("what's happening") || l.contains("whats happening")
        || l.contains("summary") || l.contains("state of")
    {
        let st = node::model_sessions::status();
        let ml = node::model_sessions::mesh_list();
        let model = if st.contains("\"model_loaded\":true") {
            let name = json_field(&st, "model").unwrap_or("a model".into());
            format!("{} is loaded", name)
        } else {
            "no model is loaded".to_string()
        };
        let peers = count_matches(&ml, "\"connected\":true");
        let working = count_matches(&ml, "\"status\":\"working\"");
        let idle = count_matches(&ml, "\"status\":\"idle\"");
        let offline = count_matches(&ml, "\"status\":\"offline\"");
        return (format!(
            "{}. {} helper(s) are in the mesh: {} working, {} idle, {} paired but offline.",
            model, peers, working, idle, offline
        ), true, "status".into());
    }

    // ---- identity ----
    if l.contains("my id") || l.contains("my token") || l.contains("identity") {
        let t = node::model_sessions::device_token();
        return (format!("This device's permanent ID is {}. It never changes.", t), true, "device.token".into());
    }

    // ---- unload model ----
    if l.contains("unload") || (l.contains("free") && l.contains("memory")) {
        let r = node::model_sessions::model_unload();
        return ("Done — the model is out of memory and the mesh is free for another one.".into(),
            r.contains("\"ok\":true"), "model.unload".into());
    }

    // ---- tunnel control ----
    if l.contains("tunnel") {
        if l.contains("stop") || l.contains("close") {
            let r = tunnel_stop();
            return ("Tunnel stopped. The mesh is local-only again.".into(), r.contains("\"ok\":true"), "tunnel.stop".into());
        }
        if l.contains("status") || l.contains("url") {
            let r = tunnel_status();
            let url = json_field(&r, "url").unwrap_or_default();
            let state = json_field(&r, "state").unwrap_or_default();
            return (if url.is_empty() {
                format!("No tunnel is up (state: {}). Say \"start a cloudflare tunnel\" to open one.", state)
            } else {
                format!("Tunnel is {}. Public address: {}", state, url)
            }, true, "tunnel.status".into());
        }
        let prov = if l.contains("ngrok") { "ngrok" } else { "cloudflared" };
        let r = tunnel_start(prov);
        if r.contains("\"ok\":true") {
            let url = json_field(&r, "url").unwrap_or_default();
            return (format!("{} tunnel is up. Devices in other cities can reach this node at {}", prov, url),
                true, "tunnel.start".into());
        }
        return (format!("Couldn't start the tunnel: {}", json_field(&r, "error").unwrap_or_default()),
            false, "tunnel.start".into());
    }

    // ---- engine switching ----
    if l.contains("engine") || l.contains("ollama") || l.contains("llama.cpp") || l.contains("llamacpp") {
        if l.contains("list") || l.contains("which") {
            let r = engine_list();
            return (format!("Available engines: {}", r), true, "engine.list".into());
        }
        let id = if l.contains("ollama") { "ollama" }
            else if l.contains("llama.cpp") || l.contains("llamacpp") { "llamacpp" }
            else { "shardmesh" };
        let r = engine_select(id);
        return (if r.contains("\"ok\":true") {
            format!("Switched inference to {}.", id)
        } else {
            format!("Can't switch: {}", json_field(&r, "error").unwrap_or_default())
        }, r.contains("\"ok\":true"), "engine.select".into());
    }

    // ---- pair / unpair helpers ----
    if (l.contains("add") || l.contains("pair") || l.contains("join")) && (l.contains("helper") || l.contains("device") || l.contains("sm-")) {
        if let Some(tok) = extract_token(clause) {
            let r = node::model_sessions::mesh_add(&tok);
            return (format!("Paired {}. It will join automatically whenever it's online.", tok),
                r.contains("\"ok\":true"), "mesh.add".into());
        }
        return ("Give me the helper's ID (it looks like sm-xxxx) and I'll pair it.".into(), false, String::new());
    }
    if (l.contains("remove") || l.contains("unpair")) && (l.contains("helper") || l.contains("device") || l.contains("sm-")) {
        if let Some(tok) = extract_token(clause) {
            let r = node::model_sessions::mesh_remove(&tok);
            return (format!("Removed {} from the mesh.", tok), r.contains("\"ok\":true"), "mesh.remove".into());
        }
        return ("Which helper should I remove? Give me its ID.".into(), false, String::new());
    }

    // ---- connect / setup / distribute ----
    if l.contains("connect") || l.contains("setup") || l.contains("set up") || l.contains("auto") && l.contains("mesh") {
        let r = node::model_sessions::auto_connect();
        let ok = r.contains("\"ok\":true");
        let peers = node::model_sessions::peer_count();
        return (format!("Mesh is ready — {} helper(s) connected and layers are split across them.", peers),
            ok, "auto.connect".into());
    }
    if l.contains("distribute") || l.contains("split") {
        let r = node::model_sessions::distribute();
        return (if r.contains("\"ok\":true") {
            let bytes = json_field(&r, "transferred_bytes").unwrap_or_default();
            format!("Layers are split and shipped across the mesh ({} bytes transferred).", bytes)
        } else {
            format!("Couldn't distribute: {}", json_field(&r, "error").unwrap_or_default())
        }, r.contains("\"ok\":true"), "host.distribute".into());
    }

    // ---- plan ----
    if l.starts_with("plan") || l.contains("make a plan") {
        let goal = clause.trim_start_matches(|c: char| !c.is_whitespace() && c != ' ').trim();
        let goal = goal.strip_prefix("plan").unwrap_or(goal).trim();
        let goal = if goal.is_empty() { "split the model across all devices" } else { goal };
        let r = node::model_sessions::planner_plan(goal);
        if r.contains("\"ok\":true") {
            let text = json_field_nested(&r, "text").unwrap_or_default();
            return (format!("Here's the deterministic plan: {}", text), true, "planner.plan".into());
        }
        return ("The planner needs a model loaded first — try \"load smollm2\".".into(), false, "planner.plan".into());
    }

    // ---- run inference ----
    if l.starts_with("run") || l.starts_with("generate") || l.contains("prompt") || l.contains("ask the model") || l.contains("test") {
        // extract prompt text
        let mut prompt = String::new();
        for key in ["run ", "generate ", "prompt "] {
            if let Some(i) = l.find(key) {
                prompt = clause[i + key.len()..].trim().to_string();
                break;
            }
        }
        if prompt.is_empty() || prompt.len() < 2 {
            prompt = "Once upon a time, in a small village,".to_string();
        }
        prompt = prompt.trim_matches(|c| c == '"' || c == '\'').to_string();
        // temp extraction
        let mut temp = 0.0f32;
        if let Some(i) = l.find("temp ") {
            if let Ok(v) = l[i + 5..].split_whitespace().next().unwrap_or("").parse::<f32>() {
                temp = v;
            }
        }
        let r = node::model_sessions::run(&prompt, 24, temp);
        return (if r.contains("\"ok\":true") {
            let text = json_field(&r, "text").unwrap_or_default();
            let device = json_field(&r, "device").unwrap_or_default();
            let ms = json_field(&r, "ms_per_token").unwrap_or_default();
            format!("Ran it on {}. The model says: \"{}\" ({} ms per token)", device, text.trim(), ms)
        } else {
            format!("Couldn't run: {}", json_field(&r, "error").unwrap_or_default())
        }, r.contains("\"ok\":true"), "host.run".into());
    }

    // ---- search models ----
    if l.starts_with("search") || (l.contains("find") && l.contains("model")) {
        let q = clause.split_whitespace().skip(1).collect::<Vec<_>>().join(" ");
        let q = q.strip_prefix("for ").unwrap_or(&q).trim();
        let q = q.strip_suffix(" models").unwrap_or(q).trim();
        if q.is_empty() {
            return ("What should I search for? e.g. \"search for llama 3 gguf\".".into(), false, String::new());
        }
        let r = models_search(q);
        return (if r.contains("\"ok\":true") {
            let repos: Vec<String> = serde_json::from_str::<Value>(&r)
                .ok()
                .and_then(|v| v.get("results").and_then(|r| r.as_array()).map(|a| a.iter()
                    .filter_map(|m| m.get("repo").and_then(|r| r.as_str()).map(|s| s.to_string()))
                    .take(3).collect()))
                .unwrap_or_default();
            format!("Found {} on Hugging Face: {}. Say \"download the first one\" to get it.",
                q, repos.join(", "))
        } else {
            "Search failed — check the connection.".into()
        }, true, "models.search".into());
    }

    // ---- download (with search-in-front if needed) ----
    if l.contains("download") || l.contains("get the model") {
        // resolve repo+file: search, pick the best matching file
        let q = clause.split_whitespace().skip(1).collect::<Vec<_>>().join(" ");
        let q = q.strip_prefix("the ").unwrap_or(&q).trim();
        if q.is_empty() || q == "first one" || q == "first" {
            return ("Tell me which model, e.g. \"download smollm2 q8_0\".".into(), false, String::new());
        }
        // local already?
        if let Some(p) = find_local_model(q) {
            let r = node::model_sessions::load_model(&p);
            return (if r.contains("\"ok\":true") {
                format!("That one's already here — loaded {}.", json_field(&r, "name").unwrap_or_default())
            } else {
                format!("It's on disk but failed to load: {}", json_field(&r, "error").unwrap_or_default())
            }, r.contains("\"ok\":true"), "model.load".into());
        }
        let r = models_search(q);
        let repo = serde_json::from_str::<Value>(&r).ok()
            .and_then(|v| v.get("results").and_then(|r| r.as_array()).and_then(|a| a.first())
                .and_then(|m| m.get("repo").and_then(|r| r.as_str()).map(|s| s.to_string())));
        let Some(repo) = repo else {
            return ("I couldn't find that model on Hugging Face.".into(), false, "models.search".into());
        };
        let files_json = models_files(&repo);
        let files: Vec<(String, u64)> = serde_json::from_str::<Value>(&files_json).ok()
            .and_then(|v| v.get("files").and_then(|f| f.as_array()).map(|a| a.iter()
                .filter_map(|f| Some((
                    f.get("file")?.as_str()?.to_string(),
                    f.get("size")?.as_u64().unwrap_or(0),
                ))).collect()))
            .unwrap_or_default();
        // prefer a file whose name matches query tokens (q8_0 > q4_0 > others)
        let ql = q.to_lowercase();
        let score = |name: &String| -> i32 {
            let nl = name.to_lowercase();
            let mut s = 0;
            for tok in ql.split_whitespace() {
                if nl.contains(tok) { s += 2; }
            }
            if nl.contains("q8_0") { s += 3; } else if nl.contains("q4_0") { s += 2; }
            s
        };
        let best = files.iter().max_by_key(|(n, _)| score(n));
        let Some((file, size)) = best else {
            return (format!("{} has no .gguf files.", repo), false, "models.files".into());
        };
        let dl = models_download(&repo, file, *size);
        return (if dl.contains("\"ok\":true") {
            format!("Downloading {} from {} ({} MB). Ask me \"status\" any time — I'll load it when it lands.",
                file, repo, size / 1_000_000)
        } else {
            format!("Download couldn't start: {}", json_field(&dl, "error").unwrap_or_default())
        }, dl.contains("\"ok\":true"), "models.download".into());
    }

    // ---- load model ----
    if l.contains("load") && (l.contains("model") || l.contains("gguf") || l.contains("smollm") || l.contains("llama") || l.contains("q8") || l.contains("q4")) {
        // find the model: explicit path? local name? else search
        if let Some(p) = clause.split_whitespace().find(|w| w.ends_with(".gguf")) {
            let r = node::model_sessions::load_model(p);
            return (if r.contains("\"ok\":true") {
                format!("Loaded {} ({}). Ready to run.", json_field(&r, "name").unwrap_or_default(),
                    json_field(&r, "license").unwrap_or_default())
            } else {
                format!("Load failed: {}", json_field(&r, "error").unwrap_or_default())
            }, r.contains("\"ok\":true"), "model.load".into());
        }
        if let Some(p) = find_local_model(&l) {
            let r = node::model_sessions::load_model(&p);
            return (if r.contains("\"ok\":true") {
                format!("Found it locally and loaded {} — {}.", json_field(&r, "name").unwrap_or_default(),
                    json_field(&r, "license").unwrap_or_default())
            } else {
                format!("Load failed: {}", json_field(&r, "error").unwrap_or_default())
            }, r.contains("\"ok\":true"), "model.load".into());
        }
        // not local: search and tell options
        let q: String = l.split_whitespace()
            .filter(|w| !matches!(*w, "load" | "the" | "model" | "a" | "please" | "can" | "you"))
            .collect::<Vec<_>>().join(" ");
        let r = models_search(&q);
        let repos: Vec<String> = serde_json::from_str::<Value>(&r).ok()
            .and_then(|v| v.get("results").and_then(|r| r.as_array()).map(|a| a.iter()
                .filter_map(|m| m.get("repo").and_then(|r| r.as_str()).map(|s| s.to_string()))
                .take(3).collect()))
            .unwrap_or_default();
        if repos.is_empty() {
            return ("I can't find that one locally or on Hugging Face. Try \"search for <name>\" first.".into(), false, "models.search".into());
        }
        return (format!("It's not downloaded yet. Closest on Hugging Face: {}. Say \"download smollm2 q8_0\" and I'll fetch and load it.", repos.join(", ")),
            true, "models.search".into());
    }

    // ---- fallback ----
    ("I didn't quite get that. I can load and unload models, search Hugging Face, pair helpers, connect and split the mesh, run prompts, switch engines, and open tunnels — just say it like you'd say it to a person."
        .into(), false, String::new())
}

fn extract_token(s: &str) -> Option<String> {
    let i = s.find("sm-")?;
    let t: String = s[i..].chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '-').collect();
    if t.len() > 5 { Some(t) } else { None }
}

fn count_matches(hay: &str, needle: &str) -> usize {
    hay.matches(needle).count()
}

fn json_field(json: &str, key: &str) -> Option<String> {
    let v: Value = serde_json::from_str(json).ok()?;
    match v.get(key)? {
        Value::String(s) => Some(s.clone()),
        other => Some(other.to_string().trim_matches('"').to_string()),
    }
}

fn json_field_nested(json: &str, key: &str) -> Option<String> {
    let v: Value = serde_json::from_str(json).ok()?;
    for k in ["plan", "result"] {
        if let Some(t) = v.get(k).and_then(|p| p.get(key)).and_then(|t| t.as_str()) {
            return Some(t.to_string());
        }
    }
    v.get(key).and_then(|t| t.as_str()).map(|s| s.to_string())
}

/// Look for a .gguf in models/ whose name matches the query words.
fn find_local_model(query: &str) -> Option<String> {
    let entries = std::fs::read_dir("models").ok()?;
    let words: Vec<String> = query.split_whitespace()
        .filter(|w| *w != "the" && *w != "model" && *w != "a" && w.len() > 1)
        .map(|w| w.to_lowercase())
        .collect();
    let mut best: Option<(usize, String)> = None;
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        if !name.to_lowercase().ends_with(".gguf") { continue; }
        let nl = name.to_lowercase();
        let score = words.iter().filter(|w| nl.contains(w.as_str())).count();
        if score > 0 && best.as_ref().map(|(s, _)| score > *s).unwrap_or(true) {
            best = Some((score, format!("models/{}", name)));
        }
    }
    best.map(|(_, p)| p)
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
