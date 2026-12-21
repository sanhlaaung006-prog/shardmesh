//! shardmesh-server — the ShardMesh node. Serves the Material You UI and a
//! real JSON API over the GGUF engine + session layer. Every endpoint does
//! real work: load open-weight GGUF models, split their layers across
//! connected devices over TCP, run real inference.
//!
//! Usage:
//!   shardmesh-server [--port 8877] [--ui DIR] [--model FILE.gguf]
//!                    [--volunteer HOST:PORT]

use std::fs;
use std::io::Read;
use std::net::UdpSocket;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

fn main() {
    let mut port: u16 = 8877;
    let mut ui_dir = PathBuf::from("web/ui");
    let mut model: Option<String> = None;
    let mut volunteer: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--port" => port = args.next().and_then(|v| v.parse().ok()).unwrap_or(8877),
            "--ui" => ui_dir = PathBuf::from(args.next().unwrap_or("web/ui".into())),
            "--model" => model = args.next(),
            "--volunteer" => volunteer = args.next(),
            "--token-file" => {
                if let Some(f) = args.next() {
                    node::model_sessions::set_token_file(&f);
                }
            }
            "--help" => {
                eprintln!("shardmesh-server [--port N] [--ui DIR] [--model F.gguf] [--volunteer HOST:PORT] [--token-file F]");
                return;
            }
            other => eprintln!("unknown arg {other}"),
        }
    }
    if let Some(m) = &model {
        let r = node::model_sessions::load_model(m);
        eprintln!("model.load -> {r}");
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
        "device.token" => {
            let t = node::token::load_or_create(Path::new("shardmesh-device.token"));
            json!({"ok": true, "value": t}).to_string()
        }
        "engine.version" => json!({"ok": true, "value": "shardmesh 0.6.0 (gguf/llama inference engine)"}).to_string(),
        "model.load" => {
            let path = a("path").as_str().unwrap_or("").to_string();
            node::model_sessions::load_model(&path)
        }
        "node.status" | "model.info" => node::model_sessions::status(),
        "host.start" => {
            let port = a("port").as_u64().unwrap_or(7780) as u16;
            node::model_sessions::host_start(port)
        }
        "host.distribute" => node::model_sessions::distribute(),
        "host.run" => {
            let prompt = a("prompt").as_str().unwrap_or("").to_string();
            let max_new = a("max_new_tokens").as_u64().unwrap_or(24) as usize;
            let temperature = a("temperature").as_f64().unwrap_or(0.0) as f32;
            node::model_sessions::run(&prompt, max_new, temperature)
        }
        "volunteer.start" => {
            let addr = a("addr").as_str().unwrap_or("").to_string();
            node::model_sessions::volunteer_start(&addr)
        }
        "net.status" => net_status(),
        "engine.demoInfer" => json!({"ok": false, "error": "removed: use model.load + host.run with a real GGUF model"}).to_string(),
        other => format!("{{\"ok\":false,\"error\":\"unknown method: {other}\"}}"),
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
