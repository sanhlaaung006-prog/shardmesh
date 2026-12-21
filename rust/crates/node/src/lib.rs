//! ShardMesh node — role logic and transport links.
//!
//! `LocalLink` is the offline path (TCP over a hotspot/LAN). `RemoteLink`
//! (WSS through the relay worker) comes later behind the same `Link` trait.

use std::io;
use std::net::{TcpListener, TcpStream};

pub mod model_sessions;
pub mod sessions;

pub mod token {
    use std::fs;
    use std::path::Path;

    /// A device's permanent identity token. Once created it is never
    /// regenerated — the store returns the same token forever (survives
    /// reboots because it is a plain persistent file; the Android shell
    /// stores it in app-persistent storage with Auto Backup + QR export).
    pub fn load_or_create(path: &Path) -> String {
        if let Ok(s) = fs::read_to_string(path) {
            let s = s.trim().to_string();
            if s.len() >= 16 {
                return s;
            }
        }
        let token = format!("sm-{}", uuid_like());
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(path, &token).expect("persist device token");
        token
    }

    /// Dependency-free 122-bit random-ish id (xorshift from time + addr).
    fn uuid_like() -> String {
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u64;
        let mut seed = t ^ (&t as *const u64 as u64).wrapping_mul(0x2545F4914F6CDD1D);
        let mut out = String::new();
        for i in 0..4 {
            let mut x = seed ^ 0x9E3779B97F4A7C15u64.wrapping_mul(i as u64 + 1);
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            seed = x.wrapping_mul(0x2545F4914F6CDD1D);
            out.push_str(&format!("{seed:016x}"));
        }
        out[..32].to_string()
    }
}

/// Transport abstraction — offline TCP today, encrypted tunnel later.
pub trait Link: Send {
    fn send(&mut self, frame: &[u8]) -> io::Result<()>;
    fn recv(&mut self) -> io::Result<Vec<u8>>;
}

/// Length-prefixed frames over TCP (LAN / hotspot).
pub struct LocalLink {
    stream: TcpStream,
}

impl LocalLink {
    pub fn connect(addr: &str) -> io::Result<Self> {
        Ok(LocalLink { stream: TcpStream::connect(addr)? })
    }
    pub fn from_stream(stream: TcpStream) -> Self {
        LocalLink { stream }
    }
}

impl Link for LocalLink {
    fn send(&mut self, frame: &[u8]) -> io::Result<()> {
        protocol::frame::write(&mut self.stream, frame)
    }
    fn recv(&mut self) -> io::Result<Vec<u8>> {
        protocol::frame::read(&mut self.stream)
    }
}

pub fn listen(addr: &str) -> io::Result<TcpListener> {
    TcpListener::bind(addr)
}

/// In-memory link pair for tests and single-process demos.
pub struct ChannelLink {
    tx: std::sync::mpsc::Sender<Vec<u8>>,
    rx: std::sync::mpsc::Receiver<Vec<u8>>,
}

impl ChannelLink {
    pub fn pair() -> (Self, Self) {
        let (t1, r1) = std::sync::mpsc::channel();
        let (t2, r2) = std::sync::mpsc::channel();
        (
            ChannelLink { tx: t1, rx: r2 },
            ChannelLink { tx: t2, rx: r1 },
        )
    }
}

impl Link for ChannelLink {
    fn send(&mut self, frame: &[u8]) -> io::Result<()> {
        self.tx.send(frame.to_vec()).map_err(|_| io::ErrorKind::BrokenPipe.into())
    }
    fn recv(&mut self) -> io::Result<Vec<u8>> {
        self.rx.recv().map_err(|_| io::ErrorKind::BrokenPipe.into())
    }
}
