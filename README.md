# ShardMesh — Distributed Mobile AI Inference (research)

Split AI inference into small pieces and run them across multiple Android
phones. **Android · Rust · TypeScript · $0 budget · phone-only setup.**
Slower execution is acceptable — this is a research project about *distributing*
inference, not accelerating it.

- **Host Mode** — orchestrating phone: imports the model, partitions shards,
  distributes work to volunteers by their tokens, collects results.
- **Volunteer Mode** — offers compute. A **permanent device token** is
  generated once and never resets (survives reboots; exportable as QR).
- **Offline Mode** — no internet: phones on one Wi-Fi hotspot, direct TCP.
  Built for village/jungle student use cases.
- **Online Mode** — cross-network experiments over a free relay tunnel;
  **hard Wi-Fi-only guardrail** (cellular is refused).

Full design, including the P2P-mesh-vs-tunnel evaluation: 
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Android APK (v0.5)

**[apk/ShardMesh-v0.5-arm64.apk](apk/ShardMesh-v0.5-arm64.apk)** — arm64-v8a · Android 7.0+ · `io.shardmesh` v0.5 (versionCode 5).
The Material You UI (`@material/web` + Material Color Utilities + Material
Symbols + Roboto Flex, all bundled offline) runs in a WebView over the **Rust
engine + session layer compiled for Android** (`libshardmesh.so`: engine,
protocol, node sessions, JNI bridge). Native Wi-Fi guardrail
(ConnectivityManager), permanent device token, and the real host/volunteer
TCP session functions live on the Java/Rust side. Rebuild with
`bash scripts/build-android-apk.sh` (toolchain self-fetches; see
`scripts/fetch-android-toolchain.sh`). **Signing state: self-signed, sideload
only** — `CN=ShardMesh Mobile` via `apk/shardmesh-sideload.keystore`; not
store-signed.

## Status (v0.1 — core proven)

- [x] Rust engine: shardable GPT-style transformer; `split()` into contiguous
      layer shards; deterministic seeded weights
- [x] Wire protocol (postcard frames) + TCP framing
- [x] **Distributed pipeline proven**: host + volunteer over real TCP, 2+2
      layers, output **bitwise identical** to single-device forward
- [x] Permanent device token (persistent store, survives restarts)
- [x] TypeScript: shared protocol types + Cloudflare relay worker
      (`worker/relay.ts`, ~80 lines, free tier)
- [x] Android shell v0.1 — WebView UI + Rust engine on-device (JNI),
      native Wi-Fi guardrail, permanent token; signed APK in `apk/`
- [x] **Material You UI (v0.5)**: real Google source — `@material/web` 2.5.0
      components + Material Color Utilities dynamic color + official Material
      Symbols + Roboto Flex, all vendored offline (`web/ui/vendor/`,
      `web/ui/fonts/`). Demo bloat removed; real QR (qrcode-generator).
- [x] **Session layer (v0.5)**: host hub + volunteer workers over TCP frames
      (`rust/crates/node/src/sessions.rs`) — Hello/HelloAck shard assignment,
      WeightChunk distribution, InferReq/InferResp pipeline relay; JNI exports
      + WebView bridge wiring. New proof: `host_session_pipeline_over_tcp_
      matches_single_device` (host + 2 volunteers, bitwise identical). 8/8 tests.
- [x] **APK v0.5 shipped** (`apk/ShardMesh-v0.5-arm64.apk`, self-signed
      sideload): Material You UI assets + session backend on-device.
- [ ] RemoteLink (WSS client + E2E session keys from QR pairing)
- [ ] Real pretrained weights import (TinyStories-class) + shard distribution

## Layout

```
rust/crates/engine    shardable transformer (pure Rust, serde only)
rust/crates/protocol  wire messages + framing
rust/crates/node      links (TCP today, tunnel next), tokens, roles
web/protocol.ts       TS mirror of the protocol + UI shared types
worker/relay.ts       Cloudflare Worker: rendezvous + opaque relay
docs/ARCHITECTURE.md  design + networking evaluation
```

## Build & test (Rust core)

```bash
cd rust && cargo test
```

7 tests: engine shard-equality (2), protocol roundtrip (2), token permanence
(1), **distributed TCP pipeline equality** (1), framing (1).

## Constraints (strict)

- **$0** — no paid servers/APIs/infrastructure. Relay = Cloudflare Workers
  free tier; all inference on-device; model weights travel host → volunteers.
- **No PC** — install and operate from phones only.
- **Authorized/research use** — the system runs on devices you own.

MIT.
