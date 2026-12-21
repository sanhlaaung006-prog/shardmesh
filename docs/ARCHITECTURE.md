# ShardMesh — Architecture

**Project:** Distributed Mobile AI Inference (research software)
**Stack:** Android · Rust · TypeScript · $0 budget · phone-only setup

## 1. Workload model — how inference is split

Research workload: a **decoder-only transformer** (GPT-style, ~1–10M params —
TinyStories-class). Real pretrained weights, small enough for phones, large
enough that sharding is meaningful.

**Splitting strategy: layer-wise pipeline parallelism ("shards").**

- The model is N transformer blocks. The host partitions them into K
  contiguous shards (e.g. 8 layers over 3 phones → 3+3+2).
- Volunteer *i* executes shard *i*: it holds only its shard's weights
  (memory-bounded per phone) and runs `activations → activations`.
- Hidden states flow phone → phone; the host injects the embedding at the
  head and collects logits at the tail. Synchronous, per-sample — latency is
  explicitly acceptable.

Rejected alternatives:

| Strategy | Why not |
|---|---|
| Data parallel (full model per phone) | Each phone needs the whole model — defeats "small pieces" and low-memory devices |
| Tensor parallel (split every matmul) | Comms per op on mobile links; no benefit at research scale |
| Token-level speculative schemes | Complexity without a speed requirement |

Pluggable engine trait: the tiny GPT is the v1 engine; candle / llama.cpp
backends can be added behind the same `Shard` interface later.

## 2. Roles & identity

- **Host mode** — orchestrates: imports the model file, partitions shards,
  distributes weights, addresses volunteers by their token, schedules
  inference, collects results. The host may also compute one shard (it is a
  phone too).
- **Volunteer mode** — offers compute. On first activation the device
  generates a **UUID device token** that is the permanent identity:
  - stored in app-private persistent storage (SharedPreferences, Android
    Auto Backup enabled) → **survives reboots, never resets**;
  - additionally exportable/importable as a QR code so even a reinstall can
    restore the same token (true permanence).

Protocol handshake is token-based (`HELLO {device_token, role, capabilities}`),
where capabilities = memory class, ABI, and a calibrated throughput hint.

## 3. Networking — the evaluated question

Two independent requirements: **offline LAN operation** and **cross-network
operation**. We model both behind one `Link` abstraction with two
implementations; modes select which link is active.

### Offline mode (student / village / jungle)

Host runs a Wi-Fi hotspot; volunteers join it. One L2 network, **no NAT, no
internet**.

- Transport: TCP on a fixed port, length-prefixed frames.
- Discovery: mDNS (Android NSD) + **QR-code pairing fallback** containing
  host IP, port, and the session key (works even if mDNS is filtered).

### Online mode (cross-city experiments) — P2P vs tunnel

| Criterion | P2P mesh + NAT traversal (ICE/STUN) | Private tunnel/relay (Cloudflare-style) |
|---|---|---|
| Mobile carrier NAT (CGNAT, symmetric) | Hole punching frequently **fails**; still needs TURN relay → two stacks to build | Outbound-only TLS from both sides — works through any NAT |
| $0 constraint | Free STUN exists; free public TURN is scarce and rate-limited | Cloudflare Workers free tier = rendezvous + relay ($0, no card) |
| Phone-only setup | Config-heavy across carriers | One-time account + worker deploy, done from a phone browser |
| Implementation cost on Android | Full ICE in Rust (str0m/webrtc-rs), slow to debug remotely | A ~80-line TypeScript worker + a WSS client |
| Latency/throughput | Best case direct | One extra hop — acceptable ("speed is not a strict requirement") |
| Privacy | Direct | Relay sees only **ciphertext** — session keys come from QR pairing; relay routes opaque frames by device token |
| Offline capability | Unaffected (separate `LocalLink`) | Unaffected (separate `LocalLink`) |

**Decision: hybrid, tunnel-first.**

1. `LocalLink` — TCP over hotspot/LAN (offline mode; also works on any LAN).
2. `RemoteLink` — both sides dial **outbound** to a tiny relay
   (`worker/relay.ts`, Cloudflare Workers, free tier) that performs
   rendezvous (presence map: device token → socket) and relays
   end-to-end-encrypted frames. This is the "private tunnel" option, chosen
   for reliability under mobile NAT at $0.
3. Opportunistic direct P2P (STUN-assisted) is a **future upgrade** behind
   the same `Link` trait — the decision is not a dead end.

**Wi-Fi-only guardrail (online mode):** enforced natively via
`ConnectivityManager` — the `RemoteLink` refuses to start (and halts if the
network changes) unless the active network is Wi-Fi. Hard block, surfaced in
the UI, per the spec.

## 4. Inference protocol (frames over any Link)

All frames: `u32 length || postcard-encoded Message`. E2E layer wraps payload
bytes in session-key ciphertext on `RemoteLink`.

- `HELLO {device_token, role, caps}` → `HELLO_ACK {session_id, shard_map}`
- `MODEL_META {name, sha256, config}` / `WEIGHT_CHUNK {index, bytes}` —
  host → volunteers (offline distribution of shards)
- `INFER_REQ {sample_id, shard_id, seq_len, activations[f32]}` →
  `INFER_RESP {sample_id, shard_id, activations | logits}`
- `STATS`, `ERROR`, `BYE`

## 5. Language map (Android · Rust · TypeScript)

| Language | Job |
|---|---|
| **Rust** | Engine (transformer shard execution), protocol codec, `Link` transports (TCP + WSS), host/volunteer state machines — compiled to Android aarch64 via NDK |
| **TypeScript** | WebView UI (host console + volunteer dashboard), shared protocol type definitions, **and the Cloudflare relay worker** |
| **Android** | App shell, JNI bridge, hotspot/Wi-Fi state (guardrail), persistent token storage, QR pairing |

## 6. Constraint compliance

- **$0** — no paid servers/APIs; the relay runs on a free Workers tier; all
  inference is on-device; model weights arrive from the host, not a CDN.
- **No PC** — every component installs and runs from phones: APK from the
  release page, model file imported on the host phone, pairing by QR.
- **Offline-first** — Online Mode is optional; the student use case never
  touches the internet.
