# ShardMesh notebook

## 2026-12-21 project start — architecture + core (v0.1)
- Spec received: distributed mobile AI inference (Android/Rust/TS), Host/Volunteer roles with permanent device tokens, offline hotspot mode + online mode with strict Wi-Fi-only guardrail, $0 budget, phone-only setup.
- Architecture decision (docs/ARCHITECTURE.md): layer-wise pipeline parallelism (contiguous layer shards; activations flow phone→phone). Networking = hybrid `Link` abstraction: LocalLink (TCP over hotspot/LAN, offline) + RemoteLink (WSS via Cloudflare Workers relay, free tier; both sides dial out → carrier NAT irrelevant; E2E ciphertext, relay routes by device token). P2P/ICE rejected as primary: mobile CGNAT hole punching fails often and still needs TURN; kept as future upgrade behind the same trait.
- Built & tested: rust workspace (engine/protocol/node). Engine = tiny GPT (config-driven, seeded deterministic weights, f32), `split(parts)` contiguous shards, embed/head ride first/last shard. Protocol = postcard + u32 frames. Node = Link trait, LocalLink TCP, ChannelLink, file-backed permanent token.
- Proof result: `distributed_pipeline_over_tcp_matches_single_device` — host + volunteer over real TCP, 4 layers split 2+2, logits BITWISE IDENTICAL to single-device forward. 7/7 tests green. TS: protocol types + CF relay worker (wss rendezvous/relay, presence map).
- Bugs fixed along the way: gelu ref-mult typo; debug overflow in token rng (wrapping_mul); test applied LM head from wrong shard (head rides with last shard per design).
- Next: Android shell (UI host/volunteer, ConnectivityManager Wi-Fi guardrail, QR pairing + token export, JNI bridge), RemoteLink WSS client + E2E keys, real pretrained weights import, APK build via the phone-deployment pipeline.
