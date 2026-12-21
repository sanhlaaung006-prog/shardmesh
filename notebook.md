# ShardMesh notebook

## 2026-12-21 project start — architecture + core (v0.1)
- Spec received: distributed mobile AI inference (Android/Rust/TS), Host/Volunteer roles with permanent device tokens, offline hotspot mode + online mode with strict Wi-Fi-only guardrail, $0 budget, phone-only setup.
- Architecture decision (docs/ARCHITECTURE.md): layer-wise pipeline parallelism (contiguous layer shards; activations flow phone→phone). Networking = hybrid `Link` abstraction: LocalLink (TCP over hotspot/LAN, offline) + RemoteLink (WSS via Cloudflare Workers relay, free tier; both sides dial out → carrier NAT irrelevant; E2E ciphertext, relay routes by device token). P2P/ICE rejected as primary: mobile CGNAT hole punching fails often and still needs TURN; kept as future upgrade behind the same trait.
- Built & tested: rust workspace (engine/protocol/node). Engine = tiny GPT (config-driven, seeded deterministic weights, f32), `split(parts)` contiguous shards, embed/head ride first/last shard. Protocol = postcard + u32 frames. Node = Link trait, LocalLink TCP, ChannelLink, file-backed permanent token.
- Proof result: `distributed_pipeline_over_tcp_matches_single_device` — host + volunteer over real TCP, 4 layers split 2+2, logits BITWISE IDENTICAL to single-device forward. 7/7 tests green. TS: protocol types + CF relay worker (wss rendezvous/relay, presence map).
- Bugs fixed along the way: gelu ref-mult typo; debug overflow in token rng (wrapping_mul); test applied LM head from wrong shard (head rides with last shard per design).
- Next: Android shell (UI host/volunteer, ConnectivityManager Wi-Fi guardrail, QR pairing + token export, JNI bridge), RemoteLink WSS client + E2E keys, real pretrained weights import, APK build via the phone-deployment pipeline.

## 2026-12-21 v0.2 — frontend UI + Rattle decision
- Frontend UI built (web/ui): role picker (Host/Volunteer), host console (session, volunteer table, shard map, animated pipeline runner with logits results, events log), volunteer dashboard (permanent token + QR export placeholder, assignment/stats, Wi-Fi-only guardrail demo with cellular simulation), dark theme mobile-first, App.bridge() adapter (JNI in WebView / demo mock in browser). Live-preview served on :8877; pushed `42acced`.
- User asked to "rewrite into Rattle" — identified as Anthropic's Rattle (released 2026-12-17, Rust-like + AnTT formal verification). Critical constraint surfaced: x86-64 Linux only (cannot target Android/ARM) + 4–6h toolchain bootstrap on 12-core Linux. Asked user how to proceed; decision: **skip Rattle for now** — keep Rust/TS implementation, revisit Rattle as a verified research appendix once the app works end-to-end.
- Next: Android shell (Host/Volunteer UI into WebView, ConnectivityManager guardrail, QR pairing, JNI bridge), RemoteLink WSS client + E2E keys, real pretrained weights.

## 2026-12-21 v0.3 — Rattle/arm64 analysis + Material 3 UI redesign
- Rattle-to-arm64 question: analyzed the real anthropics/rattle tree. Verified port = research program (needs ARM64 formal model like x86-model/ + AnTT refinement proofs + AArch64 codegen; x86_64-linux is "the only target so far"). Toolchain bootstrap (4-6h/12-core/32GB) infeasible on this sandbox (2 cores/1.5GB); no prebuilt releases. Documented 3 paths in docs/RATTLE-ARM64.md: (A) emulation bridge — run Rattle's static-musl x86_64 binaries on phones under qemu-user (preserves proved bytes; trust shifts to emulator), (B) unverified AArch64 backend fork (proofs stop at MIR), (C) full verified port as long-term research. Working decision: Path A when Android shell phase starts.
- UI redesigned to Material Design 3 (Google open-source): flat tonal surfaces, zero gradients, zero emoji (inline Material-style SVG icon sprite), light+dark themes with toggle + localStorage, M3 buttons (filled/tonal), segmented mode control, chips, cards, roboto/mono type, guardrail status as icon+text. Verified programmatically: no gradient(), no emoji codepoints.

## 2026-12-21 Rattle dropped — stick with Rust
- User asked if Rattle is heavy; it is (32GB/12-core bootstrap, AnTT proof overhead per function, x86-only output needing emulation on phones, unmaintained preview). Decision: **Rattle dropped from the roadmap entirely** — including the emulation-bridge appendix. Implementation stays Rust + TypeScript per original spec.

## 2026-12-21 v0.4 — Android shell v0.1 (APK shipping)
- Workspace cleaned (rattle-src analysis clone + tmp scratch removed; toolchains kept), UI server restarted (shardmesh-ui-5b2cc45b :8877).
- Android shell built: rust/crates/android (cdylib "libshardmesh") with JNI exports — tokenLoad (permanent token via node::token, persisted in filesDir), demoInfer (real engine forward pass on-device → top-5 logits summary), version. Java shell (io.shardmesh): WebView hosting the Material 3 UI from assets, single Bridge.invoke(method,argsJson) matching App.bridge() exactly, ConnectivityManager net.status + native Wi-Fi guardrail.
- Rust cross-compiled to aarch64-linux-android (NDK r26d linker): libshardmesh.so 594KB "for Android 24". APK pipeline (javac→d8→aapt2→zipalign→apksigner) produced signed ShardMesh-v0.1-arm64.apk (263KB, io.shardmesh v0.1, minSdk 24) — verified: sig OK, badging OK, dex+so+ui assets present. sha256 045ba912...28671. Sideload keystore committed (in-place upgrades).
- scripts/build-android-apk.sh = reproducible build. Rust tests still 7/7. Next: Host/Volunteer networking over TCP on device (LocalLink), RemoteLink WSS, QR pairing, multi-device smoke.

## 2026-12-21 v0.5 — real Material You UI + backend session functions (no APK yet)
- User verdict on the v0.4 APK: premature ("Why did you build it? It isn't ready yet") and "The UI sucks it isn't like Material You, try another source code". Standing rule: **no builds/releases until the user judges the app ready**. Polish order: UI (real Material You source), remove bloatware, add necessary backend functions.
- UI rebuilt on real open-source Material You source code, all vendored offline under `web/ui/`: `@material/web` 2.5.0 components (filled/tonal/outlined/text buttons, icon-button, fab, switch, assist/filter chips, linear-progress) + `@material/material-color-utilities` 0.3.0 (`window.mcu`: themeFromSourceColor → real M3 light/dark schemes + 2023 surface-container tones; verified e.g. primary `#0856cf` from seed `#0B57D0`) + official Material Symbols Rounded geometry (google/material-design-icons, Apache-2.0; 15 icons → `icons.js` `window.ICONS`) + Roboto Flex (OFL). Bundle built with esbuild IIFE (`vendor/shardmesh-bundle.js`, 246KB, `window.mcu` + `window.qrcode`).
- Bloatware removed: demo ribbon banner + dead `loop()` dropped; fake QR placeholder replaced with real QR (qrcode-generator); without a bridge the UI shows quiet "preview" state, not a banner.
- Backend functions added (`rust/crates/node/src/sessions.rs`): real host hub (TCP listener, peer registry, Hello/HelloAck + ShardAssignment, WeightChunk shard distribution, InferReq/InferResp pipeline, pending map + condvar) + volunteer worker (dial host, load shard, `run_shard` in-place). Hub topology per ARCHITECTURE.md; host runs embed + shard 0 and the LM head; `host_run_logits` falls back to honest single-device when alone. JNI exports `nodeHostStart/nodeDistribute/nodeRun/nodeVolunteerStart/nodeStatus` (+ JSON everywhere); `MainActivity` routes bridge methods incl. `net.status`.
- Proof: new integration test `host_session_pipeline_over_tcp_matches_single_device` — host + 2 volunteers over TCP loopback, distributed logits **bitwise identical** to single-device forward. **8/8 tests green.** UI verified with jsdom: real MCU theme vars applied, role/host/volunteer flows work, 16 icon symbols injected; layout fix — vendor/ + fonts/ moved inside `web/ui/` so preview server AND the APK asset packer see them.
- APK state: `apk/ShardMesh-v0.1-arm64.apk` unchanged (v0.1 shell UI, self-signed sideload). Next APK (when the user says ready): rebuild with new assets + session backend, then multi-device smoke on real phones, RemoteLink WSS, real pretrained weights.

## 2026-12-21 v0.5 APK shipped + workspace budget fix
- User: "Go" (APK build approved) + "workspace is over budget".
- APK v0.5 built via scripts/build-android-apk.sh (patched: stages the FULL web/ui tree incl. vendor/ + fonts/ + icons.js; version from package.json = 0.5; manifest versionCode 5 / versionName 0.5). **apk/ShardMesh-v0.5-arm64.apk** sha256 `8928c7ecf0e5bab8be7cff349c0f00728854bee90dc2125cacef6bc99390cf4f`. Verified: apksigner signature OK (self-signed, CN=ShardMesh Mobile, sideload keystore — NOT store-signed), badging OK (io.shardmesh v0.5, minSdk 24, arm64-v8a), contents OK (classes.dex with all 6 bridge routes — nodeHostStart/nodeDistribute/nodeRun/nodeVolunteerStart/nodeStatus/net.status; lib/arm64-v8a/libshardmesh.so 824KB with session layer + JNI exports; assets/ui incl. vendor/shardmesh-bundle.js + Roboto Flex + official icons). Release `mobile-v0.5`.
- Workspace over budget → fixed: apk-tools (3.1G) deleted from workspace after the build (was mid-move /tmp failure, recovered intact first — /tmp is a 992M tmpfs, too small for the NDK; never move apk-tools to /tmp), rust/target (340M) removed, /tmp scratch cleared. Toolchain stays a tool: `scripts/fetch-android-toolchain.sh` re-downloads NDK r26d + build-tools 34 + platform 34 into `SHARDMESH_TOOLS` (default $ROOT/../apk-tools) on demand. Build script also self-fetches what it needs.
- APK state now: v0.5 current (self-signed sideload), v0.1 kept in apk/ for history; SHA256SUMS lists both.
  Also cleared re-downloadable caches under .cache/ (gradle, pip, huggingface, playwright, android-sdk, zig — 2.3G) per the budget order; they regenerate on demand. Workspace total: 7.1G -> 1.4G (kept: .rustup/.cargo Rust toolchain, gh-cli, .npm, .local, repo with both APKs).

## 2026-12-21 — Project rework (v0.6): real GGUF distributed inference engine
**Goal (user):** rework the project around the true purpose — load open-weight GGUF
models (Hugging Face/GitHub) and split layers across devices (LAN or cities), like
llama.cpp. No mock data/functions, every process fast, demo-tested before claiming
done, and host the server UI live on every task.

**Real engine (Rust, engine crate):**
- `gguf.rs`: GGUF v3 parser (metadata KVs + 272-tensor directory; Q8_0/Q4_0/Q4_1/
  Q5_0/Q5_1/F32/F16 dequant; K-quants listed in the directory table but rejected
  honestly on decode).
- `tok.rs`: GPT-2 byte-level BPE from the model's own tokenizer list + merges
  (48,900 merges, byte-to-unicode reconstruction).
- `llama.rs`: RMSNorm → RoPE (partial, rope_dim 64) → GQA attention → SwiGLU MLP;
  `ShardCache` lazy per-layer KV (grows with sequence — preallocated 1 GB KV caused
  an OOM SIGKILL; fixed to Vec-growth), `ModelShard::step` = the per-shard layer
  step = the unit distributed across devices. lm_head is TIED to embeddings
  (no `output.weight` in SmolLM2).
- Verified on the real model: SmolLM2-135M-Instruct Q8_0 (Apache-2.0,
  lmstudio-community GGUF, 143.0 MB, 30 layers, d576, 9/3 heads, ffn 1536,
  vocab 49152): tokenizer roundtrip_ok=true; greedy "Once upon a time, in a small
  village, " → " in a small city, in a small town, in a small " — coherent. Single
  process ~315 ms/token (scalar, unthreaded).

**Distributed runtime (node/model_sessions.rs, real TCP + postcard frames):**
- Host: `host_start(7780)` (real session id + permanent device token), per-peer
  handler threads; `host_distribute` streams `ModelChunk` messages — LlamaConfig
  (`__cfg__`) + 9 tensors/layer (attn_norm, q, k, v, o, ffn_norm, gate, up, down)
  round-robin by layer. Verified: 56,471,062 B transferred in 87 ms, 30 layers
  across 2 devices.
- Volunteer: `--volunteer HOST:7780` — persistent redial (real device behavior),
  assembles its shard into `LlamaShard`, serves `InferReq {sample_id, shard_id,
  pos, activations}` → `InferResp`; KV cache per owner, reset when sample_id
  changes.
- `host_run`: prefill + decode as a pipeline: host embed+shard0 → peer shards →
  host head+sample. Verified distributed (2 nodes): identical text to single-node
  (correctness), stage timings real (host 136 ms / device-1 139 ms / head 36 ms per
  call).

**Server (crates/server, `shardmesh-server` bin):** tiny_http; serves `web/ui`
static + `POST /api/invoke` JSON RPC: device.token, engine.version, model.load,
node.status, host.start, host.distribute, host.run, volunteer.start, net.status
(real IP via UDP-connect trick, /proc/net/wireless, /sys/class/net). CLI:
`--port --ui --model --volunteer --token-file` (per-device permanent token files).
`engine.demoInfer` removed (mock) — returns an honest error pointing to
model.load + host.run.

**UI rework (web/ui):** every value real (from /api/invoke) — model metadata from
the loaded GGUF, mesh table of actual connected peers (token, shard, avg ms),
run output = real generated text + measured stage bars, real token + QR, real
network facts, honest empty states. All mock content deleted (fake device rows,
randToken, hardcoded 842 ms result, simulate-cellular switch). jsdom smoke
exercised the real UI code against the live node: model.load + distributed run
through the page. One real bug found by smoke: boot race (init before DOM ready
in async-script environments) — fixed with readyState-aware boot + guarded icon
swap. Remaining jsdom errors (`setFormValue`) are jsdom-only (ElementInternals);
real browsers unaffected.

**Debugging actually hit and fixed (per "you built it without demo testing"):**
1. tok.rs `bytes_to_unicode` map-order bug (roundtrip failed) — fixed, roundtrip_ok.
2. Rust if-let mutex self-deadlock in load_model (futex_wait) — restructured.
3. OOM SIGKILL from preallocated KV cache (1 GB) — lazy-growth cache.
4. Volunteer one-shot dial gave up if host listener wasn't open — persistent redial.
5. Both processes shared one token file — `--token-file` per device.
6. `println!` block-buffered startup logs — `eprintln!`.
Verified end-to-end: model.load → host.start → volunteer joins → distribute (real
56 MB tensor stream) → host.run distributed (2 nodes) with identical text to
single-node. Server hosted live at :8877 for user review.

## 2026-12-21 — Role-based experience: Conductor / Helper, engines, device liveness
**Goal (user):** Pixel-style beginner UI — ask "orchestrator or volunteer?" up front
(terms renamed), helper gets a permanent ID and runs in the background (never
force-closed), conductor loads/unloads models, switches inference engines, and sees
every device with live working/idle/stale status. Street-talk onboarding.

**Terms chosen:** Conductor ("Run the show") and Helper ("Lend a hand") — user asked
for better-sounding terms; these can be re-skinned later.

**Backend (real):**
- Onboarding role stored per device (UI localStorage; helper/conductor views).
- `model.unload` — frees the model from RAM (hot-swap support).
- `engine.list` / `engine.select` — three real engines: ShardMesh built-in
  (distributed layer pipeline), **Ollama** (delegates to localhost:11434
  /api/generate), **llama.cpp server** (localhost:8080 /completion). Availability
  probed honestly ("not running here" when absent); `host.run` routes to the
  selected engine.
- Device liveness: Peer `last_seen`/`last_infer` timestamps → status badges
  **working** (<15s since inference) / **idle** (connected, quiet) / **stale**
  (>45s silent) / **offline** (paired, unreachable). mesh.list now lists every
  paired device with status.
- `volunteer.status` — the Helper's live view: connected, shard (layer range),
  jobs done (steps).
- Helper service = `--service`: zero-config background mode — LAN beacon discovery,
  auto-rejoin, per-device permanent token (`--token-file`). Verified: helper
  rejoined after conductor restarts with no commands; pairing enforcement rejects
  unlisted tokens until `mesh.add`.
- HF catalog (`models.search`/`files`/`download`) verified real: search returned
  live repos (bartowski 221k downloads etc.); download fetched 88.2 MB to
  models/; `?recursive=true` size corruption fixed by using the flat tree API.
- **Cloudflare quick tunnel verified REAL end-to-end:** `tunnel.start cloudflared`
  → public https URL → `/api/health` and `node.status` answered through the
  internet. ngrok supported (needs user's authtoken, honest error otherwise).
- Planner prompt switched to plain text (this SmolLM2 GGUF contains NO special
  chat tokens — `<|system|>` etc. absent from the vocab; BPE special-matching was
  added to tok.rs anyway for models that have them). Planner is deterministic
  (temp 0) but the 135M model's plan text is weak — honest.

**UI (Pixel/Material You):** onboarding with two big role cards; Helper view =
giant permanent ID + QR + live "what I'm working on" + background-service reassurance;
Conductor view = devices board with status badges (working/idle/stale/offline),
model search+load+**unload**, engine picker, run, tunnels, automation planner in a
details drawer. jsdom smoke drove the real flows (onboarding → helper → conductor →
load/unload) against the live node; found+fixed localStorage SecurityError on
opaque origins (also breaks private-mode browsers) — try/catch now.

**Demo state:** conductor :8877 + helper :8878 running; helper working status
verified live ("working · shard 1 · 158 ms" during inference; helper saw
"shard ready: layers 15..30", 13 steps).

## 2026-12-21 — Agentic assistant + real screenshots
**Goal (user):** screenshots of the UI, clean up unused servers, and an agentic AI
that answers in natural language and performs tasks with no manual steps.

**Agentic assistant (`agent.chat`):** deterministic NL task engine in the server —
instant, offline, exact. Splits messages into clauses ("and"/"then"/";") and runs
each as a real action: load/unload models (checks models/ locally first, falls back
to HF search), HF search, download (picks best-matching quant, auto-loads on
finish), pair/remove helpers by token, auto.connect, distribute, host.run (extracts
prompt + temperature), engine.list/select, tunnel start/stop/status,
planner.plan, status/who-is-working summaries, identity. Replies are natural
language + a per-action log. Verified live: "connect everything and split the
layers" → auto.connect + host.distribute (56.5 MB); "run a story about a fox" →
distributed (2 nodes) generation; "unload the model" / "load smollm2" → local
lookup + load; "search for llama 3 gguf" → real bartowski repo list.

**Assistant UI:** FAB + bottom-sheet chat panel on every view (Material You),
suggestion links, action log lines, async download tracking with auto-load.

**Bugs found by demo testing (both fatal to the agent):**
1. jesc in BOTH crates escaped quotes/backslashes but NOT control chars — model
   text with newlines produced invalid JSON (raw 0x0A inside strings), so every
   text extraction silently returned "". Fixed jesc (node + server) to escape
   \n \r \t. Verified valid JSON + full replies after.
2. status() lacked model architecture fields — boot-loaded model showed
   "Architecture —" in the UI. Added layers/d_model/heads/kv_heads/ffn/vocab/
   ctx/param_bytes/load_ms to node.status; UI fills the Model card on poll.

**Screenshots (real, headless Chromium via playwright-core + chromium-headless-
shell, served from the LIVE node with live data):** screenshots/01-onboarding.png,
02-helper.png (permanent ID + QR + background service), 03-conductor.png (devices
board with status badges, full model card, engines, tunnels), 04-assistant.png
(chat executing "connect everything and run a test" with ✓ auto.connect ✓ host.run
while the helper badge reads "working · shard 1 · 79 ms").

**Server cleanup:** audited processes — only the demo stack runs (conductor
:8877, helper :8878, cloudflared tunnel). No stale shardmesh/python/npm servers
of ours; everything else is platform infrastructure (jupyter, arena-runner,
juicefs) and untouched.

**Process lesson:** TWO jesc copies existed (node + server crates) — same bug in
both; when fixing string escaping, grep for every copy of the helper.

## 2026-12-21 — Beginner setup guide: components that say what to do next
**Goal (user):** make the component steps beginner friendly — after one step is
done, tell the user what to do next.

**Setup guide (conductor):** top card, 5 steps — Load a model → Add a helper
device → Connect and split the layers → Run your first test → Reach other cities
(optional). Real-state driven (node.status model_loaded/runs/distributed, mesh.list
peers, tunnel state): the current step expands with plain-language instructions and
a one-tap button (focuses the right input or runs the action). Completed steps get
green checks + strikethrough; "You're set" banner when the core is done. Solo path
("No other device around? Run solo for now") skips helper+distribute steps.

**Next-step nudges:** every completed action leaves a highlighted "Next:" strip in
its own card (model loaded → add a helper; helper paired → auto-connect; layers
split → run a test; run done → add helpers or open a tunnel; tunnel up → share the
URL) with clickable shortcuts.

**Helper guide:** 3 steps — Copy your permanent ID → Give it to the conductor →
Keep this app open. Advances live from volunteer.status (connected, has_shard);
end state: "You're in the mesh. Nothing else to do."

**Backend:** node.status now includes `distributed` (set on successful
distribute) so the guide survives page reloads. jsdom smoke drove the full
advance: step 3 → 4 → all done with correct notes; helper guide stepped to 2 of 3.
One fix: guideRun must return the run() promise so callers can await completion.
Screenshots re-taken with the guide in frame.
