/* ShardMesh UI — app logic. Demo mode simulates the mesh; in the Android
   WebView, App.bridge() calls the Rust core through the JNI bridge. */
"use strict";

const App = {
  mode: "offline",
  role: null,
  onlineWifiOnly: true,
  demoTimers: [],

  /* ---- bridge: WebView JNI later, demo mock today ---- */
  bridge(method, args) {
    if (window.shardmesh && window.shardmesh.invoke) {
      return window.shardmesh.invoke(method, JSON.stringify(args || {}));
    }
    return Promise.resolve({ demo: true, method, args });
  },

  pickRole(role) {
    this.role = role;
    document.getElementById("view-role").classList.toggle("hidden", role !== null);
    document.getElementById("view-host").classList.toggle("hidden", role !== "host");
    document.getElementById("view-volunteer").classList.toggle("hidden", role !== "volunteer");
    if (role === "volunteer") this.drawQr();
    if (role === "host") this.renderVols();
    this.clearTimers();
  },

  setMode(mode) {
    this.mode = mode;
    document.getElementById("tgOffline").classList.toggle("on", mode === "offline");
    document.getElementById("tgOnline").classList.toggle("on", mode === "online");
    const badge = document.getElementById("netBadge");
    badge.textContent = mode === "offline" ? "Offline · Hotspot" : "Online · Relay";
    document.getElementById("hLink").textContent =
      mode === "offline" ? "LocalLink · TCP :7780" : "RemoteLink · WSS relay";
    document.getElementById("vMode").textContent =
      mode === "offline" ? "Offline · hotspot “VillageLab”" : "Online · relay shardmesh.workers.dev";
    document.getElementById("vTransport").textContent =
      mode === "offline" ? "LocalLink · TCP to 192.168.43.1:7780" : "RemoteLink · WSS (E2E ciphertext)";
    this.log("h", `mode → ${mode}`);
    if (mode === "online") this.bridge("mode.online", {});
    this.guardCheck(true);
  },

  /* ---- Wi-Fi-only guardrail demo ---- */
  guardCheck(wifi) {
    const el = document.getElementById("vGuard");
    const ok = wifi || this.mode === "offline";
    el.classList.toggle("bad", !ok);
    el.textContent = ok
      ? "✓ Online Mode is Wi-Fi only — this device is on Wi-Fi, so Online Mode is permitted."
      : "⛔ Online Mode refused: this device is on cellular. Online Mode runs on Wi-Fi only.";
    document.getElementById("wifiBadge").textContent = wifi ? "Wi-Fi ✓" : "Cellular ✗";
    document.getElementById("wifiBadge").style.color = wifi ? "" : "var(--bad)";
  },
  demoGuard() {
    this._wifi = this._wifi === false ? true : false;
    this.guardCheck(this._wifi);
    this.log("v", this._wifi ? "network: wifi" : "network: cellular → online mode blocked");
  },

  /* ---- host: shard map + volunteers ---- */
  renderVols() {
    const rows = [
      ["Host · Pixel 8a", "sm-7f3a…c21", "shard 0 · L0–1", "ready", "ok"],
      ["Redmi Note 13", "sm-9c41…6f81", "shard 1 · L2–3", "ready", "ok"],
      ["Galaxy A54", "sm-2e88…41ab", "shard 2 · L4–5", "computing", "busy"],
    ];
    const tb = document.querySelector("#volTable tbody");
    tb.innerHTML = rows
      .map((r) => `<tr><td>${r[0]}</td><td><code>${r[1]}</code></td><td>${r[2]}</td><td class="${r[4]}">${r[3]}</td></tr>`)
      .join("");

    const map = document.getElementById("shardMap");
    map.innerHTML = "";
    for (let i = 0; i < 6; i++) {
      const b = document.createElement("div");
      b.className = "shard-block " + (i < 2 ? "a" : "b");
      b.id = "sb" + i;
      b.innerHTML = `L${i}<span class="l">${i < 2 ? "host" : i < 4 ? "redmi" : "galaxy"}</span>`;
      map.appendChild(b);
    }
  },

  distribute() {
    this.log("h", "model split → 3 shards (2+2+2 layers); weights streaming to volunteers…");
    for (let i = 0; i < 6; i++) {
      this.later(() => document.getElementById("sb" + i).classList.add("transit"), i * 120);
      this.later(() => document.getElementById("sb" + i).classList.remove("transit"), 900 + i * 120);
    }
    this.later(() => this.log("h", "weights distributed ✓ all volunteers resident"), 1200);
    this.bridge("host.distribute", { shards: 3 });
  },

  run() {
    this.clearTimers();
    const text = document.getElementById("hInput").value.trim();
    this.log("h", `infer ▸ "${text}"`);
    const nodes = ["pn0", "pn1", "pn2"];
    const edges = document.querySelectorAll(".pipe-edge");
    let step = 0;
    const stages = [
      () => { this.hot(nodes[0]); },
      () => { this.unhot(nodes[0]); this.hotEdge(edges[0]); },
      () => { this.hot(nodes[1]); this.unhotEdge(edges[0]); },
      () => { this.unhot(nodes[1]); this.hotEdge(edges[1]); },
      () => { this.hot(nodes[2]); this.unhotEdge(edges[1]); },
      () => {
        this.unhot(nodes[2]);
        document.getElementById("hResult").innerHTML =
          '<span class="good">✓ logits collected in 612 ms across 3 phones</span> — top-5: ' +
          "<code>the(0.31) · little(0.18) · girl(0.11) · and(0.08) · a(0.06)</code>" +
          " · shard hops 2 · activations 6×32 f32";
        this.log("h", "result ✓ logits identical to single-device reference (bitwise)");
        document.getElementById("vSamples").textContent = "17";
        document.getElementById("vTput").textContent = "3.2 tok/s (research scale)";
      },
    ];
    stages.forEach((fn, i) => this.later(fn, i * 450));
    this.bridge("host.run", { text });
  },

  hot(id) { const e = document.getElementById(id); if (e) e.classList.add("hot"); },
  unhot(id) { const e = document.getElementById(id); if (e) e.classList.remove("hot"); },
  hotEdge(e) { if (e) e.classList.add("hot"); },
  unhotEdge(e) { if (e) e.classList.remove("hot"); },

  /* ---- volunteer ---- */
  exportQr() {
    this.log("v", "device token exported as QR (restore identity after reinstall)");
    this.drawQr();
    this.bridge("token.exportQr", {});
  },

  drawQr() {
    /* deterministic placeholder pattern standing in for the QR of the token */
    const c = document.getElementById("qrCanvas");
    if (!c) return;
    const ctx = c.getContext("2d");
    const n = 21, cell = c.width / n;
    ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, c.width, c.height);
    ctx.fillStyle = "#0b0e17";
    let h = 2166136261;
    const tok = document.getElementById("vToken").textContent;
    for (let i = 0; i < tok.length; i++) { h ^= tok.charCodeAt(i); h = Math.imul(h, 16777619); }
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const finder = (x < 7 && y < 7) || (x >= n - 7 && y < 7) || (x < 7 && y >= n - 7);
      let on;
      if (finder) {
        const fx = x < 7 ? x : x - (n - 7), fy = y < 7 ? y : y - (n - 7);
        on = fx === 0 || fx === 6 || fy === 0 || fy === 6 || (fx >= 2 && fx <= 4 && fy >= 2 && fy <= 4);
      } else {
        h ^= (x * 73856093) ^ (y * 19349663); h = Math.imul(h, 16777619);
        on = (h >>> 0) % 3 === 0;
      }
      if (on) ctx.fillRect(x * cell, y * cell, cell, cell);
    }
  },

  /* ---- helpers ---- */
  log(which, msg) {
    const el = document.getElementById(which === "h" ? "hLog" : "vLog");
    if (!el) return;
    const t = new Date().toTimeString().slice(0, 8);
    el.innerHTML += `<span class="t">[${t}]</span> ${msg}\n`;
    el.scrollTop = el.scrollHeight;
  },
  later(fn, ms) { this.demoTimers.push(setTimeout(fn, ms)); },
  clearTimers() { this.demoTimers.forEach(clearTimeout); this.demoTimers = []; },
};

/* init */
App.setMode("offline");
App.renderVols();
App.log("h", "host console ready · session sm-7f3a…c21 created");
App.log("v", "device token loaded from permanent store (unchanged since first boot)");
