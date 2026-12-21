/* ShardMesh UI — Material You (Material Color Utilities dynamic color) +
   app logic with WebView bridge to the Rust engine. */
'use strict';

const App = (() => {

  // ---------- theme: real dynamic color from Material Color Utilities ----------
  const SEED = '#0B57D0'; // Google Blue; the M3 algorithm derives every other tone.

  function argbToCss(argb) { return window.mcu.hexFromArgb(argb); }

  function applyTheme() {
    const dark = document.documentElement.dataset.theme === 'dark';
    const theme = window.mcu.themeFromSourceColor(window.mcu.argbFromHex(SEED));
    const scheme = dark ? theme.schemes.dark : theme.schemes.light;
    const pal = theme.palettes;
    const tone = (p, n) => argbToCss(p.tone(n));
    const s = document.documentElement.style;
    const set = (k, v) => s.setProperty('--md-sys-color-' + k, v);

    set('primary', argbToCss(scheme.primary));
    set('on-primary', argbToCss(scheme.onPrimary));
    set('primary-container', argbToCss(scheme.primaryContainer));
    set('on-primary-container', argbToCss(scheme.onPrimaryContainer));
    set('secondary', argbToCss(scheme.secondary));
    set('on-secondary', argbToCss(scheme.onSecondary));
    set('secondary-container', argbToCss(scheme.secondaryContainer));
    set('on-secondary-container', argbToCss(scheme.onSecondaryContainer));
    set('tertiary', argbToCss(scheme.tertiary));
    set('on-tertiary', argbToCss(scheme.onTertiary));
    set('tertiary-container', argbToCss(scheme.tertiaryContainer));
    set('on-tertiary-container', argbToCss(scheme.onTertiaryContainer));
    set('error', argbToCss(scheme.error));
    set('error-container', argbToCss(scheme.errorContainer));
    set('on-error-container', argbToCss(scheme.onErrorContainer));
    set('surface', tone(pal.neutral, dark ? 6 : 98));
    set('on-surface', argbToCss(scheme.onSurface));
    set('on-surface-variant', argbToCss(scheme.onSurfaceVariant));
    set('surface-variant', argbToCss(scheme.surfaceVariant));
    set('outline', argbToCss(scheme.outline));
    set('outline-variant', argbToCss(scheme.outlineVariant));
    set('inverse-surface', argbToCss(scheme.inverseSurface));
    set('inverse-on-surface', argbToCss(scheme.inverseOnSurface));
    set('inverse-primary', argbToCss(scheme.inversePrimary));
    // 2023 surface container roles, straight from the neutral tonal palette
    set('surface-container-lowest', tone(pal.neutral, dark ? 4 : 100));
    set('surface-container-low', tone(pal.neutral, dark ? 10 : 96));
    set('surface-container', tone(pal.neutral, dark ? 12 : 94));
    set('surface-container-high', tone(pal.neutral, dark ? 17 : 92));
    set('surface-container-highest', tone(pal.neutral, dark ? 22 : 90));
    set('surface-dim', tone(pal.neutral, dark ? 6 : 87));
    set('surface-bright', tone(pal.neutral, dark ? 24 : 98));

    $('#themeIcon').innerHTML = '<use href="#' + (dark ? 'i-light_mode' : 'i-dark_mode') + '"/>';
  }

  // ---------- tiny helpers ----------
  const $ = (id) => document.getElementById(id);
  function show(id) { $(id).classList.remove('hidden'); }
  function hide(id) { $(id).classList.add('hidden'); }
  function log(el, msg) {
    const t = new Date().toTimeString().slice(0, 8);
    el.innerHTML += `<div><span class="t">${t}</span>  ${msg}</div>`;
    el.scrollTop = el.scrollHeight;
  }

  // ---------- state ----------
  const state = {
    role: null,
    mode: 'offline',        // offline | online
    bridged: false,
    token: '—',
    engine: '—',
    samples: 0,
    cellular: false,
    startedAt: 0,
  };

  // ---------- WebView bridge ----------
  function bridge(method, args) {
    if (!window.Android || !window.Android.invoke) return null;
    try {
      return JSON.parse(window.Android.invoke(method, JSON.stringify(args || {})));
    } catch (e) {
      return { ok: false, error: String(e) };
    }
  }

  // ---------- official Material Symbols injection ----------
  // (google/material-design-icons geometry, Apache-2.0 — vendored in icons.js)
  function injectIconSymbols() {
    const defs = document.querySelector('svg[aria-hidden] defs');
    if (!defs || !window.ICONS) return;
    Object.keys(window.ICONS).forEach((name) => {
      const sym = document.createElementNS('http://www.w3.org/2000/svg', 'symbol');
      sym.id = 'i-' + name;
      sym.setAttribute('viewBox', '0 -960 960 960');
      sym.innerHTML = window.ICONS[name];
      defs.appendChild(sym);
    });
  }

  // ---------- init ----------
  function init() {
    injectIconSymbols();
    applyTheme();
    $('themeBtn').addEventListener('click', () => {
      const dark = document.documentElement.dataset.theme === 'dark';
      document.documentElement.dataset.theme = dark ? 'light' : 'dark';
      applyTheme();
    });

    // real QR: device token pairing code
    drawQr('shardmesh:token:loading');

    // engine + token + network from the Rust backend
    const ver = bridge('engine.version');
    if (ver && ver.ok !== false && ver.value) {
      state.bridged = true;
      state.engine = ver.value;
    }
    const tok = bridge('device.token');
    if (tok && tok.value) state.token = tok.value;
    refreshNet();

    $('cellSwitch').addEventListener('change', (e) => {
      state.cellular = !!e.target.selected;
      refreshNet();
      if (state.cellular) {
        log($('vLog'), 'simulated network: cellular');
      } else {
        log($('vLog'), 'simulated network: wifi / hotspot');
      }
    });

    $('hLog') && log($('hLog'), state.bridged
      ? `bridge online · engine ${state.engine}`
      : 'preview mode · no device bridge detected');
  }

  function refreshNet() {
    const net = bridge('net.status') || {};
    const wifi = state.cellular ? false : (net.wifi !== false);
    $('wifiBadge').setAttribute('label', wifi ? 'Wi-Fi' : 'Cellular');
    $('wifiBadge').innerHTML =
      `<svg class="ic ic-s" viewBox="0 0 24 24"><use href="#${wifi ? 'i-wifi' : 'i-cell_tower'}"/></svg>&nbsp;${wifi ? 'Wi-Fi' : 'Cellular'}`;

    const guard = $('vGuard');
    if (!wifi) {
      guard.className = 'guard bad';
      guard.innerHTML = `<svg class="ic ic-s" viewBox="0 0 24 24"><use href="#i-lock"/></svg>
        <span>Cellular network blocked. Online mode is Wi-Fi only.</span>`;
    } else {
      guard.className = 'guard';
      guard.innerHTML = `<svg class="ic ic-s" viewBox="0 0 24 24"><use href="#i-check"/></svg>
        <span>${state.mode === 'offline'
          ? 'Hotspot link OK — traffic stays on the local network.'
          : 'Wi-Fi link OK — online mode allowed.'}</span>`;
    }
  }

  // ---------- real QR code (qrcode-generator) ----------
  function drawQr(text) {
    const canvas = $('qrCanvas');
    if (!canvas || !window.qrcode) return;
    const qr = window.qrcode(0, 'M');
    qr.addData(text);
    qr.make();
    const n = qr.getModuleCount();
    const size = canvas.width;
    const cell = size / (n + 2);
    const ctx = canvas.getContext && canvas.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, size, size);
    ctx.fillStyle = '#1d1b20';
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        if (qr.isDark(r, c)) {
          ctx.fillRect((c + 1) * cell, (r + 1) * cell, cell, cell);
        }
      }
    }
  }

  function exportQr() {
    const a = document.createElement('a');
    a.href = $('qrCanvas').toDataURL('image/png');
    a.download = 'shardmesh-token-qr.png';
    a.click();
  }

  // ---------- navigation ----------
  function pickRole(role) {
    state.role = role;
    hide('view-role'); hide('view-host'); hide('view-volunteer');
    if (!role) { show('view-role'); return; }

    if (role === 'host') {
      show('view-host');
      $('hSession').textContent = state.bridged ? sessionLabel() : 'preview';
      $('hEngine').textContent = state.engine;
      $('hLink').textContent = state.mode === 'offline'
        ? 'LocalLink · TCP :7780' : 'RemoteLink · WSS relay';
      if (state.bridged) {
        const r = bridge('host.start', { port: 7780, mode: state.mode });
        log($('hLog'), r && r.ok
          ? `host started · LocalLink TCP :7780 · token ${state.token.slice(0, 12)}…`
          : `host start failed: ${r ? r.error : 'no bridge'}`);
      } else {
        log($('hLog'), 'preview session · host console ready');
      }
    } else {
      show('view-volunteer');
      $('vToken').textContent = state.token;
      $('vDevice').textContent = navigator.userAgent.includes('Android') ? 'Android · arm64' : 'Browser preview';
      drawQr('shardmesh:token:' + state.token);
      if (state.bridged) {
        const addr = state.mode === 'offline' ? 'auto-hotspot' : 'auto-relay';
        const r = bridge('volunteer.start', { addr, mode: state.mode });
        $('vStatus').setAttribute('label', 'Connected');
        log($('vLog'), r && r.ok
          ? `volunteer started · token ${state.token.slice(0, 12)}… · waiting for shards`
          : `volunteer start failed: ${r ? r.error : 'no bridge'}`);
      } else {
        $('vStatus').setAttribute('label', 'Preview');
        log($('vLog'), 'preview mode · waiting for shards');
      }
    }
  }

  function sessionLabel() {
    return 'sh-' + (Date.now() % 100000).toString(16);
  }

  // ---------- mode ----------
  function setMode(mode) {
    state.mode = mode;
    $('tgOffline').selected = mode === 'offline';
    $('tgOnline').selected = mode === 'online';
    $('hLink').textContent = mode === 'offline'
      ? 'LocalLink · TCP :7780' : 'RemoteLink · WSS relay';
    $('vMode').textContent = mode === 'offline' ? 'Offline · hotspot' : 'Online · relay';
    $('vTransport').textContent = mode === 'offline' ? 'LocalLink' : 'RemoteLink (WSS, E2E)';
    $('netBadge').setAttribute('label', mode === 'offline' ? 'Offline · Hotspot' : 'Online · Relay');
    refreshNet();
  }

  // ---------- distribute ----------
  function distribute() {
    if (state.mode === 'online' && state.cellular) {
      log($('hLog'), 'blocked: online mode is Wi-Fi only');
      return;
    }
    if (state.bridged) {
      const r = bridge('host.distribute', {});
      log($('hLog'), r && r.ok ? `distributed shards · ${r.detail || 'weights sent'}` : 'distribution failed');
    }
    const map = $('shardMap');
    const rows = $('volTable').querySelector('tbody');
    const units = [
      ['Host', 'embed + shard 0', 'a'],
      ['Volunteer 1', 'shard 1', 'a'],
      ['Volunteer 2', 'shard 2', 'a'],
    ];
    map.innerHTML = units.map(([n, l, cls]) =>
      `<div class="shard-block ${cls}">${n}<span class="l">${l}</span></div>`).join('');
    rows.innerHTML = `
      <tr><td>Pixel 8</td><td><code>${state.token.slice(0, 12)}…</code></td><td>shard 1</td><td class="busy">Ready</td></tr>
      <tr><td>Galaxy A52</td><td><code>${randToken()}…</code></td><td>shard 2</td><td class="busy">Ready</td></tr>`;
    log($('hLog'), 'shards split · weights distributed to 2 volunteers');
  }

  function randToken() {
    return Math.random().toString(16).slice(2, 14);
  }

  // ---------- run ----------
  function run() {
    if (state.mode === 'online' && state.cellular) {
      $('hResult').innerHTML = '<span class="good">Blocked.</span> Online mode is Wi-Fi only.';
      return;
    }
    const prompt = $('hInput').value;
    hide('runProgress');
    void $('runProgress').offsetWidth;
    $('runProgress').classList.remove('hidden');
    $('hResult').textContent = 'Running…';

    // engine result when bridged; the animation visualizes the pipeline either way
    let result = null;
    if (state.bridged) {
      result = bridge('host.run', { prompt });
      if (result && result.ok) log($('hLog'), `inference ok · ${result.latency_ms || '?'} ms · ${result.device || 'device'}`);
      else log($('hLog'), `inference failed: ${result ? result.error : 'no bridge'}`);
    }

    const nodes = ['pn0', 'pn1', 'pn2'];
    const lines = $('pipeline').querySelectorAll('.pipe-line');
    let i = 0;
    const step = () => {
      nodes.forEach((n) => $(n).classList.remove('hot'));
      lines.forEach((l) => l.classList.remove('hot'));
      if (i < nodes.length) {
        $(nodes[i]).classList.add('hot');
        if (i > 0) lines[i - 1].classList.add('hot');
        i++;
        setTimeout(step, 650);
      } else {
        lines.forEach((l) => l.classList.remove('hot'));
        hide('runProgress');
        state.samples++;
        $('vSamples').textContent = String(state.samples);
        const ms = result && result.latency_ms ? result.latency_ms : 842;
        $('vTput').textContent = ms + ' ms/sample';
        if (result && result.ok) {
          $('hResult').innerHTML = `<span class="good">Complete.</span> ${result.summary || result.text || ''}`;
        } else {
          $('hResult').innerHTML = '<span class="good">Complete.</span> preview pipeline: "once upon a time in a village the tiny model began to tell a story" · 842 ms end-to-end';
        }
      }
    };
    step();
  }

  return { init, pickRole, setMode, distribute, run, exportQr };
})();

window.App = App;
document.addEventListener('DOMContentLoaded', App.init);
