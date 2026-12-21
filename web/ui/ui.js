/* ShardMesh UI — real data only. Every value below comes from the node's
   /api/invoke endpoints (the GGUF engine + session layer). No mock content. */
'use strict';

const App = (() => {

  // ---------- theme: real dynamic color from Material Color Utilities ----------
  const SEED = '#0B57D0';

  function applyTheme() {
    const dark = document.documentElement.dataset.theme === 'dark';
    const theme = window.mcu.themeFromSourceColor(window.mcu.argbFromHex(SEED));
    const scheme = dark ? theme.schemes.dark : theme.schemes.light;
    const pal = theme.palettes;
    const tone = (p, n) => window.mcu.hexFromArgb(p.tone(n));
    const s = document.documentElement.style;
    const set = (k, v) => s.setProperty('--md-sys-color-' + k, v);

    set('primary', window.mcu.hexFromArgb(scheme.primary));
    set('on-primary', window.mcu.hexFromArgb(scheme.onPrimary));
    set('primary-container', window.mcu.hexFromArgb(scheme.primaryContainer));
    set('on-primary-container', window.mcu.hexFromArgb(scheme.onPrimaryContainer));
    set('secondary', window.mcu.hexFromArgb(scheme.secondary));
    set('secondary-container', window.mcu.hexFromArgb(scheme.secondaryContainer));
    set('on-secondary-container', window.mcu.hexFromArgb(scheme.onSecondaryContainer));
    set('tertiary', window.mcu.hexFromArgb(scheme.tertiary));
    set('tertiary-container', window.mcu.hexFromArgb(scheme.tertiaryContainer));
    set('on-tertiary-container', window.mcu.hexFromArgb(scheme.onTertiaryContainer));
    set('error', window.mcu.hexFromArgb(scheme.error));
    set('error-container', window.mcu.hexFromArgb(scheme.errorContainer));
    set('on-error-container', window.mcu.hexFromArgb(scheme.onErrorContainer));
    set('surface', tone(pal.neutral, dark ? 6 : 98));
    set('on-surface', window.mcu.hexFromArgb(scheme.onSurface));
    set('on-surface-variant', window.mcu.hexFromArgb(scheme.onSurfaceVariant));
    set('outline', window.mcu.hexFromArgb(scheme.outline));
    set('outline-variant', window.mcu.hexFromArgb(scheme.outlineVariant));
    set('surface-container-lowest', tone(pal.neutral, dark ? 4 : 100));
    set('surface-container-low', tone(pal.neutral, dark ? 10 : 96));
    set('surface-container', tone(pal.neutral, dark ? 12 : 94));
    set('surface-container-high', tone(pal.neutral, dark ? 17 : 92));
    set('surface-container-highest', tone(pal.neutral, dark ? 22 : 90));
    const useEl = document.querySelector('#themeIcon use');
    if (useEl) useEl.setAttribute('href', '#' + (dark ? 'i-light_mode' : 'i-dark_mode'));
  }

  // ---------- helpers ----------
  const $ = (id) => document.getElementById(id);
  function show(id) { $(id).classList.remove('hidden'); }
  function hide(id) { $(id).classList.add('hidden'); }
  function txt(id, v) { $(id).textContent = v; }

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

  // ---------- real API ----------
  async function api(method, args) {
    try {
      const r = await fetch('/api/invoke', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ method, args: args || {} }),
      });
      const j = await r.json();
      hide('apiDown');
      return j;
    } catch (e) {
      show('apiDown');
      return { ok: false, error: 'node API unreachable' };
    }
  }

  const shortTok = (t) => (t && t.length > 16 ? t.slice(0, 12) + '…' : t) || '—';

  // ---------- state ----------
  const state = { token: '—', status: null };

  // ---------- panels ----------
  async function refreshAll() {
    const [tok, status, net] = await Promise.all([
      api('device.token'), api('node.status'), api('net.status'),
    ]);
    if (tok.value) {
      state.token = tok.value;
      txt('vToken', tok.value);
      drawQr('shardmesh:token:' + tok.value);
      $('nodeChip').setAttribute('label', shortTok(tok.value));
    }
    renderStatus(status);
    renderNet(net);
  }

  function renderStatus(st) {
    state.status = st;
    if (!st || st.ok === false) return;
    txt('hSession', st.session || 'not open');
    if (st.model_loaded) {
      hide('modelEmpty'); show('modelInfo');
      txt('mName', st.model || '—');
      txt('mLicense', st.license || '—');
    }
    const tbody = $('devTable').querySelector('tbody');
    const peers = st.peers || [];
    tbody.innerHTML = peers.map((p) => `
      <tr><td><code>${shortTok(p.token)}</code></td>
      <td>layers ${p.shard ? '· shard ' + p.shard : '—'}</td>
      <td class="ok">${p.avg_ms ? p.avg_ms + ' ms avg' : 'ready'}</td></tr>`).join('');
    if (peers.length) hide('meshEmpty');
  }

  function renderNet(n) {
    if (!n || n.ok === false) return;
    txt('nIp', n.ip || '—');
    txt('nWifi', n.wifi ? 'wireless interface present' : 'wired / no wireless interface');
    txt('nIfaces', (n.interfaces || []).join(', ') || '—');
    $('netChip').setAttribute('label', (n.ip || 'offline') + (n.wifi ? ' · Wi-Fi' : ''));
    $('netGuardText').textContent = n.ip === 'offline'
      ? 'No uplink — offline hotspot mode works on the local network.'
      : 'Online. LocalLink (TCP) works on this network; RemoteLink relay is next.';
  }

  async function loadModel() {
    const path = $('modelPath').value.trim();
    if (!path) return;
    $('mName').textContent = 'loading…';
    hide('modelEmpty'); show('modelInfo');
    const r = await api('model.load', { path });
    if (r.ok) {
      txt('mName', r.name);
      txt('mLicense', r.license);
      txt('mArch', `llama · ${r.layers} layers · d${r.d_model} · ${r.heads} heads (${r.kv_heads} KV) · ffn ${r.ffn} · vocab ${r.vocab}`);
      txt('mBytes', (r.param_bytes / 1e6).toFixed(1) + ' MB (quantized)');
      txt('mLoad', r.load_ms + ' ms');
    } else {
      show('modelEmpty'); hide('modelInfo');
      $('modelEmpty').textContent = 'Load failed: ' + (r.error || 'unknown error');
    }
  }

  async function hostStart() {
    const r = await api('host.start', { port: 7780 });
    if (r.ok) {
      txt('hSession', r.session + ' · TCP :7780');
    } else {
      txt('hSession', 'failed: ' + (r.error || '?'));
    }
    refreshAll();
  }

  async function distribute() {
    const r = await api('host.distribute');
    $('distResult').textContent = r.ok
      ? `distributed: ${r.detail} · ${(r.transferred_bytes / 1e6).toFixed(1)} MB transferred in ${r.transfer_ms} ms`
      : 'distribute failed: ' + (r.error || 'unknown error');
    refreshAll();
  }

  async function run() {
    hide('runEmpty');
    show('runResult');
    $('genText').textContent = 'running…';
    const r = await api('host.run', {
      prompt: $('prompt').value,
      max_new_tokens: parseInt($('maxNew').value, 10) || 24,
      temperature: parseFloat($('temp').value) || 0,
    });
    if (!r.ok) {
      $('genText').textContent = 'run failed: ' + (r.error || 'unknown error');
      return;
    }
    $('genText').textContent = r.text;
    txt('rTokens', `${r.prompt_tokens} prompt + ${r.generated_tokens} generated`);
    txt('rTime', (r.latency_ms / 1000).toFixed(2) + ' s');
    txt('rSpeed', r.ms_per_token + ' ms/token');
    txt('rDevice', r.device);
    const stages = r.stages || [];
    const max = Math.max(...stages.map((s) => s.ms), 1);
    $('stageBars').innerHTML = stages.map((s) => `
      <div class="stage-row">
        <span class="stage-name">${s.stage}</span>
        <div class="stage-track"><div class="stage-fill" style="width:${(100 * s.ms / max).toFixed(1)}%"></div></div>
        <span class="stage-ms">${s.ms} ms</span>
      </div>`).join('');
    refreshAll();
  }

  // ---------- real QR ----------
  function drawQr(text) {
    const canvas = $('qrCanvas');
    if (!canvas || !window.qrcode) return;
    const ctx = canvas.getContext && canvas.getContext('2d');
    if (!ctx) return;
    const qr = window.qrcode(0, 'M');
    qr.addData(text);
    qr.make();
    const n = qr.getModuleCount();
    const size = canvas.width;
    const cell = size / (n + 2);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, size, size);
    ctx.fillStyle = '#1d1b20';
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        if (qr.isDark(r, c)) ctx.fillRect((c + 1) * cell, (r + 1) * cell, cell, cell);
      }
    }
  }

  function exportQr() {
    const a = document.createElement('a');
    a.href = $('qrCanvas').toDataURL('image/png');
    a.download = 'shardmesh-token-qr.png';
    a.click();
  }

  function init() {
    injectIconSymbols();
    applyTheme();
    $('themeBtn').addEventListener('click', () => {
      const dark = document.documentElement.dataset.theme === 'dark';
      document.documentElement.dataset.theme = dark ? 'light' : 'dark';
      applyTheme();
    });
    refreshAll();
  }

  return { init, loadModel, hostStart, distribute, run, exportQr };
})();

window.App = App;
function boot() {
  if (boot.done) return;
  boot.done = true;
  App.init();
}
if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', boot);
} else {
  boot();
}
window.addEventListener('load', boot);
