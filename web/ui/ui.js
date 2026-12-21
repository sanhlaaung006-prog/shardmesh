/* ShardMesh UI — real data only. Every value comes from the node API.
   Roles: conductor ("Run the show") and helper ("Lend a hand"). */
'use strict';

const App = (() => {

  // ---------- theme: real dynamic color (Material Color Utilities / Pixel Monet) ----------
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
  function show(id) { const el = $(id); if (el) el.classList.remove('hidden'); }
  function hide(id) { const el = $(id); if (el) el.classList.add('hidden'); }
  function txt(id, v) { const el = $(id); if (el) el.textContent = v; }
  const shortTok = (t) => (t && t.length > 16 ? t.slice(0, 12) + '…' : t) || '—';
  const mb = (n) => (n > 1e6 ? (n / 1e6).toFixed(1) + ' MB' : (n / 1e3).toFixed(0) + ' KB');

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

  // ---------- role ----------
  function loadRole() {
    try { return localStorage.getItem('shardmesh-role') || ''; } catch (e) { return ''; }
  }
  function saveRole(r) {
    try { localStorage.setItem('shardmesh-role', r); } catch (e) { /* private mode */ }
  }
  const state = { role: loadRole(), token: '—' };

  function chooseRole(role) {
    state.role = role;
    saveRole(role);
    renderRole();
    refreshAll();
  }

  function renderRole() {
    hide('onboarding'); hide('helperView'); hide('conductorView');
    if (!state.role) {
      show('onboarding');
      $('roleChip').setAttribute('label', 'choose role');
    } else if (state.role === 'helper') {
      show('helperView');
      $('roleChip').setAttribute('label', 'lending a hand');
    } else {
      show('conductorView');
      $('roleChip').setAttribute('label', 'running the show');
    }
  }

  // ---------- beginner guide: always says what to do next ----------
  function nextNote(id, html) {
    const el = $(id);
    if (!el) return;
    el.innerHTML = `<svg class="ic ic-s" viewBox="0 -960 960 960"><path d="M647-440H200v-80h447L424-742l57-57 320 320-320 320-57-57 223-224Z"/></svg> <b>Next:</b> ${html}`;
    el.classList.remove('hidden');
    el.classList.add('flash');
    setTimeout(() => el.classList.remove('flash'), 1200);
  }

  function focusEl(id) {
    const el = $(id);
    if (!el) return;
    el.scrollIntoView({ behavior: 'smooth', block: 'center' });
    el.focus();
  }

  function renderGuide(st, mesh) {
    const card = $('guideCard');
    if (!card) return;
    st = st || {};
    const peers = (mesh && mesh.peers || []).filter((p) => p.connected).length;
    const runs = st.runs || 0;
    const steps = [
      {
        title: 'Load a model',
        done: !!st.model_loaded,
        how: 'Search Hugging Face or paste a <code>.gguf</code> path in the Model card below.',
        btn: 'Search models', act: "App.guideSearch()",
      },
      {
        title: 'Add a helper device',
        done: peers > 0 || state.guideSolo,
        how: state.guideSolo
          ? 'Running solo. You can add helpers any time.'
          : 'On another phone or laptop, open ShardMesh, choose <b>Lend a hand</b>, and paste its ID in the Devices card.',
        btn: 'Paste a helper ID', act: "App.guidePair()",
      },
      {
        title: 'Connect and split the layers',
        done: st.distributed || state.guideSolo,
        how: state.guideSolo
          ? 'Not needed for solo runs.'
          : 'One tap — it connects every helper and divides the model between them.',
        btn: 'Auto-connect and split', act: "App.autoConnect()",
      },
      {
        title: 'Run your first test',
        done: runs > 0,
        how: 'Type anything in Run inference and press Run. The whole mesh works on it.',
        btn: 'Run a quick test', act: "App.guideRun()",
      },
      {
        title: 'Reach devices in other cities (optional)',
        done: false, optional: true,
        how: 'Open a tunnel in Settings — helpers anywhere can then join with the same IDs.',
        btn: 'Go to settings', act: "App.guideTunnel()",
      },
    ];
    const firstOpen = steps.findIndex((s) => !s.done && !s.optional);
    const allCoreDone = firstOpen === -1;
    const num = (i) => (steps[i].done
      ? '<span class="gnum done"><svg class="ic ic-s" viewBox="0 0 24 24"><use href="#i-check"/></svg></span>'
      : `<span class="gnum ${i === firstOpen ? 'now' : ''}">${i + 1}</span>`);

    card.innerHTML = `
      <h3>Setup guide — ${allCoreDone ? 'all done' : `step ${firstOpen + 1} of 4`}</h3>
      <div class="gsteps">
        ${steps.map((s, i) => `
          <div class="gstep ${s.done ? 'done' : ''} ${i === firstOpen ? 'current' : ''}">
            ${num(i)}
            <div class="gbody">
              <div class="gtitle">${s.title}${s.optional ? ' <em class="gopt">optional</em>' : ''}</div>
              ${(i === firstOpen || (allCoreDone && s.optional && i === 4)) ? `<div class="ghow">${s.how}</div>` : ''}
            </div>
            ${(i === firstOpen || (allCoreDone && s.optional && i === 4))
              ? `<md-filled-button onclick="${s.act}">${s.btn}</md-filled-button>` : ''}
          </div>`).join('')}
      </div>
      ${allCoreDone ? `<div class="gallset">You're set — ${peers > 0 ? `the mesh is live with ${peers} helper(s)` : 'the node is running solo'}. Ask the assistant anything, or open a tunnel for other cities.</div>` : ''}
      ${!state.guideSolo && peers === 0 && !st.model_loaded ? '' : ''}
      ${state.guideSolo ? '' : (peers === 0 ? `<div class="hint">No other device around? <a href="#" onclick="App.guideSolo();return false">Run solo for now</a></div>` : '')}
    `;
  }

  function guideSolo() {
    state.guideSolo = true;
    refreshAll();
    nextNote('runNext', 'Solo mode. Load a model (or it may already be loaded) and hit Run.');
  }
  function guideSearch() {
    focusEl('searchQ');
    nextNote('modelNext', 'Type a model name (e.g. <code>SmolLM2</code>) and press Search — or paste a local .gguf path below and press Load.');
  }
  function guidePair() {
    focusEl('pairToken');
    nextNote('meshNext', "On the helper device: open ShardMesh, choose <b>Lend a hand</b>, tap <b>Copy ID</b>, then paste it here and press <b>Add helper</b>.");
  }
  function guideRun() {
    $('prompt').value = $('prompt').value || 'Once upon a time, in a small village,';
    return run();
  }
  function guideTunnel() {
    const el = $('tunnelProv');
    if (el) { el.scrollIntoView({ behavior: 'smooth', block: 'center' }); el.focus(); }
    nextNote('runNext', 'Pick <b>Cloudflare Tunnel</b> and press <b>Start</b> — you get a public address in seconds.');
  }

  function renderHelperGuide(v) {
    const card = $('helperGuide');
    if (!card || !v) return;
    const steps = [
      { title: 'Copy your permanent ID', done: true, how: 'It never changes — safe to share with the person running the show.' },
      { title: 'Give the ID to the conductor', done: v.connected, how: 'Show the QR or tap <b>Copy ID</b> and send it to them. They add it once.' },
      { title: 'Keep this app open — that is all', done: v.connected && v.has_shard, how: 'It runs quietly in the background and joins automatically whenever there is work.' },
    ];
    const firstOpen = steps.findIndex((s) => !s.done);
    card.innerHTML = `
      <h3>How this works — ${firstOpen === -1 ? 'all done' : `step ${firstOpen + 1} of 3`}</h3>
      <div class="gsteps">
        ${steps.map((s, i) => `
          <div class="gstep ${s.done ? 'done' : ''} ${i === firstOpen ? 'current' : ''}">
            ${s.done ? '<span class="gnum done"><svg class="ic ic-s" viewBox="0 0 24 24"><use href="#i-check"/></svg></span>' : `<span class="gnum ${i === firstOpen ? 'now' : ''}">${i + 1}</span>`}
            <div class="gbody">
              <div class="gtitle">${s.title}</div>
              ${(i === firstOpen || firstOpen === -1) ? `<div class="ghow">${s.how}</div>` : ''}
            </div>
          </div>`).join('')}
      </div>
      ${firstOpen === -1 ? '<div class="gallset">You\'re in the mesh. Nothing else to do — keep this app open.</div>' : ''}
    `;
  }

  // ---------- refresh loops ----------
  async function refreshAll() {
    const [tok, status, net, mesh, tun] = await Promise.all([
      api('device.token'), api('node.status'), api('net.status'),
      api('mesh.list'), api('tunnel.status'),
    ]);
    if (tok.value) {
      state.token = tok.value;
      txt('vToken', tok.value);
      txt('helperToken', tok.value);
      drawQr('shardmesh:token:' + tok.value);
    }
    renderNet(net);
    if (state.role === 'helper') refreshHelper();
    if (state.role === 'conductor') {
      renderMesh(mesh);
      renderTunnel(tun);
      renderStatus(status);
      refreshEngines();
      renderGuide(status, mesh);
    }
  }

  async function refreshHelper() {
    const v = await api('volunteer.status');
    if (!v || v.ok === false) return;
    txt('helperStatus', v.connected ? 'joined a mesh' : (v.status || 'listening'));
    txt('helperWork', v.has_shard ? `layers of the shared model (${v.layers} layers in hand)` : 'nothing yet');
    txt('helperSteps', String(v.steps || 0));
    renderHelperGuide(v);
    const net = await api('net.status');
    if (net && net.ip) txt('helperAddr', net.ip);
  }

  function renderStatus(st) {
    if (!st || st.ok === false) return;
    txt('hSession', st.session ? st.session + ' · link :7780' : 'not open');
    if (st.model_loaded) {
      hide('modelEmpty'); show('modelInfo');
      txt('mName', st.model || '—');
      txt('mLicense', st.license || '—');
      if (st.d_model) {
        txt('mArch', `llama · ${st.layers} layers · d${st.d_model} · ${st.heads} heads (${st.kv_heads} KV) · ffn ${st.ffn} · vocab ${st.vocab}`);
        txt('mBytes', (st.param_bytes / 1e6).toFixed(1) + ' MB in ' + st.load_ms + ' ms');
      }
    } else {
      show('modelEmpty'); hide('modelInfo');
    }
  }

  function renderNet(n) {
    if (!n || n.ok === false) return;
    txt('nIp', n.ip || '—');
    txt('nWifi', n.wifi ? 'wireless present' : 'wired / none');
    $('netChip').setAttribute('label', (n.ip || 'offline') + (n.wifi ? ' · Wi-Fi' : ''));
  }

  const STATUS_BADGE = {
    working: 'st-working', idle: 'st-idle', stale: 'st-stale', offline: 'st-offline',
  };

  function renderMesh(m) {
    if (!m || m.ok === false) return;
    const peers = m.peers || [];
    $('devTable').querySelector('tbody').innerHTML = peers.map((p) => `
      <tr>
        <td><code>${shortTok(p.token)}</code></td>
        <td>${p.token === state.token ? 'conductor' : 'helper'}</td>
        <td><span class="badge ${STATUS_BADGE[p.status] || ''}">${p.status}</span></td>
        <td>${p.connected ? (p.status === 'working' ? 'shard ' + p.shard + ' · ' + (p.avg_ms || '—') + ' ms' : p.avg_ms ? p.avg_ms + ' ms avg' : 'ready') : 'paired, not reachable'}</td>
      </tr>`).join('');
    if (peers.length) hide('meshEmpty'); else show('meshEmpty');
  }

  function renderTunnel(t) {
    if (!t || t.ok === false) return;
    txt('tunnelState', t.state || 'off');
    if (t.url) {
      $('tunnelUrl').innerHTML = `<a href="${t.url}" target="_blank" rel="noopener">${t.url}</a>`;
    } else {
      txt('tunnelUrl', '—');
    }
  }

  // ---------- engines ----------
  let engineTimer = null;
  async function refreshEngines() {
    const r = await api('engine.list');
    if (!r || r.ok === false) return;
    $('engineRows').innerHTML = (r.engines || []).map((e) => `
      <div class="row ${e.id === r.selected ? 'row-selected' : ''}" onclick="App.selectEngine('${e.id}')">
        <code>${e.name}</code>
        <em>${e.id === r.selected ? 'selected' : (e.available ? 'tap to use' : 'not running here')}</em>
      </div>`).join('');
    if (!engineTimer) engineTimer = setInterval(refreshEngines, 15000);
  }

  async function selectEngine(id) {
    const r = await api('engine.select', { id });
    if (!r.ok) {
      $('engineRows').insertAdjacentHTML('beforeend', `<div class="hint">${r.error}</div>`);
      return;
    }
    refreshEngines();
  }

  // ---------- model ----------
  async function searchModels() {
    const q = $('searchQ').value.trim();
    if (!q) return;
    $('searchResults').innerHTML = '<div class="hint">searching Hugging Face…</div>';
    const r = await api('models.search', { q });
    if (!r.ok) { $('searchResults').innerHTML = `<div class="hint">search failed: ${r.error || '?'}</div>`; return; }
    $('searchResults').innerHTML = (r.results || []).map((m) => `
      <div class="row" onclick="App.showFiles('${m.repo}')">
        <code>${m.repo}</code><em>${m.downloads.toLocaleString()} downloads</em>
      </div>`).join('') || '<div class="hint">no GGUF models found</div>';
  }

  async function showFiles(repo) {
    $('searchResults').innerHTML = '<div class="hint">listing files…</div>';
    const r = await api('models.files', { repo });
    if (!r.ok) { $('searchResults').innerHTML = `<div class="hint">list failed: ${r.error || '?'}</div>`; return; }
    $('searchResults').innerHTML = (r.files || []).map((f) => `
      <div class="row">
        <code>${f.file}</code><em>${mb(f.size)}</em>
        <md-filled-tonal-button onclick="App.downloadModel('${repo}','${f.file}',${f.size})">Get</md-filled-tonal-button>
      </div>`).join('') || '<div class="hint">no .gguf files</div>';
  }

  let dlTimer = null;
  async function downloadModel(repo, file, size) {
    const r = await api('models.download', { repo, file, size });
    if (!r.ok) { $('searchResults').innerHTML = `<div class="hint">download failed: ${r.error || '?'}</div>`; return; }
    show('dlBox');
    txt('dlName', file);
    clearInterval(dlTimer);
    dlTimer = setInterval(async () => {
      const s = await api('models.download_status');
      const pct = s.total ? Math.min(100, Math.round(100 * s.got / s.total)) : 0;
      $('dlBar').style.width = pct + '%';
      txt('dlPct', s.state === 'downloading' ? `${mb(s.got)} / ${mb(s.total)} (${pct}%)` : s.state);
      if (s.state === 'done') {
        clearInterval(dlTimer); hide('dlBox');
        $('modelPath').value = s.path;
        App.loadModel();
      } else if (s.state === 'error') {
        clearInterval(dlTimer);
        txt('dlPct', 'download error: ' + (s.err || '?'));
      }
    }, 800);
  }

  async function loadModel() {
    const path = $('modelPath').value.trim();
    if (!path) return;
    txt('mName', 'loading…');
    hide('modelEmpty'); show('modelInfo');
    const r = await api('model.load', { path });
    if (r.ok) {
      txt('mName', r.name);
      txt('mLicense', r.license);
      txt('mArch', `llama · ${r.layers} layers · d${r.d_model} · ${r.heads} heads (${r.kv_heads} KV) · ffn ${r.ffn} · vocab ${r.vocab}`);
      txt('mBytes', (r.param_bytes / 1e6).toFixed(1) + ' MB in ' + r.load_ms + ' ms');
      nextNote('modelNext', 'Model is ready. Add a helper in the Devices card — or <a href="#" onclick="App.guideSolo();return false">run solo</a> and skip to testing.');
    } else {
      show('modelEmpty'); hide('modelInfo');
      $('modelEmpty').textContent = 'Load failed: ' + (r.error || 'unknown error');
    }
    refreshAll();
  }

  async function unloadModel() {
    await api('model.unload');
    show('modelEmpty'); hide('modelInfo');
    $('modelEmpty').textContent = 'Model unloaded — memory freed.';
    refreshAll();
  }

  // ---------- mesh ----------
  async function pairDevice() {
    const t = $('pairToken').value.trim();
    if (!t) return;
    await api('mesh.add', { token: t });
    $('pairToken').value = '';
    nextNote('meshNext', 'Paired. When that device is online it joins by itself — or press <b>Auto-connect and split</b> right here.');
    refreshAll();
  }

  async function autoConnect() {
    $('autoSteps').innerHTML = '<div class="hint">running…</div>';
    const r = await api('auto.connect');
    const steps = r.steps || [];
    $('autoSteps').innerHTML = steps.map((s) => `
      <div class="step ${s.ok ? 'ok' : 'bad'}">
        <svg class="ic ic-s" viewBox="0 0 24 24"><use href="#i-${s.ok ? 'check' : 'close'}"/></svg>
        <b>${s.step}</b><span>${s.detail}</span><em>${s.ms} ms</em>
      </div>`).join('') || `<div class="hint">${r.error || ''}</div>`;
    $('distResult').textContent = r.ok ? 'layers split across the mesh' : '';
    if (r.ok) {
      nextNote('meshNext', 'Layers are split. Now try it: type a prompt in <b>Run inference</b> and press Run.');
    } else {
      nextNote('meshNext', (r.error || 'Connect failed') + ' — make sure a helper is paired and online, then try again.');
    }
    refreshAll();
  }

  // ---------- run ----------
  async function run() {
    hide('runEmpty'); show('runResult');
    $('genText').textContent = 'running…';
    const r = await api('host.run', {
      prompt: $('prompt').value,
      max_new_tokens: parseInt($('maxNew').value, 10) || 24,
      temperature: parseFloat($('temp').value) || 0,
    });
    if (!r.ok) { $('genText').textContent = 'run failed: ' + (r.error || 'unknown error'); return; }
    $('genText').textContent = r.text;
    txt('rTokens', `${r.prompt_tokens} prompt + ${r.generated_tokens} generated · ${(r.latency_ms / 1000).toFixed(1)} s`);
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
    nextNote('runNext', `That was real inference on <b>${r.device}</b>. Add more helpers to go faster, or open a tunnel for other cities.`);
    refreshAll();
  }

  // ---------- planner ----------
  async function plan() {
    const goal = $('goal').value.trim() || 'split the model across all paired devices';
    $('planOut').classList.remove('hidden');
    $('planOut').textContent = 'planning (deterministic, temperature 0)…';
    const r = await api('planner.plan', { goal });
    if (r.ok) {
      const p = r.plan || {};
      $('planOut').innerHTML = `<b>${p.model || ''} · deterministic · temperature 0</b><br>` +
        String(p.text || '').replace(/\n/g, '<br>');
    } else {
      $('planOut').textContent = 'planner failed: ' + (r.error || 'unknown error');
    }
  }

  // ---------- tunnels ----------
  async function tunnelStart() {
    txt('tunnelState', 'starting…');
    const r = await api('tunnel.start', { provider: $('tunnelProv').value });
    if (!r.ok) { txt('tunnelState', 'failed: ' + (r.error || '?')); return; }
    if (r.url) $('tunnelUrl').innerHTML = `<a href="${r.url}" target="_blank" rel="noopener">${r.url}</a>`;
    txt('tunnelState', r.state || 'starting');
    nextNote('runNext', r.url
      ? `Tunnel is live at <b>${r.url}</b>. Helpers in other cities can now join with their IDs.`
      : 'Tunnel is starting — the public address appears here in a few seconds.');
    refreshAll();
  }

  async function tunnelStop() {
    await api('tunnel.stop');
    refreshAll();
  }

  // ---------- QR / clipboard ----------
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

  function copyToken() {
    if (navigator.clipboard) navigator.clipboard.writeText(state.token);
    txt('helperStatus', 'ID copied');
  }

  // ---------- assistant ----------
  function toggleChat() {
    const p = $('chatPanel');
    p.classList.toggle('hidden');
    if (!p.classList.contains('hidden')) $('chatText').focus();
  }

  function addMsg(kind, html) {
    const div = document.createElement('div');
    div.className = 'msg ' + kind;
    div.innerHTML = html;
    $('chatLog').appendChild(div);
    $('chatLog').scrollTop = $('chatLog').scrollHeight;
    return div;
  }

  function chatSay(text) {
    $('chatText').value = text;
    chatSend();
  }

  async function chatSend() {
    const text = $('chatText').value.trim();
    if (!text) return;
    $('chatText').value = '';
    addMsg('me', text.replace(/</g, '&lt;'));
    const thinking = addMsg('bot', 'working on it…');
    const r = await api('agent.chat', { message: text });
    const acts = (r.actions || [])
      .map((a) => `<div class="act">${a.ok ? '✓' : '✗'} ${a.action}</div>`)
      .join('');
    thinking.innerHTML = (r.reply || r.error || 'Something went wrong.').replace(/</g, '&lt;') +
      (acts ? `<div class="acts">${acts}</div>` : '');
    $('chatLog').scrollTop = $('chatLog').scrollHeight;
    refreshAll();
    // if an async download is running, keep an eye on it
    const s = await api('models.download_status');
    if (s.state === 'downloading' && !dlTimer) {
      show('dlBox');
      txt('dlName', s.file);
      dlTimer = setInterval(async () => {
        const st = await api('models.download_status');
        const pct = st.total ? Math.min(100, Math.round(100 * st.got / st.total)) : 0;
        $('dlBar').style.width = pct + '%';
        txt('dlPct', st.state === 'downloading' ? `${mb(st.got)} / ${mb(st.total)} (${pct}%)` : st.state);
        if (st.state === 'done') {
          clearInterval(dlTimer); hide('dlBox'); dlTimer = null;
          $('modelPath').value = st.path;
          App.loadModel();
          addMsg('bot', `Download finished and ${st.file} is loaded.`);
        } else if (st.state === 'error') {
          clearInterval(dlTimer); dlTimer = null;
          addMsg('bot', 'Download failed: ' + (st.err || '?'));
        }
      }, 800);
    }
  }

  function init() {
    injectIconSymbols();
    applyTheme();
    $('themeBtn').addEventListener('click', () => {
      const dark = document.documentElement.dataset.theme === 'dark';
      document.documentElement.dataset.theme = dark ? 'light' : 'dark';
      applyTheme();
    });
    $('searchQ').addEventListener('keydown', (e) => { if (e.key === 'Enter') App.searchModels(); });
    $('pairToken').addEventListener('keydown', (e) => { if (e.key === 'Enter') App.pairDevice(); });
    $('chatText').addEventListener('keydown', (e) => { if (e.key === 'Enter') App.chatSend(); });
    renderRole();
    refreshAll();
    setInterval(refreshAll, 5000);
  }

  return {
    init, chooseRole, loadModel, unloadModel, run, plan, exportQr, copyToken,
    searchModels, showFiles, downloadModel, pairDevice, autoConnect,
    selectEngine, tunnelStart, tunnelStop,
    toggleChat, chatSay, chatSend,
    guideSolo, guideSearch, guidePair, guideRun, guideTunnel,
  };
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
