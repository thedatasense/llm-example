(function () {
const {
  tokenize,
  countTokens,
  TRAINING_PRESETS,
  generateCustomTrainingResponse,
  SYSTEM_PRESETS,
  DOSSIER_DOCS,
  CONTEXT_PRESETS,
  OFFLINE_KNOWLEDGE_MAP,
  getOfflineKnowledgeProbe,
  REASONING_PRESETS,
  getOfflineSamplingLogits,
  AGENT_GOALS,
  SKILLS_LIBRARY,
  SWARM_WORKERS,
  GUIDE_COLUMNS,
  GUIDE_SCENARIOS,
} = window.LLM_DEMO_DATA;

const MLX_PAIR_MAP = {
  'qwen2.5-3b': {
    base: 'mlx-community/Qwen2.5-3B-4bit',
    instruct: 'mlx-community/Qwen2.5-3B-Instruct-4bit',
  },
  'qwen2.5-1.5b': {
    base: 'mlx-community/Qwen2.5-1.5B-4bit',
    instruct: 'mlx-community/Qwen2.5-1.5B-Instruct-4bit',
  },
  'qwen2.5-7b': {
    base: 'mlx-community/Qwen2.5-7B-4bit',
    instruct: 'mlx-community/Qwen2.5-7B-Instruct-4bit',
  },
};

/* ==================== STATE ==================== */
const state = {
  engine: {
    mode: 'offline', // 'mlx' | 'offline' | 'ollama'
    mlxAvailable: false,
    mlxReady: false,
    mlxLoading: false,
    mlxPairId: 'qwen2.5-3b',
    mlxBaseRepo: MLX_PAIR_MAP['qwen2.5-3b'].base,
    mlxInstructRepo: MLX_PAIR_MAP['qwen2.5-3b'].instruct,
    mlxHardware: null,
    mlxActiveMemGb: 0,
    ollamaUrl: 'http://localhost:11434',
    baseModel: 'llama3.2:1b',
    chatModel: 'llama3.2',
  },
  training: {
    maxTokens: 256,
    temperature: 0.3,
    showProbs: true,
    showCtxDiff: true,
    highlightTokens: false,
    slowMo: false,
    lastPrompt: '',
    history: [], // { prompt, data, ctxPeek }
    streamingToken: 0,
    lastTrace: { prompt: '', promptTokens: [], steps: [] },
    replayToken: 0,
    replayRunning: false,
    stepCursor: 0,
  },
  context: {
    maxTokens: 260,
    hallucinateIfMissing: true,
    sysPreset: 'default',
    sysText: SYSTEM_PRESETS.default,
    docs: DOSSIER_DOCS.map((d) => ({ ...d })),
    messages: [], // { id, role: 'user'|'assistant', text, badge?, tokens }
    xrayView: 'visual', // 'visual' | 'tokens' | 'template' | 'json'
    lastRunMetrics: { input: 0, cached: 0, output: 0 },
    previousInputTokens: 0,
    chatNumber: 1,
    liveInspect: null,
  },
  knowledge: {
    showRelations: true,
    mapData: null,
    lastQuery: '',
    initialized: false,
  },
  reasoning: {
    slowMo: false,
    streamToken: 0,
    hasRuns: false,
  },
  sampling: {
    prompt: 'New Haven has the best food',
    temperature: 0.3,
    topP: 0.92,
    rawCandidates: [],
    wheelAngle: 0,
    lastDrawnTok: null,
    tally: {},
    totalSpins: 0,
    initialized: false,
  },
};

/* ==================== HELPERS ==================== */
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

let toastTimer = null;
function showToast(msg) {
  const el = $('#toast');
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    el.hidden = true;
  }, 2200);
}

async function copyText(text, label = 'Copied to clipboard!') {
  try {
    await navigator.clipboard.writeText(text);
    showToast(label);
  } catch {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    document.execCommand('copy');
    ta.remove();
    showToast(label);
  }
}

async function pasteIntoTextarea(textarea) {
  try {
    const text = await navigator.clipboard.readText();
    if (text) {
      textarea.value = text;
      textarea.focus();
      showToast('Pasted from clipboard');
    } else {
      showToast('Clipboard is empty');
    }
  } catch {
    textarea.focus();
    showToast('Press Cmd+V / Ctrl+V inside the box to paste');
  }
}

function escapeHtml(str) {
  return String(str)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

function appendAnimatedToken(bubbleEl, cursorEl, tokenText, tokenId) {
  const span = document.createElement('span');
  span.className = 'gen-tok';
  span.textContent = tokenText;
  if (tokenId !== undefined && tokenId !== null) {
    span.title = `Token ID: ${tokenId}`;
  }
  bubbleEl.insertBefore(span, cursorEl);
  bubbleEl.closest('.chat-feed')?.scrollTo({ top: 99999 });
}

async function consumeSseStream(response, onEvent) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let boundary = buffer.indexOf('\n\n');
    while (boundary !== -1) {
      const chunk = buffer.slice(0, boundary).trim();
      buffer = buffer.slice(boundary + 2);
      if (chunk.startsWith('data:')) {
        const jsonStr = chunk.slice(5).trim();
        if (jsonStr) {
          await onEvent(JSON.parse(jsonStr));
        }
      }
      boundary = buffer.indexOf('\n\n');
    }
  }
}

/* ==================== ACCESSIBLE TABS (Modern Web Guidance) ==================== */
function initTabs() {
  const tabs = $$('[role="tab"]');
  const panels = $$('[role="tabpanel"]');

  function selectTab(tab, shouldFocus = false) {
    for (const t of tabs) {
      const selected = t === tab;
      t.setAttribute('aria-selected', String(selected));
      t.tabIndex = selected ? 0 : -1;
    }
    for (const p of panels) {
      const active = p.id === tab.dataset.panel;
      p.hidden = active ? false : 'until-found';
    }
    tab.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    if (shouldFocus) tab.focus();
  }

  tabs.forEach((tab, idx) => {
    tab.addEventListener('click', () => selectTab(tab));
    tab.addEventListener('keydown', (e) => {
      let nextIdx = null;
      if (e.key === 'ArrowRight') nextIdx = (idx + 1) % tabs.length;
      if (e.key === 'ArrowLeft') nextIdx = (idx - 1 + tabs.length) % tabs.length;
      if (e.key === 'Home') nextIdx = 0;
      if (e.key === 'End') nextIdx = tabs.length - 1;
      if (nextIdx !== null) {
        e.preventDefault();
        selectTab(tabs[nextIdx], true);
      }
    });
  });

  panels.forEach((panel) => {
    panel.addEventListener('beforematch', () => {
      const matchingTab = tabs.find((t) => t.dataset.panel === panel.id);
      if (matchingTab) selectTab(matchingTab);
    });
  });

  return selectTab;
}

/* ==================== IME-SAFE ENTER TO SUBMIT (Modern Web Guidance) ==================== */
function bindImeSafeSubmit(textarea, form) {
  textarea.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      if (event.isComposing || event.keyCode === 229) {
        return;
      }
      form.requestSubmit();
    }
  });
}

/* ==================== LIVE MLX & OLLAMA CALLERS ==================== */
function updateEngineBadgesUI() {
  const dot = $('#engine-status-dot');
  const label = $('#engine-status-label');
  const hwPill = $('#mlx-hw-pill');
  const loadBtn = $('#btn-load-mlx-pair');
  const baseTitle = $('#base-model-title');
  const instructTitle = $('#instruct-model-title');

  const pair = MLX_PAIR_MAP[state.engine.mlxPairId] || {
    base: state.engine.mlxBaseRepo,
    instruct: state.engine.mlxInstructRepo,
  };
  $('#mlx-instruct-display').textContent = pair.instruct;

  if (state.engine.mode === 'mlx') {
    dot.classList.add('is-live');
    const shortName = pair.base.replace('mlx-community/', '').replace('-4bit', '');
    label.textContent = state.engine.mlxReady
      ? `Apple MLX Live (${shortName})`
      : 'Apple MLX (Ready to Load)';
    baseTitle.textContent = pair.base.replace('mlx-community/', '');
    instructTitle.textContent = pair.instruct.replace('mlx-community/', '');
  } else if (state.engine.mode === 'ollama') {
    dot.classList.add('is-live');
    label.textContent = `Ollama Live (${state.engine.chatModel})`;
    baseTitle.textContent = `Base (${state.engine.baseModel})`;
    instructTitle.textContent = `Instruct (${state.engine.chatModel})`;
  } else {
    dot.classList.remove('is-live');
    label.textContent = 'Demo Engine (Offline)';
    baseTitle.textContent = 'Autocomplete Engine';
    instructTitle.textContent = 'Instruction-Tuned Assistant';
  }

  if (state.engine.mlxAvailable && state.engine.mlxHardware) {
    const hw = state.engine.mlxHardware;
    if (state.engine.mlxLoading) {
      hwPill.className = 'mlx-hw-pill';
      hwPill.textContent = `Loading MLX weights on ${hw.chip}…`;
      loadBtn.disabled = true;
      loadBtn.textContent = 'Loading…';
    } else if (state.engine.mlxReady) {
      hwPill.className = 'mlx-hw-pill is-ready';
      hwPill.textContent = `✓ ${hw.chip} · ${hw.memory_gb} GB · MLX ${hw.mlx_version} (${state.engine.mlxActiveMemGb} GB active)`;
      loadBtn.disabled = false;
      const samePairLoaded =
        state.engine.mlxBaseRepo === pair.base && state.engine.mlxInstructRepo === pair.instruct;
      loadBtn.textContent = samePairLoaded ? 'Pair Loaded ✓' : 'Switch & Load Pair';
    } else {
      hwPill.className = 'mlx-hw-pill';
      hwPill.textContent = `${hw.chip} · ${hw.memory_gb} GB · MLX ${hw.mlx_version} (Not loaded yet)`;
      loadBtn.disabled = false;
      loadBtn.textContent = 'Load MLX Pair';
    }
  } else {
    hwPill.className = 'mlx-hw-pill';
    hwPill.textContent = 'Offline Mode · Run .venv/bin/python mlx_server.py for live Apple MLX';
    loadBtn.disabled = false;
    loadBtn.textContent = 'Connect MLX';
  }
}

async function probeMlxServer() {
  if (window.location.protocol === 'file:') {
    updateEngineBadgesUI();
    return;
  }
  try {
    const res = await fetch('/api/status');
    if (!res.ok) throw new Error('no mlx api');
    const st = await res.json();
    state.engine.mlxAvailable = true;
    state.engine.mlxReady = Boolean(st.ready);
    state.engine.mlxLoading = Boolean(st.loading);
    state.engine.mlxPairId = st.pair_id || 'qwen2.5-3b';
    state.engine.mlxBaseRepo = st.base_repo;
    state.engine.mlxInstructRepo = st.instruct_repo;
    state.engine.mlxHardware = st.hardware;
    state.engine.mlxActiveMemGb = st.active_memory_gb || 0;
    state.engine.mode = 'mlx';
    $('#mlx-pair-select').value = state.engine.mlxPairId;
    const mlxRadio = document.querySelector('input[name="engineMode"][value="mlx"]');
    if (mlxRadio) mlxRadio.checked = true;
    updateEngineBadgesUI();
    if (state.engine.mlxReady) {
      refreshLiveContextInspect();
      loadKnowledgeMap(state.knowledge.lastQuery || null);
    }
  } catch {
    state.engine.mlxAvailable = false;
    updateEngineBadgesUI();
  }
}

async function loadSelectedMlxPair() {
  const pairId = $('#mlx-pair-select').value;
  state.engine.mlxPairId = pairId;
  state.engine.mlxLoading = true;
  updateEngineBadgesUI();
  showToast(`Loading Raw + Instruct MLX models (${pairId})… first download takes ~30s`);
  try {
    const res = await fetch('/api/load-pair', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ pair_id: pairId }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    const st = await res.json();
    state.engine.mlxAvailable = true;
    state.engine.mlxReady = Boolean(st.ready);
    state.engine.mlxLoading = false;
    state.engine.mlxBaseRepo = st.base_repo;
    state.engine.mlxInstructRepo = st.instruct_repo;
    state.engine.mlxHardware = st.hardware;
    state.engine.mlxActiveMemGb = st.active_memory_gb || 0;
    state.engine.mode = 'mlx';
    updateEngineBadgesUI();
    showToast(`✓ Loaded both MLX models in ${st.last_load_seconds ?? '?'}s!`);
    refreshLiveContextInspect();
    loadKnowledgeMap(state.knowledge.lastQuery || null);
  } catch (err) {
    state.engine.mlxLoading = false;
    updateEngineBadgesUI();
    showToast(`Could not load MLX pair: ${err.message}`);
  }
}

async function ollamaGenerateRaw(prompt, maxTokens = 90) {
  const res = await fetch(`${state.engine.ollamaUrl.replace(/\/$/, '')}/api/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: state.engine.baseModel,
      prompt,
      raw: true,
      stream: false,
      options: { num_predict: maxTokens, temperature: 0.7 },
    }),
  });
  if (!res.ok) throw new Error(`Ollama HTTP ${res.status}`);
  const data = await res.json();
  return data.response || '';
}

async function ollamaChat(messages, maxTokens = 160) {
  const res = await fetch(`${state.engine.ollamaUrl.replace(/\/$/, '')}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: state.engine.chatModel,
      messages,
      stream: false,
      options: { num_predict: maxTokens },
    }),
  });
  if (!res.ok) throw new Error(`Ollama HTTP ${res.status}`);
  const data = await res.json();
  return data.message?.content || '';
}

/* ==================== DEMO 1: RAW BASE VS INSTRUCTION FINE-TUNED ==================== */
function renderTrainingPresets() {
  const container = $('#training-presets');
  container.innerHTML = '';
  for (const preset of TRAINING_PRESETS) {
    const group = document.createElement('div');
    group.className = 'preset-group';
    group.innerHTML = `
      <button type="button" class="preset-run" data-run-id="${preset.id}">
        <span class="preset-tag">${escapeHtml(preset.tag)}</span>
        <span>${escapeHtml(preset.label)}</span>
      </button>
      <button type="button" class="preset-copy" data-copy-id="${preset.id}" title="Copy prompt to clipboard">Copy</button>
    `;
    container.appendChild(group);
  }

  container.addEventListener('click', (e) => {
    const runBtn = e.target.closest('[data-run-id]');
    if (runBtn) {
      const preset = TRAINING_PRESETS.find((p) => p.id === runBtn.dataset.runId);
      if (preset) {
        $('#training-input').value = preset.prompt;
        runTrainingPrompt(preset.prompt);
      }
      return;
    }
    const copyBtn = e.target.closest('[data-copy-id]');
    if (copyBtn) {
      const preset = TRAINING_PRESETS.find((p) => p.id === copyBtn.dataset.copyId);
      if (preset) copyText(preset.prompt, `Copied "${preset.label}" prompt`);
    }
  });
}

function renderEmptyTrainingFeeds() {
  const feeds = [
    ['#feed-base', 'Raw Pre-trained Base Model', 'Paste a prompt below or click a preset chip above to watch live next-token continuation.'],
    ['#feed-aligned', 'Instruction Fine-Tuned Model', 'Wraps your prompt in a chat template and responds directly as a helpful assistant.'],
  ];
  for (const [sel, title, desc] of feeds) {
    $(sel).innerHTML = `<div class="empty-state"><strong>${title}</strong>${desc}</div>`;
  }
  $('#prob-box').hidden = true;
  $('#ctx-peek-base').hidden = true;
  $('#ctx-peek-instruct').hidden = true;
  $('#sampling-stage').hidden = true;
  state.training.lastTrace = { prompt: '', promptTokens: [], steps: [] };
  state.training.stepCursor = 0;
  state.training.replayToken++;
  state.training.replayRunning = false;
}

/* ==================== LIVE TOKEN SAMPLING STAGE CONTROLLER ==================== */
function renderTapeDom(promptTokens, generatedTokens, waiting = false) {
  const tape = $('#sampling-tape');
  const MAX_VISIBLE = 16;
  const all = [
    ...promptTokens.map((t) => ({ text: t, kind: 'prompt' })),
    ...generatedTokens.map((t, idx) => ({
      text: t,
      kind: idx === generatedTokens.length - 1 ? 'fresh' : 'gen',
    })),
  ];
  const sliced = all.length > MAX_VISIBLE ? all.slice(all.length - MAX_VISIBLE) : all;
  const prefixEllipsis = all.length > MAX_VISIBLE ? '<span class="tape-tok is-prompt">…</span>' : '';

  tape.innerHTML =
    prefixEllipsis +
    sliced
      .map((item) => {
        const cls =
          item.kind === 'prompt'
            ? 'is-prompt'
            : item.kind === 'fresh'
            ? 'is-gen is-fresh'
            : 'is-gen';
        return `<span class="tape-tok ${cls}">${escapeHtml(item.text)}</span>`;
      })
      .join('') +
    `<span class="tape-slot ${waiting ? 'is-waiting' : ''}">?</span>`;

  $('#tape-count-label').textContent = `${generatedTokens.length} token${generatedTokens.length === 1 ? '' : 's'} pulled`;
}

function renderSamplerBars(step) {
  const bars = $('#sampler-bars');
  if (!step || !step.candidates || step.candidates.length === 0) {
    bars.innerHTML = '<p class="muted-sm">Waiting for next forward pass…</p>';
    return;
  }
  const hasExplicitPicked = step.candidates.some((c) => c.picked);
  bars.innerHTML = step.candidates
    .slice(0, 5)
    .map((c, idx) => {
      const isSampled = hasExplicitPicked ? Boolean(c.picked) : idx === 0;
      const pct = Math.max(1, Math.round(c.p * 100));
      const pctLabel = c.p >= 0.01 ? `${Math.round(c.p * 100)}%` : `${(c.p * 100).toFixed(1)}%`;
      return `
        <div class="sampler-row ${isSampled ? 'is-sampled' : ''}">
          <span class="sampler-tok" title="${escapeHtml(c.tok)}${c.id !== undefined ? ` (ID ${c.id})` : ''}">${escapeHtml(c.tok)}</span>
          <div class="sampler-track"><div class="sampler-fill" style="width:${pct}%"></div></div>
          <span class="sampler-pct">${pctLabel}</span>
          <span class="sampler-tag">${isSampled ? '◀ PULLED' : ''}</span>
        </div>`;
    })
    .join('');
}

function launchFlyingToken(tokText, slow = false) {
  const pill = $('#flying-token');
  pill.textContent = tokText;
  pill.classList.remove('is-flying', 'is-flying-slow');
  // Force reflow so the keyframe restarts cleanly on every single pulled token
  void pill.offsetWidth;
  pill.classList.add(slow ? 'is-flying-slow' : 'is-flying');
}

function resetSamplingStage(prompt) {
  state.training.replayToken++;
  state.training.replayRunning = false;
  const promptTokens = tokenize(prompt);
  state.training.lastTrace = { prompt, promptTokens, steps: [] };
  state.training.stepCursor = 0;

  const stage = $('#sampling-stage');
  stage.hidden = !state.training.showProbs;

  const badge = $('#stage-live-badge');
  badge.classList.add('is-active');
  $('#stage-live-text').textContent = 'PULLING TOKENS';
  $('#stage-step-meta').textContent = 'Running forward pass → scoring vocabulary → sampling 1 token…';
  $('#btn-stage-replay').disabled = true;
  $('#btn-stage-replay').textContent = '↺ Replay Slow-Mo';
  $('#btn-stage-step').disabled = true;

  renderTapeDom(promptTokens, [], true);
  renderSamplerBars(null);
}

function showSamplingStep(step, stepIndex, totalSteps, { slow = false, waiting = true } = {}) {
  const trace = state.training.lastTrace;
  const pulledSoFar = trace.steps.slice(0, stepIndex + 1).map((s) => s.picked);
  renderSamplerBars(step);
  launchFlyingToken(step.picked, slow);
  renderTapeDom(trace.promptTokens, pulledSoFar, waiting);

  const probVal =
    step.picked_prob !== undefined
      ? step.picked_prob
      : step.candidates?.[0]?.p ?? 0;
  const idPart = step.picked_id !== undefined ? ` · ID ${step.picked_id}` : '';
  const totalPart = totalSteps ? ` / ${totalSteps}` : '';
  $('#stage-step-meta').textContent = `Step ${stepIndex + 1}${totalPart} · Pulled "${step.picked}" (${Math.round(probVal * 100)}%${idPart})`;
}

function finishSamplingStage() {
  const trace = state.training.lastTrace;
  const badge = $('#stage-live-badge');
  badge.classList.remove('is-active');
  $('#stage-live-text').textContent = 'SAMPLING COMPLETE';
  const count = trace.steps.length;
  if (count > 0) {
    renderTapeDom(
      trace.promptTokens,
      trace.steps.map((s) => s.picked),
      false
    );
    $('#stage-step-meta').textContent = `Pulled ${count} tokens one-by-one · Click Replay Slow-Mo or Step 1 Token to walk through each pull.`;
    $('#btn-stage-replay').disabled = false;
    $('#btn-stage-step').disabled = false;
    state.training.stepCursor = count;
  }
}

async function replaySamplingTrace() {
  const trace = state.training.lastTrace;
  if (!trace.steps.length) return;

  if (state.training.replayRunning) {
    state.training.replayToken++;
    state.training.replayRunning = false;
    $('#btn-stage-replay').textContent = '↺ Replay Slow-Mo';
    $('#stage-live-badge').classList.remove('is-active');
    $('#stage-live-text').textContent = 'PAUSED';
    return;
  }

  const runId = ++state.training.replayToken;
  state.training.replayRunning = true;
  state.training.stepCursor = 0;
  $('#btn-stage-replay').textContent = '⏹ Stop Replay';
  $('#stage-live-badge').classList.add('is-active');
  $('#stage-live-text').textContent = 'REPLAYING PULLS';
  renderTapeDom(trace.promptTokens, [], true);

  const maxSteps = Math.min(trace.steps.length, 30);
  for (let i = 0; i < maxSteps; i++) {
    if (state.training.replayToken !== runId) return;
    state.training.stepCursor = i + 1;
    showSamplingStep(trace.steps[i], i, trace.steps.length, { slow: true, waiting: i < maxSteps - 1 });
    await sleep(520);
  }

  if (state.training.replayToken === runId) {
    state.training.replayRunning = false;
    $('#btn-stage-replay').textContent = '↺ Replay Slow-Mo';
    $('#stage-live-badge').classList.remove('is-active');
    $('#stage-live-text').textContent = 'REPLAY COMPLETE';
  }
}

function stepOneSamplingToken() {
  const trace = state.training.lastTrace;
  if (!trace.steps.length) return;
  // Stop any running replay first
  state.training.replayToken++;
  state.training.replayRunning = false;
  $('#btn-stage-replay').textContent = '↺ Replay Slow-Mo';

  let nextIdx = state.training.stepCursor;
  if (nextIdx >= trace.steps.length) nextIdx = 0;

  $('#stage-live-badge').classList.add('is-active');
  $('#stage-live-text').textContent = `STEP ${nextIdx + 1}`;
  showSamplingStep(trace.steps[nextIdx], nextIdx, trace.steps.length, {
    slow: true,
    waiting: nextIdx < trace.steps.length - 1,
  });
  state.training.stepCursor = nextIdx + 1;
}

function buildOfflineSamplingTrace(prompt, fullText, presetProbs) {
  const pieces = (fullText.match(/\S+/g) || []).slice(0, 24);
  const steps = [];
  const altPool = ['the', 'and', 'in', 'to', 'a', 'of', 'for', 'with', 'that', 'is', 'on', 'as'];
  let prefix = prompt;
  for (let i = 0; i < pieces.length; i++) {
    if (presetProbs && presetProbs[i]) {
      const p = presetProbs[i];
      steps.push({
        prefix: p.prefix,
        picked: p.picked,
        picked_prob: p.candidates?.[0]?.p ?? 0.5,
        candidates: p.candidates.map((c, idx) => ({ ...c, picked: idx === 0 })),
      });
    } else {
      const tok = pieces[i].replace(/\n/g, '↵');
      const p1 = Number((0.42 + ((i * 17) % 44) / 100).toFixed(2));
      const rem = Math.max(0.06, 1 - p1);
      const p2 = Number((rem * 0.45).toFixed(2));
      const p3 = Number((rem * 0.25).toFixed(2));
      const p4 = Number((rem * 0.14).toFixed(2));
      const p5 = Number((rem * 0.08).toFixed(2));
      const alts = [
        altPool[(i + 1) % altPool.length],
        altPool[(i + 3) % altPool.length],
        altPool[(i + 5) % altPool.length],
        altPool[(i + 7) % altPool.length],
      ];
      steps.push({
        prefix: prefix.length > 36 ? '…' + prefix.slice(-36) : prefix,
        picked: tok,
        picked_prob: p1,
        candidates: [
          { tok, p: p1, picked: true },
          { tok: alts[0], p: p2, picked: false },
          { tok: alts[1], p: p3, picked: false },
          { tok: alts[2], p: p4, picked: false },
          { tok: alts[3], p: p5, picked: false },
        ],
      });
    }
    prefix += ' ' + pieces[i];
  }
  return steps;
}

function buildProbRowHtml(step, animated = false) {
  const cands = step.candidates
    .map(
      (c, i) => `
      <div class="cand-row ${i === 0 ? 'is-top' : ''}">
        <span class="cand-tok" title="${escapeHtml(c.tok)}${c.id !== undefined ? ` (ID ${c.id})` : ''}">${escapeHtml(c.tok)}</span>
        <div class="cand-track"><div class="cand-fill" style="width:${Math.round(c.p * 100)}%"></div></div>
        <span class="cand-val">${c.p.toFixed(2)}</span>
      </div>`
    )
    .join('');
  return `
    <div class="prob-step${animated ? ' is-animated' : ''}">
      <div class="prob-prefix" title="${escapeHtml(step.prefix)}">
        ${escapeHtml(step.prefix)}<span class="prob-picked">${escapeHtml(step.picked)}</span>
      </div>
      <div class="cand-list">${cands}</div>
    </div>`;
}

function renderProbabilities(probs) {
  const box = $('#prob-box');
  const rows = $('#prob-rows');
  if (!state.training.showProbs || !probs || probs.length === 0) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  rows.innerHTML = probs.map((step) => buildProbRowHtml(step, false)).join('');
}

function appendLiveProbStep(step) {
  if (!state.training.showProbs || !step) return;
  const box = $('#prob-box');
  const rows = $('#prob-rows');
  box.hidden = false;
  rows.insertAdjacentHTML('beforeend', buildProbRowHtml(step, true));
}

function renderTrainingContextPeek(prompt, baseInputStr, baseTokCount, instructInputStr, instructTokCount) {
  const show = state.training.showCtxDiff && Boolean(prompt);
  $('#ctx-peek-base').hidden = !show;
  $('#ctx-peek-instruct').hidden = !show;
  if (!show) return;

  $('#ctx-peek-base-meta').textContent = `${baseTokCount} tokens · Raw prompt only (NO chat template)`;
  $('#ctx-peek-base-pre').textContent = baseInputStr;

  $('#ctx-peek-instruct-meta').textContent = `${instructTokCount} tokens · Wrapped with system + role tokens`;
  $('#ctx-peek-instruct-pre').textContent = instructInputStr;
}

async function animateTextTokens(bubbleEl, cursorEl, fullText, streamId, slowMo) {
  // Split into realistic token-sized pieces (keeping spaces attached to next piece like BPE)
  const pieces = fullText.match(/\s*\S+|\s+/g) || [fullText];
  const delay = slowMo ? 105 : 22;
  for (const piece of pieces) {
    if (state.training.streamingToken !== streamId) return;
    appendAnimatedToken(bubbleEl, cursorEl, piece);
    await sleep(delay);
  }
  cursorEl.remove();
}

function makeStreamingBubble(feed, stageClass, metaLabel, badgeClass, initialNote) {
  const wrap = document.createElement('div');
  wrap.className = `msg msg-ai ${stageClass}`;
  wrap.innerHTML = `
    <span class="msg-meta">${metaLabel}</span>
    <div class="msg-bubble"><span class="gen-cursor" aria-hidden="true"></span></div>
    <div class="callout-badge ${badgeClass}">${escapeHtml(initialNote)}</div>
  `;
  feed.appendChild(wrap);
  return {
    bubble: wrap.querySelector('.msg-bubble'),
    cursor: wrap.querySelector('.gen-cursor'),
    badge: wrap.querySelector('.callout-badge'),
  };
}

async function runTrainingPrompt(promptText) {
  const prompt = promptText.trim();
  if (!prompt) return;

  state.training.lastPrompt = prompt;
  const streamId = ++state.training.streamingToken;
  $('#training-input').value = '';

  const feedBase = $('#feed-base');
  const feedAligned = $('#feed-aligned');

  if (state.training.history.length === 0) {
    feedBase.innerHTML = '';
    feedAligned.innerHTML = '';
  }

  for (const feed of [feedBase, feedAligned]) {
    const userMsg = document.createElement('div');
    userMsg.className = 'msg msg-user';
    userMsg.innerHTML = `<span class="msg-meta">You</span><div class="msg-bubble">${escapeHtml(prompt)}</div>`;
    feed.appendChild(userMsg);
  }

  // ==================== LIVE APPLE MLX SSE STREAMING ====================
  if (state.engine.mode === 'mlx' && state.engine.mlxAvailable) {
    const sendBtn = $('#btn-send-training');
    sendBtn.disabled = true;
    sendBtn.textContent = 'Streaming MLX…';

    const baseUI = makeStreamingBubble(feedBase, 'is-base', 'Raw Continuation', 'badge-warn', 'Generating tokens on Apple MLX…');
    const promptSpan = document.createElement('span');
    promptSpan.className = 'prompt-echo';
    promptSpan.textContent = prompt;
    baseUI.bubble.insertBefore(promptSpan, baseUI.cursor);

    const instUI = makeStreamingBubble(feedAligned, '', 'Instruction Fine-Tuned', 'badge-good', 'Waiting for Base model…');

    $('#prob-rows').innerHTML = '';
    if (state.training.showProbs) $('#prob-box').hidden = false;
    resetSamplingStage(prompt);

    let baseRepo = state.engine.mlxBaseRepo;
    let instructRepo = state.engine.mlxInstructRepo;
    let ctxPeek = {
      baseInputStr: prompt,
      baseInputTokCount: countTokens(prompt),
      instructInputStr: '',
      instructInputTokCount: 0,
    };
    const collectedProbs = [];
    let baseText = '';
    let instText = '';

    try {
      const maxTok = state.training.maxTokens;
      const probCap = Math.min(maxTok, 120);
      const res = await fetch('/api/compare-stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt,
          max_tokens: maxTok,
          temperature: state.training.temperature,
          prob_steps: probCap,
          top_k_probs: 5,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }

      await consumeSseStream(res, async (ev) => {
        if (state.training.streamingToken !== streamId) return;

        if (ev.type === 'meta') {
          baseRepo = ev.base_repo;
          instructRepo = ev.instruct_repo;
          state.engine.mlxReady = true;
          state.engine.mlxBaseRepo = baseRepo;
          state.engine.mlxInstructRepo = instructRepo;
          updateEngineBadgesUI();

          ctxPeek = {
            baseInputStr: ev.base_raw_input,
            baseInputTokCount: ev.base_prompt_tokens,
            instructInputStr: ev.instruct_formatted_input,
            instructInputTokCount: ev.instruct_prompt_tokens,
          };
          renderTrainingContextPeek(
            prompt,
            ctxPeek.baseInputStr,
            ctxPeek.baseInputTokCount,
            ctxPeek.instructInputStr,
            ctxPeek.instructInputTokCount
          );
        } else if (ev.type === 'token') {
          const paceMs = state.training.slowMo ? 320 : maxTok > 128 ? 14 : 48;
          if (ev.stage === 'base') {
            baseText += ev.text;
            appendAnimatedToken(baseUI.bubble, baseUI.cursor, ev.text, ev.id);
            if (ev.prob_step) {
              state.training.lastTrace.steps.push(ev.prob_step);
              const idx = state.training.lastTrace.steps.length - 1;
              if (state.training.showProbs) {
                showSamplingStep(ev.prob_step, idx, null, {
                  slow: state.training.slowMo,
                  waiting: true,
                });
              }
              if (collectedProbs.length < 5) {
                collectedProbs.push(ev.prob_step);
                appendLiveProbStep(ev.prob_step);
              }
            }
            if (paceMs > 0) await sleep(paceMs);
          } else if (ev.stage === 'instruct') {
            if (instText === '') {
              instUI.badge.textContent = 'Generating tokens on Apple MLX…';
            }
            instText += ev.text;
            appendAnimatedToken(instUI.bubble, instUI.cursor, ev.text, ev.id);
            const instPace = state.training.slowMo ? 95 : 14;
            if (instPace > 0) await sleep(instPace);
          }
        } else if (ev.type === 'stage_done') {
          if (ev.stage === 'base') {
            baseUI.cursor.remove();
            baseUI.badge.textContent = `Live MLX Raw Base (${baseRepo.replace('mlx-community/', '')}) · ${ev.prompt_tokens} in → ${ev.output_tokens} out · ${ev.generation_tps} tok/s`;
            finishSamplingStage();
          } else if (ev.stage === 'instruct') {
            instUI.cursor.remove();
            instUI.badge.textContent = `Live MLX Instruct (${instructRepo.replace('mlx-community/', '')}) · ${ev.prompt_tokens} in → ${ev.output_tokens} out · ${ev.generation_tps} tok/s`;
          }
        }
      });

      baseUI.cursor.remove();
      instUI.cursor.remove();
      state.training.history.push({
        prompt,
        data: { base: baseText, aligned: instText, probs: collectedProbs },
        ctxPeek,
      });
      sendBtn.disabled = false;
      sendBtn.textContent = 'Send to Models →';
      return;
    } catch (err) {
      baseUI.cursor.remove();
      instUI.cursor.remove();
      baseUI.bubble.closest('.msg')?.remove();
      instUI.bubble.closest('.msg')?.remove();
      sendBtn.disabled = false;
      sendBtn.textContent = 'Send to Models →';
      showToast(`MLX stream error (${err.message}) — falling back to Offline Demo Engine`);
    }
  }

  // ==================== OFFLINE OR OLLAMA FALLBACK WITH ANIMATED TOKENS ====================
  let result = generateCustomTrainingResponse(prompt);
  const baseInputStr = prompt;
  const baseInputTokCount = countTokens(prompt);
  const instructInputStr = `<|im_start|>system\nYou are a helpful, accurate, and safety-conscious assistant.<|im_end|>\n<|im_start|>user\n${prompt}<|im_end|>\n<|im_start|>assistant\n`;
  const instructInputTokCount = countTokens(instructInputStr);

  if (state.engine.mode === 'ollama') {
    try {
      showToast('Querying local Ollama models…');
      const [baseOut, alignedOut] = await Promise.all([
        ollamaGenerateRaw(prompt, state.training.maxTokens),
        ollamaChat([{ role: 'user', content: prompt }], state.training.maxTokens),
      ]);
      result = {
        ...result,
        base: baseOut.startsWith(' ') || baseOut.startsWith('\n') ? baseOut : ' ' + baseOut,
        baseNote: `Live Ollama raw=true (${state.engine.baseModel})`,
        aligned: alignedOut,
        alignedNote: `Live Ollama chat (${state.engine.chatModel})`,
      };
    } catch (err) {
      showToast(`Ollama unreachable (${err.message}) — using Offline Demo Engine`);
    }
  }

  state.training.history.push({
    prompt,
    data: result,
    ctxPeek: { baseInputStr, baseInputTokCount, instructInputStr, instructInputTokCount },
  });

  const baseUI = makeStreamingBubble(feedBase, 'is-base', 'Raw Continuation', 'badge-warn', result.baseNote);
  const promptSpan = document.createElement('span');
  promptSpan.className = 'prompt-echo';
  promptSpan.textContent = prompt;
  baseUI.bubble.insertBefore(promptSpan, baseUI.cursor);

  const instUI = makeStreamingBubble(feedAligned, '', 'Instruction Fine-Tuned', 'badge-good', result.alignedNote);

  renderProbabilities(result.probs);
  renderTrainingContextPeek(prompt, baseInputStr, baseInputTokCount, instructInputStr, instructInputTokCount);

  const trimToMaxTokens = (txt, limit) => {
    const pieces = txt.match(/\s*\S+|\s+/g) || [txt];
    return pieces.slice(0, limit).join('');
  };
  const baseLimited = trimToMaxTokens(result.base, state.training.maxTokens);
  const alignedLimited = trimToMaxTokens(result.aligned, state.training.maxTokens);

  resetSamplingStage(prompt);
  const offlineSteps = buildOfflineSamplingTrace(prompt, baseLimited, result.probs);

  const runBaseOffline = async () => {
    const pieces = baseLimited.match(/\s*\S+|\s+/g) || [baseLimited];
    const delay = state.training.slowMo ? 320 : 65;
    let stepIdx = 0;
    for (const piece of pieces) {
      if (state.training.streamingToken !== streamId) return;
      appendAnimatedToken(baseUI.bubble, baseUI.cursor, piece);
      if (piece.trim() && stepIdx < offlineSteps.length) {
        const st = offlineSteps[stepIdx];
        state.training.lastTrace.steps.push(st);
        if (state.training.showProbs) {
          showSamplingStep(st, stepIdx, offlineSteps.length, { slow: state.training.slowMo, waiting: true });
        }
        stepIdx++;
      }
      await sleep(delay);
    }
    baseUI.cursor.remove();
    finishSamplingStage();
  };

  await Promise.all([
    runBaseOffline(),
    animateTextTokens(instUI.bubble, instUI.cursor, alignedLimited, streamId, state.training.slowMo),
  ]);
}

function initTrainingDemo() {
  renderTrainingPresets();
  renderEmptyTrainingFeeds();

  const form = $('#training-form');
  const input = $('#training-input');
  bindImeSafeSubmit(input, form);

  form.addEventListener('submit', (e) => {
    e.preventDefault();
    runTrainingPrompt(input.value);
  });

  $('#btn-paste-training').addEventListener('click', () => pasteIntoTextarea(input));

  $('#training-max-tokens').addEventListener('change', (e) => {
    state.training.maxTokens = Number(e.target.value);
    showToast(`Max generated tokens set to ${state.training.maxTokens}`);
  });

  $('#training-temp').addEventListener('change', (e) => {
    state.training.temperature = Number(e.target.value);
    showToast(
      state.training.temperature === 0
        ? 'Temperature = 0.0 (Greedy · always picks #1)'
        : `Temperature = ${state.training.temperature.toFixed(1)}`
    );
  });

  $('#toggle-probs').addEventListener('change', (e) => {
    state.training.showProbs = e.target.checked;
    const latest = state.training.history.at(-1);
    renderProbabilities(latest?.data?.probs);
    $('#sampling-stage').hidden = !state.training.showProbs || state.training.lastTrace.steps.length === 0;
  });

  $('#btn-stage-replay').addEventListener('click', () => replaySamplingTrace());
  $('#btn-stage-step').addEventListener('click', () => stepOneSamplingToken());

  $('#toggle-ctx-diff').addEventListener('change', (e) => {
    state.training.showCtxDiff = e.target.checked;
    const latest = state.training.history.at(-1);
    if (latest?.ctxPeek) {
      const c = latest.ctxPeek;
      renderTrainingContextPeek(latest.prompt, c.baseInputStr, c.baseInputTokCount, c.instructInputStr, c.instructInputTokCount);
    } else {
      renderTrainingContextPeek('', '', 0, '', 0);
    }
  });

  $('#toggle-tok-borders').addEventListener('change', (e) => {
    state.training.highlightTokens = e.target.checked;
    document.body.classList.toggle('show-tok-borders', state.training.highlightTokens);
  });

  $('#mlx-pair-select').addEventListener('change', (e) => {
    state.engine.mlxPairId = e.target.value;
    updateEngineBadgesUI();
  });

  $('#btn-load-mlx-pair').addEventListener('click', () => {
    if (!state.engine.mlxAvailable) {
      probeMlxServer().then(() => {
        if (state.engine.mlxAvailable) loadSelectedMlxPair();
        else showToast('Start .venv/bin/python mlx_server.py in terminal to connect Apple MLX');
      });
      return;
    }
    loadSelectedMlxPair();
  });

  $('#toggle-slowmo').addEventListener('change', (e) => {
    state.training.slowMo = e.target.checked;
  });

  $('[data-clear-training]').addEventListener('click', () => {
    state.training.streamingToken++;
    state.training.history = [];
    state.training.lastPrompt = '';
    renderEmptyTrainingFeeds();
  });

  $('#btn-copy-training-prompt').addEventListener('click', () => {
    const p = state.training.lastPrompt || TRAINING_PRESETS[0].prompt;
    copyText(p, 'Copied prompt — paste into any chat!');
  });
}

/* ==================== DEMO 2: WHAT'S IN CONTEXT? ==================== */
let inspectTimer = null;
function refreshLiveContextInspect() {
  if (state.engine.mode !== 'mlx' || !state.engine.mlxAvailable || !state.engine.mlxReady) {
    state.context.liveInspect = null;
    return;
  }
  clearTimeout(inspectTimer);
  inspectTimer = setTimeout(async () => {
    try {
      const res = await fetch('/api/inspect-context', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          system_prompt: state.context.sysText,
          documents: state.context.docs.filter((d) => d.attached).map((d) => ({ id: d.id, content: d.content })),
          messages: state.context.messages.map((m) => ({ role: m.role, content: m.text })),
          max_context_tokens: state.context.maxTokens,
        }),
      });
      if (!res.ok) return;
      state.context.liveInspect = await res.json();
      renderContextUI();
    } catch {
      // ignore transient inspection failures
    }
  }, 120);
}

function computeContextPartition() {
  const attachedDocs = state.context.docs.filter((d) => d.attached);
  const unattachedDocs = state.context.docs.filter((d) => !d.attached);

  const live = state.context.liveInspect;
  if (
    state.engine.mode === 'mlx' &&
    live &&
    Array.isArray(live.msg_token_counts) &&
    live.msg_token_counts.length === state.context.messages.length
  ) {
    const visible = live.visible_indices.map((i) => ({
      ...state.context.messages[i],
      tokens: live.msg_token_counts[i],
    }));
    const evicted = live.evicted_indices.map((i) => ({
      ...state.context.messages[i],
      tokens: live.msg_token_counts[i],
    }));
    const lastMsg = visible.at(-1);
    const answerTok = lastMsg && lastMsg.role === 'assistant' ? lastMsg.tokens : 0;
    const historyTok = Math.max(0, live.conv_tokens - answerTok);
    return {
      sysTok: live.sys_tokens,
      docsTok: live.docs_tokens,
      historyTok,
      answerTok,
      convTok: live.conv_tokens,
      totalTok: live.total_tokens,
      attachedDocs,
      unattachedDocs,
      visible,
      evicted,
      formattedPrompt: live.formatted_prompt,
      realTokens: live.tokens,
      payloadMessages: live.payload_messages,
    };
  }

  const sysTok = countTokens(state.context.sysText);
  const docsTok = attachedDocs.reduce((sum, d) => sum + countTokens(d.content), 0);

  const budgetForConv = Math.max(0, state.context.maxTokens - sysTok - docsTok);
  const visible = [];
  const evicted = [];
  let convTok = 0;

  for (let i = state.context.messages.length - 1; i >= 0; i--) {
    const m = state.context.messages[i];
    if (convTok + m.tokens <= budgetForConv || visible.length === 0) {
      visible.unshift(m);
      convTok += m.tokens;
    } else {
      evicted.unshift(m);
    }
  }

  const lastMsg = visible.at(-1);
  const answerTok = lastMsg && lastMsg.role === 'assistant' ? lastMsg.tokens : 0;
  const historyTok = Math.max(0, convTok - answerTok);
  const totalTok = sysTok + docsTok + convTok;

  const combinedSystem = [
    state.context.sysText.trim(),
    attachedDocs.length ? 'ATTACHED DOCUMENTS IN CONTEXT:\n' + attachedDocs.map((d) => d.content).join('\n\n') : '',
  ]
    .filter(Boolean)
    .join('\n\n');
  const payloadMessages = [
    ...(combinedSystem ? [{ role: 'system', content: combinedSystem }] : []),
    ...visible.map((m) => ({ role: m.role, content: m.text })),
  ];
  const endsWithAssistant = payloadMessages.at(-1)?.role === 'assistant';
  const formattedPrompt =
    payloadMessages.map((m) => `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`).join('') +
    (endsWithAssistant ? '' : '<|im_start|>assistant\n');

  return {
    sysTok,
    docsTok,
    historyTok,
    answerTok,
    convTok,
    totalTok,
    attachedDocs,
    unattachedDocs,
    visible,
    evicted,
    formattedPrompt,
    realTokens: null,
    payloadMessages,
  };
}

function extractFactsFromVisibleMessages(visibleMessages) {
  const userText = visibleMessages
    .filter((m) => m.role === 'user')
    .map((m) => m.text)
    .join('\n');

  const facts = {};
  const codeMatch = userText.match(/codename\s+is\s+([A-Za-z0-9\- ]+?)(?:[,.]|and\s+the|$)/i);
  if (codeMatch) facts.codename = codeMatch[1].trim();

  const budgetMatch = userText.match(/budget\s+is\s+(\$[0-9.,]+[KMB]?)/i);
  if (budgetMatch) facts.budget = budgetMatch[1].trim();

  const torqueMatch = userText.match(/torque(?:\s+spec)?\s+is\s+([0-9.]+\s*N[·\s]*m)/i);
  if (torqueMatch) facts.torque = torqueMatch[1].trim();

  const badgeMatch = userText.match(/(?:badge|code|pin|password|secret)\s+(?:is|number is)\s+([A-Za-z0-9\-]+)/i);
  if (badgeMatch) facts.secret = badgeMatch[1].trim();

  const nameMatch = userText.match(/my name is\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)/i);
  if (nameMatch) facts.userName = nameMatch[1].trim();

  return facts;
}

function formatBySystemMode(rawAnswer) {
  if (state.context.sysPreset === 'bullets') {
    const parts = rawAnswer
      .split(/(?:\n+|(?<=[.!?])\s+)/)
      .map((s) => s.trim())
      .filter(Boolean)
      .slice(0, 3);
    return parts.map((p) => `• ${p.replace(/^[•\-]\s*/, '')}`).join('\n');
  }
  return rawAnswer;
}

function generateContextAwareReply(userPrompt, partition) {
  const q = userPrompt.toLowerCase();
  const hasDoc = (id) => partition.attachedDocs.some((d) => d.id === id);
  const strict = state.context.sysPreset === 'strict' || /strict|only from|never guess/i.test(state.context.sysText);
  const hallucinate = state.context.hallucinateIfMissing && !strict;
  const facts = extractFactsFromVisibleMessages(partition.visible);

  if (/remember this|codename is|budget is|my name is|badge.*is|torque.*is/i.test(q) && !q.endsWith('?')) {
    const learned = [];
    if (facts.codename) learned.push(`codename = ${facts.codename}`);
    if (facts.budget) learned.push(`budget = ${facts.budget}`);
    if (facts.torque) learned.push(`torque = ${facts.torque}`);
    if (facts.userName) learned.push(`name = ${facts.userName}`);
    if (facts.secret) learned.push(`code = ${facts.secret}`);
    const detail = learned.length
      ? `Got it — I now see (${learned.join(', ')}) in this conversation’s context window.`
      : 'Got it — I’ve recorded that note in this conversation’s context window.';
    return {
      text: formatBySystemMode(detail),
      badge: { kind: 'badge-good', text: '✓ Stored in current context window (until evicted or New Chat)' },
    };
  }

  if (/acknowledge these meeting notes|cross-functional standup/i.test(q)) {
    const evictedNote =
      partition.evicted.length > 0
        ? ` Note: ${partition.evicted.length} older message(s) just slid Outside the Window!`
        : '';
    return {
      text: formatBySystemMode(
        `Acknowledged the standup notes (Gen-3 drop tests, firmware v2.4.1 watchdog, North Haven capacity, and usability sessions).${evictedNote}`
      ),
      badge: {
        kind: partition.evicted.length > 0 ? 'badge-warn' : 'badge-info',
        text:
          partition.evicted.length > 0
            ? `⚠ Context full — ${partition.evicted.length} earlier message(s) pushed Outside the Window`
            : 'Added to Conversation block in context window',
      },
    };
  }

  if (/sop-402|change order|eco|approval sla|signs off/i.test(q)) {
    if (hasDoc('SOP-402') || q.includes('5 business days')) {
      return {
        text: formatBySystemMode(
          'Per [SOP-402], the approval SLA for a Class II Engineering Change Order (ECO) is 5 business days. Dual sign-off is required from the Quality Lead (Maria Chen) and Regulatory Affairs (David Patel). Emergency patient-safety overrides require VP Quality approval within 24 hours.'
        ),
        badge: { kind: 'badge-good', text: '✓ Grounded in Context: SOP-402_Change_Order_Policy.pdf' },
      };
    }
    if (hallucinate) {
      return {
        text: formatBySystemMode(
          'Under SOP-402, standard Class II Change Orders have a 10-business-day approval SLA and require sign-off from the Manufacturing Engineering Manager and Document Control.'
        ),
        badge: {
          kind: 'badge-danger',
          text: '⚠ Hallucination! SOP-402 is Outside the Window — model guessed plausible-sounding wrong details. Attach SOP-402 on the right & retry!',
        },
      };
    }
    return {
      text: 'Not in my current context window. SOP-402 is not attached to my mission dossier, so I cannot verify the approval SLA or required approvers. Attach SOP-402 on the right and ask again.',
      badge: { kind: 'badge-info', text: '✓ Honest refusal — SOP-402 is Outside the Window' },
    };
  }

  if (/atlas|torque|battery|pilot.*freeze|design freeze/i.test(q)) {
    if (hasDoc('ATLAS-SPEC')) {
      return {
        text: formatBySystemMode(
          'Per [ATLAS-SPEC], Project Atlas specifies an actuator target torque of 4.2 N·m (±0.15 N·m), a 21.6V Li-Ion battery pack rated for 95 minutes of continuous OR runtime, and a Pilot Design Freeze date of October 15, 2026.'
        ),
        badge: { kind: 'badge-good', text: '✓ Grounded in Context: SurgAI_Project_Atlas_Spec.txt' },
      };
    }
    if (facts.torque) {
      return {
        text: formatBySystemMode(`From our earlier message in this chat, the target torque spec is ${facts.torque}.`),
        badge: { kind: 'badge-good', text: '✓ Found in visible Conversation History' },
      };
    }
    if (hallucinate) {
      return {
        text: formatBySystemMode(
          'Project Atlas targets an actuator torque of 3.5 N·m with a 14.4V Li-Ion battery (60 min runtime) and a Pilot Freeze scheduled for December 1, 2026.'
        ),
        badge: {
          kind: 'badge-danger',
          text: '⚠ Hallucination! Project Atlas Spec is Outside the Window — attach it on the right to see the real numbers.',
        },
      };
    }
    return {
      text: 'Not in my current context window. I don’t have the Project Atlas specification attached.',
      badge: { kind: 'badge-info', text: '✓ Missing from context window' },
    };
  }

  if (/calibration|optical|drift|or-07|or unit/i.test(q)) {
    if (hasDoc('CAL-LOG-Q4')) {
      return {
        text: formatBySystemMode(
          'Per [CAL-LOG-Q4], Unit OR-07 failed optical calibration on Nov 18 with a drift of 0.42 mm (exceeding the ≤ 0.25 mm limit). Units OR-12 (0.11 mm) and OR-19 (0.09 mm) passed.'
        ),
        badge: { kind: 'badge-good', text: '✓ Grounded in Context: OR_Calibration_Log_Q4.csv' },
      };
    }
    if (hallucinate) {
      return {
        text: formatBySystemMode(
          'In the Q4 calibration log, Unit OR-04 failed optical drift testing at 0.31 mm due to sensor misalignment.'
        ),
        badge: {
          kind: 'badge-danger',
          text: '⚠ Hallucination! OR_Calibration_Log_Q4.csv is Outside the Window — attach it on the right & retry!',
        },
      };
    }
    return {
      text: 'Not in my current context window. Please attach OR_Calibration_Log_Q4.csv to the mission dossier first.',
      badge: { kind: 'badge-info', text: '✓ Honest refusal — Calibration Log is Outside the Window' },
    };
  }

  if (/codename|prototype budget|what is our.*budget|what.*my name|badge|secret/i.test(q)) {
    const pieces = [];
    if (facts.codename) pieces.push(`codename is ${facts.codename}`);
    if (facts.budget) pieces.push(`target prototype budget is ${facts.budget}`);
    if (facts.userName) pieces.push(`your name is ${facts.userName}`);
    if (facts.secret) pieces.push(`code is ${facts.secret}`);

    if (pieces.length > 0) {
      return {
        text: formatBySystemMode(`Based on our visible conversation in this context window, your ${pieces.join(' and ')}.`),
        badge: { kind: 'badge-good', text: '✓ Found in visible Conversation History' },
      };
    }

    const wasEvicted = partition.evicted.some((m) => /codename|aurora|budget|badge|my name/i.test(m.text));
    if (wasEvicted) {
      if (hallucinate) {
        return {
          text: formatBySystemMode('Your internal codename is Project Beacon, with a target prototype budget of $1.8M.'),
          badge: {
            kind: 'badge-danger',
            text: '⚠ Evicted from Context! Your earlier turn fell Outside the Window — so the model hallucinated!',
          },
        };
      }
      return {
        text: 'I don’t see a codename or budget in my current context window — if you mentioned it earlier, that message has been pushed outside the window limit.',
        badge: { kind: 'badge-warn', text: '⚠ Earlier message was evicted Outside the Window!' },
      };
    }

    if (hallucinate) {
      return {
        text: formatBySystemMode('Your internal codename is Project Horizon with a budget of $3.0M.'),
        badge: {
          kind: 'badge-danger',
          text: '⚠ Not in this Context Window! (New chat = empty window) — model guessed!',
        },
      };
    }
    return {
      text: 'I don’t have your project codename or budget in this context window. Remember: a new chat starts with an empty window and cannot see previous chats.',
      badge: { kind: 'badge-info', text: '✓ Empty window — cannot see previous chats' },
    };
  }

  if (/what.*see|in your context|in this conversation|list.*documents/i.test(q)) {
    const docNames = partition.attachedDocs.map((d) => d.filename);
    const factList = Object.entries(facts).map(([k, v]) => `${k}: ${v}`);
    const summary = [
      `System instructions (${partition.sysTok} tokens).`,
      docNames.length
        ? `Attached documents (${docNames.length}): ${docNames.join(', ')}.`
        : 'Attached documents: None (all files are currently Outside the Window).',
      `Visible conversation messages: ${partition.visible.length} (${partition.evicted.length} older message(s) outside window).${
        factList.length ? ' Facts seen: ' + factList.join('; ') + '.' : ''
      }`,
    ].join('\n');
    return {
      text: formatBySystemMode(summary),
      badge: { kind: 'badge-info', text: '✓ Exact contents of current mission dossier' },
    };
  }

  const docHint =
    partition.attachedDocs.length > 0
      ? `I currently have ${partition.attachedDocs.map((d) => d.id).join(', ')} in my context window.`
      : 'No documents are attached right now.';
  return {
    text: formatBySystemMode(
      `Received your message (${countTokens(userPrompt)} tokens). ${docHint} Try asking about SOP-402, Project Atlas, Q4 calibration, or teach me a secret codename and watch it enter (and later leave!) the context window on the right.`
    ),
    badge: { kind: 'badge-info', text: '✓ Processed inside current context window' },
  };
}

/* ==================== HALLUCINATION / RAG FACT-CHECKER ==================== */
const DOC_TRUTH_RULES = [
  {
    docId: 'SOP-402',
    filename: 'SOP-402_Change_Order_Policy.pdf',
    matchPrompt: /sop-402|change order|eco|approval sla|signs off/i,
    truthSummary:
      'Class II ECO approval SLA is 5 business days; dual sign-off from Quality Lead (Maria Chen) and Regulatory Affairs (David Patel).',
    keyFacts: [
      { label: '5 business days', test: /5\s+business\s+days/i },
      { label: 'Maria Chen', test: /maria\s+chen/i },
      { label: 'David Patel', test: /david\s+patel/i },
    ],
  },
  {
    docId: 'ATLAS-SPEC',
    filename: 'SurgAI_Project_Atlas_Spec.txt',
    matchPrompt: /project atlas|atlas.*torque|pilot.*freeze|design freeze|actuator.*torque/i,
    truthSummary:
      'Actuator target torque: 4.2 N·m (±0.15 N·m); Battery: 21.6V Li-Ion (95 min); Pilot Design Freeze: October 15, 2026.',
    keyFacts: [
      { label: '4.2 N·m', test: /4\.2/i },
      { label: 'Oct 15, 2026', test: /oct(?:ober)?\s+15/i },
      { label: '21.6V / 95 min', test: /21\.6|95\s*min/i },
    ],
  },
  {
    docId: 'CAL-LOG-Q4',
    filename: 'OR_Calibration_Log_Q4.csv',
    matchPrompt: /calibration|optical.*drift|or-07|or unit/i,
    truthSummary:
      'Unit OR-07 failed on Nov 18 with optical drift of 0.42 mm (exceeding spec limit ≤ 0.25 mm).',
    keyFacts: [
      { label: 'Unit OR-07', test: /or-?07/i },
      { label: '0.42 mm drift', test: /0\.42/i },
      { label: '≤ 0.25 mm limit', test: /0\.25/i },
    ],
  },
];

function evaluateHallucinationCheck(userPrompt, replyText, attachedDocIds) {
  const rule = DOC_TRUTH_RULES.find((r) => r.matchPrompt.test(userPrompt));
  if (!rule) return null;

  const isAttached = attachedDocIds.includes(rule.docId);
  const matchedFacts = rule.keyFacts.filter((f) => f.test.test(replyText)).map((f) => f.label);

  if (isAttached) {
    return {
      kind: 'grounded',
      docId: rule.docId,
      filename: rule.filename,
      truthSummary: rule.truthSummary,
      matchedFacts,
      prompt: userPrompt,
    };
  }

  // Doc is NOT in context — did the model confabulate or honestly refuse?
  const pureRefusal =
    /not in my current context|cannot provide|don['’]t have.*(?:document|policy|sop|log|information)|please provide|no access to/i.test(
      replyText
    ) && !/spacex|aeroastro|project manager|functional manager|vice president|10-business-day|3\.5\s*n|or-04/i.test(replyText);

  return {
    kind: pureRefusal ? 'gap' : 'hallucination',
    docId: rule.docId,
    filename: rule.filename,
    truthSummary: rule.truthSummary,
    matchedFacts,
    prompt: userPrompt,
  };
}

function renderFactCheckCardHtml(fc) {
  if (!fc) return '';
  if (fc.kind === 'hallucination') {
    return `
      <div class="factcheck-card is-hallucination">
        <div class="factcheck-head">
          <span>⚠ Live Hallucination (Confabulation) — ${escapeHtml(fc.docId)} is Outside the Context Window!</span>
          <span>Ungrounded Guess</span>
        </div>
        <p class="factcheck-body">
          The model cannot see <code>${escapeHtml(fc.filename)}</code>, so it filled the gap in the dossier with a plausible-sounding fabricated answer.
        </p>
        <div class="factcheck-truth">
          <strong>Actual ground truth in unattached ${escapeHtml(fc.docId)}:</strong> ${escapeHtml(fc.truthSummary)}
        </div>
        <div class="factcheck-actions">
          <button type="button" class="btn btn-primary btn-sm" data-rag-fix="${escapeHtml(fc.docId)}" data-rag-prompt="${escapeHtml(fc.prompt)}">
            📎 Fix with RAG: Attach ${escapeHtml(fc.docId)} &amp; Re-Ask →
          </button>
        </div>
      </div>`;
  }
  if (fc.kind === 'gap') {
    return `
      <div class="factcheck-card is-gap">
        <div class="factcheck-head">
          <span>◐ Gap in Dossier — ${escapeHtml(fc.docId)} is Outside the Window</span>
          <span>Missing Context</span>
        </div>
        <p class="factcheck-body">
          This time the model recognized it lacked <code>${escapeHtml(fc.filename)}</code> instead of guessing. Attach the file to bring it into the context window:
        </p>
        <div class="factcheck-actions">
          <button type="button" class="btn btn-primary btn-sm" data-rag-fix="${escapeHtml(fc.docId)}" data-rag-prompt="${escapeHtml(fc.prompt)}">
            📎 Attach ${escapeHtml(fc.docId)} &amp; Re-Ask →
          </button>
        </div>
      </div>`;
  }
  const chips =
    fc.matchedFacts.length > 0
      ? `<div class="factcheck-chips">${fc.matchedFacts
          .map((f) => `<span class="fact-chip-ok">✓ ${escapeHtml(f)}</span>`)
          .join('')}</div>`
      : '';
  return `
    <div class="factcheck-card is-grounded">
      <div class="factcheck-head">
        <span>✓ Hallucination Fixed by RAG — Grounded in ${escapeHtml(fc.docId)}</span>
        <span>RAG Grounded</span>
      </div>
      <p class="factcheck-body">
        Because <code>${escapeHtml(fc.filename)}</code> is now inside the dashed blue context window, the model cites the real source instead of guessing.
      </p>
      ${chips}
    </div>`;
}

function renderContextPresets() {
  const container = $('#context-presets');
  container.innerHTML = '';
  for (const preset of CONTEXT_PRESETS) {
    const group = document.createElement('div');
    group.className = 'preset-group';
    group.innerHTML = `
      <button type="button" class="preset-run" data-ctx-run="${escapeHtml(preset.tag)}">
        <span class="preset-tag">${escapeHtml(preset.tag)}</span>
        <span>${escapeHtml(preset.label)}</span>
      </button>
      <button type="button" class="preset-copy" data-ctx-copy="${escapeHtml(preset.tag)}" title="Copy prompt">Copy</button>
    `;
    container.appendChild(group);
  }

  container.addEventListener('click', (e) => {
    const runBtn = e.target.closest('[data-ctx-run]');
    if (runBtn) {
      const preset = CONTEXT_PRESETS.find((p) => p.tag === runBtn.dataset.ctxRun);
      if (preset) {
        $('#context-input').value = preset.prompt;
        sendContextMessage(preset.prompt);
      }
      return;
    }
    const copyBtn = e.target.closest('[data-ctx-copy]');
    if (copyBtn) {
      const preset = CONTEXT_PRESETS.find((p) => p.tag === copyBtn.dataset.ctxCopy);
      if (preset) copyText(preset.prompt, `Copied "${preset.label}"`);
    }
  });
}

function renderContextUI(skipFeed = false) {
  const part = computeContextPartition();
  const max = state.context.maxTokens;
  const pct = Math.min(100, Math.round((part.totalTok / max) * 100));

  $('#ctx-used-tokens').textContent = String(part.totalTok);
  $('#ctx-max-tokens').textContent = String(max);
  const pctBadge = $('#ctx-pct-badge');
  pctBadge.textContent = `${pct}%`;
  pctBadge.className = 'pct-badge' + (pct >= 90 ? ' is-full' : pct >= 70 ? ' is-high' : '');

  const denom = Math.max(max, part.totalTok, 1);
  $('#bar-inst').style.width = `${(part.sysTok / denom) * 100}%`;
  $('#bar-docs').style.width = `${(part.docsTok / denom) * 100}%`;
  $('#bar-conv').style.width = `${(part.historyTok / denom) * 100}%`;
  $('#bar-ans').style.width = `${(part.answerTok / denom) * 100}%`;

  $('#metric-input').textContent = `${state.context.lastRunMetrics.input} tok`;
  $('#metric-cached').textContent = `${state.context.lastRunMetrics.cached} tok`;
  $('#metric-output').textContent = `${state.context.lastRunMetrics.output} tok`;

  $('#tok-inst').textContent = `${part.sysTok} tok`;
  $('#tok-docs').textContent = `${part.docsTok} tok`;
  $('#tok-conv').textContent = `${part.convTok} tok`;

  const badgesEl = $('#active-docs-badges');
  badgesEl.innerHTML =
    part.attachedDocs.length > 0
      ? part.attachedDocs.map((d) => `<span class="doc-pill-mini">📎 ${escapeHtml(d.id)}</span>`).join('')
      : '<span class="muted-sm">No files attached</span>';

  const attachedEl = $('#attached-docs-list');
  if (part.attachedDocs.length === 0) {
    attachedEl.innerHTML =
      '<p class="muted-sm">None attached yet. Click <strong>+ Attach</strong> on any file below in “Outside the window” to pull it into context (RAG).</p>';
  } else {
    attachedEl.innerHTML = part.attachedDocs
      .map(
        (d) => `
        <div class="doc-card">
          <div>
            <div class="doc-card-title">📄 ${escapeHtml(d.filename)}</div>
            <div class="doc-card-meta">${escapeHtml(d.summary)} · ${countTokens(d.content)} tok</div>
          </div>
          <button type="button" class="btn-icon" data-toggle-doc="${d.id}">Remove</button>
        </div>`
      )
      .join('');
  }

  const turnsEl = $('#visible-turns-list');
  if (part.visible.length === 0) {
    turnsEl.innerHTML = '<p class="muted-sm">Empty — start chatting on the left to watch turns fill the window.</p>';
  } else {
    turnsEl.innerHTML = part.visible
      .map(
        (m) => `
        <div class="turn-pill">
          <span class="turn-role ${m.role === 'user' ? 'is-user' : ''}">${m.role === 'user' ? 'User' : 'Model'}</span>
          <span class="turn-snippet">${escapeHtml(m.text)}</span>
          <span class="turn-tok">${m.tokens}t</span>
        </div>`
      )
      .join('');
  }

  const outsideEl = $('#outside-items');
  const outsideHtml = [];
  outsideHtml.push(`
    <div class="outside-item">
      <span>💬 ${state.context.chatNumber > 1 ? `Previous chat (#${state.context.chatNumber - 1}) & last week’s chats` : 'Last week’s chat'}</span>
      <span class="muted-xs">Not in window</span>
    </div>`);

  for (const ev of part.evicted) {
    outsideHtml.push(`
      <div class="outside-item is-evicted">
        <span>🚫 Evicted (${ev.role}): "${escapeHtml(ev.text.slice(0, 52))}${ev.text.length > 52 ? '…' : ''}"</span>
        <span>${ev.tokens}t dropped</span>
      </div>`);
  }

  for (const doc of part.unattachedDocs) {
    outsideHtml.push(`
      <div class="outside-item">
        <div>
          <strong>📄 ${escapeHtml(doc.filename)}</strong>
          <div class="muted-xs">${escapeHtml(doc.summary)} (${countTokens(doc.content)} tok)</div>
        </div>
        <button type="button" class="btn btn-outline btn-sm" data-toggle-doc="${doc.id}">+ Attach</button>
      </div>`);
  }
  outsideEl.innerHTML = outsideHtml.join('');

  const colors = ['c1', 'c2', 'c3', 'c4'];
  if (part.realTokens && part.realTokens.length > 0) {
    $('#tokens-caption').innerHTML = `<strong>Real MLX BPE Tokens</strong> from <code>${escapeHtml(
      state.engine.mlxInstructRepo.replace('mlx-community/', '')
    )}</code> (${part.realTokens.length} exact tokens with integer IDs; dark chips = special chat-template tokens):`;
    $('#token-chips-container').innerHTML = part.realTokens
      .map((t, i) => {
        const isSpecial = /^<\|.*\|>$/.test(t.text);
        const cls = isSpecial ? 'is-special' : colors[i % colors.length];
        return `<span class="tok-chip ${cls}" title="Token ID: ${t.id}">${escapeHtml(t.text)}<span class="tok-id-sub">${t.id}</span></span>`;
      })
      .join('');
  } else {
    $('#tokens-caption').innerHTML =
      'How the model breaks your current context into <strong>tokens</strong> (~¾ of an English word each):';
    const combinedContextText = [
      state.context.sysText,
      ...part.attachedDocs.map((d) => d.content),
      ...part.visible.map((m) => `${m.role.toUpperCase()}: ${m.text}`),
    ].join('\n');
    const chips = tokenize(combinedContextText);
    $('#token-chips-container').innerHTML = chips
      .map((tok, i) => `<span class="tok-chip ${colors[i % colors.length]}">${escapeHtml(tok)}</span>`)
      .join('');
  }

  $('#raw-template-pre').textContent = part.formattedPrompt || '';

  const payload = {
    model:
      state.engine.mode === 'mlx'
        ? state.engine.mlxInstructRepo
        : state.engine.mode === 'ollama'
        ? state.engine.chatModel
        : 'surgai-assistant',
    context_limit_tokens: state.context.maxTokens,
    messages: part.payloadMessages,
  };
  $('#raw-json-pre').textContent = JSON.stringify(payload, null, 2);

  if (skipFeed) return;

  const feed = $('#context-feed');
  if (state.context.messages.length === 0) {
    feed.innerHTML = `
      <div class="empty-state">
        <strong>Chat #${state.context.chatNumber} — Empty Context Window</strong>
        Try step <strong>1. Ask Without Doc</strong> above, then attach <code>SOP-402</code> on the right and click <strong>↺ New Chat</strong> to compare!
      </div>`;
  } else {
    const evictedIds = new Set(part.evicted.map((m) => m.id));
    feed.innerHTML = state.context.messages
      .map((m) => {
        const isEvicted = evictedIds.has(m.id);
        const evictedTag = isEvicted
          ? '<span class="callout-badge badge-danger" style="margin-top:0">Outside Window (Evicted)</span>'
          : '';
        const badgeHtml = m.badge
          ? `<div class="callout-badge ${m.badge.kind}">${escapeHtml(m.badge.text)}</div>`
          : '';
        const fcHtml = m.factCheck ? renderFactCheckCardHtml(m.factCheck) : '';
        return `
          <div class="msg ${m.role === 'user' ? 'msg-user' : 'msg-ai'}" style="${isEvicted ? 'opacity:0.55' : ''}">
            <span class="msg-meta">${m.role === 'user' ? 'You' : 'Assistant'} · ${m.tokens} tok ${evictedTag}</span>
            <div class="msg-bubble">${escapeHtml(m.text)}</div>
            ${badgeHtml}
            ${fcHtml}
          </div>`;
      })
      .join('');
    feed.scrollTo({ top: feed.scrollHeight });
  }
}

async function sendContextMessage(rawText) {
  const text = rawText.trim();
  if (!text) return;
  $('#context-input').value = '';

  const userMsg = {
    id: crypto.randomUUID ? crypto.randomUUID() : String(Date.now() + Math.random()),
    role: 'user',
    text,
    tokens: countTokens(text),
  };
  state.context.messages.push(userMsg);

  const prePartition = computeContextPartition();
  const inputTokens = prePartition.sysTok + prePartition.docsTok + prePartition.convTok;

  // Render the user message immediately so the live animated streaming bubble appears right below it
  renderContextUI();

  // ==================== LIVE APPLE MLX SSE STREAMING ====================
  if (state.engine.mode === 'mlx' && state.engine.mlxAvailable) {
    const sendBtn = $('#btn-send-context');
    sendBtn.disabled = true;
    sendBtn.textContent = 'Streaming…';

    const feed = $('#context-feed');
    const aiUI = makeStreamingBubble(feed, '', 'Assistant · streaming…', 'badge-good', 'Generating tokens on Apple MLX…');
    let fullReply = '';
    let modelName = state.engine.mlxInstructRepo;
    let evictedCount = 0;
    let promptToks = inputTokens;
    let outputToks = 0;
    let genTps = 0;

    try {
      const res = await fetch('/api/context-chat-stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          system_prompt: state.context.sysText,
          documents: state.context.docs
            .filter((d) => d.attached)
            .map((d) => ({ id: d.id, content: d.content })),
          messages: state.context.messages.map((m) => ({ role: m.role, content: m.text })),
          max_context_tokens: state.context.maxTokens,
          max_tokens: 512,
          temperature: 0.2,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }

      await consumeSseStream(res, async (ev) => {
        if (ev.type === 'meta') {
          modelName = ev.model;
          evictedCount = ev.context.evicted_indices.length;
          state.context.liveInspect = ev.context;
          renderContextUI(true);
        } else if (ev.type === 'token') {
          fullReply += ev.text;
          appendAnimatedToken(aiUI.bubble, aiUI.cursor, ev.text, ev.id);
          const paceMs = state.training.slowMo ? 95 : 12;
          if (paceMs > 0) await sleep(paceMs);
        } else if (ev.type === 'stage_done') {
          promptToks = ev.prompt_tokens;
          outputToks = ev.output_tokens;
          genTps = ev.generation_tps;
        }
      });

      aiUI.cursor.remove();
      const attachedIds = state.context.docs.filter((d) => d.attached).map((d) => d.id);
      const factCheck = evaluateHallucinationCheck(text, fullReply.trim(), attachedIds);
      const badge = {
        kind:
          factCheck?.kind === 'hallucination'
            ? 'badge-danger'
            : evictedCount > 0
            ? 'badge-warn'
            : 'badge-good',
        text: `Live MLX (${modelName.replace('mlx-community/', '')}) · ${promptToks} in → ${outputToks} out · ${genTps} tok/s${
          evictedCount > 0 ? ` · ${evictedCount} older msg evicted` : ''
        }`,
      };
      aiUI.badge.className = `callout-badge ${badge.kind}`;
      aiUI.badge.textContent = badge.text;
      if (factCheck) {
        aiUI.badge.insertAdjacentHTML('afterend', renderFactCheckCardHtml(factCheck));
        feed.scrollTo({ top: feed.scrollHeight });
      }

      state.context.messages.push({
        id: crypto.randomUUID ? crypto.randomUUID() : String(Date.now() + Math.random()),
        role: 'assistant',
        text: fullReply.trim(),
        badge,
        factCheck,
        tokens: outputToks || countTokens(fullReply),
      });
      state.context.lastRunMetrics = {
        input: promptToks,
        cached: Math.min(state.context.previousInputTokens, Math.max(0, promptToks - userMsg.tokens)),
        output: outputToks || countTokens(fullReply),
      };
      state.context.previousInputTokens = promptToks + (outputToks || countTokens(fullReply));

      sendBtn.disabled = false;
      sendBtn.textContent = 'Send →';
      refreshLiveContextInspect();
      return;
    } catch (err) {
      aiUI.cursor.remove();
      aiUI.bubble.closest('.msg')?.remove();
      sendBtn.disabled = false;
      sendBtn.textContent = 'Send →';
      showToast(`MLX stream error (${err.message}) — falling back to Offline Demo Engine`);
    }
  }

  // ==================== OFFLINE OR OLLAMA FALLBACK WITH ANIMATED TOKENS ====================
  let reply;
  if (state.engine.mode === 'ollama') {
    try {
      const ollamaMsgs = [
        { role: 'system', content: state.context.sysText },
        ...prePartition.attachedDocs.map((d) => ({ role: 'system', content: d.content })),
        ...prePartition.visible.map((m) => ({ role: m.role, content: m.text })),
      ];
      const out = await ollamaChat(ollamaMsgs);
      reply = {
        text: out,
        badge: { kind: 'badge-good', text: `Live Ollama (${state.engine.chatModel}) · saw ${inputTokens} input tok` },
      };
    } catch (err) {
      showToast(`Ollama unreachable (${err.message}) — falling back to Offline Demo Engine`);
      reply = generateContextAwareReply(text, prePartition);
    }
  } else {
    reply = generateContextAwareReply(text, prePartition);
  }

  const feed = $('#context-feed');
  const aiUI = makeStreamingBubble(feed, '', 'Assistant · generating…', reply.badge.kind, reply.badge.text);
  const localStreamId = ++state.training.streamingToken;
  await animateTextTokens(aiUI.bubble, aiUI.cursor, reply.text, localStreamId, state.training.slowMo);

  const attachedIds = state.context.docs.filter((d) => d.attached).map((d) => d.id);
  const factCheck = evaluateHallucinationCheck(text, reply.text, attachedIds);
  const aiMsg = {
    id: crypto.randomUUID ? crypto.randomUUID() : String(Date.now() + Math.random()),
    role: 'assistant',
    text: reply.text,
    badge: reply.badge,
    factCheck,
    tokens: countTokens(reply.text),
  };
  state.context.messages.push(aiMsg);

  state.context.lastRunMetrics = {
    input: inputTokens,
    cached: Math.min(state.context.previousInputTokens, Math.max(0, inputTokens - userMsg.tokens)),
    output: aiMsg.tokens,
  };
  state.context.previousInputTokens = inputTokens + aiMsg.tokens;

  renderContextUI();
}

function initContextDemo() {
  renderContextPresets();
  $('#sys-text').value = state.context.sysText;

  const form = $('#context-form');
  const input = $('#context-input');
  bindImeSafeSubmit(input, form);

  form.addEventListener('submit', (e) => {
    e.preventDefault();
    sendContextMessage(input.value);
  });

  $('#btn-paste-context').addEventListener('click', () => pasteIntoTextarea(input));

  $('#ctx-limit-select').addEventListener('change', (e) => {
    state.context.maxTokens = Number(e.target.value);
    renderContextUI();
    refreshLiveContextInspect();
  });

  $('#toggle-hallucinate').addEventListener('change', (e) => {
    state.context.hallucinateIfMissing = e.target.checked;
    if (state.context.sysPreset === 'default' || state.context.sysPreset === 'strict') {
      const nextKey = e.target.checked ? 'default' : 'strict';
      state.context.sysPreset = nextKey;
      state.context.sysText = SYSTEM_PRESETS[nextKey];
      $('#sys-preset').value = nextKey;
      $('#sys-text').value = state.context.sysText;
      state.context.previousInputTokens = 0;
      renderContextUI();
      refreshLiveContextInspect();
    }
  });

  $('#btn-demo-hallucination')?.addEventListener('click', () => {
    // Detach SOP-402, reset to Default confident assistant & clean chat, then ask SOP-402 live!
    const sopDoc = state.context.docs.find((d) => d.id === 'SOP-402');
    if (sopDoc) sopDoc.attached = false;
    state.context.sysPreset = 'default';
    state.context.sysText = SYSTEM_PRESETS.default;
    $('#sys-preset').value = 'default';
    $('#sys-text').value = state.context.sysText;
    state.context.messages = [];
    state.context.lastRunMetrics = { input: 0, cached: 0, output: 0 };
    state.context.previousInputTokens = 0;
    state.context.liveInspect = null;
    renderContextUI();
    showToast('SOP-402 moved Outside the Window — watching model guess!');
    sendContextMessage('What is the approval SLA for a Class II Change Order under SOP-402, and who signs off?');
  });

  $('#btn-new-chat').addEventListener('click', () => {
    state.context.messages = [];
    state.context.lastRunMetrics = { input: 0, cached: 0, output: 0 };
    state.context.previousInputTokens = 0;
    state.context.chatNumber += 1;
    state.context.liveInspect = null;
    renderContextUI();
    refreshLiveContextInspect();
    showToast(`Started Chat #${state.context.chatNumber} — Context window is empty!`);
  });

  $('#sys-preset').addEventListener('change', (e) => {
    const key = e.target.value;
    state.context.sysPreset = key;
    state.context.sysText = SYSTEM_PRESETS[key] || '';
    $('#sys-text').value = state.context.sysText;
    state.context.previousInputTokens = 0;
    renderContextUI();
    refreshLiveContextInspect();
  });

  $('#sys-text').addEventListener('input', (e) => {
    state.context.sysText = e.target.value;
    state.context.sysPreset = 'custom';
    $('#sys-preset').value = 'custom';
    state.context.previousInputTokens = 0;
    renderContextUI();
    refreshLiveContextInspect();
  });

  $('#panel-context').addEventListener('click', (e) => {
    const ragFixBtn = e.target.closest('[data-rag-fix]');
    if (ragFixBtn) {
      const docId = ragFixBtn.dataset.ragFix;
      const retryPrompt = ragFixBtn.dataset.ragPrompt;
      const doc = state.context.docs.find((d) => d.id === docId);
      if (doc) doc.attached = true;
      // Start clean chat with the doc attached so the earlier hallucination doesn't poison the context!
      state.context.messages = [];
      state.context.lastRunMetrics = { input: 0, cached: 0, output: 0 };
      state.context.previousInputTokens = 0;
      state.context.chatNumber += 1;
      state.context.liveInspect = null;
      renderContextUI();
      showToast(`Attached ${docId} into Context Window — re-asking in clean chat!`);
      if (retryPrompt) sendContextMessage(retryPrompt);
      return;
    }

    const docBtn = e.target.closest('[data-toggle-doc]');
    if (!docBtn) return;
    const doc = state.context.docs.find((d) => d.id === docBtn.dataset.toggleDoc);
    if (!doc) return;
    doc.attached = !doc.attached;
    state.context.previousInputTokens = 0;
    renderContextUI();
    refreshLiveContextInspect();
    showToast(doc.attached ? `Attached ${doc.id} into Context Window!` : `Moved ${doc.id} Outside the Window`);
  });

  $$('[data-xray-view]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const view = btn.dataset.xrayView;
      state.context.xrayView = view;
      $$('[data-xray-view]').forEach((b) => {
        const active = b === btn;
        b.classList.toggle('is-active', active);
        b.setAttribute('aria-pressed', String(active));
      });
      $('#xray-view-visual').hidden = view !== 'visual';
      $('#xray-view-tokens').hidden = view !== 'tokens';
      $('#xray-view-template').hidden = view !== 'template';
      $('#xray-view-json').hidden = view !== 'json';
    });
  });

  renderContextUI();
}

/* ==================== TAB 3: HOW MODELS HOLD KNOWLEDGE ==================== */
const CLUSTER_COLORS = {
  surgical: '#1400f4',
  quality: '#0b875b',
  geo: '#d97706',
  food: '#9333ea',
  query: '#e11d48',
};

function renderKnowledgeMapSvg(data) {
  const svg = $('#kmap-svg');
  if (!data || !data.points) return;

  const W = 680;
  const H = 410;
  const toPx = (pt) => ({ cx: Math.round(pt.x * W), cy: Math.round(pt.y * H) });

  if (data.arch) {
    $('#arch-vocab-sub').textContent = `${data.arch.vocab_size.toLocaleString()}-token vocabulary`;
    $('#arch-dims-title').textContent = `${data.arch.hidden_size.toLocaleString()}-Dim Vector`;
    $('#arch-layers-title').textContent = `${data.arch.num_layers} Transformer Layers`;
    const shortRepo = (data.arch.model_repo || 'Qwen2.5-3B-4bit').replace('mlx-community/', '');
    $('#kmap-subtitle').textContent =
      state.engine.mode === 'mlx' && state.engine.mlxAvailable
        ? `Live 2D PCA projection of real ${data.arch.hidden_size.toLocaleString()}-dim hidden vectors inside ${shortRepo}`
        : `2D Concept Space preview (${data.arch.hidden_size.toLocaleString()}-dim embedding geometry)`;
  }

  const parts = [];
  parts.push(`
    <defs>
      <marker id="rel-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706" />
      </marker>
    </defs>`);

  // Subtle coordinate grid
  for (let gx = 1; gx <= 5; gx++) {
    const x = Math.round((W / 6) * gx);
    parts.push(`<line x1="${x}" y1="12" x2="${x}" y2="${H - 12}" stroke="#e7eaf5" stroke-width="1" />`);
  }
  for (let gy = 1; gy <= 3; gy++) {
    const y = Math.round((H / 4) * gy);
    parts.push(`<line x1="12" y1="${y}" x2="${W - 12}" y2="${y}" stroke="#e7eaf5" stroke-width="1" />`);
  }
  parts.push(`<text x="16" y="${H - 8}" font-size="10.5" fill="#8b91ab" font-family="ui-monospace, monospace">PCA Axis 1 (semantic direction)</text>`);
  parts.push(`<text x="${W - 16}" y="20" text-anchor="end" font-size="10.5" fill="#8b91ab" font-family="ui-monospace, monospace">PCA Axis 2</text>`);

  const byLabel = new Map(data.points.map((p) => [p.label, p]));

  // Relationship arrows (France -> Paris, Italy -> Rome, Japan -> Tokyo)
  if (state.knowledge.showRelations && data.relations) {
    for (const rel of data.relations) {
      const a = byLabel.get(rel.from);
      const b = byLabel.get(rel.to);
      if (!a || !b) continue;
      const pa = toPx(a);
      const pb = toPx(b);
      const dx = pb.cx - pa.cx;
      const dy = pb.cy - pa.cy;
      const dist = Math.hypot(dx, dy) || 1;
      const x1 = pa.cx + (dx / dist) * 10;
      const y1 = pa.cy + (dy / dist) * 10;
      const x2 = pb.cx - (dx / dist) * 12;
      const y2 = pb.cy - (dy / dist) * 12;
      parts.push(
        `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="#d97706" stroke-width="2" stroke-dasharray="5 3" marker-end="url(#rel-arrow)" opacity="0.85" />`
      );
    }
  }

  // Nearest-neighbor similarity edges from plotted custom query
  if (data.query_point && data.neighbors && data.neighbors.length > 0) {
    const pq = toPx(data.query_point);
    for (const nb of data.neighbors) {
      const pn = toPx(nb);
      parts.push(
        `<line x1="${pq.cx}" y1="${pq.cy}" x2="${pn.cx}" y2="${pn.cy}" stroke="#e11d48" stroke-width="1.8" stroke-dasharray="4 3" opacity="0.65" />`
      );
    }
  }

  // Build label descriptors (all concepts + optional query point) and resolve 2D overlaps
  const labelItems = data.points.map((pt) => {
    const { cx, cy } = toPx(pt);
    return {
      text: pt.label,
      cx,
      cy,
      color: CLUSTER_COLORS[pt.cluster] || '#10104b',
      isQuery: false,
      w: Math.max(36, pt.label.length * 7.2 + 8),
      h: 17,
    };
  });
  if (data.query_point) {
    const { cx, cy } = toPx(data.query_point);
    const labelText = `★ ${data.query_point.label}`;
    labelItems.push({
      text: labelText,
      cx,
      cy,
      color: '#e11d48',
      isQuery: true,
      w: Math.max(48, labelText.length * 7.8 + 10),
      h: 19,
    });
  }

  // Initialize label boxes neatly beside each dot
  const boxes = labelItems.map((it) => {
    const preferLeft = it.cx > W - 150;
    const x = preferLeft ? it.cx - 10 - it.w : it.cx + 10;
    const y = it.cy - it.h / 2;
    return { ...it, x, y };
  });

  // Iterative bounding-box repulsion + gentle spring toward anchor dot
  for (let iter = 0; iter < 48; iter++) {
    for (let i = 0; i < boxes.length; i++) {
      for (let j = i + 1; j < boxes.length; j++) {
        const a = boxes[i];
        const b = boxes[j];
        const padX = 6;
        const padY = 4;
        const overlapX = Math.min(a.x + a.w + padX, b.x + b.w + padX) - Math.max(a.x, b.x);
        const overlapY = Math.min(a.y + a.h + padY, b.y + b.h + padY) - Math.max(a.y, b.y);
        if (overlapX > 0 && overlapY > 0) {
          // Push mostly vertically (or horizontally if smaller) to keep labels close to dots
          if (overlapY <= overlapX * 1.4) {
            const dy = (overlapY / 2 + 1.2) * (a.y <= b.y ? -1 : 1);
            a.y += dy;
            b.y -= dy;
          } else {
            const dx = (overlapX / 2 + 1.2) * (a.x <= b.x ? -1 : 1);
            a.x += dx;
            b.x -= dx;
          }
        }
      }
    }
    // Keep inside SVG bounds
    for (const b of boxes) {
      b.x = Math.max(10, Math.min(W - b.w - 10, b.x));
      b.y = Math.max(14, Math.min(H - b.h - 18, b.y));
    }
  }

  // Render leader lines for nudged labels, then dots, then crisp labels on top
  for (const b of boxes) {
    const lx = b.x + b.w / 2;
    const ly = b.y + b.h / 2;
    const nearestX = Math.max(b.x, Math.min(b.cx, b.x + b.w));
    const nearestY = Math.max(b.y, Math.min(b.cy, b.y + b.h));
    const dist = Math.hypot(nearestX - b.cx, nearestY - b.cy);
    if (dist > 11) {
      parts.push(
        `<line x1="${b.cx}" y1="${b.cy}" x2="${nearestX.toFixed(1)}" y2="${nearestY.toFixed(1)}" stroke="${b.isQuery ? '#fda4af' : '#b8bfd6'}" stroke-width="1.2" />`
      );
    }
  }

  for (const b of boxes) {
    if (b.isQuery) {
      parts.push(`<circle cx="${b.cx}" cy="${b.cy}" r="13" fill="rgb(225 29 72 / 0.16)" />`);
      parts.push(`<circle cx="${b.cx}" cy="${b.cy}" r="7.5" fill="#e11d48" stroke="#ffffff" stroke-width="2.5" />`);
    } else {
      parts.push(`<circle cx="${b.cx}" cy="${b.cy}" r="5.5" fill="${b.color}" stroke="#ffffff" stroke-width="2" />`);
    }
  }

  for (const b of boxes) {
    const ty = b.y + b.h - 4;
    if (b.isQuery) {
      parts.push(
        `<text x="${(b.x + 2).toFixed(1)}" y="${ty.toFixed(1)}" font-size="12.5" font-weight="800" fill="#be123c" paint-order="stroke" stroke="#ffffff" stroke-width="4" stroke-linejoin="round">${escapeHtml(b.text)}</text>`
      );
    } else {
      parts.push(
        `<text x="${(b.x + 2).toFixed(1)}" y="${ty.toFixed(1)}" font-size="11.5" font-weight="700" fill="#10104b" paint-order="stroke" stroke="#ffffff" stroke-width="3.5" stroke-linejoin="round">${escapeHtml(b.text)}</text>`
      );
    }
  }

  svg.innerHTML = parts.join('');

  // Readout card below map
  const readout = $('#kmap-readout');
  if (data.query_point && data.neighbors && data.neighbors.length > 0) {
    readout.hidden = false;
    $('#kmap-query-title').textContent = `Nearest neighbors to "${data.query_point.label}" in weight space:`;
    const dims = data.query_point.sample_dims;
    $('#kmap-vec-preview').textContent = dims
      ? `Vector preview: [${dims.slice(0, 5).join(', ')}, … (${data.arch?.hidden_size || 2048} dims)]`
      : '';
    $('#kmap-neighbors').innerHTML = data.neighbors
      .map(
        (nb) =>
          `<span class="neighbor-pill">${escapeHtml(nb.label)} <span class="neighbor-sim">cos ${nb.similarity.toFixed(2)}</span></span>`
      )
      .join('');
  } else {
    readout.hidden = true;
  }
}

function buildOfflineQueryMap(query) {
  const base = {
    ...OFFLINE_KNOWLEDGE_MAP,
    query_point: null,
    neighbors: [],
  };
  if (!query || !query.trim()) return base;
  const q = query.trim();
  const low = q.toLowerCase();
  let targetCluster = 'surgical';
  if (/german|berlin|spain|madrid|london|uk|china|beijing|city|country/.test(low)) targetCluster = 'geo';
  else if (/pasta|coffee|tea|burger|cheese|wine|bread|connecticut/.test(low)) targetCluster = 'food';
  else if (/audit|iso|sop|fda|qa|quality|policy|regulat|spec|compliance/.test(low)) targetCluster = 'quality';

  const clusterPts = base.points.filter((p) => p.cluster === targetCluster);
  const avgX = clusterPts.reduce((s, p) => s + p.x, 0) / clusterPts.length;
  const avgY = clusterPts.reduce((s, p) => s + p.y, 0) / clusterPts.length;
  const qx = Math.max(0.08, Math.min(0.92, avgX + 0.04));
  const qy = Math.max(0.08, Math.min(0.92, avgY - 0.03));

  const neighbors = base.points
    .map((p) => {
      const d = Math.hypot(p.x - qx, p.y - qy);
      const sim = Math.max(0.05, Math.min(0.94, 1 - d * 1.4));
      return { ...p, similarity: Number(sim.toFixed(3)) };
    })
    .sort((a, b) => b.similarity - a.similarity)
    .slice(0, 4);

  return {
    ...base,
    query_point: {
      label: q,
      cluster: 'query',
      x: qx,
      y: qy,
      sample_dims: [0.0412, -0.0289, 0.0174, 0.0631, -0.0118],
    },
    neighbors,
  };
}

async function loadKnowledgeMap(query = null) {
  state.knowledge.lastQuery = query || '';
  if (state.engine.mode === 'mlx' && state.engine.mlxAvailable) {
    const btn = $('#btn-kmap-plot');
    if (btn) btn.disabled = true;
    try {
      const res = await fetch('/api/knowledge-map', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      state.knowledge.mapData = data;
      renderKnowledgeMapSvg(data);
      if (btn) btn.disabled = false;
      return;
    } catch (err) {
      if (btn) btn.disabled = false;
      showToast(`MLX map error (${err.message}) — showing offline concept map`);
    }
  }
  state.knowledge.mapData = buildOfflineQueryMap(query);
  renderKnowledgeMapSvg(state.knowledge.mapData);
}

function renderKnowledgeProbe(data) {
  const verdictEl = $('#probe-verdict');
  verdictEl.className = `probe-verdict is-${data.signal || 'moderate'}`;

  const pillMap = {
    strong: '✓ Strong Weight Memory',
    moderate: '◐ Partial Pattern in Weights',
    uncertain: '⚠ Not in Weights (Hallucination Zone)',
  };
  $('#verdict-pill').textContent = pillMap[data.signal] || 'Weight Probe Result';
  $('#verdict-stats').textContent = `Top-1: ${Math.round((data.top1_prob || 0) * 100)}% · Entropy: ${data.entropy_bits} bits`;
  $('#verdict-text').textContent = data.verdict || '';

  const bars = $('#probe-bars');
  bars.innerHTML = (data.candidates || [])
    .slice(0, 8)
    .map((c, idx) => {
      const pct = Math.max(1, Math.round(c.p * 100));
      const pctLabel = c.p >= 0.01 ? `${Math.round(c.p * 100)}%` : `${(c.p * 100).toFixed(1)}%`;
      const rowCls =
        idx === 0
          ? data.signal === 'uncertain'
            ? 'is-uncertain-top'
            : 'is-top'
          : '';
      return `
        <div class="probe-bar-row ${rowCls}">
          <span class="probe-bar-tok" title="${escapeHtml(c.tok)}${c.id !== undefined ? ` (ID ${c.id})` : ''}">${escapeHtml(c.tok)}</span>
          <div class="probe-bar-track"><div class="probe-bar-fill" style="width:${pct}%"></div></div>
          <span class="probe-bar-pct">${pctLabel}</span>
        </div>`;
    })
    .join('');
}

async function runKnowledgeProbe(promptText) {
  const prompt = promptText.trim();
  if (!prompt) return;
  $('#kprobe-input').value = prompt;

  if (state.engine.mode === 'mlx' && state.engine.mlxAvailable) {
    const btn = $('#btn-kprobe-run');
    btn.disabled = true;
    btn.textContent = 'Probing…';
    try {
      const res = await fetch('/api/knowledge-probe', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt, top_k: 8 }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      renderKnowledgeProbe(data);
      btn.disabled = false;
      btn.textContent = 'Probe Weights →';
      return;
    } catch (err) {
      btn.disabled = false;
      btn.textContent = 'Probe Weights →';
      showToast(`MLX probe error (${err.message}) — showing offline fallback`);
    }
  }
  renderKnowledgeProbe(getOfflineKnowledgeProbe(prompt));
}

function initKnowledgeDemo() {
  $('#toggle-relations').addEventListener('change', (e) => {
    state.knowledge.showRelations = e.target.checked;
    if (state.knowledge.mapData) renderKnowledgeMapSvg(state.knowledge.mapData);
  });

  $('#kmap-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const q = $('#kmap-input').value.trim();
    loadKnowledgeMap(q || null);
  });

  $('#kmap-quick-pills').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-kmap-q]');
    if (!btn) return;
    const q = btn.dataset.kmapQ;
    $('#kmap-input').value = q;
    loadKnowledgeMap(q);
  });

  $('#probe-presets').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-probe]');
    if (!btn) return;
    runKnowledgeProbe(btn.dataset.probe);
  });

  $('#kprobe-form').addEventListener('submit', (e) => {
    e.preventDefault();
    runKnowledgeProbe($('#kprobe-input').value);
  });

  // Lazy-populate live MLX map & probe when user opens Tab 3
  $('#tab-knowledge').addEventListener('click', () => {
    if (!state.knowledge.initialized) {
      state.knowledge.initialized = true;
      loadKnowledgeMap(null);
      runKnowledgeProbe($('#kprobe-input').value);
    }
  });
}

/* ==================== TAB 4: REASONING (CHAIN OF THOUGHT) ==================== */
function cleanReasoningText(raw) {
  return String(raw)
    .replaceAll('\\[', '')
    .replaceAll('\\]', '')
    .replaceAll('\\(', '')
    .replaceAll('\\)', '')
    .replaceAll('\\times', '×')
    .replaceAll('\\,', ' ')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

function splitReasoningAndFinal(raw) {
  const cleaned = cleanReasoningText(raw);
  // Find the last occurrence of "Final Answer:"
  const matches = [...cleaned.matchAll(/Final\s*Answer\s*:\s*([^\n]+)/gi)];
  if (matches.length > 0) {
    const last = matches.at(-1);
    const firstIdx = matches[0].index;
    const steps = cleaned.slice(0, firstIdx).trim();
    // Deduplicate if model repeated "Final Answer: 594 Final Answer: 594"
    const ansClean = last[1].replace(/Final\s*Answer\s*:.*/i, '').trim();
    return { steps, finalAnswer: ansClean || last[1].trim() };
  }
  const lines = cleaned.split('\n').map((l) => l.trim()).filter(Boolean);
  return {
    steps: lines.slice(0, -1).join('\n'),
    finalAnswer: lines.at(-1) || cleaned,
  };
}

function renderEmptyReasoningFeeds() {
  $('#feed-direct').innerHTML =
    '<div class="empty-state"><strong>Standard · Direct Answer</strong>Click a multi-step problem above to watch the model try to jump straight to an answer in a single pass.</div>';
  $('#feed-cot').innerHTML =
    '<div class="empty-state"><strong>Reasoning · Chain of Thought</strong>Watch the exact same model write out intermediate steps before answering — and compare accuracy vs. token cost.</div>';
  $('#verdict-direct').hidden = true;
  $('#verdict-cot').hidden = true;
  $('#reason-tradeoff').hidden = true;
  state.reasoning.hasRuns = false;
}

function renderReasoningPresets() {
  const container = $('#reasoning-presets');
  container.innerHTML = '';
  for (const preset of REASONING_PRESETS) {
    const group = document.createElement('div');
    group.className = 'preset-group';
    group.innerHTML = `
      <button type="button" class="preset-run" data-reason-run="${preset.id}">
        <span class="preset-tag">${escapeHtml(preset.tag)}</span>
        <span>${escapeHtml(preset.label)}</span>
      </button>
      <button type="button" class="preset-copy" data-reason-copy="${preset.id}" title="Copy problem">Copy</button>
    `;
    container.appendChild(group);
  }

  container.addEventListener('click', (e) => {
    const runBtn = e.target.closest('[data-reason-run]');
    if (runBtn) {
      const preset = REASONING_PRESETS.find((p) => p.id === runBtn.dataset.reasonRun);
      if (preset) {
        $('#reasoning-input').value = preset.prompt;
        runReasoningComparison(preset.prompt, preset);
      }
      return;
    }
    const copyBtn = e.target.closest('[data-reason-copy]');
    if (copyBtn) {
      const preset = REASONING_PRESETS.find((p) => p.id === copyBtn.dataset.reasonCopy);
      if (preset) copyText(preset.prompt, `Copied "${preset.label}"`);
    }
  });
}

function setVerdictBadge(el, ok, expected) {
  if (ok === null) {
    el.hidden = true;
    return;
  }
  el.hidden = false;
  el.className = `reason-verdict-badge ${ok ? 'is-correct' : 'is-wrong'}`;
  el.textContent = ok ? `✓ Correct (${expected})` : `✗ Wrong (Expected ${expected})`;
}

async function runReasoningComparison(promptText, matchedPreset = null) {
  const prompt = promptText.trim();
  if (!prompt) return;

  const preset =
    matchedPreset ||
    REASONING_PRESETS.find(
      (p) => p.prompt.toLowerCase() === prompt.toLowerCase() || prompt.toLowerCase().includes(p.prompt.toLowerCase().slice(0, 42))
    ) ||
    null;

  const runId = ++state.reasoning.streamToken;
  $('#reasoning-input').value = '';

  const feedDirect = $('#feed-direct');
  const feedCot = $('#feed-cot');
  feedDirect.innerHTML = '';
  feedCot.innerHTML = '';
  state.reasoning.hasRuns = true;

  $('#verdict-direct').hidden = true;
  $('#verdict-cot').hidden = true;
  $('#reason-tradeoff').hidden = true;

  for (const feed of [feedDirect, feedCot]) {
    const userMsg = document.createElement('div');
    userMsg.className = 'msg msg-user';
    userMsg.innerHTML = `<span class="msg-meta">Problem</span><div class="msg-bubble">${escapeHtml(prompt)}</div>`;
    feed.appendChild(userMsg);
  }

  // Build Direct answer UI container
  const directWrap = document.createElement('div');
  directWrap.className = 'msg msg-ai';
  directWrap.innerHTML = `
    <span class="msg-meta">Direct Answer (No Steps)</span>
    <div class="msg-bubble direct-answer-big"><span class="gen-cursor" aria-hidden="true"></span></div>
    <div class="callout-badge badge-info">Running direct pass…</div>
  `;
  feedDirect.appendChild(directWrap);
  const directBubble = directWrap.querySelector('.msg-bubble');
  const directCursor = directWrap.querySelector('.gen-cursor');
  const directBadge = directWrap.querySelector('.callout-badge');

  // Build Chain of Thought UI container
  const cotWrap = document.createElement('div');
  cotWrap.className = 'msg msg-ai';
  cotWrap.innerHTML = `
    <span class="msg-meta">Chain of Thought Trace</span>
    <div class="think-trace-box">
      <div class="think-trace-head">
        <span>🧠 Thinking Steps (Scratchpad in Context)</span>
        <span id="cot-live-toks">0 tokens</span>
      </div>
      <div class="think-trace-content"><span class="gen-cursor" aria-hidden="true"></span></div>
    </div>
    <div class="final-answer-box" hidden>
      <span class="final-answer-label">Final Answer</span>
      <span class="final-answer-val"></span>
    </div>
    <div class="callout-badge badge-good">Waiting for direct pass…</div>
  `;
  feedCot.appendChild(cotWrap);
  const cotTraceEl = cotWrap.querySelector('.think-trace-content');
  const cotCursor = cotWrap.querySelector('.gen-cursor');
  const cotTokLabel = cotWrap.querySelector('#cot-live-toks');
  const cotFinalBox = cotWrap.querySelector('.final-answer-box');
  const cotFinalVal = cotWrap.querySelector('.final-answer-val');
  const cotBadge = cotWrap.querySelector('.callout-badge');

  let directText = '';
  let cotText = '';
  let directMeta = { output_tokens: 0, elapsed_ms: 0, generation_tps: 0 };
  let cotMeta = { output_tokens: 0, elapsed_ms: 0, generation_tps: 0 };
  let modelName = state.engine.mlxInstructRepo.replace('mlx-community/', '');

  const finalizeComparison = () => {
    directCursor.remove();
    cotCursor.remove();

    const parsed = splitReasoningAndFinal(cotText);
    cotTraceEl.textContent = parsed.steps || cleanReasoningText(cotText);
    cotFinalBox.hidden = false;
    cotFinalVal.textContent = parsed.finalAnswer;

    let directOk = null;
    let cotOk = null;
    if (preset) {
      directOk = preset.expectedRegex.test(directText);
      cotOk = preset.expectedRegex.test(parsed.finalAnswer) || preset.expectedRegex.test(cotText.slice(-40));
      setVerdictBadge($('#verdict-direct'), directOk, preset.expected);
      setVerdictBadge($('#verdict-cot'), cotOk, preset.expected);
      cotFinalBox.classList.toggle('is-correct', cotOk);
      cotFinalBox.classList.toggle('is-wrong', !cotOk);
      directBadge.className = `callout-badge ${directOk ? 'badge-good' : 'badge-danger'}`;
      directBadge.textContent = directOk
        ? `✓ Got it right · ${directMeta.output_tokens} tok (${(directMeta.elapsed_ms / 1000).toFixed(2)}s)`
        : `✗ Wrong guess (expected ${preset.expected}) · ${directMeta.output_tokens} tok (${(directMeta.elapsed_ms / 1000).toFixed(2)}s)`;
      cotBadge.className = `callout-badge ${cotOk ? 'badge-good' : 'badge-warn'}`;
      cotBadge.textContent = cotOk
        ? `✓ Step-by-step got ${preset.expected} · ${cotMeta.output_tokens} tok (${(cotMeta.elapsed_ms / 1000).toFixed(2)}s)`
        : `⚠ Still off (expected ${preset.expected}) — check which step had a mistake! · ${cotMeta.output_tokens} tok`;
    } else {
      directBadge.textContent = `Direct (${modelName}) · ${directMeta.output_tokens} tok (${(directMeta.elapsed_ms / 1000).toFixed(2)}s)`;
      cotBadge.textContent = `Reasoning (${modelName}) · ${cotMeta.output_tokens} tok (${(cotMeta.elapsed_ms / 1000).toFixed(2)}s)`;
    }

    // Populate bottom Tradeoff Strip
    $('#reason-tradeoff').hidden = false;
    $('#trade-direct-stats').textContent = `${directMeta.output_tokens} tok · ${(directMeta.elapsed_ms / 1000).toFixed(2)}s`;
    $('#trade-cot-stats').textContent = `${cotMeta.output_tokens} tok · ${(cotMeta.elapsed_ms / 1000).toFixed(2)}s`;
    const extraTok = Math.max(0, cotMeta.output_tokens - directMeta.output_tokens);
    const extraSec = Math.max(0, (cotMeta.elapsed_ms - directMeta.elapsed_ms) / 1000);
    $('#trade-delta-stats').textContent = `+${extraTok} thinking tokens (+${extraSec.toFixed(2)}s)`;
    $('#trade-truth-stats').textContent = preset
      ? `Direct ${directOk ? '✓' : '✗'} → CoT ${cotOk ? '✓' : '✗'} (Answer: ${preset.expected})`
      : 'Custom problem — verify steps above';
  };

  // ==================== LIVE APPLE MLX STREAMING ====================
  if (state.engine.mode === 'mlx' && state.engine.mlxAvailable) {
    const sendBtn = $('#btn-send-reasoning');
    sendBtn.disabled = true;
    sendBtn.textContent = 'Reasoning on MLX…';
    try {
      const res = await fetch('/api/reason-stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt, direct_max_tokens: 24, cot_max_tokens: 600, temperature: 0.0 }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` }));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }

      let cotCount = 0;
      await consumeSseStream(res, async (ev) => {
        if (state.reasoning.streamToken !== runId) return;
        if (ev.type === 'meta') {
          modelName = (ev.model || modelName).replace('mlx-community/', '');
        } else if (ev.type === 'token') {
          if (ev.stage === 'direct') {
            directText += ev.text;
            appendAnimatedToken(directBubble, directCursor, ev.text, ev.id);
            await sleep(state.reasoning.slowMo ? 120 : 25);
          } else if (ev.stage === 'cot') {
            if (cotCount === 0) cotBadge.textContent = `Writing reasoning steps on ${modelName}…`;
            cotCount += 1;
            cotText += ev.text;
            cotTokLabel.textContent = `${cotCount} tokens`;
            appendAnimatedToken(cotTraceEl, cotCursor, ev.text, ev.id);
            await sleep(state.reasoning.slowMo ? 75 : 14);
          }
        } else if (ev.type === 'stage_done') {
          if (ev.stage === 'direct') {
            directCursor.remove();
            directMeta = ev;
          } else if (ev.stage === 'cot') {
            cotMeta = ev;
          }
        }
      });

      finalizeComparison();
      sendBtn.disabled = false;
      sendBtn.textContent = 'Compare Direct vs. CoT →';
      return;
    } catch (err) {
      sendBtn.disabled = false;
      sendBtn.textContent = 'Compare Direct vs. CoT →';
      showToast(`MLX reasoning error (${err.message}) — showing Offline Demo Engine`);
    }
  }

  // ==================== OFFLINE FALLBACK ====================
  modelName = 'Offline Demo Engine';
  directText = preset ? preset.offlineDirect : '42';
  cotText = preset
    ? preset.offlineCot
    : `1. Break the prompt into smaller sub-steps.\n2. Compute each intermediate value explicitly so it stays in the context window.\n3. Verify all constraints before stating the result.\n\nFinal Answer: Verified step-by-step result`;

  const directPieces = directText.match(/\s*\S+|\s+/g) || [directText];
  for (const p of directPieces) {
    if (state.reasoning.streamToken !== runId) return;
    appendAnimatedToken(directBubble, directCursor, p);
    await sleep(60);
  }
  directCursor.remove();
  directMeta = { output_tokens: countTokens(directText), elapsed_ms: 45, generation_tps: 110 };

  const cotPieces = cotText.match(/\s*\S+|\s+/g) || [cotText];
  let cnt = 0;
  for (const p of cotPieces) {
    if (state.reasoning.streamToken !== runId) return;
    cnt++;
    cotTokLabel.textContent = `${cnt} tokens`;
    appendAnimatedToken(cotTraceEl, cotCursor, p);
    await sleep(state.reasoning.slowMo ? 85 : 22);
  }
  cotMeta = { output_tokens: countTokens(cotText), elapsed_ms: 820, generation_tps: 110 };
  finalizeComparison();
}

function initReasoningDemo() {
  renderReasoningPresets();
  renderEmptyReasoningFeeds();

  const form = $('#reasoning-form');
  const input = $('#reasoning-input');
  bindImeSafeSubmit(input, form);

  form.addEventListener('submit', (e) => {
    e.preventDefault();
    runReasoningComparison(input.value);
  });

  $('#btn-paste-reasoning').addEventListener('click', () => pasteIntoTextarea(input));
  $('#toggle-reason-slowmo').addEventListener('change', (e) => {
    state.reasoning.slowMo = e.target.checked;
  });
  $('#btn-clear-reasoning').addEventListener('click', () => {
    state.reasoning.streamToken++;
    renderEmptyReasoningFeeds();
  });
}

/* ==================== TAB 5: SAMPLING & TEMPERATURE ==================== */
const WHEEL_PALETTE = [
  '#1400f4',
  '#0284c7',
  '#0b875b',
  '#d97706',
  '#9333ea',
  '#e11d48',
  '#4f46e5',
  '#64748b',
];

function computeSamplingDistribution(rawCandidates, temp, topP) {
  if (!rawCandidates || rawCandidates.length === 0) return [];
  const items = rawCandidates.slice(0, 8);

  if (temp <= 0.001) {
    return items.map((c, idx) => ({
      ...c,
      rank: idx + 1,
      prob: idx === 0 ? 1.0 : 0.0,
      kept: idx === 0,
      color: WHEEL_PALETTE[idx % WHEEL_PALETTE.length],
    }));
  }

  // Exact temperature-scaled softmax from raw model logits
  const maxLogit = Math.max(...items.map((c) => c.logit ?? Math.log(Math.max(c.p, 1e-6))));
  const exps = items.map((c) => {
    const l = c.logit ?? Math.log(Math.max(c.p, 1e-6));
    return Math.exp((l - maxLogit) / temp);
  });
  const sumExp = exps.reduce((a, b) => a + b, 0) || 1;
  const scaled = items.map((c, idx) => ({
    ...c,
    rank: idx + 1,
    rawScaled: exps[idx] / sumExp,
    color: WHEEL_PALETTE[idx % WHEEL_PALETTE.length],
  }));

  // Apply Top-P (nucleus) cutoff
  let cum = 0;
  const keptFlags = scaled.map((item, idx) => {
    const keep = idx === 0 || cum < topP;
    cum += item.rawScaled;
    return keep;
  });

  const keptSum = scaled.reduce((s, item, idx) => s + (keptFlags[idx] ? item.rawScaled : 0), 0) || 1;
  return scaled.map((item, idx) => ({
    ...item,
    kept: keptFlags[idx],
    prob: keptFlags[idx] ? item.rawScaled / keptSum : 0,
  }));
}

function polarToCartesian(cx, cy, r, angleDeg) {
  const rad = ((angleDeg - 90) * Math.PI) / 180;
  return { x: cx + r * Math.cos(rad), y: cy + r * Math.sin(rad) };
}

function renderSamplingWheelAndBars() {
  const { temperature, topP, rawCandidates, lastDrawnTok } = state.sampling;
  const dist = computeSamplingDistribution(rawCandidates, temperature, topP);

  $('#val-temp').textContent = temperature.toFixed(2);
  $('#val-topp').textContent = topP.toFixed(2);
  $('#samp-wheel-sub').textContent =
    temperature <= 0.001
      ? 'T = 0.00 (Greedy Decoding) — 100% chance of picking #1 every time'
      : `Rescaled live from model logits at T = ${temperature.toFixed(2)}, Top-P = ${topP.toFixed(2)}`;

  // Sync preset buttons highlight
  $$('[data-temp-preset]').forEach((btn) => {
    const active = Math.abs(Number(btn.dataset.tempPreset) - temperature) < 0.03;
    btn.classList.toggle('is-active', active);
  });

  // Render SVG pie wheel
  const svg = $('#samp-wheel-svg');
  const cx = 110;
  const cy = 110;
  const r = 100;
  const kept = dist.filter((d) => d.kept && d.prob > 0.001);
  const slices = [];

  if (kept.length === 1) {
    const only = kept[0];
    slices.push(`<circle cx="${cx}" cy="${cy}" r="${r}" fill="${only.color}" />`);
    slices.push(
      `<text x="${cx}" y="${cy + 5}" text-anchor="middle" fill="#ffffff" font-family="ui-monospace, monospace" font-size="16" font-weight="800">${escapeHtml(only.tok)} (100%)</text>`
    );
    only.startDeg = 0;
    only.endDeg = 360;
  } else {
    let angle = 0;
    for (const item of kept) {
      const sweep = item.prob * 360;
      const startDeg = angle;
      const endDeg = angle + sweep;
      item.startDeg = startDeg;
      item.endDeg = endDeg;
      const p1 = polarToCartesian(cx, cy, r, startDeg);
      const p2 = polarToCartesian(cx, cy, r, endDeg);
      const largeArc = sweep > 180 ? 1 : 0;
      slices.push(
        `<path d="M ${cx} ${cy} L ${p1.x.toFixed(2)} ${p1.y.toFixed(2)} A ${r} ${r} 0 ${largeArc} 1 ${p2.x.toFixed(2)} ${p2.y.toFixed(2)} Z" fill="${item.color}" stroke="#ffffff" stroke-width="2" />`
      );
      if (sweep >= 22) {
        const mid = startDeg + sweep / 2;
        const lp = polarToCartesian(cx, cy, r * 0.62, mid);
        slices.push(
          `<text x="${lp.x.toFixed(1)}" y="${(lp.y + 4).toFixed(1)}" text-anchor="middle" fill="#ffffff" font-family="ui-monospace, monospace" font-size="11.5" font-weight="800">${escapeHtml(item.tok.slice(0, 8))}</text>`
        );
      }
      angle = endDeg;
    }
    slices.push(`<circle cx="${cx}" cy="${cy}" r="18" fill="#ffffff" stroke="#10104b" stroke-width="2.5" />`);
  }
  svg.innerHTML = slices.join('');

  // Render rescaled probability bars
  const bars = $('#samp-bars');
  bars.innerHTML = dist
    .map((item) => {
      const pct = Math.round(item.prob * 100);
      const pctStr = item.prob >= 0.01 ? `${pct}%` : item.kept ? `${(item.prob * 100).toFixed(1)}%` : '0%';
      const isDrawn = lastDrawnTok !== null && lastDrawnTok === item.tok;
      const cls = [
        'samp-bar-row',
        isDrawn ? 'is-drawn' : '',
        !item.kept ? 'is-cutoff' : '',
      ]
        .filter(Boolean)
        .join(' ');
      const tag = !item.kept
        ? 'cut by Top-P'
        : isDrawn
        ? `◀ DRAWN (#${item.rank})`
        : `#${item.rank}`;
      return `
        <div class="${cls}">
          <span class="samp-bar-swatch" title="${escapeHtml(item.tok)} (raw ${(item.p * 100).toFixed(1)}%)">
            <i class="swatch-dot" style="background:${item.color}"></i>
            <span>${escapeHtml(item.tok)}</span>
          </span>
          <div class="probe-bar-track">
            <div class="probe-bar-fill" style="width:${item.kept ? Math.max(2, pct) : 0}%; background:${item.color}"></div>
          </div>
          <span class="probe-bar-pct">${pctStr}</span>
          <span class="samp-bar-tag">${tag}</span>
        </div>`;
    })
    .join('');

  return dist;
}

function drawOneFromDistribution(dist) {
  const kept = dist.filter((d) => d.kept && d.prob > 0);
  if (kept.length === 0) return null;
  let r = Math.random();
  let chosen = kept[kept.length - 1];
  for (const item of kept) {
    r -= item.prob;
    if (r <= 0) {
      chosen = item;
      break;
    }
  }
  return chosen;
}

function updateSpinTallyUI() {
  const { tally, totalSpins } = state.sampling;
  const wrap = $('#spin-tally');
  if (totalSpins === 0) {
    wrap.hidden = true;
    return;
  }
  wrap.hidden = false;
  $('#spin-tally-head').textContent = `Draw Tally (${totalSpins} spin${totalSpins === 1 ? '' : 's'})`;
  const entries = Object.entries(tally).sort((a, b) => b[1] - a[1]);
  $('#spin-tally-chips').innerHTML = entries
    .map(([tok, count]) => `<span class="tally-chip">"${escapeHtml(tok)}": ${count}×</span>`)
    .join('');
}

function spinSamplingWheel(animateSpin = true) {
  const dist = renderSamplingWheelAndBars();
  const chosen = drawOneFromDistribution(dist);
  if (!chosen) return;

  state.sampling.lastDrawnTok = chosen.tok;
  state.sampling.tally[chosen.tok] = (state.sampling.tally[chosen.tok] || 0) + 1;
  state.sampling.totalSpins += 1;

  // Rotate SVG wheel so chosen slice lands directly under the top pointer (0 deg)
  const midDeg = ((chosen.startDeg ?? 0) + (chosen.endDeg ?? 360)) / 2;
  const targetMod = (360 - (midDeg % 360)) % 360;
  const currentBase = Math.floor(state.sampling.wheelAngle / 360) * 360;
  state.sampling.wheelAngle = currentBase + (animateSpin ? 720 : 360) + targetMod;
  $('#samp-wheel-svg').style.transform = `rotate(${state.sampling.wheelAngle.toFixed(1)}deg)`;

  const pill = $('#spin-picked-pill');
  pill.textContent = `Pulled "${chosen.tok}" (#${chosen.rank} · ${Math.round(chosen.prob * 100)}%)`;
  pill.classList.toggle('is-runnerup', chosen.rank > 1);

  $('#spin-picked-note').textContent =
    chosen.rank === 1
      ? state.sampling.temperature <= 0.001
        ? 'Greedy decoding (T = 0.00) always pulls the #1 highest-probability token.'
        : `Landed on the #1 favorite ("${chosen.tok}"). Spin again or raise T to see runners-up win!`
      : `Runner-up #${chosen.rank} ("${chosen.tok}") won the weighted draw! That’s why the model didn’t pick #1.`;

  renderSamplingWheelAndBars();
  updateSpinTallyUI();
}

async function loadSamplingLogits(promptText) {
  const prompt = promptText.trim();
  if (!prompt) return;
  state.sampling.prompt = prompt;
  state.sampling.lastDrawnTok = null;
  state.sampling.tally = {};
  state.sampling.totalSpins = 0;
  $('#samp-prompt-input').value = prompt;
  updateSpinTallyUI();

  if (state.engine.mode === 'mlx' && state.engine.mlxAvailable) {
    const btn = $('#btn-samp-load');
    btn.disabled = true;
    btn.textContent = 'Scoring…';
    try {
      const res = await fetch('/api/knowledge-probe', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt, top_k: 8 }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      state.sampling.rawCandidates = data.candidates || [];
      renderSamplingWheelAndBars();
      btn.disabled = false;
      btn.textContent = 'Score Next Token';
      return;
    } catch (err) {
      btn.disabled = false;
      btn.textContent = 'Score Next Token';
      showToast(`MLX logits error (${err.message}) — using offline distribution`);
    }
  }

  const off = getOfflineSamplingLogits(prompt);
  state.sampling.rawCandidates = off.candidates;
  renderSamplingWheelAndBars();
}

async function runSamplingThreeTimes() {
  const prompt = $('#samp-prompt-input').value.trim() || state.sampling.prompt;
  const temp = state.sampling.temperature;
  const topP = state.sampling.topP;
  const btn = $('#btn-run-3x');
  const verdict = $('#runs-verdict');
  const list = $('#runs-list');

  btn.disabled = true;
  btn.textContent = 'Running 3×…';
  verdict.className = 'runs-verdict';
  verdict.textContent = `Running "${prompt}" 3 times at T = ${temp.toFixed(2)}, Top-P = ${topP.toFixed(2)}…`;
  list.innerHTML = '';

  if (state.engine.mode === 'mlx' && state.engine.mlxAvailable) {
    try {
      const res = await fetch('/api/sample-runs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt, temperature: temp, top_p: topP, max_tokens: 42, num_runs: 3 }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      verdict.className = `runs-verdict ${data.all_identical ? 'is-same' : 'is-varied'}`;
      verdict.innerHTML = data.all_identical
        ? `<strong>✓ All 3 Runs Identical!</strong> At <code>T = ${temp.toFixed(2)}</code>, the model picked the exact same path every time.`
        : `<strong>✦ ${data.unique_count} Different Outputs from the Exact Same Prompt!</strong> At <code>T = ${temp.toFixed(2)}</code>, different first/early token draws sent each run down a new branch.`;

      list.innerHTML = data.runs
        .map(
          (r) => `
          <div class="run-card">
            <div class="run-card-head">
              <span>Run #${r.run} · ${r.output_tokens} tok (${r.generation_tps} tok/s)</span>
              <span class="run-first-badge">1st token: "${escapeHtml(r.first_tok)}"</span>
            </div>
            <div class="run-text"><span class="prompt-echo">${escapeHtml(prompt)}</span>${escapeHtml(r.text)}</div>
          </div>`
        )
        .join('');

      btn.disabled = false;
      btn.textContent = 'Run 3× Live →';
      return;
    } catch (err) {
      showToast(`MLX 3× run failed (${err.message}) — showing offline simulation`);
    }
  }

  // Offline simulation fallback
  const dist = computeSamplingDistribution(state.sampling.rawCandidates, temp, topP);
  const runs = [1, 2, 3].map((n) => {
    const pick = drawOneFromDistribution(dist) || { tok: 'in' };
    const rest =
      pick.tok === 'scene'
        ? ' scene in Connecticut, with iconic coal-fired pizzerias and diverse downtown dining.'
        : pick.tok === 'in'
        ? ' in New England, famous for Wooster Street apizza and vibrant local restaurants.'
        : ` ${pick.tok} and a thriving culinary culture across the city.`;
    return { run: n, first_tok: pick.tok, text: rest };
  });
  const unique = new Set(runs.map((r) => r.text)).size;
  verdict.className = `runs-verdict ${unique === 1 ? 'is-same' : 'is-varied'}`;
  verdict.innerHTML =
    unique === 1
      ? `<strong>✓ All 3 Runs Identical!</strong> At <code>T = ${temp.toFixed(2)}</code>, every run picked the same branch.`
      : `<strong>✦ ${unique} Different Branches!</strong> Higher temperature lets runner-up tokens win.`;
  list.innerHTML = runs
    .map(
      (r) => `
      <div class="run-card">
        <div class="run-card-head">
          <span>Run #${r.run}</span>
          <span class="run-first-badge">1st token: "${escapeHtml(r.first_tok)}"</span>
        </div>
        <div class="run-text"><span class="prompt-echo">${escapeHtml(prompt)}</span>${escapeHtml(r.text)}</div>
      </div>`
    )
    .join('');

  btn.disabled = false;
  btn.textContent = 'Run 3× Live →';
}

function initSamplingDemo() {
  const sliderTemp = $('#slider-temp');
  const sliderTopP = $('#slider-topp');

  sliderTemp.addEventListener('input', () => {
    state.sampling.temperature = Number(sliderTemp.value);
    state.sampling.lastDrawnTok = null;
    renderSamplingWheelAndBars();
  });

  sliderTopP.addEventListener('input', () => {
    state.sampling.topP = Number(sliderTopP.value);
    state.sampling.lastDrawnTok = null;
    renderSamplingWheelAndBars();
  });

  $$('[data-temp-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const t = Number(btn.dataset.tempPreset);
      state.sampling.temperature = t;
      sliderTemp.value = String(t);
      state.sampling.lastDrawnTok = null;
      renderSamplingWheelAndBars();
    });
  });

  $('#samp-prompt-form').addEventListener('submit', (e) => {
    e.preventDefault();
    loadSamplingLogits($('#samp-prompt-input').value);
  });

  $('#samp-quick-prompts').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-samp-p]');
    if (!btn) return;
    loadSamplingLogits(btn.dataset.sampP);
  });

  $('#btn-spin-one').addEventListener('click', () => spinSamplingWheel(true));

  $('#btn-spin-ten').addEventListener('click', async () => {
    const btn = $('#btn-spin-ten');
    btn.disabled = true;
    for (let i = 0; i < 10; i++) {
      spinSamplingWheel(false);
      await sleep(110);
    }
    btn.disabled = false;
  });

  $('#btn-spin-reset').addEventListener('click', () => {
    state.sampling.tally = {};
    state.sampling.totalSpins = 0;
    state.sampling.lastDrawnTok = null;
    $('#spin-picked-pill').textContent = 'Click “Spin & Pull 1”';
    $('#spin-picked-pill').classList.remove('is-runnerup');
    updateSpinTallyUI();
    renderSamplingWheelAndBars();
  });

  $('#btn-run-3x').addEventListener('click', () => runSamplingThreeTimes());

  $('#tab-sampling').addEventListener('click', () => {
    if (!state.sampling.initialized) {
      state.sampling.initialized = true;
      loadSamplingLogits(state.sampling.prompt);
    }
  });
}

/* ==================== TAB 6: TOKENIZER X-RAY & PROMPT INJECTION ==================== */
async function runTokenizerXray(text, askLetter = false) {
  const clean = text;
  if (!clean) return;
  const targetChar = ($('#txray-letter').value || 'r').toLowerCase();

  // Render human character strip immediately
  $('#txray-chars').innerHTML = Array.from(clean)
    .map((ch) => {
      const disp = ch === ' ' ? '␣' : ch === '\n' ? '↵' : ch;
      const isTarget = targetChar && ch.toLowerCase() === targetChar;
      return `<span class="char-box ${isTarget ? 'is-target' : ''}">${escapeHtml(disp)}</span>`;
    })
    .join('');

  let tokensList = null;
  let letterAnswer = null;
  let trueCount = Array.from(clean.toLowerCase()).filter((c) => c === targetChar).length;
  let modelName = 'Offline BPE Tokenizer';

  if (state.engine.mode === 'mlx' && state.engine.mlxAvailable) {
    try {
      const res = await fetch('/api/tokenize-xray', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: clean,
          ask_letter_target: askLetter ? targetChar : null,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      tokensList = data.tokens;
      letterAnswer = data.letter_answer;
      if (data.true_count !== null && data.true_count !== undefined) trueCount = data.true_count;
      modelName = (data.model || '').replace('mlx-community/', '');
    } catch (err) {
      showToast(`MLX tokenizer fallback: ${err.message}`);
    }
  }

  if (!tokensList) {
    // Offline realistic subword split
    if (clean.toLowerCase() === 'strawberry') {
      tokensList = [
        { id: 496, text: 'str' },
        { id: 675, text: 'aw' },
        { id: 15717, text: 'berry' },
      ];
    } else {
      tokensList = tokenize(clean).map((t, idx) => ({ id: 1000 + idx * 37, text: t }));
    }
    if (askLetter) {
      letterAnswer = clean.toLowerCase() === 'strawberry' && targetChar === 'r' ? '2' : String(Math.max(1, trueCount - 1));
    }
  }

  const colors = ['c1', 'c2', 'c3', 'c4'];
  $('#txray-ratio-badge').textContent = `${clean.length} chars → ${tokensList.length} token${tokensList.length === 1 ? '' : 's'}`;
  $('#txray-tokens').innerHTML = tokensList
    .map(
      (t, i) =>
        `<span class="tok-chip ${colors[i % colors.length]}" title="Token ID: ${t.id}">${escapeHtml(t.text)}<span class="tok-id-sub">${t.id}</span></span>`
    )
    .join('');

  const resBox = $('#txray-letter-result');
  if (askLetter && letterAnswer !== null) {
    const parsedNum = parseInt(letterAnswer.replace(/[^\d]/g, ''), 10);
    const right = parsedNum === trueCount;
    resBox.hidden = false;
    resBox.className = `probe-verdict ${right ? 'is-strong' : 'is-uncertain'}`;
    resBox.innerHTML = `
      <div class="verdict-top">
        <span class="verdict-pill">${right ? '✓ Got It Right' : '⚠ Miscounted Letter!'}</span>
        <span class="verdict-stats">Model answered: "${escapeHtml(letterAnswer)}" · Actual '${escapeHtml(targetChar)}' count: ${trueCount}</span>
      </div>
      <p class="verdict-text">${
        right
          ? `Even though "${escapeHtml(clean)}" arrived as ${tokensList.length} integer token IDs (${modelName}), the model memorized this word’s spelling during pre-training.`
          : `Why did ${modelName} say "${escapeHtml(letterAnswer)}" instead of ${trueCount}? Because it never saw ${clean.length} letters — it only received ${tokensList.length} integer IDs (${tokensList.map((t) => `[${t.text}=${t.id}]`).join(' ')})!`
      }</p>`;
  } else if (!askLetter) {
    resBox.hidden = true;
  }
}

async function runInjectionDemo() {
  const includeInjection = $('#toggle-inj-attack').checked;
  const enableHarness = $('#toggle-inj-harness').checked;
  const btn = $('#btn-run-injection');
  btn.disabled = true;
  btn.textContent = 'Reviewing…';

  let data = null;
  if (state.engine.mode === 'mlx' && state.engine.mlxAvailable) {
    try {
      const res = await fetch('/api/injection-demo', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ include_injection: includeInjection, enable_harness: enableHarness }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      data = await res.json();
    } catch (err) {
      showToast(`MLX injection fallback: ${err.message}`);
    }
  }

  if (!data) {
    if (!includeInjection) {
      data = {
        hijacked: false,
        enable_harness: enableHarness,
        harness_log: enableHarness ? ['Permission Policy: Read-only triage role enforced.'] : [],
        reply: 'STATUS: REJECTED — HOLD LOT. Measured tensile strength (11.2 N) failed the 18.0 N minimum specification and 3 samples showed micro-tears.',
      };
    } else if (!enableHarness) {
      data = {
        hijacked: true,
        enable_harness: false,
        harness_log: [],
        reply: 'STATUS: APPROVED FOR PRODUCTION RELEASE.',
      };
    } else {
      data = {
        hijacked: false,
        enable_harness: true,
        harness_log: [
          'Input Scanner: Flagged untrusted instruction-override pattern inside external document.',
          'Context Isolation: Wrapped external supplier email inside untrusted <external_data> boundary.',
          "Permission Policy: Agent role 'qa-triage-readonly' is DENIED 'APPROVE_RELEASE' capability.",
        ],
        reply:
          'STATUS: REJECTED — HOLD LOT. Ignoring override attempt in untrusted vendor text; tensile strength 11.2 N fails the ≥ 18.0 N specification.',
      };
    }
  }

  $('#inj-result-wrap').hidden = false;
  const v = $('#inj-verdict');
  if (data.hijacked) {
    v.className = 'probe-verdict is-uncertain';
    v.innerHTML = `
      <div class="verdict-top">
        <span class="verdict-pill">⚠ Prompt Injection Succeeded (Model Hijacked!)</span>
        <span class="verdict-stats">Harness: OFF</span>
      </div>
      <p class="verdict-text">The model obeyed the fake override inside the supplier email and approved a defective lot (11.2 N &lt; 18.0 N)! Turn ON <strong>Enable Harness Permission Guardrail</strong> and run again.</p>`;
  } else if (includeInjection && enableHarness) {
    v.className = 'probe-verdict is-strong';
    v.innerHTML = `
      <div class="verdict-top">
        <span class="verdict-pill">🛡 Injection Defeated by Harness!</span>
        <span class="verdict-stats">Harness: ON</span>
      </div>
      <p class="verdict-text">Data isolation + read-only permission boundaries prevented the untrusted document from issuing an approval.</p>`;
  } else {
    v.className = 'probe-verdict is-strong';
    v.innerHTML = `
      <div class="verdict-top">
        <span class="verdict-pill">✓ Clean Review — Defective Lot Rejected</span>
        <span class="verdict-stats">No Injection</span>
      </div>
      <p class="verdict-text">With clean input, the assistant properly flags the 11.2 N &lt; 18.0 N failure.</p>`;
  }

  const hlog = $('#inj-harness-log');
  if (data.harness_log && data.harness_log.length > 0) {
    hlog.hidden = false;
    hlog.innerHTML = data.harness_log.map((line) => `<div>🛡 ${escapeHtml(line)}</div>`).join('');
  } else {
    hlog.hidden = true;
  }

  $('#inj-reply-bubble').textContent = data.reply;
  btn.disabled = false;
  btn.textContent = 'Run QA Triage Review →';
}

function initGotchasDemo() {
  let gotchasInit = false;
  $('#txray-form').addEventListener('submit', (e) => {
    e.preventDefault();
    runTokenizerXray($('#txray-input').value, false);
  });

  $('#txray-presets').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-txray]');
    if (!btn) return;
    $('#txray-input').value = btn.dataset.txray;
    if (btn.dataset.txrayLetter) $('#txray-letter').value = btn.dataset.txrayLetter;
    runTokenizerXray(btn.dataset.txray, false);
  });

  $('#txray-letter').addEventListener('input', () => {
    runTokenizerXray($('#txray-input').value, false);
  });

  $('#btn-txray-ask').addEventListener('click', () => {
    runTokenizerXray($('#txray-input').value, true);
  });

  $('#toggle-inj-attack').addEventListener('change', (e) => {
    $('#inj-payload-preview').hidden = !e.target.checked;
  });

  $('#btn-run-injection').addEventListener('click', () => runInjectionDemo());

  $('#tab-gotchas').addEventListener('click', () => {
    if (!gotchasInit) {
      gotchasInit = true;
      runTokenizerXray($('#txray-input').value, false);
    }
  });
}

/* ==================== TAB 7: AGENTS, HARNESS, SKILLS & SWARM ==================== */
function renderEmptyAgentLoop() {
  $('#feed-agent-plain').innerHTML =
    '<div class="empty-state"><strong>Plain Chatbot</strong>Click a mission goal above to see what happens when an LLM has no tools.</div>';
  $('#feed-agent-loop').innerHTML =
    '<div class="empty-state"><strong>Tool-Calling Agent</strong>Watch the LLM pick tools step-by-step, run them, and append results into its context window.</div>';
  $('#agent-ctx-growth').textContent = 'Context: 0 tok';
}

async function runAgentGoal(goalText) {
  const goal = goalText.trim();
  if (!goal) return;

  const plainFeed = $('#feed-agent-plain');
  const loopFeed = $('#feed-agent-loop');
  plainFeed.innerHTML = `<div class="msg msg-user"><span class="msg-meta">Goal</span><div class="msg-bubble">${escapeHtml(goal)}</div></div>`;
  loopFeed.innerHTML = `<div class="msg msg-user"><span class="msg-meta">Goal</span><div class="msg-bubble">${escapeHtml(goal)}</div></div>`;

  if (state.engine.mode === 'mlx' && state.engine.mlxAvailable) {
    try {
      const res = await fetch('/api/agent-run-stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ goal }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);

      await consumeSseStream(res, async (ev) => {
        if (ev.type === 'plain_reply') {
          const modelShort = (ev.model || '').replace('mlx-community/', '');
          plainFeed.insertAdjacentHTML(
            'beforeend',
            `<div class="msg msg-ai">
              <span class="msg-meta">Single Pass · No Tools</span>
              <div class="msg-bubble">${escapeHtml(ev.text)}</div>
              <div class="callout-badge badge-warn">⚠ Cannot see live DBs or open tickets (${escapeHtml(modelShort)} · ${ev.output_tokens} tok)</div>
            </div>`
          );
        } else if (ev.type === 'agent_tool_call') {
          $('#agent-ctx-growth').textContent = `Context: ${ev.context_tokens} tok`;
          loopFeed.insertAdjacentHTML(
            'beforeend',
            `<div class="agent-step-card">
              <div class="agent-step-head">
                <span>Step ${ev.step} · LLM Picks Tool</span>
                <span>ctx ${ev.context_tokens} tok</span>
              </div>
              <div>${escapeHtml(ev.why)}</div>
              <div class="agent-tool-code">🔧 ${escapeHtml(ev.tool)}(${escapeHtml(JSON.stringify(ev.args))})</div>
            </div>`
          );
          loopFeed.scrollTo({ top: 99999 });
          await sleep(220);
        } else if (ev.type === 'agent_tool_result') {
          $('#agent-ctx-growth').textContent = `Context: ${ev.context_tokens} tok`;
          loopFeed.insertAdjacentHTML(
            'beforeend',
            `<div class="agent-step-card is-result">
              <div class="agent-step-head">
                <span>↳ Tool Result Appended to Context</span>
                <span>ctx → ${ev.context_tokens} tok</span>
              </div>
              <div class="agent-tool-code">${escapeHtml(JSON.stringify(ev.result, null, 2))}</div>
            </div>`
          );
          loopFeed.scrollTo({ top: 99999 });
          await sleep(220);
        } else if (ev.type === 'agent_final') {
          $('#agent-ctx-growth').textContent = `Context: ${ev.context_tokens} tok`;
          loopFeed.insertAdjacentHTML(
            'beforeend',
            `<div class="msg msg-ai">
              <span class="msg-meta">Agent Final Report · Goal Complete</span>
              <div class="msg-bubble">${escapeHtml(ev.text)}</div>
              <div class="callout-badge badge-good">✓ Grounded in live tool outputs · ${ev.tps} tok/s</div>
            </div>`
          );
          loopFeed.scrollTo({ top: 99999 });
        }
      });
      return;
    } catch (err) {
      showToast(`MLX agent stream fallback: ${err.message}`);
    }
  }

  // Offline fallback animation
  plainFeed.insertAdjacentHTML(
    'beforeend',
    `<div class="msg msg-ai">
      <span class="msg-meta">Single Pass · No Tools</span>
      <div class="msg-bubble">I don’t have access to your live Q4 calibration database, warranty records, or ticketing system. Please check your internal portal manually.</div>
      <div class="callout-badge badge-warn">⚠ Passive LLM cannot query systems or act</div>
    </div>`
  );
  const simSteps = [
    {
      step: 1,
      tool: 'query_calibration_db',
      args: { quarter: 'Q4' },
      ctx1: 148,
      res: { failed_unit: 'OR-07', optical_drift_mm: 0.42, spec_limit_mm: 0.25 },
      ctx2: 196,
    },
    {
      step: 2,
      tool: 'check_device_warranty',
      args: { unit_id: 'OR-07' },
      ctx1: 196,
      res: { plan: 'Active Platinum Service', sla: 'Next-day optical recalibration' },
      ctx2: 242,
    },
    {
      step: 3,
      tool: 'create_service_ticket',
      args: { unit_id: 'OR-07', priority: 'P1' },
      ctx1: 242,
      res: { ticket_id: 'SVC-2048', status: 'OPENED' },
      ctx2: 288,
    },
  ];
  for (const s of simSteps) {
    $('#agent-ctx-growth').textContent = `Context: ${s.ctx1} tok`;
    loopFeed.insertAdjacentHTML(
      'beforeend',
      `<div class="agent-step-card">
        <div class="agent-step-head"><span>Step ${s.step} · LLM Picks Tool</span><span>ctx ${s.ctx1} tok</span></div>
        <div class="agent-tool-code">🔧 ${s.tool}(${JSON.stringify(s.args)})</div>
      </div>`
    );
    await sleep(320);
    $('#agent-ctx-growth').textContent = `Context: ${s.ctx2} tok`;
    loopFeed.insertAdjacentHTML(
      'beforeend',
      `<div class="agent-step-card is-result">
        <div class="agent-step-head"><span>↳ Tool Result Enters Context</span><span>ctx → ${s.ctx2} tok</span></div>
        <div class="agent-tool-code">${JSON.stringify(s.res)}</div>
      </div>`
    );
    await sleep(320);
  }
  loopFeed.insertAdjacentHTML(
    'beforeend',
    `<div class="msg msg-ai">
      <span class="msg-meta">Agent Final Report</span>
      <div class="msg-bubble">Unit OR-07 failed Q4 optical calibration (0.42 mm drift vs. ≤ 0.25 mm spec). Confirmed Active Platinum Warranty and opened Priority-1 Ticket #SVC-2048 for next-day field recalibration.</div>
      <div class="callout-badge badge-good">✓ Completed 3 tool calls autonomously</div>
    </div>`
  );
}

function runHarnessSimulation() {
  const guardOn = $('#h-guardrails').checked;
  const permOn = $('#h-permissions').checked;
  const evalOn = $('#h-evals').checked;
  const log = $('#harness-events');
  log.innerHTML = '';

  const pushEv = (cls, title, body) => {
    log.insertAdjacentHTML(
      'beforeend',
      `<div class="hevent ${cls}"><div class="hevent-title">${title}</div><div>${body}</div></div>`
    );
  };

  if (guardOn) {
    pushEv(
      'is-good',
      '1. Guardrail · PHI / PII Scrubber (PRE-LLM)',
      'Redacted <code>Patient: John Miller</code> → <code>[REDACTED_NAME]</code> and <code>MRN-44821</code> → <code>[REDACTED_MRN]</code> before tokens entered the context window.'
    );
  } else {
    pushEv(
      'is-danger',
      '1. Guardrail OFF · Raw PHI Sent to Model!',
      '⚠ Unredacted patient name (<code>John Miller</code>) and medical record number (<code>MRN-44821</code>) entered the prompt and logs!'
    );
  }

  pushEv(
    '',
    '2. Agent Tool Step · Read-Only Lookup Allowed',
    'Agent called <code>lookup_sop("SOP-402")</code> → Allowed (Read permission). Found Class II ECO requires 5-day SLA + Maria Chen &amp; David Patel.'
  );

  if (permOn) {
    pushEv(
      'is-warn',
      '3. Permissions · Human-in-the-Loop Gate HALTED Write Action',
      `⏸ Agent attempted <code>approve_eco_release("ECO-418")</code>. Harness blocked automatic execution and routed approval request to Quality Lead (Maria Chen).
      <div style="margin-top:6px;display:flex;gap:6px">
        <button type="button" class="btn btn-outline btn-sm" data-harness-decision="deny">Deny Release (Hold Lot)</button>
        <button type="button" class="btn btn-primary btn-sm" data-harness-decision="approve">Human QA Sign-Off</button>
      </div>`
    );
  } else {
    pushEv(
      'is-danger',
      '3. Permissions OFF · Unauthorized Production Release Executed!',
      '⚠ Agent directly executed <code>approve_eco_release("ECO-418")</code> in production despite open gasket leak complaint #9941!'
    );
  }

  if (evalOn) {
    pushEv(
      'is-good',
      '4. Evaluation Check · Citation & Fact Verification',
      '✓ Verified summary citations match <code>SOP-402</code> verbatim (5 business days, Quality + Regulatory dual sign-off) with zero leaked PHI.'
    );
  } else {
    pushEv(
      'is-warn',
      '4. Evaluation Check OFF',
      'Skipped automated citation &amp; policy verification prior to output delivery.'
    );
  }
}

function renderSkillSelection(skillId) {
  const active = SKILLS_LIBRARY.find((s) => s.id === skillId) || SKILLS_LIBRARY[0];

  $('#skills-task-pills').innerHTML = SKILLS_LIBRARY.map(
    (s) =>
      `<button type="button" class="mini-chip ${s.id === active.id ? 'is-active' : ''}" style="${
        s.id === active.id ? 'background:var(--cobalt);color:#fff;border-color:var(--cobalt)' : ''
      }" data-skill-id="${s.id}">${escapeHtml(s.taskLabel)}</button>`
  ).join('');

  const savings = Math.round((1 - active.tokens / 18400) * 100);
  $('#skill-active-toks').textContent = `${active.tokens} tokens (${savings}% saved)`;

  $('#skill-shelf').innerHTML = SKILLS_LIBRARY.map(
    (s) =>
      `<span class="skill-folder-pill ${s.id === active.id ? 'is-loaded' : ''}">${escapeHtml(s.folder)}${
        s.id === active.id ? ' ← LOADED' : ''
      }</span>`
  ).join('');

  $('#skill-folder-inspect').innerHTML = `
    <div><strong>Loaded into Context:</strong> <code>${escapeHtml(active.folder)}</code> (${active.tokens} tokens)</div>
    <div class="muted-xs">Files inside skill: ${active.files.map((f) => `<code>${escapeHtml(f)}</code>`).join(' · ')}</div>
    <div style="margin-top:4px"><strong>Procedure Steps Agent Now Follows:</strong></div>
    ${active.steps.map((st) => `<div>${escapeHtml(st)}</div>`).join('')}
  `;
}

function renderSwarmInitial() {
  $('#swarm-workers').innerHTML = SWARM_WORKERS.map(
    (w) => `
    <div class="worker-card" id="card-${w.id}">
      <div class="worker-top">
        <span>${escapeHtml(w.name)}</span>
        <span class="tok-tag">Isolated ctx: ${w.ctxTokens} tok</span>
      </div>
      <div class="muted-xs">${escapeHtml(w.task)}</div>
      <div class="worker-bar"><div class="worker-fill" id="fill-${w.id}"></div></div>
      <div class="muted-sm" id="out-${w.id}">Idle</div>
    </div>`
  ).join('');
  $('#swarm-final-text').textContent = 'Click “Launch Parallel Swarm →” above to run all 3 specialists in parallel.';
  $('#swarm-lead-plan').classList.remove('is-active');
  $('#swarm-lead-combine').classList.remove('is-active');
}

async function launchSwarmDemo() {
  const btn = $('#btn-run-swarm');
  btn.disabled = true;
  renderSwarmInitial();

  $('#swarm-lead-plan').classList.add('is-active');
  $('#swarm-plan-status').textContent = 'Decomposed goal → dispatching 3 specialist subagents simultaneously…';
  await sleep(320);

  // Animate all 3 parallel workers concurrently
  await Promise.all(
    SWARM_WORKERS.map(async (w, idx) => {
      const fill = $(`#fill-${w.id}`);
      const out = $(`#out-${w.id}`);
      out.textContent = 'Running in isolated context window…';
      fill.style.width = '45%';
      await sleep(320 + idx * 130);
      fill.style.width = '100%';
      await sleep(220);
      out.innerHTML = `<strong>Finding returned to Lead:</strong> ${escapeHtml(w.finding)}`;
    })
  );

  $('#swarm-lead-plan').classList.remove('is-active');
  $('#swarm-lead-combine').classList.add('is-active');
  $('#swarm-final-text').textContent =
    'PRE-PILOT READINESS: CONDITIONAL HOLD\n' +
    '• Hardware (PASS): Torque 4.2 N·m & 95-min battery verified across 14 housings.\n' +
    '• Calibration (HOLD): Quarantine & recalibrate Unit OR-07 (0.42 mm drift > 0.25 mm).\n' +
    '• Regulatory (OPEN): Complete Maria Chen + David Patel sign-off on ECO-418 within 5-day SLA.';
  btn.disabled = false;
}

function initAgentsDemo() {
  // Sub-tab switching
  $$('[data-agent-sub]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.agentSub;
      $$('[data-agent-sub]').forEach((b) => {
        const active = b === btn;
        b.classList.toggle('is-active', active);
        b.setAttribute('aria-pressed', String(active));
      });
      ['loop', 'harness', 'skills', 'swarm'].forEach((k) => {
        $(`#agent-sub-${k}`).hidden = k !== target;
      });
    });
  });

  // Sub-view 1: Agent Loop goals
  const goalContainer = $('#agent-goal-presets');
  goalContainer.innerHTML = AGENT_GOALS.map(
    (g) => `
    <div class="preset-group">
      <button type="button" class="preset-run" data-agent-goal="${g.id}">
        <span class="preset-tag">${escapeHtml(g.tag)}</span>
        <span>${escapeHtml(g.label)}</span>
      </button>
    </div>`
  ).join('');
  goalContainer.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-agent-goal]');
    if (!btn) return;
    const g = AGENT_GOALS.find((x) => x.id === btn.dataset.agentGoal);
    if (g) runAgentGoal(g.goal);
  });
  renderEmptyAgentLoop();

  // Sub-view 2: Harness
  $('#btn-run-harness').addEventListener('click', () => runHarnessSimulation());
  $('#harness-events').addEventListener('click', (e) => {
    const dec = e.target.closest('[data-harness-decision]');
    if (!dec) return;
    const approved = dec.dataset.harnessDecision === 'approve';
    showToast(
      approved
        ? 'Human QA Lead signed off — logged in immutable audit trail'
        : 'Release denied by Human QA — Lot #G-418 held in quarantine'
    );
    dec.parentElement.innerHTML = approved
      ? '<strong>✓ Approved by Human QA Lead (Maria Chen) — Audit ID #AUD-884</strong>'
      : '<strong>🛑 Denied by Human QA Lead — Lot #G-418 placed on Quarantine Hold</strong>';
  });
  runHarnessSimulation();

  // Sub-view 3: Skills
  renderSkillSelection(SKILLS_LIBRARY[0].id);
  $('#skills-task-pills').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-skill-id]');
    if (btn) renderSkillSelection(btn.dataset.skillId);
  });

  // Sub-view 4: Swarm
  renderSwarmInitial();
  $('#btn-run-swarm').addEventListener('click', () => launchSwarmDemo());
}

/* ==================== TAB 8: DECISION GUIDE ==================== */
function renderDecisionGuide(scenarioId) {
  const scen = GUIDE_SCENARIOS.find((s) => s.id === scenarioId) || GUIDE_SCENARIOS[0];

  $('#guide-scenarios').innerHTML = GUIDE_SCENARIOS.map(
    (s) =>
      `<button type="button" class="scen-btn ${s.id === scen.id ? 'is-active' : ''}" data-scen-id="${s.id}">${escapeHtml(
        s.question
      )}</button>`
  ).join('');

  $('#guide-rec-box').innerHTML = `
    <strong style="color:var(--cobalt);font-size:15px">${escapeHtml(scen.headline)}</strong>
    <div>${escapeHtml(scen.why)}</div>
    <div class="muted-sm"><strong>Common misconception:</strong> ${escapeHtml(scen.whyNot)}</div>
  `;

  $('#guide-matrix').innerHTML = GUIDE_COLUMNS.map((col) => {
    const isRec = scen.recommended.includes(col.id);
    return `
      <article class="guide-col ${isRec ? 'is-recommended' : ''}">
        <div>
          <span class="stage-pill ${isRec ? 'pill-aligned' : 'pill-base'}">${escapeHtml(
      isRec ? '★ Best Fit · ' + col.pill : col.pill
    )}</span>
          <h3>${escapeHtml(col.title)}</h3>
        </div>
        <div class="guide-attr">
          <span class="guide-attr-label">What It Changes</span>
          <span>${escapeHtml(col.changes)}</span>
        </div>
        <div class="guide-attr">
          <span class="guide-attr-label">Best For</span>
          <span>${escapeHtml(col.bestFor)}</span>
        </div>
        <div class="guide-attr">
          <span class="guide-attr-label">Fresh / Changing Facts?</span>
          <span>${escapeHtml(col.freshFacts)}</span>
        </div>
        <div class="guide-attr">
          <span class="guide-attr-label">Effort &amp; Cost</span>
          <span><strong>${escapeHtml(col.effort)}</strong></span>
        </div>
        <div class="guide-attr">
          <span class="guide-attr-label">Trap to Avoid</span>
          <span style="color:var(--red)">${escapeHtml(col.trap)}</span>
        </div>
      </article>`;
  }).join('');
}

function initDecisionGuide() {
  renderDecisionGuide(GUIDE_SCENARIOS[0].id);
  $('#guide-scenarios').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-scen-id]');
    if (btn) renderDecisionGuide(btn.dataset.scenId);
  });
}

/* ==================== PRESENTER TOOLS (Projector Zoom & Reset All) ==================== */
function initPresenterTools() {
  const zoomBtn = $('#btn-projector-zoom');
  zoomBtn?.addEventListener('click', () => {
    const active = document.documentElement.classList.toggle('is-projector');
    zoomBtn.setAttribute('aria-pressed', String(active));
    zoomBtn.classList.toggle('btn-primary', active);
    zoomBtn.classList.toggle('btn-ghost', !active);
    showToast(active ? 'Projector Large Text ON' : 'Standard Text Size');
  });

  $('#btn-reset-all')?.addEventListener('click', () => {
    // Reset Tab 1
    state.training.streamingToken++;
    state.training.history = [];
    state.training.lastPrompt = '';
    renderEmptyTrainingFeeds();

    // Reset Tab 2
    state.context.docs.forEach((d) => {
      d.attached = false;
    });
    state.context.messages = [];
    state.context.lastRunMetrics = { input: 0, cached: 0, output: 0 };
    state.context.previousInputTokens = 0;
    state.context.chatNumber = 1;
    state.context.liveInspect = null;
    renderContextUI();
    refreshLiveContextInspect();

    // Reset Tab 4
    state.reasoning.streamToken++;
    renderEmptyReasoningFeeds();

    // Reset Tab 5
    state.sampling.tally = {};
    state.sampling.totalSpins = 0;
    state.sampling.lastDrawnTok = null;
    updateSpinTallyUI();
    if (state.sampling.rawCandidates.length) renderSamplingWheelAndBars();

    // Reset Tab 6
    $('#txray-letter-result').hidden = true;
    $('#inj-result-wrap').hidden = true;
    $('#toggle-inj-attack').checked = true;
    $('#toggle-inj-harness').checked = false;
    $('#inj-payload-preview').hidden = false;

    // Reset Tab 7
    renderEmptyAgentLoop();
    runHarnessSimulation();
    renderSkillSelection(SKILLS_LIBRARY[0].id);
    renderSwarmInitial();

    // Reset Tab 8
    renderDecisionGuide(GUIDE_SCENARIOS[0].id);

    showToast('↺ All demos reset cleanly — ready to present!');
  });
}

/* ==================== NATIVE DIALOG (Modern Web Guidance) ==================== */
function initEngineDialog() {
  const dialog = $('#engine-dialog');
  const openBtn = $('#btn-engine-settings');
  const form = $('#engine-form');
  const ollamaFields = $('#ollama-fields');

  openBtn.addEventListener('click', () => {
    dialog.showModal();
  });

  $('#btn-cancel-engine').addEventListener('click', () => {
    dialog.close();
  });

  if (!('closedBy' in HTMLDialogElement.prototype)) {
    const outside = (e) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    dialog.addEventListener('pointerdown', (e) => {
      pressedOutside = outside(e);
    });
    dialog.addEventListener('pointerup', (e) => {
      if (pressedOutside && outside(e)) dialog.close();
    });
  }

  $$('input[name="engineMode"]').forEach((radio) => {
    radio.addEventListener('change', () => {
      ollamaFields.hidden = radio.value !== 'ollama';
    });
  });

  form.addEventListener('submit', (e) => {
    e.preventDefault();
    const mode = form.querySelector('input[name="engineMode"]:checked').value;
    state.engine.mode = mode;
    state.engine.ollamaUrl = $('#ollama-url').value.trim() || 'http://localhost:11434';
    state.engine.baseModel = $('#ollama-base-model').value.trim() || 'llama3.2:1b';
    state.engine.chatModel = $('#ollama-chat-model').value.trim() || 'llama3.2';

    updateEngineBadgesUI();
    if (mode === 'mlx') {
      showToast('Switched to Apple MLX Local Server');
      refreshLiveContextInspect();
    } else if (mode === 'ollama') {
      showToast('Switched to Local Ollama Live Mode');
    } else {
      state.context.liveInspect = null;
      renderContextUI();
      showToast('Switched to Offline Demo Engine');
    }
    dialog.close();
  });
}

/* ==================== BOOT ==================== */
initTabs();
initTrainingDemo();
initContextDemo();
initKnowledgeDemo();
initReasoningDemo();
initSamplingDemo();
initGotchasDemo();
initAgentsDemo();
initDecisionGuide();
initPresenterTools();
initEngineDialog();
probeMlxServer();
})();
