/**
 * Redline Production Browser Extension Content Script.
 * - Full Shadow DOM UI isolation (host CSS cannot break Redline; Redline CSS never leaks).
 * - Routes all API traffic through MV3 background.js (works cleanly on HTTPS Gmail, X, Notion, GitHub).
 * - Preserves rich-text formatting in contenteditable via DOM TreeWalker + Range replacement,
 *   and triggers native React/Vue/Angular input events on <textarea> / <input>.
 * - Transparent 2-stage pipeline (Pass 1 instant proofread + Pass 2 deep clarity rewrites),
 *   Writing Quality bar, Tone badge, mode switcher, Accept all, Undo, synonym chips, and Ignore memory.
 */

(() => {
  if (window.__redlineExtensionLoaded) return;
  window.__redlineExtensionLoaded = true;

  const DEFAULTS = {
    serverUrl: "http://127.0.0.1:8130",
    mode: "standard",
    autoCheck: true,
    disabledHosts: [],
  };

  const ENGINE_LABELS = {
    engine1_rules: "Rules",
    engine1_syntax: "Syntax tree",
    engine2_gector: "GECToR",
    engine3_compress: "Compress",
    engine4_confusion: "Confusion MLM",
    engine4_lexsub: "Synonyms MLM",
    engine5_rewriter: "Flan-T5",
  };

  let settings = { ...DEFAULTS };
  let activeEl = null;
  let suppressInputEvent = false;
  let clarityQueue = [];
  const clarityCache = new Map();
  let shadowHost = null;
  let shadowRoot = null;
  let badgeEl = null;
  let panelEl = null;
  let panelOpen = false;
  let debounceTimer = null;
  let checkSeq = 0;

  const state = {
    suggestions: [],
    rewriteCards: [],
    undoStack: [],
    ignoredKeys: new Set(),
    qualityScore: null,
    toneLabel: "",
    pass1Ms: 0,
    pass2Ms: 0,
    pass1Running: false,
    pass2Running: false,
    pass2Index: 0,
    pass2Total: 0,
    pass2Cancelled: false,
    errorMsg: "",
    lastText: "",
  };

  function isHostDisabled() {
    return Array.isArray(settings.disabledHosts) && settings.disabledHosts.includes(location.hostname);
  }

  if (chrome?.storage?.sync) {
    chrome.storage.sync.get(DEFAULTS, data => {
      settings = { ...DEFAULTS, ...data };
      if (isHostDisabled()) hideAll();
    });
    chrome.storage.onChanged.addListener(changes => {
      for (const k of Object.keys(changes)) settings[k] = changes[k].newValue;
      if (isHostDisabled()) hideAll();
      else if (activeEl && isEditable(activeEl)) {
        ensureShadowUI();
        positionUI();
        renderPanel();
      }
    });
  }

  function sugKey(s) {
    return `${s.orig_text}|||${s.replacement}|||${s.label}`;
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function isEditable(el) {
    if (!el || el === shadowHost) return false;
    if (el.tagName === "TEXTAREA") return !el.readOnly && !el.disabled;
    if (el.tagName === "INPUT") {
      const t = (el.type || "text").toLowerCase();
      return (t === "text" || t === "search") && !el.readOnly && !el.disabled;
    }
    if (el.isContentEditable) return true;
    return false;
  }

  function getText(el) {
    if (!el) return "";
    if (el.tagName === "TEXTAREA" || el.tagName === "INPUT") return el.value;
    return el.innerText || el.textContent || "";
  }

  function setNativeInputValue(el, value) {
    const proto = el.tagName === "TEXTAREA" ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
    if (setter) setter.call(el, value);
    else el.value = value;
    el.dispatchEvent(new InputEvent("input", { bubbles: true, inputType: "insertReplacementText" }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
  }

  /**
   * Surgically replace [start, end) inside a contenteditable element via DOM Text Nodes + Range
   * so inline bold, italic, links, and paragraph elements stay intact.
   */
  function replaceInContentEditable(el, start, end, replacement, expectedOrig) {
    const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT, null);
    const nodes = [];
    let offset = 0;
    let node;
    while ((node = walker.nextNode())) {
      const len = node.nodeValue.length;
      nodes.push({ node, start: offset, end: offset + len });
      offset += len;
    }

    // Verify exact substring across flattened text nodes; if newlines caused drift, search near offset
    const flat = nodes.map(n => n.node.nodeValue).join("");
    let sIdx = start;
    let eIdx = end;
    if (expectedOrig && flat.slice(sIdx, eIdx) !== expectedOrig) {
      const searchFrom = Math.max(0, start - 20);
      const found = flat.indexOf(expectedOrig, searchFrom);
      if (found === -1) return false;
      sIdx = found;
      eIdx = found + expectedOrig.length;
    }

    const startEntry = nodes.find(n => sIdx >= n.start && sIdx <= n.end);
    const endEntry = nodes.find(n => eIdx >= n.start && eIdx <= n.end);
    if (!startEntry || !endEntry) return false;

    const range = document.createRange();
    range.setStart(startEntry.node, sIdx - startEntry.start);
    range.setEnd(endEntry.node, eIdx - endEntry.start);

    el.focus();
    const sel = window.getSelection();
    sel.removeAllRanges();
    sel.addRange(range);

    // Prefer execCommand('insertText') so React/Draft.js/ProseMirror/Gmail receive native undoable edits
    let ok = false;
    try {
      ok = document.execCommand("insertText", false, replacement);
    } catch {
      ok = false;
    }
    if (!ok) {
      range.deleteContents();
      if (replacement) {
        const tn = document.createTextNode(replacement);
        range.insertNode(tn);
        range.setStartAfter(tn);
        range.collapse(true);
      }
      el.dispatchEvent(new InputEvent("input", { bubbles: true, inputType: "insertReplacementText" }));
    }
    return true;
  }

  function computeSplice(text, s, repl) {
    let start = s.char_start;
    let end = s.char_end;
    if (start < 0 || end > text.length || start > end) return null;
    if (s.orig_text && text.slice(start, end) !== s.orig_text) return null;

    let ins = repl;
    if (start === end && ins && !/^[,.;:!?]+$/.test(ins)) {
      if (start > 0 && !/\s/.test(text[start - 1])) ins = " " + ins;
      if (end < text.length && !/[\s,.;:!?]/.test(text[end])) ins = ins + " ";
    } else if (ins === "") {
      const startsUpper = s.orig_text && /^[A-Z]/.test(s.orig_text);
      const endsSpace = s.orig_text && /\s$/.test(s.orig_text);
      if (!endsSpace && end < text.length && text[end] === " " && (start === 0 || text[start - 1] === " ")) end++;
      else if (!endsSpace && start > 0 && text[start - 1] === " ") start--;
      if (startsUpper && (start === 0 || /[.!?]\s+$/.test(text.slice(0, start))) && end < text.length && /[a-z]/.test(text[end])) {
        ins = text[end].toUpperCase();
        end++;
      }
    }
    const updated = text.slice(0, start) + ins + text.slice(end);
    return { updated, start, end, ins, delta: ins.length - (end - start) };
  }

  function applyEditToActive(s, overrideRepl = null) {
    if (!activeEl) return false;
    const cur = getText(activeEl);
    const repl = overrideRepl !== null ? overrideRepl : s.replacement;
    const res = computeSplice(cur, s, repl);
    if (!res) return false;

    state.undoStack.push(cur);
    if (state.undoStack.length > 25) state.undoStack.shift();

    suppressInputEvent = true;
    try {
      if (activeEl.tagName === "TEXTAREA" || activeEl.tagName === "INPUT") {
        setNativeInputValue(activeEl, res.updated);
      } else {
        const expectedSpan = cur.slice(res.start, res.end);
        const ok = replaceInContentEditable(activeEl, res.start, res.end, res.ins, expectedSpan);
        if (!ok) return false;
      }
    } finally {
      suppressInputEvent = false;
    }

    state.lastText = getText(activeEl);
    state.suggestions = state.suggestions
      .filter(o => o.id !== s.id && !(o.char_start < res.end && res.start < o.char_end))
      .map(o => o.char_start >= res.end ? { ...o, char_start: o.char_start + res.delta, char_end: o.char_end + res.delta } : o);
    state.rewriteCards = state.rewriteCards
      .filter(rw => !(rw.char_start < res.end && res.start < rw.char_end))
      .map(rw => rw.char_start >= res.end ? { ...rw, char_start: rw.char_start + res.delta, char_end: rw.char_end + res.delta } : rw);
    for (const qItem of clarityQueue) {
      if (qItem.char_start < res.end && res.start < qItem.char_end) qItem.stale = true;
      else if (qItem.char_start >= res.end) {
        qItem.char_start += res.delta;
        qItem.char_end += res.delta;
      }
    }
    updateBadge();
    renderPanel();
    return true;
  }

  function applyRewriteCard(rw) {
    if (!activeEl) return;
    const cur = getText(activeEl);
    let cs = rw.char_start;
    let ce = rw.char_end;
    if (cur.slice(cs, ce) !== rw.orig) {
      const idx = cur.indexOf(rw.orig);
      if (idx === -1) { checkActive(); return; }
      cs = idx;
      ce = idx + rw.orig.length;
    }
    state.undoStack.push(cur);
    if (activeEl.tagName === "TEXTAREA" || activeEl.tagName === "INPUT") {
      setNativeInputValue(activeEl, cur.slice(0, cs) + rw.rewritten + cur.slice(ce));
    } else {
      replaceInContentEditable(activeEl, cs, ce, rw.rewritten, rw.orig);
    }
    state.rewriteCards = state.rewriteCards.filter(x => x.id !== rw.id);
    state.suggestions = [];
    state.lastText = getText(activeEl);
    updateBadge();
    renderPanel();
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(checkActive, 450);
  }

  function applyAllEdits() {
    if (!activeEl || !state.suggestions.length) return;
    const cur = getText(activeEl);
    state.undoStack.push(cur);
    const sorted = [...state.suggestions].sort((a, b) => b.char_start - a.char_start);

    if (activeEl.tagName === "TEXTAREA" || activeEl.tagName === "INPUT") {
      let text = cur;
      for (const s of sorted) {
        const res = computeSplice(text, s, s.replacement);
        if (res) text = res.updated;
      }
      setNativeInputValue(activeEl, text.replace(/ {2,}/g, " "));
    } else {
      for (const s of sorted) {
        const now = getText(activeEl);
        const res = computeSplice(now, s, s.replacement);
        if (res) replaceInContentEditable(activeEl, res.start, res.end, res.ins, now.slice(res.start, res.end));
      }
    }

    state.suggestions = [];
    state.rewriteCards = [];
    state.lastText = getText(activeEl);
    updateBadge();
    renderPanel();
    checkActive();
  }

  function undoLast() {
    if (!activeEl || !state.undoStack.length) return;
    const prev = state.undoStack.pop();
    if (activeEl.tagName === "TEXTAREA" || activeEl.tagName === "INPUT") {
      setNativeInputValue(activeEl, prev);
    } else {
      activeEl.focus();
      try { document.execCommand("undo"); } catch {}
    }
    checkActive();
  }

  function wordDiffHtml(orig, rewritten) {
    const a = orig.split(/\s+/).filter(Boolean);
    const b = rewritten.split(/\s+/).filter(Boolean);
    const m = a.length, n = b.length;
    if (m * n > 16000) return escapeHtml(rewritten);
    const dp = Array.from({ length: m + 1 }, () => new Int32Array(n + 1));
    for (let i = m - 1; i >= 0; i--) {
      for (let j = n - 1; j >= 0; j--) {
        dp[i][j] = a[i] === b[j] ? 1 + dp[i + 1][j + 1] : Math.max(dp[i + 1][j], dp[i][j + 1]);
      }
    }
    let i = 0, j = 0;
    const out = [];
    while (i < m && j < n) {
      if (a[i] === b[j]) { out.push(escapeHtml(a[i])); i++; j++; }
      else if (dp[i + 1][j] >= dp[i][j + 1]) { out.push(`<span class="del">${escapeHtml(a[i])}</span>`); i++; }
      else { out.push(`<span class="ins">${escapeHtml(b[j])}</span>`); j++; }
    }
    while (i < m) out.push(`<span class="del">${escapeHtml(a[i++])}</span>`);
    while (j < n) out.push(`<span class="ins">${escapeHtml(b[j++])}</span>`);
    return out.join(" ");
  }

  function sendRuntimeMessage(payload) {
    return new Promise(resolve => {
      try {
        chrome.runtime.sendMessage(payload, resp => {
          if (chrome.runtime.lastError) {
            resolve({ ok: false, error: chrome.runtime.lastError.message });
          } else {
            resolve(resp || { ok: false, error: "No response from background worker" });
          }
        });
      } catch (err) {
        resolve({ ok: false, error: err.message });
      }
    });
  }

  function ensureShadowUI() {
    if (shadowHost) return;
    shadowHost = document.createElement("div");
    shadowHost.id = "redline-ext-root";
    shadowHost.style.cssText = "all:initial;position:fixed;z-index:2147483646;top:0;left:0;pointer-events:none;";
    shadowRoot = shadowHost.attachShadow({ mode: "open" });

    shadowRoot.innerHTML = `
      <style>
        * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
        .badge {
          position: fixed; pointer-events: auto; display: none; align-items: center; gap: 6px;
          background: #151b26; color: #fff; font-size: 12px; font-weight: 600;
          padding: 5px 10px; border-radius: 999px; cursor: pointer; user-select: none;
          box-shadow: 0 4px 16px rgba(15,23,42,0.28); border: 1px solid rgba(255,255,255,0.14);
        }
        .badge:hover { background: #232d3f; }
        .dot { width: 7px; height: 7px; border-radius: 50%; background: #10b981; flex-shrink: 0; }
        .dot.edits { background: #d93848; }
        .dot.busy { width: 10px; height: 10px; background: transparent; border: 2px solid rgba(255,255,255,0.25); border-top-color: #60a5fa; animation: spin 0.75s linear infinite; }
        .dot.err { background: #f59e0b; }
        @keyframes spin { to { transform: rotate(360deg); } }

        .panel {
          position: fixed; pointer-events: auto; display: none; width: 360px; max-height: 470px;
          flex-direction: column; background: #fff; color: #151b26;
          border: 1px solid #d5dce6; border-radius: 12px;
          box-shadow: 0 14px 36px rgba(15,23,42,0.22); overflow: hidden;
        }
        .panel.open { display: flex; }
        .p-head {
          display: flex; align-items: center; justify-content: space-between; gap: 6px;
          padding: 10px 12px; background: #f8fafc; border-bottom: 1px solid #e5e9f0;
        }
        .p-brand { display: flex; align-items: center; gap: 6px; font-weight: 700; font-size: 13px; }
        .p-mark {
          width: 20px; height: 20px; border-radius: 5px; background: #151b26; color: #fff;
          display: inline-flex; align-items: center; justify-content: center; font-family: Georgia, serif;
          font-size: 12px; border-bottom: 2.5px solid #d93848;
        }
        .p-tools { display: flex; align-items: center; gap: 5px; }
        select.mode-sel {
          font-size: 11.5px; font-weight: 600; padding: 3px 6px; border-radius: 6px;
          border: 1px solid #cbd5e1; background: #fff; color: #151b26; cursor: pointer;
        }
        .p-meta {
          display: flex; align-items: center; justify-content: space-between; gap: 8px;
          padding: 7px 12px; background: #fff; border-bottom: 1px solid #eef2f6; font-size: 11.5px; color: #556072;
        }
        .q-wrap { display: flex; align-items: center; gap: 6px; }
        .q-bar { width: 54px; height: 5px; border-radius: 999px; background: #e2e8f0; overflow: hidden; }
        .q-fill { height: 100%; background: #0f8b6d; transition: width 0.2s; }
        .stage-strip {
          padding: 6px 12px; font-size: 11px; color: #556072; background: #f8fbff;
          border-bottom: 1px solid #e5edf8; display: flex; align-items: center; justify-content: space-between; gap: 8px;
        }
        .p-body { padding: 10px 12px; overflow-y: auto; flex: 1; display: flex; flex-direction: column; gap: 8px; }
        .p-foot {
          display: flex; align-items: center; justify-content: space-between; gap: 6px;
          padding: 8px 12px; background: #f8fafc; border-top: 1px solid #e5e9f0;
        }
        .card {
          border: 1px solid #e2e6ee; border-left: 3.5px solid #1d6fe8; border-radius: 8px;
          padding: 9px 10px; background: #fafbfd; font-size: 12.5px;
        }
        .card.correctness { border-left-color: #d93848; }
        .card.conciseness { border-left-color: #0f8b6d; }
        .card.tone { border-left-color: #6d4aff; }
        .card.rw { background: #f8fbff; }
        .c-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 5px; gap: 6px; }
        .c-lbl { font-size: 11px; font-weight: 700; color: #475569; }
        .c-eng { font-size: 10px; font-family: ui-monospace, SFMono-Regular, monospace; color: #64748b; background: #eef2f7; padding: 1px 6px; border-radius: 4px; }
        .c-diff { margin-bottom: 7px; line-height: 1.48; word-break: break-word; }
        .del { text-decoration: line-through; color: #d93848; background: #fef1f2; padding: 0 3px; border-radius: 3px; }
        .ins { color: #065f46; background: #ecfdf5; font-weight: 600; padding: 0 3px; border-radius: 3px; }
        .alts { display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 7px; }
        .alt-btn {
          border: 1px solid #cbd5e1; background: #fff; color: #1d6fe8; font-size: 11px;
          font-weight: 600; padding: 2px 7px; border-radius: 999px; cursor: pointer;
        }
        .alt-btn:hover { background: #eff6ff; }
        .btn {
          border: none; background: #151b26; color: #fff; font-size: 11.5px; font-weight: 600;
          padding: 4px 10px; border-radius: 6px; cursor: pointer;
        }
        .btn:hover { background: #263144; }
        .btn.sec { background: #fff; color: #475569; border: 1px solid #cbd5e1; }
        .btn.sec:hover { background: #f1f5f9; }
        .btn.sm { font-size: 11px; padding: 3px 7px; }
        .empty { text-align: center; color: #64748b; font-size: 12.5px; padding: 18px 8px; line-height: 1.5; }
        .err-box { background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; border-radius: 8px; padding: 9px 10px; font-size: 12px; }
      </style>
      <div class="badge" id="badge"><span class="dot" id="bDot"></span><span id="bTxt">Redline</span></div>
      <div class="panel" id="panel"></div>
    `;

    document.documentElement.appendChild(shadowHost);
    badgeEl = shadowRoot.getElementById("badge");
    panelEl = shadowRoot.getElementById("panel");

    badgeEl.addEventListener("mousedown", e => e.preventDefault());
    badgeEl.addEventListener("click", () => {
      panelOpen = !panelOpen;
      panelEl.classList.toggle("open", panelOpen);
      if (panelOpen) {
        positionUI();
        renderPanel();
        if (activeEl && getText(activeEl).trim() && getText(activeEl) !== state.lastText) checkActive();
      }
    });

    panelEl.addEventListener("mousedown", e => {
      if (e.target.tagName !== "SELECT") e.preventDefault();
    });

    panelEl.addEventListener("change", e => {
      if (e.target.classList.contains("mode-sel")) {
        settings.mode = e.target.value;
        chrome.storage?.sync?.set({ mode: settings.mode });
        checkActive();
      }
    });

    panelEl.addEventListener("click", e => {
      const alt = e.target.closest("[data-alt-id]");
      if (alt) {
        const s = state.suggestions.find(x => x.id === alt.dataset.altId);
        if (s) applyEditToActive(s, alt.dataset.altVal);
        return;
      }
      const btn = e.target.closest("[data-act]");
      if (!btn) return;
      const act = btn.dataset.act;
      if (act === "close") { panelOpen = false; panelEl.classList.remove("open"); }
      else if (act === "recheck") checkActive();
      else if (act === "accept-all") applyAllEdits();
      else if (act === "undo") undoLast();
      else if (act === "cancel-p2") {
        state.pass2Cancelled = true;
        state.pass2Running = false;
        checkSeq++;
        updateBadge();
        renderPanel();
      } else if (act === "reset-ignored") {
        state.ignoredKeys.clear();
        checkActive();
      } else if (act === "apply") {
        const s = state.suggestions.find(x => x.id === btn.dataset.id);
        if (s && !applyEditToActive(s)) checkActive();
      } else if (act === "ignore") {
        const s = state.suggestions.find(x => x.id === btn.dataset.id);
        if (s) state.ignoredKeys.add(sugKey(s));
        state.suggestions = state.suggestions.filter(x => x.id !== btn.dataset.id);
        updateBadge();
        renderPanel();
      } else if (act === "accept-rw") {
        const rw = state.rewriteCards.find(x => x.id === btn.dataset.id);
        if (rw) applyRewriteCard(rw);
      } else if (act === "dismiss-rw") {
        state.rewriteCards = state.rewriteCards.filter(x => x.id !== btn.dataset.id);
        updateBadge();
        renderPanel();
      }
    });
  }

  function hideAll() {
    if (badgeEl) badgeEl.style.display = "none";
    if (panelEl) { panelOpen = false; panelEl.classList.remove("open"); }
  }

  function positionUI() {
    if (!activeEl || !badgeEl) return;
    const rect = activeEl.getBoundingClientRect();
    if (rect.width < 100 || rect.height < 28 || rect.bottom < 0 || rect.top > window.innerHeight) {
      badgeEl.style.display = "none";
      return;
    }
    badgeEl.style.display = "inline-flex";
    const bTop = Math.max(8, Math.min(window.innerHeight - 36, rect.bottom - 34));
    const bLeft = Math.max(8, Math.min(window.innerWidth - 120, rect.right - 104));
    badgeEl.style.top = `${bTop}px`;
    badgeEl.style.left = `${bLeft}px`;

    if (panelOpen && panelEl) {
      const pHeight = 450;
      const pTop = bTop > pHeight + 16 ? bTop - pHeight - 8 : Math.min(window.innerHeight - pHeight - 10, bTop + 34);
      const pLeft = Math.max(10, Math.min(window.innerWidth - 372, bLeft - 256));
      panelEl.style.top = `${Math.max(10, pTop)}px`;
      panelEl.style.left = `${pLeft}px`;
    }
  }

  function updateBadge() {
    if (!badgeEl) return;
    const dot = shadowRoot.getElementById("bDot");
    const txt = shadowRoot.getElementById("bTxt");
    const total = state.suggestions.length + state.rewriteCards.length;

    if (state.pass1Running || state.pass2Running) {
      dot.className = "dot busy";
      txt.textContent = total > 0 ? `R · ${total}…` : "Checking…";
    } else if (state.errorMsg) {
      dot.className = "dot err";
      txt.textContent = "Offline";
    } else if (total > 0) {
      dot.className = "dot edits";
      txt.textContent = `R · ${total}`;
    } else {
      dot.className = "dot";
      txt.textContent = "Redline";
    }
  }

  function renderPanel() {
    if (!panelEl || !panelOpen) return;
    const total = state.suggestions.length + state.rewriteCards.length;
    const modeOpts = ["standard", "academic", "concise", "casual"]
      .map(m => `<option value="${m}" ${settings.mode === m ? "selected" : ""}>${m[0].toUpperCase() + m.slice(1)}</option>`)
      .join("");

    let stageText = "Ready";
    if (state.pass1Running) stageText = "Checking grammar and style...";
    else if (state.pass2Running) stageText = `Reviewing clarity (${state.pass2Index} of ${state.pass2Total})...`;
    else if (state.pass2Cancelled) stageText = "Clarity review stopped";
    else if (state.pass1Ms > 0) stageText = "Review complete";

    let bodyHtml = "";
    if (state.errorMsg) {
      bodyHtml = `<div class="err-box">${escapeHtml(state.errorMsg)}<br/><small>Verify your Redline server URL in the extension popup.</small></div>`;
    } else if (state.pass1Running) {
      bodyHtml = `<div class="empty">Checking your draft...</div>`;
    } else {
      if (state.pass2Running) {
        bodyHtml += `<div class="card rw"><div class="c-top"><span class="c-lbl">Reviewing clarity and flow (${state.pass2Index} of ${state.pass2Total})</span><button class="btn sec sm" data-act="cancel-p2">Stop</button></div><div style="font-size:11.5px;color:#556072;">Checking sentence structure and flow...</div></div>`;
      }
      if (total === 0 && !state.pass2Running) {
        bodyHtml += `<div class="empty">Your text looks clean.</div>`;
      }
      for (const s of state.suggestions) {
        const alts = s.alternatives?.length
          ? `<div class="alts">${s.alternatives.map(a => `<button class="alt-btn" data-alt-id="${s.id}" data-alt-val="${escapeHtml(a)}">${escapeHtml(a)}</button>`).join("")}</div>`
          : "";
        const isLong = s.orig_text && s.orig_text.length > 48 && s.replacement;
        const diffHtml = isLong
          ? wordDiffHtml(s.orig_text, s.replacement)
          : `${s.orig_text ? `<span class="del">${escapeHtml(s.orig_text)}</span> ` : ""}&rarr; ${s.replacement ? `<span class="ins">${escapeHtml(s.replacement)}</span>` : `<em>remove</em>`}`;
        bodyHtml += `
          <div class="card ${s.ui_group}">
            <div class="c-top">
              <span class="c-lbl">${escapeHtml(s.label)}</span>
            </div>
            <div class="c-diff">${diffHtml}</div>
            ${alts}
            <div>
              <button class="btn sm" data-act="apply" data-id="${s.id}">Apply</button>
              <button class="btn sec sm" data-act="ignore" data-id="${s.id}">Ignore</button>
            </div>
          </div>`;
      }
      for (const rw of state.rewriteCards) {
        bodyHtml += `
          <div class="card rw">
            <div class="c-top">
              <span class="c-lbl">Rephrase sentence</span>
            </div>
            <div class="c-diff">${wordDiffHtml(rw.orig, rw.rewritten)}</div>
            <div>
              <button class="btn sm" data-act="accept-rw" data-id="${rw.id}">Apply</button>
              <button class="btn sec sm" data-act="dismiss-rw" data-id="${rw.id}">Ignore</button>
            </div>
          </div>`;
      }
    }

    const qHtml = state.qualityScore !== null
      ? `<span class="q-wrap">Quality <strong>${state.qualityScore}</strong> <span class="q-bar"><span class="q-fill" style="width:${state.qualityScore}%"></span></span></span>`
      : `<span>Redline</span>`;

    panelEl.innerHTML = `
      <div class="p-head">
        <span class="p-brand"><span class="p-mark">R</span>Redline</span>
        <div class="p-tools">
          <select class="mode-sel">${modeOpts}</select>
          <button class="btn sec sm" data-act="recheck">Check</button>
          <button class="btn sec sm" data-act="close">&times;</button>
        </div>
      </div>
      <div class="p-meta">
        ${qHtml}
        <span>${escapeHtml(state.toneLabel || "")}</span>
      </div>
      <div class="stage-strip">
        <span>${escapeHtml(stageText)}</span>
      </div>
      <div class="p-body">${bodyHtml}</div>
      <div class="p-foot">
        <div>
          ${state.undoStack.length ? `<button class="btn sec sm" data-act="undo">Undo</button>` : ""}
          ${state.ignoredKeys.size ? `<button class="btn sec sm" data-act="reset-ignored">Reset ignored (${state.ignoredKeys.size})</button>` : ""}
        </div>
        ${state.suggestions.length > 1 ? `<button class="btn sm" data-act="accept-all">Accept all (${state.suggestions.length})</button>` : ""}
      </div>
    `;
  }

  async function checkActive() {
    if (!activeEl || isHostDisabled()) return;
    const text = getText(activeEl);
    const seq = ++checkSeq;

    if (!text.trim() || text.trim().length < 4) {
      state.suggestions = [];
      state.rewriteCards = [];
      state.qualityScore = null;
      state.toneLabel = "";
      state.pass1Running = false;
      state.pass2Running = false;
      state.pass1Ms = 0;
      state.pass2Ms = 0;
      state.errorMsg = "";
      updateBadge();
      renderPanel();
      return;
    }

    state.lastText = text;
    state.pass1Running = true;
    state.pass2Running = false;
    state.pass2Cancelled = false;
    state.errorMsg = "";
    updateBadge();
    renderPanel();

    const resp = await sendRuntimeMessage({ type: "REDLINE_CHECK", text, mode: settings.mode });
    if (seq !== checkSeq || getText(activeEl) !== text) return;

    state.pass1Running = false;
    if (!resp.ok) {
      state.errorMsg = resp.error || "Could not reach Redline server";
      updateBadge();
      renderPanel();
      return;
    }

    const d = resp.data;
    state.suggestions = (d.suggestions || []).filter(s => !state.ignoredKeys.has(sugKey(s)));
    state.rewriteCards = [];
    state.qualityScore = typeof d.quality_score === "number" ? d.quality_score : null;
    state.toneLabel = d.tone_label || "";
    state.pass1Ms = d.elapsed_ms || 0;
    state.pass2Ms = 0;

    const flagged = (d.flagged_for_rewrite || []).slice(0, 12).map(f => ({ ...f, stale: false }));
    const hasRewriter = d.engines && d.engines.engine5b_rewriter;
    clarityQueue = flagged;

    if (hasRewriter && flagged.length > 0) {
      const pending = [];
      for (const fl of flagged) {
        const cKey = `${settings.mode}|||${fl.text}`;
        if (clarityCache.has(cKey)) {
          const cached = clarityCache.get(cKey);
          if (cached.length > 0 && getText(activeEl).slice(fl.char_start, fl.char_end) === fl.text) {
            for (let j = 0; j < cached.length; j++) {
              const ed = cached[j];
              const shifted = {
                ...ed,
                id: `${ed.id || "rw"}_${fl.char_start}_${j}`,
                char_start: fl.char_start + ed.char_start,
                char_end: fl.char_start + ed.char_end,
              };
              if (state.ignoredKeys.has(sugKey(shifted))) continue;
              if (state.suggestions.some(ex => shifted.char_start < ex.char_end && ex.char_start < shifted.char_end)) continue;
              state.suggestions.push(shifted);
            }
          }
        } else {
          pending.push(fl);
        }
      }
      state.suggestions.sort((a, b) => a.char_start - b.char_start || a.char_end - b.char_end);

      if (pending.length > 0) {
        state.pass2Running = true;
        state.pass2Total = pending.length;
        state.pass2Index = 1;
        updateBadge();
        renderPanel();

        for (let i = 0; i < pending.length; i++) {
          if (seq !== checkSeq) return;
          const fl = pending[i];
          if (fl.stale || getText(activeEl).slice(fl.char_start, fl.char_end) !== fl.text) continue;
          state.pass2Index = i + 1;
          renderPanel();
          const rwResp = await sendRuntimeMessage({ type: "REDLINE_REWRITE", text: fl.text, mode: settings.mode });
          if (seq !== checkSeq) return;
          if (rwResp.ok && rwResp.data) {
            state.pass2Ms += rwResp.data.elapsed_ms || 0;
            let sentEdits = [];
            const rwEdits = Array.isArray(rwResp.data.edits) ? rwResp.data.edits : [];
            if (rwResp.data.changed && rwEdits.length > 0) {
              sentEdits = rwEdits;
            } else if (rwResp.data.changed && rwResp.data.rewritten && rwResp.data.rewritten !== fl.text) {
              sentEdits = [{
                id: `rw_${i}_${fl.char_start}`,
                char_start: 0,
                char_end: fl.text.length,
                orig_text: fl.text,
                replacement: rwResp.data.rewritten,
                label: "Rephrase sentence",
                ui_group: "clarity",
                engine: "engine5_rewriter",
              }];
            }
            const cKey = `${settings.mode}|||${fl.text}`;
            if (clarityCache.size > 200) clarityCache.delete(clarityCache.keys().next().value);
            clarityCache.set(cKey, sentEdits);

            if (!fl.stale && sentEdits.length > 0 && getText(activeEl).slice(fl.char_start, fl.char_end) === fl.text) {
              let added = 0;
              for (let j = 0; j < sentEdits.length; j++) {
                const ed = sentEdits[j];
                const shifted = {
                  ...ed,
                  id: `${ed.id || "rw"}_${fl.char_start}_${j}`,
                  char_start: fl.char_start + ed.char_start,
                  char_end: fl.char_start + ed.char_end,
                };
                if (state.ignoredKeys.has(sugKey(shifted))) continue;
                if (state.suggestions.some(ex => shifted.char_start < ex.char_end && ex.char_start < shifted.char_end)) continue;
                state.suggestions.push(shifted);
                added++;
              }
              if (added > 0) {
                state.suggestions.sort((a, b) => a.char_start - b.char_start || a.char_end - b.char_end);
                updateBadge();
                renderPanel();
              }
            }
          }
        }
        if (seq !== checkSeq) return;
        state.pass2Running = false;
      }
      clarityQueue = [];
    }

    updateBadge();
    renderPanel();
  }

  document.addEventListener("focusin", e => {
    if (isHostDisabled()) return;
    const el = e.target;
    if (isEditable(el)) {
      if (activeEl !== el) {
        activeEl = el;
        state.suggestions = [];
        state.rewriteCards = [];
        state.undoStack = [];
        state.lastText = "";
      }
      ensureShadowUI();
      positionUI();
      updateBadge();
      if (settings.autoCheck && getText(el).trim().length >= 4) {
        clearTimeout(debounceTimer);
        debounceTimer = setTimeout(checkActive, 600);
      }
    }
  });

  document.addEventListener("input", e => {
    if (suppressInputEvent || isHostDisabled() || e.target !== activeEl) return;
    positionUI();
    if (settings.autoCheck) {
      clearTimeout(debounceTimer);
      debounceTimer = setTimeout(checkActive, 800);
    }
  });

  window.addEventListener("scroll", positionUI, true);
  window.addEventListener("resize", positionUI);
})();
