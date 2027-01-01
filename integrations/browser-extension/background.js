/**
 * Redline MV3 Background Service Worker.
 * Proxies API calls from HTTPS content scripts to local HTTP (127.0.0.1) or
 * self-hosted HTTPS Redline servers without Mixed-Content or CORS blocks.
 */

const DEFAULTS = {
  serverUrl: "http://127.0.0.1:8130",
  mode: "standard",
  autoCheck: true,
  disabledHosts: [],
};

async function getSettings() {
  return new Promise(resolve => {
    chrome.storage.sync.get(DEFAULTS, data => resolve({ ...DEFAULTS, ...data }));
  });
}

async function fetchJson(url, options = {}, timeoutMs = 25000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const resp = await fetch(url, { ...options, signal: controller.signal });
    if (!resp.ok) {
      const txt = await resp.text().catch(() => "");
      throw new Error(`HTTP ${resp.status}${txt ? `: ${txt.slice(0, 120)}` : ""}`);
    }
    return await resp.json();
  } catch (err) {
    if (err.name === "AbortError") {
      throw new Error("Request timed out");
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || !msg.type) return false;

  (async () => {
    const cfg = await getSettings();
    const base = (msg.serverUrl || cfg.serverUrl || DEFAULTS.serverUrl).trim().replace(/\/+$/, "");

    if (msg.type === "REDLINE_HEALTH") {
      const data = await fetchJson(`${base}/api/health`, { method: "GET" }, 6000);
      return { ok: true, data };
    }

    if (msg.type === "REDLINE_CHECK") {
      const data = await fetchJson(
        `${base}/api/check`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: msg.text, mode: msg.mode || cfg.mode }),
        },
        20000
      );
      return { ok: true, data };
    }

    if (msg.type === "REDLINE_REWRITE") {
      const data = await fetchJson(
        `${base}/api/rewrite`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: msg.text, mode: msg.mode || cfg.mode }),
        },
        45000
      );
      return { ok: true, data };
    }

    return { ok: false, error: `Unknown message type: ${msg.type}` };
  })()
    .then(sendResponse)
    .catch(err => sendResponse({ ok: false, error: err.message || "Redline server unreachable" }));

  return true;
});
