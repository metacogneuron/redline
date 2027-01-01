const DEFAULTS = {
  serverUrl: "http://127.0.0.1:8130",
  mode: "standard",
  autoCheck: true,
  disabledHosts: [],
};

const urlInput = document.getElementById("serverUrl");
const modeSelect = document.getElementById("mode");
const autoCheckInput = document.getElementById("autoCheck");
const siteRow = document.getElementById("siteRow");
const siteHostEl = document.getElementById("siteHost");
const siteEnabledInput = document.getElementById("siteEnabled");
const connPill = document.getElementById("connPill");
const statusEl = document.getElementById("status");

let currentHost = "";
let disabledHosts = [];

function setStatus(msg, cls = "") {
  statusEl.textContent = msg;
  statusEl.className = cls;
}

function testConnection(serverUrl) {
  connPill.textContent = "Checking...";
  connPill.className = "pill";
  chrome.runtime.sendMessage({ type: "REDLINE_HEALTH", serverUrl }, resp => {
    if (chrome.runtime.lastError || !resp || !resp.ok) {
      connPill.textContent = "Offline";
      connPill.className = "pill err";
      setStatus((resp && resp.error) || "Cannot reach Redline server.", "err");
      return;
    }
    connPill.textContent = "Connected";
    connPill.className = "pill ok";
    setStatus("Connected to Redline server.", "ok");
  });
}

chrome.storage.sync.get(DEFAULTS, data => {
  urlInput.value = data.serverUrl || DEFAULTS.serverUrl;
  modeSelect.value = data.mode || DEFAULTS.mode;
  autoCheckInput.checked = data.autoCheck !== false;
  disabledHosts = Array.isArray(data.disabledHosts) ? data.disabledHosts : [];
  testConnection(urlInput.value);

  chrome.tabs.query({ active: true, currentWindow: true }, tabs => {
    const tab = tabs && tabs[0];
    if (tab && tab.url && /^https?:\/\//.test(tab.url)) {
      try {
        currentHost = new URL(tab.url).hostname;
        siteRow.style.display = "flex";
        siteHostEl.textContent = currentHost;
        siteEnabledInput.checked = !disabledHosts.includes(currentHost);
      } catch {}
    }
  });
});

document.getElementById("testBtn").addEventListener("click", () => {
  const url = urlInput.value.trim() || DEFAULTS.serverUrl;
  testConnection(url);
});

document.getElementById("saveBtn").addEventListener("click", () => {
  const serverUrl = urlInput.value.trim().replace(/\/+$/, "") || DEFAULTS.serverUrl;
  const mode = modeSelect.value;
  const autoCheck = autoCheckInput.checked;
  let nextDisabled = disabledHosts.filter(h => h !== currentHost);
  if (currentHost && !siteEnabledInput.checked) {
    nextDisabled.push(currentHost);
  }
  disabledHosts = nextDisabled;

  chrome.storage.sync.set({ serverUrl, mode, autoCheck, disabledHosts }, () => {
    setStatus("Settings saved.", "ok");
    testConnection(serverUrl);
  });
});
