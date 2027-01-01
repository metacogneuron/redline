# Redline Browser Extension (Chrome, Edge, Brave)

Production Manifest V3 extension that brings Redline's two-stage deterministic proofreading into any `<textarea>`, `<input>`, or rich-text `contenteditable` editor (Gmail, X/Twitter, LinkedIn, GitHub, Notion, Reddit).

## Features

- **HTTPS-safe Service Worker proxy (`background.js`):** Routes `/api/health`, `/api/check`, and `/api/rewrite` through the MV3 background worker so HTTPS sites can talk cleanly to your local `http://127.0.0.1:8130` server without Mixed-Content or CORS blocks.
- **Shadow DOM UI isolation:** Host-page stylesheets cannot distort Redline's floating popover, and Redline never leaks styles onto the website.
- **Formatting-preserving edits:** Uses native value setters for React/Vue/Angular inputs and DOM `TreeWalker` + `Range` / `insertText` for `contenteditable` editors to preserve bold text, links, and paragraphs.
- **Transparent 2-stage progress:** Displays live Pass 1 (instant proofread) and Pass 2 (deep clarity rewrites with Cancel) status, Writing Quality score, Tone label, mode switcher, synonym chips, `Accept all`, `Undo`, session-persistent `Ignore`, and per-site enable/disable toggle.

## Installation

1. Start your Redline server (`REDLINE_AUTO_DOWNLOAD=1 uvicorn app.server_suite:app --host 127.0.0.1 --port 8130`).
2. Open `chrome://extensions` (or `edge://extensions` / `brave://extensions`).
3. Enable **Developer mode**.
4. Click **Load unpacked** and select this `integrations/browser-extension` folder.
5. Click the Redline toolbar icon, confirm your server URL, and click **Test server** to verify `7 engines ready`.
