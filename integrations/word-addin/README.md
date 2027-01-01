# Redline for Microsoft Word

This task pane add-in connects Microsoft Word directly to a running Redline server. It checks either the selected text or every paragraph in the active document, shows both proofread passes with live status, locates exact occurrences inside Word, and applies surgical edits.

## Features

- **Selection and full-document checks** from the Home ribbon button (`Open Redline`).
- **Transparent two-stage pipeline**: Pass 1 (instant proofread) and Pass 2 (deep clarity rewrites) display live progress and a Cancel button.
- **Occurrence-accurate replacement**: Replacing a repeated word targets the exact occurrence rather than the first match in the paragraph.
- **Insertion and long-rewrite support**: Handles zero-width insertions (missing commas or words) and multi-clause rewrites longer than Word's 255-character search limit.
- **Synonym alternatives, category filters, and session-persistent Ignore**.
- **Granular clarity edits**: accept or ignore individual clarity and sentence-flow changes one by one.

## Requirements

Start your Redline server locally first:

```bash
uvicorn app.server_suite:app --host 127.0.0.1 --port 8130
```

The server automatically serves this add-in at `http://127.0.0.1:8130/word/taskpane.html`.

## Install on Windows (Word Desktop)

1. Create a local folder for add-in manifests (for example, `C:\OfficeAddins`) and copy `manifest.xml` into it.
2. Right-click that folder in File Explorer -> **Properties** -> **Sharing** -> **Share...** -> share it with your own Windows account and copy the network path (for example, `\\YOUR-PC\OfficeAddins`).
3. Open Microsoft Word -> **File** -> **Options** -> **Trust Center** -> **Trust Center Settings** -> **Trusted Add-in Catalogs**.
4. Paste the network path into **Catalog Url**, click **Add catalog**, check **Show in Menu**, and click **OK**.
5. Restart Microsoft Word.
6. Go to **Home** -> **Add-ins** -> **More Add-ins** -> **Shared Folder** -> select **Redline** -> **Add**.
7. Click **Open Redline** on the **Home** tab.

## Install on macOS (Word Desktop)

1. Copy `manifest.xml` into:
   ```bash
   ~/Library/Containers/com.microsoft.Word/Data/Documents/wef/
   ```
   (Create the `wef` folder if it does not exist.)
2. Restart Microsoft Word.
3. Go to **Home** -> **Add-ins** -> **My Add-ins** -> select **Redline**.

## Self-Hosting or Word on the Web

Microsoft Word on the Web requires HTTPS origins for add-in manifests.

1. Place your Redline server behind HTTPS (for example, Caddy or a local `mkcert` certificate).
2. Replace `http://127.0.0.1:8130` with your HTTPS origin inside `manifest.xml`.
3. In Word on the Web, open **Home** -> **Add-ins** -> **More Add-ins** -> **Upload My Add-in**, then select your updated `manifest.xml`.
