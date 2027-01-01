# Redline for LibreOffice Writer

This extension adds a top-level **Redline** menu to LibreOffice Writer with an interactive review panel and one-click mode commands.

## Features

- **Native Review Panel** (`Redline -> Open Review Panel...`): review suggestions one by one, inspect original and replacement text, view synonym alternatives, ignore individual edits, or accept all Pass 1 suggestions.
- **Transparent two-stage pipeline**: displays Pass 1 timing, deterministic status, and how many sentences were flagged for Pass 2 deep clarity before running Pass 2 on demand.
- **Formatting-preserving surgical edits**: modifies only the targeted span using a LibreOffice `XTextCursor`, keeping inline bold, italics, hyperlinks, and styles untouched.
- **Single-step Undo**: wraps batch edits in a Writer Undo context so `Ctrl+Z` reverts cleanly.
- **Saved settings**: stores your server URL and preferred mode in `~/.redline_libreoffice.json`.

## Requirements

Start your Redline server locally first:

```bash
uvicorn app.server_suite:app --host 127.0.0.1 --port 8130
```

## Install Option 1: Extension Package (Recommended)

1. Open LibreOffice Writer.
2. Go to **Tools** -> **Extension Manager** -> **Add...**
3. Select `RedlineWriter.oxt` from this folder.
4. Restart LibreOffice Writer.
5. Select text in a document and open **Redline** -> **Open Review Panel...** from the top menu bar.

To rebuild `RedlineWriter.oxt` after editing `redline_writer.py`:

```bash
python integrations/libreoffice/build_oxt.py
```

## Install Option 2: Manual Python Macro

1. Copy `redline_writer.py` into your LibreOffice user scripts folder:
   - **Windows**: `%APPDATA%\LibreOffice\4\user\Scripts\python\redline_writer.py`
   - **Linux**: `~/.config/libreoffice/4/user/Scripts/python/redline_writer.py`
   - **macOS**: `~/Library/Application Support/LibreOffice/4/user/Scripts/python/redline_writer.py`
2. In LibreOffice Writer, select text and open **Tools** -> **Macros** -> **Run Macro** -> **My Macros** -> **redline_writer** -> **open_redline_dialog**.
