"""
Redline Writing Assistant for LibreOffice Writer (UNO Extension + Macro).

Works in two ways:
  1. Installed as RedlineWriter.oxt via Tools -> Extension Manager -> Add
     (registers a top-level "Redline" menu in Writer via XJobExecutor).
  2. Copied manually to LibreOffice's user Scripts/python/ folder and invoked
     via Tools -> Macros -> Run Macro.
"""

import json
import os
import urllib.error
import urllib.request

try:
    import uno
    import unohelper
    from com.sun.star.awt import XActionListener, XItemListener
    from com.sun.star.awt.MessageBoxType import ERRORBOX, INFOBOX, WARNINGBOX
    from com.sun.star.task import XJobExecutor

    HAS_UNO = True
except ImportError:
    HAS_UNO = False


IMPLEMENTATION_NAME = "org.metacogneuron.redline.writer.Executor"
SERVICE_NAMES = ("com.sun.star.task.Job",)
MODES = ("standard", "academic", "concise", "casual")
CONFIG_PATH = os.path.join(os.path.expanduser("~"), ".redline_libreoffice.json")

ENGINE_NAMES = {
    "engine1_rules": "Rules",
    "engine1_syntax": "Syntax tree",
    "engine2_gector": "GECToR",
    "engine3_compress": "Compress",
    "engine4_confusion": "Confusion MLM",
    "engine4_lexsub": "Synonyms MLM",
    "engine5_rewriter": "Flan-T5",
}


# ---------------------------------------------------------------------------
# Configuration and HTTP helpers (pure Python, testable outside LibreOffice)
# ---------------------------------------------------------------------------

def load_config() -> dict:
    defaults = {
        "server_url": os.environ.get("REDLINE_SERVER_URL", "http://127.0.0.1:8130").rstrip("/"),
        "mode": "standard",
    }
    try:
        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                if data.get("server_url"):
                    defaults["server_url"] = str(data["server_url"]).strip().rstrip("/")
                if data.get("mode") in MODES:
                    defaults["mode"] = data["mode"]
    except Exception:
        pass
    return defaults


def save_config(server_url: str, mode: str) -> None:
    cfg = {
        "server_url": server_url.strip().rstrip("/") or "http://127.0.0.1:8130",
        "mode": mode if mode in MODES else "standard",
    }
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh, indent=2)
    except Exception:
        pass


def _http_json(url: str, payload: dict = None, timeout: float = 20.0) -> dict:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_health(server_url: str) -> dict:
    return _http_json(f"{server_url.rstrip('/')}/api/health", payload=None, timeout=5.0)


def call_check(server_url: str, text: str, mode: str) -> dict:
    return _http_json(
        f"{server_url.rstrip('/')}/api/check",
        payload={"text": text, "mode": mode},
        timeout=25.0,
    )


def call_rewrite(server_url: str, text: str, mode: str) -> dict:
    return _http_json(
        f"{server_url.rstrip('/')}/api/rewrite",
        payload={"text": text, "mode": mode},
        timeout=45.0,
    )


def normalize_uno_text(raw: str) -> str:
    """Convert Windows CRLF to LF so character offsets match UNO XTextCursor steps."""
    return raw.replace("\r\n", "\n").replace("\r", "\n")


def compute_edit_bounds(text: str, char_start: int, char_end: int, orig_text: str, replacement: str):
    """Compute final (start, end, replacement) with clean spacing for insertions and deletions."""
    cs, ce, repl = char_start, char_end, replacement
    if cs == ce and repl and repl[0] not in ",.;:!?":
        if cs > 0 and not text[cs - 1].isspace():
            repl = " " + repl
        if ce < len(text) and not text[ce].isspace():
            repl = repl + " "
    elif repl == "" and orig_text:
        starts_upper = orig_text[0].isupper()
        ends_space = orig_text[-1].isspace()
        if not ends_space and ce < len(text) and text[ce] == " " and (cs == 0 or text[cs - 1] == " "):
            ce += 1
        elif not ends_space and cs > 0 and text[cs - 1] == " ":
            cs -= 1
        if (
            starts_upper
            and (cs == 0 or text[:cs].rstrip().endswith((".", "!", "?")))
            and ce < len(text)
            and text[ce].islower()
        ):
            repl = text[ce].upper()
            ce += 1
    return cs, ce, repl


def compute_quality_score(word_count: int, issue_count: int) -> int:
    words = max(word_count, 1)
    score = round(100 - (issue_count / (words ** 0.5)) * 18)
    return max(35, min(100, int(score)))


# ---------------------------------------------------------------------------
# UNO Document helpers (formatting-preserving surgical XTextCursor edits)
# ---------------------------------------------------------------------------

def _get_ctx_and_doc(ctx=None):
    if ctx is None:
        ctx = XSCRIPTCONTEXT.getComponentContext()  # noqa: F821
        doc = XSCRIPTCONTEXT.getDocument()  # noqa: F821
        return ctx, doc
    smgr = ctx.ServiceManager
    desktop = smgr.createInstanceWithContext("com.sun.star.frame.Desktop", ctx)
    doc = desktop.getCurrentComponent()
    return ctx, doc


def _show_message(ctx, doc, title: str, message: str, box_type=None) -> None:
    if not HAS_UNO or doc is None:
        return
    if box_type is None:
        box_type = INFOBOX
    try:
        frame = doc.getCurrentController().getFrame()
        parent_win = frame.getContainerWindow()
        toolkit = parent_win.getToolkit()
        box = toolkit.createMessageBox(parent_win, box_type, 1, title, message)
        box.execute()
    except Exception:
        pass


def _get_active_selection_range(doc):
    if doc is None or not hasattr(doc, "getCurrentSelection"):
        return None
    selection = doc.getCurrentSelection()
    if not selection or selection.getCount() == 0:
        return None
    for i in range(selection.getCount()):
        sel = selection.getByIndex(i)
        txt = sel.getString()
        if txt and txt.strip():
            return sel
    return None


def _apply_surgical_edit(sel_range, snapshot: str, char_start: int, char_end: int, orig_text: str, replacement: str) -> bool:
    """
    Replace only the targeted span inside sel_range using an XTextCursor.
    Leaves inline formatting (bold, italic, links, styles) outside the span untouched.
    """
    cs, ce, repl = compute_edit_bounds(snapshot, char_start, char_end, orig_text, replacement)
    expected = snapshot[cs:ce]
    text_obj = sel_range.getText()
    cursor = text_obj.createTextCursorByRange(sel_range.getStart())

    if cs > 0:
        cursor.goRight(cs, False)
    if ce > cs:
        cursor.goRight(ce - cs, True)

    current = normalize_uno_text(cursor.getString())
    if expected and current != expected:
        # Fallback: probe nearby offsets inside the selection in case an inline field shifted steps
        found = False
        for delta in (-2, -1, 1, 2, -3, 3, -5, 5):
            probe_start = cs + delta
            if probe_start < 0:
                continue
            probe = text_obj.createTextCursorByRange(sel_range.getStart())
            if probe_start > 0:
                probe.goRight(probe_start, False)
            if ce > cs:
                probe.goRight(ce - cs, True)
            if normalize_uno_text(probe.getString()) == expected:
                cursor = probe
                found = True
                break
        if not found:
            return False

    cursor.setString(repl)
    return True


def _apply_batch_to_selection(doc, sel_range, snapshot: str, suggestions: list) -> int:
    """Apply suggestions in reverse offset order inside a single Writer Undo group."""
    undo_mgr = doc.getUndoManager() if hasattr(doc, "getUndoManager") else None
    if undo_mgr is not None:
        undo_mgr.enterUndoContext("Redline Proofread")
    applied = 0
    try:
        ordered = sorted(suggestions, key=lambda x: (x["char_start"], x["char_end"]), reverse=True)
        for s in ordered:
            ok = _apply_surgical_edit(
                sel_range,
                snapshot,
                int(s["char_start"]),
                int(s["char_end"]),
                s.get("orig_text", ""),
                s.get("replacement", ""),
            )
            if ok:
                applied += 1
    finally:
        if undo_mgr is not None:
            undo_mgr.leaveUndoContext()
    return applied


# ---------------------------------------------------------------------------
# Interactive UNO Review Dialog
# ---------------------------------------------------------------------------

if HAS_UNO:
    class _BtnListener(unohelper.Base, XActionListener):
        def __init__(self, callback):
            self._cb = callback

        def actionPerformed(self, event):
            self._cb()

        def disposing(self, event):
            pass

    class _ListListener(unohelper.Base, XItemListener):
        def __init__(self, callback):
            self._cb = callback

        def itemStateChanged(self, event):
            self._cb()

        def disposing(self, event):
            pass


class RedlineReviewDialog:
    """Native LibreOffice UNO review panel with transparent Pass 1 and Pass 2 status."""

    def __init__(self, ctx, doc):
        self.ctx = ctx
        self.doc = doc
        self.cfg = load_config()
        self.sel_range = None
        self.snapshot = ""
        self.items = []         # Combined Pass 1 suggestions + Pass 2 rewrites
        self.flagged = []       # Sentences flagged by Pass 1 for Pass 2 clarity
        self.ignored_keys = set()
        self.dialog = None

    def _add_ctrl(self, dlg_model, svc, name, x, y, w, h, props=None):
        m = dlg_model.createInstance(f"com.sun.star.awt.UnoControl{svc}Model")
        m.Name = name
        m.PositionX = x
        m.PositionY = y
        m.Width = w
        m.Height = h
        if props:
            for k, v in props.items():
                setattr(m, k, v)
        dlg_model.insertByName(name, m)
        return m

    def _build_dialog(self):
        smgr = self.ctx.ServiceManager
        dlg_model = smgr.createInstanceWithContext("com.sun.star.awt.UnoControlDialogModel", self.ctx)
        dlg_model.Title = "Redline Writing Assistant"
        dlg_model.Width = 340
        dlg_model.Height = 278

        # Row 1: Server URL + Test
        self._add_ctrl(dlg_model, "FixedText", "lblUrl", 8, 9, 44, 12, {"Label": "Server URL:"})
        self._add_ctrl(dlg_model, "Edit", "txtUrl", 54, 7, 178, 14, {"Text": self.cfg["server_url"]})
        self._add_ctrl(dlg_model, "Button", "btnTest", 236, 6, 46, 16, {"Label": "Test"})
        self._add_ctrl(dlg_model, "FixedText", "lblHealth", 286, 9, 48, 12, {"Label": "Ready"})

        # Row 2: Mode + Check Selection
        self._add_ctrl(dlg_model, "FixedText", "lblMode", 8, 28, 44, 12, {"Label": "Mode:"})
        self._add_ctrl(
            dlg_model,
            "ListBox",
            "cmbMode",
            54,
            26,
            92,
            14,
            {"Dropdown": True, "StringItemList": MODES},
        )
        self._add_ctrl(dlg_model, "Button", "btnCheck", 154, 25, 84, 16, {"Label": "Check Selection"})
        self._add_ctrl(dlg_model, "Button", "btnPass2", 242, 25, 90, 16, {"Label": "Check Clarity"})

        # Row 3-4: Clean 2-stage editorial status + summary
        self._add_ctrl(dlg_model, "FixedText", "lblPass1", 8, 47, 324, 11, {"Label": "Grammar & style: Ready"})
        self._add_ctrl(dlg_model, "FixedText", "lblPass2", 8, 59, 324, 11, {"Label": "Clarity & flow: Ready"})
        self._add_ctrl(dlg_model, "FixedText", "lblSummary", 8, 72, 324, 11, {"Label": "Select text in Writer and click Check Selection."})

        # Suggestion ListBox
        self._add_ctrl(dlg_model, "ListBox", "lstSugs", 8, 86, 324, 96, {"Dropdown": False})

        # Detail Preview Box
        self._add_ctrl(
            dlg_model,
            "Edit",
            "txtDetail",
            8,
            187,
            324,
            56,
            {"MultiLine": True, "ReadOnly": True, "VScroll": True},
        )

        # Action Buttons
        self._add_ctrl(dlg_model, "Button", "btnApply", 8, 251, 76, 18, {"Label": "Apply Selected"})
        self._add_ctrl(dlg_model, "Button", "btnIgnore", 88, 251, 52, 18, {"Label": "Ignore"})
        self._add_ctrl(dlg_model, "Button", "btnAcceptAll", 144, 251, 88, 18, {"Label": "Accept All"})
        self._add_ctrl(dlg_model, "Button", "btnClose", 276, 251, 56, 18, {"Label": "Close"})

        dialog = smgr.createInstanceWithContext("com.sun.star.awt.UnoControlDialog", self.ctx)
        dialog.setModel(dlg_model)
        toolkit = smgr.createInstanceWithContext("com.sun.star.awt.Toolkit", self.ctx)
        dialog.createPeer(toolkit, None)

        # Pre-select saved mode
        mode_ctrl = dialog.getControl("cmbMode")
        mode_idx = MODES.index(self.cfg["mode"]) if self.cfg["mode"] in MODES else 0
        mode_ctrl.selectItemPos(mode_idx, True)

        # Wire listeners
        dialog.getControl("btnTest").addActionListener(_BtnListener(self.on_test))
        dialog.getControl("btnCheck").addActionListener(_BtnListener(self.on_check))
        dialog.getControl("btnPass2").addActionListener(_BtnListener(self.on_pass2))
        dialog.getControl("btnApply").addActionListener(_BtnListener(self.on_apply_selected))
        dialog.getControl("btnIgnore").addActionListener(_BtnListener(self.on_ignore_selected))
        dialog.getControl("btnAcceptAll").addActionListener(_BtnListener(self.on_accept_all))
        dialog.getControl("btnClose").addActionListener(_BtnListener(dialog.endExecute))
        dialog.getControl("lstSugs").addItemListener(_ListListener(self.on_select_item))

        self.dialog = dialog
        return dialog

    def _url(self) -> str:
        return self.dialog.getControl("txtUrl").getText().strip().rstrip("/") or "http://127.0.0.1:8130"

    def _mode(self) -> str:
        sel = self.dialog.getControl("cmbMode").getSelectedItem()
        return sel if sel in MODES else "standard"

    def _set_text(self, ctrl_name: str, text: str) -> None:
        self.dialog.getControl(ctrl_name).setText(text)

    def _item_key(self, it: dict) -> str:
        return f"{it.get('kind')}:{it.get('orig_text')}::{it.get('replacement')}::{it.get('engine', '')}"

    def _visible_items(self) -> list:
        return [it for it in self.items if self._item_key(it) not in self.ignored_keys]

    def _refresh_list(self) -> None:
        lst = self.dialog.getControl("lstSugs")
        lst.removeItems(0, lst.getItemCount())
        vis = self._visible_items()
        for idx, it in enumerate(vis):
            cat = (it.get("ui_group") or "clarity").capitalize()
            lbl = it.get("label") or "Suggestion"
            orig = it.get("orig_text") or "(insert)"
            repl = it.get("replacement") or "(remove)"
            if len(orig) > 36:
                orig = orig[:33] + "..."
            if len(repl) > 36:
                repl = repl[:33] + "..."
            line = f"[{cat}] {orig} -> {repl} ({lbl})"
            lst.addItem(line, idx)
        if vis:
            lst.selectItemPos(0, True)
            self.on_select_item()
        else:
            if self.flagged:
                self._set_text(
                    "txtDetail",
                    f"Grammar and style look clean. Click 'Check Clarity' to review {len(self.flagged)} sentence(s) for flow.",
                )
            else:
                self._set_text("txtDetail", "Your text looks clean.")

    def on_test(self):
        url = self._url()
        save_config(url, self._mode())
        try:
            check_health(url)
            self._set_text("lblHealth", "Ready")
        except Exception:
            self._set_text("lblHealth", "Offline")

    def on_check(self):
        url = self._url()
        mode = self._mode()
        save_config(url, mode)

        sel = _get_active_selection_range(self.doc)
        if sel is None:
            _show_message(
                self.ctx,
                self.doc,
                "Redline",
                "Select one or more sentences in LibreOffice Writer first, then click Check Selection.",
                WARNINGBOX,
            )
            return

        self.sel_range = sel
        self.snapshot = normalize_uno_text(sel.getString())
        self.items = []
        self.flagged = []
        self._set_text("lblPass1", "Pass 1 (Instant): Checking...")
        self._set_text("lblPass2", "Pass 2 (Clarity): Waiting for Pass 1...")

        try:
            res = call_check(url, self.snapshot, mode)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            self._set_text("lblPass1", "Pass 1 (Instant): Server unreachable")
            self._set_text("lblPass2", "Pass 2 (Clarity): Skipped")
            self._set_text("lblHealth", "Offline")
            _show_message(
                self.ctx,
                self.doc,
                "Redline Server Unreachable",
                f"Could not connect to {url}.\n\nStart your Redline server and try again.\nDetails: {exc}",
                ERRORBOX,
            )
            return

        self._set_text("lblHealth", "Ready")
        sugs = res.get("suggestions", [])
        self.flagged = res.get("flagged_for_rewrite", [])

        for s in sugs:
            item = dict(s)
            item["kind"] = "suggestion"
            self.items.append(item)

        words = len(self.snapshot.split())
        score = compute_quality_score(words, len(self._visible_items()))
        tone = res.get("tone_label", "Neutral")
        self._set_text("lblPass1", f"Grammar & style: Done ({len(sugs)} suggestion(s))")
        if self.flagged:
            self._set_text(
                "lblPass2",
                f"Clarity & flow: {len(self.flagged)} sentence(s) ready. Click 'Check Clarity'.",
            )
        else:
            self._set_text("lblPass2", "Clarity & flow: Done")
        self._set_text("lblSummary", f"Writing quality: {score}/100  |  Tone: {tone}  |  {words} words")
        self._refresh_list()

    def on_pass2(self):
        if not self.flagged:
            self._set_text("lblPass2", "Clarity & flow: Done")
            return
        url = self._url()
        mode = self._mode()
        added = 0
        total = len(self.flagged)
        for idx, fl in enumerate(self.flagged, start=1):
            self._set_text("lblPass2", f"Clarity & flow: Reviewing sentence {idx} of {total}...")
            try:
                res = call_rewrite(url, fl["text"], mode)
                rw_edits = res.get("edits") or []
                if res.get("changed") and rw_edits:
                    for ed in rw_edits:
                        cs = fl["char_start"] + int(ed["char_start"])
                        ce = fl["char_start"] + int(ed["char_end"])
                        overlaps = any(cs < int(ex["char_end"]) and int(ex["char_start"]) < ce for ex in self.items)
                        if overlaps:
                            continue
                        item = dict(ed)
                        item["kind"] = "suggestion"
                        item["char_start"] = cs
                        item["char_end"] = ce
                        self.items.append(item)
                        added += 1
                elif res.get("changed") and res.get("rewritten") and res["rewritten"].strip() != fl["text"].strip():
                    self.items.append(
                        {
                            "kind": "suggestion",
                            "ui_group": "clarity",
                            "label": "Rephrase sentence",
                            "engine": "engine5_rewriter",
                            "char_start": fl["char_start"],
                            "char_end": fl["char_end"],
                            "orig_text": fl["text"],
                            "replacement": res["rewritten"].strip(),
                            "alternatives": [],
                        }
                    )
                    added += 1
            except Exception:
                continue
        self.flagged = []
        self._set_text("lblPass2", f"Clarity & flow: Done ({added} suggestion(s))")
        self._refresh_list()

    def on_select_item(self):
        vis = self._visible_items()
        pos = self.dialog.getControl("lstSugs").getSelectedItemPos()
        if pos < 0 or pos >= len(vis):
            self._set_text("txtDetail", "")
            return
        it = vis[pos]
        lines = [
            f"Suggestion:  {it.get('label', 'Suggestion')}",
            f"Original:    {it.get('orig_text') or '(insert)'}",
            f"Replacement: {it.get('replacement') or '(remove)'}",
        ]
        alts = it.get("alternatives") or []
        if len(alts) > 1:
            lines.append("Alternatives: " + ", ".join(alts))
        self._set_text("txtDetail", "\n".join(lines))

    def on_apply_selected(self):
        vis = self._visible_items()
        pos = self.dialog.getControl("lstSugs").getSelectedItemPos()
        if pos < 0 or pos >= len(vis) or self.sel_range is None:
            return
        it = vis[pos]
        undo_mgr = self.doc.getUndoManager() if hasattr(self.doc, "getUndoManager") else None
        if undo_mgr is not None:
            undo_mgr.enterUndoContext("Redline Edit")
        try:
            ok = _apply_surgical_edit(
                self.sel_range,
                self.snapshot,
                int(it["char_start"]),
                int(it["char_end"]),
                it.get("orig_text", ""),
                it.get("replacement", ""),
            )
        finally:
            if undo_mgr is not None:
                undo_mgr.leaveUndoContext()

        if not ok:
            _show_message(
                self.ctx,
                self.doc,
                "Redline",
                "The selected text changed since the last check. Click Check Selection to refresh offsets.",
                WARNINGBOX,
            )
            return

        # Re-check automatically so remaining offsets stay accurate
        self.on_check()

    def on_ignore_selected(self):
        vis = self._visible_items()
        pos = self.dialog.getControl("lstSugs").getSelectedItemPos()
        if pos < 0 or pos >= len(vis):
            return
        self.ignored_keys.add(self._item_key(vis[pos]))
        self._refresh_list()

    def on_accept_all(self):
        if self.sel_range is None:
            return
        pass1_items = [it for it in self._visible_items() if it.get("kind") == "suggestion"]
        if not pass1_items:
            return
        applied = _apply_batch_to_selection(self.doc, self.sel_range, self.snapshot, pass1_items)
        self._set_text("lblSummary", f"Applied {applied} Pass 1 suggestion(s) while preserving formatting.")
        self.on_check()

    def run(self):
        dlg = self._build_dialog()
        # Run an initial check immediately if text is already selected
        if _get_active_selection_range(self.doc) is not None:
            self.on_check()
        else:
            self.on_test()
        dlg.execute()
        dlg.dispose()


# ---------------------------------------------------------------------------
# Entry points (Interactive Dialog + Fast One-Click Selection Macros)
# ---------------------------------------------------------------------------

def _quick_check_selection(mode: str, ctx=None):
    ctx, doc = _get_ctx_and_doc(ctx)
    cfg = load_config()
    sel = _get_active_selection_range(doc)
    if sel is None:
        _show_message(ctx, doc, "Redline", "Select text in LibreOffice Writer first.", WARNINGBOX)
        return

    snapshot = normalize_uno_text(sel.getString())
    try:
        res = call_check(cfg["server_url"], snapshot, mode)
    except Exception as exc:
        _show_message(
            ctx,
            doc,
            "Redline Server Unreachable",
            f"Could not connect to {cfg['server_url']}.\n\nStart your Redline server first.\nDetails: {exc}",
            ERRORBOX,
        )
        return

    sugs = res.get("suggestions", [])
    if not sugs:
        flagged = res.get("flagged_for_rewrite", [])
        if flagged:
            _show_message(
                ctx,
                doc,
                "Redline",
                f"Pass 1 found no instant edits ({res.get('elapsed_ms', 0)} ms), but flagged {len(flagged)} sentence(s) for Pass 2 clarity. Open the Redline Review Panel to inspect them.",
                INFOBOX,
            )
        else:
            _show_message(
                ctx,
                doc,
                "Redline",
                f"No changes needed for {mode} ({res.get('elapsed_ms', 0)} ms).",
                INFOBOX,
            )
        return

    applied = _apply_batch_to_selection(doc, sel, snapshot, sugs)
    _show_message(
        ctx,
        doc,
        "Redline",
        f"Applied {applied} {mode} edit(s) in {res.get('elapsed_ms', 0)} ms while preserving formatting. Use Ctrl+Z to undo.",
        INFOBOX,
    )


def open_redline_dialog(*args):
    ctx, doc = _get_ctx_and_doc()
    RedlineReviewDialog(ctx, doc).run()


def check_selection_standard(*args):
    _quick_check_selection("standard")


def check_selection_academic(*args):
    _quick_check_selection("academic")


def check_selection_concise(*args):
    _quick_check_selection("concise")


def check_selection_casual(*args):
    _quick_check_selection("casual")


g_exportedScripts = (
    open_redline_dialog,
    check_selection_standard,
    check_selection_academic,
    check_selection_concise,
    check_selection_casual,
)


# ---------------------------------------------------------------------------
# UNO Component Registration (used when installed as RedlineWriter.oxt)
# ---------------------------------------------------------------------------

if HAS_UNO:
    class RedlineJobExecutor(unohelper.Base, XJobExecutor):
        def __init__(self, ctx):
            self.ctx = ctx

        def trigger(self, args):
            action = str(args or "open_panel").strip().lower()
            ctx, doc = _get_ctx_and_doc(self.ctx)
            if action == "open_panel":
                RedlineReviewDialog(ctx, doc).run()
            elif action in MODES:
                _quick_check_selection(action, ctx=self.ctx)
            else:
                RedlineReviewDialog(ctx, doc).run()

    g_ImplementationHelper = unohelper.ImplementationHelper()
    g_ImplementationHelper.addImplementation(
        RedlineJobExecutor,
        IMPLEMENTATION_NAME,
        SERVICE_NAMES,
    )
