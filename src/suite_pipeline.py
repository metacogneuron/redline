"""
Redline Suite — Unified 5-Engine CPU-Native Orchestrator.

Combines all five specialized engines with zero LLM autoregressive bottlenecks:
  - Engine 1: Instant Mechanics, Spelling, PlainLanguage Idioms, Buried Verbs, Passive Voice, Register (< 25 ms/para)
  - Engine 2: Redline-GECToR (RoBERTa-base INT8 ONNX, ~35-55 ms/sent) — Always-on grammar
  - Engine 3: Redline-Compress (RoBERTa-base INT8 ONNX, ~25-35 ms/sent) — Concise token deletion
  - Engine 4: Formality Regressor + 1-Pass RoBERTa MLM Contextual Synonym Engine (~35-50 ms/sent)
  - Engine 5: Selective Triage Classifier (~20 ms/sent) + Flan-T5-Base CTranslate2 INT8 (~400-700 ms ONLY on flagged sentences)

Every engine degrades gracefully if its ONNX/CT2 artifact is not yet present on disk.
"""

from dataclasses import dataclass, asdict
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from src.confusion_engine import ConfusionSetEngine
from src.gector_codec import KEEP_TAG, START_TOKEN, apply_tags, detokenize, tokenize, tokenize_with_spans
from src.lexsub_engine import LexSubEngine
from src.rules_engine import RulesEngine, _find_protected_spans


@dataclass
class SuiteSuggestion:
    id: str
    char_start: int
    char_end: int
    orig_text: str
    replacement: str
    label: str
    ui_group: str  # correctness | clarity | conciseness | tone | rewrite
    engine: str
    alternatives: Optional[List[str]] = None

    def to_dict(self):
        d = asdict(self)
        if not d["alternatives"]:
            d.pop("alternatives", None)
        return d


class OnnxGectorEngine:
    def __init__(self, model_dir: Path):
        onnx_path = model_dir / "redline_gector_roberta_int8.onnx"
        vocab_path = model_dir / "tag_vocab.json"
        cfg_path = model_dir / "gector_config.json"
        tok_dir = model_dir / "redline_gector_hf"

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self.tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), add_prefix_space=True)
        self.id2tag = json.loads(vocab_path.read_text(encoding="utf-8"))
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.keep_bias = float(cfg.get("keep_bias", 0.8))
        self.punct_keep_bias = 0.25
        self.case_keep_bias = 0.30
        self.max_iters = int(cfg.get("max_iters", 3))
        self.punct_tag_ids = {
            i for i, tag in enumerate(self.id2tag)
            if tag in (
                "$APPEND_,", "$APPEND_;", "$REPLACE_;", "$REPLACE_,",
                "$APPEND_.", "$REPLACE_.", "$APPEND_:", "$REPLACE_:", "$APPEND_?",
            )
        }
        self.cap_tag_ids = {
            i for i, tag in enumerate(self.id2tag)
            if tag == "$TRANSFORM_CASE_CAPITAL"
        }

    def correct(self, sentence: str) -> str:
        cur_tokens = tokenize(sentence)
        if len(cur_tokens) < 3:
            return sentence
        for _ in range(self.max_iters):
            words = [START_TOKEN] + cur_tokens
            enc = self.tokenizer(words, is_split_into_words=True, truncation=True, max_length=160, return_tensors="np")
            word_ids = enc.word_ids(batch_index=0)
            logits = self.session.run(None, {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            })[0][0]

            # Apply standard keep_bias for word edits, a lighter bias for punctuation tags,
            # and a lighter bias for capitalization of lowercase proper nouns.
            adjusted = logits.copy()
            if self.keep_bias != 0.0:
                non_keep_best = np.argmax(logits[:, 1:], axis=-1) + 1
                is_punct = np.isin(non_keep_best, list(self.punct_tag_ids))
                is_cap = np.isin(non_keep_best, list(self.cap_tag_ids))
                bias = np.where(is_punct, self.punct_keep_bias, np.where(is_cap, self.case_keep_bias, self.keep_bias))
                adjusted[:, 0] += bias
            pred_ids = np.argmax(adjusted, axis=-1).tolist()

            word_tags = [KEEP_TAG] * len(words)
            seen = set()
            for pos, wid in enumerate(word_ids):
                if wid is not None and wid not in seen and wid < len(words):
                    seen.add(wid)
                    word_tags[wid] = self.id2tag[pred_ids[pos]]
            if all(t == KEEP_TAG for t in word_tags):
                break
            new_tokens = apply_tags(cur_tokens, word_tags)
            if new_tokens == cur_tokens:
                break
            cur_tokens = new_tokens
        return detokenize(cur_tokens)


class OnnxCompressEngine:
    def __init__(self, model_dir: Path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model_dir / "redline_compress_int8.onnx"), opts, providers=["CPUExecutionProvider"])
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir / "engine3_compress_hf"), add_prefix_space=True)
        cfg = json.loads((model_dir / "compress_config.json").read_text(encoding="utf-8"))
        self.threshold = max(0.72, float(cfg.get("delete_threshold", 0.75)))

    def suggest_deletions(self, sentence: str) -> List[Tuple[int, int, str]]:
        span_toks = tokenize_with_spans(sentence)
        if len(span_toks) < 8:
            return []
        words = [t.text for t in span_toks]
        enc = self.tokenizer(words, is_split_into_words=True, truncation=True, max_length=128, return_tensors="np")
        word_ids = enc.word_ids(batch_index=0)
        logits = self.session.run(None, {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        })[0][0]
        # Softmax for class 1 (DELETE)
        e = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        p_del = e[:, 1] / np.sum(e, axis=-1)

        del_flags = [False] * len(words)
        seen = set()
        for pos, wid in enumerate(word_ids):
            if wid is not None and wid not in seen and wid < len(words):
                seen.add(wid)
                # Never delete first word, numbers, punctuation, or proper nouns
                tok = words[wid]
                if wid > 0 and tok.isalpha() and not tok[0].isupper() and p_del[pos] >= self.threshold:
                    del_flags[wid] = True

        # Group contiguous deleted words into clean phrase spans (1 to 4 words max)
        spans = []
        i = 0
        while i < len(del_flags):
            if del_flags[i]:
                j = i
                while j < len(del_flags) and del_flags[j]:
                    j += 1
                if 1 <= (j - i) <= 4:
                    cs = span_toks[i].start
                    ce = span_toks[j - 1].end
                    spans.append((cs, ce, sentence[cs:ce]))
                i = j
            else:
                i += 1
        return spans


class OnnxFormalityEngine:
    def __init__(self, model_dir: Path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model_dir / "redline_formality_int8.onnx"), opts, providers=["CPUExecutionProvider"])
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir / "engine4a_formality_hf"))

    def score(self, text: str) -> float:
        """Return continuous formality score in [-1.0 casual, +1.0 academic/formal]."""
        enc = self.tokenizer(text, truncation=True, max_length=128, return_tensors="np")
        val = self.session.run(None, {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        })[0].reshape(-1)[0]
        return float(max(-1.0, min(1.0, val)))


class OnnxTriageEngine:
    def __init__(self, model_dir: Path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model_dir / "redline_triage_int8.onnx"), opts, providers=["CPUExecutionProvider"])
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir / "engine5a_triage_hf"))
        cfg = json.loads((model_dir / "triage_config.json").read_text(encoding="utf-8"))
        self.threshold = float(cfg.get("threshold", 0.65))

    def needs_rewrite_prob(self, text: str) -> float:
        enc = self.tokenizer(text, truncation=True, max_length=128, return_tensors="np")
        logits = self.session.run(None, {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        })[0][0]
        e = np.exp(logits - np.max(logits))
        return float(e[1] / np.sum(e))


class CT2RewriterEngine:
    MODE_PREFIX = {
        "standard": "Polish for clarity and flow: ",
        "academic": "Rewrite in formal academic style: ",
        "concise": "Make concise without losing facts: ",
        "casual": "Rewrite in plain natural English: ",
        "fuse": "Combine smoothly into clearer prose: ",
        "split": "Split into clearer sentences: ",
    }

    def __init__(self, model_dir: Path):
        import ctranslate2
        ct2_dir = model_dir / "redline_rewriter_ct2_int8"
        threads = min(4, os.cpu_count() or 2)
        self.translator = ctranslate2.Translator(str(ct2_dir), device="cpu", intra_threads=threads)
        self.tokenizer = AutoTokenizer.from_pretrained(str(ct2_dir))

    def rewrite(self, text: str, mode: str = "standard") -> str:
        prefix = self.MODE_PREFIX.get(mode, self.MODE_PREFIX["standard"])
        tokens = self.tokenizer.convert_ids_to_tokens(self.tokenizer.encode(prefix + text, truncation=True, max_length=224))
        res = self.translator.translate_batch([tokens], beam_size=1, max_decoding_length=200)
        return self.tokenizer.decode(
            self.tokenizer.convert_tokens_to_ids(res[0].hypotheses[0]),
            skip_special_tokens=True,
        ).strip()


class RedlineSuite:
    def __init__(self, models_root: Path, hf_repo: Optional[str] = None):
        self.models_root = Path(models_root)
        if hf_repo and not (self.models_root / "engine2_gector" / "redline_gector_roberta_int8.onnx").exists():
            from huggingface_hub import snapshot_download
            self.models_root.mkdir(parents=True, exist_ok=True)
            snapshot_download(repo_id=hf_repo, local_dir=str(self.models_root))
        self.rules = RulesEngine()
        self.gector: Optional[OnnxGectorEngine] = None
        self.compress: Optional[OnnxCompressEngine] = None
        self.formality: Optional[OnnxFormalityEngine] = None
        self.lexsub = LexSubEngine()
        self.confusion = ConfusionSetEngine()
        self.triage: Optional[OnnxTriageEngine] = None
        self.rewriter: Optional[CT2RewriterEngine] = None
        self._load_available_engines()

    def _load_available_engines(self):
        g_dir = self.models_root / "engine2_gector"
        if (g_dir / "redline_gector_roberta_int8.onnx").exists():
            self.gector = OnnxGectorEngine(g_dir)

        c_dir = self.models_root / "engine3_4"
        if (c_dir / "redline_compress_int8.onnx").exists():
            self.compress = OnnxCompressEngine(c_dir)
        if (c_dir / "redline_formality_int8.onnx").exists():
            self.formality = OnnxFormalityEngine(c_dir)
        if (c_dir / "redline_mlm_int8.onnx").exists():
            self.lexsub.load(str(c_dir / "redline_mlm_int8.onnx"), str(c_dir / "engine4b_mlm_tokenizer"))
            self.confusion.attach(self.lexsub.session, self.lexsub.tokenizer)

        r_dir = self.models_root / "engine5_rewriter"
        if (r_dir / "redline_triage_int8.onnx").exists():
            self.triage = OnnxTriageEngine(r_dir)
        if (r_dir / "redline_rewriter_ct2_int8").exists():
            try:
                self.rewriter = CT2RewriterEngine(r_dir)
            except Exception:
                self.rewriter = None

    def loaded_status(self) -> Dict[str, bool]:
        return {
            "engine1_rules": True,
            "engine2_gector": self.gector is not None,
            "engine3_compress": self.compress is not None,
            "engine4a_formality": self.formality is not None,
            "engine4b_lexsub_mlm": self.lexsub.session is not None,
            "engine5a_triage": self.triage is not None,
            "engine5b_rewriter": self.rewriter is not None,
        }

    def split_sentences(self, text: str) -> List[Tuple[str, int, int]]:
        spans = []
        for pm in re.finditer(r"[^\r\n]+", text):
            p_text, p_start = pm.group(0), pm.start()
            doc = self.rules.nlp(p_text)
            for sent in doc.sents:
                raw = sent.text
                stripped = raw.strip()
                if not stripped:
                    continue
                lead = len(raw) - len(raw.lstrip())
                s_start = p_start + sent.start_char + lead
                spans.append((stripped, s_start, s_start + len(stripped)))
        return spans

    @staticmethod
    def _diff_to_suggestions(orig: str, corrected: str, base_offset: int, engine: str, label: str, ui_group: str) -> List[SuiteSuggestion]:
        import difflib
        o_toks = tokenize_with_spans(orig)
        c_toks = tokenize(corrected)
        o_strs = [t.text for t in o_toks]
        sm = difflib.SequenceMatcher(None, o_strs, c_toks, autojunk=False)
        out = []
        for idx, (op, i1, i2, j1, j2) in enumerate(sm.get_opcodes()):
            if op == "equal":
                continue
            if i1 < i2:
                repl = detokenize(c_toks[j1:j2])
                # Absorb the preceding token when the replacement begins with punctuation
                # (e.g. 'process and' -> 'process. We') so splicing leaves no stray space.
                if repl and repl[0] in (",", ";", ".", ":", "?", "!") and i1 > 0:
                    cs = base_offset + o_toks[i1 - 1].start
                    ce = base_offset + o_toks[i2 - 1].end
                    o_txt = orig[o_toks[i1 - 1].start : o_toks[i2 - 1].end]
                    repl = detokenize([o_toks[i1 - 1].text] + c_toks[j1:j2])
                elif repl == "" and orig[o_toks[i1].start : o_toks[i2 - 1].end] in (",", ";", ".", ":", "?", "!") and i1 > 0:
                    cs = base_offset + o_toks[i1 - 1].start
                    ce = base_offset + o_toks[i2 - 1].end
                    o_txt = orig[o_toks[i1 - 1].start : o_toks[i2 - 1].end]
                    repl = o_toks[i1 - 1].text
                else:
                    cs = base_offset + o_toks[i1].start
                    ce = base_offset + o_toks[i2 - 1].end
                    o_txt = orig[o_toks[i1].start : o_toks[i2 - 1].end]
                    # Block destructive GECToR hallucinations that turn a real word into bare punctuation
                    if o_txt.isalpha() and repl in (",", ";", ":", "."):
                        continue
            else:
                repl = detokenize(c_toks[j1:j2])
                # Attach pure punctuation insertions onto the immediately preceding word so
                # the editor draws a visible underline and shows clear word context ('there -> there,').
                if repl in (",", ";", ".", ":", "?", "!") and i1 > 0:
                    prev_tok = o_toks[i1 - 1]
                    cs = base_offset + prev_tok.start
                    ce = base_offset + prev_tok.end
                    o_txt = prev_tok.text
                    repl = prev_tok.text + repl
                else:
                    pos = o_toks[i1].start if i1 < len(o_toks) else len(orig)
                    cs = ce = base_offset + pos
                    o_txt = ""
                    # Skip optional 'the' insertion before tech acronyms ('on CPU', 'via HTTP', 'over SSH')
                    if repl.lower() == "the" and i1 > 0 and i1 < len(o_toks):
                        prev_low = o_toks[i1 - 1].text.lower()
                        nxt_txt = o_toks[i1].text
                        if prev_low in ("on", "in", "via", "with", "over", "from", "for", "by") and nxt_txt.isupper() and len(nxt_txt) >= 2:
                            continue
            if o_txt == repl:
                continue
            out.append(SuiteSuggestion(
                id=f"{engine}_{base_offset}_{idx}",
                char_start=cs,
                char_end=ce,
                orig_text=o_txt,
                replacement=repl,
                label=label,
                ui_group=ui_group,
                engine=engine,
            ))
        return out

    def check_instant(self, text: str, mode: str = "standard") -> dict:
        """Run fast non-autoregressive Engines 1-4 (< 0.7s per paragraph) and return exact span suggestions + tone."""
        t0 = time.perf_counter()
        timings = {
            "rules_syntax": 0.0,
            "gector": 0.0,
            "confusion_mlm": 0.0,
            "compress": 0.0,
            "formality": 0.0,
            "lexsub_echo": 0.0,
            "triage": 0.0,
        }
        all_sugs: List[SuiteSuggestion] = []
        used_spans: List[Tuple[int, int]] = []

        def add_non_overlapping(s: SuiteSuggestion):
            for a, b in used_spans:
                if s.char_start == s.char_end:
                    if a == b and a == s.char_start:
                        return
                    if a < s.char_start < b:
                        return
                else:
                    if s.char_start < b and a < s.char_end:
                        return
            all_sugs.append(s)
            used_spans.append((s.char_start, s.char_end))

        # 1) Engine 1: Mechanics, Spelling, Idioms, Buried Verbs, Passive Voice, Register Rules
        t_r = time.perf_counter()
        proper_noun_starts = set()
        for i, rs in enumerate(self.rules.analyze(text, mode=mode)):
            if rs.rule_id == "cap_proper_noun":
                proper_noun_starts.add(rs.char_start)
            add_non_overlapping(SuiteSuggestion(
                id=f"r_{i}",
                char_start=rs.char_start,
                char_end=rs.char_end,
                orig_text=rs.orig_text,
                replacement=rs.replacement,
                label=rs.label,
                ui_group=rs.ui_group,
                engine=rs.engine,
            ))
        timings["rules_syntax"] += (time.perf_counter() - t_r) * 1000.0

        protected = _find_protected_spans(text)
        sents = self.split_sentences(text)
        tone_scores = []
        flagged_sentences = []

        for s_idx, (sent, s_start, s_end) in enumerate(sents):
            # 2) Engine 2: Always-on GECToR Grammar Tagger
            if self.gector is not None and len(sent.split()) >= 3:
                t_e = time.perf_counter()
                corr = self.gector.correct(sent)
                timings["gector"] += (time.perf_counter() - t_e) * 1000.0
                if corr != sent:
                    for gs in self._diff_to_suggestions(sent, corr, s_start, "engine2_gector", "Grammar", "correctness"):
                        if gs.orig_text == "" and gs.replacement.lower() in ("a", "an") and gs.char_start in proper_noun_starts:
                            continue
                        add_non_overlapping(gs)

            # 2B) Probabilistic MLM Context-Sensitive Confusion-Set Disambiguator (100+ English sets)
            t_e = time.perf_counter()
            for cf_i, cf in enumerate(self.confusion.check(sent, base_offset=s_start, protected=protected)):
                add_non_overlapping(SuiteSuggestion(
                    id=f"cf_{s_idx}_{cf_i}",
                    char_start=cf.char_start,
                    char_end=cf.char_end,
                    orig_text=cf.orig_text,
                    replacement=cf.replacement,
                    label=cf.label,
                    ui_group=cf.ui_group,
                    engine=cf.engine,
                ))
            timings["confusion_mlm"] += (time.perf_counter() - t_e) * 1000.0

            # 3) Engine 3: Token-Deletion Conciseness Tagger (concise & standard modes)
            if self.compress is not None and mode in ("concise", "standard"):
                t_e = time.perf_counter()
                for cs, ce, orig_span in self.compress.suggest_deletions(sent):
                    add_non_overlapping(SuiteSuggestion(
                        id=f"c_{s_idx}_{cs}",
                        char_start=s_start + cs,
                        char_end=s_start + ce,
                        orig_text=orig_span,
                        replacement="",
                        label="Trim filler",
                        ui_group="conciseness",
                        engine="engine3_compress",
                    ))
                timings["compress"] += (time.perf_counter() - t_e) * 1000.0

            # 4A) Engine 4A: Formality Score
            t_e = time.perf_counter()
            f_score = self.formality.score(sent) if self.formality is not None else 0.0
            timings["formality"] += (time.perf_counter() - t_e) * 1000.0
            tone_scores.append(f_score)

            # 4B) Engine 4B: Contextual Stronger Synonyms & General Content-Word Echoes
            t_e = time.perf_counter()
            for ls_i, ls in enumerate(self.lexsub.suggest(sent, mode=mode, max_suggestions=4)):
                add_non_overlapping(SuiteSuggestion(
                    id=f"lex_{s_idx}_{ls_i}",
                    char_start=s_start + ls.char_start,
                    char_end=s_start + ls.char_end,
                    orig_text=ls.orig_text,
                    replacement=ls.replacement,
                    alternatives=ls.alternatives,
                    label=ls.label,
                    ui_group=ls.ui_group,
                    engine=ls.engine,
                ))
            sent_doc = self.rules.nlp(sent)
            for ec_i, ec in enumerate(self.lexsub.suggest_echoes(sent, sent_doc, mode=mode, base_offset=s_start, protected=protected)):
                add_non_overlapping(SuiteSuggestion(
                    id=f"ec_{s_idx}_{ec_i}",
                    char_start=ec.char_start,
                    char_end=ec.char_end,
                    orig_text=ec.orig_text,
                    replacement=ec.replacement,
                    alternatives=ec.alternatives,
                    label=ec.label,
                    ui_group=ec.ui_group,
                    engine=ec.engine,
                ))
            timings["lexsub_echo"] += (time.perf_counter() - t_e) * 1000.0

            # 5A) Track triage timing (windows built after sentence loop for multi-sentence context)
            t_e = time.perf_counter()
            timings["triage"] += (time.perf_counter() - t_e) * 1000.0

        if self.rewriter is not None:
            flagged_sentences = self._build_clarity_windows(text, sents, mode)

        all_sugs.sort(key=lambda x: (x.char_start, x.char_end, x.id))
        avg_formality = round(sum(tone_scores) / max(len(tone_scores), 1), 3)
        tone_label = "Academic / Formal" if avg_formality > 0.25 else ("Casual / Conversational" if avg_formality < -0.15 else "Neutral / Balanced")

        word_cnt = max(12, len(text.split()))
        weights = {"correctness": 4.0, "clarity": 2.5, "conciseness": 2.0, "tone": 1.8}
        penalty = sum(weights.get(s.ui_group, 2.0) for s in all_sugs)
        quality_score = int(max(35, min(100, round(100 - (penalty * (80.0 / max(word_cnt, 40)))))))

        return {
            "mode": mode,
            "suggestions": [s.to_dict() for s in all_sugs],
            "flagged_for_rewrite": flagged_sentences,
            "formality_score": avg_formality,
            "tone_label": tone_label,
            "quality_score": quality_score,
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            "deterministic": True,
            "engine_timings_ms": {k: int(round(v)) for k, v in timings.items()},
            "engines": self.loaded_status(),
        }

    @staticmethod
    def _build_clarity_windows(
        text: str,
        sentences: List[Tuple[str, int, int]],
        mode: str = "standard",
        max_sents: int = 1,
        max_words: int = 80,
    ) -> List[dict]:
        """
        Queue each non-trivial sentence individually for Engine 5B (Flan-T5-Base).
        Keeping windows to one sentence prevents DiscoFuse sentence-gluing across
        adjacent sentences or paragraph breaks in standard/academic/concise/casual modes.
        """
        windows: List[dict] = []
        for sent, s_start, s_end in sentences:
            if len(sent.split()) < 6:
                continue
            windows.append({
                "index": len(windows),
                "text": text[s_start:s_end],
                "char_start": s_start,
                "char_end": s_end,
                "reason": "Clarity and flow",
            })
        return windows

    def rewrite_span(self, text: str, mode: str = "standard") -> dict:
        """Run Engine 5B (Flan-T5-Base CTranslate2 INT8) on multi-sentence context windows with granular span edits."""
        t0 = time.perf_counter()
        if self.rewriter is None:
            return {"orig": text, "rewritten": text, "changed": False, "edits": [], "elapsed_ms": 0}

        protected = _find_protected_spans(text)
        all_edits: List[SuiteSuggestion] = []

        def _extract_edits(chunk: str, cand: str, base_offset: int, c_idx: int, is_multi_sent: bool) -> Optional[List[SuiteSuggestion]]:
            if not cand or cand == chunk:
                return []
            diffs = self._diff_to_suggestions(
                chunk, cand, base_offset=base_offset,
                engine="engine5_rewriter", label="Clarity and flow", ui_group="clarity",
            )
            filtered = []
            for d in diffs:
                if any(d.char_start < pe and ps < d.char_end for ps, pe in protected):
                    continue
                # Never collapse paragraph breaks inside a single span replacement
                if "\n\n" in d.orig_text or "\r\n\r\n" in d.orig_text:
                    continue
                if d.orig_text.endswith(",") and d.replacement == d.orig_text[:-1] + "!":
                    continue
                o_strip = re.sub(r"[.,;:!?\"'()\-]", "", d.orig_text).strip()
                r_strip = re.sub(r"[.,;:!?\"'()\-]", "", d.replacement).strip()
                if d.orig_text and d.replacement and o_strip == r_strip:
                    d.label = "Fix punctuation"
                    d.ui_group = "correctness"
                elif d.orig_text and d.replacement and d.orig_text.lower() == d.replacement.lower():
                    d.label = "Capitalization"
                    d.ui_group = "correctness"
                elif d.orig_text and not d.replacement:
                    d.label = "Concise phrasing"
                    d.ui_group = "conciseness"
                else:
                    d.label = "Clarity and flow"
                    d.ui_group = "clarity"
                filtered.append(d)

            if not filtered:
                return []
            if is_multi_sent and len(filtered) > 5:
                # Signal caller to fall back to per-sentence rewriting for this noisy window
                return None
            if not is_multi_sent and len(filtered) > 3:
                return [SuiteSuggestion(
                    id=f"engine5_rewriter_{c_idx}_{base_offset}",
                    char_start=base_offset,
                    char_end=base_offset + len(chunk),
                    orig_text=chunk,
                    replacement=cand,
                    label="Rephrase sentence",
                    ui_group="clarity",
                    engine="engine5_rewriter",
                )]
            return filtered

        def _rewrite_one_sentence(sent: str, s_start: int, s_idx: int) -> Tuple[str, List[SuiteSuggestion]]:
            if len(sent.split()) < 6:
                return sent, []
            cand = self.rewriter.rewrite(sent, mode=mode)
            orig_nums = re.findall(r"\b\d+(?:\.\d+)?\b", sent)
            cand_nums = re.findall(r"\b\d+(?:\.\d+)?\b", cand)
            if not cand or len(cand.split()) < int(len(sent.split()) * 0.65) or orig_nums != cand_nums:
                return sent, []
            edits = _extract_edits(sent, cand, s_start, s_idx, is_multi_sent=False) or []
            return (cand if edits else sent), edits

        if mode == "fuse":
            rew = self.rewriter.rewrite(text, mode="fuse")
            orig_nums = re.findall(r"\b\d+(?:\.\d+)?\b", text)
            rew_nums = re.findall(r"\b\d+(?:\.\d+)?\b", rew)
            if not rew or len(rew.split()) < int(len(text.split()) * 0.62) or orig_nums != rew_nums:
                rew = text
            elif rew != text:
                all_edits = _extract_edits(text, rew, 0, 0, is_multi_sent=False) or []
        else:
            sents = self.split_sentences(text)
            if not sents:
                rew = text
            else:
                out_parts = []
                cursor = 0
                for s_idx, (s_txt, s_lo, s_hi) in enumerate(sents):
                    out_parts.append(text[cursor:s_lo])
                    cursor = s_hi
                    r_txt, s_eds = _rewrite_one_sentence(s_txt, s_lo, s_idx)
                    out_parts.append(r_txt)
                    all_edits.extend(s_eds)
                out_parts.append(text[cursor:])
                rew = "".join(out_parts)

        return {
            "orig": text,
            "rewritten": rew,
            "changed": (len(all_edits) > 0 and rew != text),
            "edits": [e.to_dict() for e in all_edits],
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        }
