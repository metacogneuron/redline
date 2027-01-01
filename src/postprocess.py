"""
Phase 5: Deterministic Diff, ERRANT Labeler, and Guardrail Filter Engine.

Turns raw (orig, pred, mode) pairs into inspectable Grammarly-style span suggestions
with character offsets, human-readable labels, and safety guardrails that suppress
risky edits (altered numbers/citations/code, meaning flips, or runaway rewrites).
"""

from dataclasses import dataclass, asdict
import re
from typing import List, Optional, Tuple

import errant


ERRANT_LABELS = {
    "R:VERB:SVA": ("Subject-verb agreement", "correctness"),
    "R:VERB:TENSE": ("Verb tense", "correctness"),
    "R:VERB:FORM": ("Verb form", "correctness"),
    "R:VERB:INFL": ("Verb inflection", "correctness"),
    "R:SPELL": ("Spelling", "correctness"),
    "R:ORTH": ("Capitalization or spacing", "correctness"),
    "R:PUNCT": ("Punctuation", "correctness"),
    "M:PUNCT": ("Missing punctuation", "correctness"),
    "U:PUNCT": ("Unnecessary punctuation", "correctness"),
    "R:PREP": ("Preposition", "correctness"),
    "M:PREP": ("Missing preposition", "correctness"),
    "U:PREP": ("Unnecessary preposition", "correctness"),
    "R:DET": ("Determiner", "correctness"),
    "M:DET": ("Missing determiner", "correctness"),
    "U:DET": ("Unnecessary determiner", "correctness"),
    "R:NOUN:NUM": ("Singular/plural noun", "correctness"),
    "R:WO": ("Word order", "clarity"),
    "R:VERB": ("Word choice (verb)", "clarity"),
    "R:NOUN": ("Word choice (noun)", "clarity"),
    "R:ADJ": ("Word choice (adjective)", "clarity"),
    "R:ADV": ("Word choice (adverb)", "clarity"),
}

MODE_FALLBACK_LABEL = {
    "<grammar>": ("Grammar", "correctness"),
    "<clarity>": ("Clarity", "clarity"),
    "<conciseness>": ("Conciseness", "conciseness"),
    "<academic>": ("Academic tone", "tone"),
    "<standard>": ("Polish", "clarity"),
    "<concise>": ("Conciseness", "conciseness"),
    "<casual>": ("Casual tone", "tone"),
}

# Maximum fraction of source tokens allowed to change before rejecting a runaway rewrite.
MODE_EDIT_BUDGET = {
    "<grammar>": 0.45,
    "<clarity>": 0.70,
    "<conciseness>": 0.70,
    "<academic>": 0.75,
    "<standard>": 0.75,
    "<concise>": 0.78,
    "<casual>": 0.80,
}

# High-risk antonym pairs that indicate an accidental meaning flip.
ANTONYM_PAIRS = {
    frozenset({"increase", "decrease"}),
    frozenset({"increased", "decreased"}),
    frozenset({"increased", "reduced"}),
    frozenset({"increasing", "decreasing"}),
    frozenset({"higher", "lower"}),
    frozenset({"more", "less"}),
    frozenset({"likely", "unlikely"}),
    frozenset({"before", "after"}),
    frozenset({"above", "below"}),
    frozenset({"true", "false"}),
    frozenset({"allow", "block"}),
    frozenset({"accept", "reject"}),
}

NEGATION_WORDS = {"not", "never", "no", "none", "neither", "nor", "n't"}

PROTECTED_PATTERNS = [
    re.compile(r"`[^`]+`"),                    # inline code
    re.compile(r"https?://\S+"),               # URLs
    re.compile(r"\[\d+(?:,\s*\d+)*\]"),        # numeric citations [1], [2, 3]
    re.compile(r"\([A-Z][A-Za-z]+,\s*\d{4}\)"), # author-year citations (Smith, 2024)
    re.compile(r"\b\d+(?:\.\d+)?%?\b"),        # numbers and percentages
    re.compile(r"\b[A-Za-z]\d+(?:\.\d+)?\b"),  # metric/model names like F0.5, T5, L2
]


@dataclass
class Suggestion:
    char_start: int
    char_end: int
    tok_start: int
    tok_end: int
    orig_text: str
    replacement: str
    errant_tag: str
    label: str
    ui_group: str
    accepted: bool
    reject_reason: Optional[str] = None

    def to_dict(self):
        return asdict(self)


def find_protected_char_spans(text: str) -> List[Tuple[int, int]]:
    spans = []
    for pat in PROTECTED_PATTERNS:
        for m in pat.finditer(text):
            spans.append((m.start(), m.end()))
    return spans


def spans_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    if a_start == a_end:
        return b_start < a_start < b_end
    return a_start < b_end and b_start < a_end


def edit_char_span(orig_doc, o_start: int, o_end: int) -> Tuple[int, int]:
    """Map ERRANT token indices [o_start, o_end) back to exact character offsets in orig_doc.text."""
    if o_start < o_end:
        start_char = orig_doc[o_start].idx
        last_tok = orig_doc[o_end - 1]
        end_char = last_tok.idx + len(last_tok.text)
        return start_char, end_char
    # Insertion before token o_start (or at end of sentence).
    if o_start < len(orig_doc):
        pos = orig_doc[o_start].idx
    else:
        pos = len(orig_doc.text)
    return pos, pos


def is_meaning_flip(orig_span: str, repl: str, mode: str) -> Optional[str]:
    o_words = {w.lower() for w in re.findall(r"[A-Za-z']+", orig_span)}
    r_words = {w.lower() for w in re.findall(r"[A-Za-z']+", repl)}

    # Check direct antonym swaps.
    for ow in o_words - r_words:
        for rw in r_words - o_words:
            if frozenset({ow, rw}) in ANTONYM_PAIRS:
                return f"antonym_flip ({ow} -> {rw})"

    # In strict <grammar> mode, inserting or deleting negation words is almost always a bug.
    if mode == "<grammar>":
        if (o_words & NEGATION_WORDS) != (r_words & NEGATION_WORDS):
            return "negation_change_in_grammar_mode"

    return None


def classify_ui_label(errant_tag: str, mode: str) -> Tuple[str, str]:
    if mode != "<grammar>" and errant_tag.endswith(":OTHER"):
        return MODE_FALLBACK_LABEL.get(mode, ("Style", "clarity"))
    if errant_tag in ERRANT_LABELS:
        return ERRANT_LABELS[errant_tag]
    return MODE_FALLBACK_LABEL.get(mode, ("Grammar", "correctness"))


def apply_accepted_edits(orig_text: str, suggestions: List[Suggestion]) -> str:
    """Reconstruct filtered text by applying only accepted suggestions right-to-left."""
    accepted = [s for s in suggestions if s.accepted]
    if not accepted:
        return orig_text

    # Sort right-to-left so earlier character offsets remain valid.
    accepted.sort(key=lambda s: (s.char_start, s.char_end), reverse=True)
    out = orig_text
    for s in accepted:
        if s.char_start == s.char_end:
            # Insertion: add a trailing space if inserting directly before a word.
            insert_str = s.replacement
            if insert_str and s.char_start < len(out) and not out[s.char_start].isspace() and insert_str not in ",.;:!?":
                insert_str = insert_str + " "
            out = out[: s.char_start] + insert_str + out[s.char_end :]
        elif s.replacement == "":
            # Deletion: also trim one adjacent extra space to avoid double spaces.
            start, end = s.char_start, s.char_end
            if end < len(out) and out[end] == " " and (start == 0 or out[start - 1] == " "):
                end += 1
            elif start > 0 and out[start - 1] == " ":
                start -= 1
            out = out[:start] + out[end:]
        else:
            out = out[: s.char_start] + s.replacement + out[s.char_end :]

    return re.sub(r"\s{2,}", " ", out).strip()


class PostProcessor:
    def __init__(self, annotator=None):
        self.annotator = annotator or errant.load("en")

    def process(self, orig_text: str, raw_pred: str, mode: str = "<grammar>") -> dict:
        orig_doc = self.annotator.parse(orig_text, tokenise=True)
        pred_doc = self.annotator.parse(raw_pred, tokenise=True)
        edits = self.annotator.annotate(orig_doc, pred_doc)

        n_toks = max(1, len(orig_doc))
        touched = sum(max(1, e.o_end - e.o_start) for e in edits)
        edit_ratio = touched / n_toks

        # Punctuation and capitalization fixes are mechanical, not paraphrasing,
        # so exclude them from the runaway-rewrite edit budget check.
        substantive_touched = sum(
            max(1, e.o_end - e.o_start)
            for e in edits
            if not (e.type.endswith(":PUNCT") or e.type.endswith(":ORTH"))
        )
        substantive_ratio = substantive_touched / n_toks
        budget = MODE_EDIT_BUDGET.get(mode, 0.65)
        protected_spans = find_protected_char_spans(orig_text)

        suggestions: List[Suggestion] = []
        rejected_all_reason = None
        if substantive_ratio > budget:
            rejected_all_reason = f"exceeded_edit_budget ({substantive_ratio:.2f} > {budget:.2f})"

        for e in edits:
            c_start, c_end = edit_char_span(orig_doc, e.o_start, e.o_end)
            label, ui_group = classify_ui_label(e.type, mode)

            reject_reason = rejected_all_reason
            if reject_reason is None:
                for p_start, p_end in protected_spans:
                    if spans_overlap(c_start, c_end, p_start, p_end):
                        reject_reason = "protected_span"
                        break
            if reject_reason is None:
                if e.o_start == 0 and e.o_str.startswith("The ") and e.c_str in ("It", "They", "He", "She"):
                    reject_reason = "pronoun_erasure"
            if reject_reason is None:
                flip = is_meaning_flip(e.o_str, e.c_str, mode)
                if flip:
                    reject_reason = flip

            suggestions.append(
                Suggestion(
                    char_start=c_start,
                    char_end=c_end,
                    tok_start=e.o_start,
                    tok_end=e.o_end,
                    orig_text=e.o_str,
                    replacement=e.c_str,
                    errant_tag=e.type,
                    label=label,
                    ui_group=ui_group,
                    accepted=(reject_reason is None),
                    reject_reason=reject_reason,
                )
            )

        if all(s.accepted for s in suggestions):
            filtered_text = raw_pred
        else:
            filtered_text = apply_accepted_edits(orig_text, suggestions)
        return {
            "orig": orig_text,
            "raw_pred": raw_pred,
            "filtered_text": filtered_text,
            "mode": mode,
            "edit_ratio": round(edit_ratio, 3),
            "suggestions": [s.to_dict() for s in suggestions],
        }
