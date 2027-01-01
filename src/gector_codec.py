"""
Redline-GECToR Codec: Reversible tokenization, morphological transforms,
SequenceMatcher gold tag alignment, and multi-pass edit tag application.

Shared identically between Kaggle training and CPU ONNX Runtime inference.
"""

from dataclasses import dataclass
import difflib
import re
from typing import Dict, List, Optional, Tuple

import lemminflect

START_TOKEN = "$START"
KEEP_TAG = "$KEEP"
DELETE_TAG = "$DELETE"

TRANSFORM_TAGS = [
    "$TRANSFORM_CASE_CAPITAL",
    "$TRANSFORM_CASE_LOWER",
    "$TRANSFORM_CASE_UPPER",
    "$TRANSFORM_NOUN_PLURAL",
    "$TRANSFORM_NOUN_SINGULAR",
    "$TRANSFORM_VERB_VB",
    "$TRANSFORM_VERB_VBZ",
    "$TRANSFORM_VERB_VBD",
    "$TRANSFORM_VERB_VBG",
    "$TRANSFORM_VERB_VBN",
    "$TRANSFORM_VERB_VBP",
]

TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?|[^\s\w]")
NO_SPACE_BEFORE = set(",.;:!?)]}%'\"")
NO_SPACE_AFTER = set("([{$")


@dataclass
class SpanToken:
    text: str
    start: int
    end: int


def tokenize_with_spans(text: str) -> List[SpanToken]:
    return [SpanToken(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def tokenize(text: str) -> List[str]:
    return [m.group(0) for m in TOKEN_RE.finditer(text)]


def detokenize(tokens: List[str]) -> str:
    if not tokens:
        return ""
    out = []
    for i, tok in enumerate(tokens):
        if i == 0:
            out.append(tok)
            continue
        prev = tokens[i - 1]
        if tok in NO_SPACE_BEFORE or prev in NO_SPACE_AFTER:
            out.append(tok)
        elif tok.startswith("'") or tok.startswith("’"):
            out.append(tok)
        elif tok == "-" and prev.isalnum():
            out.append(tok)
        elif prev == "-":
            out.append(tok)
        else:
            out.append(" " + tok)
    return "".join(out)


def _match_case(src: str, repl: str) -> str:
    if not src or not repl:
        return repl
    if src.isupper() and len(src) > 1:
        return repl.upper()
    if src[0].isupper():
        return repl[0].upper() + repl[1:]
    return repl


def _get_lemma(word: str, upos: str) -> Optional[str]:
    lemmas = lemminflect.getLemma(word.lower(), upos=upos)
    return lemmas[0] if lemmas else None


def _get_inflection(lemma: str, tag: str) -> Optional[str]:
    infls = lemminflect.getInflection(lemma, tag=tag)
    return infls[0] if infls else None


def apply_transform(word: str, tag: str) -> str:
    if tag == "$TRANSFORM_CASE_CAPITAL":
        return word[0].upper() + word[1:] if word else word
    if tag == "$TRANSFORM_CASE_LOWER":
        return word.lower()
    if tag == "$TRANSFORM_CASE_UPPER":
        return word.upper()
    if tag == "$TRANSFORM_NOUN_PLURAL":
        if "'" in word or "’" in word or not word.isalpha():
            return word
        lemma = _get_lemma(word, "NOUN") or word.lower()
        infl = _get_inflection(lemma, "NNS")
        return _match_case(word, infl) if infl else word
    if tag == "$TRANSFORM_NOUN_SINGULAR":
        if "'" in word or "’" in word or not word.isalpha():
            return word
        lemma = _get_lemma(word, "NOUN") or word.lower()
        infl = _get_inflection(lemma, "NN")
        return _match_case(word, infl) if infl else word
    if tag.startswith("$TRANSFORM_VERB_"):
        if "'" in word or "’" in word or not word.isalpha():
            return word
        vtag = tag.split("_")[-1]
        lemma = _get_lemma(word, "VERB") or word.lower()
        infl = _get_inflection(lemma, vtag)
        return _match_case(word, infl) if infl else word
    return word


def detect_transform(src: str, tgt: str) -> Optional[str]:
    """Return a generalizable morphological/case transform tag if it reproduces tgt exactly."""
    if not src or not tgt or src == tgt:
        return None
    if src.lower() == tgt.lower():
        if tgt == src[0].upper() + src[1:]:
            return "$TRANSFORM_CASE_CAPITAL"
        if tgt == src.lower():
            return "$TRANSFORM_CASE_LOWER"
        if tgt == src.upper():
            return "$TRANSFORM_CASE_UPPER"
    if not (src.isalpha() and tgt.isalpha()):
        return None

    for tag in (
        "$TRANSFORM_NOUN_PLURAL",
        "$TRANSFORM_NOUN_SINGULAR",
        "$TRANSFORM_VERB_VBZ",
        "$TRANSFORM_VERB_VBD",
        "$TRANSFORM_VERB_VBN",
        "$TRANSFORM_VERB_VBG",
        "$TRANSFORM_VERB_VB",
        "$TRANSFORM_VERB_VBP",
    ):
        if apply_transform(src, tag) == tgt:
            return tag
    return None


def align_pair_to_tags(src_tokens: List[str], tgt_tokens: List[str]) -> Tuple[List[str], List[str]]:
    """
    Convert (src_tokens, tgt_tokens) into parallel (words_with_start, gold_tags).
    words_with_start = [START_TOKEN] + src_tokens
    """
    words = [START_TOKEN] + src_tokens
    tags = [KEEP_TAG] * len(words)

    sm = difflib.SequenceMatcher(None, src_tokens, tgt_tokens, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        elif op == "delete":
            for i in range(i1, i2):
                tags[i + 1] = DELETE_TAG
        elif op == "insert":
            # Attach first inserted token to the immediately preceding source token (or $START).
            ins_tok = tgt_tokens[j1]
            prev_idx = i1  # i1 in src_tokens corresponds to index i1 in words (since START is 0)
            if tags[prev_idx] == KEEP_TAG:
                tags[prev_idx] = f"$APPEND_{ins_tok}"
        elif op == "replace":
            s_len = i2 - i1
            t_len = j2 - j1
            if s_len == t_len:
                for k in range(s_len):
                    s_w = src_tokens[i1 + k]
                    t_w = tgt_tokens[j1 + k]
                    tr = detect_transform(s_w, t_w)
                    tags[i1 + k + 1] = tr if tr else f"$REPLACE_{t_w}"
            elif s_len > t_len:
                # e.g., "to load" -> "loading": delete extra prefix/suffix tokens, replace remaining
                # Match from right if last word shares morphological root (e.g., "to load" -> "loading")
                matched_right = False
                if t_len == 1 and s_len == 2:
                    tr_right = detect_transform(src_tokens[i2 - 1], tgt_tokens[j1])
                    if tr_right:
                        tags[i1 + 1] = DELETE_TAG
                        tags[i2] = tr_right
                        matched_right = True
                if not matched_right:
                    for k in range(t_len):
                        s_w = src_tokens[i1 + k]
                        t_w = tgt_tokens[j1 + k]
                        tr = detect_transform(s_w, t_w)
                        tags[i1 + k + 1] = tr if tr else f"$REPLACE_{t_w}"
                    for k in range(t_len, s_len):
                        tags[i1 + k + 1] = DELETE_TAG
            else:
                # t_len > s_len: replace s_len tokens; remaining insertions handled on next pass
                for k in range(s_len):
                    s_w = src_tokens[i1 + k]
                    t_w = tgt_tokens[j1 + k]
                    tr = detect_transform(s_w, t_w)
                    tags[i1 + k + 1] = tr if tr else f"$REPLACE_{t_w}"

    return words, tags


def apply_tags(src_tokens: List[str], tags: List[str]) -> List[str]:
    """Apply predicted tags (aligned with [START_TOKEN] + src_tokens) to produce revised tokens."""
    out = []
    # Index 0 is $START
    start_tag = tags[0] if tags else KEEP_TAG
    if start_tag.startswith("$APPEND_"):
        out.append(start_tag[len("$APPEND_"):])

    for i, tok in enumerate(src_tokens):
        tag = tags[i + 1] if (i + 1) < len(tags) else KEEP_TAG
        if tag == KEEP_TAG:
            out.append(tok)
        elif tag == DELETE_TAG:
            continue
        elif tag.startswith("$REPLACE_"):
            out.append(tag[len("$REPLACE_"):])
        elif tag.startswith("$APPEND_"):
            out.append(tok)
            out.append(tag[len("$APPEND_"):])
        elif tag.startswith("$TRANSFORM_"):
            out.append(apply_transform(tok, tag))
        else:
            out.append(tok)
    return out


def encode_sentence_pair(src: str, tgt: str) -> Tuple[List[str], List[str]]:
    return align_pair_to_tags(tokenize(src), tokenize(tgt))
