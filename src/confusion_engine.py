"""
Redline Suite — Probabilistic MLM Context-Sensitive Confusion-Set Engine.

Grounded in Mays, Damerau & Mercer (1991), Golding & Roth (1996, 1999),
Rozovskaya & Roth (2010–2016), and Salazar et al. (2020, ACL: Masked Language
Model Scoring).

Reuses the already-loaded INT8 RoBERTa-base Masked Language Model session from
Engine 4B (zero extra RAM) to score 65+ canonical English confusion sets in
exact bidirectional context using chain-rule log-probability ratios.
"""

from dataclasses import dataclass, asdict
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ConfusionSuggestion:
    char_start: int
    char_end: int
    orig_text: str
    replacement: str
    label: str
    ui_group: str = "correctness"
    engine: str = "engine4_confusion"

    def to_dict(self):
        return asdict(self)


# Canonical English confusion sets from Golding & Roth (1999), Garner's Modern
# English Usage (5th ed.), and The Chicago Manual of Style.
# Each entry is (word_tuple, min_logprob_margin, min_best_lp, max_orig_lp_override).
CONTENT_CONFUSION_SETS: List[Tuple[str, ...]] = [
    ("affect", "effect"),
    ("affects", "effects"),
    ("affected", "effected"),
    ("advice", "advise"),
    ("breath", "breathe"),
    ("lose", "loose"),
    ("loses", "looses"),
    ("losing", "loosing"),
    ("weather", "whether"),
    ("passed", "past"),
    ("threw", "through"),
    ("accept", "except"),
    ("accepted", "excepted"),
    ("wander", "wonder"),
    ("wandered", "wondered"),
    ("wandering", "wondering"),
    ("principal", "principle"),
    ("principals", "principles"),
    ("complement", "compliment"),
    ("complements", "compliments"),
    ("complemented", "complimented"),
    ("desert", "dessert"),
    ("stationary", "stationery"),
    ("cite", "site", "sight"),
    ("cited", "sited", "sighted"),
    ("council", "counsel"),
    ("discreet", "discrete"),
    ("elicit", "illicit"),
    ("eminent", "imminent"),
    ("ensure", "insure"),
    ("moral", "morale"),
    ("peace", "piece"),
    ("peak", "peek", "pique"),
    ("peaked", "peeked", "piqued"),
    ("pour", "pore"),
    ("poured", "pored"),
    ("quiet", "quite"),
    ("waive", "wave"),
    ("waived", "waved"),
    ("aloud", "allowed"),
    ("allusion", "illusion"),
    ("altar", "alter"),
    ("ascent", "assent"),
    ("capital", "capitol"),
    ("censor", "sensor"),
    ("chord", "cord"),
    ("dual", "duel"),
    ("faze", "phase"),
    ("flair", "flare"),
    ("hoard", "horde"),
    ("lighting", "lightning"),
    ("medal", "metal"),
    ("pedal", "petal"),
    ("prey", "pray"),
    ("reign", "rein"),
    ("shear", "sheer"),
    ("sleight", "slight"),
    ("taught", "taut"),
    ("tenant", "tenet"),
    ("tenants", "tenets"),
    ("vial", "vile"),
    ("board", "bored"),
    ("born", "borne"),
    ("canvas", "canvass"),
    ("cereal", "serial"),
    ("decent", "descent", "dissent"),
    ("device", "devise"),
    ("personal", "personnel"),
    ("precede", "proceed"),
    ("preceded", "proceeded"),
    ("preceding", "proceeding"),
    ("prescribe", "proscribe"),
    ("statue", "statute"),
    ("angel", "angle"),
    ("dairy", "diary"),
    ("defuse", "diffuse"),
    ("envelop", "envelope"),
    ("historic", "historical"),
    ("loath", "loathe"),
    ("patience", "patients"),
    ("perspective", "prospective"),
    ("respectfully", "respectively"),
    ("than", "then"),
]

# Contraction / possessive homophones (multi-subword contractions scored via PLL-word-l2r).
CONTRACTION_CONFUSION_SETS: List[Tuple[str, ...]] = [
    ("its", "it's"),
    ("your", "you're"),
    ("their", "there", "they're"),
    ("whose", "who's"),
]

# High-frequency function/common sets need a stricter margin so creative prose stays untouched.
STRICT_CONFUSION_SETS: List[Tuple[str, ...]] = [
    ("to", "too"),
    ("hear", "here"),
    ("hole", "whole"),
    ("know", "no"),
    ("right", "write"),
    ("scene", "seen"),
    ("seam", "seem"),
    ("stair", "stare"),
    ("steal", "steel"),
    ("tail", "tale"),
    ("wear", "where"),
    ("plain", "plane"),
    ("role", "roll"),
    ("weak", "week"),
    ("bare", "bear"),
    ("brake", "break"),
    ("coarse", "course"),
    ("lead", "led"),
    ("track", "tract"),
    ("form", "from"),
    ("quiet", "quit"),
]

WORD_RE = re.compile(r"\b[A-Za-z]+(?:'[A-Za-z]+)?\b")


def _preserve_case(orig: str, repl: str) -> str:
    if orig and orig[0].isupper():
        return repl[0].upper() + repl[1:]
    return repl


def _overlaps(a: int, b: int, spans: Sequence[Tuple[int, int]]) -> bool:
    for s, e in spans:
        if a < e and s < b:
            return True
    return False


class ConfusionSetEngine:
    """
    Probabilistic real-word error disambiguator over 100+ confusion sets.
    Shares the RoBERTa-base INT8 ONNX session with LexSubEngine (zero extra memory).
    """

    def __init__(self, session=None, tokenizer=None):
        self.session = session
        self.tokenizer = tokenizer
        # word -> (candidates_tuple, margin_nats, min_best_lp, max_orig_lp)
        self.lookup: Dict[str, Tuple[Tuple[str, ...], float, float, float]] = {}
        self._tok_cache: Dict[str, List[int]] = {}

        for group in CONTENT_CONFUSION_SETS:
            for w in group:
                self.lookup[w] = (group, 2.8, -8.0, -3.0)
        for group in CONTRACTION_CONFUSION_SETS:
            for w in group:
                if w not in self.lookup:
                    self.lookup[w] = (group, 2.6, -5.5, -2.0)
        for group in STRICT_CONFUSION_SETS:
            for w in group:
                if w not in self.lookup:
                    self.lookup[w] = (group, 4.6, -5.8, -3.0)

    def attach(self, session, tokenizer):
        self.session = session
        self.tokenizer = tokenizer
        self._tok_cache.clear()

    def _encode_word(self, word: str, leading_space: bool, capitalize: bool = False) -> List[int]:
        surface = (word[0].upper() + word[1:]) if (capitalize and word) else word.lower()
        key = (" " if leading_space else "") + surface
        if key not in self._tok_cache:
            self._tok_cache[key] = self.tokenizer.encode(key, add_special_tokens=False)
        return self._tok_cache[key]

    def _run_mlm_logprobs(self, masked_text: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        enc = self.tokenizer(masked_text, return_tensors="np", truncation=True, max_length=160)
        input_ids = enc["input_ids"].astype(np.int64)
        mask_positions = np.where(input_ids[0] == self.tokenizer.mask_token_id)[0]
        if len(mask_positions) == 0:
            return None
        logits = self.session.run(None, {
            "input_ids": input_ids,
            "attention_mask": enc["attention_mask"].astype(np.int64),
        })[0][0]
        return logits, mask_positions

    @staticmethod
    def _log_softmax_row(row: np.ndarray) -> np.ndarray:
        shifted = row - np.max(row)
        return shifted - np.log(np.sum(np.exp(shifted)))

    def _score_word(
        self,
        prefix: str,
        suffix: str,
        word: str,
        tok_ids: List[int],
        single_mask_lp: Optional[np.ndarray],
    ) -> float:
        """
        Score a candidate word in exact bidirectional context:
        - Single-subword (k == 1): exact log P(t_0 | context) from the cached 1-mask pass.
        - Multi-subword (k >= 2): Kauf & Ivanova (2023, ACL) PLL-word-l2r (left-to-right
          within-word masking), masking t_j..t_{k-1} simultaneously at step j so trailing
          subwords never leak the word stem, yielding the exact joint log-probability
          log P(t_0, ..., t_{k-1} | context) on the same scale as single-token words.
        """
        k = len(tok_ids)
        if k == 0:
            return -99.0
        if k == 1 and single_mask_lp is not None:
            return float(single_mask_lp[tok_ids[0]])

        full_text = prefix + word + suffix
        pref_ids = self.tokenizer.encode(prefix, add_special_tokens=False)
        full_enc = self.tokenizer(full_text, return_tensors="np", truncation=True, max_length=160)
        base_ids = full_enc["input_ids"][0]
        attn = full_enc["attention_mask"].astype(np.int64)

        start_pos = None
        search_lo = max(1, len(pref_ids) - 2)
        search_hi = min(len(base_ids) - k, len(pref_ids) + 4)
        for p in range(search_lo, search_hi + 1):
            if base_ids[p : p + k].tolist() == tok_ids:
                start_pos = p
                break
        if start_pos is None:
            return -99.0

        total_lp = 0.0
        for j in range(k):
            masked_ids = base_ids.copy()
            masked_ids[start_pos + j : start_pos + k] = self.tokenizer.mask_token_id
            logits = self.session.run(None, {
                "input_ids": masked_ids[None, :].astype(np.int64),
                "attention_mask": attn,
            })[0][0]
            lp_row = self._log_softmax_row(logits[start_pos + j])
            total_lp += float(lp_row[tok_ids[j]])
        return total_lp

    def check(
        self,
        sentence: str,
        base_offset: int = 0,
        protected: Sequence[Tuple[int, int]] = (),
        max_evals: int = 8,
    ) -> List[ConfusionSuggestion]:
        """Score confusion-set members inside one sentence and flag high-confidence real-word errors."""
        if not self.session or not self.tokenizer:
            return []
        if len(sentence.split()) < 4:
            return []

        sugs: List[ConfusionSuggestion] = []
        evals = 0

        for m in WORD_RE.finditer(sentence):
            if evals >= max_evals:
                break
            w = m.group(0)
            low = w.lower()
            if low not in self.lookup:
                continue

            cs, ce = m.start(), m.end()
            abs_cs, abs_ce = base_offset + cs, base_offset + ce
            if _overlaps(abs_cs, abs_ce, protected):
                continue

            # Skip mid-sentence proper nouns and ALL-CAPS acronyms
            if w.isupper() and len(w) > 1:
                continue
            if cs > 0 and w[0].isupper() and sentence[cs - 1] not in ".!?\n\"'(":
                continue

            group, margin, min_best_lp, max_orig_lp = self.lookup[low]
            leading_space = cs > 0 and sentence[cs - 1].isspace()
            capitalize = bool(w and w[0].isupper())
            prefix = sentence[:cs]
            suffix = sentence[ce:]

            # Run ONE shared 1-mask forward pass for all single-subword candidates
            masked_1 = prefix + self.tokenizer.mask_token + suffix
            out_1 = self._run_mlm_logprobs(masked_1)
            if out_1 is None:
                continue
            logits_1, mpos_1 = out_1
            lp_1 = self._log_softmax_row(logits_1[int(mpos_1[0])])
            evals += 1

            orig_surface = (low[0].upper() + low[1:]) if capitalize else low
            orig_ids = self._encode_word(low, leading_space, capitalize=capitalize)
            orig_lp = self._score_word(prefix, suffix, orig_surface, orig_ids, lp_1)

            # Empirically calibrated 3-tier probability gate (precision-first F0.5 design):
            # - When orig_lp <= -9.5, the original word is nearly impossible in context (< 0.007%).
            # - When orig_lp > max_orig_lp, the original word fits well, so require overwhelming evidence.
            if margin < 4.0 and orig_lp <= -9.5:
                eff_margin = 1.8
                eff_min_best = -10.5
            elif orig_lp <= max_orig_lp:
                eff_margin = margin
                eff_min_best = min_best_lp
            else:
                eff_margin = margin + 2.0
                eff_min_best = max(min_best_lp, -5.5)

            best_cand = None
            best_lp = orig_lp
            for cand in group:
                if cand == low:
                    continue
                cand_surface = (cand[0].upper() + cand[1:]) if capitalize else cand
                cand_ids = self._encode_word(cand, leading_space, capitalize=capitalize)
                c_lp = self._score_word(prefix, suffix, cand_surface, cand_ids, lp_1)
                if c_lp > best_lp:
                    best_lp = c_lp
                    best_cand = cand

            if best_cand and best_lp >= eff_min_best and (best_lp - orig_lp) >= eff_margin:
                sugs.append(ConfusionSuggestion(
                    char_start=abs_cs,
                    char_end=abs_ce,
                    orig_text=w,
                    replacement=_preserve_case(w, best_cand),
                    label=f"Confused word ('{best_cand}')",
                ))

        return sugs
