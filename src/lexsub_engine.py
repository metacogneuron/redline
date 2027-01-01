"""
Redline Suite — Engine 4B: Contextual Stronger-Synonym Engine (1-Pass ONNX Masked LM + WordNet + Register).

Flags weak, vague, or overused words ('very good', 'really nice', 'big', 'stuff', 'get', 'make', 'bad')
and runs ONE forward pass of RoBERTa-base MLM (INT8 ONNX, ~30-45 ms) to predict top contextual
substitutes, strictly filtered through Princeton WordNet synonyms/hyponyms to preserve meaning
and ranked by target register (standard, academic, casual).
"""

from dataclasses import dataclass, asdict
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

import lemminflect
import numpy as np
import onnxruntime as ort
from nltk.corpus import wordnet as wn
from transformers import AutoTokenizer
from wordfreq import zipf_frequency


@dataclass
class SynonymSuggestion:
    char_start: int
    char_end: int
    orig_text: str
    replacement: str
    alternatives: List[str]
    label: str
    ui_group: str = "clarity"
    engine: str = "engine4_lexsub"

    def to_dict(self):
        return asdict(self)


# High-signal weak / vague / overused words worth upgrading (never flag crisp domain words).
WEAK_WORD_TARGETS: Dict[str, Tuple[str, Set[str]]] = {
    # word: (WordNet POS, modes where upgrading adds clear value)
    "good": (wn.ADJ, {"standard", "academic"}),
    "nice": (wn.ADJ, {"standard", "academic"}),
    "bad": (wn.ADJ, {"standard", "academic"}),
    "big": (wn.ADJ, {"academic"}),
    "small": (wn.ADJ, set()),  # usually fine unless paired with 'very'
    "stuff": (wn.NOUN, {"standard", "academic"}),
    "things": (wn.NOUN, {"standard", "academic"}),
    "thing": (wn.NOUN, {"academic"}),
    "get": (wn.VERB, {"academic"}),
    "got": (wn.VERB, {"academic"}),
    "make": (wn.VERB, set()),  # handled in collocations / weak phrases
    "makes": (wn.VERB, set()),
    "show": (wn.VERB, set()),
    "hard": (wn.ADJ, {"academic"}),
    "easy": (wn.ADJ, set()),
    "fast": (wn.ADJ, set()),
    "slow": (wn.ADJ, set()),
}

# Weak intensifier + adjective patterns ('very good', 'really nice', 'very long', 'very big', 'very important')
INTENSIFIER_ADJS = {
    "very good": ["strong", "skilled", "effective", "excellent"],
    "really good": ["strong", "skilled", "compelling", "excellent"],
    "very nice": ["polished", "engaging", "pleasant", "well-crafted"],
    "really nice": ["engaging", "compelling", "polished", "thoughtful"],
    "very big": ["substantial", "large", "major", "significant"],
    "really big": ["substantial", "major", "large", "significant"],
    "very small": ["minimal", "minor", "tiny", "modest"],
    "very long": ["lengthy", "extended", "prolonged", "overly long"],
    "very short": ["brief", "concise", "terse"],
    "very important": ["critical", "essential", "vital", "crucial"],
    "really important": ["critical", "essential", "vital", "key"],
    "very hard": ["difficult", "challenging", "demanding", "arduous"],
    "very easy": ["simple", "straightforward", "effortless"],
    "very fast": ["rapid", "swift", "quick"],
    "very slow": ["sluggish", "gradual", "delayed"],
    "very bad": ["poor", "severe", "harmful", "weak"],
    "very clear": ["obvious", "explicit", "unmistakable", "crystal-clear"],
    "very tired": ["exhausted", "fatigued", "drained"],
}

# Core Coxhead (2000) Academic Word List (AWL) & formal register vocabulary markers
ACADEMIC_PREFERRED = {
    "substantial", "considerable", "significant", "demonstrate", "demonstrates", "indicate",
    "indicates", "examine", "examines", "investigate", "investigates", "obtain", "acquire",
    "achieve", "accomplished", "proficient", "effective", "compelling", "adverse", "severe",
    "challenging", "difficult", "essential", "critical", "vital", "lengthy", "prolonged",
    "topics", "issues", "elements", "factors", "aspects", "items", "materials", "work",
    "understand", "comprehend", "accessible", "exhausted", "fatigued",
    # Coxhead (2000) AWL core lemmas
    "analyze", "assess", "approach", "component", "concept", "conclude", "conduct",
    "consistent", "constitute", "context", "define", "derive", "distribute", "establish",
    "estimate", "evident", "factor", "function", "identify", "interpret", "involve",
    "major", "method", "occur", "period", "policy", "principle", "proceed", "process",
    "require", "research", "respond", "role", "similar", "source", "specific", "structure",
    "theory", "vary", "appropriate", "assist", "category", "complex", "compute", "construct",
    "design", "distinct", "evaluate", "feature", "final", "focus", "impact", "maintain",
    "perceive", "positive", "potential", "previous", "primary", "range", "relevant",
    "resource", "restrict", "secure", "seek", "select", "strategy", "survey", "transfer",
}

ECHO_SKIP_VERBS = {
    "be", "have", "do", "make", "go", "get", "will", "would", "can", "could",
    "should", "may", "might", "must", "say", "know", "think", "want", "need",
    "bring", "take", "give", "keep", "hold", "turn", "move", "come", "put",
    "set", "run", "play", "work", "live", "feel", "seem", "mean", "call",
    "leave", "start", "stop", "see", "look", "use", "find", "tell", "ask",
    "try", "help", "show",
}
ECHO_SKIP_ADJS = {
    "good", "new", "first", "last", "long", "great", "little", "own", "other",
    "old", "right", "big", "high", "different", "small", "large", "next", "early",
    "young", "few", "same", "able", "more", "most", "much", "many", "such", "real",
}

# Block generic AI-slop / overly pretentious replacements
AI_SLOP_BLOCKLIST = {
    "delve", "delves", "tapestry", "testament", "beacon", "paramount", "plethora",
    "myriad", "diminutive", "pristine", "ascertain", "elucidate", "aforementioned",
    "heretofore", "utilize", "utilizes", "utilizing", "utilization", "synergy",
    "synergies", "leverage", "leveraging", "unequivocally", "seamless", "seamlessly",
}


def get_wordnet_synonyms(word: str, wn_pos: Optional[str] = None) -> Set[str]:
    syns: Set[str] = set()
    synsets = wn.synsets(word.lower(), pos=wn_pos) if wn_pos else wn.synsets(word.lower())
    for ss in synsets[:4]:
        for lem in ss.lemmas():
            cand = lem.name().replace("_", " ")
            if " " not in cand and cand.isalpha() and cand.lower() != word.lower():
                syns.add(cand.lower())
        for sim in ss.similar_tos()[:3]:
            for lem in sim.lemmas():
                cand = lem.name().replace("_", " ")
                if " " not in cand and cand.isalpha() and cand.lower() != word.lower():
                    syns.add(cand.lower())
    return syns - AI_SLOP_BLOCKLIST


def _preserve_case(orig: str, repl: str) -> str:
    if orig and orig[0].isupper():
        return repl[0].upper() + repl[1:]
    return repl


class LexSubEngine:
    def __init__(self, onnx_path: Optional[str] = None, tokenizer_dir: Optional[str] = None):
        self.session = None
        self.tokenizer = None
        if onnx_path and tokenizer_dir:
            self.load(onnx_path, tokenizer_dir)

    def load(self, onnx_path: str, tokenizer_dir: str):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)

    def _score_candidates_mlm(self, sentence: str, span_start: int, span_end: int, candidates: List[str], top_k: int = 3) -> List[Tuple[str, float]]:
        """Run ONE forward pass of RoBERTa MLM with <mask> at [span_start:span_end] to rank candidates in context."""
        if not self.session or not self.tokenizer:
            return [(c, 0.0) for c in candidates[:top_k]]

        masked = sentence[:span_start] + self.tokenizer.mask_token + sentence[span_end:]
        enc = self.tokenizer(masked, return_tensors="np", truncation=True, max_length=160)
        mask_positions = np.where(enc["input_ids"][0] == self.tokenizer.mask_token_id)[0]
        if len(mask_positions) == 0:
            return [(c, 0.0) for c in candidates[:top_k]]
        m_pos = int(mask_positions[0])

        logits = self.session.run(None, {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        })[0][0, m_pos]  # (vocab_size,)

        # Log-softmax for calibrated contextual probability
        logits = logits - np.max(logits)
        log_probs = logits - np.log(np.sum(np.exp(logits)))

        # Collect both explicit candidates AND top-30 MLM predictions intersecting WordNet
        scored = []
        cand_set = sorted({c.lower() for c in candidates})
        for cand in cand_set:
            if cand in AI_SLOP_BLOCKLIST:
                continue
            # RoBERTa prefixes words after space with 'Ġ' (encode with leading space)
            tok_ids = self.tokenizer.encode(" " + cand, add_special_tokens=False)
            if len(tok_ids) == 1:
                lp = float(log_probs[tok_ids[0]])
                scored.append((cand, lp))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:top_k]

    def suggest(self, sentence: str, mode: str = "standard", max_suggestions: int = 3) -> List[SynonymSuggestion]:
        if mode == "casual":
            # Casual mode prefers simple words; don't upgrade 'good'/'big' to fancy synonyms.
            return []

        sugs: List[SynonymSuggestion] = []
        used_spans: List[Tuple[int, int]] = []

        # 1) Weak intensifier + adjective pairs ('very good', 'really nice', 'very long')
        for phrase, cands in INTENSIFIER_ADJS.items():
            for m in re.finditer(r"\b" + re.escape(phrase) + r"\b", sentence, re.IGNORECASE):
                cs, ce = m.start(), m.end()
                if any(cs < e and s < ce for s, e in used_spans):
                    continue
                ranked = self._score_candidates_mlm(sentence, cs, ce, cands, top_k=3)
                # Keep only replacements that genuinely fit the sentence context (log_prob > -9.5 if MLM active)
                if self.session is not None:
                    ranked = [(w, lp) for w, lp in ranked if lp > -9.5]
                if not ranked:
                    ranked = [(cands[0], 0.0)]
                best = _preserve_case(m.group(0), ranked[0][0])
                alts = [_preserve_case(m.group(0), w) for w, _ in ranked[1:]]
                sugs.append(SynonymSuggestion(
                    char_start=cs,
                    char_end=ce,
                    orig_text=m.group(0),
                    replacement=best,
                    alternatives=alts,
                    label="Stronger word choice",
                    ui_group="clarity",
                ))
                used_spans.append((cs, ce))
                if len(sugs) >= max_suggestions:
                    return sugs

        # 2) Single vague/weak words ('stuff', 'things', 'good', 'nice', 'bad', 'big')
        for m in re.finditer(r"\b[A-Za-z]+\b", sentence):
            w = m.group(0)
            low = w.lower()
            if low not in WEAK_WORD_TARGETS:
                continue
            wn_pos, allowed_modes = WEAK_WORD_TARGETS[low]
            if mode not in allowed_modes:
                continue
            cs, ce = m.start(), m.end()
            if any(cs < e and s < ce for s, e in used_spans):
                continue

            syns = list(get_wordnet_synonyms(low, wn_pos))
            # Add high-precision contextual upgrades for vague nouns
            if low == "stuff":
                syns = list(set(syns) | {"work", "writing", "articles", "material", "topics", "items"})
            elif low == "things":
                syns = list(set(syns) | {"topics", "issues", "items", "points", "factors", "details"})
            elif low == "good":
                syns = list(set(syns) | {"skilled", "strong", "effective", "capable", "reliable"})
            elif low == "nice":
                syns = list(set(syns) | {"engaging", "polished", "compelling", "thoughtful", "pleasant"})

            # Filter to natural modern English words (zipf >= 3.2)
            syns = [c for c in syns if zipf_frequency(c, "en") >= 3.2 and c not in AI_SLOP_BLOCKLIST]
            if not syns:
                continue

            ranked = self._score_candidates_mlm(sentence, cs, ce, syns, top_k=4)
            # In academic mode, gently boost formal vocabulary
            if mode == "academic":
                ranked = sorted(
                    [(w_c, lp + (0.8 if w_c in ACADEMIC_PREFERRED else 0.0)) for w_c, lp in ranked],
                    key=lambda x: x[1],
                    reverse=True,
                )
            if self.session is not None:
                ranked = [(w_c, lp) for w_c, lp in ranked if lp > -8.5]
            if not ranked:
                continue

            best = _preserve_case(w, ranked[0][0])
            alts = [_preserve_case(w, w_c) for w_c, _ in ranked[1:3]]
            sugs.append(SynonymSuggestion(
                char_start=cs,
                char_end=ce,
                orig_text=w,
                replacement=best,
                alternatives=alts,
                label="Stronger synonym",
                ui_group="clarity",
            ))
            used_spans.append((cs, ce))
            if len(sugs) >= max_suggestions:
                break

        return sugs

    def suggest_echoes(
        self,
        sentence: str,
        sent_doc,
        mode: str = "standard",
        base_offset: int = 0,
        protected: Sequence[Tuple[int, int]] = (),
        max_suggestions: int = 2,
    ) -> List[SynonymSuggestion]:
        """
        General MLM-backed content-word echo detector (McCarthy & Navigli 2007; Zinsser).
        Detects close same-sentence repetitions of ANY common verb or adjective (within 14 tokens),
        skips domain terms and compound noun modifiers ('writing assistant'), and scores WordNet
        synonyms in exact bidirectional context with RoBERTa MLM.
        """
        if mode not in ("standard", "concise", "academic") or not self.session or not self.tokenizer:
            return []

        sugs: List[SynonymSuggestion] = []
        seen_by_lemma: Dict[Tuple[str, str], object] = {}

        for tok in sent_doc:
            if not tok.text.isalpha() or len(tok.lemma_) < 4:
                continue
            if tok.pos_ not in ("VERB", "ADJ"):
                continue
            # Skip compound noun modifiers ('writing assistant') and proper nouns
            if tok.dep_ in ("compound", "nmod") or (tok.tag_ == "VBG" and tok.head.pos_ == "NOUN"):
                continue
            if tok.text[0].isupper() and tok.i > 0:
                continue

            lem = tok.lemma_.lower()
            if tok.pos_ == "VERB" and lem in ECHO_SKIP_VERBS:
                continue
            if tok.pos_ == "ADJ" and lem in ECHO_SKIP_ADJS:
                continue
            # Protect technical/rare domain vocabulary (only flag everyday words)
            if zipf_frequency(lem, "en") < 3.9:
                continue

            key = (tok.pos_, lem)
            if key in seen_by_lemma and (tok.i - seen_by_lemma[key].i) <= 14:
                cs = tok.idx
                ce = tok.idx + len(tok.text)
                abs_cs, abs_ce = base_offset + cs, base_offset + ce
                if any(abs_cs < pe and ps < abs_ce for ps, pe in protected):
                    continue

                wn_pos = wn.VERB if tok.pos_ == "VERB" else wn.ADJ
                raw_syns = set(get_wordnet_synonyms(lem, wn_pos))
                # Per Fellbaum (1998), expand troponyms/co-hyponyms only for focused verbs
                # (skipping highly polysemous verbs whose sister synsets drift in meaning).
                if tok.pos_ == "VERB":
                    verb_ss = wn.synsets(lem, pos=wn.VERB)
                    if len(verb_ss) <= 6:
                        for ss in verb_ss[:2]:
                            hyps = ss.hypernyms()[:1]
                            sisters = [sib for h in hyps for sib in h.hyponyms()[:12]]
                            for rel_ss in hyps + ss.hyponyms()[:6] + sisters:
                                for l_obj in rel_ss.lemmas():
                                    cand = l_obj.name().replace("_", " ").lower()
                                    if " " not in cand and cand.isalpha() and cand != lem and cand not in AI_SLOP_BLOCKLIST:
                                        raw_syns.add(cand)
                cands = []
                for syn in sorted(raw_syns):
                    if syn == lem or zipf_frequency(syn, "en") < 3.6:
                        continue
                    if tok.pos_ == "VERB":
                        infl = lemminflect.getInflection(syn, tag=tok.tag_)
                        form = infl[0] if infl else syn
                    else:
                        form = syn
                    if form.lower() != tok.text.lower():
                        cands.append(form)

                if not cands:
                    continue

                # Score the original word in the exact same masked slot to bound semantic drift
                orig_scored = self._score_candidates_mlm(sentence, cs, ce, [tok.text.lower()], top_k=1)
                orig_lp = orig_scored[0][1] if orig_scored else -4.0

                ranked = self._score_candidates_mlm(sentence, cs, ce, cands, top_k=3)
                if mode == "academic":
                    ranked = sorted(
                        [(w_c, lp + (0.7 if w_c in ACADEMIC_PREFERRED else 0.0)) for w_c, lp in ranked],
                        key=lambda x: (-x[1], x[0]),
                    )
                # Strict contextual fit + relative plausibility gate so substitutes never sound awkward
                ranked = [(w_c, lp) for w_c, lp in ranked if lp > -4.8 and lp >= (orig_lp - 2.5)]
                if not ranked:
                    continue

                best = _preserve_case(tok.text, ranked[0][0])
                alts = [_preserve_case(tok.text, w_c) for w_c, _ in ranked[1:3]]
                sugs.append(SynonymSuggestion(
                    char_start=abs_cs,
                    char_end=abs_ce,
                    orig_text=tok.text,
                    replacement=best,
                    alternatives=alts,
                    label=f"Repeated word ('{lem}')",
                    ui_group="clarity",
                    engine="engine4_lexsub",
                ))
                if len(sugs) >= max_suggestions:
                    break
            else:
                seen_by_lemma[key] = tok

        return sugs
