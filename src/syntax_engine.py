"""
Redline Suite — Dependency-Tree Linguistic & Psycholinguistic Engine.

Implements general syntactic, morphological, and clarity diagnostics grounded
in published linguistics and editorial literature rather than ad-hoc regexes:
  - Bryant, Felice & Briscoe (2017, ERRANT): Dependency-tree Subject-Verb
    Agreement (VERB:SVA) across intervening prepositional phrases and
    Modal/Auxiliary Verb-Form enforcement (VERB:FORM) via lemminflect.
  - Williams & Bizup (Style: Lessons in Clarity and Grace): General
    nominalization unburier via WordNet derivationally_related_forms(),
    generalized passive-to-active voice (simple, modal, perfect), and
    expletive opener tightening.
  - The Chicago Manual of Style (CMOS 6.24) & Quirk et al. (1985):
    Dependency-tree introductory adverbial clause comma detection.
  - Pinker (2014) & Gibson (1998, Dependency Locality Theory):
    Overloaded multi-clause run-on sentence splitting.
"""

from dataclasses import dataclass, asdict
import re
from typing import Dict, List, Optional, Sequence, Tuple

import lemminflect
from nltk.corpus import wordnet as wn
from wordfreq import zipf_frequency


@dataclass
class SyntaxSuggestion:
    char_start: int
    char_end: int
    orig_text: str
    replacement: str
    label: str
    ui_group: str  # correctness | clarity | conciseness | tone
    rule_id: str
    engine: str = "engine1_syntax"

    def to_dict(self):
        return asdict(self)


# Nouns that accept plural or dual agreement in standard English (skip to avoid FPs)
COLLECTIVE_OR_QUANT_HEADS = {
    "data", "media", "staff", "team", "family", "group", "committee", "government",
    "police", "people", "cattle", "number", "majority", "minority", "lot", "plenty",
    "couple", "pair", "half", "part", "rest", "most", "some", "all", "none", "percent",
    "variety", "series", "species", "means", "news", "mathematics", "physics", "economics",
    "politics", "ethics", "statistics", "linguistics", "scissors", "trousers", "glasses",
    "alumnae", "alumni", "criteria", "phenomena", "bacteria", "fungi", "nuclei",
}

LIGHT_VERBS = {
    "make", "do", "give", "perform", "conduct", "carry", "provide",
    "offer", "undertake", "execute",
}

# Exact overrides for nominalizations whose WordNet stem mapping can pick a secondary verb
NOMINALIZATION_VERB_OVERRIDES: Dict[str, str] = {
    "analysis": "analyze",
    "decision": "decide",
    "evaluation": "evaluate",
    "investigation": "investigate",
    "explanation": "explain",
    "summary": "summarize",
    "comparison": "compare",
    "assessment": "assess",
    "examination": "examine",
    "demonstration": "demonstrate",
    "illustration": "illustrate",
    "discussion": "discuss",
    "description": "describe",
    "recommendation": "recommend",
    "verification": "verify",
    "modification": "modify",
    "identification": "identify",
    "classification": "classify",
    "optimization": "optimize",
    "implementation": "implement",
    "exploration": "explore",
    "measurement": "measure",
    "calculation": "calculate",
    "estimation": "estimate",
    "reduction": "reduce",
    "improvement": "improve",
    "selection": "select",
    "inspection": "inspect",
    "validation": "validate",
    "redesign": "redesign",
    "review": "review",
}

NOMINALIZATION_SUFFIXES = (
    "tion", "sion", "ment", "ance", "ence", "ysis",
)

SUBORD_CLAUSAL_OPENERS = {
    "although", "though", "because", "since", "when", "whenever",
    "while", "if", "unless", "until", "after", "before", "once", "whereas",
}


def _preserve_case(orig: str, repl: str) -> str:
    if orig and orig[0].isupper() and repl and repl[0].islower():
        return repl[0].upper() + repl[1:]
    return repl


def _overlaps(a: int, b: int, spans: Sequence[Tuple[int, int]]) -> bool:
    for s, e in spans:
        if a < e and s < b:
            return True
    return False


def _derive_verb_from_noun(noun: str) -> Optional[str]:
    """Use Princeton WordNet derivationally_related_forms() to unbury a nominalization."""
    low = noun.lower()
    if low in NOMINALIZATION_VERB_OVERRIDES:
        return NOMINALIZATION_VERB_OVERRIDES[low]
    if not low.endswith(NOMINALIZATION_SUFFIXES) or len(low) < 6:
        return None

    cands = []
    for ss in wn.synsets(low, pos=wn.NOUN)[:3]:
        for lem in ss.lemmas():
            for rel in lem.derivationally_related_forms():
                if rel.synset().pos() == wn.VERB:
                    v = rel.name().replace("_", " ").lower()
                    if " " not in v and v.isalpha() and len(v) >= 4:
                        # Require shared stem prefix (first 3 letters) to avoid semantic drift
                        if v[:3] == low[:3] and zipf_frequency(v, "en") >= 3.6:
                            cands.append((zipf_frequency(v, "en"), v))
    if not cands:
        return None
    cands.sort(reverse=True)
    return cands[0][1]


def _conjugate_like(target_lemma: str, source_verb_tok) -> Optional[str]:
    """Inflect target_lemma to match source_verb_tok's exact Penn Treebank verb tag."""
    tag = source_verb_tok.tag_
    if tag not in ("VB", "VBP", "VBZ", "VBD", "VBG", "VBN"):
        tag = "VB"
    infl = lemminflect.getInflection(target_lemma, tag=tag)
    return infl[0] if infl else None


class SyntaxEngine:
    """
    Dependency-tree linguistic engine sharing RulesEngine's parsed spaCy Doc.
    """

    def analyze(self, text: str, doc, mode: str, protected: Sequence[Tuple[int, int]]) -> List[SyntaxSuggestion]:
        sugs: List[SyntaxSuggestion] = []
        sugs.extend(self._check_aux_verb_forms(text, doc, protected))
        sugs.extend(self._check_sva_tree(text, doc, protected))
        sugs.extend(self._check_intro_clause_comma(text, doc, protected))
        sugs.extend(self._check_coordinate_adjectives(text, doc, protected))
        sugs.extend(self._check_nominalizations(text, doc, mode, protected))
        sugs.extend(self._check_passive_voice_general(text, doc, mode, protected))
        sugs.extend(self._check_expletives_and_runons(text, doc, mode, protected))
        return sugs

    def _check_aux_verb_forms(self, text: str, doc, protected: Sequence[Tuple[int, int]]) -> List[SyntaxSuggestion]:
        """
        ERRANT VERB:FORM: Enforce English auxiliary selection across all verbs:
          - Modal (can/could/will/would/should/may/might/must) or do/does/did -> base VB
          - Perfect have/has/had (non-passive, non-'had to') -> past participle VBN
        """
        sugs: List[SyntaxSuggestion] = []
        for tok in doc:
            if tok.pos_ not in ("VERB", "AUX") or not tok.text.isalpha() or not tok.text.islower():
                continue
            aux_children = [c for c in tok.children if c.dep_ == "aux" and c.i < tok.i]
            if not aux_children:
                continue
            # Check the closest auxiliary immediately governing this verb
            aux_children.sort(key=lambda c: c.i)
            last_aux = aux_children[-1]
            # Require close proximity (no intervening clause)
            if tok.i - last_aux.i > 3:
                continue
            # Skip 'to' infinitive markers and 'be' auxiliaries
            if last_aux.tag_ == "TO" or last_aux.lemma_.lower() == "be":
                continue

            aux_low = last_aux.text.lower()
            # 1) Modal or do-support governs base form VB
            if last_aux.tag_ == "MD" or aux_low in ("do", "does", "did"):
                # Skip contractions like 'd (could be 'had' or 'would')
                if "'" in aux_low or "’" in aux_low:
                    continue
                if tok.tag_ in ("VBZ", "VBD", "VBN"):
                    # Guard against 'did better' or participial adjectives
                    if tok.tag_ == "VBN" and tok.text.endswith("ed") and aux_low in ("can", "could", "will", "would", "should", "may", "might", "must"):
                        continue
                    base = "have" if tok.text == "has" else (lemminflect.getInflection(tok.lemma_, tag="VB") or [None])[0]
                    if base and base != tok.text:
                        cs, ce = tok.idx, tok.idx + len(tok.text)
                        if not _overlaps(cs, ce, protected):
                            sugs.append(SyntaxSuggestion(cs, ce, tok.text, base, "Verb form", "correctness", "syn_aux_base"))

            # 2) Perfect have/has/had governs past participle VBN
            elif aux_low in ("have", "has", "had"):
                # Skip passive ('has been reviewed') and semi-modal ('had to go')
                if any(c.dep_ == "auxpass" or c.tag_ == "TO" for c in tok.children):
                    continue
                if tok.tag_ == "VBD":
                    vbn = (lemminflect.getInflection(tok.lemma_, tag="VBN") or [None])[0]
                    if vbn and vbn != tok.text:
                        cs, ce = tok.idx, tok.idx + len(tok.text)
                        if not _overlaps(cs, ce, protected):
                            sugs.append(SyntaxSuggestion(cs, ce, tok.text, vbn, "Verb participle", "correctness", "syn_have_vbn"))

        return sugs

    def _check_sva_tree(self, text: str, doc, protected: Sequence[Tuple[int, int]]) -> List[SyntaxSuggestion]:
        """
        ERRANT VERB:SVA: Dependency-tree subject-verb agreement that handles
        intervening prepositional phrases ('The quality of these models were')
        and direct pronoun/noun mismatches across arbitrary English verbs.
        """
        sugs: List[SyntaxSuggestion] = []
        for tok in doc:
            if tok.pos_ not in ("VERB", "AUX") or not tok.text.isalpha():
                continue
            if tok.morph.get("VerbForm") != ["Fin"]:
                continue
            # Skip verbs governed by a modal/aux (handled by _check_aux_verb_forms)
            if any(c.dep_ in ("aux", "auxpass") for c in tok.children):
                continue

            subjs = [c for c in tok.children if c.dep_ in ("nsubj", "nsubjpass") and c.i < tok.i]
            if len(subjs) != 1:
                continue
            subj = subjs[0]

            # Skip coordinated subjects ('Alice and Bob are', 'speed and accuracy matter')
            if any(c.dep_ in ("cc", "conj") for c in subj.children):
                continue
            # Skip relative pronouns and existential 'there'
            s_low = subj.text.lower()
            if s_low in ("who", "which", "that", "there", "what", "whatever", "whoever", "none", "all", "some", "most", "any"):
                continue
            if s_low in COLLECTIVE_OR_QUANT_HEADS:
                continue

            # Determine subject number cleanly
            subj_num = None  # "sg" or "pl"
            if subj.tag_ == "PRP":
                if s_low in ("he", "she", "it"):
                    subj_num = "sg"
                elif s_low in ("we", "they", "you"):
                    subj_num = "pl"
                elif s_low == "i":
                    subj_num = "1sg"
            elif subj.tag_ == "NN":
                # Skip mass/uncountable singular nouns used as 'a <quant> of <plural>'
                dets = [c.text.lower() for c in subj.children if c.dep_ == "det"]
                has_of_prep = any(c.dep_ == "prep" and c.text.lower() == "of" for c in subj.children)
                if has_of_prep and "a" in dets and s_low in ("lot", "number", "couple", "bunch", "handful", "variety", "range", "group", "series", "set", "majority", "minority"):
                    continue
                subj_num = "sg"
            elif subj.tag_ == "NNS":
                subj_num = "pl"
            else:
                continue

            v_low = tok.text.lower()
            # Skip subjunctive 'if it were' / 'if I were' / 'as if ... were' / 'wish ... were'
            if v_low == "were":
                sent_prefix = text[tok.sent.start_char : tok.idx].lower()
                if any(k in sent_prefix for k in ("if ", "wish ", "wishes ", "wished ", "suppose ")):
                    continue

            repl = None
            if subj_num == "sg":
                if v_low == "were":
                    repl = "was"
                elif v_low == "are":
                    repl = "is"
                elif v_low == "have":
                    repl = "has"
                elif v_low == "do":
                    repl = "does"
                elif tok.tag_ == "VBP" and tok.pos_ == "VERB" and tok.text.islower():
                    # Only fire when subject is adjacent or separated cleanly by 'of <NP>'
                    if tok.i - subj.i == 1 or any(c.dep_ == "prep" and c.text.lower() == "of" for c in subj.children):
                        infl = lemminflect.getInflection(tok.lemma_, tag="VBZ")
                        if infl and infl[0] != v_low:
                            repl = infl[0]
            elif subj_num == "pl":
                if v_low == "was":
                    repl = "were"
                elif v_low == "is":
                    repl = "are"
                elif v_low == "has":
                    repl = "have"
                elif v_low == "does":
                    repl = "do"
                elif tok.tag_ == "VBZ" and tok.pos_ == "VERB" and tok.text.islower():
                    infl = lemminflect.getInflection(tok.lemma_, tag="VBP")
                    if infl and infl[0] != v_low:
                        repl = infl[0]
            elif subj_num == "1sg":
                if v_low == "is":
                    repl = "am"
                elif v_low == "has":
                    repl = "have"
                elif v_low == "are":
                    repl = "am"

            if repl and repl != v_low:
                cs, ce = tok.idx, tok.idx + len(tok.text)
                if not _overlaps(cs, ce, protected):
                    sugs.append(SyntaxSuggestion(cs, ce, tok.text, _preserve_case(tok.text, repl), "Subject-verb agreement", "correctness", "syn_sva_tree"))

        return sugs

    def _check_intro_clause_comma(self, text: str, doc, protected: Sequence[Tuple[int, int]]) -> List[SyntaxSuggestion]:
        """
        CMOS 6.24 / Quirk et al.: Require a comma after an introductory dependent
        adverbial clause (advcl introduced by SCONJ) of 4+ words preceding the main clause.
        """
        sugs: List[SyntaxSuggestion] = []
        for sent in doc.sents:
            toks = list(sent)
            if len(toks) < 7:
                continue
            first = toks[0]
            if first.text.lower() not in SUBORD_CLAUSAL_OPENERS:
                continue
            root = sent.root
            # Find the introductory advcl headed by this sentence-initial SCONJ
            advcl = None
            for child in root.children:
                if child.dep_ == "advcl" and child.left_edge.i == first.i and child.right_edge.i < root.i:
                    advcl = child
                    break
            if advcl is None:
                continue
            clause_len = advcl.right_edge.i - advcl.left_edge.i + 1
            if not (4 <= clause_len <= 22):
                continue
            # Must contain a finite verb inside the introductory clause
            if not any(t.morph.get("VerbForm") == ["Fin"] for t in doc[advcl.left_edge.i : advcl.right_edge.i + 1]):
                continue
            end_tok = advcl.right_edge
            if end_tok.i + 1 >= len(doc):
                continue
            nxt = doc[end_tok.i + 1]
            # Already punctuated
            if end_tok.is_punct or nxt.text in (",", ";", ":", "—", "--", ")"):
                continue
            # Require the next token to begin the main clause (not a conjunction extending the advcl)
            if nxt.pos_ in ("CCONJ", "SCONJ"):
                continue
            if end_tok.text.isalpha():
                cs, ce = end_tok.idx, end_tok.idx + len(end_tok.text)
                if not _overlaps(cs, ce, protected):
                    sugs.append(SyntaxSuggestion(cs, ce, end_tok.text, end_tok.text + ",", "Introductory clause comma", "correctness", "syn_intro_advcl_comma"))
        return sugs

    def _check_coordinate_adjectives(self, text: str, doc, protected: Sequence[Tuple[int, int]]) -> List[SyntaxSuggestion]:
        """
        CMOS 6.36: Separate two adjacent coordinate participial modifiers
        preceding a noun ('updated compiled version' -> 'updated, compiled version').
        Restricts to two participial (-ed) amod modifiers to avoid cumulative adjectives
        like 'large language models' or 'local African contexts'.
        """
        sugs: List[SyntaxSuggestion] = []
        skip_words = {"united", "related", "limited", "used", "based", "named", "called", "known", "owned"}
        for i in range(len(doc) - 2):
            t1, t2, noun = doc[i], doc[i + 1], doc[i + 2]
            if noun.pos_ != "NOUN" or t1.head != noun or t2.head != noun:
                continue
            if t1.dep_ != "amod" or t2.dep_ != "amod":
                continue
            if not (t1.text.isalpha() and t2.text.isalpha() and t1.text.islower() and t2.text.islower()):
                continue
            if t1.text in skip_words or t2.text in skip_words:
                continue
            # Require both modifiers to be participial -ed adjectives with whitespace between them
            if not (t1.text.endswith("ed") and t2.text.endswith("ed") and len(t1.text) >= 5 and len(t2.text) >= 5):
                continue
            if text[t1.idx + len(t1.text) : t2.idx] != " ":
                continue
            cs, ce = t1.idx, t2.idx + len(t2.text)
            if not _overlaps(cs, ce, protected):
                sugs.append(SyntaxSuggestion(cs, ce, text[cs:ce], f"{t1.text}, {t2.text}", "Coordinate adjectives", "correctness", "syn_coord_adj"))
        return sugs

    def _check_nominalizations(self, text: str, doc, mode: str, protected: Sequence[Tuple[int, int]]) -> List[SyntaxSuggestion]:
        """
        Williams & Bizup (Ch. 3–4): Detect buried actions in:
          A) '<light_verb> (out) (a/an/the) <nominalization> of <obj>'
          B) 'have/has/had (a/an) <plan(s)/intention(s)/hope(s)/need/desire/tendency> to <verb>'
          C) 'in <NP> for <nominalization> for ...' -> 'in <gerund> <NP> for ...'
        """
        if mode not in ("standard", "concise", "academic", "casual"):
            return []
        sugs: List[SyntaxSuggestion] = []

        # Pattern A: light verb + nominalization + 'of'
        for tok in doc:
            if tok.pos_ != "VERB" or tok.lemma_.lower() not in LIGHT_VERBS:
                continue
            # Collect optional particle ('carry out')
            prt = [c for c in tok.children if c.dep_ == "prt" and c.i == tok.i + 1]
            dobjs = [c for c in tok.children if c.dep_ == "dobj" and c.i > tok.i]
            if len(dobjs) != 1:
                continue
            dobj = dobjs[0]
            if dobj.pos_ != "NOUN" or not dobj.text.isalpha():
                continue
            # Keep modifiers minimal (only determiner, no complex adjectives that would be lost)
            dobj_mods = [c for c in dobj.children if c.dep_ in ("amod", "compound", "nummod", "poss")]
            if dobj_mods:
                continue
            of_preps = [c for c in dobj.children if c.dep_ == "prep" and c.text.lower() == "of" and c.i == dobj.i + 1]
            if not of_preps:
                continue
            of_tok = of_preps[0]
            # Span must be contiguous: <verb> [out] [a/an/the] <nom> of
            if of_tok.i - tok.i > 4:
                continue
            # Verify no negation/adverb jammed between light verb and dobj
            between = doc[tok.i + 1 : dobj.i]
            if any(t.dep_ not in ("prt", "det") for t in between):
                continue

            derived = _derive_verb_from_noun(dobj.text)
            if not derived:
                continue
            conjugated = _conjugate_like(derived, tok)
            if not conjugated:
                continue

            cs = tok.idx
            ce = of_tok.idx + len(of_tok.text)
            orig_span = text[cs:ce]
            if not _overlaps(cs, ce, protected):
                sugs.append(SyntaxSuggestion(
                    cs, ce, orig_span, _preserve_case(orig_span, conjugated),
                    "Unbury nominalization", "clarity", "syn_williams_nom",
                ))

        # Pattern B: 'have/has/had [a/an] <infinitive-taking nominalization> to' -> '<verb> to'
        inf_nom_map = {
            "plan": "plan", "plans": "plan",
            "intention": "intend", "intentions": "intend",
            "hope": "hope", "hopes": "hope",
            "desire": "want",
            "need": "need",
            "tendency": "tend",
        }
        for tok in doc:
            if tok.lemma_.lower() != "have" or tok.pos_ not in ("VERB", "AUX"):
                continue
            # Skip negated ('do not have plans to') or passive/perfect auxiliary uses
            if any(c.dep_ == "neg" for c in tok.children):
                continue
            nxt_idx = tok.i + 1
            if nxt_idx < len(doc) and doc[nxt_idx].text.lower() in ("a", "an"):
                nxt_idx += 1
            if nxt_idx + 1 >= len(doc):
                continue
            nom_tok = doc[nxt_idx]
            to_tok = doc[nxt_idx + 1]
            nom_low = nom_tok.text.lower()
            if nom_low not in inf_nom_map or to_tok.text.lower() != "to":
                continue
            # Skip if 'have' itself is preceded by negation ('no', 'not', "n't")
            if tok.i > 0 and doc[tok.i - 1].text.lower() in ("not", "n't", "never", "no"):
                continue
            target_lemma = inf_nom_map[nom_low]
            conjugated = _conjugate_like(target_lemma, tok)
            if not conjugated:
                continue
            cs = tok.idx
            ce = nom_tok.idx + len(nom_tok.text)
            orig_span = text[cs:ce]
            if not _overlaps(cs, ce, protected):
                sugs.append(SyntaxSuggestion(
                    cs, ce, orig_span, _preserve_case(orig_span, conjugated),
                    "Unbury nominalization", "clarity", "syn_have_nom_to",
                ))

        # Pattern C: 'in <Obj> for <nominalization> for ...' -> 'in <VBG> <Obj> for ...'
        for i in range(1, len(doc) - 3):
            in_tok, obj_tok, for1, nom_tok, after_tok = doc[i - 1], doc[i], doc[i + 1], doc[i + 2], doc[i + 3]
            if in_tok.text.lower() != "in" or for1.text.lower() != "for" or after_tok.text.lower() != "for":
                continue
            if obj_tok.pos_ not in ("PROPN", "NOUN") or not obj_tok.text.isalpha():
                continue
            if nom_tok.pos_ != "NOUN" or not nom_tok.text.isalpha() or not nom_tok.text.islower():
                continue
            derived = _derive_verb_from_noun(nom_tok.text)
            if not derived:
                continue
            gerund = (lemminflect.getInflection(derived, tag="VBG") or [None])[0]
            if not gerund:
                continue
            cs = obj_tok.idx
            ce = nom_tok.idx + len(nom_tok.text)
            orig_span = text[cs:ce]
            if not _overlaps(cs, ce, protected):
                sugs.append(SyntaxSuggestion(
                    cs, ce, orig_span, f"{gerund} {obj_tok.text}",
                    "Improve wording", "clarity", "syn_prep_nom_gerund",
                ))

        return sugs

    def _check_passive_voice_general(self, text: str, doc, mode: str, protected: Sequence[Tuple[int, int]]) -> List[SyntaxSuggestion]:
        """
        Williams & Bizup (Ch. 4): Convert clear single-clause agent-passives to active voice
        in everyday/concise/casual modes (intentionally preserving strategic passive voice in academic mode).
        Supports simple ('was reviewed by'), present ('is reviewed by'), modal ('should be reviewed by'),
        and perfect ('has been approved by') passives.
        """
        if mode not in ("standard", "concise", "casual"):
            return []
        sugs: List[SyntaxSuggestion] = []
        for sent in doc.sents:
            root = sent.root
            auxpass = [c for c in root.children if c.dep_ == "auxpass"]
            nsubjpass = [c for c in root.children if c.dep_ == "nsubjpass"]
            agents = [c for c in root.children if c.dep_ == "agent" and c.text.lower() == "by"]
            if not (auxpass and nsubjpass and agents):
                continue
            # Skip complex multi-clause sentences or negated passives to prevent scrambling meaning
            if any(c.dep_ in ("conj", "cc", "advcl", "ccomp", "neg") for c in root.children):
                continue
            # Require agent phrase to sit near the end of the sentence (no dangling trailing clauses)
            pobjs = [c for c in agents[0].children if c.dep_ == "pobj"]
            if not pobjs:
                continue
            agent_span = doc[pobjs[0].left_edge.i : pobjs[0].right_edge.i + 1]
            last_non_punct = sent[-2] if sent[-1].is_punct and len(sent) > 1 else sent[-1]
            if agent_span[-1].i != last_non_punct.i:
                continue

            subj_span = doc[nsubjpass[0].left_edge.i : nsubjpass[0].right_edge.i + 1]
            c_start, c_end = sent.start_char, sent.end_char
            if _overlaps(c_start, c_end, protected):
                continue

            other_aux = sorted([c for c in root.children if c.dep_ == "aux" and c.i < root.i], key=lambda c: c.i)
            auxpass_low = auxpass[0].text.lower()
            agent_head = pobjs[0]
            agent_is_plural = agent_head.tag_ == "NNS" or agent_head.text.lower() in ("they", "we", "you")

            if other_aux:
                first_aux = other_aux[0]
                if first_aux.tag_ == "MD":
                    # Modal passive: 'The code must be reviewed by the team.' -> 'The team must review the code.'
                    base_v = (lemminflect.getInflection(root.lemma_, tag="VB") or [root.lemma_])[0]
                    verb_core = f"{first_aux.text.lower()} {base_v}"
                elif first_aux.lemma_.lower() == "have" and auxpass_low == "been":
                    # Perfect passive: 'The patch has been tested by engineers.' -> 'Engineers have tested the patch.'
                    have_form = "had" if first_aux.text.lower() == "had" else ("have" if agent_is_plural else "has")
                    verb_core = f"{have_form} {root.text}"
                else:
                    continue
            else:
                if auxpass_low in ("was", "were"):
                    v_tag = "VBD"
                else:
                    v_tag = "VBP" if agent_is_plural else "VBZ"
                infl = lemminflect.getInflection(root.lemma_, tag=v_tag)
                verb_core = infl[0] if infl else root.text

            prt = [c.text for c in root.children if c.dep_ == "prt"]
            verb_phrase = " ".join([verb_core] + prt)

            agent_txt = agent_span.text
            agent_cap = agent_txt[0].upper() + agent_txt[1:]
            subj_txt = subj_span.text
            if subj_txt and subj_txt[0].isupper() and subj_span[0].pos_ != "PROPN":
                subj_txt = subj_txt[0].lower() + subj_txt[1:]

            punct = sent[-1].text if sent[-1].is_punct else ""
            active_sent = f"{agent_cap} {verb_phrase} {subj_txt}{punct}"
            if active_sent != sent.text:
                sugs.append(SyntaxSuggestion(c_start, c_end, sent.text, active_sent, "Active voice", "clarity", "syn_passive_active"))
        return sugs

    def _check_expletives_and_runons(self, text: str, doc, mode: str, protected: Sequence[Tuple[int, int]]) -> List[SyntaxSuggestion]:
        """
        Williams Ch. 3 (expletive subjects) & Pinker (2014) / Gibson (1998) DLT
        (splitting overloaded 38+ word multi-clause run-on sentences cleanly).
        """
        sugs: List[SyntaxSuggestion] = []

        # 1) Expletive opener tightening: 'There are many developers who use...' -> 'Many developers use...'
        if mode in ("standard", "concise", "academic"):
            exp_re = re.compile(
                r"(?:^|(?<=[.!?]\s))There\s+(?:are|were)\s+"
                r"(many|several|numerous|multiple|few|some|most|two|three|four|five)\s+"
                r"([a-z]{3,})\s+(?:who|that)\s+(?=[a-z])"
            )
            for m in exp_re.finditer(text):
                cs, ce = m.start(), m.end()
                if not _overlaps(cs, ce, protected):
                    q = m.group(1)
                    noun = m.group(2)
                    repl = f"{q[0].upper() + q[1:]} {noun} "
                    sugs.append(SyntaxSuggestion(cs, ce, m.group(0), repl, "Direct subject (trim expletive)", "conciseness", "syn_expletive"))

        # 2) Gibson (1998) / Pinker (2014): Split overloaded 34+ word sentences with 3+ finite clauses
        # at a clean midpoint coordinating boundary (', and <Pronoun> <verb>' -> '. <Pronoun> <verb>').
        if mode in ("standard", "concise", "casual"):
            for sent in doc.sents:
                toks = list(sent)
                word_toks = [t for t in toks if t.text.isalpha()]
                if len(word_toks) < 34:
                    continue
                finite_count = sum(1 for t in toks if t.morph.get("VerbForm") == ["Fin"])
                if finite_count < 3:
                    continue
                s_len = len(toks)
                low_bound = int(s_len * 0.35)
                high_bound = int(s_len * 0.72)
                for i in range(low_bound, min(high_bound, s_len - 3)):
                    if toks[i].text == "," and toks[i + 1].text.lower() in ("and", "so"):
                        subj = toks[i + 2]
                        v_tok = toks[i + 3]
                        if (
                            subj.text.lower() in ("it", "they", "we", "you", "he", "she", "this", "that")
                            and (v_tok.morph.get("VerbForm") == ["Fin"] or v_tok.tag_ == "MD")
                        ):
                            cs = toks[i].idx
                            ce = subj.idx + len(subj.text)
                            if not _overlaps(cs, ce, protected):
                                cap_subj = subj.text[0].upper() + subj.text[1:]
                                sugs.append(SyntaxSuggestion(
                                    cs, ce, text[cs:ce], f". {cap_subj}",
                                    "Split long sentence", "clarity", "syn_dlt_split_runon",
                                ))
                                break

        return sugs
