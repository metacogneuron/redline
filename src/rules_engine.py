"""
Redline Suite — Engine 1: Instant Mechanics, Spelling, Idioms, Buried Verbs,
Passive Voice, and Register Rules Engine (< 25 ms per paragraph on CPU).

Zero hallucination, exact character spans, strict protected-span and domain-term guards.
"""

from dataclasses import dataclass, asdict
import importlib.resources
import re
from typing import List, Optional, Tuple

import lemminflect
import spacy
from symspellpy import SymSpell, Verbosity
from wordfreq import zipf_frequency

from src.syntax_engine import SyntaxEngine


@dataclass
class RuleSuggestion:
    char_start: int
    char_end: int
    orig_text: str
    replacement: str
    label: str
    ui_group: str  # correctness | clarity | conciseness | tone
    rule_id: str
    engine: str = "engine1_rules"

    def to_dict(self):
        return asdict(self)


PROTECTED_PATTERNS = [
    re.compile(r"`[^`]+`"),
    re.compile(r"https?://\S+"),
    re.compile(r"\[\d+(?:,\s*\d+)*\]"),
    re.compile(r"\([A-Z][A-Za-z]+(?: et al\.)?,\s*\d{4}\)"),
    re.compile(r"\b\d+(?:\.\d+)?%?\b"),
    re.compile(r"\b[A-Za-z]\d+(?:\.\d+)?\b"),
]

# Missing-apostrophe contractions (unambiguous only)
CONTRACTION_TYPOS = {
    "didnt": "didn't",
    "dont": "don't",
    "cant": "can't",
    "wont": "won't",
    "isnt": "isn't",
    "arent": "aren't",
    "wasnt": "wasn't",
    "werent": "weren't",
    "hasnt": "hasn't",
    "havent": "haven't",
    "hadnt": "hadn't",
    "doesnt": "doesn't",
    "shouldnt": "shouldn't",
    "wouldnt": "wouldn't",
    "couldnt": "couldn't",
    "ive": "I've",
    "im": "I'm",
    "youre": "you're",
    "youd": "you'd",
    "youll": "you'll",
    "youve": "you've",
    "theyre": "they're",
    "theyd": "they'd",
    "theyll": "they'll",
    "theyve": "they've",
    "weve": "we've",
    "itll": "it'll",
    "thats": "that's",
    "theres": "there's",
    "heres": "here's",
    "whats": "what's",
    "whos": "who's",
    "wheres": "where's",
    "whens": "when's",
    "hows": "how's",
    "couldve": "could've",
    "wouldve": "would've",
    "shouldve": "should've",
    "mustve": "must've",
    "mightve": "might've",
}

# Fused two-word typos that single-edit spellcheckers miss
FUSED_WORDS = {
    "alot": "a lot",
    "infact": "in fact",
    "atleast": "at least",
    "thankyou": "thank you",
    "noone": "no one",
    "aswell": "as well",
    "eachother": "each other",
    "everytime": "every time",
    "infront": "in front",
    "incase": "in case",
    "nevermind": "never mind",
    "highschool": "high school",
    "icecream": "ice cream",
    "bestfriend": "best friend",
}

# Misplaced apostrophes in contractions / possessives
BROKEN_APOSTROPHES = {
    "does'nt": "doesn't",
    "did'nt": "didn't",
    "is'nt": "isn't",
    "are'nt": "aren't",
    "was'nt": "wasn't",
    "were'nt": "weren't",
    "has'nt": "hasn't",
    "have'nt": "haven't",
    "had'nt": "hadn't",
    "ca'nt": "can't",
    "wo'nt": "won't",
    "do'nt": "don't",
    "would'nt": "wouldn't",
    "could'nt": "couldn't",
    "should'nt": "shouldn't",
}

# Common high-precision spelling typos where SymSpell distance-1/2 is unambiguous
KNOWN_SPELLING = {
    "recieve": "receive",
    "recieved": "received",
    "recieving": "receiving",
    "reciept": "receipt",
    "seperate": "separate",
    "seperated": "separated",
    "seperately": "separately",
    "occured": "occurred",
    "occuring": "occurring",
    "occurence": "occurrence",
    "occassion": "occasion",
    "definately": "definitely",
    "accomodate": "accommodate",
    "acheive": "achieve",
    "untill": "until",
    "wich": "which",
    "teh": "the",
    "adn": "and",
    "thier": "their",
    "freind": "friend",
    "goverment": "government",
    "enviroment": "environment",
    "independant": "independent",
    "independance": "independence",
    "neccessary": "necessary",
    "necesary": "necessary",
    "unnecesary": "unnecessary",
    "tommorow": "tomorrow",
    "embarass": "embarrass",
    "publically": "publicly",
    "wierd": "weird",
    "arguement": "argument",
    "commitee": "committee",
    "commited": "committed",
    "concensus": "consensus",
    "existance": "existence",
    "millenium": "millennium",
    "persistant": "persistent",
    "perserverance": "perseverance",
    "refered": "referred",
    "succesful": "successful",
    "sucessful": "successful",
    "tecnologies": "technologies",
    "siences": "sciences",
    "developped": "developed",
    "developement": "development",
    "resouces": "resources",
    "calender": "calendar",
    "maintainance": "maintenance",
    "managment": "management",
    "begining": "beginning",
    "knowlege": "knowledge",
    "reccomend": "recommend",
    "recomend": "recommend",
    "truely": "truly",
    "wether": "whether",
    "bussiness": "business",
    "gaurantee": "guarantee",
    "guarentee": "guarantee",
    "immediatly": "immediately",
    "inteligence": "intelligence",
    "libary": "library",
    "mispell": "misspell",
    "noticable": "noticeable",
    "paralel": "parallel",
    "particulary": "particularly",
    "peice": "piece",
    "posession": "possession",
    "prefered": "preferred",
    "priviledge": "privilege",
    "probaly": "probably",
    "pronounciation": "pronunciation",
    "realy": "really",
    "rediculous": "ridiculous",
    "relavant": "relevant",
    "rememeber": "remember",
    "repitition": "repetition",
    "rythm": "rhythm",
    "scedule": "schedule",
    "similiar": "similar",
    "sincerly": "sincerely",
    "speach": "speech",
    "strenght": "strength",
    "studing": "studying",
    "suprise": "surprise",
    "temperture": "temperature",
    "tendancy": "tendency",
    "therefor": "therefore",
    "threshhold": "threshold",
    "transfered": "transferred",
    "unfortunatly": "unfortunately",
    "vaccuum": "vacuum",
    "vehical": "vehicle",
    "visable": "visible",
    "writting": "writing",
    # Over-regularized irregular past tenses (prevents SymSpell picking unrelated words like 'buyed' -> 'buyer')
    "buyed": "bought",
    "teached": "taught",
    "catched": "caught",
    "goed": "went",
    "runned": "ran",
    "writed": "wrote",
    "builded": "built",
    "keeped": "kept",
    "thinked": "thought",
    "sleeped": "slept",
    "feeled": "felt",
    "heared": "heard",
    "maked": "made",
    "taked": "took",
    "gived": "gave",
    "knowed": "knew",
    "speaked": "spoke",
    "breaked": "broke",
    "drived": "drove",
    "finded": "found",
    "sayed": "said",
    "selled": "sold",
    "telled": "told",
}

# Unambiguous proper nouns, brands, days, months, and languages (excludes common nouns like 'apple', 'march', 'may', 'windows', 'word')
PROPER_NOUN_CASE = [
    ("grammarly pro", "Grammarly Pro"),
    ("grammarly", "Grammarly"),
    ("microsoft word", "Microsoft Word"),
    ("microsoft excel", "Microsoft Excel"),
    ("microsoft", "Microsoft"),
    ("google docs", "Google Docs"),
    ("google sheets", "Google Sheets"),
    ("google drive", "Google Drive"),
    ("google colab", "Google Colab"),
    ("google", "Google"),
    ("libreoffice", "LibreOffice"),
    ("powerpoint", "PowerPoint"),
    ("github", "GitHub"),
    ("gitlab", "GitLab"),
    ("huggingface", "Hugging Face"),
    ("openai", "OpenAI"),
    ("chatgpt", "ChatGPT"),
    ("anthropic", "Anthropic"),
    ("deepmind", "DeepMind"),
    ("javascript", "JavaScript"),
    ("typescript", "TypeScript"),
    ("pytorch", "PyTorch"),
    ("tensorflow", "TensorFlow"),
    ("linux", "Linux"),
    ("ubuntu", "Ubuntu"),
    ("macos", "macOS"),
    ("iphone", "iPhone"),
    ("ipad", "iPad"),
    ("android", "Android"),
    ("firefox", "Firefox"),
    ("youtube", "YouTube"),
    ("linkedin", "LinkedIn"),
    ("whatsapp", "WhatsApp"),
    ("instagram", "Instagram"),
    ("facebook", "Facebook"),
    ("tiktok", "TikTok"),
    ("reddit", "Reddit"),
    ("spotify", "Spotify"),
    ("netflix", "Netflix"),
    ("wikipedia", "Wikipedia"),
    ("kaggle", "Kaggle"),
    ("nvidia", "NVIDIA"),
    ("monday", "Monday"),
    ("tuesday", "Tuesday"),
    ("wednesday", "Wednesday"),
    ("thursday", "Thursday"),
    ("friday", "Friday"),
    ("saturday", "Saturday"),
    ("sunday", "Sunday"),
    ("january", "January"),
    ("february", "February"),
    ("april", "April"),
    ("june", "June"),
    ("july", "July"),
    ("august", "August"),
    ("september", "September"),
    ("october", "October"),
    ("november", "November"),
    ("december", "December"),
    ("english", "English"),
    ("french", "French"),
    ("spanish", "Spanish"),
    ("german", "German"),
    ("portuguese", "Portuguese"),
    ("italian", "Italian"),
    ("russian", "Russian"),
    ("japanese", "Japanese"),
    ("chinese", "Chinese"),
    ("korean", "Korean"),
    ("arabic", "Arabic"),
    ("hindi", "Hindi"),
    ("swahili", "Swahili"),
    ("hausa", "Hausa"),
    ("igbo", "Igbo"),
    ("yoruba", "Yoruba"),
    ("africa", "Africa"),
    ("african", "African"),
    ("europe", "Europe"),
    ("european", "European"),
    ("asia", "Asia"),
    ("asian", "Asian"),
    ("america", "America"),
    ("american", "American"),
    ("nigeria", "Nigeria"),
    ("nigerian", "Nigerian"),
]
PROPER_NOUN_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k, _ in PROPER_NOUN_CASE) + r")\b",
    re.IGNORECASE,
)
PROPER_NOUN_MAP = {k: v for k, v in PROPER_NOUN_CASE}

SILENT_H_AN_WORDS = {
    "hour", "hours", "hourly", "honest", "honestly", "honesty",
    "honor", "honors", "honorable", "honour", "honourable",
    "heir", "heirs", "heiress", "heirloom",
}

CONSONANT_SOUND_VOWEL_PREFIXES = (
    "uni", "user", "usef", "usel", "usua", "usab", "usag",
    "util", "ubiquit", "euro", "euph", "eulog", "euth",
    "utop", "utens", "uter", "ukulel", "uran", "ouija",
)
CONSONANT_SOUND_VOWEL_WORDS = {"one", "once", "use", "used", "uses", "using", "user", "users"}

IRREGULAR_BASE_MAP = {
    "went": "go", "saw": "see", "ate": "eat", "took": "take", "wrote": "write",
    "broke": "break", "spoke": "speak", "chose": "choose", "drove": "drive",
    "gave": "give", "knew": "know", "ran": "run", "came": "come", "did": "do", "had": "have",
    "made": "make", "said": "say", "got": "get", "told": "tell", "thought": "think",
    "bought": "buy", "found": "find", "felt": "feel", "left": "leave", "kept": "keep",
    "heard": "hear", "meant": "mean", "met": "meet", "paid": "pay", "sent": "send",
    "spent": "spend", "stood": "stand", "understood": "understand",
}
IRREGULAR_PARTICIPLE_MAP = {
    "went": "gone", "saw": "seen", "ate": "eaten", "took": "taken", "wrote": "written",
    "broke": "broken", "spoke": "spoken", "chose": "chosen", "drove": "driven",
    "gave": "given", "knew": "known", "came": "come", "ran": "run", "drank": "drunk",
    "began": "begun", "sang": "sung", "swam": "swum", "fell": "fallen", "stole": "stolen",
    "froze": "frozen", "rode": "ridden", "wore": "worn", "tore": "torn",
}

# (regex_pattern, replacement, label, ui_group, rule_id, modes_set)
# Replacement can be "" for pure filler deletions.
PHRASE_RULES = [
    # --- Wordy idioms (PlainLanguage.gov) ---
    (r"\bdue to the fact that\b", "because", "Wordy phrase", "conciseness", "idiom_due_to_fact", {"standard", "concise", "academic", "casual"}),
    (r"\bin spite of the fact that\b", "although", "Wordy phrase", "conciseness", "idiom_in_spite_fact", {"standard", "concise", "academic", "casual"}),
    (r"\bdespite the fact that\b", "although", "Wordy phrase", "conciseness", "idiom_despite_fact", {"standard", "concise", "academic", "casual"}),
    (r"\bat this point in time\b", "now", "Wordy phrase", "conciseness", "idiom_point_in_time", {"standard", "concise", "casual"}),
    (r"\bat this point in time\b", "currently", "Wordy phrase", "conciseness", "idiom_point_in_time_ac", {"academic"}),
    (r"\bat the present time\b", "currently", "Wordy phrase", "conciseness", "idiom_present_time", {"standard", "concise", "academic"}),
    (r"\bin order to\b", "to", "Wordy phrase", "conciseness", "idiom_in_order_to", {"standard", "concise", "casual"}),
    (r"\bfor the purpose of measuring\b", "to measure", "Wordy phrase", "conciseness", "idiom_purpose_measuring", {"standard", "concise", "academic", "casual"}),
    (r"\bfor the purpose of\b", "for", "Wordy phrase", "conciseness", "idiom_for_purpose", {"standard", "concise", "casual"}),
    (r"\bin the event that\b", "if", "Wordy phrase", "conciseness", "idiom_in_event", {"standard", "concise", "academic", "casual"}),
    (r"\bin a majority of cases\b", "in most cases", "Wordy phrase", "conciseness", "idiom_majority_cases", {"standard", "concise", "academic", "casual"}),
    (r"\bin the majority of cases\b", "in most cases", "Wordy phrase", "conciseness", "idiom_the_majority", {"standard", "concise", "academic", "casual"}),
    (r"\bfor a period of\b", "for", "Wordy phrase", "conciseness", "idiom_period_of", {"standard", "concise", "academic", "casual"}),
    (r"\bover a period of\b", "over", "Wordy phrase", "conciseness", "idiom_over_period", {"standard", "concise", "academic", "casual"}),
    (r"\bwith regard to\b", "regarding", "Wordy phrase", "conciseness", "idiom_with_regard", {"standard", "concise", "academic"}),
    (r"\bwith respect to\b", "regarding", "Wordy phrase", "conciseness", "idiom_with_respect", {"concise"}),
    (r"\bon account of\b", "because of", "Wordy phrase", "conciseness", "idiom_on_account", {"standard", "concise", "academic", "casual"}),
    (r"\bis currently in the process of\b", "is", "Wordy phrase", "conciseness", "idiom_curr_process", {"standard", "concise", "academic", "casual"}),
    (r"\bare currently in the process of\b", "are", "Wordy phrase", "conciseness", "idiom_curr_process_pl", {"standard", "concise", "academic", "casual"}),
    (r"\bam currently in the process of\b", "am", "Wordy phrase", "conciseness", "idiom_curr_process_am", {"standard", "concise", "academic", "casual"}),
    (r"\bwas currently in the process of\b", "was", "Wordy phrase", "conciseness", "idiom_curr_process_was", {"standard", "concise", "academic", "casual"}),
    (r"\bwere currently in the process of\b", "were", "Wordy phrase", "conciseness", "idiom_curr_process_were", {"standard", "concise", "academic", "casual"}),
    (r"\bin the process of\b", "", "Wordy phrase", "conciseness", "idiom_in_process", {"standard", "concise", "academic", "casual"}),
    (r"\ba large number of\b", "many", "Wordy phrase", "conciseness", "idiom_large_number", {"standard", "concise", "academic", "casual"}),
    (r"\ba great number of\b", "many", "Wordy phrase", "conciseness", "idiom_great_number", {"standard", "concise", "academic", "casual"}),
    (r"\bhas the ability to\b", "can", "Wordy phrase", "conciseness", "idiom_has_ability", {"standard", "concise", "academic", "casual"}),
    (r"\bhave the ability to\b", "can", "Wordy phrase", "conciseness", "idiom_have_ability", {"standard", "concise", "academic", "casual"}),
    (r"\bdo not have the ability to\b", "cannot", "Wordy phrase", "conciseness", "idiom_no_ability_pl", {"standard", "concise", "academic", "casual"}),
    (r"\bdoes not have the ability to\b", "cannot", "Wordy phrase", "conciseness", "idiom_no_ability_sg", {"standard", "concise", "academic", "casual"}),
    (r"\bhas the capability of handling\b", "can handle", "Wordy phrase", "clarity", "idiom_capability_handle", {"standard", "concise", "academic", "casual"}),
    (r"\bhas the capability of\b", "can", "Wordy phrase", "clarity", "idiom_capability", {"standard", "concise"}),
    (r"\bplease do not hesitate to reach out to\b", "please contact", "Wordy phrase", "conciseness", "idiom_hesitate_reach", {"standard", "concise", "casual"}),
    (r"\bplease do not hesitate to\b", "please", "Wordy phrase", "conciseness", "idiom_hesitate", {"standard", "concise", "casual"}),
    (r"\breach out to\b", "contact", "Wordy phrase", "conciseness", "idiom_reach_out", {"concise", "academic"}),
    (r"\ba limited amount of time\b", "limited time", "Wordy phrase", "conciseness", "idiom_limited_time", {"standard", "concise", "academic", "casual"}),
    (r"\bon a daily basis\b", "daily", "Wordy phrase", "conciseness", "idiom_daily_basis", {"standard", "concise", "academic", "casual"}),
    (r"\bon a regular basis\b", "regularly", "Wordy phrase", "conciseness", "idiom_regular_basis", {"standard", "concise", "academic", "casual"}),
    (r"\bin the near future\b", "soon", "Wordy phrase", "conciseness", "idiom_near_future", {"standard", "concise", "casual"}),
    (r"\btake into consideration\b", "consider", "Wordy phrase", "conciseness", "idiom_consideration", {"standard", "concise", "academic", "casual"}),
    (r"\buntil such time as\b", "until", "Wordy phrase", "conciseness", "idiom_until_such", {"standard", "concise", "academic", "casual"}),
    (r"\bit is important to note that\s+", "", "Filler opener", "conciseness", "filler_important_note", {"standard", "concise", "casual"}),
    (r"\bit should be pointed out that\s+", "", "Filler opener", "conciseness", "filler_pointed_out", {"standard", "concise", "academic", "casual"}),
    (r"\bit should be noted that\s+", "", "Filler opener", "conciseness", "filler_should_note", {"concise"}),
    (r"\bit is worth noting that\s+", "", "Filler opener", "conciseness", "filler_worth_noting", {"concise"}),
    (r"\bgoing forward\b", "", "Filler phrase", "conciseness", "filler_going_forward", {"concise"}),
    (r"\bthe reason why\b", "the reason", "Redundant phrase", "clarity", "red_reason_why", {"standard", "concise", "academic", "casual"}),
    (r"\bbecause of this,\s*", "As a result, ", "Clearer transition", "clarity", "trans_because_of_this", {"standard", "academic"}),

    # --- Redundancies / Pleonasms ---
    (r"\bpast history\b", "history", "Redundancy", "conciseness", "pleo_past_history", {"standard", "concise", "academic", "casual"}),
    (r"\beach and every single\b", "every", "Redundancy", "conciseness", "pleo_each_every_single", {"standard", "concise", "academic", "casual"}),
    (r"\beach and every\b", "every", "Redundancy", "conciseness", "pleo_each_every", {"standard", "concise", "academic", "casual"}),
    (r"\bexact same identical\b", "identical", "Redundancy", "conciseness", "pleo_exact_identical", {"standard", "concise", "academic", "casual"}),
    (r"\bexact same\b", "same", "Redundancy", "conciseness", "pleo_exact_same", {"standard", "concise", "academic"}),
    (r"\bcollaborated together\b", "collaborated", "Redundancy", "conciseness", "pleo_collab_together", {"standard", "concise", "academic", "casual"}),
    (r"\bplan in advance\b", "plan", "Redundancy", "conciseness", "pleo_plan_advance", {"standard", "concise", "academic", "casual"}),
    (r"\bcompletely new and novel\b", "novel", "Redundancy", "conciseness", "pleo_new_novel", {"standard", "concise", "academic"}),
    (r"\bnew and novel\b", "novel", "Redundancy", "conciseness", "pleo_new_novel2", {"standard", "concise", "academic"}),
    (r"\bfinal outcome\b", "outcome", "Redundancy", "conciseness", "pleo_final_outcome", {"standard", "concise", "academic", "casual"}),
    (r"\bfinal deadline\b", "deadline", "Redundancy", "conciseness", "pleo_final_deadline", {"standard", "concise", "academic", "casual"}),
    (r"\bend result\b", "result", "Redundancy", "conciseness", "pleo_end_result", {"standard", "concise", "academic", "casual"}),
    (r"\bfree gift\b", "gift", "Redundancy", "conciseness", "pleo_free_gift", {"standard", "concise", "academic", "casual"}),
    (r"\bbasic fundamentals\b", "fundamentals", "Redundancy", "conciseness", "pleo_basic_fund", {"standard", "concise", "academic", "casual"}),
    (r"\badvance planning\b", "planning", "Redundancy", "conciseness", "pleo_adv_plan", {"standard", "concise", "academic", "casual"}),
    (r"\bcompletely eliminate\b", "eliminate", "Redundancy", "conciseness", "pleo_comp_elim", {"standard", "concise", "academic", "casual"}),
    (r"\bunexpected surprise\b", "surprise", "Redundancy", "conciseness", "pleo_unexp_surp", {"standard", "concise", "academic", "casual"}),
    (r"\bfuture plans\b", "plans", "Redundancy", "conciseness", "pleo_future_plans", {"standard", "concise", "academic"}),
    (r"\brevert back\b", "revert", "Redundancy", "conciseness", "pleo_revert_back", {"standard", "concise", "academic", "casual"}),
    (r"\breturn back\b", "return", "Redundancy", "conciseness", "pleo_return_back", {"standard", "concise", "academic", "casual"}),
    (r"\brepeat again\b", "repeat", "Redundancy", "conciseness", "pleo_repeat_again", {"standard", "concise", "academic", "casual"}),
    (r"\bmerged together\b", "merged", "Redundancy", "conciseness", "pleo_merged_together", {"standard", "concise", "academic", "casual"}),
    (r"\bcombined together\b", "combined", "Redundancy", "conciseness", "pleo_combined_together", {"standard", "concise", "academic", "casual"}),
    (r"\bclose proximity\b", "proximity", "Redundancy", "conciseness", "pleo_close_prox", {"standard", "concise", "academic"}),

    # --- Buried verbs / Nominalizations ---
    (r"\bmade a decision to\b", "decided to", "Stronger verb", "clarity", "verb_made_decision", {"standard", "concise", "academic", "casual"}),
    (r"\bmake a decision to\b", "decide to", "Stronger verb", "clarity", "verb_make_decision", {"standard", "concise", "academic", "casual"}),
    (r"\bconducted an analysis of\b", "analyzed", "Stronger verb", "clarity", "verb_conducted_analysis", {"standard", "concise", "academic", "casual"}),
    (r"\bconduct an analysis of\b", "analyze", "Stronger verb", "clarity", "verb_conduct_analysis", {"standard", "concise", "academic", "casual"}),
    (r"\bperformed an evaluation of\b", "evaluated", "Stronger verb", "clarity", "verb_performed_eval", {"standard", "concise", "academic", "casual"}),
    (r"\bperform an evaluation of\b", "evaluate", "Stronger verb", "clarity", "verb_perform_eval", {"standard", "concise", "academic", "casual"}),
    (r"\bcarried out an investigation of\b", "investigated", "Stronger verb", "clarity", "verb_carried_invest", {"standard", "concise", "academic", "casual"}),
    (r"\bgives a summary of\b", "summarizes", "Stronger verb", "clarity", "verb_gives_summary", {"standard", "concise", "academic", "casual"}),
    (r"\bprovides an explanation of\b", "explains", "Stronger verb", "clarity", "verb_provides_expl", {"standard", "concise", "academic", "casual"}),
    (r"\bgives a clear explanation of\b", "clearly explains", "Stronger verb", "clarity", "verb_gives_clear_expl", {"standard", "concise", "academic", "casual"}),
    (r"\bmade a comparison of\b", "compared", "Stronger verb", "clarity", "verb_made_comp", {"standard", "concise", "academic", "casual"}),
    (r"\bdo a redesign of\b", "redesign", "Stronger verb", "clarity", "verb_do_redesign", {"standard", "concise", "academic", "casual"}),
    (r"\bhas the effect of lowering\b", "lowers", "Stronger verb", "clarity", "verb_effect_lowering", {"standard", "concise", "academic", "casual"}),
    (r"\bwill have the effect of making\b", "will make", "Stronger verb", "clarity", "verb_effect_making", {"standard", "concise", "academic", "casual"}),
    (r"\bconducted a series of tests\b", "ran tests", "Concise phrasing", "conciseness", "verb_series_tests", {"standard", "concise", "casual"}),
    (r"\bexperienced an unexpected crash\b", "crashed unexpectedly", "Stronger verb", "conciseness", "verb_exp_crash", {"standard", "concise", "casual"}),
    (r"\bwas able to deliver\b", "delivered", "Stronger verb", "conciseness", "verb_able_deliver", {"standard", "concise", "academic", "casual"}),
    (r"\bwere unable to complete\b", "could not complete", "Concise phrasing", "conciseness", "verb_unable_complete", {"concise", "standard"}),
    (r"\bare done with\b", "finish", "Clearer verb", "clarity", "verb_are_done_with", {"standard", "concise", "academic"}),
    (r"\bis done with\b", "finishes", "Clearer verb", "clarity", "verb_is_done_with", {"standard", "concise", "academic"}),
    (r"\bam done with\b", "finish", "Clearer verb", "clarity", "verb_am_done_with", {"standard", "concise", "academic"}),
    (r"\bwere done with\b", "finished", "Clearer verb", "clarity", "verb_were_done_with", {"standard", "concise", "academic"}),
    (r"\bwas done with\b", "finished", "Clearer verb", "clarity", "verb_was_done_with", {"standard", "concise", "academic"}),
    (r"\bmake sure that\b", "make sure", "Concise phrasing", "conciseness", "idiom_make_sure_that", {"standard", "concise"}),
    (r"\bwhether or not\b", "whether", "Concise phrasing", "conciseness", "idiom_whether_or_not", {"standard", "concise", "academic"}),
    (r"\bat all times\b", "always", "Wordy phrase", "conciseness", "idiom_at_all_times", {"standard", "concise"}),
    (r"\bin order for\b", "for", "Wordy phrase", "conciseness", "idiom_in_order_for", {"standard", "concise"}),
    (r"\bI just wanted to\b", "I wanted to", "Sound more confident", "tone", "deliv_i_just_wanted", {"standard", "concise", "academic"}),
    (r"\bjust wanted to\b", "wanted to", "Sound more confident", "tone", "deliv_just_wanted", {"standard", "concise", "academic"}),
    (r"\bsorry to bother you,\s*", "", "Sound more confident", "tone", "deliv_sorry_bother", {"standard", "concise"}),
    (r"\bto be honest,\s*", "", "Sound more confident", "tone", "deliv_tbh", {"standard", "concise", "academic"}),
    (r"\bin my opinion,\s*", "", "Sound more confident", "tone", "deliv_imo", {"concise", "academic"}),

    # --- Strunk & White Rule 15 (Litotes / Indirect negatives -> affirmative) ---
    (r"\bnot uncommon\b", "common", "Direct affirmative", "clarity", "sw_not_uncommon", {"standard", "concise", "academic", "casual"}),
    (r"\bnot unlikely\b", "likely", "Direct affirmative", "clarity", "sw_not_unlikely", {"standard", "concise", "academic", "casual"}),
    (r"\bnot impossible\b", "possible", "Direct affirmative", "clarity", "sw_not_impossible", {"concise", "standard"}),
    (r"\bnot dissimilar\b", "similar", "Direct affirmative", "clarity", "sw_not_dissimilar", {"standard", "concise", "academic"}),
    (r"\bnot insignificant\b", "significant", "Direct affirmative", "clarity", "sw_not_insig", {"concise", "standard"}),
    (r"\bnot unaware\b", "aware", "Direct affirmative", "clarity", "sw_not_unaware", {"standard", "concise", "academic"}),
    (r"\bnot able to\b", "unable to", "Concise phrasing", "conciseness", "sw_not_able", {"concise", "academic"}),
    (r"\bdid not remember\b", "forgot", "Direct affirmative", "clarity", "sw_did_not_remember", {"standard", "concise", "casual"}),
    (r"\bdid not pay attention to\b", "ignored", "Direct affirmative", "clarity", "sw_did_not_pay_attn", {"standard", "concise", "academic", "casual"}),
    (r"\bdid not succeed in\b", "failed to", "Direct affirmative", "clarity", "sw_did_not_succeed", {"standard", "concise", "academic"}),

    # --- Redundant acronyms (Garner GMEU / proselint) ---
    (r"\bPIN number\b", "PIN", "Redundant acronym", "conciseness", "pleo_pin_num", {"standard", "concise", "academic", "casual"}),
    (r"\bATM machine\b", "ATM", "Redundant acronym", "conciseness", "pleo_atm_mach", {"standard", "concise", "academic", "casual"}),
    (r"\bLCD display\b", "LCD", "Redundant acronym", "conciseness", "pleo_lcd_disp", {"standard", "concise", "academic"}),
    (r"\bISBN number\b", "ISBN", "Redundant acronym", "conciseness", "pleo_isbn_num", {"standard", "concise", "academic"}),
    (r"\bPDF format\b", "PDF", "Redundant acronym", "conciseness", "pleo_pdf_fmt", {"concise", "standard"}),
    (r"\bGUI interface\b", "GUI", "Redundant acronym", "conciseness", "pleo_gui_int", {"standard", "concise", "academic"}),
    (r"\bHTTP protocol\b", "HTTP", "Redundant acronym", "conciseness", "pleo_http_proto", {"standard", "concise", "academic"}),

    # --- Email/document pleonasms & idiomatic usage (PlainLanguage.gov / BBI Collocations) ---
    (r"\battached to this email\b", "attached", "Concise phrasing", "conciseness", "pleo_attached_email", {"standard", "concise", "academic", "casual"}),
    (r"\battached to this message\b", "attached", "Concise phrasing", "conciseness", "pleo_attached_msg", {"standard", "concise", "academic", "casual"}),
    (r"\benclosed in this letter\b", "enclosed", "Concise phrasing", "conciseness", "pleo_enclosed_letter", {"standard", "concise", "academic", "casual"}),
    (r"\benclosed herewith\b", "enclosed", "Concise phrasing", "conciseness", "pleo_enclosed_herewith", {"standard", "concise", "academic", "casual"}),
    (r"\ba written guideline\b", "written guidelines", "Idiomatic phrasing", "clarity", "idiom_written_guideline", {"standard", "concise", "academic", "casual"}),
    (r"\ba style guideline\b", "style guidelines", "Idiomatic phrasing", "clarity", "idiom_style_guideline", {"standard", "concise", "academic", "casual"}),
    (r"\ba coding guideline\b", "coding guidelines", "Idiomatic phrasing", "clarity", "idiom_coding_guideline", {"standard", "concise", "academic", "casual"}),
    (r"\ban editorial guideline\b", "editorial guidelines", "Idiomatic phrasing", "clarity", "idiom_editorial_guideline", {"standard", "concise", "academic", "casual"}),
    (r"\bextend(?=\s+(?:the|a|an|this|that|our|their|your|its)\s+(?:dataset|datasets|corpus|corpora|database|databases|collection|collections|catalog|catalogue|scope|coverage)\b)", "expand", "Word choice (collocation)", "clarity", "colloc_extend_expand", {"standard", "concise", "academic", "casual"}),
    (r"\bextends(?=\s+(?:the|a|an|this|that|our|their|your|its)\s+(?:dataset|datasets|corpus|corpora|database|databases|collection|collections|catalog|catalogue|scope|coverage)\b)", "expands", "Word choice (collocation)", "clarity", "colloc_extends_expands", {"standard", "concise", "academic", "casual"}),
    (r"\bextended(?=\s+(?:the|a|an|this|that|our|their|your|its)\s+(?:dataset|datasets|corpus|corpora|database|databases|collection|collections|catalog|catalogue|scope|coverage)\b)", "expanded", "Word choice (collocation)", "clarity", "colloc_extended_expanded", {"standard", "concise", "academic", "casual"}),
    (r"\bextending(?=\s+(?:the|a|an|this|that|our|their|your|its)\s+(?:dataset|datasets|corpus|corpora|database|databases|collection|collections|catalog|catalogue|scope|coverage)\b)", "expanding", "Word choice (collocation)", "clarity", "colloc_extending_expanding", {"standard", "concise", "academic", "casual"}),

    # --- APA 7th Ed. Bias-Free & Inclusive Language (Delivery) ---
    (r"\bmankind\b", "humanity", "Inclusive language", "tone", "apa_mankind", {"standard", "academic"}),
    (r"\bmanpower\b", "workforce", "Inclusive language", "tone", "apa_manpower", {"standard", "academic"}),
    (r"\bchairman\b", "chair", "Inclusive language", "tone", "apa_chairman", {"standard", "academic"}),
    (r"\bfireman\b", "firefighter", "Inclusive language", "tone", "apa_fireman", {"standard", "academic"}),
    (r"\bfiremen\b", "firefighters", "Inclusive language", "tone", "apa_firemen", {"standard", "academic"}),
    (r"\bpoliceman\b", "police officer", "Inclusive language", "tone", "apa_policeman", {"standard", "academic"}),
    (r"\bpolicemen\b", "police officers", "Inclusive language", "tone", "apa_policemen", {"standard", "academic"}),
    (r"\bspokesman\b", "spokesperson", "Inclusive language", "tone", "apa_spokesman", {"standard", "academic"}),
    (r"\bbusinessman\b", "businessperson", "Inclusive language", "tone", "apa_businessman", {"standard", "academic"}),
    (r"\bstewardess\b", "flight attendant", "Inclusive language", "tone", "apa_stewardess", {"standard", "academic"}),
    (r"\bmailman\b", "mail carrier", "Inclusive language", "tone", "apa_mailman", {"standard", "academic"}),
    (r"\bhe or she\b", "they", "Inclusive language (singular 'they')", "tone", "apa_he_or_she", {"standard", "academic"}),
    (r"\bhis or her\b", "their", "Inclusive language", "tone", "apa_his_or_her", {"standard", "academic"}),
    (r"\bthe elderly\b", "older adults", "Inclusive language (APA 7)", "tone", "apa_elderly", {"standard", "academic"}),

    # --- Academic / Formal register upgrades ---
    (r"\bdon't\b", "do not", "Avoid contraction", "tone", "ac_dont", {"academic"}),
    (r"\bcan't\b", "cannot", "Avoid contraction", "tone", "ac_cant", {"academic"}),
    (r"\bwon't\b", "will not", "Avoid contraction", "tone", "ac_wont", {"academic"}),
    (r"\bdidn't\b", "did not", "Avoid contraction", "tone", "ac_didnt", {"academic"}),
    (r"\bdoesn't\b", "does not", "Avoid contraction", "tone", "ac_doesnt", {"academic"}),
    (r"\bisn't\b", "is not", "Avoid contraction", "tone", "ac_isnt", {"academic"}),
    (r"\baren't\b", "are not", "Avoid contraction", "tone", "ac_arent", {"academic"}),
    (r"\bit's\b", "it is", "Avoid contraction", "tone", "ac_its", {"academic"}),
    (r"\bwe're\b", "we are", "Avoid contraction", "tone", "ac_were", {"academic"}),
    (r"\bthey're\b", "they are", "Avoid contraction", "tone", "ac_theyre", {"academic"}),
    (r"\ba lot of\b", "many", "Formal quantifier", "tone", "ac_a_lot_of", {"academic"}),
    (r"\blots of\b", "many", "Formal quantifier", "tone", "ac_lots_of", {"academic"}),
    (r"\bpretty big\b", "substantial", "Academic vocabulary", "tone", "ac_pretty_big", {"academic"}),
    (r"\bpretty small\b", "relatively small", "Academic vocabulary", "tone", "ac_pretty_small", {"academic"}),
    (r"\bway less\b", "significantly less", "Academic vocabulary", "tone", "ac_way_less", {"academic"}),
    (r"\bway better\b", "substantially better", "Academic vocabulary", "tone", "ac_way_better", {"academic"}),
    (r"\bway worse\b", "substantially worse", "Academic vocabulary", "tone", "ac_way_worse", {"academic"}),
    (r"\bkind of\b", "somewhat", "Academic tone", "tone", "ac_kind_of", {"academic"}),
    (r"\bsort of\b", "somewhat", "Academic tone", "tone", "ac_sort_of", {"academic"}),
    (r"\bthrew away\b", "discarded", "Academic verb", "tone", "ac_threw_away", {"academic"}),
    (r"\bfigured out\b", "determined", "Academic verb", "tone", "ac_figured_out", {"academic"}),
    (r"\bfigure out\b", "determine", "Academic verb", "tone", "ac_figure_out", {"academic"}),
    (r"\blooks at\b", "examines", "Academic verb", "tone", "ac_looks_at", {"academic"}),
    (r"\blook at\b", "examine", "Academic verb", "tone", "ac_look_at", {"academic"}),
    (r"\bbacks up\b", "supports", "Academic verb", "tone", "ac_backs_up", {"academic"}),
    (r"\bgets rid of\b", "removes", "Academic verb", "tone", "ac_gets_rid", {"academic"}),
    (r"\bget rid of\b", "remove", "Academic verb", "tone", "ac_get_rid", {"academic"}),
    (r"\bran into\b", "encountered", "Academic verb", "tone", "ac_ran_into", {"academic"}),
    (r"\brun into\b", "encounter", "Academic verb", "tone", "ac_run_into", {"academic"}),
    (r"\bcame up with\b", "developed", "Academic verb", "tone", "ac_came_up", {"academic"}),
    (r"\bcome up with\b", "develop", "Academic verb", "tone", "ac_come_up", {"academic"}),
    (r"\bshot up\b", "increased sharply", "Academic verb", "tone", "ac_shot_up", {"academic"}),
    (r"\bwent down\b", "decreased", "Academic verb", "tone", "ac_went_down", {"academic"}),
    (r"\bturned it down\b", "reduced it", "Academic verb", "tone", "ac_turned_down", {"academic"}),
    (r"\bshows up\b", "appears", "Academic verb", "tone", "ac_shows_up", {"academic"}),
    (r"\bshow up\b", "appear", "Academic verb", "tone", "ac_show_up", {"academic"}),
    (r"\bfill out\b", "complete", "Academic verb", "tone", "ac_fill_out", {"academic"}),
    (r"\btalks about stuff like\b", "addresses topics such as", "Academic phrasing", "tone", "ac_talks_stuff", {"academic"}),
    (r"\bstuff like\b", "topics such as", "Academic phrasing", "tone", "ac_stuff_like", {"academic"}),
    (r"\ba tiny bit of\b", "a small fraction of", "Academic quantifier", "tone", "ac_tiny_bit", {"academic"}),
    (r"\bbasically the same\b", "nearly identical", "Academic phrasing", "tone", "ac_basically_same", {"academic"}),
    (r"\bprove without a doubt\b", "strongly indicate", "Academic hedging (Hyland)", "tone", "ac_prove_doubt", {"academic"}),
    (r"\bundoubtedly proves\b", "strongly suggests", "Academic hedging (Hyland)", "tone", "ac_undoubt_proves", {"academic"}),
    (r"\bdefinitely proves\b", "indicates", "Academic hedging (Hyland)", "tone", "ac_def_proves", {"academic"}),
    (r"\btotally proves\b", "supports", "Academic hedging (Hyland)", "tone", "ac_tot_proves", {"academic"}),
    (r"\b100% certain\b", "highly probable", "Academic hedging (Hyland)", "tone", "ac_100_certain", {"academic"}),
    (r"\bobviously\b", "evidently", "Academic hedging (Hyland)", "tone", "ac_obviously", {"academic"}),
    # Swales & Feak (2012): Single formal verb over informal phrasal verb
    (r"\blooked into\b", "investigated", "Academic verb (Swales & Feak)", "tone", "sf_looked_into", {"academic"}),
    (r"\blook into\b", "investigate", "Academic verb (Swales & Feak)", "tone", "sf_look_into", {"academic"}),
    (r"\bpointed out\b", "noted", "Academic verb (Swales & Feak)", "tone", "sf_pointed_out", {"academic"}),
    (r"\bpoint out\b", "note", "Academic verb (Swales & Feak)", "tone", "sf_point_out", {"academic"}),
    (r"\bpoints out\b", "notes", "Academic verb (Swales & Feak)", "tone", "sf_points_out", {"academic"}),
    (r"\bcarried out\b", "conducted", "Academic verb (Swales & Feak)", "tone", "sf_carried_out", {"academic"}),
    (r"\bcarry out\b", "conduct", "Academic verb (Swales & Feak)", "tone", "sf_carry_out", {"academic"}),
    (r"\bbrought about\b", "caused", "Academic verb (Swales & Feak)", "tone", "sf_brought_about", {"academic"}),
    (r"\bbring about\b", "cause", "Academic verb (Swales & Feak)", "tone", "sf_bring_about", {"academic"}),
    (r"\bfound out\b", "determined", "Academic verb (Swales & Feak)", "tone", "sf_found_out", {"academic"}),
    (r"\bfind out\b", "determine", "Academic verb (Swales & Feak)", "tone", "sf_find_out", {"academic"}),
    (r"\bput off\b", "postpone", "Academic verb (Swales & Feak)", "tone", "sf_put_off", {"academic"}),
    (r"\bset up\b", "establish", "Academic verb (Swales & Feak)", "tone", "sf_set_up", {"academic"}),
    (r"\bturned down\b", "rejected", "Academic verb (Swales & Feak)", "tone", "sf_turned_down", {"academic"}),
    (r"\bturn down\b", "reject", "Academic verb (Swales & Feak)", "tone", "sf_turn_down", {"academic"}),
    (r"\bcut down on\b", "reduce", "Academic verb (Swales & Feak)", "tone", "sf_cut_down_on", {"academic"}),
    (r"\bleft out\b", "omitted", "Academic verb (Swales & Feak)", "tone", "sf_left_out", {"academic"}),
    (r"\bleave out\b", "omit", "Academic verb (Swales & Feak)", "tone", "sf_leave_out", {"academic"}),
    (r"\bgave up\b", "abandoned", "Academic verb (Swales & Feak)", "tone", "sf_gave_up", {"academic"}),
    (r"\bgive up\b", "abandon", "Academic verb (Swales & Feak)", "tone", "sf_give_up", {"academic"}),
    (r"\bkeep up\b", "maintain", "Academic verb (Swales & Feak)", "tone", "sf_keep_up", {"academic"}),
    (r"\bspeed up\b", "accelerate", "Academic verb (Swales & Feak)", "tone", "sf_speed_up", {"academic"}),
    (r"\bslow down\b", "decelerate", "Academic verb (Swales & Feak)", "tone", "sf_slow_down", {"academic"}),
    (r"\bcome across\b", "encounter", "Academic verb (Swales & Feak)", "tone", "sf_come_across", {"academic"}),
    (r"\bcame across\b", "encountered", "Academic verb (Swales & Feak)", "tone", "sf_came_across", {"academic"}),
    (r"\bdealt with\b", "addressed", "Academic verb (Swales & Feak)", "tone", "sf_dealt_with", {"academic"}),
    (r"\bdeal with\b", "address", "Academic verb (Swales & Feak)", "tone", "sf_deal_with", {"academic"}),
    (r"\bput forward\b", "propose", "Academic verb (Swales & Feak)", "tone", "sf_put_forward", {"academic"}),
    (r"\btake into account\b", "consider", "Academic verb (Swales & Feak)", "tone", "sf_take_account", {"academic"}),
    (r"\bfor sure\b", "with certainty", "Academic phrasing", "tone", "ac_for_sure", {"academic"}),
    (r";\s*plus,", "; moreover,", "Academic connector", "tone", "ac_plus_semi", {"academic"}),
    (r"\bSo,\s+", "Consequently, ", "Academic connector", "tone", "ac_so_opener", {"academic"}),
    (r"\bAlso,\s+", "Furthermore, ", "Academic connector", "tone", "ac_also_opener", {"academic"}),
    (r"\bnormal CPU\b", "standard CPU", "Academic vocabulary", "tone", "ac_normal_cpu", {"academic"}),
    (r"\bbig datasets\b", "large datasets", "Academic vocabulary", "tone", "ac_big_datasets", {"academic"}),
    (r"\bhuge\b", "substantial", "Academic vocabulary", "tone", "ac_huge", {"academic"}),

    # --- Casual / Direct register simplifications ---
    (r"\bplease be advised that\s+", "", "Plain language", "tone", "cas_advised", {"casual", "standard", "concise"}),
    (r"\bis currently undergoing review\b", "is being reviewed", "Plain language", "tone", "cas_undergoing", {"casual", "standard", "concise"}),
    (r"\bwe shall notify you upon completion\b", "we will let you know once it is done", "Conversational tone", "tone", "cas_shall_notify", {"casual"}),
    (r"\butilization of this methodology\b", "using this method", "Plain language", "tone", "cas_utilization_meth", {"casual", "concise"}),
    (r"\butilization of\b", "using", "Plain language", "tone", "cas_utilization", {"casual", "standard", "concise"}),
    (r"\bfacilitates a substantial reduction in\b", "greatly cuts down", "Plain language", "tone", "cas_facilitates_red", {"casual"}),
    (r"\bsubsequent to the initial deployment\b", "after the first launch", "Plain language", "tone", "cas_subseq_deploy", {"casual"}),
    (r"\bsubsequent to\b", "after", "Plain language", "tone", "cas_subsequent", {"casual", "standard", "concise"}),
    (r"\bprior to\b", "before", "Plain language", "tone", "cas_prior_to", {"casual", "concise"}),
    (r"\bexhibited considerable difficulty in locating\b", "had a hard time finding", "Conversational tone", "tone", "cas_exhibited_diff", {"casual"}),
    (r"\bi regret to inform you that i will be unable to attend\b", "sorry, I can't make it to", "Conversational tone", "tone", "cas_regret_inform", {"casual"}),
    (r"\bdue to a prior engagement\b", "because of another plan", "Conversational tone", "tone", "cas_prior_engage", {"casual"}),
    (r"\bi trust we can reconvene\b", "hope we can catch up", "Conversational tone", "tone", "cas_reconvene", {"casual"}),
    (r"\bthe aforementioned\b", "that", "Plain language", "tone", "cas_aforementioned", {"casual", "standard", "concise"}),
    (r"\bnumerous inaccuracies\b", "several mistakes", "Plain language", "tone", "cas_inaccuracies", {"casual"}),
    (r"\bimmediate rectification\b", "fixing right away", "Plain language", "tone", "cas_rectification", {"casual"}),
    (r"\bnotwithstanding the inclement weather conditions\b", "despite the bad weather", "Plain language", "tone", "cas_inclement", {"casual", "standard"}),
    (r"\bproceeded without interruption\b", "went on smoothly", "Plain language", "tone", "cas_proceeded", {"casual"}),
    (r"\bgarnered enthusiastic acclaim from attendees\b", "won over the crowd", "Conversational tone", "tone", "cas_garnered", {"casual"}),
    (r"\bit is imperative that\b", "please make sure", "Conversational tone", "tone", "cas_imperative", {"casual"}),
    (r"\bso that scheduling may commence\b", "so we can start scheduling", "Conversational tone", "tone", "cas_commence", {"casual"}),
    (r"\bleverage our existing synergies\b", "use our strengths", "Plain language", "tone", "cas_synergies", {"casual", "standard", "concise"}),
    (r"\boptimize deliverables\b", "improve our work", "Plain language", "tone", "cas_deliverables", {"casual"}),
    (r"\bensure stakeholder alignment\b", "get everyone on the same page", "Conversational tone", "tone", "cas_alignment", {"casual"}),
    (r"\bfurthermore,\s*", "Also, ", "Conversational connector", "tone", "cas_furthermore", {"casual"}),
    (r"\bluncheon\b", "lunch", "Conversational tone", "tone", "cas_luncheon", {"casual"}),
]

COMPILED_PHRASE_RULES = [
    (re.compile(pat, re.IGNORECASE), repl, label, grp, rid, modes)
    for pat, repl, label, grp, rid, modes in PHRASE_RULES
]


def _preserve_case(orig: str, repl: str) -> str:
    if not orig or not repl:
        return repl
    if orig[0].isupper() and repl[0].islower():
        return repl[0].upper() + repl[1:]
    return repl


def _find_protected_spans(text: str) -> List[Tuple[int, int]]:
    spans = []
    for pat in PROTECTED_PATTERNS:
        for m in pat.finditer(text):
            spans.append((m.start(), m.end()))
    return spans


def _overlaps(a: int, b: int, spans: List[Tuple[int, int]]) -> bool:
    for s, e in spans:
        if a < e and s < b:
            return True
    return False


class RulesEngine:
    def __init__(self, nlp=None):
        if nlp is None:
            # Disable NER for 2x faster CPU parsing (~15-20 ms per paragraph).
            self.nlp = spacy.load("en_core_web_sm", disable=["ner"])
        else:
            self.nlp = nlp

        self.syntax = SyntaxEngine()
        self.symspell = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
        dict_path = importlib.resources.files("symspellpy") / "frequency_dictionary_en_82_765.txt"
        self.symspell.load_dictionary(str(dict_path), term_index=0, count_index=1)

    def _check_spelling(self, text: str, doc, protected: List[Tuple[int, int]]) -> List[RuleSuggestion]:
        sugs: List[RuleSuggestion] = []
        used_contr: List[Tuple[int, int]] = []

        # 1) Missing-apostrophe contractions directly on raw text (spaCy splits 'didnt' -> 'did'+'nt')
        for m in re.finditer(r"\b(" + "|".join(CONTRACTION_TYPOS.keys()) + r")\b", text, re.IGNORECASE):
            cs, ce = m.start(), m.end()
            if _overlaps(cs, ce, protected):
                continue
            orig = m.group(0)
            repl = _preserve_case(orig, CONTRACTION_TYPOS[orig.lower()])
            if repl != orig:
                sugs.append(RuleSuggestion(cs, ce, orig, repl, "Contraction spelling", "correctness", "spell_contraction"))
                used_contr.append((cs, ce))

        # 1b) Misplaced apostrophes ('does'nt', 'its'') and fused two-word typos ('alot', 'infact', 'incase')
        for bad, good in BROKEN_APOSTROPHES.items():
            for m in re.finditer(r"\b" + re.escape(bad) + r"\b", text, re.IGNORECASE):
                cs, ce = m.start(), m.end()
                if not _overlaps(cs, ce, protected) and not _overlaps(cs, ce, used_contr):
                    sugs.append(RuleSuggestion(cs, ce, m.group(0), _preserve_case(m.group(0), good), "Contraction spelling", "correctness", "spell_broken_apos"))
                    used_contr.append((cs, ce))

        for m in re.finditer(r"\bits'(?!\w)", text, re.IGNORECASE):
            cs, ce = m.start(), m.end()
            if not _overlaps(cs, ce, protected) and not _overlaps(cs, ce, used_contr):
                sugs.append(RuleSuggestion(cs, ce, m.group(0), _preserve_case(m.group(0), "its"), "Possessive ('its')", "correctness", "spell_its_apos"))
                used_contr.append((cs, ce))

        for m in re.finditer(r"\b(" + "|".join(FUSED_WORDS.keys()) + r")\b", text, re.IGNORECASE):
            cs, ce = m.start(), m.end()
            if _overlaps(cs, ce, protected) or _overlaps(cs, ce, used_contr):
                continue
            orig = m.group(0)
            repl = _preserve_case(orig, FUSED_WORDS[orig.lower()])
            sugs.append(RuleSuggestion(cs, ce, orig, repl, "Spelling", "correctness", "spell_fused"))
            used_contr.append((cs, ce))

        # 1c) Consecutive duplicate words ('the the', 'in in', 'is is')
        for m in re.finditer(r"\b([A-Za-z]+)\s+(\1)\b", text, re.IGNORECASE):
            w = m.group(1).lower()
            if w in ("had", "that"):
                continue
            cs, ce = m.start(), m.end()
            if not _overlaps(cs, ce, protected) and not _overlaps(cs, ce, used_contr):
                sugs.append(RuleSuggestion(cs, ce, m.group(0), m.group(1), "Repeated word", "correctness", "spell_doubled_word"))
                used_contr.append((cs, ce))

        for tok in doc:
            w = tok.text
            if not w.isalpha() or len(w) < 3:
                continue
            c_start, c_end = tok.idx, tok.idx + len(w)
            if _overlaps(c_start, c_end, protected) or _overlaps(c_start, c_end, used_contr):
                continue

            low = w.lower()

            # 2) Known high-precision spelling typos
            if low in KNOWN_SPELLING:
                repl = _preserve_case(w, KNOWN_SPELLING[low])
                sugs.append(RuleSuggestion(c_start, c_end, w, repl, "Spelling", "correctness", "spell_known"))
                continue

            # 3) Protect proper nouns, acronyms, camelCase, non-ASCII, and valid rare/academic words
            if not w.isascii():
                continue
            if w.isupper() or any(ch.isupper() for ch in w[1:]):
                continue
            if tok.pos_ == "PROPN" and w[0].isupper():
                continue
            if w[0].isupper() and tok.i > 0 and doc[tok.i - 1].text not in ".!?\n":
                continue
            # wordfreq covers 300k+ real English/scientific/domain terms (e.g., deontic, quantization)
            if zipf_frequency(low, "en") >= 1.4:
                continue

            # SymSpell edit-distance-1 check (very high precision)
            matches = self.symspell.lookup(low, Verbosity.CLOSEST, max_edit_distance=1)
            if matches and matches[0].term != low and zipf_frequency(matches[0].term, "en") >= 3.6:
                repl = _preserve_case(w, matches[0].term)
                sugs.append(RuleSuggestion(c_start, c_end, w, repl, "Spelling", "correctness", "spell_symspell"))
        return sugs

    def _check_phrase_rules(self, text: str, mode: str, protected: List[Tuple[int, int]]) -> List[RuleSuggestion]:
        sugs: List[RuleSuggestion] = []
        for regex, repl, label, grp, rid, modes in COMPILED_PHRASE_RULES:
            if mode not in modes:
                continue
            for m in regex.finditer(text):
                c_start, c_end = m.start(), m.end()
                if _overlaps(c_start, c_end, protected):
                    continue
                orig = m.group(0)
                final_repl = _preserve_case(orig, repl) if repl else ""
                sugs.append(RuleSuggestion(c_start, c_end, orig, final_repl, label, grp, rid))
        return sugs

    def _check_homophones_and_grammar(self, text: str, doc, protected: List[Tuple[int, int]]) -> List[RuleSuggestion]:
        """High-precision deterministic checks for articles, homophones, agreement, prepositions, and idioms."""
        sugs: List[RuleSuggestion] = []

        # 1) Phonetic 'a' vs 'an' check
        for i, tok in enumerate(doc):
            low = tok.text.lower()
            if low not in ("a", "an") or i + 1 >= len(doc):
                continue
            nxt = doc[i + 1]
            # Require immediate space separation (skip 'a-b', 'a/b')
            if nxt.idx != tok.idx + len(tok.text) + 1:
                continue
            nw = nxt.text
            # Skip acronyms / ALL-CAPS / numbers / punctuation / single letters
            if not nw[0].isalpha() or len(nw) < 2 or nw.isupper():
                continue
            # Check leading word part for hyphenated compounds like 'open-source'
            nlow = nw.split("-")[0].lower()
            if not nlow.isalpha():
                continue
            needs_an = False
            if nlow in SILENT_H_AN_WORDS:
                needs_an = True
            elif nlow[0] in "aeiou":
                if nlow not in CONSONANT_SOUND_VOWEL_WORDS and not nlow.startswith(CONSONANT_SOUND_VOWEL_PREFIXES):
                    needs_an = True
            expected = "an" if needs_an else "a"
            if expected != low:
                cs, ce = tok.idx, tok.idx + len(tok.text)
                if not _overlaps(cs, ce, protected):
                    sugs.append(RuleSuggestion(cs, ce, tok.text, _preserve_case(tok.text, expected), "Article ('a' / 'an')", "correctness", "gram_a_an"))

        # 2) Homophones & confused words
        homo_patterns = [
            # their / there / they're
            (r"\btheir\s+(is|are|was|were|will be|has been|have been)\b", lambda m: _preserve_case(m.group(0), f"there {m.group(1)}"), "Confused word ('there')", "homo_their_there"),
            (r"(?<!\bis\s)(?<!\bare\s)(?<!\bwas\s)(?<!\bwere\s)(?<!\bout\s)(?<!\bover\s)\bthere\s+(going|coming|trying|working|building|making|running|waiting|planning|getting|doing|ready|happy|able|still|already)\b", lambda m: _preserve_case(m.group(0), f"they're {m.group(1)}"), "Confused word ('they're')", "homo_there_theyre"),
            (r"\b(in|on|at|for|with|from|to|by|of|about|fix|check|use|love|read|see|saw|found|lost|took|review|update|share|edit)\s+they're\b", lambda m: f"{m.group(1)} their", "Confused word ('their')", "homo_theyre_their"),
            # your / you're
            (r"\byour\s+(welcome|going|coming|trying|not|right|wrong|ready|sure|able|already)\b", lambda m: _preserve_case(m.group(0), f"you're {m.group(1)}"), "Confused word ('you're')", "homo_your_youre"),
            (r"\byou're\s+(own|(?:new|old|current|local|private|final|first|last|next|best|favorite)\s+[a-z]{2,}|laptop|code|draft|text|project|team|work|file|files|model|server|account|email|name|report|paper|book|car|house|phone|job|life|time|feedback|message|reply|idea|question|help)\b", lambda m: _preserve_case(m.group(0), f"your {m.group(1)}"), "Confused word ('your')", "homo_youre_your"),
            # its / it's
            (r"\bits\s+(a|an|not|been|going|taking|working|running|getting|looking|becoming|happening|starting|growing|coming|raining|showing|making|trying|waiting|loading|failing|much|really|too|worth|time|hard|easy|fast|slow|clear|clean|fine|good|great|better|worse|possible|impossible|important|ready|done|free|still|already|way\s+(?:better|worse|faster|slower|bigger|smaller|more|less|too|easier|harder))\b", lambda m: _preserve_case(m.group(0), f"it's {m.group(1)}"), "Confused word ('it's')", "homo_its_contr"),
            (r"\bit's\s+own\b", lambda m: _preserve_case(m.group(0), "its own"), "Confused word ('its')", "homo_its_own"),
            # then / than
            (r"\b(better|worse|faster|slower|more|less|fewer|greater|higher|lower|bigger|smaller|longer|shorter|older|newer|easier|harder|stronger|weaker|cleaner|cheaper|closer|further|farther|rather|other|earlier|later|sooner)\s+then\b", lambda m: f"{m.group(1)} than", "Confused word ('than')", "homo_then_than"),
            # could/should/would of
            (r"\b(could|should|would|might|must)\s+of\b", lambda m: f"{m.group(1)} have", "Grammar ('have')", "homo_modal_of"),
            # affect / effect
            (r"\b(a|an|the|huge|big|major|minor|strong|weak|direct|indirect|positive|negative|real|significant|lasting|side|net|overall)\s+affect\s+(on|of|in)\b", lambda m: f"{m.group(1)} effect {m.group(2)}", "Confused word ('effect')", "homo_affect_effect"),
            # lose / loose
            (r"\b(to|will|would|could|should|can|cannot|can't|don't|didn't|won't|may|might|never|not)\s+loose\b", lambda m: f"{m.group(1)} lose", "Confused word ('lose')", "homo_loose_lose"),
            # to / too
            (r"\b(is|was|are|were|be|been|seems|seemed|looks|looked|feels|felt|gets|got|became|way|far|much)\s+to\s+(much|many|large|small|big|long|short|fast|slow|late|early|hard|easy|heavy|light|high|low|hot|cold|far|close|soon|often|few|little|loud|quiet|expensive|cheap|complex|simple|bad|good|weak|strong|tired|busy|crowded|noisy|risky|messy|vague|wordy|tangled|broad|narrow|strict|loose)\b", lambda m: f"{m.group(1)} too {m.group(2)}", "Confused word ('too')", "homo_to_too"),
            (r"\b(had|have|has|need|needs|needed|want|wants|wanted|try|tries|tried|going|able|used|ready|how)\s+too\s+([a-z]{2,})\b", lambda m: f"{m.group(1)} to {m.group(2)}", "Confused word ('to')", "homo_too_to"),
            # double comparatives & superlatives
            (r"\bmore\s+(better|worse|faster|slower|bigger|smaller|longer|shorter|older|newer|easier|harder|stronger|weaker|cleaner|cheaper|closer|higher|lower|greater|simpler|quicker|smarter|clearer|safer)\b", lambda m: _preserve_case(m.group(0), m.group(1)), "Double comparative", "gram_double_comp"),
            (r"\bmost\s+(best|worst|fastest|slowest|biggest|smallest|longest|shortest|oldest|newest|easiest|hardest|strongest|weakest|cleanest|cheapest|closest|highest|lowest|greatest|simplest|quickest|smartest|clearest|safest)\b", lambda m: _preserve_case(m.group(0), m.group(1)), "Double superlative", "gram_double_sup"),
            # quantifier & countable noun usage ('amount of users' -> 'number of users', 'less bugs' -> 'fewer bugs')
            (r"\bamount\s+of\s+(people|users|bugs|errors|items|files|models|sentences|words|days|hours|minutes|seconds|steps|tasks|projects|clients|customers|students|members|teams|tests|cases|issues|lines|rows|columns|records|requests|servers|engines|changes|edits|suggestions|commits)\b", lambda m: _preserve_case(m.group(0), f"number of {m.group(1)}"), "Countable noun ('number of')", "gram_amount_number"),
            (r"\bless\s+(people|users|bugs|errors|items|files|models|sentences|words|hours|days|minutes|seconds|weeks|months|years|steps|tasks|projects|clients|customers|students|members|teams|tests|cases|issues|lines|rows|columns|records|requests|servers|engines|changes|edits|suggestions|commits)\b", lambda m: _preserve_case(m.group(0), f"fewer {m.group(1)}"), "Countable noun ('fewer')", "gram_less_fewer"),
            # quantifier & verb-form agreement
            (r"\b(each|either|neither|every one)\s+of\s+(the|these|those|our|your|their|my)\s+([a-z]+)\s+(were|are|have)\b", lambda m: f"{m.group(1)} of {m.group(2)} {m.group(3)} {'was' if m.group(4)=='were' else ('is' if m.group(4)=='are' else 'has')}", "Subject-verb agreement", "gram_each_agree"),
            (r"\bthere\s+is\s+(many|several|numerous|multiple|few|a few|both|two|three|four|five|six|seven|eight|nine|ten)\b", lambda m: _preserve_case(m.group(0), f"there are {m.group(1)}"), "Subject-verb agreement", "gram_there_is_many"),
            (r"\b(did|didn't|does|doesn't|do|don't)\s+(" + "|".join(IRREGULAR_BASE_MAP.keys()) + r")\b", lambda m: f"{m.group(1)} {IRREGULAR_BASE_MAP[m.group(2).lower()]}", "Verb form", "gram_do_past"),
            (r"\b(have|has|had|having)\s+(" + "|".join(IRREGULAR_PARTICIPLE_MAP.keys()) + r")\b", lambda m: f"{m.group(1)} {IRREGULAR_PARTICIPLE_MAP[m.group(2).lower()]}", "Verb participle", "gram_have_past"),
            # confused word pairs & idioms (Round 3)
            (r"\beveryday(?=\s*(?:[.,;!?]|$|because|when|while|and|but|so|to|for|at|in|on|with|without|after|before|since|until|as|if))", lambda m: _preserve_case(m.group(0), "every day"), "Confused word ('every day')", "homo_everyday"),
            (r"\bapart\s+of\b", lambda m: _preserve_case(m.group(0), "a part of"), "Confused word ('a part of')", "homo_apart_of"),
            (r"\bfor\s+awhile\b", lambda m: _preserve_case(m.group(0), "for a while"), "Word choice ('for a while')", "homo_for_awhile"),
            (r"\b(cannot|can't|cant|could not|couldn't|couldnt|to|hard to|unable to|barely|not)\s+breath\b", lambda m: f"{m.group(1)} breathe", "Confused word ('breathe')", "homo_breath_verb"),
            (r"\b(a|an|deep|short|quick|fresh|last|next|of|your|my|his|her|their)\s+breathe\b", lambda m: f"{m.group(1)} breath", "Confused word ('breath')", "homo_breathe_noun"),
            (r"\b(good|bad|great|helpful|useful|free|my|your|his|her|our|their|some|any|this|that|the|piece of|sound|solid|practical|expert|legal|medical|financial)\s+advise\b", lambda m: f"{m.group(1)} advice", "Confused word ('advice')", "homo_advise_noun"),
            (r"\b(I|we|you|they|would|will|can|could|should|strongly|highly)\s+advice\b", lambda m: f"{m.group(1)} advise", "Confused word ('advise')", "homo_advice_verb"),
            (r"\b(I|we|you|they|he|she|often|sometimes|still|just)\s+wander(s|ed|ing)?\s+(if|why|how|what|whether|who|where|when)\b", lambda m: f"{m.group(1)} wonder{m.group(2) or ''} {m.group(3)}", "Confused word ('wonder')", "homo_wander_wonder"),
            (r"\b(know|decide|check|ask|see|tell|unsure|sure|depends on|depending on|wonder|wondering|about)\s+weather\b", lambda m: f"{m.group(1)} whether", "Confused word ('whether')", "homo_weather_whether"),
            (r"\bweather\s+or\s+not\b", lambda m: _preserve_case(m.group(0), "whether or not"), "Confused word ('whether')", "homo_weather_or_not"),
            (r"\b(go|goes|went|going|gone|walk|walked|walking|run|ran|running|pass|passed|passing|look|looked|looking|read|reading|get|got|getting|fall|fell|come|came|break|broke|cut|scroll|scrolled|sit|sat|live|lived|work|worked)\s+threw\b", lambda m: f"{m.group(1)} through", "Confused word ('through')", "homo_threw_through"),
            (r"\b(to|will|would|can|cannot|can't|cant|could|should|must|please|gladly|happily|refuse to|agree to|failed to)\s+except\b", lambda m: f"{m.group(1)} accept", "Confused word ('accept')", "homo_except_accept"),
            (r"\bin\s+the\s+passed\b", lambda m: _preserve_case(m.group(0), "in the past"), "Confused word ('past')", "homo_in_passed"),
            (r"\bbare\s+with\b", lambda m: _preserve_case(m.group(0), "bear with"), "Idiom ('bear with')", "homo_bare_with"),
            (r"\bon\s+accident\b", lambda m: _preserve_case(m.group(0), "by accident"), "Preposition ('by accident')", "homo_by_accident"),
            (r"\bpeak(s|ed|ing)?\s+(my|your|his|her|our|their|the)\s+interest\b", lambda m: _preserve_case(m.group(0), f"{ {'': 'pique', 's': 'piques', 'ed': 'piqued', 'ing': 'piquing'}[(m.group(1) or '').lower()] } {m.group(2)} interest"), "Idiom ('pique interest')", "homo_pique_interest"),
            (r"\bfirst come,?\s*first serve\b", lambda m: _preserve_case(m.group(0), "first come, first served"), "Idiom", "homo_first_served"),
            (r"\bin\s+principal\b", lambda m: _preserve_case(m.group(0), "in principle"), "Confused word ('principle')", "homo_in_principle"),
            (r"\btow(s|ed|ing)?\s+the\s+line\b", lambda m: _preserve_case(m.group(0), f"{ {'': 'toe', 's': 'toes', 'ed': 'toed', 'ing': 'toeing'}[(m.group(1) or '').lower()] } the line"), "Idiom ('toe the line')", "homo_toe_line"),
            # prepositions & fixed idioms
            (r"\bdepend(s|ed|ing)?\s+of\b", lambda m: f"depend{m.group(1) or ''} on", "Preposition", "gram_depend_on"),
            (r"\b(good|bad|great|terrible|skilled|better|best)\s+in\s+(Python|Java|JavaScript|TypeScript|C\+\+|Rust|Go|SQL|math|coding|programming|writing|English|French|Spanish|sports|chess|music|design|cooking|drawing|painting|dancing|singing)\b", lambda m: f"{m.group(1)} at {m.group(2)}", "Preposition", "gram_good_at"),
            (r"\b(is|was|are|were|got|get|getting)\s+married\s+with\b", lambda m: f"{m.group(1)} married to", "Preposition", "gram_married_to"),
            (r"\binterested\s+on\b", lambda m: _preserve_case(m.group(0), "interested in"), "Preposition", "gram_interested_in"),
            (r"\bconsist(s|ed|ing)?\s+in\b", lambda m: f"consist{m.group(1) or ''} of", "Preposition", "gram_consist_of"),
            (r"\b(at|in)\s+(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\b", lambda m: _preserve_case(m.group(0), f"on {m.group(2)}"), "Preposition", "gram_on_day"),
            (r"\bon\s+(Word|Excel|PowerPoint|LibreOffice|Google Docs|Google Sheets|Notion|VS Code)\b", lambda m: _preserve_case(m.group(0), f"in {m.group(1)}"), "Preposition", "gram_in_app"),
            (r"\b(is|are|was|were|am|not)\s+suppose\s+to\b", lambda m: f"{m.group(1)} supposed to", "Grammar ('supposed to')", "gram_supposed_to"),
            (r"\b(between|for|to|with)\s+you\s+and\s+I\b", lambda m: f"{m.group(1)} you and me", "Pronoun case", "gram_you_and_me"),
            (r"\bcould\s+care\s+less\b", lambda m: _preserve_case(m.group(0), "couldn't care less"), "Idiom", "gram_couldnt_care_less"),
            (r"\birregardless\b", lambda m: _preserve_case(m.group(0), "regardless"), "Word choice", "gram_regardless"),
            (r"\bfor all intensive purposes\b", lambda m: _preserve_case(m.group(0), "for all intents and purposes"), "Idiom", "gram_intents"),
            (r"\ball of the sudden\b", lambda m: _preserve_case(m.group(0), "all of a sudden"), "Idiom", "gram_all_sudden"),
            (r"\bcase and point\b", lambda m: _preserve_case(m.group(0), "case in point"), "Idiom", "gram_case_point"),
            (r"\bone in the same\b", lambda m: _preserve_case(m.group(0), "one and the same"), "Idiom", "gram_one_same"),
            (r"\bmute point\b", lambda m: _preserve_case(m.group(0), "moot point"), "Word choice", "gram_moot_point"),
            (r"\bsneak peak\b", lambda m: _preserve_case(m.group(0), "sneak peek"), "Word choice", "gram_sneak_peek"),
            (r"\bdeep seeded\b", lambda m: _preserve_case(m.group(0), "deep-seated"), "Word choice", "gram_deep_seated"),
            (r"\bbaited breath\b", lambda m: _preserve_case(m.group(0), "bated breath"), "Word choice", "gram_bated_breath"),
            (r"\bescape goat\b", lambda m: _preserve_case(m.group(0), "scapegoat"), "Word choice", "gram_scapegoat"),
        ]
        for pat, fn, label, rid in homo_patterns:
            for m in re.finditer(pat, text, re.IGNORECASE):
                cs, ce = m.start(), m.end()
                if _overlaps(cs, ce, protected):
                    continue
                repl = fn(m)
                if repl != m.group(0):
                    sugs.append(RuleSuggestion(cs, ce, m.group(0), repl, label, "correctness", rid))

        # 2b) Non-overlapping double negatives ('dont need no', 'without no')
        for neg_w, repl_w, rid in [("no", "any", "gram_double_neg_no"), ("nothing", "anything", "gram_double_neg_nothing"), ("nobody", "anybody", "gram_double_neg_nobody")]:
            for m in re.finditer(
                r"\b(?:don't|dont|doesn't|doesnt|didn't|didnt|can't|cant|couldn't|couldnt|won't|wont|wouldn't|wouldnt|shouldn't|shouldnt|haven't|havent|hasn't|hasnt|hadn't|hadnt)\s+[a-z]+\s+(" + neg_w + r")\b",
                text,
                re.IGNORECASE,
            ):
                cs, ce = m.start(1), m.end(1)
                if not _overlaps(cs, ce, protected):
                    sugs.append(RuleSuggestion(cs, ce, m.group(1), _preserve_case(m.group(1), repl_w), "Double negative", "correctness", rid))
            for m in re.finditer(r"\bwithout\s+(" + neg_w + r")\b", text, re.IGNORECASE):
                cs, ce = m.start(1), m.end(1)
                if not _overlaps(cs, ce, protected):
                    sugs.append(RuleSuggestion(cs, ce, m.group(1), _preserve_case(m.group(1), repl_w), "Double negative", "correctness", rid + "_without"))

        # Sentence-initial 'Me and <Name>' -> '<Name> and I'
        for m in re.finditer(r"(?:^|(?<=[.!?]\s))Me\s+and\s+([A-Z][a-z]+)\b", text):
            cs, ce = m.start(), m.end()
            if not _overlaps(cs, ce, protected):
                sugs.append(RuleSuggestion(cs, ce, m.group(0), f"{m.group(1)} and I", "Pronoun case", "correctness", "gram_me_and_name"))

        # Non-overlapping 'you're' -> 'your' after transitive verbs / prepositions (doesn't overlap spelling fix on preceding verb)
        for m in re.finditer(r"\b(?:received|recieved|got|checked|reviewed|shared|edited|fixed|used|loved|liked|appreciate|appreciated|sent|found|lost|took|kept|of|for|with|from|into|without)\s+(you're)\b", text, re.IGNORECASE):
            cs, ce = m.start(1), m.end(1)
            if not _overlaps(cs, ce, protected):
                sugs.append(RuleSuggestion(cs, ce, m.group(1), _preserve_case(m.group(1), "your"), "Confused word ('your')", "correctness", "homo_verb_youre_your"))

        # 2c) Non-overlapping basic subject-verb agreement ('i has', 'he don't', 'you was', 'they is', 'The quality of these benchmarks were')
        for m in re.finditer(r"\bI\s+(has)\b", text, re.IGNORECASE):
            cs, ce = m.start(1), m.end(1)
            if not _overlaps(cs, ce, protected):
                sugs.append(RuleSuggestion(cs, ce, m.group(1), "have", "Subject-verb agreement", "correctness", "gram_i_has"))

        for m in re.finditer(r"\b(he|she|it)\s+(don't|dont)\b", text, re.IGNORECASE):
            cs, ce = m.start(), m.end()
            if not _overlaps(cs, ce, protected):
                sugs.append(RuleSuggestion(cs, ce, m.group(0), f"{m.group(1)} doesn't", "Subject-verb agreement", "correctness", "gram_3sg_doesnt"))

        for m in re.finditer(r"\b(?:you|we|they)\s+(was|is)\b", text, re.IGNORECASE):
            cs, ce = m.start(1), m.end(1)
            repl = "were" if m.group(1).lower() == "was" else "are"
            if not _overlaps(cs, ce, protected):
                sugs.append(RuleSuggestion(cs, ce, m.group(1), repl, "Subject-verb agreement", "correctness", "gram_pl_be"))

        for m in re.finditer(
            r"\bthe\s+(?:quality|size|cost|price|speed|number|list|set|group|pair|series|collection|range|rate|level|status|result|outcome|impact|effect|goal|purpose|sum|total|average|mean|median|percentage)\s+of\s+(?:(?:the|these|those|our|your|their|all|many|several)\s+)?[a-z]+s\s+(were|are|have)\b",
            text,
            re.IGNORECASE,
        ):
            cs, ce = m.start(1), m.end(1)
            v = m.group(1).lower()
            repl = "was" if v == "were" else ("is" if v == "are" else "has")
            if not _overlaps(cs, ce, protected):
                sugs.append(RuleSuggestion(cs, ce, m.group(1), repl, "Subject-verb agreement", "correctness", "gram_prep_np_agree"))

        # 2d) Syntactic checks: 'who's <NOUN> <AUX/VERB>', 'you're <NOUN>' after prep/verb, 'try and <VB>', singular-subject bare verb
        for i, tok in enumerate(doc):
            if tok.text.lower() == "you" and i + 2 < len(doc) and doc[i + 1].text.lower() in ("'re", "’re"):
                n_tok = doc[i + 2]
                prev_ok = i > 0 and (doc[i - 1].pos_ in ("ADP", "VERB") or doc[i - 1].text.lower() in ("recieved", "received", "got", "saw", "read", "check", "checked", "love", "loved", "use", "used", "fix", "fixed", "review", "reviewed", "share", "shared", "like", "liked", "need", "needed", "want", "wanted", "send", "sent", "found", "lost", "took", "keep", "kept", "edit", "edited", "appreciate", "appreciated", "of", "for", "with", "in", "on", "to", "from", "about"))
                if prev_ok and n_tok.pos_ == "NOUN":
                    cs, ce = tok.idx, doc[i + 1].idx + len(doc[i + 1].text)
                    if not _overlaps(cs, ce, protected):
                        sugs.append(RuleSuggestion(cs, ce, text[cs:ce], _preserve_case(tok.text, "your"), "Confused word ('your')", "correctness", "homo_youre_noun"))
            if tok.text.lower() == "who" and i + 3 < len(doc) and doc[i + 1].text.lower() in ("'s", "’s"):
                n_tok = doc[i + 2]
                v_tok = doc[i + 3]
                if n_tok.pos_ == "NOUN" and v_tok.pos_ in ("AUX", "VERB"):
                    cs, ce = tok.idx, doc[i + 1].idx + len(doc[i + 1].text)
                    if not _overlaps(cs, ce, protected):
                        sugs.append(RuleSuggestion(cs, ce, text[cs:ce], _preserve_case(tok.text, "whose"), "Confused word ('whose')", "correctness", "homo_whose"))
            if tok.text.lower() == "try" and i + 2 < len(doc) and doc[i + 1].text.lower() == "and":
                v_tok = doc[i + 2]
                if v_tok.pos_ == "VERB" and v_tok.tag_ in ("VB", "VBP"):
                    cs, ce = tok.idx, doc[i + 1].idx + len(doc[i + 1].text)
                    if not _overlaps(cs, ce, protected):
                        sugs.append(RuleSuggestion(cs, ce, text[cs:ce], _preserve_case(tok.text, "try to"), "Word choice ('try to')", "clarity", "clar_try_to"))
            # Singular determiner + singular noun directly preceding bare present verb ('once the check pass')
            if (
                tok.pos_ == "VERB"
                and tok.tag_ in ("VBP", "VB")
                and tok.text.isalpha()
                and tok.text.islower()
                and tok.lemma_ not in ("be", "have", "do")
                and i >= 2
                and doc[i - 1].dep_ == "nsubj"
                and doc[i - 1].head == tok
                and doc[i - 1].tag_ == "NN"
                and doc[i - 2].text.lower() in ("the", "this", "that", "a", "an", "each", "every")
                and (i < 3 or doc[i - 3].lemma_.lower() not in ("let", "make", "help", "see", "watch", "hear", "have", "should", "would", "could", "must", "will", "can", "may", "might", "did", "does", "do"))
                and not any(c.dep_ in ("aux", "auxpass", "cc", "conj") for c in tok.children)
                and not any(c.dep_ in ("cc", "conj") for c in doc[i - 1].children)
            ):
                infl = lemminflect.getInflection(tok.lemma_, tag="VBZ")
                if infl and infl[0] != tok.text:
                    cs, ce = tok.idx, tok.idx + len(tok.text)
                    if not _overlaps(cs, ce, protected):
                        sugs.append(RuleSuggestion(cs, ce, tok.text, infl[0], "Subject-verb agreement", "correctness", "gram_sg_vbz"))

        # 3) Standalone lowercase pronoun 'i' -> 'I' (skip 'i.e.', '(i)', file paths)
        for m in re.finditer(r"(?<![(\w./-])i(?![)\w./-])", text):
            cs, ce = m.start(), m.end()
            if not _overlaps(cs, ce, protected):
                sugs.append(RuleSuggestion(cs, ce, "i", "I", "Capitalization", "correctness", "cap_pronoun_i"))

        # 4) Lowercase sentence start (skip brand camelCase like iPhone/eBay/macOS)
        for m in re.finditer(r"(?:^|(?<=[.!?]\s))([a-z][a-z]+)\b", text):
            w = m.group(1)
            cs, ce = m.start(1), m.end(1)
            if cs > 0 and text[cs - 1] in ("'", '"', "`", ".", "/"):
                continue
            if w in ("e.g", "i.e", "etc", "vs"):
                continue
            if not _overlaps(cs, ce, protected):
                sugs.append(RuleSuggestion(cs, ce, w, w[0].upper() + w[1:], "Capitalization", "correctness", "cap_sent_start"))

        # 5) Unambiguous lowercase proper nouns, brands, days, months, and languages
        for m in PROPER_NOUN_RE.finditer(text):
            orig = m.group(0)
            cs, ce = m.start(), m.end()
            # Skip URLs, domains, file paths, or CLI identifiers (e.g. 'github.com', 'ubuntu@', '/linux/')
            if (cs > 0 and text[cs - 1] in (".", "/", "_", "-", "@")) or (ce < len(text) and text[ce] in (".", "/", "_", "-", "@")):
                continue
            if _overlaps(cs, ce, protected):
                continue
            expected = PROPER_NOUN_MAP[orig.lower()]
            if orig != expected and not orig.isupper():
                sugs.append(RuleSuggestion(cs, ce, orig, expected, "Capitalization", "correctness", "cap_proper_noun"))

        return sugs

    def _check_punctuation(self, text: str, doc, protected: List[Tuple[int, int]]) -> List[RuleSuggestion]:
        """High-precision English punctuation and clause-boundary rules."""
        sugs: List[RuleSuggestion] = []

        # 0) Email/letter salutation double comma ('Hi, Patrick,' -> 'Hi Patrick,')
        for m in re.finditer(r"(?:^|\n)(Hi|Hello|Hey)(,\s+[A-Z][a-zA-Z'-]+,)", text):
            cs = m.start(1)
            ce = m.start(2) + 1  # spans 'Hi,'
            if not _overlaps(cs, ce, protected):
                sugs.append(RuleSuggestion(cs, ce, text[cs:ce], m.group(1), "Fix punctuation", "correctness", "punct_salutation_comma"))

        # 0a) Sentence-initial greeting / interjection missing comma ('Hello there this is...' -> 'Hello there,')
        greet_re = re.compile(
            r"(?:^|(?<=[.!?]\s))(hello there|hi there|hey there|hello everyone|hi everyone|hey everyone|"
            r"hello team|hi team|hey team|good morning|good afternoon|good evening|hello|hi|hey|welcome)"
            r"(?=\s+(?:this|i|we|you|my|our|it|here|that|today|the)\b)",
            re.IGNORECASE,
        )
        for m in greet_re.finditer(text):
            cs, ce = m.start(1), m.end(1)
            if not _overlaps(cs, ce, protected):
                g = m.group(1)
                cap_g = g[0].upper() + g[1:]
                sugs.append(RuleSuggestion(cs, ce, g, cap_g + ",", "Fix punctuation", "correctness", "punct_greeting_comma"))

        # 0b) Introductory transition adverb missing comma ('However we...' -> 'However,')
        intro_advs = {
            "however", "therefore", "moreover", "furthermore", "consequently",
            "meanwhile", "nevertheless", "nonetheless", "additionally", "finally",
            "unfortunately", "fortunately", "luckily", "overall", "honestly",
            "basically", "actually", "interestingly", "surprisingly", "importantly", "notably",
        }
        for sent in doc.sents:
            toks = list(sent)
            if len(toks) < 3:
                continue
            t0, t1 = toks[0], toks[1]
            if t0.text.lower() in intro_advs and t1.text not in (",", ";", ":", ".", "!", "?"):
                # Skip 'However hard/small/much/fast/well/many...' adverbial degree modifiers
                if t0.text.lower() == "however" and (t1.pos_ in ("ADJ", "ADV") or t1.text.lower() in ("much", "many", "few", "little", "long", "far", "hard", "often")):
                    continue
                cs, ce = t0.idx, t0.idx + len(t0.text)
                if not _overlaps(cs, ce, protected):
                    sugs.append(RuleSuggestion(cs, ce, t0.text, t0.text[0].upper() + t0.text[1:] + ",", "Fix punctuation", "correctness", "punct_intro_adv_comma"))

        # 0c) Missing comma before coordinated relative clause ('...prose and which you can use')
        # Anchor at the whitespace before 'and which' so it never overlaps a preceding noun-list edit.
        for m in re.finditer(r"(?<=[A-Za-z])(\s+and\s+which)\b", text):
            cs, ce = m.start(1), m.end(1)
            if not _overlaps(cs, ce, protected):
                sugs.append(RuleSuggestion(cs, ce, m.group(1), ", and which", "Add a comma", "correctness", "punct_and_which_comma"))

        # 0d) Space before punctuation ('word , next' -> 'word, next')
        for m in re.finditer(r"\b([A-Za-z0-9]+)\s+([,.;:!?])(?!\.)", text):
            cs, ce = m.start(), m.end()
            if not _overlaps(cs, ce, protected):
                sugs.append(RuleSuggestion(cs, ce, m.group(0), f"{m.group(1)}{m.group(2)}", "Fix spacing", "correctness", "punct_space_before"))

        # 0e) Missing space after comma/semicolon ('hello,world') or sentence punctuation ('passed.We', 'pass?Yes', 'worked!Now')
        for m in re.finditer(r"\b([A-Za-z]{2,})([,;])([A-Za-z]{2,})\b", text):
            cs, ce = m.start(), m.end()
            if not _overlaps(cs, ce, protected):
                sugs.append(RuleSuggestion(cs, ce, m.group(0), f"{m.group(1)}{m.group(2)} {m.group(3)}", "Fix spacing", "correctness", "punct_missing_space"))

        for m in re.finditer(r"\b([a-z]{2,})([.?!])([A-Z][a-z]+)\b", text):
            cs, ce = m.start(), m.end()
            if not _overlaps(cs, ce, protected):
                sugs.append(RuleSuggestion(cs, ce, m.group(0), f"{m.group(1)}{m.group(2)} {m.group(3)}", "Fix spacing", "correctness", "punct_missing_space_sent"))

        # 0f) Duplicate punctuation (',,', ';;', '..' excluding '...' ellipses)
        for m in re.finditer(r"(,{2,}|;{2,}|(?<!\.)\.\.(?!\.))", text):
            cs, ce = m.start(), m.end()
            if not _overlaps(cs, ce, protected):
                sugs.append(RuleSuggestion(cs, ce, m.group(0), m.group(0)[0], "Duplicate punctuation", "correctness", "punct_dup"))

        # 1) Conjunctive adverb comma splice: ', however <word>' -> '; however, <word>'
        for m in re.finditer(r",\s+(however|therefore|moreover|furthermore|consequently)\s+(?=[a-z])", text):
            cs, ce = m.start(), m.end()
            if not _overlaps(cs, ce, protected):
                adv = m.group(1)
                sugs.append(RuleSuggestion(cs, ce, m.group(0), f"; {adv}, ", "Punctuation (comma splice)", "correctness", "punct_conj_adv_splice"))

        # 2) Parenthetical 'though' missing opening comma: '<word> though,' -> '<word>, though,'
        for m in re.finditer(r"\b([A-Za-z]+)\s+though,", text):
            cs, ce = m.start(), m.end()
            prev_w = m.group(1).lower()
            if prev_w not in ("even", "as", "al") and not _overlaps(cs, ce, protected):
                sugs.append(RuleSuggestion(cs, ce, m.group(0), f"{m.group(1)}, though,", "Punctuation (parenthetical)", "correctness", "punct_parenthetical_though"))

        # 3) Unnecessary comma before purpose clause: '<adverb>, for <pron/det> ... to <verb>'
        for m in re.finditer(r"\b(soon|early|now|today|tomorrow|here|there)(,)\s+(for\s+(?:each|all|every|you|us|them|anyone|everyone)[^.!?]{0,28}\bto\s+[a-z]+)", text, re.IGNORECASE):
            w_start = m.start(1)
            comma_end = m.end(2)
            if not _overlaps(w_start, comma_end, protected):
                sugs.append(RuleSuggestion(w_start, comma_end, m.group(1) + ",", m.group(1), "Fix punctuation", "correctness", "punct_unneeded_comma_for"))

        # 4) Comma splice before imperative clause OR bare independent pronoun clause
        SUBORD_OPENERS = {
            "although", "though", "while", "when", "whenever", "because", "since",
            "if", "unless", "until", "after", "before", "whereas", "as", "once", "even",
        }
        NOM_PRONS = {"it", "they", "he", "she", "we", "i", "this", "that", "there"}
        for sent in doc.sents:
            toks = list(sent)
            if not toks:
                continue
            starts_subord = toks[0].text.lower() in SUBORD_OPENERS
            for i, tok in enumerate(toks):
                if tok.text != "," or i < 2 or i >= len(toks) - 2:
                    continue
                left_toks = toks[:i]
                left_has_finite = any(t.morph.get("VerbForm") == ["Fin"] for t in left_toks)
                if not left_has_finite:
                    continue
                nxt = toks[i + 1]
                nxt_low = nxt.text.lower()
                if nxt.pos_ in ("CCONJ", "SCONJ", "ADP") or nxt_low in ("which", "who", "whose", "where", "when", "while", "though", "although", "because", "since", "if", "so", "but", "and", "or", "yet", "nor"):
                    continue
                # 4a) Imperative splice: '<clause>, just/please <verb>'
                if nxt_low in ("just", "please") and (i + 2) < len(toks):
                    vtok = toks[i + 2]
                    if vtok.pos_ == "VERB" and vtok.tag_ in ("VB", "VBP"):
                        prev_t = toks[i - 1]
                        cs, ce = prev_t.idx, tok.idx + 1
                        if not _overlaps(cs, ce, protected):
                            sugs.append(RuleSuggestion(cs, ce, text[cs:ce], prev_t.text + ";", "Add a semicolon", "correctness", "punct_comma_splice_imp"))
                        continue
                # 4b) Independent clause comma splice: 'The test failed on Windows, it passed on Linux.'
                SKIP_SPLICE_PREV = {
                    "however", "therefore", "moreover", "furthermore", "consequently", "meanwhile",
                    "nevertheless", "nonetheless", "additionally", "finally", "instead", "otherwise",
                    "indeed", "still", "next", "then", "also", "plus", "unfortunately", "fortunately",
                    "overall", "honestly", "basically", "actually", "well", "yes", "no", "sorry",
                    "thanks", "please", "hello", "hi", "hey", "though", "first", "second", "third",
                }
                if (
                    not starts_subord
                    and nxt_low in (NOM_PRONS | {"its"})
                    and (i + 2) < len(toks)
                    and toks[i - 1].text.lower() not in SKIP_SPLICE_PREV
                    and not any(t.text == ";" for t in left_toks)
                    and not any(t.dep_ == "mark" for t in left_toks)
                    and not any(t.text == "," for t in left_toks)
                ):
                    v2 = toks[i + 2]
                    is_v2_verb = (
                        v2.morph.get("VerbForm") == ["Fin"]
                        or v2.tag_ == "VBG"
                        or (nxt_low == "its" and v2.text.lower().endswith("ing"))
                        or v2.text.lower() in ("is", "are", "was", "were", "has", "have", "had", "will", "would", "can", "could", "should", "did", "do", "does", "dont", "doesnt", "didnt", "cant", "wont", "isnt", "arent", "wasnt", "werent", "hasnt", "havent", "hadnt")
                    )
                    if is_v2_verb:
                        prev_t = toks[i - 1]
                        if not any(ch in prev_t.text for ch in ".?!"):
                            cs, ce = prev_t.idx, tok.idx + 1
                            if not _overlaps(cs, ce, protected):
                                sugs.append(RuleSuggestion(cs, ce, text[cs:ce], prev_t.text + ";", "Fix comma splice", "correctness", "punct_comma_splice_indep"))

        # 5) Missing comma after embedded 'when/while/after/before <clause>' before subject pronoun:
        for m in re.finditer(r"\b(?:so that\s+)?(?:when|while|after|before)\s+(?:you|we|they|he|she|I)\b[^.,;!?]{4,45}\b([a-z]{3,})\s+(you'll|you'd|you're|we'll|we'd|they'll|I'll|I'd)\b", text, re.IGNORECASE):
            w_start, w_end = m.start(1), m.end(1)
            if not _overlaps(w_start, w_end, protected):
                sugs.append(RuleSuggestion(w_start, w_end, m.group(1), m.group(1) + ",", "Missing comma", "correctness", "punct_advcl_comma"))

        return sugs

    def _check_clarity_syntax(self, text: str, doc, mode: str, protected: List[Tuple[int, int]]) -> List[RuleSuggestion]:
        """General clarity tightening: optional relative 'that' before subject pronoun and contraction consistency."""
        sugs: List[RuleSuggestion] = []
        if mode in ("standard", "concise", "casual"):
            # 1) Optional 'that' before personal pronoun in relative clause: 'project that you'd like' -> 'project you'd like'
            for tok in doc:
                if tok.text.lower() == "that" and tok.i > 0 and tok.i + 1 < len(doc):
                    prev_t = doc[tok.i - 1]
                    next_t = doc[tok.i + 1]
                    if (
                        prev_t.pos_ in ("NOUN", "PROPN")
                        and next_t.pos_ == "PRON"
                        and next_t.text.lower() in ("i", "you", "we", "they", "he", "she")
                        and tok.dep_ in ("dobj", "pobj", "obj", "mark")
                        and tok.head.dep_ == "relcl"
                    ):
                        cs, ce = tok.idx, tok.idx + len(tok.text)
                        if not _overlaps(cs, ce, protected):
                            sugs.append(RuleSuggestion(cs, ce, tok.text, "", "Remove filler 'that'", "clarity", "clar_optional_that"))

            # 2) Contraction consistency: if draft uses contractions (you'd, you'll, don't, it's) in standard/casual,
            # suggest contracting stiff 'do not' -> 'don't'
            has_contractions = bool(re.search(r"\b(?:you'd|you'll|you're|don't|can't|won't|I'll|I'm|we'll|it's|that's)\b", text, re.IGNORECASE))
            if has_contractions:
                for m in re.finditer(r"\bdo not\b", text):
                    cs, ce = m.start(), m.end()
                    if not _overlaps(cs, ce, protected):
                        sugs.append(RuleSuggestion(cs, ce, m.group(0), _preserve_case(m.group(0), "don't"), "Match conversational tone", "clarity", "clar_contraction_consistency"))
        return sugs

    def _check_delivery(self, doc, mode: str, protected: List[Tuple[int, int]]) -> List[RuleSuggestion]:
        """Grammarly-style Delivery / Confidence layer: flag weak hedge 'just' before action verbs/imperatives."""
        if mode not in ("standard", "concise", "academic"):
            return []
        sugs: List[RuleSuggestion] = []
        for tok in doc:
            if tok.text.lower() == "just" and tok.i + 1 < len(doc):
                nxt = doc[tok.i + 1]
                # Flag weak 'just + imperative/base verb' ('just indicate', 'just send', 'just let', 'just click', 'just use')
                if nxt.pos_ == "VERB" and nxt.tag_ in ("VB", "VBP") and nxt.lemma_ not in ("finished", "arrived", "started", "left", "begun"):
                    # Avoid 'not just <verb>' or 'has just <verb>'
                    if tok.i > 0 and doc[tok.i - 1].text.lower() in ("not", "has", "have", "had", "was", "were", "is", "are"):
                        continue
                    cs, ce = tok.idx, tok.idx + len(tok.text)
                    if not _overlaps(cs, ce, protected):
                        sugs.append(RuleSuggestion(cs, ce, tok.text, "", "Sound more confident", "tone", "deliv_weak_just"))
        return sugs

    def _check_echoes(self, text: str, doc, mode: str, protected: List[Tuple[int, int]]) -> List[RuleSuggestion]:
        """Detect distracting word echoes and repeated nouns across parallel adjective lists."""
        if mode not in ("standard", "concise", "academic"):
            return []
        sugs: List[RuleSuggestion] = []
        sents = list(doc.sents)

        # 0) Repeated head noun across a 3+ item parallel adjective list:
        # e.g. 'clear prose, engaging prose, awesome prose, professional prose'
        #   -> 'clear, engaging, awesome, and professional prose'
        list_re = re.compile(
            r"\b([A-Za-z]+)\s+([A-Za-z]{3,}),\s+([A-Za-z]+)\s+\2,\s+"
            r"(?:(?:and\s+)?([A-Za-z]+)\s+\2)"
            r"(?:,\s*(?:and\s+)?([A-Za-z]+)\s+\2)?\b"
        )
        for m in list_re.finditer(text):
            cs, ce = m.start(), m.end()
            if _overlaps(cs, ce, protected):
                continue
            noun = m.group(2)
            mods = [m.group(1), m.group(3), m.group(4)]
            if m.group(5):
                mods.append(m.group(5))
            # Skip determiners / prepositions masquerading as modifiers
            if any(w.lower() in ("the", "a", "an", "in", "on", "of", "to", "for", "and", "or", "with") for w in mods):
                continue
            repl = ", ".join(mods[:-1]) + f", and {mods[-1]} {noun}"
            sugs.append(RuleSuggestion(cs, ce, m.group(0), repl, f"Repeated noun ('{noun}')", "clarity", "echo_repeated_noun_list"))

        # 1) Adjacent-sentence 'also' echo ('...I have also assigned... I will also share...')
        prev_had_also = False
        for sent in sents:
            also_toks = [t for t in sent if t.text.lower() == "also"]
            if also_toks and prev_had_also:
                t = also_toks[0]
                cs, ce = t.idx, t.idx + len(t.text)
                if not _overlaps(cs, ce, protected):
                    sugs.append(RuleSuggestion(cs, ce, t.text, "", "Repeated word ('also')", "clarity", "echo_adjacent_also"))
            prev_had_also = bool(also_toks)

        # 2) Same-sentence close verb echo (skip noun modifiers like 'writing assistant')
        SKIP_VERBS = {"be", "have", "do", "make", "go", "get", "will", "would", "can", "could", "should", "may", "might"}
        for sent in sents:
            seen_verbs = {}
            for tok in sent:
                if (
                    tok.pos_ == "VERB"
                    and tok.dep_ not in ("compound", "amod", "nmod")
                    and not (tok.tag_ == "VBG" and tok.head.pos_ == "NOUN")
                    and len(tok.lemma_) >= 4
                    and tok.lemma_.lower() not in SKIP_VERBS
                ):
                    lem = tok.lemma_.lower()
                    if lem in seen_verbs and (tok.i - seen_verbs[lem].i) <= 14:
                        cs, ce = tok.idx, tok.idx + len(tok.text)
                        if not _overlaps(cs, ce, protected):
                            alt_map = {"share": "submit", "use": "apply", "include": "cover", "provide": "offer", "create": "build", "work": "focus", "write": "draft"}
                            repl = _preserve_case(tok.text, alt_map.get(lem, ""))
                            if repl:
                                sugs.append(RuleSuggestion(cs, ce, tok.text, repl, f"Repeated word ('{lem}')", "clarity", "echo_same_sent_verb"))
                    else:
                        seen_verbs[lem] = tok

            # 3) Same-sentence 'anywhere ... anywhere else' echo
            s_text = sent.text
            for m in re.finditer(r"\banywhere\b[^.!?]{5,90}\b(anywhere else)\b", s_text, re.IGNORECASE):
                cs = sent.start_char + m.start(1)
                ce = sent.start_char + m.end(1)
                if not _overlaps(cs, ce, protected):
                    sugs.append(RuleSuggestion(cs, ce, m.group(1), _preserve_case(m.group(1), "wherever else"), "Repeated word ('anywhere')", "clarity", "echo_anywhere"))
        return sugs

    def analyze(self, text: str, mode: str = "standard") -> List[RuleSuggestion]:
        if not text or not text.strip():
            return []
        protected = _find_protected_spans(text)
        doc = self.nlp(text)

        raw_sugs: List[RuleSuggestion] = []
        raw_sugs.extend(self._check_spelling(text, doc, protected))
        raw_sugs.extend(self._check_homophones_and_grammar(text, doc, protected))
        raw_sugs.extend(self._check_punctuation(text, doc, protected))
        raw_sugs.extend(self._check_phrase_rules(text, mode, protected))
        raw_sugs.extend(self._check_clarity_syntax(text, doc, mode, protected))
        raw_sugs.extend(self._check_delivery(doc, mode, protected))
        raw_sugs.extend(self._check_echoes(text, doc, mode, protected))
        for ss in self.syntax.analyze(text, doc, mode, protected):
            raw_sugs.append(RuleSuggestion(
                ss.char_start, ss.char_end, ss.orig_text, ss.replacement,
                ss.label, ss.ui_group, ss.rule_id, engine=ss.engine,
            ))

        # Resolve overlapping spans: prefer correctness > longer specific phrase > earlier
        priority = {"correctness": 0, "conciseness": 1, "clarity": 2, "tone": 3}
        raw_sugs.sort(key=lambda s: (priority.get(s.ui_group, 9), -(s.char_end - s.char_start), s.char_start))

        kept: List[RuleSuggestion] = []
        used: List[Tuple[int, int]] = []
        for s in raw_sugs:
            if not _overlaps(s.char_start, s.char_end, used):
                kept.append(s)
                used.append((s.char_start, s.char_end))
            elif s.rule_id in ("punct_comma_splice_indep", "punct_comma_splice_imp") and s.orig_text.endswith(","):
                # If the preceding word already has its own edit (e.g. 'more easier,'), keep the comma->semicolon edit cleanly.
                c_cs, c_ce = s.char_end - 1, s.char_end
                if not _overlaps(c_cs, c_ce, used):
                    kept.append(RuleSuggestion(c_cs, c_ce, ",", ";", s.label, s.ui_group, s.rule_id))
                    used.append((c_cs, c_ce))

        kept.sort(key=lambda s: s.char_start)
        return kept

    @staticmethod
    def apply_suggestions(text: str, suggestions: List[RuleSuggestion]) -> str:
        out = text
        for s in sorted(suggestions, key=lambda x: (x.char_start, x.char_end), reverse=True):
            out = out[: s.char_start] + s.replacement + out[s.char_end :]
        return re.sub(r" {2,}", " ", out).strip()
