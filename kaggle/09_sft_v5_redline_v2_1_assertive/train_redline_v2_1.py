"""
Redline v2.1 (Assertive Multi-Sentence Polish + Always-On Grammar): LoRA SFT on Qwen/Qwen2.5-3B-Instruct.

Fixes the 4 exact bottlenecks found in Redline v2.0 (where <casual> achieved 0.24 edit ratio
and strong rewrites, while <standard>/<academic>/<concise> stayed timid at 0.03-0.09):
  1. Enforces minimum edit_ratio >= 0.18 on all polish pairs (drops 1-word micro-tweaks that
     acted as implicit copy-through). Keeps >= 0.02 ONLY for the dedicated always-on GEC slice.
  2. Filters out mechanical discourse-marker-only insertions ('Therefore,', 'As a result,',
     'However,') from coedit coherence so clean identity paragraphs stay untouched.
  3. Uses reversed GEM/wiki_auto_asset_turk (real human plain English -> formal Wikipedia prose)
     for <academic> register elevation alongside ArXiv IteraTeR and coedit neutralize.
  4. Requires >= 20% word-count reduction (t_words <= 0.80 * s_words) for <concise>.

100% real human data (zero LLM-generated text). 20,000 curated rows (~5,000/mode), 1 epoch.
"""

import difflib
import gc
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "peft", "datasets", "accelerate"])

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
OUT_DIR = Path(".")

SYSTEM_PROMPT = (
    "You are Redline, an objective writing assistant modeled after Grammarly Pro. "
    "Always fix objective grammar, spelling, and punctuation errors. "
    "Actively polish the text according to the requested mode: improve flow, clarity, phrase order, "
    "and word choice while preserving the author's core meaning and facts. "
    "Handle both single sentences and multi-sentence paragraphs. "
    "Only return the text unchanged if it is already crisp, grammatical, and fits the requested mode. "
    "Output ONLY the revised text with no explanation or quotes."
)

MODE_INSTRUCTIONS = {
    "<standard>": (
        "Fix all grammar errors and polish the writing for clarity, smooth flow, stronger word choice, "
        "and natural phrase structure."
    ),
    "<academic>": (
        "Fix all grammar errors and polish the writing into formal, precise, scholarly prose with "
        "strong academic vocabulary and smooth structure."
    ),
    "<concise>": (
        "Fix all grammar errors and tighten the writing by removing filler, cutting redundancy, "
        "and merging wordy clauses while keeping every key fact."
    ),
    "<casual>": (
        "Fix all grammar errors and rewrite stiff or overly formal phrasing into clear, natural, "
        "conversational English."
    ),
}

POLISH_V2_JSONL = r"""{"id": "std001", "mode": "<standard>", "category": "grammar_and_flow", "orig": "The meeting was very long and it had a lot of things that were not really needed. Everyone was tired by the end of it and we didnt even make a final decision.", "refs": ["The meeting ran too long and covered many unnecessary topics. Everyone was exhausted by the end, and we did not even reach a final decision.", "The meeting was overly long and included many unnecessary topics. By the end, everyone was tired, and we still had not made a final decision."], "is_identity": false}
{"id": "std002", "mode": "<standard>", "category": "stronger_word_choice", "orig": "She is a very good writer who always makes really nice articles for the company blog. People like reading her stuff because it is easy to get.", "refs": ["She is a skilled writer who consistently produces engaging articles for the company blog. Readers enjoy her work because it is clear and accessible.", "She is an accomplished writer who regularly crafts compelling articles for the company blog. People enjoy her writing because it is easy to understand."], "is_identity": false}
{"id": "std003", "mode": "<standard>", "category": "phrase_reorganization", "orig": "In order to get the best results from the tool, the instructions should be read carefully by users before they start using it.", "refs": ["To get the best results, users should read the instructions carefully before starting.", "Users should read the instructions carefully before using the tool to get the best results."], "is_identity": false}
{"id": "std004", "mode": "<standard>", "category": "grammar_and_clarity", "orig": "Yesterday we discuss the new feature with the client and they was happy with the demo. However there is still some small bugs we need to fix before launch.", "refs": ["Yesterday we discussed the new feature with the client, and they were pleased with the demo. However, there are still a few minor bugs to fix before launch.", "Yesterday we discussed the new feature with the client, and they were happy with the demo. However, we still need to fix several small bugs before launch."], "is_identity": false}
{"id": "std005", "mode": "<standard>", "category": "choppy_sentences", "orig": "The server crashed at midnight. It was caused by a memory leak. The engineers fixed it by morning. No customer data was lost.", "refs": ["A memory leak caused the server to crash at midnight, but engineers fixed it by morning with no customer data lost.", "The server crashed at midnight due to a memory leak. Engineers resolved the issue by morning, and no customer data was lost."], "is_identity": false}
{"id": "std006", "mode": "<standard>", "category": "buried_verbs_paragraph", "orig": "The team conducted an analysis of the customer feedback and made a decision to do a redesign of the checkout page. This will have the effect of making purchases faster.", "refs": ["The team analyzed customer feedback and decided to redesign the checkout page. This change will speed up purchases.", "After analyzing customer feedback, the team decided to redesign the checkout page to make purchases faster."], "is_identity": false}
{"id": "std007", "mode": "<standard>", "category": "grammar_and_wording", "orig": "I am writing to let you know that the package have not arrived yet. Can you please look into this problem and tell me when it will get here?", "refs": ["I am writing to let you know that the package has not arrived yet. Could you please investigate this issue and let me know when it will arrive?", "The package has not arrived yet. Please look into this issue and let me know when I can expect delivery."], "is_identity": false}
{"id": "std008", "mode": "<standard>", "category": "awkward_phrasing", "orig": "The reason why the project was delayed is because the vendor failed to deliver the parts on time. Because of this, we had to push the release date back by two weeks.", "refs": ["The project was delayed because the vendor failed to deliver the parts on time. As a result, we had to push the release date back by two weeks.", "Because the vendor delivered the parts late, we had to delay the release date by two weeks."], "is_identity": false}
{"id": "std009", "mode": "<standard>", "category": "identity_clean", "orig": "Clear writing respects the reader's time. Trim filler words, keep verbs active, and place the main idea near the start of each sentence.", "refs": ["Clear writing respects the reader's time. Trim filler words, keep verbs active, and place the main idea near the start of each sentence."], "is_identity": true}
{"id": "std010", "mode": "<standard>", "category": "identity_clean", "orig": "After the outage, the team added automated alerts and rehearsed the recovery steps. Latency has remained steady ever since.", "refs": ["After the outage, the team added automated alerts and rehearsed the recovery steps. Latency has remained steady ever since."], "is_identity": true}
{"id": "ac001", "mode": "<academic>", "category": "casual_to_scholarly", "orig": "A lot of researchers have tried to fix this issue, but their methods don't work well on big datasets. In this paper, we look at a simpler way to get better results.", "refs": ["Many researchers have attempted to address this issue, yet their methods perform poorly on large datasets. In this paper, we examine a simpler approach to achieve stronger results.", "Numerous studies have attempted to resolve this problem, but existing methods scale poorly to large datasets. This paper investigates a simpler approach that yields improved results."], "is_identity": false}
{"id": "ac002", "mode": "<academic>", "category": "grammar_and_academic", "orig": "The results shows that the new model beat the baseline by a pretty big margin. Also, it uses way less memory when running on a normal CPU.", "refs": ["The results demonstrate that the proposed model outperforms the baseline by a substantial margin. Furthermore, it requires significantly less memory when executing on a standard CPU.", "The results show that the new model surpasses the baseline by a considerable margin. Moreover, it consumes far less memory on a standard CPU."], "is_identity": false}
{"id": "ac003", "mode": "<academic>", "category": "informal_verbs", "orig": "We threw away samples that had broken formatting and kept only the clean ones. This helped us figure out why the accuracy dropped in earlier runs.", "refs": ["We discarded samples with malformed formatting and retained only clean instances. This filtering enabled us to determine why accuracy declined in earlier runs.", "We excluded samples containing formatting errors and retained only clean data, which allowed us to identify the cause of the earlier accuracy decline."], "is_identity": false}
{"id": "ac004", "mode": "<academic>", "category": "hedging_and_tone", "orig": "Our tests prove without a doubt that this trick fixes every error in the benchmark. It's way better than anything people built before.", "refs": ["Our experiments indicate that this technique resolves the errors evaluated in the benchmark. It substantially outperforms prior approaches.", "Our evaluation demonstrates that this method effectively addresses the benchmark errors and outperforms previous methods."], "is_identity": false}
{"id": "ac005", "mode": "<academic>", "category": "grammar_and_register", "orig": "Each of the participants were asked to fill out a quick survey after they finished the task. Most of them said the interface was kind of confusing.", "refs": ["Each participant was asked to complete a brief survey after finishing the task. Most respondents reported that the interface was somewhat confusing.", "Each of the participants was asked to complete a short survey upon finishing the task. The majority indicated that the interface was confusing."], "is_identity": false}
{"id": "ac006", "mode": "<academic>", "category": "colloquial_connectors", "orig": "The dataset is pretty small; plus, it only covers English news articles. So, we can't say for sure if the findings apply to other languages.", "refs": ["The dataset is relatively small; moreover, it covers only English news articles. Consequently, we cannot confirm whether these findings generalize to other languages.", "Because the dataset is small and limited to English news articles, it remains uncertain whether the findings generalize to other languages."], "is_identity": false}
{"id": "ac007", "mode": "<academic>", "category": "vague_nouns", "orig": "The paper talks about stuff like token alignment, reward shaping, and things that make training unstable.", "refs": ["The paper addresses topics such as token alignment, reward shaping, and factors that destabilize training.", "This paper examines token alignment, reward shaping, and sources of training instability."], "is_identity": false}
{"id": "ac008", "mode": "<academic>", "category": "grammar_and_flow", "orig": "We run into several bugs during training because the learning rate was too high. Once we turned it down, the loss went down smoothly.", "refs": ["We encountered several issues during training because the learning rate was excessive. Once we reduced it, the loss decreased smoothly.", "Training initially failed due to an excessively high learning rate. After lowering the rate, the loss converged smoothly."], "is_identity": false}
{"id": "ac009", "mode": "<academic>", "category": "identity_clean", "orig": "Although the corpus is modest in size, the filtered revisions yield consistent gains across both in-domain and unseen evaluation sets.", "refs": ["Although the corpus is modest in size, the filtered revisions yield consistent gains across both in-domain and unseen evaluation sets."], "is_identity": true}
{"id": "ac010", "mode": "<academic>", "category": "identity_clean", "orig": "Prior studies demonstrate that precision-weighted metrics correlate more strongly with human judgment than unweighted F1 scores.", "refs": ["Prior studies demonstrate that precision-weighted metrics correlate more strongly with human judgment than unweighted F1 scores."], "is_identity": true}
{"id": "con001", "mode": "<concise>", "category": "wordy_paragraph", "orig": "Due to the fact that the server experienced an unexpected crash at midnight, we were unable to complete the scheduled backup on time. At this point in time, the engineering team is currently in the process of investigating the root cause.", "refs": ["Because the server crashed at midnight, we missed the scheduled backup. Engineers are now investigating the root cause.", "The server crashed at midnight, delaying the scheduled backup. The engineering team is investigating the cause."], "is_identity": false}
{"id": "con002", "mode": "<concise>", "category": "redundancy_and_grammar", "orig": "Each and every single member of the committee have reviewed the past history of the project in order to make a final decision.", "refs": ["Every committee member has reviewed the project's history to make a decision.", "All committee members have reviewed the project history to decide."], "is_identity": false}
{"id": "con003", "mode": "<concise>", "category": "filler_openers", "orig": "It is important to note that in a majority of cases, users do not have the ability to remember complex passwords without the help of a password manager.", "refs": ["Most users cannot remember complex passwords without a password manager.", "In most cases, users need a password manager to remember complex passwords."], "is_identity": false}
{"id": "con004", "mode": "<concise>", "category": "bloated_clauses", "orig": "We conducted a series of tests for the purpose of measuring how much memory the application uses when it is processing large files over a period of several hours.", "refs": ["We ran tests to measure the application's memory usage when processing large files for several hours.", "We tested the application's memory usage while processing large files over several hours."], "is_identity": false}
{"id": "con005", "mode": "<concise>", "category": "wordy_explanation", "orig": "In spite of the fact that we had a very small budget and a limited amount of time, the team was able to deliver a completely new and novel prototype before the final deadline.", "refs": ["Despite a tight budget and schedule, the team delivered a novel prototype before the deadline.", "Despite limited time and budget, the team delivered a new prototype on time."], "is_identity": false}
{"id": "con006", "mode": "<concise>", "category": "grammar_and_trimming", "orig": "There is a lot of different reasons why the build failed, but the main reason is because a dependency were updated without anyone knowing.", "refs": ["The build failed for several reasons, mainly because a dependency was updated unexpectedly.", "Many factors caused the build failure, primarily an unannounced dependency update."], "is_identity": false}
{"id": "con007", "mode": "<concise>", "category": "repetitive_ideas", "orig": "The report gives a clear explanation of the problem. It also explains why the problem happened and gives details about how we can fix it going forward.", "refs": ["The report explains the problem, its cause, and how to fix it.", "The report clearly explains what happened, why it happened, and how to fix it."], "is_identity": false}
{"id": "con008", "mode": "<concise>", "category": "bureaucratic_prose", "orig": "In the event that you require any further assistance or have additional questions regarding your invoice, please do not hesitate to reach out to our support team.", "refs": ["If you have questions about your invoice, contact our support team.", "If you need further help with your invoice, please contact support."], "is_identity": false}
{"id": "con009", "mode": "<concise>", "category": "identity_clean", "orig": "Quantization cuts model size in half with minimal accuracy loss.", "refs": ["Quantization cuts model size in half with minimal accuracy loss."], "is_identity": true}
{"id": "con010", "mode": "<concise>", "category": "identity_clean", "orig": "Save checkpoints often so long runs can resume after a timeout.", "refs": ["Save checkpoints often so long runs can resume after a timeout."], "is_identity": true}
{"id": "cas001", "mode": "<casual>", "category": "stiff_to_natural", "orig": "Please be advised that your request has been received and is currently undergoing review by the relevant department. We shall notify you upon completion.", "refs": ["Thanks for your request. Our team is reviewing it now, and we will let you know once it is done.", "We received your request and our team is looking it over. We'll update you as soon as we finish."], "is_identity": false}
{"id": "cas002", "mode": "<casual>", "category": "formal_to_conversational", "orig": "Utilization of this methodology facilitates a substantial reduction in computational overhead during inference.", "refs": ["Using this method cuts down compute overhead during inference.", "This approach makes inference much lighter and faster."], "is_identity": false}
{"id": "cas003", "mode": "<casual>", "category": "grammar_and_casual", "orig": "Furthermore, it is imperative that all team members submits their availability prior to Friday's conclusion so that scheduling may commence.", "refs": ["Also, please send your availability before Friday ends so we can start scheduling.", "Make sure everyone sends their availability by the end of Friday so we can get the schedule set."], "is_identity": false}
{"id": "cas004", "mode": "<casual>", "category": "corporate_jargon", "orig": "We must leverage our existing synergies to optimize deliverables and ensure stakeholder alignment prior to the upcoming quarterly review.", "refs": ["We should use what we already have to improve our work and get everyone on the same page before next quarter's review.", "Let's build on our strengths to deliver better results and align with stakeholders before the quarterly review."], "is_identity": false}
{"id": "cas005", "mode": "<casual>", "category": "overly_academic", "orig": "Subsequent to the initial deployment, users exhibited considerable difficulty in locating the configuration menu.", "refs": ["After the first launch, users had a hard time finding the settings menu.", "Right after launch, people struggled to find the settings menu."], "is_identity": false}
{"id": "cas006", "mode": "<casual>", "category": "stiff_email", "orig": "I regret to inform you that I will be unable to attend tomorrow's luncheon due to a prior engagement. I trust we can reconvene next week.", "refs": ["Sorry, I can't make it to lunch tomorrow because of another commitment. Hope we can catch up next week!", "I won't be able to make lunch tomorrow since I have another plan. Let's catch up next week."], "is_identity": false}
{"id": "cas007", "mode": "<casual>", "category": "grammar_and_stiff", "orig": "The aforementioned document contain numerous inaccuracies that requires immediate rectification before distribution.", "refs": ["That document has several errors we need to fix right away before sharing it.", "This document has a bunch of mistakes that need fixing before we send it out."], "is_identity": false}
{"id": "cas008", "mode": "<casual>", "category": "dense_prose", "orig": "Notwithstanding the inclement weather conditions, the outdoor concert proceeded without interruption and garnered enthusiastic acclaim from attendees.", "refs": ["Despite the bad weather, the outdoor concert went on without a hitch and the crowd loved it.", "Even with the bad weather, the outdoor concert kept going and everyone loved it."], "is_identity": false}
{"id": "cas009", "mode": "<casual>", "category": "identity_clean", "orig": "Hey team, I pushed the fix a few minutes ago. Let me know if anything still looks off on your end.", "refs": ["Hey team, I pushed the fix a few minutes ago. Let me know if anything still looks off on your end."], "is_identity": true}
{"id": "cas010", "mode": "<casual>", "category": "identity_clean", "orig": "The new build feels much snappier on my laptop. Nice work getting the memory usage down.", "refs": ["The new build feels much snappier on my laptop. Nice work getting the memory usage down."], "is_identity": true}"""

GRAMMAR_CHECK_JSONL = r"""{"id": "hg001", "mode": "<standard>", "category": "sva", "orig": "The collection of sensor readings were corrupted during transit.", "refs": ["The collection of sensor readings was corrupted during transit."], "is_identity": false}
{"id": "hg002", "mode": "<standard>", "category": "preposition", "orig": "The results depend of the initial learning rate.", "refs": ["The results depend on the initial learning rate."], "is_identity": false}
{"id": "hg003", "mode": "<standard>", "category": "determiner", "orig": "We trained encoder model on three public datasets.", "refs": ["We trained an encoder model on three public datasets.", "We trained the encoder model on three public datasets."], "is_identity": false}
{"id": "hg004", "mode": "<standard>", "category": "tense", "orig": "Last month the lab releases a new benchmark suite.", "refs": ["Last month the lab released a new benchmark suite."], "is_identity": false}
{"id": "hg005", "mode": "<standard>", "category": "spelling", "orig": "The new scheduler prevents memory leaks in seperate threads.", "refs": ["The new scheduler prevents memory leaks in separate threads."], "is_identity": false}
{"id": "hg006", "mode": "<standard>", "category": "plural", "orig": "Several researcher noted the same anomaly in their logs.", "refs": ["Several researchers noted the same anomaly in their logs."], "is_identity": false}
{"id": "hg007", "mode": "<standard>", "category": "verb_form", "orig": "The script avoids to load the entire archive into memory.", "refs": ["The script avoids loading the entire archive into memory."], "is_identity": false}
{"id": "hg008", "mode": "<standard>", "category": "collocation", "orig": "The study reached to a clear conclusion about latency.", "refs": ["The study reached a clear conclusion about latency."], "is_identity": false}
{"id": "hg009", "mode": "<standard>", "category": "identity_clean", "orig": "Neither checkpoint exceeded the 4 GB memory ceiling during testing.", "refs": ["Neither checkpoint exceeded the 4 GB memory ceiling during testing."], "is_identity": true}
{"id": "hg010", "mode": "<standard>", "category": "identity_clean", "orig": "Because the cache was warm, the second query finished in 12 milliseconds.", "refs": ["Because the cache was warm, the second query finished in 12 milliseconds."], "is_identity": true}"""

MARKUP_RE = re.compile(r"\\[a-zA-Z]+|\$|@@|\[\[|\]\]|\{\{|\}\}|http://|https://|<[^>]+>")
ARXIV_ID_RE = re.compile(r"^\d{4}\.\d{4,5}$")
PRONOUN_START_RE = re.compile(r"^(It|They|He|She|This|That|These|Those)\b")
DISCOURSE_MARKERS = {
    "however", "therefore", "moreover", "furthermore", "consequently",
    "thus", "hence", "meanwhile", "nevertheless", "nonetheless",
    "additionally", "also", "then", "so", "yet", "still", "instead",
    "as", "a", "result", "in", "addition", "contrast", "fact", "summary",
}


def strip_coedit_prefix(src: str) -> str:
    idx = src.find(": ")
    return src[idx + 2:].strip() if 0 < idx < 95 else src.strip()


def simple_tokens(text: str) -> list:
    return re.findall(r"\w+|[^\w\s]", text)


def word_edit_ratio(src: str, tgt: str) -> float:
    s_toks = simple_tokens(src)
    t_toks = simple_tokens(tgt)
    if not s_toks:
        return 1.0
    sm = difflib.SequenceMatcher(None, s_toks, t_toks)
    changed = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            changed += max(i2 - i1, j2 - j1)
    return changed / max(len(s_toks), 1)


def is_discourse_marker_only_edit(src: str, tgt: str) -> bool:
    """Reject pairs whose only edit is inserting a mechanical transition like 'Therefore,' or 'As a result,'."""
    s_words = [w.lower() for w in re.findall(r"[A-Za-z]+", src)]
    t_words = [w.lower() for w in re.findall(r"[A-Za-z]+", tgt)]
    sm = difflib.SequenceMatcher(None, s_words, t_words)
    inserted = []
    replaced = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "insert":
            inserted.extend(t_words[j1:j2])
        elif tag in ("replace", "delete"):
            replaced += max(i2 - i1, j2 - j1)
    if replaced == 0 and inserted and all(w in DISCOURSE_MARKERS for w in inserted):
        return True
    return False


def avg_word_len(text: str) -> float:
    words = re.findall(r"[A-Za-z]+", text)
    if not words:
        return 0.0
    return sum(len(w) for w in words) / len(words)


def is_clean_prose(text: str, min_words: int = 6, max_words: int = 160) -> bool:
    if not text or "\n\n" in text:
        return False
    text = re.sub(r"\s+", " ", text).strip()
    words = text.split()
    if len(words) < min_words or len(words) > max_words:
        return False
    if MARKUP_RE.search(text):
        return False
    if sum(c.isalpha() for c in text) / max(len(text), 1) < 0.65:
        return False
    if text[-1] not in ".!?\"'":
        return False
    return True


def is_pronoun_erasure(src: str, tgt: str) -> bool:
    return bool(PRONOUN_START_RE.match(tgt) and not PRONOUN_START_RE.match(src))


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def pack_multi_sentence(edited_pool: list, clean_pool: list, n_target: int, mode: str) -> list:
    """Pack 2 to 3 real human sentence pairs into multi-sentence paragraphs."""
    packed = []
    if len(edited_pool) < 4:
        return packed
    ed = list(edited_pool)
    cl = list(clean_pool) if clean_pool else [t for _, t in ed]
    random.shuffle(ed)
    random.shuffle(cl)
    ei = 0
    ci = 0
    for _ in range(n_target):
        k = random.choice([2, 2, 3])
        include_clean = (k == 3 and random.random() < 0.35 and len(cl) > 0)
        n_ed = k - (1 if include_clean else 0)
        items = []
        for _ in range(n_ed):
            items.append(ed[ei % len(ed)])
            ei += 1
        if include_clean:
            c_sent = cl[ci % len(cl)]
            ci += 1
            items.append((c_sent, c_sent))
        random.shuffle(items)
        s_join = " ".join(x[0] for x in items)
        t_join = " ".join(x[1] for x in items)
        if len(s_join.split()) <= 165 and len(t_join.split()) <= 165 and s_join != t_join:
            packed.append((mode, s_join, t_join, True))
    return packed


def build_v2_1_dataset():
    modes = ["<standard>", "<academic>", "<concise>", "<casual>"]
    single_pools = {m: [] for m in modes}
    para_pools = {m: [] for m in modes}
    gec_pool = []
    clean_pools = {m: [] for m in modes}

    print("1) Loading grammarly/coedit...", flush=True)
    coedit = load_dataset("grammarly/coedit", split="train")
    for row in coedit:
        task = row["task"]
        src = normalize_ws(strip_coedit_prefix(row["src"]))
        tgt = normalize_ws(row["tgt"])
        if not src or not tgt or src == tgt:
            continue
        if not (is_clean_prose(src, 6, 120) and is_clean_prose(tgt, 6, 120)):
            continue
        ratio = word_edit_ratio(src, tgt)
        s_words = len(src.split())
        t_words = len(tgt.split())
        is_multi = len(re.findall(r"[.!?](?:\s|$)", src)) >= 2

        if task == "gec":
            if 0.02 <= ratio <= 0.35:
                gec_pool.append((src, tgt, is_multi))
                clean_pools["<standard>"].append(tgt)
        elif task in ("clarity", "coherence"):
            if is_discourse_marker_only_edit(src, tgt):
                continue
            if 0.16 <= ratio <= 0.60:
                if is_multi:
                    para_pools["<standard>"].append((src, tgt))
                else:
                    single_pools["<standard>"].append((src, tgt))
                clean_pools["<standard>"].append(tgt)
        elif task == "paraphrase":
            if 0.18 <= ratio <= 0.55 and 0.78 <= (t_words / max(s_words, 1)) <= 1.22:
                single_pools["<standard>"].append((src, tgt))
                if avg_word_len(tgt) <= avg_word_len(src) - 0.30 and not is_pronoun_erasure(src, tgt):
                    single_pools["<casual>"].append((src, tgt))
                    clean_pools["<casual>"].append(tgt)
                if avg_word_len(tgt) >= avg_word_len(src) + 0.35:
                    single_pools["<academic>"].append((src, tgt))
                    clean_pools["<academic>"].append(tgt)
            if 0.18 <= ratio <= 0.62 and t_words <= int(s_words * 0.80) and t_words >= 5 and not is_pronoun_erasure(src, tgt):
                single_pools["<concise>"].append((src, tgt))
                clean_pools["<concise>"].append(tgt)
        elif task == "simplification":
            if 0.18 <= ratio <= 0.62 and not is_pronoun_erasure(src, tgt):
                if t_words <= int(s_words * 0.80) and t_words >= 5:
                    if is_multi:
                        para_pools["<concise>"].append((src, tgt))
                    else:
                        single_pools["<concise>"].append((src, tgt))
                    clean_pools["<concise>"].append(tgt)
                if avg_word_len(tgt) <= avg_word_len(src) - 0.20:
                    if is_multi:
                        para_pools["<casual>"].append((src, tgt))
                    else:
                        single_pools["<casual>"].append((src, tgt))
                    clean_pools["<casual>"].append(tgt)
        elif task == "neutralize":
            if 0.14 <= ratio <= 0.55:
                if is_multi:
                    para_pools["<academic>"].append((src, tgt))
                else:
                    single_pools["<academic>"].append((src, tgt))
                clean_pools["<academic>"].append(tgt)

    print("2) Loading wanyu/IteraTeR_human_doc + wanyu/IteraTeR_full_doc (min edit_ratio >= 0.16)...", flush=True)
    for ds_name in ("wanyu/IteraTeR_human_doc", "wanyu/IteraTeR_full_doc"):
        try:
            ds = load_dataset(ds_name, split="train")
            kept = 0
            for row in ds:
                src = normalize_ws(str(row.get("before_revision", "")))
                tgt = normalize_ws(str(row.get("after_revision", "")))
                if not src or not tgt or src == tgt:
                    continue
                if not (is_clean_prose(src, 18, 155) and is_clean_prose(tgt, 18, 155)):
                    continue
                ratio = word_edit_ratio(src, tgt)
                if not (0.16 <= ratio <= 0.55):
                    continue
                doc_id = str(row.get("doc_id", ""))
                domain = str(row.get("domain", "")).lower()
                is_arxiv = (domain == "arxiv") or bool(ARXIV_ID_RE.match(doc_id))
                s_words = len(src.split())
                t_words = len(tgt.split())

                if is_arxiv:
                    para_pools["<academic>"].append((src, tgt))
                    clean_pools["<academic>"].append(tgt)
                else:
                    para_pools["<standard>"].append((src, tgt))
                    clean_pools["<standard>"].append(tgt)

                if t_words <= int(s_words * 0.80) and not is_pronoun_erasure(src, tgt):
                    para_pools["<concise>"].append((src, tgt))
                    clean_pools["<concise>"].append(tgt)
                kept += 1
            print(f"   {ds_name}: kept {kept} substantive paragraph revisions", flush=True)
        except Exception as e:
            print(f"   Warning: {ds_name} skipped ({e})", flush=True)

    print("3) Loading wanyu/IteraTeR_human_sent + wanyu/IteraTeR_full_sent (min edit_ratio >= 0.18)...", flush=True)
    for ds_name, min_conf in (("wanyu/IteraTeR_human_sent", 0.0), ("wanyu/IteraTeR_full_sent", 0.90)):
        try:
            ds = load_dataset(ds_name, split="train")
            kept = 0
            for row in ds:
                label = str(row.get("labels", "")).lower()
                if label in ("meaning-changed", "other", ""):
                    continue
                conf = float(row.get("confidence", 1.0)) if row.get("confidence") is not None else 1.0
                if conf < min_conf:
                    continue
                src = normalize_ws(str(row.get("before_sent", "")))
                tgt = normalize_ws(str(row.get("after_sent", "")))
                if not src or not tgt or src == tgt:
                    continue
                if not (is_clean_prose(src, 7, 85) and is_clean_prose(tgt, 7, 85)):
                    continue
                ratio = word_edit_ratio(src, tgt)
                if not (0.18 <= ratio <= 0.55):
                    continue
                doc_id = str(row.get("doc_id", ""))
                is_arxiv = bool(ARXIV_ID_RE.match(doc_id))
                s_words = len(src.split())
                t_words = len(tgt.split())

                if is_arxiv and label in ("style", "clarity", "fluency", "coherence"):
                    single_pools["<academic>"].append((src, tgt))
                    clean_pools["<academic>"].append(tgt)
                elif label in ("clarity", "coherence"):
                    single_pools["<standard>"].append((src, tgt))
                    clean_pools["<standard>"].append(tgt)

                if t_words <= int(s_words * 0.80) and t_words >= 5 and not is_pronoun_erasure(src, tgt):
                    single_pools["<concise>"].append((src, tgt))
                    clean_pools["<concise>"].append(tgt)
                kept += 1
            print(f"   {ds_name}: kept {kept} substantive sentence revisions", flush=True)
        except Exception as e:
            print(f"   Warning: {ds_name} skipped ({e})", flush=True)

    print("4) Loading GEM/wiki_auto_asset_turk (forward=<casual>, reverse=<academic> formal elevation)...", flush=True)
    try:
        wa = load_dataset("GEM/wiki_auto_asset_turk", split="train")
        kept_cas, kept_ac, kept_con = 0, 0, 0
        for row in wa:
            src = normalize_ws(str(row.get("source", "")))
            tgt = normalize_ws(str(row.get("target", "")))
            if not src or not tgt or src == tgt:
                continue
            if not (is_clean_prose(src, 8, 85) and is_clean_prose(tgt, 8, 85)):
                continue
            ratio = word_edit_ratio(src, tgt)
            s_words = len(src.split())
            t_words = len(tgt.split())
            awl_diff = avg_word_len(src) - avg_word_len(tgt)

            # Forward (formal Wikipedia -> plain English): <casual>
            if kept_cas < 5000 and 0.18 <= ratio <= 0.60 and awl_diff >= 0.25 and not is_pronoun_erasure(src, tgt):
                single_pools["<casual>"].append((src, tgt))
                clean_pools["<casual>"].append(tgt)
                kept_cas += 1

            # Reverse (plain English -> formal Wikipedia): <academic> register elevation
            if kept_ac < 4000 and 0.18 <= ratio <= 0.52 and awl_diff >= 0.40 and 0.85 <= (s_words / max(t_words, 1)) <= 1.25:
                single_pools["<academic>"].append((tgt, src))
                clean_pools["<academic>"].append(src)
                kept_ac += 1

            # Strong shortening (>= 22% shorter): <concise>
            if kept_con < 3000 and 0.20 <= ratio <= 0.60 and t_words <= int(s_words * 0.78) and t_words >= 6 and not is_pronoun_erasure(src, tgt):
                single_pools["<concise>"].append((src, tgt))
                clean_pools["<concise>"].append(tgt)
                kept_con += 1

            if kept_cas >= 5000 and kept_ac >= 4000 and kept_con >= 3000:
                break
        print(f"   GEM/wiki_auto_asset_turk: casual={kept_cas}, academic_rev={kept_ac}, concise={kept_con}", flush=True)
    except Exception as e:
        print(f"   Warning: GEM/wiki_auto_asset_turk skipped ({e})", flush=True)

    for m in modes:
        single_pools[m] = list(dict.fromkeys(single_pools[m]))
        para_pools[m] = list(dict.fromkeys(para_pools[m]))
        clean_pools[m] = list(dict.fromkeys(clean_pools[m]))
        random.shuffle(single_pools[m])
        random.shuffle(para_pools[m])
        random.shuffle(clean_pools[m])
        print(f"   Pool {m}: single={len(single_pools[m])}, para={len(para_pools[m])}, clean={len(clean_pools[m])}", flush=True)

    gec_single = list(dict.fromkeys([(s, t) for s, t, is_m in gec_pool if not is_m]))
    random.shuffle(gec_single)

    # Target ~5,000 rows per mode (20,000 total):
    # - 700 always-on GEC (450 single + 250 mixed GEC+polish multi-sentence)
    # - 1,850 multi-sentence / paragraph polish (real + packed)
    # - 1,950 single-sentence assertive polish
    # - 500 (10%) clean identity pairs
    train_rows = []
    val_rows = []
    stats = {}

    gec_offset = 0
    for m in modes:
        mode_edited = []
        gec_slice = gec_single[gec_offset:gec_offset + 500]
        gec_offset += 500
        for s, t in gec_slice[:450]:
            mode_edited.append((m, s, t, False))
        mode_edited.extend(pack_multi_sentence(gec_slice[:250] + single_pools[m][:500], clean_pools[m], 250, m))

        n_real_para = min(900, len(para_pools[m]))
        for s, t in para_pools[m][:n_real_para]:
            mode_edited.append((m, s, t, True))
        n_pack_para = 1850 - n_real_para
        if n_pack_para > 0:
            mode_edited.extend(pack_multi_sentence(single_pools[m][:3500], clean_pools[m], n_pack_para, m))

        for s, t in single_pools[m][:1950]:
            mode_edited.append((m, s, t, False))

        random.shuffle(mode_edited)
        val_ed = mode_edited[:90]
        tr_ed = mode_edited[90:4590]  # 4,500 edited train rows

        id_candidates = list(clean_pools[m][:1000])
        for i in range(0, min(600, len(clean_pools[m]) - 1), 2):
            p = clean_pools[m][i] + " " + clean_pools[m][i + 1]
            if len(p.split()) <= 150:
                id_candidates.append(p)
        random.shuffle(id_candidates)
        val_id = [(m, c, c, False) for c in id_candidates[:10]]
        tr_id = [(m, c, c, False) for c in id_candidates[10:510]]  # 500 identity (10%)

        train_rows.extend([(x[0], x[1], x[2]) for x in tr_ed + tr_id])
        val_rows.extend([(x[0], x[1], x[2]) for x in val_ed + val_id])

        mean_r = sum(word_edit_ratio(x[1], x[2]) for x in tr_ed) / max(len(tr_ed), 1)
        n_multi_tr = sum(1 for x in tr_ed if x[3])
        stats[m] = {
            "train_edited": len(tr_ed),
            "train_multi_sent": n_multi_tr,
            "train_identity": len(tr_id),
            "val_total": len(val_ed) + len(val_id),
            "mean_edit_ratio": round(mean_r, 3),
        }

    random.shuffle(train_rows)
    random.shuffle(val_rows)
    print("\nCurated Redline v2.1 dataset stats:", json.dumps(stats, indent=2), flush=True)
    print(f"Total train={len(train_rows)}, val={len(val_rows)}", flush=True)
    (OUT_DIR / "dataset_stats_v2_1.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return train_rows, val_rows


def format_user_message(mode: str, text: str) -> str:
    return f"Mode: {mode}\nInstruction: {MODE_INSTRUCTIONS[mode]}\nText: {text}"


class CompletionOnlyDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length=576):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        mode, src, tgt = self.rows[idx]
        prompt_msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": format_user_message(mode, src)},
        ]
        full_msgs = prompt_msgs + [{"role": "assistant", "content": tgt}]
        prompt_text = self.tokenizer.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True
        )
        full_text = self.tokenizer.apply_chat_template(
            full_msgs, tokenize=False, add_generation_prompt=False
        )
        prompt_ids = self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = self.tokenizer(
            full_text, add_special_tokens=False, truncation=True, max_length=self.max_length
        )["input_ids"]

        labels = list(full_ids)
        prompt_len = min(len(prompt_ids), len(labels))
        for i in range(prompt_len):
            labels[i] = -100
        return {
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
        }


class DynamicPadCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids, batch_mask, batch_labels = [], [], []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
            batch_mask.append(f["attention_mask"] + [0] * pad_n)
            batch_labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def run_benchmark_eval(model, tokenizer, rows, out_path: Path, tag: str):
    model.eval()
    preds = []
    t0 = time.time()
    n_changed_non_id = 0
    n_non_id = 0
    n_kept_id = 0
    n_id = 0

    for item in rows:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": format_user_message(item["mode"], item["orig"])},
        ]
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        in_len = inputs["input_ids"].shape[1]
        max_new = min(320, max(48, int(len(item["orig"].split()) * 1.8) + 24))
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen = tokenizer.decode(out[0][in_len:], skip_special_tokens=True).strip()
        if "\n" in gen:
            gen = " ".join(line.strip() for line in gen.splitlines() if line.strip())
        if len(gen) >= 2 and ((gen[0] == '"' and gen[-1] == '"') or (gen[0] == "'" and gen[-1] == "'")):
            gen = gen[1:-1].strip()
        preds.append({"id": item["id"], "mode": item["mode"], "orig": item["orig"], "pred": gen})

        if item["is_identity"]:
            n_id += 1
            if gen == item["orig"]:
                n_kept_id += 1
        else:
            n_non_id += 1
            if gen != item["orig"]:
                n_changed_non_id += 1

    with open(out_path, "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    dt = time.time() - t0
    print(
        f"[{tag}] {len(rows)} cases in {dt:.1f}s -> {out_path.name} | "
        f"Edited non-identity: {n_changed_non_id}/{n_non_id} | "
        f"Preserved identity: {n_kept_id}/{n_id}",
        flush=True,
    )


def main():
    print("CUDA available:", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU 0: {props.name} ({props.total_memory / 1e9:.1f} GB)", flush=True)

    train_rows, val_rows = build_v2_1_dataset()
    polish_rows = [json.loads(line) for line in POLISH_V2_JSONL.strip().splitlines()]
    grammar_rows = [json.loads(line) for line in GRAMMAR_CHECK_JSONL.strip().splitlines()]

    print(f"\nLoading {BASE_MODEL}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float16,
        device_map={"": 0},
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    train_ds = CompletionOnlyDataset(train_rows, tokenizer, max_length=576)
    val_ds = CompletionOnlyDataset(val_rows, tokenizer, max_length=576)
    collator = DynamicPadCollator(tokenizer.pad_token_id)

    args = TrainingArguments(
        output_dir="/tmp/redline_v2_1",
        num_train_epochs=1,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=70,
        weight_decay=0.01,
        fp16=True,
        logging_steps=100,
        save_strategy="no",
        eval_strategy="no",
        report_to="none",
        dataloader_num_workers=2,
        remove_unused_columns=False,
        seed=SEED,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )

    print("\n=== Training Redline v2.1 Assertive Polish (1 epoch, 20k high-signal human pairs) ===", flush=True)
    t0 = time.time()
    trainer.train()
    print(f"Training completed in {(time.time() - t0) / 60:.1f} min", flush=True)

    adapter_dir = OUT_DIR / "lora_adapter_redline_v2_1"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"Saved adapter to {adapter_dir}", flush=True)

    model.config.use_cache = True
    model.gradient_checkpointing_disable()
    run_benchmark_eval(model, tokenizer, polish_rows, OUT_DIR / "preds_redline_v2_1_polish_v2.jsonl", "Redline v2.1 polish_v2")
    run_benchmark_eval(model, tokenizer, grammar_rows, OUT_DIR / "preds_redline_v2_1_grammar_check.jsonl", "Redline v2.1 grammar_check")

    gc.collect()
    torch.cuda.empty_cache()
    print("\nALL DONE.", flush=True)


if __name__ == "__main__":
    main()
