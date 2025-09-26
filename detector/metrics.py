# detector/metrics.py
from __future__ import annotations
import re, math, statistics
from collections import Counter
from typing import List, Dict

SENT_SPLIT = re.compile(r'(?<=[.!?])\s+')
WORD_RE = re.compile(r"\b[\wáéíóúñü'-]+\b", re.IGNORECASE)

def sentences(text: str) -> List[str]:
    s = [t.strip() for t in SENT_SPLIT.split(text.strip()) if t.strip()]
    return s if s else [text.strip()]

def words(text: str) -> List[str]:
    return WORD_RE.findall(text.lower())

def type_token_ratio(ws: List[str]) -> float:
    return len(set(ws))/len(ws) if ws else 0.0

def repetition_index(ws: List[str], n: int = 2) -> float:
    if len(ws) < n: return 0.0
    ngrams = [' '.join(ws[i:i+n]) for i in range(len(ws)-n+1)]
    c = Counter(ngrams)
    rep = sum(v for v in c.values() if v > 1)
    return rep / max(1, len(ngrams))

def punctuation_entropy(text: str) -> float:
    punc = re.findall(r"[.,;:!?]", text)
    if not punc: return 0.0
    c = Counter(punc)
    total = sum(c.values())
    probs = [v/total for v in c.values()]
    return -sum(p * math.log(p + 1e-12) for p in probs)

def passive_voice_rate_es(text: str) -> float:
    return len(re.findall(
        r"\b(ser|es|son|fue|fueron|será|serán|era|eran)\s+\w+(ado|ido|to|so|cho)\b",
        text.lower()
    )) / max(1, len(sentences(text)))

def burstiness(sent_lengths: List[int]) -> float:
    if len(sent_lengths) < 2: return 0.0
    mu = statistics.mean(sent_lengths)
    sd = statistics.pstdev(sent_lengths)
    return (sd / mu) if mu else 0.0

def compute_features(text: str) -> Dict[str, float]:
    sents = sentences(text)
    ws = words(text)
    sent_lengths = [len(words(s)) for s in sents]
    feats = {
        "num_sentences": len(sents),
        "num_words": len(ws),
        "avg_sentence_len": statistics.mean(sent_lengths) if sent_lengths else 0.0,
        "burstiness": burstiness(sent_lengths),
        "ttr": type_token_ratio(ws),
        "rep_idx_2gram": repetition_index(ws, 2),
        "rep_idx_3gram": repetition_index(ws, 3),
        "punct_entropy": punctuation_entropy(text),
        "passive_rate": passive_voice_rate_es(text),
    }
    return feats
