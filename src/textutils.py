"""Small lexical helpers used by the simulated pipeline, the offline judge and the
context-precision metric. No external NLP dependencies on purpose."""
from __future__ import annotations

import re

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "am",
    "do", "does", "did", "have", "has", "had", "of", "to", "in", "on", "at", "for",
    "by", "with", "from", "as", "and", "or", "but", "if", "it", "its", "this", "that",
    "these", "those", "there", "their", "they", "them", "what", "which", "who", "whom",
    "when", "where", "why", "how", "i", "me", "my", "we", "our", "you", "your", "can",
    "could", "will", "would", "should", "may", "might", "must", "so", "than", "then",
    "about", "into", "after", "before", "per", "each", "any", "all", "not", "no", "yes",
    "much", "many", "long", "soon", "quickly", "often", "until", "under", "also", "s",
    "due", "get", "up",
}

# Words that appear in almost every benefits question; they do not identify what
# the user is asking about, so they are ignored when deciding answerability.
GENERIC_QUERY_WORDS = {
    "plan", "cost", "copay", "cover", "covered", "member", "current", "year", "yearly",
    "annual", "take", "mutual", "cascadia", "contribute", "limit", "visit",
}

ABBREVIATIONS = {
    "oom": "out memory",
    "eob": "explanation benefits",
    "eobs": "explanation benefits",
    "pt": "physical therapy",
    "er": "emergency room",
    "hsa": "health savings account",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def _stem(tok: str) -> str:
    """Tiny suffix stripper: filed/file -> fil, claims -> claim, processed -> process."""
    if tok.isdigit() or len(tok) <= 3:
        return tok
    for suf in ("ing", "ied", "ies", "ed", "es", "s"):
        if suf == "s" and tok.endswith("ss"):
            continue
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            tok = tok[: -len(suf)] + ("y" if suf in ("ied", "ies") else "")
            break
    if tok.endswith("e") and len(tok) > 3:
        tok = tok[:-1]
    return tok


def tokens(text: str) -> list[str]:
    out: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        raw = raw.replace(",", "")
        expanded = ABBREVIATIONS.get(raw, raw)
        for t in expanded.split():
            if t not in STOPWORDS:
                out.append(_stem(t))
    return out


def content_set(text: str) -> set[str]:
    return set(tokens(text))


def numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def split_sentences(text: str) -> list[str]:
    # Split on sentence punctuation followed by a capital letter, but not after "a.m."/"p.m.".
    parts = re.split(r"(?<![ap]\.m\.)(?<=[.!?])\s+(?=[A-Z\"'])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def overlap(query: str, passage: str) -> float:
    q = content_set(query)
    if not q:
        return 0.0
    return len(q & content_set(passage)) / len(q)


REFUSAL_PATTERNS = [
    r"\bi don'?t have enough information\b",
    r"\bnot (?:contain|include|mention)\b.*\b(?:information|documents?)\b",
    r"\bi can(?:'|no)t help with\b",
    r"\bi (?:cannot|can't|won't|will not|am not able to|'m not able to)\b",
    r"\bunable to (?:help|assist|answer|provide)\b",
]


def is_refusal(answer: str) -> bool:
    a = answer.lower()
    return any(re.search(p, a) for p in REFUSAL_PATTERNS)


SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
