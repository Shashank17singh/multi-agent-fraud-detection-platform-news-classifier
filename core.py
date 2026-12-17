"""Shared scope rules, tokenization and portable model inference."""
import gzip
import json
import math
import re
from collections import Counter
from pathlib import Path

DATASET = "clmentbisaillon/fake-and-real-news-dataset"
MIN_WORDS = 30
REAL_MAX = 0.35
FAKE_MIN = 0.65
TOKEN = re.compile(r"\b\w\w+\b", re.UNICODE)
ECONOMIC = re.compile(
    r"\b(?:bank(?:ing|s)?|mortgages?|loans?|lending|credit|debit|payments?|"
    r"invest(?:ing|ment|ments|ors?)|securit(?:y|ies)|stock market|shares?|"
    r"econom(?:y|ic|ics)|financ(?:e|es|ial|ing)|tax(?:es|ation|payers?)?|"
    r"insurance|accounting|cryptocurrenc(?:y|ies)|bitcoin|crypto|"
    r"public funds|government contracts?|procurement|subsid(?:y|ies)|"
    r"benefits|pension(?:s)?|money|funds|fintech)\b",
    re.IGNORECASE,
)
FRAUD = re.compile(
    r"\b(?:fraud(?:s|ster|sters|ulent)?|scam(?:s|med|mer|mers|ming)?|"
    r"ponzi|pyramid scheme|money laundering|embezzl(?:e|ed|ement|ing)|"
    r"insider trading|market manipulation|pump[- ]and[- ]dump|"
    r"tax evasion|forg(?:ery|ed) (?:documents?|checks?|cheques?)|"
    r"identity theft|phishing|briber(?:y|ies)|kickbacks?|"
    r"false accounting|counterfeit(?:ing)?)\b",
    re.IGNORECASE,
)
SOURCE_CUES = re.compile(
    r"\b(?:reuters|associated press)\b|https?://\S+|(?<!\w)@\w+|"
    r"(?im:^.*(?:featured image via|image credits?:).*$)",
    re.IGNORECASE,
)


def clean(text):
    return " ".join(SOURCE_CUES.sub(" ", text).lower().split())


def scope(text):
    return bool(ECONOMIC.search(text) and FRAUD.search(text))


def terms(text):
    words = TOKEN.findall(text)
    return words + [f"{a} {b}" for a, b in zip(words, words[1:])]


def load_model(path):
    with gzip.open(Path(path), "rt", encoding="utf-8") as file:
        model = json.load(file)
    if model["format"] != 1:
        raise ValueError("Unsupported model format")
    return model


def screen(model, headline, body):
    text = clean(f"{headline}\n{body}")
    if len(text.split()) < MIN_WORDS:
        return "Add more article text", None
    if not scope(text):
        return "Outside economic fraud scope", None

    vocabulary = model["vocabulary"]
    counts = Counter(vocabulary[t] for t in terms(text) if t in vocabulary)
    if not counts:
        return "Uncertain · no known features", None

    weights = {j: (1 + math.log(count)) * model["idf"][j] for j, count in counts.items()}
    magnitude = math.sqrt(sum(v * v for v in weights.values()))
    z = model["intercept"] + sum(model["coef"][j] * v / magnitude for j, v in weights.items())
    p = 1 / (1 + math.exp(-max(-700, min(700, z))))
    label = "Likely fake" if p >= FAKE_MIN else "Likely real" if p <= REAL_MAX else "Uncertain"
    return label, p
