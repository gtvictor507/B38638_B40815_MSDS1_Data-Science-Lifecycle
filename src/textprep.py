"""textprep.py - text preprocessing for the World Bank abstracts (no external NLP library needed).

Steps: lower-case -> strip masks/URLs/numbers -> tokenise -> remove stop words (keeping negations)
-> rule-based lemmatisation -> drop very short tokens.
"""
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

TOKEN = re.compile(r"[a-z][a-z\-]+")
NEGATIONS = {"not", "no", "nor", "never", "without", "none", "cannot", "neither"}

# Boilerplate words common to World Bank documents that carry no topical meaning
DOMAIN_STOP = {
    "bank", "world", "wb", "ida", "ibrd", "credit", "grant", "project", "projects", "program", "programme",
    "objective", "objectives", "component", "components", "proposed", "additional", "financing_agreement",
    "report", "paper", "document", "country", "countries", "government", "development", "support",
    "include", "including", "also", "use", "used", "using", "et", "al", "per", "cent", "percent",
    "million", "billion", "us", "usd", "would", "will", "may", "one", "two", "three", "new", "well",
}
STOP = (set(ENGLISH_STOP_WORDS) | DOMAIN_STOP) - NEGATIONS

# Irregular forms and frequent domain words that suffix rules would damage
EXCEPTIONS = {
    "children": "child", "women": "woman", "men": "man", "people": "people", "data": "data",
    "analysis": "analysis", "diagnosis": "diagnosis", "status": "status", "process": "process",
    "access": "access", "business": "business", "crisis": "crisis", "basis": "basis",
    "services": "service", "facilities": "facility", "policies": "policy", "activities": "activity",
    "studies": "study", "communities": "community", "countries": "country", "families": "family",
    "lives": "life", "wives": "wife", "was": "be", "were": "be", "is": "be", "are": "be", "has": "have",
    "had": "have", "does": "do", "did": "do", "vaccines": "vaccine", "vaccinated": "vaccinate",
    "immunized": "immunize", "immunised": "immunize", "immunisation": "immunization",
    "programmes": "program", "births": "birth", "deaths": "death", "rates": "rate", "costs": "cost",
    "measles": "measles", "diabetes": "diabetes", "aids": "aids", "means": "means", "series": "series",
}
VOCAB = set()      # surface forms seen in the corpus; filled by fit_vocabulary()


def fit_vocabulary(texts):
    """Record every surface word in the corpus, so the lemmatiser can prefer real words
    ('decline' over 'declin', 'finance' over 'financ')."""
    VOCAB.clear()
    for t in texts:
        VOCAB.update(TOKEN.findall(clean(t)))
    return len(VOCAB)


def _best(base):
    """Choose between base and base+'e' using the corpus vocabulary."""
    if base + "e" in VOCAB and base not in VOCAB:
        return base + "e"
    return base


def lemmatize(tok: str) -> str:
    """Light rule-based lemmatiser: plural nouns and regular verb inflections -> base form."""
    if tok in EXCEPTIONS:
        return EXCEPTIONS[tok]
    if len(tok) <= 4:
        return tok
    if tok.endswith("ies") and len(tok) > 5:
        return tok[:-3] + "y"
    if tok.endswith(("sses", "shes", "ches", "xes")):
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith(("ss", "us", "is", "ys")):
        return tok[:-1]
    if tok.endswith("ied") and len(tok) > 5:
        return tok[:-3] + "y"
    if tok.endswith("ed") and len(tok) > 5 and not tok.endswith("eed"):
        base = tok[:-2]
        if len(base) > 3 and base[-1] == base[-2] and (base[-1] not in "ls" or base[:-1] in VOCAB):
            return base[:-1]
        return _best(base)
    if tok.endswith("ing") and len(tok) > 6:
        base = tok[:-3]
        if len(base) > 3 and base[-1] == base[-2] and (base[-1] not in "ls" or base[:-1] in VOCAB):
            return base[:-1]
        return _best(base)
    return tok


def clean(text: str) -> str:
    t = str(text).lower()
    t = re.sub(r"\[(email|phone)\]", " ", t)
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"under-five|under five|under-5", " underfive ", t)    # keep the key concept as one token
    t = re.sub(r"out-of-pocket", " outofpocket ", t)
    t = re.sub(r"\d+", " ", t)
    return t


def tokenize(text: str):
    toks = TOKEN.findall(clean(text))
    out = []
    for tok in toks:
        tok = tok.strip("-")
        if not tok or tok in STOP:
            continue
        lem = lemmatize(tok)
        if lem in STOP or (len(lem) < 3 and lem not in NEGATIONS):
            continue
        out.append(lem)
    return out


def preprocess(text: str) -> str:
    return " ".join(tokenize(text))
