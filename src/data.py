import re
import unicodedata

from .config import N, SEED


def normalize(s: str) -> str:
    """lowercase, strip accents, non-alphanumerics -> single space."""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def usable_aliases(aliases):
    """Normalized, deduped, and >= 3 chars (short aliases match by accident)."""
    out = []
    for a in aliases:
        n = normalize(a)
        if len(n) >= 3 and n not in out:
            out.append(n)
    return out


def label_answer(answer: str, aliases) -> int:
    """0 = correct, 1 = hallucinated.
    Word-boundary match: pad with spaces so 'ant' does not match 'elephant'."""
    a = f" {normalize(answer)} "
    for n in usable_aliases(aliases):
        if f" {n} " in a:
            return 0
    return 1


def load_questions(n: int = N):
    """Deterministic: shuffle(seed) -> dedupe -> first n. Same output every run,
    so a resumed generation run sees the same questions."""
    from datasets import load_dataset  # imported here so label code is testable offline

    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train")
    ds = ds.shuffle(seed=SEED)
    seen, out = set(), []
    for r in ds:
        key = normalize(r["question"])
        if key in seen:
            continue
        seen.add(key)
        aliases = list(dict.fromkeys([r["answer"]["value"]] + r["answer"]["aliases"]))
        if not usable_aliases(aliases):
            continue  # nothing to match against -> label would always be 1
        out.append({"id": r["question_id"], "question": r["question"], "gold_aliases": aliases})
        if len(out) == n:
            break
    return out
