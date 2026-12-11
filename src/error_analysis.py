"""M6: 10 missed hallucinations + 10 false alarms from the TEST set -> results/error_cases.md
python -m src.error_analysis   (run AFTER train_eval; then fill in each 'Cause (yours)' line by hand)"""
import json

import pandas as pd

from .common import load_cache, read_jsonl
from .config import DATA_DIR, RESULTS_DIR, RETRIEVAL_CACHE


def hint(r):
    """Automatic first guess only. Read the case and write the real cause yourself."""
    if r.retrieval_failed:
        return "retrieval failed / returned nothing"
    if r.label == 1 and r.s1_exact >= 0.8:
        return "model consistently wrong (confident hallucination), self-consistency cannot catch this"
    if r.label == 1 and r.lp_mean > -0.5:
        return "model confidently wrong at token level"
    if r.label == 0 and r.s1_exact <= 0.4:
        return "model right but unstable across samples (lucky/unsure), or label noise"
    if r.label == 0 and r.contra > 0.5:
        return "retrieved page contradicts or is about a different entity, or label noise"
    return "unclear: check for label noise (valid paraphrase) or wrong retrieved page"


def fmt(r, cache, ev):
    c = cache[r.id]
    e = ev.get(r.question, "").replace("\n", " ")[:300]
    return (
        f"### {r.question}\n"
        f"- gold: {' | '.join(c['gold_aliases'][:3])}\n"
        f"- model answer: {r.greedy_answer!r}   samples: {c['samples']}\n"
        f"- risk: {r.risk:.2f}   label: {int(r.label)}\n"
        f"- S1: s1_embed={r.s1_embed:.2f}, s1_exact={r.s1_exact:.2f} | "
        f"S2: ent={r.ent:.2f}, contra={r.contra:.2f}, retrieval_failed={int(r.retrieval_failed)} | "
        f"S3: lp_mean={r.lp_mean:.2f}, lp_min={r.lp_min:.2f}\n"
        f"- evidence (first 300 chars): {e or '(none)'}\n"
        f"- Auto hint: {hint(r)}\n"
        f"- **Cause (yours):** TODO\n"
    )


def main():
    summary = json.loads((RESULTS_DIR / "summary.json").read_text())
    from .common import canonical_features
    df = pd.read_parquet(DATA_DIR / "features.parquet")
    df["id"] = df.id.astype(str)
    df = canonical_features(df, summary["s2_variant"])
    preds = pd.read_csv(RESULTS_DIR / "test_preds.csv", dtype={"id": str})[["id", "risk"]]
    t = df.merge(preds, on="id")
    cache = {str(r["id"]): r for r in load_cache()}
    ev = {r["question"]: r["evidence"] for r in read_jsonl(RETRIEVAL_CACHE)}

    missed = t[t.label == 1].nsmallest(10, "risk")      # hallucinated, scored LOW risk
    alarms = t[t.label == 0].nlargest(10, "risk")       # correct, scored HIGH risk
    out = ["# Error cases (test set)\n", "## Missed hallucinations (label=1, lowest risk)\n"]
    out += [fmt(r, cache, ev) for r in missed.itertuples()]
    out += ["## False alarms (label=0, highest risk)\n"]
    out += [fmt(r, cache, ev) for r in alarms.itertuples()]
    (RESULTS_DIR / "error_cases.md").write_text("\n".join(out))
    print("wrote results/error_cases.md. Auto hints for the 20 cases:")
    print(pd.Series([hint(r) for r in pd.concat([missed, alarms]).itertuples()]).value_counts().to_string())


if __name__ == "__main__":
    main()
