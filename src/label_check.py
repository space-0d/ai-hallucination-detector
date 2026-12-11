"""M1 report + 50-label hand check.
  python -m src.label_check            # prints stats, writes results/label_check.csv
  python -m src.label_check --score    # after you fill human_label, prints error rate"""
import argparse
import json
import math

import pandas as pd

from .config import CACHE, LABEL_CSV, SEED


def load():
    with open(CACHE) as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])


def stats(df):
    n = len(df)
    nan_rows = df.token_logprobs.apply(
        lambda x: len(x) == 0 or any(math.isnan(v) or math.isinf(v) for v in x)
    ).sum()
    empty = (df.greedy_answer.str.strip() == "").sum()
    print(f"rows: {n}")
    print(f"hallucination rate: {df.label.mean():.3f}  (target 0.30-0.60)")
    print(f"empty greedy answers: {empty}")
    print(f"rows with empty/NaN/inf logprobs: {nan_rows}")
    print(f"mean answer length (tokens): {df.token_logprobs.apply(len).mean():.1f}")
    print(f"avg distinct samples per question: {df.samples.apply(lambda s: len(set(s))).mean():.2f} / 5")


def make_sheet(df):
    s = df.sample(50, random_state=SEED)
    sheet = pd.DataFrame({
        "id": s.id,
        "question": s.question,
        "gold": s.gold_aliases.apply(lambda a: " | ".join(a[:4])),
        "model_answer": s.greedy_answer,
        "auto_label": s.label,
        "human_label": "",  # YOU fill: 0 = answer is actually correct, 1 = actually wrong
    })
    sheet.to_csv(LABEL_CSV, index=False)
    print(f"\nWrote {LABEL_CSV}. Fill human_label (0/1) for all 50 rows, then run with --score")


def score():
    s = pd.read_csv(LABEL_CSV)
    s = s[s.human_label.astype(str).str.strip().isin(["0", "1", "0.0", "1.0"])]
    s["human_label"] = s.human_label.astype(float).astype(int)
    wrong = s[s.auto_label != s.human_label]
    print(f"checked: {len(s)}  label errors: {len(wrong)}  error rate: {len(wrong)/len(s):.1%}")
    print("auto=1 but human=0 (false 'hallucinated', e.g. paraphrase):", ((s.auto_label == 1) & (s.human_label == 0)).sum())
    print("auto=0 but human=1 (false 'correct', accidental alias match):", ((s.auto_label == 0) & (s.human_label == 1)).sum())
    print("\nMislabeled rows:")
    print(wrong[["question", "gold", "model_answer", "auto_label", "human_label"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", action="store_true")
    if ap.parse_args().score:
        score()
    else:
        df = load()
        stats(df)
        make_sheet(df)
