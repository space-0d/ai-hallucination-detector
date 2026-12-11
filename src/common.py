import json

import numpy as np
from sklearn.metrics import roc_auc_score

from .config import CACHE, SEED

S1_COLS = ["s1_embed", "s1_exact"]
S2_COLS = ["ent", "contra", "neutral", "retrieval_failed"]
S3_COLS = ["lp_mean", "lp_min"]
# ORDER MATTERS: saved with the combiner and used by the demo. Never build X without this list.
FEATURES = S1_COLS + S2_COLS + S3_COLS


def read_jsonl(path):
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_cache():
    return read_jsonl(CACHE)


def signed_auc(y, x_high_means_correct):
    """y: 1 = hallucinated. Features like consistency/entailment/logprob are HIGH when
    correct, so negate them before scoring against label 1."""
    return roc_auc_score(y, -np.asarray(x_high_means_correct, dtype=float))


def bootstrap_ci(y, score, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    y, score = np.asarray(y), np.asarray(score)
    aucs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        aucs.append(roc_auc_score(y[i], score[i]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float(lo), float(hi)


def canonical_features(df, variant):
    """Map the chosen S2 claim-template variant (v1/v2) onto the canonical ent/contra/neutral columns."""
    df = df.copy()
    for c in ("ent", "contra", "neutral"):
        df[c] = df[f"{c}_{variant}"]
    return df
