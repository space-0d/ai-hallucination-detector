"""S3: the model's own confidence while writing the greedy answer.
  python -m src.s3_logprob   -> data/s3.parquet + single-signal AUROCs"""
import math

import numpy as np
import pandas as pd

from .common import load_cache, signed_auc
from .config import DATA_DIR

FLOOR = -20.0  # clip -inf/NaN/very negative values; an EMPTY answer also gets FLOOR (= zero confidence)


def s3_features(token_logprobs):
    v = [FLOOR if not math.isfinite(x) else max(x, FLOOR) for x in token_logprobs]
    if not v:
        return {"lp_mean": FLOOR, "lp_min": FLOOR, "lp_first": FLOOR, "answer_len": 0}
    return {"lp_mean": float(np.mean(v)), "lp_min": float(np.min(v)), "lp_first": float(v[0]), "answer_len": len(v)}


def main():
    rows = load_cache()
    df = pd.DataFrame([{"id": r["id"], **s3_features(r["token_logprobs"])} for r in rows])
    df.to_parquet(DATA_DIR / "s3.parquet")
    y = pd.Series({r["id"]: r["label"] for r in rows}).loc[df.id].values
    print(f"rows: {len(df)}  hallucination rate: {y.mean():.3f}")
    for c in ["lp_mean", "lp_min", "lp_first"]:
        a = signed_auc(y, df[c])
        print(f"S3 {c:9s} AUROC (higher logprob = correct, sign handled): {a:.3f}" + ("   <-- <0.5, CHECK SIGN/DATA" if a < 0.5 else ""))
    print("NaN rows:", int(df[["lp_mean", "lp_min", "lp_first"]].isna().any(axis=1).sum()))


if __name__ == "__main__":
    main()
