"""M7 test: detector.build_row on 5 TRAIN rows must reproduce features.parquet and the combiner's risk.
Generation is stochastic, so we replay the CACHED greedy/samples/logprobs; this validates feature code,
column order and the saved combiner, not the sampler.   python -m tests.test_consistency"""
import json

import joblib
import numpy as np
import pandas as pd

from src.common import FEATURES, canonical_features, load_cache
from src.config import DATA_DIR, RESULTS_DIR
from src.detector import build_row
from src.s1_consistency import get_embedder
from src.s2_retrieval_nli import S2Scorer


def main():
    bundle = joblib.load(RESULTS_DIR / "combiner.joblib")
    assert bundle["features"] == FEATURES, "saved feature order differs from FEATURES"
    df = canonical_features(pd.read_parquet(DATA_DIR / "features.parquet"), bundle["s2_variant"])
    df["id"] = df.id.astype(str)
    train_ids = json.loads((DATA_DIR / "split.json").read_text())["train"]
    pick = pd.Series(train_ids).sample(5, random_state=0).tolist()
    cache = {str(r["id"]): r for r in load_cache()}
    emb, s2 = get_embedder(), S2Scorer()
    for i in pick:
        r = cache[i]
        row, _ = build_row(r["question"], r["greedy_answer"], r["samples"], r["token_logprobs"], emb, s2, bundle["s2_variant"])
        stored = df[df.id == i].iloc[0]
        for c in FEATURES:
            assert np.isclose(row[c], stored[c], atol=1e-4), f"{c} mismatch for {i}: {row[c]} vs {stored[c]}"
        X_live = pd.DataFrame([row], columns=bundle["features"])
        X_old = pd.DataFrame([stored[FEATURES].astype(float)], columns=FEATURES)
        assert np.isclose(bundle["pipeline"].predict_proba(X_live)[0, 1], bundle["pipeline"].predict_proba(X_old)[0, 1], atol=1e-4)
    print("PASS: 5 train rows match stored features and combiner risk")


if __name__ == "__main__":
    main()
