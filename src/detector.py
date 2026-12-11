"""Demo scorer. build_row() is the SINGLE place where signal outputs become the model's feature vector,
and it is also what tests/test_consistency.py checks against features.parquet."""
import joblib
import pandas as pd

from .config import N_SAMPLES, RESULTS_DIR
from .s1_consistency import get_embedder, s1_features
from .s2_retrieval_nli import S2Scorer
from .s3_logprob import s3_features


def build_row(question, greedy, samples, token_logprobs, embedder, s2, variant):
    f1 = s1_features(greedy, samples, embedder)
    f2 = s2.features(question, greedy)
    f3 = s3_features(token_logprobs)
    row = {
        "s1_embed": f1["s1_embed"], "s1_exact": f1["s1_exact"],
        "ent": f2[f"ent_{variant}"], "contra": f2[f"contra_{variant}"], "neutral": f2[f"neutral_{variant}"],
        "retrieval_failed": f2["retrieval_failed"],
        "lp_mean": f3["lp_mean"], "lp_min": f3["lp_min"],
    }
    return row, f2["evidence"]


class Detector:
    def __init__(self, combiner_path=RESULTS_DIR / "combiner.joblib", n_samples=N_SAMPLES):
        from .generate import load_model  # heavy import kept lazy so tests don't need it
        bundle = joblib.load(combiner_path)
        self.pipe, self.features, self.variant = bundle["pipeline"], bundle["features"], bundle["s2_variant"]
        self.tok, self.model, self.stop_ids = load_model()
        self.embedder, self.s2 = get_embedder(), S2Scorer()
        # NOTE: the combiner was trained with N_SAMPLES=5. Fewer samples (faster demo) shifts s1_exact's
        # granularity a little; the risk score is still usable but no longer exactly the evaluated one.
        self.n_samples = n_samples

    def score(self, question):
        from .generate import generate_one
        greedy, lps, samples = generate_one(self.tok, self.model, self.stop_ids, question, n_samples=self.n_samples)
        row, evidence = build_row(question, greedy, samples, lps, self.embedder, self.s2, self.variant)
        X = pd.DataFrame([row], columns=self.features)  # column order always comes from the saved list
        risk = float(self.pipe.predict_proba(X)[0, 1])
        return {"answer": greedy, "risk": risk, "evidence": evidence or "no evidence found",
                "samples": samples, "signals": row}
