"""S1: self-consistency. Greedy answer vs 5 sampled answers.
  python -m src.s1_consistency   -> data/s1.parquet + single-signal AUROCs
(S1c, NLI agreement, is optional in the spec and not implemented.)"""
import numpy as np
import pandas as pd
from tqdm import tqdm

from .common import load_cache, signed_auc
from .config import DATA_DIR, EMBED_MODEL
from .data import normalize

_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def s1_features(greedy, samples, embedder=None):
    """Both features: HIGHER = more consistent = more likely CORRECT."""
    embedder = embedder or get_embedder()
    samples = list(samples)
    if not samples:
        return {"s1_embed": 0.0, "s1_exact": 0.0}
    emb = embedder.encode([greedy] + samples, normalize_embeddings=True, convert_to_numpy=True)
    s1_embed = float((emb[1:] @ emb[0]).mean())
    g = normalize(greedy)
    s1_exact = float(np.mean([normalize(s) == g for s in samples])) if g else 0.0
    return {"s1_embed": s1_embed, "s1_exact": s1_exact}


def main():
    rows = load_cache()
    emb = get_embedder()
    df = pd.DataFrame([{"id": r["id"], **s1_features(r["greedy_answer"], r["samples"], emb)} for r in tqdm(rows)])
    df.to_parquet(DATA_DIR / "s1.parquet")
    y = pd.Series({r["id"]: r["label"] for r in rows}).loc[df.id].values
    for c in ["s1_embed", "s1_exact"]:
        a = signed_auc(y, df[c])
        print(f"S1 {c:9s} AUROC (higher = consistent = correct, sign handled): {a:.3f}" + ("   <-- <0.5, CHECK SIGN/DATA" if a < 0.5 else ""))
    print("mean s1_exact:", round(df.s1_exact.mean(), 3), " NaN rows:", int(df.isna().any(axis=1).sum()))


if __name__ == "__main__":
    main()
