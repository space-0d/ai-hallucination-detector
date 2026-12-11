"""Merge cache + s1 + s2 + s3 -> data/features.parquet.   python -m src.build_features"""
import pandas as pd

from .common import FEATURES, load_cache
from .config import DATA_DIR


def main():
    rows = load_cache()
    base = pd.DataFrame([{"id": r["id"], "question": r["question"], "greedy_answer": r["greedy_answer"],
                          "label": r["label"]} for r in rows])
    s1, s2, s3 = (pd.read_parquet(DATA_DIR / f"{n}.parquet") for n in ("s1", "s2", "s3"))
    df = base.merge(s1, on="id", validate="1:1").merge(s2, on="id", validate="1:1").merge(s3, on="id", validate="1:1")
    assert len(df) == len(base), "row count changed in merge"
    num = df.drop(columns=["id", "question", "greedy_answer"])
    assert not num.isna().any().any(), "NaNs in features: " + str(num.columns[num.isna().any()].tolist())
    df.to_parquet(DATA_DIR / "features.parquet")
    print(f"features.parquet: {df.shape}, prevalence {df.label.mean():.3f}")
    print("final feature order (needs v1/v2 -> ent/contra/neutral mapping in train_eval):", FEATURES)


if __name__ == "__main__":
    main()
