"""M5: split, combiner, ablation with bootstrap CIs, plots. python -m src.train_eval
Discipline: split by id once (saved) -> fit on train -> pick C and S2 template on val -> test scored once."""
import json

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import FEATURES, S1_COLS, S2_COLS, S3_COLS, bootstrap_ci, canonical_features
from .config import DATA_DIR, RESULTS_DIR, SEED

CS = [0.01, 0.1, 1, 10]
CONFIGS = {
    "S1 only": S1_COLS, "S2 only": S2_COLS, "S3 only": S3_COLS,
    "S1+S2": S1_COLS + S2_COLS, "S1+S3": S1_COLS + S3_COLS, "S2+S3": S2_COLS + S3_COLS,
    "All three": FEATURES,
}
# raw single features: direction -1 = high means correct (negate), +1 = high means hallucinated
RAW = {"s1_embed": -1, "s1_exact": -1, "ent": -1, "contra": +1, "lp_mean": -1, "lp_min": -1}


def make_split(df):
    path = DATA_DIR / "split.json"
    if path.exists():
        return json.loads(path.read_text())
    ids = np.asarray(df.id.astype(str).tolist(), dtype=object)  # plain numpy: arrow-backed columns break sklearn indexing
    tr, tmp = train_test_split(ids, test_size=0.30, stratify=df.label.to_numpy(), random_state=SEED)
    ytmp = df.set_index("id").loc[tmp, "label"].values
    va, te = train_test_split(tmp, test_size=0.50, stratify=ytmp, random_state=SEED)
    split = {"train": list(map(str, tr)), "val": list(map(str, va)), "test": list(map(str, te))}
    path.write_text(json.dumps(split))
    return split


def fit_best(cols, tr, va):
    """Fit on train, choose C on val only."""
    best = None
    for C in CS:
        pipe = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))
        pipe.fit(tr[cols], tr.label)
        v = roc_auc_score(va.label, pipe.predict_proba(va[cols])[:, 1])
        if best is None or v > best["val_auc"]:
            best = {"pipe": pipe, "C": C, "val_auc": v,
                    "train_auc": roc_auc_score(tr.label, pipe.predict_proba(tr[cols])[:, 1])}
    return best


def main():
    df = pd.read_parquet(DATA_DIR / "features.parquet")
    df["id"] = df.id.astype(str)
    split = make_split(df)
    part = {k: df[df.id.isin(set(v))] for k, v in split.items()}
    tr, va = part["train"], part["val"]
    print(f"split sizes train/val/test: {len(tr)}/{len(va)}/{len(part['test'])}   prevalence: {df.label.mean():.3f}")

    # --- choose S2 claim template (v1 'q a' vs v2 'The answer to...') on VAL only
    var_val = {}
    for v in ("v1", "v2"):
        cols = [f"ent_{v}", f"contra_{v}", f"neutral_{v}", "retrieval_failed"]
        var_val[v] = fit_best(cols, tr, va)["val_auc"]
    variant = max(var_val, key=var_val.get)
    print(f"S2 template val AUROC: {var_val} -> using {variant}")
    df = canonical_features(df, variant)
    part = {k: df[df.id.isin(set(v))] for k, v in split.items()}
    tr, va, te = part["train"], part["val"], part["test"]

    # --- sign sanity on VAL, before the test set is ever looked at
    print("\nraw single-feature AUROC on VAL (sign handled):")
    for c, d in RAW.items():
        a = roc_auc_score(va.label, d * va[c])
        print(f"  {c:9s} {a:.3f}" + ("   <-- <0.5: sign flipped or bug" if a < 0.5 else ""))

    # --- fit every config (train), pick C (val)
    fits = {name: fit_best(cols, tr, va) for name, cols in CONFIGS.items()}
    gbm = GradientBoostingClassifier(random_state=SEED).fit(tr[FEATURES], tr.label)  # optional, untuned

    # ================= TEST SET: touched once, below this line =================
    y = te.label.values
    rows, scores = [], {}
    for name, cols in CONFIGS.items():
        p = fits[name]["pipe"].predict_proba(te[cols])[:, 1]
        scores[name] = p
        lo, hi = bootstrap_ci(y, p)
        rows.append({"type": "model", "config": name, "auc": roc_auc_score(y, p), "ci_low": lo, "ci_high": hi,
                     "C": fits[name]["C"], "val_auc": fits[name]["val_auc"], "train_auc": fits[name]["train_auc"]})
    base = -te.lp_mean.values  # baseline: no learning, low mean logprob = risky
    lo, hi = bootstrap_ci(y, base)
    rows.append({"type": "baseline", "config": "Baseline: -lp_mean", "auc": roc_auc_score(y, base), "ci_low": lo, "ci_high": hi})
    pg = gbm.predict_proba(te[FEATURES])[:, 1]
    lo, hi = bootstrap_ci(y, pg)
    rows.append({"type": "optional", "config": "All three (GBM, untuned)", "auc": roc_auc_score(y, pg), "ci_low": lo, "ci_high": hi})
    for c, d in RAW.items():
        s = d * te[c].values
        lo, hi = bootstrap_ci(y, s)
        rows.append({"type": "raw", "config": f"raw {c}", "auc": roc_auc_score(y, s), "ci_low": lo, "ci_high": hi})
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / "ablation.csv", index=False)

    md = ["| Config | AUROC | 95% CI |", "|---|---|---|"]
    for r in rows:
        md.append(f"| {r['config']} | {r['auc']:.3f} | [{r['ci_low']:.3f}, {r['ci_high']:.3f}] |")
    (RESULTS_DIR / "ablation.md").write_text("\n".join(md) + "\n")
    print("\n" + "\n".join(md))

    # --- sanity checks from the spec
    m = res[res.type == "model"].set_index("config")
    best_single = m.loc[["S1 only", "S2 only", "S3 only"]].auc.idxmax()
    print(f"\nbest single signal: {best_single} ({m.loc[best_single, 'auc']:.3f})")
    if m.loc["All three", "auc"] < m.loc[best_single, "ci_low"]:
        print("WARNING: combined is BELOW the best single signal's CI -> redundancy or a bug, investigate")
    gap = m.loc["All three", "train_auc"] - m.loc["All three", "auc"]
    print(f"train-test AUROC gap (All): {gap:.3f}" + ("   WARNING: > 0.05, overfitting or leakage" if gap > 0.05 else ""))

    # --- precision@k, summary, predictions for error analysis
    risk = scores["All three"]
    order = np.argsort(-risk)
    summary = {"s2_variant": variant, "n_test": int(len(te)), "test_prevalence": float(y.mean()),
               "p_at_50": float(y[order[:50]].mean()), "p_at_100": float(y[order[:100]].mean()),
               "C_all": fits["All three"]["C"]}
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)
    pd.DataFrame({"id": te.id.values, "label": y, "risk": risk}).to_csv(RESULTS_DIR / "test_preds.csv", index=False)

    # --- plots
    plt.figure(figsize=(6, 5))
    for name in ["S1 only", "S2 only", "S3 only", "All three"]:
        fpr, tpr, _ = roc_curve(y, scores[name])
        plt.plot(fpr, tpr, lw=2.5 if name == "All three" else 1.3, label=f"{name} ({roc_auc_score(y, scores[name]):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("ROC (test)"); plt.legend()
    plt.tight_layout(); plt.savefig(RESULTS_DIR / "roc.png", dpi=150); plt.close()

    pr, rc, _ = precision_recall_curve(y, risk)
    plt.figure(figsize=(6, 5))
    plt.plot(rc, pr, lw=2); plt.axhline(y.mean(), color="k", ls="--", lw=0.8, label=f"prevalence {y.mean():.2f}")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("PR curve, All three (test)"); plt.legend()
    plt.tight_layout(); plt.savefig(RESULTS_DIR / "pr.png", dpi=150); plt.close()

    final = fits["All three"]["pipe"]
    coef = pd.Series(final[-1].coef_[0], index=FEATURES)
    coef.to_csv(RESULTS_DIR / "coefs.csv", header=["coef"])
    print("\nstandardized coefficients (positive = raises hallucination risk):\n", coef.round(3).to_string())
    plt.figure(figsize=(7, 4))
    coef.plot.barh(color=["#c0392b" if v > 0 else "#2471a3" for v in coef])
    plt.axvline(0, color="k", lw=0.8); plt.xlabel("coefficient (standardized features)")
    plt.title("Combiner coefficients"); plt.tight_layout(); plt.savefig(RESULTS_DIR / "coefs.png", dpi=150); plt.close()

    joblib.dump({"pipeline": final, "features": FEATURES, "s2_variant": variant, "C": fits["All three"]["C"]},
                RESULTS_DIR / "combiner.joblib")
    print("saved combiner.joblib, ablation.csv/.md, roc.png, pr.png, coefs.png, test_preds.csv")


if __name__ == "__main__":
    main()
