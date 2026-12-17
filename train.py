"""Train and evaluate the model on the economic-fraud subset of Kaggle ISOT."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from core import DATASET, FAKE_MIN, MIN_WORDS, REAL_MAX, clean, scope, screen, terms


def train(data_dir, output_dir):
    rows = []
    for filename, label in (("True.csv", 0), ("Fake.csv", 1)):
        frame = pd.read_csv(data_dir / filename, usecols=["title", "text"]).fillna("")
        headline = frame["title"].map(clean)
        body = frame["text"].map(clean)
        full = (headline + " " + body).str.strip()
        keep = full.str.split().str.len().ge(MIN_WORDS) & full.map(scope)
        rows.append(pd.DataFrame({"headline": headline[keep], "text": full[keep], "label": label}))
    subset = pd.concat(rows, ignore_index=True)
    subset = subset[~subset["text"].isin(subset.loc[subset.groupby("text")["label"].transform("nunique") > 1, "text"])]
    subset = subset.drop_duplicates("text")
    # Group articles with the same normalized headline in the same split.
    subset["group"] = subset["headline"].where(subset["headline"] != "", subset["text"])
    group_labels = subset.groupby("group")["label"].agg(["first", "nunique"])
    group_labels = group_labels[group_labels["nunique"] == 1]
    subset = subset[subset["group"].isin(group_labels.index)]
    if group_labels["first"].value_counts().reindex([0, 1], fill_value=0).min() < 10:
        raise ValueError("Too few economic-fraud article groups in one class")
    train_groups, test_groups = train_test_split(
        group_labels.index, stratify=group_labels["first"], test_size=0.20, random_state=42
    )
    training = subset[subset["group"].isin(train_groups)]
    testing = subset[subset["group"].isin(test_groups)]
    vectorizer = TfidfVectorizer(analyzer=terms, sublinear_tf=True, min_df=3, max_features=50_000)
    train_x = vectorizer.fit_transform(training["text"])
    test_x = vectorizer.transform(testing["text"])
    classifier = LogisticRegression(max_iter=1000, random_state=42)
    classifier.fit(train_x, training["label"])
    probabilities = classifier.predict_proba(test_x)[:, 1]
    expected = testing["label"]
    decisions = probabilities >= 0.50
    covered = ((probabilities <= REAL_MAX) | (probabilities >= FAKE_MIN)) & (test_x.getnnz(axis=1) > 0)
    scored = test_x.getnnz(axis=1) > 0
    metrics = {
        "dataset": DATASET,
        "training_environment": "Kaggle" if Path("/kaggle/working").is_dir() else "local",
        "train_rows": len(training),
        "test_rows": len(testing),
        "class_support_test": {str(k): int(v) for k, v in expected.value_counts().items()},
        "accuracy": float(accuracy_score(expected, decisions)),
        "fake_f1": float(f1_score(expected, decisions, zero_division=0)),
        "roc_auc": float(roc_auc_score(expected, probabilities)),
        "coverage": float(covered.mean()),
        "no_features": int((~scored).sum()),
        "covered_accuracy": float(accuracy_score(expected[covered], decisions[covered])) if covered.any() else None,
        "confusion_matrix_real_fake": confusion_matrix(expected, decisions, labels=[0, 1]).tolist(),
        "fitted_features": len(vectorizer.vocabulary_),
    }
    model = {
        "format": 1,
        "vocabulary": {term: int(j) for term, j in vectorizer.vocabulary_.items()},
        "idf": vectorizer.idf_.tolist(),
        "coef": classifier.coef_[0].tolist(),
        "intercept": float(classifier.intercept_[0]),
    }
    for text, expected_p, has_terms in zip(testing["text"].head(20), probabilities[:20], scored[:20]):
        _, actual = screen(model, "", text)
        if has_terms:
            if actual is None or not np.isclose(actual, expected_p, atol=1e-10, rtol=0):
                raise RuntimeError("Portable inference differs from the fitted pipeline")
        elif actual is not None:
            raise RuntimeError("The portable predictor must abstain for an empty vector")

    output_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(output_dir / "model.json.gz", "wt", encoding="utf-8") as file:
        json.dump(model, file, separators=(",", ":"))
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    train(args.data_dir, args.output_dir)
