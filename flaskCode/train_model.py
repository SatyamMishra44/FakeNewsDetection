"""Train and evaluate the debiased v2 fake-news classifier."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from preprocess import prepare_article

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
MODEL_PATH = BASE_DIR / "news_classifier.joblib"
METRICS_PATH = BASE_DIR / "model_metrics.json"


def load_and_clean_dataset(root_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Load Fake.csv and True.csv, remove empty/duplicate rows, and debias text."""
    fake_raw = pd.read_csv(root_dir / "Fake.csv")
    true_raw = pd.read_csv(root_dir / "True.csv")

    stats: dict[str, int] = {
        "raw_fake_rows": int(len(fake_raw)),
        "raw_true_rows": int(len(true_raw)),
    }

    fake_raw["label"] = 0
    true_raw["label"] = 1

    # Drop rows with empty body text so the classifier trains on full articles
    fake_raw = fake_raw[fake_raw["text"].fillna("").str.strip() != ""].copy()
    true_raw = true_raw[true_raw["text"].fillna("").str.strip() != ""].copy()
    stats["after_empty_filter_fake"] = int(len(fake_raw))
    stats["after_empty_filter_true"] = int(len(true_raw))

    df = pd.concat([true_raw, fake_raw], ignore_index=True)

    # Deduplicate raw body text and title+text before any train/test split
    df["_norm_text"] = df["text"].fillna("").str.strip().str.lower()
    df = df.drop_duplicates(subset=["_norm_text"]).copy()
    df["clean_text"] = [
        prepare_article(t, b) for t, b in zip(df["title"], df["text"])
    ]
    df = df[df["clean_text"].str.split().str.len() >= 10].copy()
    df = df.drop_duplicates(subset=["clean_text"]).reset_index(drop=True)

    stats["dedup_total_rows"] = int(len(df))
    stats["dedup_fake_rows"] = int((df["label"] == 0).sum())
    stats["dedup_true_rows"] = int((df["label"] == 1).sum())
    return df[["clean_text", "label"]], stats


def build_candidates() -> dict[str, Pipeline]:
    """Build candidate text-classification pipelines to benchmark."""
    tfidf_params = dict(
        ngram_range=(1, 2),
        max_features=60000,
        min_df=3,
        max_df=0.85,
        sublinear_tf=True,
        stop_words="english",
    )
    return {
        "tfidf_logreg": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**tfidf_params)),
                ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=42)),
            ]
        ),
        "tfidf_calibrated_linearsvc": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**tfidf_params)),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(C=0.5, random_state=42),
                        cv=3,
                        method="sigmoid",
                    ),
                ),
            ]
        ),
    }


def extract_top_global_terms(pipeline: Pipeline, top_k: int = 15) -> dict[str, list[str]]:
    """Return top global real/fake indicator n-grams for transparency."""
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    feature_names = tfidf.get_feature_names_out()

    if hasattr(clf, "coef_"):
        weights = clf.coef_[0]
    elif hasattr(clf, "calibrated_classifiers_"):
        weights = np.mean(
            [c.estimator.coef_[0] for c in clf.calibrated_classifiers_], axis=0
        )
    else:
        return {"real_indicators": [], "fake_indicators": []}

    top_real_idx = np.argsort(weights)[-top_k:][::-1]
    top_fake_idx = np.argsort(weights)[:top_k]
    return {
        "real_indicators": [str(feature_names[i]) for i in top_real_idx],
        "fake_indicators": [str(feature_names[i]) for i in top_fake_idx],
    }


def main() -> None:
    t0 = time.perf_counter()
    print("Loading and debiasing dataset...")
    df, data_stats = load_and_clean_dataset(ROOT_DIR)
    print(f"Dataset stats: {json.dumps(data_stats, indent=2)}")

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"].values,
        df["label"].values,
        test_size=0.2,
        random_state=42,
        stratify=df["label"].values,
    )

    candidates = build_candidates()
    results = {}
    best_name = None
    best_f1 = -1.0
    best_pipeline = None

    for name, pipe in candidates.items():
        t_start = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_sec = round(time.perf_counter() - t_start, 2)

        probs = pipe.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)

        acc = float(accuracy_score(y_test, preds))
        f1 = float(f1_score(y_test, preds))
        auc = float(roc_auc_score(y_test, probs))
        cm = confusion_matrix(y_test, preds).tolist()

        results[name] = {
            "accuracy": round(acc, 4),
            "f1": round(f1, 4),
            "roc_auc": round(auc, 4),
            "confusion_matrix": cm,
            "train_seconds": train_sec,
        }
        print(f"\n=== {name} ===")
        print(f"Train time: {train_sec}s | Acc: {acc:.4f} | F1: {f1:.4f} | ROC-AUC: {auc:.4f}")
        print(classification_report(y_test, preds, target_names=["Fake", "Real"]))

        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_pipeline = pipe

    assert best_pipeline is not None and best_name is not None
    joblib.dump(best_pipeline, MODEL_PATH, compress=3)
    model_size_mb = round(os.path.getsize(MODEL_PATH) / (1024 * 1024), 2)

    top_terms = extract_top_global_terms(best_pipeline, top_k=15)
    print("\nTop global Real indicators:", top_terms["real_indicators"])
    print("Top global Fake indicators:", top_terms["fake_indicators"])

    metrics_payload = {
        "selected_model": best_name,
        "model_file": MODEL_PATH.name,
        "model_size_mb": model_size_mb,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "dataset_stats": data_stats,
        "benchmark": results,
        "selected_metrics": results[best_name],
        "top_global_terms": top_terms,
        "total_pipeline_seconds": round(time.perf_counter() - t0, 2),
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\nSaved best model ({best_name}, {model_size_mb} MB) to {MODEL_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
