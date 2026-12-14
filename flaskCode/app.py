"""Flask inference API for the debiased v2 fake-news detector."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS

from preprocess import clean_text
from url_extractor import extract_article_from_url
from verifier import verify_claim_live

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "news_classifier.joblib"
METRICS_PATH = BASE_DIR / "model_metrics.json"

REAL_THRESHOLD = 0.65
FAKE_THRESHOLD = 0.35
MIN_RELIABLE_WORDS = 8
SHORT_WARNING_WORDS = 20

app = Flask(__name__)
CORS(app)

_model = None
_metrics: dict[str, Any] = {}


def load_artifacts() -> tuple[Any, dict[str, Any]]:
    """Load the trained classification pipeline and evaluation metrics once."""
    global _model, _metrics
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained model not found at {MODEL_PATH}. Run train_model.py first."
            )
        _model = joblib.load(MODEL_PATH)
    if not _metrics and METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            _metrics = json.load(f)
    return _model, _metrics


def _get_linear_weights(clf: Any) -> np.ndarray | None:
    """Extract linear coefficients from LogisticRegression or CalibratedClassifierCV."""
    if hasattr(clf, "coef_"):
        return clf.coef_[0]
    if hasattr(clf, "calibrated_classifiers_"):
        coefs = [
            c.estimator.coef_[0]
            for c in clf.calibrated_classifiers_
            if hasattr(getattr(c, "estimator", None), "coef_")
        ]
        if coefs:
            return np.mean(coefs, axis=0)
    return None


def extract_input_signals(
    pipeline: Any, cleaned_text: str, top_k: int = 5
) -> dict[str, list[dict[str, float | str]]]:
    """Return top n-grams in the submitted text pushing toward Real vs. Fake."""
    tfidf = pipeline.named_steps.get("tfidf")
    clf = pipeline.named_steps.get("clf")
    if tfidf is None or clf is None:
        return {"real": [], "fake": []}

    weights = _get_linear_weights(clf)
    if weights is None:
        return {"real": [], "fake": []}

    vec = tfidf.transform([cleaned_text])
    indices = vec.nonzero()[1]
    if len(indices) == 0:
        return {"real": [], "fake": []}

    feature_names = tfidf.get_feature_names_out()
    contributions = [
        (str(feature_names[idx]), float(vec[0, idx] * weights[idx]))
        for idx in indices
    ]

    real_signals = sorted(
        [(term, score) for term, score in contributions if score > 0],
        key=lambda item: item[1],
        reverse=True,
    )[:top_k]
    fake_signals = sorted(
        [(term, abs(score)) for term, score in contributions if score < 0],
        key=lambda item: item[1],
        reverse=True,
    )[:top_k]

    return {
        "real": [{"term": t, "weight": round(w, 4)} for t, w in real_signals],
        "fake": [{"term": t, "weight": round(w, 4)} for t, w in fake_signals],
    }


def classify_text(raw_text: str) -> dict[str, Any]:
    """Run shared preprocessing, probability prediction, and explanation extraction."""
    model, _ = load_artifacts()
    cleaned = clean_text(raw_text)
    words = cleaned.split()
    word_count = len(words)

    if word_count == 0:
        raise ValueError("Input contains no analyzable words after cleaning.")

    probs = model.predict_proba([cleaned])[0]
    fake_prob = float(probs[0])
    real_prob = float(probs[1])
    confidence = max(real_prob, fake_prob)

    warning = None
    if word_count < MIN_RELIABLE_WORDS:
        result = "Uncertain"
        status = "Uncertain — Text Too Short"
        warning = (
            f"Only {word_count} words provided. Style-based detection needs at least "
            f"{MIN_RELIABLE_WORDS} words (ideally a full paragraph or article) to classify reliably."
        )
    elif real_prob >= REAL_THRESHOLD:
        result = "Real"
        status = "Likely Real"
    elif real_prob <= FAKE_THRESHOLD:
        result = "Fake"
        status = "Likely Fake"
    else:
        result = "Uncertain"
        status = "Uncertain — Mixed Signals"

    if warning is None and word_count < SHORT_WARNING_WORDS:
        warning = (
            f"Short snippet ({word_count} words). For best accuracy, paste the full article body."
        )

    return {
        "result": result,
        "status": status,
        "confidence": round(confidence, 4),
        "probabilities": {
            "real": round(real_prob, 4),
            "fake": round(fake_prob, 4),
        },
        "word_count": word_count,
        "warning": warning,
        "signals": extract_input_signals(model, cleaned, top_k=5),
    }


@app.route("/", methods=["GET"])
def root():
    """Root landing response for deployment health probes and browser checks."""
    return jsonify(
        {
            "service": "Fake News Detector v2 API",
            "status": "ok",
            "endpoints": ["/api/health", "/api/predict", "/api/verify", "/api/extract-url"],
        }
    )


@app.route("/api/health", methods=["GET"])
def health():
    """Healthcheck and model metadata endpoint."""
    _, metrics = load_artifacts()
    return jsonify(
        {
            "status": "ok",
            "model_loaded": True,
            "selected_model": metrics.get("selected_model"),
            "model_size_mb": metrics.get("model_size_mb"),
            "metrics": metrics.get("selected_metrics"),
            "dataset_stats": metrics.get("dataset_stats"),
        }
    )


@app.route("/api/predict", methods=["POST"])
def predict():
    """Predict whether submitted news text is likely Real, Fake, or Uncertain."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("news"), str):
        return jsonify({"error": "Request JSON must include a 'news' text string."}), 400

    news_text = data["news"].strip()
    if not news_text:
        return jsonify({"error": "Please enter some news text to analyze."}), 400

    try:
        payload = classify_text(news_text)
        if data.get("verify_live") is True:
            payload["verification"] = verify_claim_live(news_text)
        return jsonify(payload)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/verify", methods=["POST"])
def verify():
    """Cross-check submitted headline or article text against live news sources."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("news"), str):
        return jsonify({"error": "Request JSON must include a 'news' text string."}), 400

    news_text = data["news"].strip()
    if not news_text:
        return jsonify({"error": "Please enter some news text to verify."}), 400

    return jsonify(verify_claim_live(news_text))


@app.route("/api/extract-url", methods=["POST"])
def extract_url():
    """Fetch and extract article title/body and domain tier from a public news URL."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("url"), str):
        return jsonify({"error": "Request JSON must include a 'url' string."}), 400

    url = data["url"].strip()
    if not url:
        return jsonify({"error": "Please enter a news article URL."}), 400

    try:
        return jsonify(extract_article_from_url(url))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Failed to fetch URL ({type(exc).__name__})."}), 502


if __name__ == "__main__":
    load_artifacts()
    port = int(os.environ.get("PORT", 8080))
    try:
        from waitress import serve

        print(f"Starting Waitress server on http://0.0.0.0:{port}")
        serve(app, host="0.0.0.0", port=port)
    except ImportError:
        app.run(host="0.0.0.0", port=port, debug=False)
