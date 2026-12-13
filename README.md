# Fake News Detector v2 — Style Analysis + Live News Verification

A full-stack news credibility analyzer combining a **debiased TF-IDF ML style classifier** (`2.06 MB`), **safe article URL extraction**, and **live news corroboration** against major outlets.

---

## Architecture

```mermaid
flowchart LR
    UI["React + Vite Frontend<br/>(Text / URL / Live Check)"] --> API["Flask + Waitress API (:8080)"]
    API -->|"POST /api/extract-url"| URL["url_extractor.py<br/>SSRF check + BeautifulSoup + domain tier"]
    API -->|"POST /api/predict"| ML["news_classifier.joblib (2.06 MB)<br/>Shared preprocess.py + TF-IDF + Calibrated LinearSVC"]
    API -->|"POST /api/verify"| VER["verifier.py<br/>Google News RSS + 5-min TTL cache + debunk/negation checks"]
```

---

## Key Features

* **Debiased Linguistic Style Classifier (`flaskCode/train_model.py`):**
  * Deduplicates `Fake.csv` and `True.csv` and drops empty-body rows *before* splitting (`44,898` raw → `38,602` unique articles).
  * Strips wire datelines (`WASHINGTON (Reuters) -`), publisher leakage tokens, URLs, and split-contraction scraping artifacts (`didn t` → `didnt`) via one shared `preprocess.py` module.
  * Returns calibrated probabilities, an **Uncertain** zone for short (`< 8` words) or mixed-signal (`35%–65%`) inputs, and **per-article phrase explanations**.
* **Live News Verification (`flaskCode/verifier.py`):**
  * Cross-checks headlines or article leads against live news search results (no paid API key required) with a 5-minute TTL cache.
  * Detects major outlets (`BBC`, `Reuters`, `AP`, `CBC`, `DW`, `The Hindu`, etc.), fact-check debunks, and negation mismatches.
* **Safe URL Extraction (`flaskCode/url_extractor.py`):**
  * Validates public `http`/`https` URLs (blocks localhost & private IPs), extracts title + article body with `BeautifulSoup`, and flags known satire/low-credibility domains.

---

## Benchmarks (Clean Deduplicated Test Split — 7,721 Articles)

| Model | Accuracy | F1 Score | ROC-AUC | Artifact Size |
| :--- | :---: | :---: | :---: | :---: |
| **`tfidf_calibrated_linearsvc` (Selected)** | **98.98%** | **0.9907** | **0.9995** | **2.06 MB** |
| `tfidf_logreg` | 98.58% | 0.9871 | 0.9992 | — |

*(Replaces the legacy v1 `280 MB` LSTM `model.h5`.)*

---

## Project Structure

```text
AI_Project/
├── Fake.csv / True.csv              # Training datasets (ISOT)
├── Fraudnews_detection-final.ipynb  # Original exploratory notebook
├── flaskCode/
│   ├── app.py                       # Flask + Waitress REST API
│   ├── preprocess.py                # Shared text normalization & debiasing
│   ├── train_model.py               # Deduplicated training & benchmarking script
│   ├── verifier.py                  # Live RSS news corroboration + TTL cache
│   ├── url_extractor.py             # Safe URL scraper + domain reputation check
│   ├── news_classifier.joblib       # Trained v2 model (2.06 MB)
│   ├── model_metrics.json           # Evaluation metrics & dataset stats
│   ├── test_app.py                  # Unit & API tests (unittest)
│   └── requirements.txt             # Python dependencies
└── News_Prediction/                 # React + Vite frontend
    ├── src/App.jsx
    ├── src/App.css
    └── package.json
```

---

## Local Setup & Usage

### 1. Backend (Flask API)
```powershell
cd flaskCode
pip install -r requirements.txt
py app.py
```
*(Optional — retrain the model from the repo root: `py flaskCode/train_model.py`)*

### 2. Frontend (React + Vite)
```powershell
cd News_Prediction
npm install
npm run dev
```
Open the Vite URL shown in your terminal (usually `http://localhost:5173`).

### 3. Run Automated Tests
```powershell
py -m unittest -v flaskCode/test_app.py
```

---

## API Endpoints

* `GET /api/health` — Returns model status, artifact size, and benchmark metrics.
* `POST /api/predict` — Body: `{"news": "...", "verify_live": false}` → Returns style verdict, calibrated probabilities, warnings, and influential phrases.
* `POST /api/verify` — Body: `{"news": "..."}` → Returns live news corroboration status and matched articles.
* `POST /api/extract-url` — Body: `{"url": "https://..."}` → Extracts article headline/body and classifies domain reputation.

---

## Known Limitations
* The offline style classifier is trained on 2015–2017 US political news (`Fake.csv` / `True.csv`), so it evaluates **writing style**, not real-world facts—always rely on the **Live News Verification** panel for current events and short claims.
* Sites requiring heavy client-side JavaScript rendering or blocking automated requests may not extract via `/api/extract-url`; paste the article text directly in those cases.
