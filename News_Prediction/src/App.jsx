import { useEffect, useState } from 'react';
import './App.css';

const API_BASE = (import.meta.env.VITE_API_URL || 'http://localhost:8080').replace(/\/+$/, '');

const SAMPLE_ARTICLES = [
  {
    label: 'Live News Headline',
    text: 'Canada and India will cut or eliminate most bilateral tariffs, Carney says',
  },
  {
    label: 'Formal News Style',
    text: 'The Senate Finance Committee voted on Tuesday to advance a bipartisan infrastructure funding bill after several months of negotiations. Committee members said the measure aims to modernize regional transit networks and water systems while requiring annual audits from participating states.',
  },
  {
    label: 'Sensational / Clickbait Style',
    text: 'BREAKING SHOCKING REPORT: They don\'t want you to see what just happened behind closed doors! Share this right now before the mainstream media deletes everything and hides the truth from hardworking Americans!',
  },
  {
    label: 'Short Claim Test',
    text: 'Modi lost the election',
  },
];

function getVerifyBadgeClass(status) {
  if (status === 'Corroborated') return 'corroborated';
  if (status === 'Disputed') return 'disputed';
  if (status === 'Partial Match') return 'partial';
  return 'unverified';
}

function App() {
  const [inputMode, setInputMode] = useState('text');
  const [newsText, setNewsText] = useState('');
  const [articleUrl, setArticleUrl] = useState('');
  const [urlInfo, setUrlInfo] = useState(null);
  const [verifyLive, setVerifyLive] = useState(true);
  const [analysis, setAnalysis] = useState(null);
  const [verification, setVerification] = useState(null);
  const [verifying, setVerifying] = useState(false);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [health, setHealth] = useState(null);

  useEffect(() => {
    let active = true;
    fetch(`${API_BASE}/api/health`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (active && data) setHealth(data);
      })
      .catch(() => {
        // Backend may not be running yet; keep UI functional
      });
    return () => {
      active = false;
    };
  }, []);

  const wordCount = newsText.trim() ? newsText.trim().split(/\s+/).length : 0;

  const runAnalysis = async (textToAnalyze) => {
    setVerifying(verifyLive);
    setVerification(null);

    const predictPromise = fetch(`${API_BASE}/api/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ news: textToAnalyze }),
    })
      .then(async (res) => {
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || 'Prediction request failed.');
        setAnalysis(data);
      })
      .catch((err) => {
        setAnalysis(null);
        setError(
          err.message === 'Failed to fetch'
            ? `Could not connect to the Flask API at ${API_BASE}. Make sure flaskCode/app.py is running.`
            : err.message
        );
      });

    const verifyPromise = verifyLive
      ? fetch(`${API_BASE}/api/verify`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ news: textToAnalyze }),
        })
          .then(async (res) => {
            const data = await res.json();
            if (!res.ok) throw new Error(data.error || 'Live verification failed.');
            setVerification(data);
          })
          .catch(() => {
            setVerification({
              status: 'Unavailable',
              summary: 'Could not reach the live verification service.',
              articles: [],
            });
          })
          .finally(() => {
            setVerifying(false);
          })
      : Promise.resolve();

    await Promise.allSettled([predictPromise, verifyPromise]);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');
    setAnalysis(null);
    setVerification(null);

    if (inputMode === 'url') {
      if (!articleUrl.trim()) {
        setError('Please enter a news article URL (starting with https://).');
        return;
      }

      setLoading(true);
      setUrlInfo(null);
      try {
        const res = await fetch(`${API_BASE}/api/extract-url`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ url: articleUrl.trim() }),
        });
        const extracted = await res.json();
        if (!res.ok) {
          setError(extracted.error || 'Failed to extract article from URL.');
          return;
        }
        setUrlInfo(extracted);
        await runAnalysis(extracted.extracted_text);
      } catch {
        setError(
          `Could not connect to the Flask API at ${API_BASE}. Make sure flaskCode/app.py is running.`
        );
      } finally {
        setLoading(false);
      }
      return;
    }

    if (!newsText.trim()) {
      setError('Please enter or paste a news article or headline first.');
      return;
    }

    setLoading(true);
    setUrlInfo(null);
    try {
      await runAnalysis(newsText);
    } finally {
      setLoading(false);
    }
  };

  const handleClear = () => {
    setNewsText('');
    setArticleUrl('');
    setUrlInfo(null);
    setAnalysis(null);
    setVerification(null);
    setError('');
  };

  const resultClass = analysis ? analysis.result.toLowerCase() : '';
  const realPct = analysis ? Math.round(analysis.probabilities.real * 100) : 0;
  const fakePct = analysis ? Math.round(analysis.probabilities.fake * 100) : 0;
  const confidencePct = analysis ? Math.round(analysis.confidence * 100) : 0;

  return (
    <main className="page">
      <header className="header">
        <span className="badge-v2">v2 Style + URL + Live Verification</span>
        <h1>Fake News Detector</h1>
        <p className="subtitle">
          Analyzes writing style with a calibrated TF-IDF classifier, extracts articles from news
          links, and cross-checks claims against live news coverage.
        </p>
      </header>

      <section className="card">
        <div className="mode-tabs" role="tablist" aria-label="Input mode">
          <button
            type="button"
            role="tab"
            aria-selected={inputMode === 'text'}
            className={`mode-tab ${inputMode === 'text' ? 'active' : ''}`}
            onClick={() => {
              setInputMode('text');
              setError('');
            }}
          >
            Paste Text / Headline
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={inputMode === 'url'}
            className={`mode-tab ${inputMode === 'url' ? 'active' : ''}`}
            onClick={() => {
              setInputMode('url');
              setError('');
            }}
          >
            Analyze News URL
          </button>
        </div>

        {inputMode === 'text' && (
          <div className="samples-row">
            <span className="samples-label">Try a sample:</span>
            {SAMPLE_ARTICLES.map((sample) => (
              <button
                key={sample.label}
                type="button"
                className="sample-btn"
                onClick={() => {
                  setNewsText(sample.text);
                  setUrlInfo(null);
                  setError('');
                  setAnalysis(null);
                  setVerification(null);
                }}
              >
                {sample.label}
              </button>
            ))}
          </div>
        )}

        <form onSubmit={handleSubmit}>
          {inputMode === 'text' ? (
            <textarea
              className="news-input"
              placeholder="Paste a news headline or full article here..."
              value={newsText}
              onChange={(e) => setNewsText(e.target.value)}
              aria-label="News text input"
            />
          ) : (
            <input
              type="url"
              className="url-input"
              placeholder="https://www.bbc.com/news/..."
              value={articleUrl}
              onChange={(e) => setArticleUrl(e.target.value)}
              aria-label="News article URL"
            />
          )}

          <div className="controls-row">
            <div className="left-controls">
              {inputMode === 'text' ? (
                <span className="meta-text">
                  {wordCount} {wordCount === 1 ? 'word' : 'words'}
                  {wordCount > 0 && wordCount < 20
                    ? ' (live check helps verify short headlines)'
                    : ''}
                </span>
              ) : (
                <span className="meta-text">
                  Extracts headline &amp; body text and checks domain reputation.
                </span>
              )}

              <label className="toggle-label">
                <input
                  type="checkbox"
                  checked={verifyLive}
                  onChange={(e) => setVerifyLive(e.target.checked)}
                />
                <span>Check against live news sources</span>
              </label>
            </div>

            <div className="action-buttons">
              <button
                type="button"
                className="secondary-btn"
                onClick={handleClear}
                disabled={
                  loading ||
                  (!newsText && !articleUrl && !urlInfo && !analysis && !verification && !error)
                }
              >
                Clear
              </button>
              <button type="submit" className="primary-btn" disabled={loading}>
                {loading
                  ? inputMode === 'url'
                    ? 'Fetching & Analyzing...'
                    : 'Analyzing...'
                  : inputMode === 'url'
                    ? 'Analyze URL'
                    : 'Check News'}
              </button>
            </div>
          </div>
        </form>

        {error && <div className="alert-error">{error}</div>}

        {urlInfo && (
          <div className={`url-preview-card ${urlInfo.domain_reputation?.tier || 'neutral'}`}>
            <div className="result-header">
              <span className="url-domain">{urlInfo.domain}</span>
              <span className={`domain-tier-badge ${urlInfo.domain_reputation?.tier || 'neutral'}`}>
                {urlInfo.domain_reputation?.label}
              </span>
            </div>
            {urlInfo.title && <p className="url-extracted-title">{urlInfo.title}</p>}
            <p className="url-extracted-meta">
              Extracted {urlInfo.word_count} words from{' '}
              <a href={urlInfo.url} target="_blank" rel="noreferrer">
                source page
              </a>
              .
            </p>
          </div>
        )}

        {analysis && (
          <div className={`result-card ${resultClass}`}>
            <div className="result-header">
              <span className="verdict-pill">Style Analysis: {analysis.status}</span>
              <span className="confidence-badge">Confidence: {confidencePct}%</span>
            </div>

            <div className="prob-bar-wrapper">
              <div className="prob-labels">
                <span>Real Style: {realPct}%</span>
                <span>Fake Style: {fakePct}%</span>
              </div>
              <div className="prob-track" role="img" aria-label={`Real ${realPct}%, Fake ${fakePct}%`}>
                <div className="prob-fill-real" style={{ width: `${realPct}%` }} />
                <div className="prob-fill-fake" style={{ width: `${fakePct}%` }} />
              </div>
            </div>

            {analysis.warning && <div className="warning-box">{analysis.warning}</div>}

            <div className="signals-grid">
              <div>
                <p className="signals-title">Phrases pushing toward Real</p>
                <div className="chips">
                  {analysis.signals?.real?.length ? (
                    analysis.signals.real.map((item) => (
                      <span key={item.term} className="chip chip-real">
                        {item.term}
                      </span>
                    ))
                  ) : (
                    <span className="chip-empty">None detected</span>
                  )}
                </div>
              </div>

              <div>
                <p className="signals-title">Phrases pushing toward Fake</p>
                <div className="chips">
                  {analysis.signals?.fake?.length ? (
                    analysis.signals.fake.map((item) => (
                      <span key={item.term} className="chip chip-fake">
                        {item.term}
                      </span>
                    ))
                  ) : (
                    <span className="chip-empty">None detected</span>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}

        {(verifying || verification) && (
          <div
            className={`verify-card ${
              verification ? getVerifyBadgeClass(verification.status) : 'loading'
            }`}
          >
            <div className="result-header">
              <span className="verify-title">
                Live News Verification:{' '}
                {verifying ? 'Searching live outlets...' : verification?.status}
              </span>
              {verification?.query && (
                <span className="query-badge">Query: {verification.query}</span>
              )}
            </div>

            {verifying ? (
              <p className="verify-summary">Checking recent reports from major news outlets...</p>
            ) : (
              <>
                <p className="verify-summary">{verification.summary}</p>
                {verification.articles?.length > 0 && (
                  <ul className="articles-list">
                    {verification.articles.map((article, idx) => (
                      <li key={`${article.link}-${idx}`} className="article-item">
                        <a href={article.link} target="_blank" rel="noreferrer" className="article-link">
                          {article.title}
                        </a>
                        <div className="article-meta">
                          <span className="source-name">{article.source}</span>
                          {article.credible_source && (
                            <span className="credible-tag">Major Outlet</span>
                          )}
                          {article.is_debunk && <span className="debunk-tag">Fact Check</span>}
                          <span className="match-tag">
                            {Math.round(article.similarity * 100)}% match
                          </span>
                          {article.pub_date && <span className="date-tag">{article.pub_date}</span>}
                        </div>
                      </li>
                    ))}
                  </ul>
                )}
              </>
            )}
          </div>
        )}
      </section>

      {health?.metrics && (
        <footer className="model-footer">
          Model: <strong>{health.selected_model}</strong> ({health.model_size_mb} MB) · Clean Test
          Accuracy: <strong>{(health.metrics.accuracy * 100).toFixed(2)}%</strong> · F1:{' '}
          <strong>{(health.metrics.f1 * 100).toFixed(2)}%</strong> · ROC-AUC:{' '}
          <strong>{health.metrics.roc_auc}</strong>
        </footer>
      )}
    </main>
  );
}

export default App;
