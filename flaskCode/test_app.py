"""Unit and API tests for preprocessing and the v2 Flask prediction service."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import app
from preprocess import clean_text, prepare_article
from url_extractor import classify_domain, extract_article_from_url, parse_article_html
from verifier import build_search_query, verify_claim_live


class PreprocessTests(unittest.TestCase):
    def test_strips_reuters_dateline_and_urls(self):
        raw = "WASHINGTON (Reuters) - Officials spoke today. See https://example.com/news"
        cleaned = clean_text(raw)
        self.assertNotIn("reuters", cleaned)
        self.assertNotIn("https", cleaned)
        self.assertIn("officials spoke today", cleaned)

    def test_normalizes_split_contractions(self):
        self.assertEqual(
            clean_text("They didn t agree and you ve seen it"),
            clean_text("They didn't agree and you've seen it"),
        )

    def test_prepare_article_combines_title_and_body(self):
        out = prepare_article(
            "Senate Passes Bill",
            "WASHINGTON (Reuters) - Lawmakers voted on Tuesday.",
        )
        self.assertEqual(out, "senate passes bill lawmakers voted on tuesday")


class FlaskApiTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_root_endpoint(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["status"], "ok")

    def test_health_endpoint(self):
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["model_loaded"])
        self.assertEqual(data["status"], "ok")

    def test_predict_rejects_empty_input(self):
        resp = self.client.post("/api/predict", json={"news": "   "})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("error", resp.get_json())

    def test_predict_short_input_returns_uncertain(self):
        resp = self.client.post("/api/predict", json={"news": "modi lost the election"})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["result"], "Uncertain")
        self.assertIsNotNone(data["warning"])

    def test_predict_full_article_returns_rich_payload(self):
        sample = (
            "The Senate Finance Committee approved a bipartisan infrastructure package "
            "on Wednesday after months of negotiations among lawmakers, according to a "
            "statement released by committee officials following the afternoon vote."
        )
        resp = self.client.post("/api/predict", json={"news": sample})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn(data["result"], ("Real", "Fake", "Uncertain"))
        self.assertIn("confidence", data)
        self.assertIn("probabilities", data)
        self.assertAlmostEqual(
            data["probabilities"]["real"] + data["probabilities"]["fake"],
            1.0,
            places=2,
        )
        self.assertIn("signals", data)


class VerifierTests(unittest.TestCase):
    def test_build_search_query_prioritizes_key_terms(self):
        q = build_search_query(
            "Canada and India will cut or eliminate most bilateral tariffs, Carney says"
        )
        self.assertIn("Canada", q)
        self.assertIn("India", q)
        self.assertIn("Carney", q)
        self.assertIn("tariffs", q.lower())

    def test_corroborated_when_credible_outlets_match(self):
        fake_rss = [
            {
                "title": "Canada and India will cut or eliminate most bilateral tariffs, Carney says",
                "link": "https://example.com/bbc",
                "source": "BBC",
                "source_url": "https://www.bbc.com",
                "pub_date": "Sun, 13 Dec 2026 03:36:30 GMT",
            },
            {
                "title": "Canada and India conclude trade talks to cut tariffs, Carney says",
                "link": "https://example.com/wt",
                "source": "Washington Times",
                "source_url": "https://www.washingtontimes.com",
                "pub_date": "Sat, 12 Dec 2026 22:24:39 GMT",
            },
        ]
        res = verify_claim_live(
            "Canada and India will cut or eliminate most bilateral tariffs, Carney says",
            fetcher=lambda _q: fake_rss,
        )
        self.assertEqual(res["status"], "Corroborated")
        self.assertEqual(res["credible_match_count"], 2)
        self.assertEqual(len(res["articles"]), 2)

    def test_disputed_when_fact_check_debunks_claim(self):
        debunk_rss = [
            {
                "title": "Fact Check: False claim that aliens landed in Mumbai",
                "link": "https://example.com/fc",
                "source": "Reuters",
                "source_url": "https://www.reuters.com",
                "pub_date": "Sun, 13 Dec 2026 05:00:00 GMT",
            }
        ]
        res = verify_claim_live(
            "Aliens landed in Mumbai",
            fetcher=lambda _q: debunk_rss,
        )
        self.assertEqual(res["status"], "Disputed")

    def test_disputed_on_negation_mismatch(self):
        rss = [
            {
                "title": "Canada and India will cut or eliminate most bilateral tariffs, Carney says",
                "link": "https://example.com/bbc",
                "source": "BBC",
                "source_url": "https://www.bbc.com",
                "pub_date": "Sun, 13 Dec 2026 03:36:30 GMT",
            }
        ]
        res = verify_claim_live(
            "Canada and India will NOT cut bilateral tariffs, Carney says",
            fetcher=lambda _q: rss,
        )
        self.assertEqual(res["status"], "Disputed")

    def test_verify_endpoint_uses_verifier(self):
        mock_result = {
            "status": "Corroborated",
            "summary": "Corroborated by 2 matching live news report(s).",
            "query": "Canada India tariffs",
            "match_count": 2,
            "credible_match_count": 1,
            "articles": [],
        }
        client = app.test_client()
        with patch("app.verify_claim_live", return_value=mock_result):
            resp = client.post("/api/verify", json={"news": "Canada India tariff deal"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["status"], "Corroborated")


class UrlExtractorTests(unittest.TestCase):
    def test_parse_article_html_extracts_title_and_paragraphs(self):
        html_doc = """
        <html>
          <head><meta property="og:title" content="Bilateral Trade Agreement Reached" /></head>
          <body>
            <nav><a href="/">Home menu navigation links</a></nav>
            <article>
              <p>Officials announced a broad trade agreement after months of negotiations on Tuesday.</p>
              <p>Economists expect the reduced tariffs to boost bilateral exports across multiple sectors.</p>
            </article>
          </body>
        </html>
        """
        title, body = parse_article_html(html_doc)
        self.assertEqual(title, "Bilateral Trade Agreement Reached")
        self.assertIn("months of negotiations", body)
        self.assertNotIn("Home menu", body)

    def test_rejects_localhost_urls(self):
        with self.assertRaises(ValueError):
            extract_article_from_url("http://localhost:8080/secret", fetcher=lambda _u: "")

    def test_domain_reputation_classification(self):
        self.assertEqual(classify_domain("bbc.com")["tier"], "credible")
        self.assertEqual(classify_domain("theonion.com")["tier"], "flagged")
        self.assertEqual(classify_domain("example-news-blog.org")["tier"], "neutral")

    def test_extract_url_endpoint(self):
        mock_payload = {
            "url": "https://www.bbc.com/news/sample",
            "domain": "bbc.com",
            "domain_reputation": {"tier": "credible", "label": "Recognized Major Outlet"},
            "title": "Sample Headline",
            "body": "Sample body text with enough words for analysis.",
            "extracted_text": "Sample Headline\n\nSample body text with enough words for analysis.",
            "word_count": 10,
        }
        client = app.test_client()
        with patch("app.extract_article_from_url", return_value=mock_payload):
            resp = client.post("/api/extract-url", json={"url": "https://www.bbc.com/news/sample"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["domain"], "bbc.com")


if __name__ == "__main__":
    unittest.main()
