"""API test against the in-memory backend via FastAPI TestClient."""
import unittest

from fastapi.testclient import TestClient

from src.app import app


class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_health(self):
        r = self.client.get("/health")
        assert r.status_code == 200 and r.json()["status"] == "ok"

    def test_search_returns_ranked_results(self):
        r = self.client.post("/search", json={"query": "what is a soft landing in economics", "k": 3})
        assert r.status_code == 200
        body = r.json()
        assert body["query"].startswith("what is")
        assert len(body["results"]) == 3
        assert "latency_ms" in body


if __name__ == "__main__":
    unittest.main()
