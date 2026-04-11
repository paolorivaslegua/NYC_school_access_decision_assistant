import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import src.config as config
from src.retrieve import retrieve_policy_chunks
from src.utils import write_json_lines
from src.vector_store import upsert_chunks


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.original_chroma_dir = config.CHROMA_DIR
        self.original_policy_chunks_path = config.POLICY_CHUNKS_PATH
        config.CHROMA_DIR = Path(self.temp_dir) / "chroma_test"
        config.POLICY_CHUNKS_PATH = Path(self.temp_dir) / "policy_chunks.jsonl"
        config.ensure_directories()

    def tearDown(self):
        config.CHROMA_DIR = self.original_chroma_dir
        config.POLICY_CHUNKS_PATH = self.original_policy_chunks_path
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @mock.patch("src.retrieve.embed_query", return_value=[0.1, 0.2, 0.3])
    def test_retrieve_policy_chunks_filters_by_topic(self, _mock_embed):
        chunks = [
            {
                "chunk_id": "charter_1",
                "title": "Charter Schools",
                "topic": "charter",
                "source_url": "https://schools.nyc.gov/charter",
                "document_type": "html",
                "accessed_date": "2026-03-26T00:00:00+00:00",
                "text": "Charter schools admit through application and lottery rules.",
            },
            {
                "chunk_id": "ell_1",
                "title": "ELL",
                "topic": "ell",
                "source_url": "https://schools.nyc.gov/ell",
                "document_type": "html",
                "accessed_date": "2026-03-26T00:00:00+00:00",
                "text": "Language access and multilingual learner support guidance.",
            },
        ]
        embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
        upsert_chunks(chunks=chunks, embeddings=embeddings, reset=True)
        results = retrieve_policy_chunks("charter application", top_k=2, topic="charter")
        self.assertTrue(results)
        self.assertEqual(results[0]["topic"], "charter")

    @mock.patch("src.retrieve._query_chunks", side_effect=RuntimeError("vector store unavailable"))
    @mock.patch("src.retrieve.embed_query", side_effect=RuntimeError("embedding unavailable"))
    def test_retrieve_policy_chunks_falls_back_to_lexical_search(self, _mock_embed, _mock_query):
        rows = [
            {
                "chunk_id": "charter_1",
                "title": "How to Enroll in Charter Schools",
                "heading": "Lottery Rules",
                "topic": "charter",
                "source_url": "https://schools.nyc.gov/charter",
                "document_type": "html",
                "accessed_date": "2026-03-27T00:00:00+00:00",
                "text": "Charter schools use applications and lotteries when seats are limited.",
            },
            {
                "chunk_id": "quality_1",
                "title": "School Quality Reports",
                "heading": "Overview",
                "topic": "school_quality",
                "source_url": "https://schools.nyc.gov/quality",
                "document_type": "html",
                "accessed_date": "2026-03-27T00:00:00+00:00",
                "text": "School quality reports summarize performance and survey context.",
            },
        ]
        write_json_lines(config.POLICY_CHUNKS_PATH, rows)
        results = retrieve_policy_chunks("charter lottery application", top_k=2, topic="charter")
        self.assertTrue(results)
        self.assertEqual(results[0]["chunk_id"], "charter_1")
        self.assertIn("lotteries", results[0]["snippet"].lower())


if __name__ == "__main__":
    unittest.main()
