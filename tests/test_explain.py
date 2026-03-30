import unittest
from unittest import mock

from src.explain import _normalize_explanation_payload, compare_grounded_recommendations, generate_grounded_explanation
from src.utils import RecommendationRecord, UserPreferences


def _sample_recommendation(nta_id: str, nta_name: str, fit_score: float, affordability: float, quality: float) -> RecommendationRecord:
    return RecommendationRecord(
        nta_id=nta_id,
        nta_name=nta_name,
        neighborhood_label=f"{nta_name} (NYC neighborhood proxy)",
        borough="Brooklyn",
        primary_district="20",
        district_list=["20"],
        fit_score=fit_score,
        fit_band="Strong fit",
        fit_percentile=80.0,
        confidence_label="High confidence",
        component_scores={
            "affordability_score": affordability,
            "quality_score": quality,
            "class_size_score": 60.0,
            "school_density_score": 55.0,
            "commute_score": 58.0,
            "ell_support_score": 50.0,
            "special_ed_support_score": 52.0,
            "charter_access_score": 40.0,
        },
        component_labels={},
        class_size_range={"low": 22.0, "high": 26.0},
        top_reasons=["rent proxy fits the stated monthly budget"],
        tradeoffs=["school access proxy minutes are longer than the preferred commute tolerance"],
        example_schools=[],
    )


class ExplainTests(unittest.TestCase):
    def setUp(self):
        self.preferences = UserPreferences(
            monthly_budget=3200.0,
            desired_bedrooms="2 BR",
            preferred_boroughs=["Brooklyn"],
            max_commute_tolerance=30,
            grade_level="3",
            prioritize_school_quality=True,
            prioritize_small_class_size=False,
            needs_ell_support=False,
            needs_special_education_support=False,
            wants_charter_options=True,
        )
        self.context_chunks = [
            {
                "chunk_id": "charter_1",
                "title": "How to Enroll in Charter Schools",
                "heading": "Lottery Rules",
                "topic": "charter",
                "source_url": "https://schools.nyc.gov/charter",
                "text": "Charter schools use applications and lotteries when seats are limited.",
                "snippet": "Charter schools use applications and lotteries when seats are limited.",
            }
        ]

    def test_normalize_explanation_payload_rejects_unknown_citations(self):
        recommendation = _sample_recommendation("BK01", "Dyker Heights", 82.0, 90.0, 75.0)
        payload = {
            "grounded_summary": "Families should still verify charter rules.",
            "policy_notes": "not a list",
            "citations": [{"chunk_id": "missing_chunk"}],
        }
        normalized = _normalize_explanation_payload(payload, recommendation, self.context_chunks)
        self.assertEqual(normalized["citations"][0]["chunk_id"], "charter_1")
        self.assertTrue(normalized["policy_notes"])

    @mock.patch("src.explain._openai_client", return_value=None)
    @mock.patch("src.explain._retrieve_comparison_context")
    def test_compare_grounded_recommendations_uses_fallback_without_client(self, mock_context, _mock_client):
        mock_context.return_value = self.context_chunks
        left = _sample_recommendation("BK01", "Dyker Heights", 85.0, 92.0, 74.0)
        right = _sample_recommendation("BK02", "Bay Ridge", 78.0, 70.0, 83.0)
        comparison = compare_grounded_recommendations(self.preferences, left, right)
        self.assertTrue(comparison.summary)
        self.assertTrue(comparison.left_strengths)
        self.assertTrue(comparison.right_strengths)
        self.assertEqual(comparison.citations[0]["chunk_id"], "charter_1")

    @mock.patch("src.explain._retrieve_context")
    @mock.patch("src.explain.requests.post")
    @mock.patch("src.explain.config.get_reasoning_provider", return_value="ollama")
    def test_generate_grounded_explanation_uses_ollama_when_configured(self, _mock_provider, mock_post, mock_context):
        mock_context.return_value = self.context_chunks
        mock_post.return_value.json.return_value = {
            "message": {
                "content": """
                {
                  "grounded_summary": "Policy context supports the structured fit.",
                  "policy_notes": ["Charter access still depends on lottery rules."],
                  "citations": [{"chunk_id": "charter_1"}]
                }
                """
            }
        }
        mock_post.return_value.raise_for_status.return_value = None
        recommendation = _sample_recommendation("BK01", "Dyker Heights", 82.0, 90.0, 75.0)
        enriched = generate_grounded_explanation(self.preferences, recommendation)
        self.assertEqual(enriched.citations[0]["chunk_id"], "charter_1")
        self.assertIn("structured fit", enriched.grounded_summary)
        self.assertTrue(mock_post.called)


if __name__ == "__main__":
    unittest.main()
