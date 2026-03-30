import unittest

import pandas as pd

from src.recommend import generate_recommendations
from src.scoring import adjusted_weights, compute_affordability_score, compute_commute_score, fit_band_from_percentile, score_area_rows
from src.utils import UserPreferences


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.preferences = UserPreferences(
            monthly_budget=3000.0,
            desired_bedrooms="2 BR",
            preferred_boroughs=["Brooklyn"],
            max_commute_tolerance=25,
            grade_level="3",
            prioritize_school_quality=False,
            prioritize_small_class_size=False,
            needs_ell_support=False,
            needs_special_education_support=False,
            wants_charter_options=False,
        )

    def test_affordability_score_declines_above_budget(self):
        self.assertGreater(compute_affordability_score(3000, 2800), compute_affordability_score(3000, 4200))
        self.assertLess(compute_affordability_score(3000, 3000), 100.0)
        self.assertEqual(compute_affordability_score(3000, 2200), 100.0)

    def test_commute_score_penalizes_over_limit_routes(self):
        score, over_limit = compute_commute_score(80, 40, 25)
        self.assertTrue(over_limit)
        self.assertLess(score, 80)

    def test_preference_weight_increases_ell_component(self):
        base_weights = adjusted_weights(self.preferences)
        ell_preferences = UserPreferences(**{**self.preferences.as_dict(), "needs_ell_support": True})
        ell_weights = adjusted_weights(ell_preferences)
        self.assertGreater(ell_weights["ell_support_score"], base_weights["ell_support_score"])

    def test_grade_and_borough_filters_apply(self):
        df = pd.DataFrame(
            [
                {
                    "nta_id": "A1",
                    "nta_name": "Area One",
                    "borough": "Brooklyn",
                    "primary_district": "13",
                    "district_list_json": '["13"]',
                    "grade_level": "3",
                    "rent_proxy_2_br": 2800,
                    "rent_proxy_1_br": 2200,
                    "rent_proxy_3_plus_br": 3400,
                    "quality_score": 90,
                    "quality_score_k2": 90,
                    "quality_score_3_5": 92,
                    "class_size_score": 70,
                    "school_density_score": 80,
                    "commute_score_base": 75,
                    "ell_support_score": 55,
                    "special_ed_support_score": 60,
                    "charter_access_score": 40,
                    "commute_proxy_minutes": 20,
                },
                {
                    "nta_id": "A2",
                    "nta_name": "Area Two",
                    "borough": "Queens",
                    "primary_district": "24",
                    "district_list_json": '["24"]',
                    "grade_level": "3",
                    "rent_proxy_2_br": 2500,
                    "rent_proxy_1_br": 2100,
                    "rent_proxy_3_plus_br": 3200,
                    "quality_score": 88,
                    "quality_score_k2": 88,
                    "quality_score_3_5": 86,
                    "class_size_score": 65,
                    "school_density_score": 72,
                    "commute_score_base": 78,
                    "ell_support_score": 58,
                    "special_ed_support_score": 55,
                    "charter_access_score": 45,
                    "commute_proxy_minutes": 18,
                },
            ]
        )
        ranked = score_area_rows(df, self.preferences)
        self.assertEqual(ranked["nta_id"].tolist(), ["A1"])

    def test_fit_band_thresholds_are_more_selective(self):
        self.assertEqual(fit_band_from_percentile(97), "Excellent fit")
        self.assertEqual(fit_band_from_percentile(85), "Strong fit")
        self.assertEqual(fit_band_from_percentile(60), "Balanced fit")
        self.assertEqual(fit_band_from_percentile(30), "Stretch fit")

    def test_budget_constrained_profile_prefers_more_affordable_area(self):
        df = pd.DataFrame(
            [
                {
                    "nta_id": "B1",
                    "nta_name": "Premium Area",
                    "borough": "Brooklyn",
                    "primary_district": "13",
                    "district_list_json": '["13"]',
                    "grade_level": "3",
                    "rent_proxy_2_br": 4300,
                    "rent_proxy_1_br": 3200,
                    "rent_proxy_3_plus_br": 5200,
                    "quality_score": 94,
                    "quality_score_k2": 94,
                    "quality_score_3_5": 96,
                    "class_size_score": 68,
                    "school_density_score": 80,
                    "commute_score_base": 76,
                    "ell_support_score": 54,
                    "special_ed_support_score": 58,
                    "charter_access_score": 40,
                    "commute_proxy_minutes": 19,
                },
                {
                    "nta_id": "B2",
                    "nta_name": "Budget Area",
                    "borough": "Brooklyn",
                    "primary_district": "15",
                    "district_list_json": '["15"]',
                    "grade_level": "3",
                    "rent_proxy_2_br": 2850,
                    "rent_proxy_1_br": 2300,
                    "rent_proxy_3_plus_br": 3400,
                    "quality_score": 82,
                    "quality_score_k2": 82,
                    "quality_score_3_5": 84,
                    "class_size_score": 64,
                    "school_density_score": 72,
                    "commute_score_base": 74,
                    "ell_support_score": 56,
                    "special_ed_support_score": 60,
                    "charter_access_score": 38,
                    "commute_proxy_minutes": 21,
                },
            ]
        )
        ranked = score_area_rows(df, self.preferences)
        recommendations = generate_recommendations(self.preferences, ranked_df=ranked, top_n=2)
        self.assertEqual(recommendations[0].nta_id, "B2")

    def test_quality_priority_can_flip_top_area_when_budget_allows(self):
        df = pd.DataFrame(
            [
                {
                    "nta_id": "C1",
                    "nta_name": "Quality First",
                    "borough": "Brooklyn",
                    "primary_district": "13",
                    "district_list_json": '["13"]',
                    "grade_level": "3",
                    "rent_proxy_2_br": 3950,
                    "rent_proxy_1_br": 2900,
                    "rent_proxy_3_plus_br": 4200,
                    "quality_score": 100,
                    "quality_score_k2": 100,
                    "quality_score_3_5": 100,
                    "class_size_score": 69,
                    "school_density_score": 76,
                    "commute_score_base": 73,
                    "ell_support_score": 50,
                    "special_ed_support_score": 55,
                    "charter_access_score": 35,
                    "commute_proxy_minutes": 20,
                },
                {
                    "nta_id": "C2",
                    "nta_name": "Balanced Budget",
                    "borough": "Brooklyn",
                    "primary_district": "15",
                    "district_list_json": '["15"]',
                    "grade_level": "3",
                    "rent_proxy_2_br": 3100,
                    "rent_proxy_1_br": 2500,
                    "rent_proxy_3_plus_br": 3900,
                    "quality_score": 70,
                    "quality_score_k2": 70,
                    "quality_score_3_5": 71,
                    "class_size_score": 77,
                    "school_density_score": 84,
                    "commute_score_base": 81,
                    "ell_support_score": 56,
                    "special_ed_support_score": 59,
                    "charter_access_score": 35,
                    "commute_proxy_minutes": 18,
                },
            ]
        )
        base_preferences = UserPreferences(**{**self.preferences.as_dict(), "monthly_budget": 4000.0})
        quality_preferences = UserPreferences(**{**base_preferences.as_dict(), "prioritize_school_quality": True})
        base_ranked = score_area_rows(df, base_preferences)
        quality_ranked = score_area_rows(df, quality_preferences)
        self.assertEqual(base_ranked.iloc[0]["nta_id"], "C2")
        self.assertEqual(quality_ranked.iloc[0]["nta_id"], "C1")


if __name__ == "__main__":
    unittest.main()
