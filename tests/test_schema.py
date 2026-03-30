import unittest

import pandas as pd

from src.utils import ensure_columns


class SchemaTests(unittest.TestCase):
    def test_school_master_required_columns_exist(self):
        df = pd.DataFrame(
            columns=[
                "dbn",
                "school_name",
                "school_type",
                "charter_flag",
                "borough",
                "district",
                "grade_min",
                "grade_max",
                "grades_served",
                "latitude",
                "longitude",
                "nta_id",
                "nta_name",
                "accessibility",
                "quality_features",
                "class_size_features",
                "ell_features",
                "special_ed_features",
                "data_confidence",
            ]
        )
        ensure_columns(
            df,
            [
                "dbn",
                "school_name",
                "school_type",
                "charter_flag",
                "borough",
                "district",
                "grade_min",
                "grade_max",
                "grades_served",
                "latitude",
                "longitude",
                "nta_id",
                "nta_name",
                "accessibility",
                "quality_features",
                "class_size_features",
                "ell_features",
                "special_ed_features",
                "data_confidence",
            ],
            "school_master",
        )

    def test_area_grade_table_required_columns_exist(self):
        df = pd.DataFrame(
            columns=[
                "nta_id",
                "nta_name",
                "borough",
                "primary_district",
                "district_list_json",
                "grade_level",
                "rent_proxy_1_br",
                "rent_proxy_2_br",
                "rent_proxy_3_plus_br",
                "quality_score",
                "class_size_score",
                "school_density_score",
                "ell_support_score",
                "special_ed_support_score",
                "charter_access_score",
                "commute_proxy_minutes",
                "example_schools",
            ]
        )
        ensure_columns(
            df,
            [
                "nta_id",
                "nta_name",
                "borough",
                "primary_district",
                "district_list_json",
                "grade_level",
                "rent_proxy_1_br",
                "rent_proxy_2_br",
                "rent_proxy_3_plus_br",
                "quality_score",
                "class_size_score",
                "school_density_score",
                "ell_support_score",
                "special_ed_support_score",
                "charter_access_score",
                "commute_proxy_minutes",
                "example_schools",
            ],
            "area_grade_table",
        )


if __name__ == "__main__":
    unittest.main()
