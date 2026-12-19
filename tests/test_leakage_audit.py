import unittest

import pandas as pd

from src.leakage_audit import (
    FEATURES,
    RULE_FEATURES,
    deduplicate_products,
    make_rule_predictions,
)


class TestLeakageAudit(unittest.TestCase):
    def test_rule_inputs_are_not_model_features(self):
        self.assertFalse(set(FEATURES).intersection(RULE_FEATURES))

    def test_deduplication_is_source_local_and_normalized(self):
        frame = pd.DataFrame(
            {
                "source": ["OFF", "OFF", "USDA"],
                "product_name": ["Orange Juice", " orange   juice ", "Orange Juice"],
                "value": [1, 2, 3],
            }
        )

        deduplicated, removed = deduplicate_products(frame)

        self.assertEqual(removed, 1)
        self.assertEqual(len(deduplicated), 2)
        self.assertEqual(set(deduplicated["source"]), {"OFF", "USDA"})

    def test_documented_rule_threshold(self):
        frame = pd.DataFrame(
            {
                "sugars_g": [11.0, 0.0],
                "carbohydrates_g": [50.0, 0.0],
                "glycemic_load": [25.0, 0.0],
                "nova_group": [4.0, 1.0],
                "nutriscore_numeric": [5.0, 1.0],
                "energy_kcal": [500.0, 0.0],
                "fiber_g": [0.0, 6.0],
                "proteins_g": [0.0, 20.0],
            }
        )

        predictions = make_rule_predictions(frame)

        self.assertEqual(predictions.tolist(), [1, 0])

    def test_rule_recomputes_glycemic_load_instead_of_trusting_stale_column(self):
        frame = pd.DataFrame(
            {
                "sugars_g": [50.0],
                "carbohydrates_g": [50.0],
                "glycemic_load": [0.0],
                "nova_group": [1.0],
                "nutriscore_numeric": [1.0],
                "energy_kcal": [0.0],
                "fiber_g": [0.0],
                "proteins_g": [0.0],
            }
        )

        self.assertEqual(make_rule_predictions(frame).tolist(), [1])


if __name__ == "__main__":
    unittest.main()
