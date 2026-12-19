import unittest

from src.data_collection import transform_usda


class TestDataCollection(unittest.TestCase):
    def test_usda_sodium_is_converted_to_salt_grams(self):
        frame = transform_usda(
            [
                {
                    "description": "Example product",
                    "foodCategory": "snacks",
                    "foodNutrients": [{"nutrientId": 1093, "value": 400}],
                }
            ]
        )

        self.assertEqual(frame.loc[0, "salt_g"], 1.0)


if __name__ == "__main__":
    unittest.main()
