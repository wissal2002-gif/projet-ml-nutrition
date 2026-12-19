import unittest

from fastapi.testclient import TestClient

from app.api.main import FEATURES, app, model


class TestExperimentalModelAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_api_loads_experimental_artifact_and_reports_six_features(self):
        self.assertIsNotNone(model)
        response = self.client.get("/model/info")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["n_features"], 6)
        self.assertEqual(response.json()["features"], FEATURES)
        self.assertEqual(response.json()["version"], "2.0.0-experimental")
        self.assertIn("ni une mesure de glycémie", response.json()["target_note"])

    def test_prediction_requires_only_reduced_model_fields(self):
        response = self.client.post(
            "/predict",
            json={
                "fat_g": 15,
                "saturated_fat_g": 5,
                "salt_g": 0.8,
                "additives_count": 8,
                "is_organic": 0,
                "category": "snacks",
            },
        )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertIn(result["prediction"], [0, 1])
        self.assertIn("synthétique", result["prediction_label"])
        self.assertIn("ni une mesure de glycémie", result["target_note"])

    def test_old_leakage_features_are_not_accepted_as_a_complete_input(self):
        response = self.client.post(
            "/predict",
            json={
                "energy_kcal": 450,
                "carbohydrates_g": 65,
                "sugars_g": 35,
                "fat_g": 15,
            },
        )

        self.assertEqual(response.status_code, 422)

    def test_batch_endpoint_uses_reduced_features(self):
        csv_content = (
            "fat_g,saturated_fat_g,salt_g,additives_count,is_organic,category\n"
            "15,5,0.8,8,0,snacks\n"
        )
        response = self.client.post(
            "/predict/batch",
            files={"file": ("foods.csv", csv_content, "text/csv")},
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"synthetic_class", response.content)
        self.assertIn(b"class1_probability", response.content)


if __name__ == "__main__":
    unittest.main()
