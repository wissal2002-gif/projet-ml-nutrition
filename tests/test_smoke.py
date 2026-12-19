import unittest
from pathlib import Path


class TestProjectSmoke(unittest.TestCase):
    def test_core_deliverables_exist(self):
        root = Path(__file__).resolve().parents[1]

        self.assertTrue((root / "models" / "final_model.joblib").exists())
        self.assertTrue((root / "docker-compose.yml").exists())
        self.assertTrue((root / "README.md").exists())


if __name__ == "__main__":
    unittest.main()