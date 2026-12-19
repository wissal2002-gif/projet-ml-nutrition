import unittest
from types import ModuleType
from unittest.mock import Mock, patch

import download_data


class TestDownloadData(unittest.TestCase):
    def test_main_collects_data_before_running_audit(self):
        events = []
        collection_module = ModuleType("src.data_collection")
        collection_module.main = Mock(side_effect=lambda: events.append("collect"))
        audit_module = ModuleType("src.leakage_audit")
        audit_module.run_audit = Mock(
            side_effect=lambda: events.append("audit") or {"deduplicated_rows": 12}
        )

        with patch.dict(
            "sys.modules",
            {
                "src.data_collection": collection_module,
                "src.leakage_audit": audit_module,
            },
        ):
            download_data.main()

        self.assertEqual(events, ["collect", "audit"])
        collection_module.main.assert_called_once_with()
        audit_module.run_audit.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
