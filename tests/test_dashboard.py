import unittest

from app import app


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_invalid_date_ranges_return_bad_request(self):
        for query in ("start_date=invalid", "end_date=2025-02-30",
                      "start_date=2025-02-02&end_date=2025-01-01"):
            with self.subTest(query=query):
                self.assertEqual(self.client.get("/?" + query).status_code, 400)

    def test_legacy_routes_redirect(self):
        for path in ("/analysis", "/statistics", "/machine-learning", "/about"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 302)

    def test_personal_mode_hides_demo_model_results(self):
        from unittest.mock import patch
        from app import ml_section
        with patch("app.DATA_MODE", "personal"):
            self.assertFalse(ml_section()["ml_ok"])

