import tempfile
import unittest
from pathlib import Path

from data_source import load_dataset


class DataSourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.personal = Path(self.temp.name) / "personal.csv"
        self.demo = Path(self.temp.name) / "demo.csv"
        self.personal.write_text("date,productivity\n2025-01-01,5\n", encoding="utf-8")
        self.demo.write_text("date,productivity\n2025-01-02,1\n", encoding="utf-8")

    def test_demo_is_default_even_with_personal_file(self):
        data, mode = load_dataset(self.personal, self.demo)
        self.assertEqual(mode, "demo")
        self.assertEqual(data.iloc[0]["productivity"], 1)

    def test_personal_requires_explicit_opt_in(self):
        data, mode = load_dataset(self.personal, self.demo, "personal")
        self.assertEqual(mode, "personal")
        self.assertEqual(data.iloc[0]["productivity"], 5)

    def test_missing_demo_never_falls_back_to_personal(self):
        self.demo.unlink()
        with self.assertRaises(FileNotFoundError):
            load_dataset(self.personal, self.demo)

    def test_invalid_mode_and_invalid_dates_fail(self):
        with self.assertRaises(ValueError):
            load_dataset(self.personal, self.demo, "auto")
        self.demo.write_text("date,productivity\ninvalid,1\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_dataset(self.personal, self.demo)

