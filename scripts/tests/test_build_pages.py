import importlib.util
import json
import pathlib
import tempfile
import unittest


SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "build_pages.py"
SPEC = importlib.util.spec_from_file_location("build_pages", SCRIPT)
BUILD = importlib.util.module_from_spec(SPEC)
assert SPEC.loader
SPEC.loader.exec_module(BUILD)


class PagesBuildTests(unittest.TestCase):
    def test_build_uses_only_consented_completed_results(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            bundle = root / "results" / "device" / "standard"
            bundle.mkdir(parents=True)
            (bundle / "metadata.json").write_text(json.dumps({
                "public_schema_version": 1, "publication_consent": True,
                "device_label": "apple-m3-pro-18gb", "chip_or_cpu": "Apple M3 Pro",
                "memory_bytes": 18 * 1024**3, "precisionbench_tool_version": "0.1.0",
                "profile": "standard",
            }), encoding="utf-8")
            (bundle / "report.json").write_text(json.dumps({
                "schema_version": 1, "status": "completed", "hardware": {},
                "cases": [{"id": "gemm-metal", "status": "completed", "category": "gemm",
                           "metric_value": 42.0, "median_wall_ms": 2.0}],
            }), encoding="utf-8")
            output = root / "public"
            payload = BUILD.build(output, root / "results")
            self.assertEqual(payload["devices"][0]["chip"], "Apple M3 Pro")
            self.assertEqual(payload["devices"][0]["cases"][0]["metric_value"], 42.0)
            self.assertTrue((output / "index.html").is_file())
            self.assertTrue((output / "data.json").is_file())

    def test_build_rejects_missing_publication_consent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            bundle = root / "results" / "device"
            bundle.mkdir(parents=True)
            (bundle / "metadata.json").write_text(json.dumps({
                "public_schema_version": 1, "publication_consent": False,
            }), encoding="utf-8")
            (bundle / "report.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "consent"):
                BUILD.build(root / "public", root / "results")

    def test_build_refuses_to_replace_results_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            results = pathlib.Path(temporary) / "results"
            results.mkdir()
            with self.assertRaisesRegex(ValueError, "protected output"):
                BUILD.build(results, results)


if __name__ == "__main__":
    unittest.main()
