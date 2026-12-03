"""Tests for Exa Decisions (built-in JEV) search verification in Explorer pipelines."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pipeline import exa_enrich_2026 as v1
from pipeline import exa_enrich_2026_v2 as v2


class _Resp:
    def __init__(self, payload: dict):
        self.status_code = 200
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


class _FakeHttp:
    def __init__(self):
        self.calls: list[tuple[str, dict]] = []

    def post(self, url: str, headers=None, json=None, timeout=None):
        self.calls.append((url, json or {}))
        if "api.exa.ai/search" in url:
            assert "decisions" in json
            assert "empirical_authority" in json["decisions"]["questions"]
            assert "contains_2025_2026_figures" in json["decisions"]["questions"]
            return _Resp({
                "requestId": "req-exa-dec-1",
                "results": [{
                    "url": "https://example.org/wmo-2026",
                    "title": "WMO 2026 Climate Release",
                    "publishedDate": "2026-11-01T00:00:00Z",
                    "highlights": ["CO2 reached 426.1 ppm in 2026."],
                    "text": "Official WMO dry mole fraction measurement for 2026.",
                }],
                "decisions": {
                    "answers": {
                        "empirical_authority": {"type": "noul", "noul": 0.96},
                        "contains_2025_2026_figures": {"type": "noul", "noul": 0.92},
                    }
                },
            })
        if "/typesafe/v1/systemone" in url:
            return _Resp({
                "answers": {
                    "empirical_authority": {"type": "noul", "noul": 0.81},
                    "contains_2025_2026_figures": {"type": "noul", "noul": 0.77},
                }
            })
        raise AssertionError(f"Unexpected URL {url}")


class ExaDecisionsTests(unittest.TestCase):
    def test_exa_search_cached_and_deep_use_inline_decisions_without_standalone_jev(self):
        client = _FakeHttp()
        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp)
            with patch.object(v1, "WORK", work_dir), patch.object(v2, "WORK", work_dir):
                rows_v1 = v1.exa_search_cached("slug1", "NOAA Mauna Loa CO2 2026", "exa-key", client)
                rows_v2 = v2.exa_search_deep("slug2", "Global Carbon Budget 2026", "exa-key", client)

                res_v1 = v1.verify_doc_decisions_or_jev(rows_v1[0], "llm-key", client)
                res_v2 = v2.verify_doc_decisions_or_jev(rows_v2[0], "llm-key", client)

                self.assertEqual(res_v1["decision_source"], "exa_decisions")
                self.assertAlmostEqual(res_v1["empirical_authority"], 0.96)
                self.assertEqual(res_v2["decision_source"], "exa_decisions")
                self.assertAlmostEqual(res_v2["contains_2025_2026_figures"], 0.92)

                standalone_jev_calls = [u for u, _ in client.calls if "systemone" in u]
                self.assertEqual(standalone_jev_calls, [])

                # Legacy cached doc without exa_decisions still falls back cleanly to standalone JEV
                legacy_doc = {
                    "url": "https://example.org/legacy",
                    "title": "Legacy cached report",
                    "highlights": "Historical series",
                    "text": "Historical series",
                }
                fallback = v1.verify_doc_decisions_or_jev(legacy_doc, "llm-key", client)
                self.assertAlmostEqual(fallback["empirical_authority"], 0.81)
                self.assertEqual(len([u for u, _ in client.calls if "systemone" in u]), 1)


if __name__ == "__main__":
    unittest.main()
