"""Tests for Exa Decisions (search-level triage) + per-URL JEV verification in Explorer pipelines."""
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
            questions = json["decisions"]["questions"]
            assert "has_authoritative_source" in questions
            assert "has_2025_2026_figures" in questions
            query = json.get("query", "")
            if "dead-query" in query:
                return _Resp({
                    "requestId": "req-exa-dead",
                    "results": [{
                        "url": "https://example.org/dead-blog",
                        "title": "Unrelated lifestyle blog",
                        "publishedDate": "2026-11-01T00:00:00Z",
                        "highlights": ["Vacation recipes and travel tips."],
                        "text": "Nothing about climate or emissions.",
                    }],
                    "decisions": {
                        "answers": {
                            "has_authoritative_source": {"type": "noul", "noul": 0.10},
                            "has_2025_2026_figures": {"type": "noul", "noul": 0.12},
                        }
                    },
                })
            if "Global Carbon Budget" in query:
                return _Resp({
                    "requestId": "req-exa-dec-v2",
                    "results": [
                        {
                            "url": "https://example.org/gcb-2026",
                            "title": "Global Carbon Budget 2026 Release",
                            "publishedDate": "2026-11-12T00:00:00Z",
                            "highlights": ["Global fossil CO2 reached 37.8 GtCO2 in 2026."],
                            "text": "Official Global Carbon Budget 2026 measurements.",
                        },
                        {
                            "url": "https://example.org/irrelevant-gcb-post",
                            "title": "Lifestyle holiday post 2026",
                            "publishedDate": "2026-11-12T00:00:00Z",
                            "highlights": ["Holiday gift ideas and recipes."],
                            "text": "Unrelated lifestyle article without climate figures.",
                        },
                    ],
                    "decisions": {
                        "answers": {
                            "has_authoritative_source": {"type": "noul", "noul": 0.96},
                            "has_2025_2026_figures": {"type": "noul", "noul": 0.92},
                        }
                    },
                })
            return _Resp({
                "requestId": "req-exa-dec-1",
                "results": [
                    {
                        "url": "https://example.org/wmo-2026",
                        "title": "WMO 2026 Climate Release",
                        "publishedDate": "2026-11-01T00:00:00Z",
                        "highlights": ["CO2 reached 426.1 ppm in 2026."],
                        "text": "Official WMO dry mole fraction measurement for 2026.",
                    },
                    {
                        "url": "https://example.org/irrelevant-post",
                        "title": "Lifestyle travel post 2026",
                        "publishedDate": "2026-11-01T00:00:00Z",
                        "highlights": ["Best beach hotels for winter."],
                        "text": "Unrelated lifestyle post without empirical data.",
                    },
                ],
                "decisions": {
                    "answers": {
                        "has_authoritative_source": {"type": "noul", "noul": 0.96},
                        "has_2025_2026_figures": {"type": "noul", "noul": 0.92},
                    }
                },
            })
        if "/typesafe/v1/systemone" in url:
            src = (json or {}).get("state", {}).get("source", {})
            if "irrelevant" in src.get("url", "") or "lifestyle" in src.get("title", "").lower():
                return _Resp({
                    "answers": {
                        "empirical_authority": {"type": "noul", "noul": 0.08},
                        "contains_2025_2026_figures": {"type": "noul", "noul": 0.05},
                    }
                })
            if "legacy" in src.get("url", ""):
                return _Resp({
                    "answers": {
                        "empirical_authority": {"type": "noul", "noul": 0.81},
                        "contains_2025_2026_figures": {"type": "noul", "noul": 0.77},
                    }
                })
            return _Resp({
                "answers": {
                    "empirical_authority": {"type": "noul", "noul": 0.96},
                    "contains_2025_2026_figures": {"type": "noul", "noul": 0.92},
                }
            })
        raise AssertionError(f"Unexpected URL {url}")


class ExaDecisionsTests(unittest.TestCase):
    def test_mixed_two_page_response_runs_per_url_jev_and_dead_batch_skips(self):
        client = _FakeHttp()
        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp)
            with patch.object(v1, "WORK", work_dir), patch.object(v2, "WORK", work_dir):
                rows_v1 = v1.exa_search_cached("slug1", "NOAA Mauna Loa CO2 2026", "exa-key", client)
                rows_v2 = v2.exa_search_deep("slug2", "Global Carbon Budget 2026", "exa-key", client)
                self.assertEqual(len(rows_v1), 2)
                self.assertEqual(len(rows_v2), 2)
                self.assertEqual(rows_v1[0]["exa_search_triage"]["verdict"], "inspect")
                self.assertEqual(rows_v2[0]["exa_search_triage"]["verdict"], "inspect")

                # Both pages in a passing search batch MUST be evaluated individually by per-URL JEV
                official_v1 = v1.verify_doc_decisions_or_jev(rows_v1[0], "llm-key", client)
                irrelevant_v1 = v1.verify_doc_decisions_or_jev(rows_v1[1], "llm-key", client)
                self.assertAlmostEqual(official_v1["empirical_authority"], 0.96)
                self.assertAlmostEqual(irrelevant_v1["empirical_authority"], 0.08)

                official_v2 = v2.verify_doc_decisions_or_jev(rows_v2[0], "llm-key", client)
                irrelevant_v2 = v2.verify_doc_decisions_or_jev(rows_v2[1], "llm-key", client)
                self.assertAlmostEqual(official_v2["contains_2025_2026_figures"], 0.92)
                self.assertAlmostEqual(irrelevant_v2["contains_2025_2026_figures"], 0.05)

                jev_calls_after_mixed = len([u for u, _ in client.calls if "systemone" in u])
                self.assertEqual(jev_calls_after_mixed, 4)

                # Dead-batch Exa triage reject skips per-URL JEV completely
                dead_rows = v1.exa_search_cached("dead1", "dead-query unrelated", "exa-key", client)
                dead_res = v1.verify_doc_decisions_or_jev(dead_rows[0], "llm-key", client)
                self.assertEqual(dead_res["decision_source"], "exa_search_triage_reject")
                self.assertEqual(dead_res["empirical_authority"], 0.0)
                self.assertEqual(dead_res["contains_2025_2026_figures"], 0.0)
                self.assertEqual(len([u for u, _ in client.calls if "systemone" in u]), jev_calls_after_mixed)

                # Legacy cached doc without exa_search_triage still calls standalone JEV
                legacy_doc = {
                    "url": "https://example.org/legacy",
                    "title": "Legacy cached report",
                    "highlights": "Historical series",
                    "text": "Historical series",
                }
                fallback = v1.verify_doc_decisions_or_jev(legacy_doc, "llm-key", client)
                self.assertAlmostEqual(fallback["empirical_authority"], 0.81)
                self.assertEqual(len([u for u, _ in client.calls if "systemone" in u]), jev_calls_after_mixed + 1)


if __name__ == "__main__":
    unittest.main()
