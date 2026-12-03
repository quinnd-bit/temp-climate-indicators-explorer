"""Pass 2 Exa.ai 2025-2026 empirical enrichment: deeper full-text extraction & wider JEV threshold."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from .exa_enrich_2026 import (
    BENCH,
    EXA_SEARCH_ENDPOINT,
    LITELLM_ORIGIN,
    WORK,
    build_empirical_decisions,
    extract_json_block,
    load_creds,
    parse_empirical_decisions,
    pick_model,
    sha256_obj,
    verify_doc_decisions_or_jev,
)

PASS2_QUERIES = [
    ("p2_gcb_numbers_2026", 'Global Carbon Budget 2026 "GtC" OR "GtCO2" fossil emissions 2025 2026', "ghg_global"),
    ("p2_edgar_countries_2026", 'EDGAR GHG emissions 2026 report "China" "United States" "India" "Mt CO2eq" 2025', "ghg_national"),
    ("p2_carbon_monitor_2026", 'Carbon Monitor 2025 2026 CO2 emissions China USA India EU27', "ghg_national"),
    ("p2_ember_2026_shares", 'Ember Global Electricity Review 2026 solar wind coal share TWh 2025 2026', "power_all"),
    ("p2_irena_gw_2026", 'IRENA Renewable Capacity Statistics 2026 GW solar wind hydropower 2025', "power_all"),
    ("p2_globalabc_stats_2026", 'Global Status Report for Buildings and Construction 2025-2026 GtCO2 billion codes energy intensity', "bit_buildings"),
    ("p2_iea_buildings_eff_2026", 'IEA buildings operational CO2 emissions energy efficiency investment codes 2024 2025 2026', "bit_buildings"),
    ("p2_copernicus_wmo_2026", 'Copernicus WMO 2026 global mean temperature anomaly 1850-1900 °C 2025 2026', "rReg3_temp"),
    ("p2_mauna_loa_2026", 'NOAA Mauna Loa CO2 ppm monthly annual 2025 2026 CH4 ppb', "rReg3_atmos"),
    ("p2_ev_outlook_2026", 'IEA Global EV Outlook 2026 electric car sales share % million 2025 2026', "transport"),
]


def exa_search_deep(slug: str, query: str, exa_key: str, client: httpx.Client) -> list[dict]:
    cache_dir = WORK / "exa_cache_p2"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cf = cache_dir / f"{slug}.json"
    if cf.exists():
        return json.loads(cf.read_text(encoding="utf-8"))
    resp = client.post(
        EXA_SEARCH_ENDPOINT,
        headers={"x-api-key": exa_key, "Content-Type": "application/json"},
        json={
            "query": query,
            "type": "auto",
            "numResults": 5,
            "startPublishedDate": "2025-01-01T00:00:00.000Z",
            "contents": {
                "highlights": {"numSentences": 7, "highlightsPerUrl": 4},
                "text": {"maxCharacters": 8000},
            },
            "decisions": build_empirical_decisions(query),
        },
        timeout=45.0,
    )
    resp.raise_for_status()
    body = resp.json()
    exa_decisions = parse_empirical_decisions(body.get("decisions"), body.get("requestId"))
    rows = []
    for r in body.get("results", []):
        hl = " ... ".join(str(x).strip() for x in (r.get("highlights") or []) if str(x).strip())
        txt = str(r.get("text") or "").strip()
        row = {
            "slug": slug,
            "url": r.get("url", ""),
            "title": str(r.get("title") or "").strip(),
            "published_date": str(r.get("publishedDate") or "")[:10] or None,
            "highlights": hl[:3200],
            "text": txt[:8000],
        }
        if exa_decisions is not None:
            row["exa_decisions"] = exa_decisions
        rows.append(row)
    cf.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return rows


def build_targeted_menus(inds: pd.DataFrame, obs: pd.DataFrame) -> dict[str, list[dict]]:
    missing = inds[inds["yMax"].fillna(0) < 2026].copy()
    hist_stat = obs.groupby("indicator_id")["val"].agg(["median", "min", "max"]).to_dict("index")

    def to_item(r):
        iid = int(r["id"])
        st = hist_stat.get(iid, {})
        return {
            "id": iid,
            "bitId": r["bitId"] if pd.notna(r["bitId"]) else None,
            "name": r["name"],
            "unit": r["unit"] if pd.notna(r["unit"]) else "",
            "rReg": int(r["rReg"]),
            "yMax": int(r["yMax"]) if pd.notna(r["yMax"]) else None,
            "med": round(float(st["median"]), 4) if "median" in st and np.isfinite(st["median"]) else None,
            "lo": round(float(st["min"]), 4) if "min" in st and np.isfinite(st["min"]) else None,
            "hi": round(float(st["max"]), 4) if "max" in st and np.isfinite(st["max"]) else None,
        }

    def pick(pat, n=40, prefer_obs=True):
        sub = missing[missing["name"].str.contains(pat, case=False, na=False)]
        if prefer_obs:
            sub = sub.sort_values(["obs", "ccnt"], ascending=False)
        return [to_item(r) for _, r in sub.head(n).iterrows()]

    bit_all = [to_item(r) for _, r in missing[missing["bitId"].notna()].iterrows()]
    return {
        "ghg_global": pick(r"co2|greenhouse|ghg|carbon budget|ocean co2|methane|emission", 40),
        "ghg_national": pick(r"co2 emissions|greenhouse gas emissions|per-capita greenhouse|fossil co2|transport sector co2|cement|industrial process", 40),
        "power_all": pick(r"electricity|solar|wind|renewable|coal share|fossil fuel share|natural gas in electricity|carbon intensity of electricity|installed", 45),
        "bit_buildings": bit_all,
        "rReg3_temp": pick(r"temperature anomaly|global warming|surface temperature|heat content|hot days", 35),
        "rReg3_atmos": pick(r"atmospheric co2|mauna loa|ch4|methane.*mole|nitrous oxide|aggi|co2 concentration", 30),
        "transport": pick(r"electric car|ev |transport.*co2|passenger|mobility|vehicle", 35),
    }


def main():
    creds = load_creds()
    inds = pd.read_parquet(WORK / "indicators.parquet")
    countries = pd.read_parquet(WORK / "countries.parquet")
    obs = pd.read_parquet(WORK / "observations.parquet")
    valid_isos = set(countries["iso3"].tolist()) | {"GLOBAL", "EU27"}
    menus = build_targeted_menus(inds, obs)
    existing_keys = set(zip(obs["indicator_id"].astype(int), obs["iso3"].astype(str), obs["year"].astype(int)))

    all_docs = []
    docs_by_bucket: dict[str, list[dict]] = {}
    seen_bucket_url: dict[str, set[str]] = {}

    with httpx.Client(timeout=60.0) as client:
        model = pick_model(creds["litellm"], client)
        for slug, query, bucket in PASS2_QUERIES:
            rows = exa_search_deep(slug, query, creds["exa"], client)
            for d in rows:
                if not d["url"] or not d["title"]:
                    continue
                jev = verify_doc_decisions_or_jev(d, creds["litellm"], client)
                all_docs.append(d)
                if jev["empirical_authority"] >= 0.65 and jev["contains_2025_2026_figures"] >= 0.45:
                    s = seen_bucket_url.setdefault(bucket, set())
                    if d["url"] not in s:
                        s.add(d["url"])
                        docs_by_bucket.setdefault(bucket, []).append(d)

        # Also harvest cached pass-1 bit_buildings docs with rich text
        for slug_old, b_new in [
            ("globalabc_buildings_2026", "bit_buildings"),
            ("iea_buildings_2026", "bit_buildings"),
            ("building_codes_2026", "bit_buildings"),
            ("ember_power_2026", "power_all"),
            ("edgar_ghg_2026", "ghg_national"),
            ("country_chn_2026", "ghg_national"),
            ("country_ind_usa_2026", "ghg_national"),
        ]:
            f = WORK / "exa_cache" / f"{slug_old}.json"
            if f.exists():
                for d in json.loads(f.read_text(encoding="utf-8")):
                    s = seen_bucket_url.setdefault(b_new, set())
                    if d.get("url") and d["url"] not in s:
                        s.add(d["url"])
                        docs_by_bucket.setdefault(b_new, []).append(d)

        extracted = []
        alias_map = {
            "WORLD": "GLOBAL", "EARTH": "GLOBAL", "US": "USA", "UNITED STATES": "USA",
            "CHINA": "CHN", "INDIA": "IND", "EU": "EU27", "EU-27": "EU27", "EUROPEAN UNION": "EU27",
            "UK": "GBR", "UNITED KINGDOM": "GBR", "GERMANY": "DEU", "JAPAN": "JPN",
            "INDONESIA": "IDN", "BRAZIL": "BRA", "SOUTH KOREA": "KOR", "SOUTH AFRICA": "ZAF",
            "FRANCE": "FRA", "POLAND": "POL", "THAILAND": "THA", "RUSSIA": "RUS",
            "VIETNAM": "VNM", "CANADA": "CAN", "AUSTRALIA": "AUS",
        }

        for bucket, docs in docs_by_bucket.items():
            cands = menus.get(bucket, [])
            if not cands:
                continue
            cand_map = {c["id"]: c for c in cands}
            cand_txt = "\n".join(
                f"- id={c['id']} | bitId={c['bitId']} | name=\"{c['name']}\" | unit=\"{c['unit']}\" | yMax={c['yMax']} | med={c['med']} (range {c['lo']}..{c['hi']})"
                for c in cands
            )
            for i in range(0, len(docs), 4):
                chunk = docs[i : i + 4]
                ck = sha256_obj({"v2": True, "bucket": bucket, "urls": [x["url"] for x in chunk], "cands": [c["id"] for c in cands], "model": model})
                cf = WORK / "llm_extract_cache" / f"{ck}.json"
                if cf.exists():
                    extracted.extend(json.loads(cf.read_text(encoding="utf-8")))
                    continue
                doc_txt = "\n\n".join(
                    f"DOC[{idx}] {d['title']} | {d['url']} (pub={d.get('published_date')})\nHIGHLIGHTS: {d.get('highlights','')[:2000]}\nTEXT: {d.get('text','')[:4200]}"
                    for idx, d in enumerate(chunk)
                )
                sys_p = (
                    "Extract strictly verified empirical/preliminary 2024–2026 numbers from these reports matching the target indicators.\n"
                    "Only emit a record when concept, geography (ISO-3 or GLOBAL/EU27), year (2024/2025/2026), and unit match! "
                    "Convert clean SI unit prefixes ONLY when exact (e.g., 10.5 GtC = 10.5 GtC or 38.5 GtCO2 = 38500 MtCO2; % stays %). "
                    "Do NOT invent values or use 2030/2035 policy targets as 2025/2026 observations!\n"
                    'JSON ONLY: {"records": [{"indicator_id": int, "iso3": str, "year": int, "value": float, "unit_matched": str, "doc_index": int, "quote": str}]}'
                )
                resp = client.post(
                    f"{LITELLM_ORIGIN}/v1/chat/completions",
                    headers={"Authorization": f"Bearer {creds['litellm']}", "Content-Type": "application/json"},
                    json={"model": model, "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": f"INDICATORS:\n{cand_txt}\n\nDOCS:\n{doc_txt}"}], "max_tokens": 8192},
                    timeout=150.0,
                )
                resp.raise_for_status()
                try:
                    recs = extract_json_block(resp.json()["choices"][0]["message"]["content"]).get("records", [])
                except Exception:
                    recs = []

                batch_out = []
                for r in recs:
                    if not isinstance(r, dict):
                        continue
                    iid = r.get("indicator_id")
                    if iid not in cand_map:
                        continue
                    cm = cand_map[iid]
                    iso = alias_map.get(str(r.get("iso3", "")).strip().upper(), str(r.get("iso3", "")).strip().upper())
                    if iso not in valid_isos:
                        continue
                    try:
                        yr, val = int(r["year"]), float(r["value"])
                    except Exception:
                        continue
                    if yr not in (2024, 2025, 2026) or not np.isfinite(val):
                        continue
                    unit_l = str(cm["unit"] or "").lower()
                    name_l = str(cm["name"] or "").lower()
                    if "%" in unit_l and "change" not in name_l and "growth" not in name_l and "decline" not in name_l:
                        if val < 0 or val > 100:
                            continue
                    if cm["lo"] is not None and cm["lo"] >= 0 and val < 0 and "change" not in name_l and "anomaly" not in name_l and "flux" not in name_l:
                        continue
                    if cm["med"] is not None and abs(cm["med"]) > 1e-6 and cm["lo"] is not None and cm["lo"] >= 0 and "%" not in unit_l:
                        ratio = val / abs(cm["med"])
                        if cm["hi"] is not None and (val < cm["lo"] * 0.12 or val > max(cm["hi"] * 4.5, 10.0)) and (ratio < 0.12 or ratio > 5.0):
                            continue
                    di = int(r.get("doc_index", 0)) if isinstance(r.get("doc_index"), (int, float)) else 0
                    doc = chunk[di] if 0 <= di < len(chunk) else chunk[0]
                    batch_out.append({
                        "indicator_id": int(iid),
                        "indicator_name": cm["name"],
                        "bit_id": cm["bitId"],
                        "unit": cm["unit"],
                        "iso3": iso,
                        "year": yr,
                        "val": val,
                        "quote": str(r.get("quote", ""))[:350],
                        "url": doc["url"],
                        "title": doc["title"],
                        "bucket": bucket,
                    })
                cf.write_text(json.dumps(batch_out, indent=2, ensure_ascii=False), encoding="utf-8")
                extracted.extend(batch_out)

    # Merge with pass 1
    p1_path = WORK / "exa_2026_observations.parquet"
    merged = {}
    if p1_path.exists():
        for r in pd.read_parquet(p1_path).to_dict("records"):
            merged[(int(r["indicator_id"]), str(r["iso3"]), int(r["year"]))] = r
    for r in extracted:
        k = (int(r["indicator_id"]), str(r["iso3"]), int(r["year"]))
        if k not in existing_keys and k not in merged:
            merged[k] = r

    rows_final = list(merged.values())
    df_final = pd.DataFrame(rows_final)
    df_final.to_parquet(p1_path, index=False)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "passes": 2,
        "new_observations_accepted": int(len(df_final)),
        "unique_indicators_enriched": int(df_final["indicator_id"].nunique()) if len(df_final) else 0,
        "by_year": {str(k): int(v) for k, v in df_final["year"].value_counts().sort_index().items()} if len(df_final) else {},
        "by_iso3": {str(k): int(v) for k, v in df_final["iso3"].value_counts().head(20).items()} if len(df_final) else {},
        "bit_indicators_enriched": int(df_final[df_final["bit_id"].notna()]["indicator_id"].nunique()) if len(df_final) else 0,
        "records": rows_final,
    }
    (BENCH / "exa_2026_enrichment_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
