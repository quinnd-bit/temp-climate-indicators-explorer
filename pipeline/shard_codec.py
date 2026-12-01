"""Codec for Climate Indicators Explorer HTML DATA payload and .js gzip-base64 shards."""
from __future__ import annotations

import base64
import gzip
import json
import re
from pathlib import Path
from typing import Any

_SHARD_RE = re.compile(
    r'^window\.__CI_SHARD_CB&&window\.__CI_SHARD_CB\("([^"]+)","([A-Za-z0-9+/=]+)"\);\s*$'
)
_PAYLOAD_RE = re.compile(
    r'(<script id="payload-gz" type="application/octet-stream">)([A-Za-z0-9+/=]+)(</script>)'
)


def decode_shard_file(path: Path) -> tuple[str, dict[str, Any]]:
    raw = path.read_text(encoding="utf-8")
    m = _SHARD_RE.match(raw)
    if not m:
        raise ValueError(f"Unrecognized shard JS envelope in {path}")
    shard_id, b64 = m.group(1), m.group(2)
    payload = json.loads(gzip.decompress(base64.b64decode(b64)).decode("utf-8"))
    return shard_id, payload


def encode_shard_file(path: Path, shard_id: str, payload: dict[str, Any]) -> None:
    serialized = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    compressed = gzip.compress(serialized, compresslevel=6, mtime=0)
    b64 = base64.b64encode(compressed).decode("ascii")
    path.write_text(
        f'window.__CI_SHARD_CB&&window.__CI_SHARD_CB("{shard_id}","{b64}");',
        encoding="utf-8",
    )


def decode_html_data(html_path: Path) -> dict[str, Any]:
    html = html_path.read_text(encoding="utf-8")
    m = _PAYLOAD_RE.search(html)
    if not m:
        raise ValueError(f"Missing #payload-gz script tag in {html_path}")
    return json.loads(gzip.decompress(base64.b64decode(m.group(2))).decode("utf-8"))


def encode_html_data(html_path: Path, data: dict[str, Any]) -> None:
    html = html_path.read_text(encoding="utf-8")
    m = _PAYLOAD_RE.search(html)
    if not m:
        raise ValueError(f"Missing #payload-gz script tag in {html_path}")
    serialized = json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    compressed = gzip.compress(serialized, compresslevel=6, mtime=0)
    b64 = base64.b64encode(compressed).decode("ascii")
    updated = html[: m.start(2)] + b64 + html[m.end(2) :]
    html_path.write_text(updated, encoding="utf-8")
