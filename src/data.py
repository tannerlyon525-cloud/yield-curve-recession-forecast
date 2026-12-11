"""Fetch FRED / Federal Reserve Board data and cache the raw files with provenance.

Raw CSVs are stored byte-for-byte in data/raw/ together with a manifest (URL, fetch time,
SHA-256, last observation) so every number in the report can be traced to a snapshot.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from io import StringIO
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from . import config as C

MANIFEST = "manifest.json"


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch_all(raw_dir: Path = C.RAW_DIR, timeout: int = 60) -> dict:
    """Download every series (no API key needed) and write raw files + manifest."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(timespec="seconds")
    manifest = {"fetched_at": now, "series": {}}
    jobs = {sid: C.FRED_URL.format(sid=sid) for sid in C.FRED_SERIES}
    jobs["EBP"] = C.EBP_URL
    for sid, url in jobs.items():
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "research-script"})
        r.raise_for_status()
        (raw_dir / f"{sid}.csv").write_bytes(r.content)
        df = _parse(r.content.decode("utf-8"), sid)
        manifest["series"][sid] = {
            "url": url, "sha256": _sha256(r.content), "rows": int(len(df)),
            "first_obs": str(df.dropna().index.min().date()),
            "last_obs": str(df.dropna().index.max().date()),
        }
    (raw_dir / MANIFEST).write_text(json.dumps(manifest, indent=2))
    return manifest


def _parse(text: str, sid: str) -> pd.Series:
    df = pd.read_csv(StringIO(text))
    if sid == "EBP":
        s = pd.Series(df["ebp"].values, index=pd.to_datetime(df["date"]), name="EBP")
    else:
        # FRED writes "." for missing observations; coerce -> NaN
        s = pd.Series(pd.to_numeric(df[sid], errors="coerce").values,
                      index=pd.to_datetime(df["observation_date"]), name=sid)
    return s.sort_index()


def load_raw(raw_dir: Path = C.RAW_DIR) -> dict[str, pd.Series]:
    """Load cached raw series as {series_id: pd.Series}."""
    out = {}
    for sid in list(C.FRED_SERIES) + ["EBP"]:
        p = raw_dir / f"{sid}.csv"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing - run `python run_pipeline.py --fetch` first")
        out[sid] = _parse(p.read_text(), sid)
    return out


def load_manifest(raw_dir: Path = C.RAW_DIR) -> dict:
    return json.loads((raw_dir / MANIFEST).read_text())
