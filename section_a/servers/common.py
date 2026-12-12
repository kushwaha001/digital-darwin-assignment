"""Shared helpers for the three MCP servers: paths, DB access and IST time handling."""
from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
ROOT = Path(__file__).resolve().parent.parent


def db_path() -> str:
    return os.environ.get("DATA_DB") or str(ROOT / "data" / "saathi.db")


def docs_dir() -> Path:
    return Path(os.environ.get("DOCS_DIR") or (ROOT / "data" / "kb"))


def connect() -> sqlite3.Connection:
    path = db_path()
    if not Path(path).exists():
        raise FileNotFoundError(f"database not found at {path}")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def parse_ts(value: str | None) -> datetime | None:
    """Parse an ISO 8601 string. Naive values are taken as IST."""
    if value is None or str(value).strip() == "":
        return None
    text = str(value).strip().replace("Z", "+00:00")
    if " " in text and "T" not in text:
        text = text.replace(" ", "T", 1)
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=IST)
    return dt


def parse_as_of(value: str | None) -> datetime:
    dt = parse_ts(value)
    return dt if dt is not None else datetime.now(IST)


def parse_date_end(value: str | None) -> datetime | None:
    """tier_valid_until may be a date or a datetime. A bare date is valid until the end of that day (IST)."""
    if value is None or str(value).strip() == "":
        return None
    text = str(value).strip()
    if len(text) == 10:
        d = datetime.fromisoformat(text)
        return d.replace(hour=23, minute=59, second=59, tzinfo=IST)
    return parse_ts(text)


def rows(cur) -> list[dict]:
    return [dict(r) for r in cur.fetchall()]
