# -*- coding: utf-8 -*-
"""
cache_prices.py
Downloads DE-LU day-ahead (SDAC) prices from ENTSO-E month by month and
stores them in a local SQLite database (prices.db). Safe to re-run:
existing timestamps are overwritten, not duplicated.

Days for which ENTSO-E has no SDAC price are listed in the table
missing_days, so later steps can skip them.
"""

import os
import sqlite3
import time

import pandas as pd
from dotenv import load_dotenv
from entsoe import EntsoePandasClient

DB_PATH = "prices.db"
ZONE = "DE_LU"          # entsoe-py maps this to EIC 10Y1001A1001A82H
TZ = "Europe/Berlin"
RETRIES = 3


def init_db(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS day_ahead_prices (
            timestamp_utc  TEXT PRIMARY KEY,   -- start of period, UTC, ISO format
            price_eur_mwh  REAL    NOT NULL,
            resolution_min INTEGER NOT NULL    -- 15 since Oct 2025, 60 before
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS missing_days (
            day TEXT PRIMARY KEY               -- Europe/Berlin calendar date
        )
    """)


def remove_old_backfill(conn):
    """
    One-off clean-up. The previous version filled gaps with classificationSequence 2,
    which is a separate local auction, not SDAC. Remove those rows.
    """
    exists = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='filled_days'"
    ).fetchone()
    if not exists:
        return
    days = [r[0] for r in conn.execute("SELECT day FROM filled_days")]
    df = pd.read_sql("SELECT timestamp_utc FROM day_ahead_prices", conn)
    local_day = pd.to_datetime(df["timestamp_utc"], utc=True).dt.tz_convert(TZ).dt.date.astype(str)
    to_delete = df.loc[local_day.isin(days), "timestamp_utc"].tolist()
    with conn:
        conn.executemany("DELETE FROM day_ahead_prices WHERE timestamp_utc = ?",
                         [(t,) for t in to_delete])
        conn.execute("DROP TABLE filled_days")
    print(f"Removed {len(to_delete)} non-SDAC rows for {days}")


def safe_error(e, api_key):
    """Error text with the API token hidden (ENTSO-E puts it in the URL)."""
    msg = f"{type(e).__name__}: {e}"
    return msg.replace(api_key, "***") if api_key else msg


def to_rows(prices):
    """Turn a price Series into (timestamp_utc, price, resolution_min) tuples."""
    idx = prices.index.tz_convert("UTC")
    # Period length = gap to the next timestamp, so 24 and 96 periods a day both work
    gaps = pd.Series(idx).diff().shift(-1).dt.total_seconds() / 60
    gaps = gaps.fillna(gaps.median() if len(gaps) > 1 else 60).astype(int)
    return [
        (ts.isoformat(), float(p), int(g))
        for ts, p, g in zip(idx, prices.values, gaps)
    ]


def fetch_chunk(client, start, end, api_key):
    """Fetch one chunk, retrying on temporary server errors (such as 599)."""
    for attempt in range(1, RETRIES + 1):
        try:
            prices = client.query_day_ahead_prices(ZONE, start=start, end=end)
            return prices[(prices.index >= start) & (prices.index < end)]
        except Exception as e:
            msg = safe_error(e, api_key)
            print(f"  attempt {attempt} failed: {msg}")
            if "401" in msg or "Unauthorized" in msg:
                print("  The token was refused, so there is no point retrying.")
                return None
            if attempt < RETRIES:
                time.sleep(5 * attempt)
    return None


def record_missing_days(conn, start, last_day):
    """Store every Berlin calendar day from start to last_day that has no rows."""
    df = pd.read_sql("SELECT timestamp_utc FROM day_ahead_prices", conn)
    have = set(pd.to_datetime(df["timestamp_utc"], utc=True).dt.tz_convert(TZ).dt.date)
    days = pd.date_range(start.date(), last_day)
    missing = [str(d.date()) for d in days if d.date() not in have]
    with conn:
        conn.execute("DELETE FROM missing_days WHERE day >= ? AND day <= ?",
                     (str(start.date()), str(last_day)))
        conn.executemany("INSERT INTO missing_days VALUES (?)", [(d,) for d in missing])
    return missing


def cache_prices(start_date="2026-01-01", end_date=None):
    load_dotenv(override=True)   # always read the current token from .env
    api_key = os.getenv("ENTSOE_API_KEY")
    # Our own retry loop (fetch_chunk) handles retries, so switch off the slow built-in one
    client = EntsoePandasClient(api_key=api_key, retry_count=1, retry_delay=5, timeout=60)

    today = pd.Timestamp.now(tz=TZ).normalize()
    start = pd.Timestamp(start_date, tz=TZ)
    if end_date is None:
        # up to and including tomorrow, in case tomorrow's auction has cleared
        end = today + pd.DateOffset(days=2)
    else:
        end = pd.Timestamp(end_date, tz=TZ)

    conn = sqlite3.connect(DB_PATH)
    init_db(conn)
    remove_old_backfill(conn)

    chunk_start = start
    any_ok = False
    while chunk_start < end:
        chunk_end = min(chunk_start + pd.DateOffset(months=1), end)
        prices = fetch_chunk(client, chunk_start, chunk_end, api_key)
        if prices is None:
            print(f"{chunk_start.date()} to {chunk_end.date()}: gave up")
            if not any_ok:
                print("The first request failed, so the download stops here. Check the token "
                      "and your connection, then try again.")
                break
        else:
            any_ok = True
            rows = to_rows(prices)
            with conn:
                conn.executemany(
                    "INSERT OR REPLACE INTO day_ahead_prices VALUES (?, ?, ?)", rows
                )
            print(f"{chunk_start.date()} to {chunk_end.date()}: {len(rows)} rows")
        chunk_start = chunk_end
        time.sleep(1)   # be polite to the API

    # Tomorrow is only published around 13:00, so only check up to today
    last_day = min(end - pd.Timedelta(days=1), today).date()
    missing = record_missing_days(conn, start, last_day)
    if missing:
        print(f"\nNo SDAC prices on ENTSO-E for: {missing} (saved in table missing_days)")

    n, first, last = conn.execute(
        "SELECT COUNT(*), MIN(timestamp_utc), MAX(timestamp_utc) FROM day_ahead_prices"
    ).fetchone()
    print(f"\nDatabase now holds {n} rows, from {first} to {last} (UTC)")
    conn.close()


if __name__ == "__main__":
    import sys
    # "python cache_prices.py 14" refreshes only the last 14 days (used by the daily update);
    # without an argument the whole period from 1 January 2026 is downloaded.
    if len(sys.argv) > 1:
        days = int(sys.argv[1])
        cache_prices(start_date=str((pd.Timestamp.now(tz=TZ) - pd.Timedelta(days=days)).date()))
    else:
        cache_prices()
