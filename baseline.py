# -*- coding: utf-8 -*-
"""
baseline.py
Baseline charging strategy: every vehicle charges at full charger power from
the moment it plugs in until it has drawn the energy it needs. This is what
happens without any smart charging, and is the reference for the optimiser.

Reads sessions.csv (from fleet.py, or your own fleet) and prices from prices.db.
Writes baseline_schedule.csv: energy drawn per vehicle per 15-minute slot.
"""

import sqlite3

import pandas as pd

DB_PATH = "prices.db"
SESSIONS_CSV = "sessions.csv"
TZ = "Europe/Berlin"
SLOT_H = 0.25           # 15-minute slots


def load_prices(conn):
    """Day-ahead prices in EUR/MWh on a 15-minute grid, indexed in Europe/Berlin time."""
    df = pd.read_sql("SELECT timestamp_utc, price_eur_mwh FROM day_ahead_prices", conn)
    s = pd.Series(df["price_eur_mwh"].values,
                  index=pd.to_datetime(df["timestamp_utc"], utc=True)).sort_index()
    # Hourly prices (before Oct 2025) hold for all four quarter-hours of the hour
    grid = pd.date_range(s.index[0], s.index[-1] + pd.Timedelta(minutes=45), freq="15min")
    return s.reindex(grid).ffill(limit=3).tz_convert(TZ)


def load_sessions(path=SESSIONS_CSV):
    s = pd.read_csv(path)
    for col in ("arrival", "departure"):
        s[col] = pd.to_datetime(s[col], utc=True).dt.tz_convert(TZ)
    s["session_id"] = range(len(s))
    return s


def baseline_schedule(sessions):
    """Charge at full power from arrival until the energy need is met."""
    rows = []
    for ses in sessions.itertuples():
        remaining = ses.energy_needed_kwh
        slot = ses.arrival
        while remaining > 1e-9 and slot < ses.departure:
            kwh = min(ses.charger_kw * SLOT_H, remaining)
            rows.append((ses.session_id, ses.vehicle_id, slot, kwh))
            remaining -= kwh
            slot += pd.Timedelta(minutes=15)
    return pd.DataFrame(rows, columns=["session_id", "vehicle_id", "slot", "energy_kwh"])


def add_cost(schedule, prices):
    """Attach the price of each slot and the cost in EUR (kWh x EUR/MWh / 1000)."""
    out = schedule.copy()
    out["price_eur_mwh"] = prices.reindex(out["slot"]).values
    if out["price_eur_mwh"].isna().any():
        raise ValueError(f"{out['price_eur_mwh'].isna().sum()} slots have no price")
    out["cost_eur"] = out["energy_kwh"] * out["price_eur_mwh"] / 1000
    return out


def summarise(schedule, label):
    energy_mwh = schedule["energy_kwh"].sum() / 1000
    cost = schedule["cost_eur"].sum()
    print(f"{label}: {energy_mwh:.1f} MWh, {cost:,.0f} EUR, "
          f"average {cost / energy_mwh:.1f} EUR/MWh")
    per_vehicle = schedule.groupby("vehicle_id")["cost_eur"].sum().round(0)
    print(per_vehicle.to_string())


if __name__ == "__main__":
    conn = sqlite3.connect(DB_PATH)
    prices = load_prices(conn)
    conn.close()

    sessions = load_sessions()
    schedule = add_cost(baseline_schedule(sessions), prices)

    summarise(schedule, "Baseline (charge on arrival)")
    print(f"\nMarket average over the same period: {prices.mean():.1f} EUR/MWh")

    schedule.to_csv("baseline_schedule.csv", index=False)
    print("Saved baseline_schedule.csv")
