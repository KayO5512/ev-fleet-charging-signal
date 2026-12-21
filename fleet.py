# -*- coding: utf-8 -*-
"""
fleet.py
A small depot-charged delivery fleet. Each vehicle returns in the evening,
plugs in, and must reach a required state of charge (SoC) by its departure
the next morning. Produces one charging session per vehicle per night and
saves them to sessions.csv.

sessions.csv is the tool's general input format, so any fleet (vans, care
service cars, car-sharing) can be used by supplying a file with these columns:
    vehicle_id, arrival, departure, charger_kw, energy_needed_kwh
(the other columns are informative only).
"""

import sqlite3

import numpy as np
import pandas as pd

DB_PATH = "prices.db"
TZ = "Europe/Berlin"
SEED = 42

# One row per vehicle: model, usable battery (kWh), AC charger power (kW), usual
# plug-in and departure times, SoC on arrival (range) and SoC required at departure.
# Specs (checked Dec 2026, EU versions):
#   VW ID. Buzz Cargo     77 kWh net, 11 kW AC   (Volkswagen newsroom)
#   Mercedes eSprinter   113 kWh usable, 11 kW AC (Mercedes-Benz factsheet; 9.6 kW in US)
#   Ford E-Transit        68 kWh usable, 11.3 kW AC on earlier models (22 kW from 2025)
VEHICLES = pd.DataFrame([
    # id,     model,                 battery, charger, arrive,  depart,  soc_arr_min, soc_arr_max, soc_req
    ("VAN_1", "VW ID. Buzz Cargo",     77,     11,    "17:30", "06:30",   0.20,        0.45,        0.90),
    ("VAN_2", "VW ID. Buzz Cargo",     77,     11,    "18:00", "07:00",   0.20,        0.45,        0.90),
    ("VAN_3", "Mercedes eSprinter",   113,     11,    "18:30", "06:00",   0.15,        0.40,        0.90),
    ("VAN_4", "Mercedes eSprinter",   113,     11,    "17:00", "06:30",   0.15,        0.40,        0.90),
    ("VAN_5", "Ford E-Transit",        68,     11,    "19:00", "07:30",   0.25,        0.50,        0.85),
], columns=["vehicle_id", "model", "battery_kwh", "charger_kw", "arrive", "depart",
            "soc_arr_min", "soc_arr_max", "soc_req"])

JITTER_MIN = 45          # arrival varies by up to +/- 45 min, departure by +/- 15 min
EFFICIENCY = 0.92        # share of grid energy that ends up in the battery


def price_days(conn):
    """Calendar days (Berlin) that have prices, minus the recorded missing days."""
    df = pd.read_sql("SELECT timestamp_utc FROM day_ahead_prices", conn)
    days = set(pd.to_datetime(df["timestamp_utc"], utc=True).dt.tz_convert(TZ).dt.date)
    missing = {pd.Timestamp(d).date() for d in
               pd.read_sql("SELECT day FROM missing_days", conn)["day"]}
    return sorted(days - missing)


def build_sessions(days):
    """One session per vehicle per night, for nights where both days have prices."""
    rng = np.random.default_rng(SEED)
    day_set = set(days)
    rows = []
    for d in days:
        next_d = d + pd.Timedelta(days=1)
        if next_d not in day_set:
            continue
        for v in VEHICLES.itertuples():
            arr = pd.Timestamp(f"{d} {v.arrive}", tz=TZ) \
                + pd.Timedelta(minutes=int(rng.integers(-JITTER_MIN, JITTER_MIN + 1)))
            dep = pd.Timestamp(f"{next_d} {v.depart}", tz=TZ) \
                + pd.Timedelta(minutes=int(rng.integers(-15, 16)))
            # Snap to the 15-minute price grid: plug in at the next slot, leave at the previous one
            arr, dep = arr.ceil("15min"), dep.floor("15min")
            soc_arr = rng.uniform(v.soc_arr_min, v.soc_arr_max)
            energy_kwh = max(0.0, (v.soc_req - soc_arr) * v.battery_kwh) / EFFICIENCY
            hours = (dep - arr).total_seconds() / 3600
            rows.append({
                "vehicle_id": v.vehicle_id,
                "model": v.model,
                "arrival": arr,
                "departure": dep,
                "battery_kwh": v.battery_kwh,
                "charger_kw": v.charger_kw,
                "soc_arrival": round(soc_arr, 3),
                "soc_required": v.soc_req,
                "energy_needed_kwh": round(energy_kwh, 2),   # from the grid
                "feasible": energy_kwh <= v.charger_kw * hours,
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    conn = sqlite3.connect(DB_PATH)
    sessions = build_sessions(price_days(conn))
    conn.close()

    print(sessions.head(10).to_string())
    print(f"\n{len(sessions)} sessions, "
          f"{sessions['arrival'].dt.date.nunique()} nights, "
          f"{sessions['energy_needed_kwh'].sum() / 1000:.1f} MWh in total")
    print(f"Infeasible sessions: {(~sessions['feasible']).sum()}")

    # Save in the general "bring your own fleet" format that the baseline and optimiser read.
    # Times are written in ISO format with their UTC offset, so DST is unambiguous.
    sessions.to_csv("sessions.csv", index=False)
    print("Saved sessions.csv")
