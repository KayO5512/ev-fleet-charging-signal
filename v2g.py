# -*- coding: utf-8 -*-
"""
v2g.py
Vehicle-to-grid (V2G) signal on the day-ahead market, with Pyomo and HiGHS.
For every 15-minute slot a van is plugged in, the model decides whether to
CHARGE, WAIT or SELL, and tracks the battery level (SoC) throughout.

A van only sells when the price gap beats charging losses and battery wear, it
stays above its minimum charge, and it can still be ready by departure.

Compares three cases that all leave each van with the same SoC at departure:
    1. charge on arrival   2. smart charging   3. V2G

Reads sessions.csv and prices.db, writes v2g_schedule.csv.
This is a "what if" simulation: it assumes V2G-capable vans and chargers, and
that fees and taxes on energy sold back are fully netted (wholesale prices only).
"""

import sqlite3

import pandas as pd
import pyomo.environ as pyo

from baseline import (DB_PATH, SLOT_H, add_cost, baseline_schedule,
                      load_prices, load_sessions)
from fleet import EFFICIENCY
from optimise import build_model, extract_schedule, session_slots, solve

# Battery wear per kWh sold, from battery_wear.py: NMC about 4 ct, LFP about 1 ct
WEAR_EUR_KWH = {"VW ID. Buzz Cargo": 0.04, "Ford E-Transit": 0.04, "Mercedes eSprinter": 0.01}
MIN_SOC = 0.20               # a van never sells below this level
EFF_CHARGE = EFFICIENCY      # grid to battery, same as the other cases
EFF_DISCHARGE = 0.92         # battery to grid (assumed), so about 85% round trip


def wear_per_session(sessions, wear):
    """Wear cost per session. wear is one number for all vans, or a dict by model."""
    ses = sessions.set_index("session_id")
    if isinstance(wear, dict):
        return ses["model"].map(wear)
    return pd.Series(wear, index=ses.index)


def build_v2g_model(sessions, pairs, prices, wear=WEAR_EUR_KWH, min_soc=MIN_SOC):
    m = pyo.ConcreteModel()
    keys = list(zip(pairs["session_id"], pairs["slot"]))
    ses = sessions.set_index("session_id")
    price = dict(zip(keys, prices.reindex(pairs["slot"]).values))
    slots_of = pairs.groupby("session_id")["slot"].apply(list).to_dict()

    battery = ses["battery_kwh"].to_dict()
    start = (ses["soc_arrival"] * ses["battery_kwh"]).to_dict()
    # Same energy as the other two cases, so the comparison is like for like
    end = {s: start[s] + EFF_CHARGE * ses.at[s, "energy_needed_kwh"] for s in slots_of}
    slot_max = (ses["charger_kw"] * SLOT_H).to_dict()
    wear_s = wear_per_session(sessions, wear).to_dict()
    if any(pd.isna(w) for w in wear_s.values()):
        raise ValueError("WEAR_EUR_KWH has no value for one of the van models")

    m.P = pyo.Set(initialize=keys, dimen=2)
    m.charge = pyo.Var(m.P, bounds=lambda m, s, t: (0, slot_max[s]))   # kWh bought
    m.sell = pyo.Var(m.P, bounds=lambda m, s, t: (0, slot_max[s]))     # kWh sold

    # Battery level at the end of each slot (kWh). A van that arrives below the
    # minimum charge is allowed to start there, but can never go lower.
    m.level = pyo.Var(m.P, bounds=lambda m, s, t: (min(start[s], min_soc * battery[s]),
                                                   battery[s]))
    previous = {(s, b): a for s, ts in slots_of.items() for a, b in zip(ts, ts[1:])}

    def balance(m, s, t):
        before = m.level[s, previous[s, t]] if (s, t) in previous else start[s]
        return m.level[s, t] == before + EFF_CHARGE * m.charge[s, t] \
            - m.sell[s, t] / EFF_DISCHARGE
    m.balance = pyo.Constraint(m.P, rule=balance)

    m.ready = pyo.Constraint(list(slots_of),
                             rule=lambda m, s: m.level[s, slots_of[s][-1]] == end[s])

    # Two cases need a yes/no choice between charging and selling:
    # - negative prices, where doing both at once would pay just to waste energy
    # - vans that arrive below the minimum charge, which may only sell once above it
    # Everywhere else, doing both at once never pays, so no choice is needed.
    low = {s for s in slots_of if start[s] < min_soc * battery[s]}
    choice = [(s, t) for s, t in keys if price[s, t] < 0 or s in low]
    m.C = pyo.Set(initialize=choice, dimen=2)
    m.selling = pyo.Var(m.C, domain=pyo.Binary)
    m.only_charge = pyo.Constraint(m.C, rule=lambda m, s, t:
                                   m.charge[s, t] <= slot_max[s] * (1 - m.selling[s, t]))
    m.only_sell = pyo.Constraint(m.C, rule=lambda m, s, t:
                                 m.sell[s, t] <= slot_max[s] * m.selling[s, t])
    m.reserve = pyo.Constraint([k for k in choice if k[0] in low], rule=lambda m, s, t:
                               m.level[s, t] >= min_soc * battery[s] * m.selling[s, t])

    # Net cost in EUR: energy bought, minus energy sold, plus battery wear
    m.cost = pyo.Objective(
        expr=sum(price[k] / 1000 * (m.charge[k] - m.sell[k]) + wear_s[k[0]] * m.sell[k]
                 for k in keys),
        sense=pyo.minimize)
    return m


def extract_v2g(m, sessions, prices):
    """The signal: one row per van and slot with charge / wait / sell and the SoC."""
    ses = sessions.set_index("session_id")
    df = pd.DataFrame([(s, t, pyo.value(m.charge[s, t]), pyo.value(m.sell[s, t]),
                        pyo.value(m.level[s, t])) for s, t in m.P],
                      columns=["session_id", "slot", "charge_kwh", "sell_kwh", "level_kwh"])
    df.insert(1, "vehicle_id", df["session_id"].map(ses["vehicle_id"]))
    df["soc"] = df["level_kwh"] / df["session_id"].map(ses["battery_kwh"])
    df["price_eur_mwh"] = prices.reindex(df["slot"]).values
    df["signal"] = "WAIT"
    df.loc[df["charge_kwh"] > 1e-6, "signal"] = "CHARGE"
    df.loc[df["sell_kwh"] > 1e-6, "signal"] = "SELL"
    return df


def totals(v2g, sessions, wear=WEAR_EUR_KWH):
    """Yearly EUR and kWh figures for the V2G case."""
    p = v2g["price_eur_mwh"] / 1000
    bought, sold = (v2g["charge_kwh"] * p).sum(), (v2g["sell_kwh"] * p).sum()
    wear_eur = (v2g["session_id"].map(wear_per_session(sessions, wear)) * v2g["sell_kwh"]).sum()
    return {"bought_eur": bought, "sold_eur": sold, "wear_eur": wear_eur,
            "net_eur": bought - sold + wear_eur, "sold_kwh": v2g["sell_kwh"].sum()}


if __name__ == "__main__":
    conn = sqlite3.connect(DB_PATH)
    prices = load_prices(conn)
    conn.close()
    sessions = load_sessions()
    pairs = session_slots(sessions)

    arrival = add_cost(baseline_schedule(sessions), prices)["cost_eur"].sum()

    print("Solving smart charging ...")
    smart_model = build_model(sessions, pairs, prices)
    solve(smart_model)
    smart_schedule = add_cost(extract_schedule(smart_model, sessions), prices)
    smart = smart_schedule["cost_eur"].sum()

    print("Solving V2G (this can take a minute or two) ...")
    v2g_model = build_v2g_model(sessions, pairs, prices)
    solve(v2g_model)
    v2g = extract_v2g(v2g_model, sessions, prices)
    r = totals(v2g, sessions)

    n = sessions["vehicle_id"].nunique()
    print(f"\n1. Charge on arrival : {arrival:>8,.0f} EUR")
    print(f"2. Smart charging    : {smart:>8,.0f} EUR")
    print(f"3. V2G, net          : {r['net_eur']:>8,.0f} EUR")
    print(f"     energy bought   : {r['bought_eur']:>8,.0f} EUR")
    print(f"     energy sold     : {-r['sold_eur']:>8,.0f} EUR  ({r['sold_kwh'] / 1000:.1f} MWh)")
    print(f"     battery wear    : {r['wear_eur']:>8,.0f} EUR")
    gain = smart - r["net_eur"]
    print(f"\nV2G earns {gain:,.0f} EUR on top of smart charging, "
          f"{gain / n:,.0f} EUR per van over the period")

    print("\nPer van:  kWh sold   gain over smart charging (EUR)")
    smart_v = smart_schedule.groupby("vehicle_id")["cost_eur"].sum()
    for van, d in v2g.groupby("vehicle_id"):
        t = totals(d, sessions)
        print(f"  {van}  {t['sold_kwh']:>8,.0f}   {smart_v[van] - t['net_eur']:>6,.0f}")

    v2g.to_csv("v2g_schedule.csv", index=False, float_format="%.4f")
    print("Saved v2g_schedule.csv")
