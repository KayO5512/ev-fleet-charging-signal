# -*- coding: utf-8 -*-
"""
optimise.py
Cost-minimal charging with Pyomo and HiGHS, under the same constraints as the
baseline: each session must draw its energy need between arrival and
departure, and never more than the charger power in any 15-minute slot.

Optionally a site connection limit (SITE_LIMIT_KW) caps the whole depot.

Reads sessions.csv and prices.db, writes optimised_schedule.csv in the same
format as baseline_schedule.csv, and prints the comparison with the baseline.
"""

import sqlite3

import pandas as pd
import pyomo.environ as pyo

from baseline import (DB_PATH, SLOT_H, add_cost, baseline_schedule,
                      load_prices, load_sessions, summarise)

SITE_LIMIT_KW = None    # e.g. 33 to let only three vans charge at full power at once


def session_slots(sessions):
    """Every (session, 15-minute slot) pair in which a vehicle is plugged in."""
    rows = []
    for ses in sessions.itertuples():
        for slot in pd.date_range(ses.arrival, ses.departure, freq="15min", inclusive="left"):
            rows.append((ses.session_id, slot))
    return pd.DataFrame(rows, columns=["session_id", "slot"])


def build_model(sessions, pairs, prices, site_limit_kw=None):
    m = pyo.ConcreteModel()

    keys = list(zip(pairs["session_id"], pairs["slot"]))
    ses = sessions.set_index("session_id")
    price = dict(zip(keys, prices.reindex(pairs["slot"]).values))

    m.P = pyo.Set(initialize=keys, dimen=2)

    # Energy drawn from the grid in each slot (kWh), capped by the charger power
    def bounds(m, s, t):
        return (0, ses.at[s, "charger_kw"] * SLOT_H)
    m.x = pyo.Var(m.P, bounds=bounds)

    # Each session gets exactly its energy need before departure
    slots_of = pairs.groupby("session_id")["slot"].apply(list).to_dict()
    m.energy = pyo.Constraint(
        list(slots_of),
        rule=lambda m, s: sum(m.x[s, t] for t in slots_of[s]) == ses.at[s, "energy_needed_kwh"],
    )

    # Optional: the depot connection limits total power in every slot
    if site_limit_kw is not None:
        sessions_at = pairs.groupby("slot")["session_id"].apply(list).to_dict()
        m.site = pyo.Constraint(
            list(sessions_at),
            rule=lambda m, t: sum(m.x[s, t] for s in sessions_at[t]) <= site_limit_kw * SLOT_H,
        )

    # Minimise cost in EUR (kWh x EUR/MWh / 1000)
    m.cost = pyo.Objective(expr=sum(price[k] * m.x[k] for k in keys) / 1000,
                           sense=pyo.minimize)
    return m


def solve(m):
    result = pyo.SolverFactory("appsi_highs").solve(m, load_solutions=False)
    status = result.solver.termination_condition
    if status != pyo.TerminationCondition.optimal:
        raise RuntimeError(f"No optimal solution ({status}). If SITE_LIMIT_KW is set, "
                           "the depot connection may be too small for the fleet.")
    m.solutions.load_from(result)


def extract_schedule(m, sessions):
    vehicle = sessions.set_index("session_id")["vehicle_id"]
    rows = [(s, vehicle[s], t, pyo.value(m.x[s, t])) for (s, t) in m.P]
    df = pd.DataFrame(rows, columns=["session_id", "vehicle_id", "slot", "energy_kwh"])
    return df[df["energy_kwh"] > 1e-6].sort_values(["session_id", "slot"]).reset_index(drop=True)


if __name__ == "__main__":
    conn = sqlite3.connect(DB_PATH)
    prices = load_prices(conn)
    conn.close()
    sessions = load_sessions()

    pairs = session_slots(sessions)
    print(f"Building model: {len(sessions)} sessions, {len(pairs)} charging variables")
    model = build_model(sessions, pairs, prices, SITE_LIMIT_KW)
    print("Solving with HiGHS ...")
    solve(model)

    optimised = add_cost(extract_schedule(model, sessions), prices)
    baseline = add_cost(baseline_schedule(sessions), prices)

    print()
    summarise(baseline, "Baseline (charge on arrival)")
    print()
    summarise(optimised, "Optimised (Pyomo/HiGHS)")

    saving = baseline["cost_eur"].sum() - optimised["cost_eur"].sum()
    share = saving / baseline["cost_eur"].sum()
    n_vehicles = sessions["vehicle_id"].nunique()
    print(f"\nSaving: {saving:,.0f} EUR ({share:.1%}), "
          f"{saving / n_vehicles:,.0f} EUR per vehicle over the period")

    optimised.to_csv("optimised_schedule.csv", index=False)
    print("Saved optimised_schedule.csv")
