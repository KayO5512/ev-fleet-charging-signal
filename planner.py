# -*- coding: utf-8 -*-
"""
planner.py
Fast scenario engine behind the dashboard. It solves the same problem as
optimise.py (cost-minimal charging within each vehicle's plug-in window, with
charger limits and an optional depot connection limit), but is built for
interactive use:

- Without a depot limit, each vehicle's problem is independent and the
  optimum is exact and simple: fill the cheapest available slots first.
  This is vectorised with NumPy and takes milliseconds for a whole year.
- With a depot limit, vehicles compete for capacity, so each night is solved
  as a linear programme with HiGHS (through SciPy). Energy that cannot be
  delivered is allowed at a high penalty, so the model never fails and the
  shortfall is reported instead.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

TZ = "Europe/Berlin"
SLOT_H = 0.25
UNMET_PENALTY = 10_000.0   # EUR/MWh for energy that cannot be delivered

# Usable battery (kWh) and maximum AC charging power (kW), EU versions, checked Dec 2026
MODELS = {
    "VW ID. Buzz Cargo": (77, 11),
    "Mercedes eSprinter": (113, 11),
    "Ford E-Transit": (68, 11),
}


@dataclass
class Scenario:
    n_vehicles: int = 10
    mix: tuple = (0.4, 0.4, 0.2)          # shares of MODELS, in order
    charger_kw: float = 11.0
    daily_use_pct: float = 55.0           # share of the battery used per day
    target_soc_pct: float = 90.0
    arrive_from: int = 16                 # hour
    arrive_to: int = 19
    depart_from: int = 5
    depart_to: int = 7
    depot_limit_kw: float | None = None   # None = no limit
    weekdays_only: bool = False
    start: str = "2026-01-01"
    end: str = "2026-12-31"
    extra_eur_mwh: float = 0.0            # grid fees and taxes per MWh, same in both cases
    efficiency: float = 0.92
    seed: int = 42


def build_fleet(sc: Scenario) -> pd.DataFrame:
    names = list(MODELS)
    counts = np.floor(np.array(sc.mix) * sc.n_vehicles).astype(int)
    counts[np.argmax(sc.mix)] += sc.n_vehicles - counts.sum()
    rows = []
    for name, n in zip(names, counts):
        battery, ac_max = MODELS[name]
        for _ in range(n):
            rows.append({"model": name, "battery_kwh": battery,
                         "power_kw": min(sc.charger_kw, ac_max)})
    fleet = pd.DataFrame(rows)
    fleet.insert(0, "vehicle_id", [f"V{i + 1:03d}" for i in range(len(fleet))])
    return fleet


def _nights(prices: pd.Series, sc: Scenario, missing: set) -> list:
    days = pd.date_range(sc.start, sc.end, freq="D").date
    have = set(prices.dropna().index.date)
    out = []
    for d in days:
        nxt = d + pd.Timedelta(days=1)
        if d in missing or nxt in missing or d not in have or nxt not in have:
            continue
        if sc.weekdays_only and pd.Timestamp(d).weekday() >= 5:
            continue
        out.append(d)
    return out


def _fill_in_order(order, cap, need):
    """Fill capacity in the given slot order until each vehicle's need is met.
    cap: (V, T) kWh available per slot, need: (V,) kWh. Returns drawn (V, T)."""
    c = cap[:, order]
    before = np.cumsum(c, axis=1) - c
    drawn_sorted = np.clip(need[:, None] - before, 0, c)
    drawn = np.empty_like(drawn_sorted)
    drawn[:, order] = drawn_sorted
    return drawn


def _solve_limited(price, cap, need, limit_kwh):
    """LP for one night with a depot limit. Returns (drawn (V, T), unmet (V,))."""
    V, T = cap.shape
    vi, ti = np.nonzero(cap > 0)
    n = len(vi)
    # variables: x for each available (v, t), then one unmet variable per vehicle
    c = np.concatenate([price[ti], np.full(V, UNMET_PENALTY)]) / 1000
    bounds = [(0, u) for u in cap[vi, ti]] + [(0, None)] * V
    a_eq = coo_matrix((np.ones(n + V), (np.concatenate([vi, np.arange(V)]),
                                        np.arange(n + V))), shape=(V, n + V))
    a_ub = coo_matrix((np.ones(n), (ti, np.arange(n))), shape=(T, n + V))
    res = linprog(c, A_ub=a_ub, b_ub=np.full(T, limit_kwh), A_eq=a_eq, b_eq=need,
                  bounds=bounds, method="highs")
    drawn = np.zeros_like(cap)
    drawn[vi, ti] = res.x[:n]
    return drawn, res.x[n:]


def simulate(prices: pd.Series, sc: Scenario, missing: set = frozenset()):
    """Run baseline and optimised charging for every night in the scenario.

    Returns a dict with per-night results, the average daily load profile
    and the fleet table."""
    rng = np.random.default_rng(sc.seed)
    fleet = build_fleet(sc)
    V = len(fleet)
    battery = fleet["battery_kwh"].to_numpy(float)
    pmax = fleet["power_kw"].to_numpy(float)
    slot_kwh = pmax * SLOT_H
    limit_kwh = None if sc.depot_limit_kw is None else sc.depot_limit_kw * SLOT_H

    nights = _nights(prices, sc, set(missing))
    per_night, profile_rows = [], []
    for d in nights:
        start = pd.Timestamp(d, tz=TZ) + pd.Timedelta(hours=12)
        idx = pd.date_range(start, start + pd.Timedelta(hours=24), freq="15min", inclusive="left")
        price = prices.reindex(idx).to_numpy()
        if np.isnan(price).any():
            continue
        T = len(idx)
        minutes = (idx - start).total_seconds().to_numpy() / 60

        # Random plug-in and departure times on the 15-minute grid
        arr = rng.uniform(sc.arrive_from, sc.arrive_to, V) * 60 - 12 * 60
        dep = rng.uniform(sc.depart_from, sc.depart_to, V) * 60 + 12 * 60
        arr = np.ceil(arr / 15) * 15
        dep = np.floor(dep / 15) * 15
        avail = (minutes[None, :] >= arr[:, None]) & (minutes[None, :] < dep[:, None])
        cap = avail * slot_kwh[:, None]

        # Energy to replace from the grid, capped by what the window allows
        use = battery * sc.daily_use_pct / 100 * rng.uniform(0.8, 1.2, V)
        use = np.minimum(use, battery * sc.target_soc_pct / 100)
        need_grid = use / sc.efficiency
        need = np.minimum(need_grid, cap.sum(axis=1))
        short_window = need_grid - need

        base = _fill_in_order(np.arange(T), cap, need)
        if limit_kwh is None:
            opt = _fill_in_order(np.argsort(price, kind="stable"), cap, need)
            unmet = np.zeros(V)
        else:
            opt, unmet = _solve_limited(price, cap, need, limit_kwh)

        p = price + sc.extra_eur_mwh
        per_night.append({
            "night": d,
            "energy_mwh": need.sum() / 1000,
            "cost_base": (base.sum(axis=0) * p).sum() / 1000,
            "cost_opt": (opt.sum(axis=0) * p).sum() / 1000,
            "peak_base_kw": base.sum(axis=0).max() / SLOT_H,
            "peak_opt_kw": opt.sum(axis=0).max() / SLOT_H,
            "unmet_kwh": unmet.sum() + short_window.sum(),
        })
        profile_rows.append(pd.DataFrame({
            "minute": minutes, "price": price,
            "base_kw": base.sum(axis=0) / SLOT_H, "opt_kw": opt.sum(axis=0) / SLOT_H,
            "night": d,
        }))

    nights_df = pd.DataFrame(per_night)
    profile = pd.concat(profile_rows) if profile_rows else pd.DataFrame()
    return {"nights": nights_df, "profile": profile, "fleet": fleet}
