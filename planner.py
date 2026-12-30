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
- With V2G switched on, each night is solved as a linear programme that tracks
  every vehicle's battery level and may sell energy back at the day-ahead
  price. This is the fast version of v2g.py.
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

# Battery wear in EUR per kWh sold back, from battery_wear.py (NMC about 4 ct, LFP about 1 ct)
WEAR_EUR_KWH = {"VW ID. Buzz Cargo": 0.04, "Mercedes eSprinter": 0.01, "Ford E-Transit": 0.04}
EFF_DISCHARGE = 0.92       # battery to grid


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
    extra_eur_mwh: float = 0.0            # other charges per MWh (taxes, levies), same in both cases
    tariff: tuple | None = None           # time-variable grid fee, see grid_fee(); None = off
    efficiency: float = 0.92
    ready_margin_min: int = 0             # charging must finish this long before departure
    v2g: bool = False                     # allow vehicles to sell energy back
    min_soc_pct: float = 20.0             # never sell below this level
    wear_factor: float = 1.0              # scales WEAR_EUR_KWH (0 = no wear, 2 = double)
    refund_fees: bool = True              # fees and taxes on energy sold back are refunded
    seed: int = 42


def _minutes(window: str) -> tuple:
    a, b = window.split("-")
    to_min = lambda t: int(t[:2]) * 60 + int(t[3:])
    return to_min(a), to_min(b)


def make_tariff(ht_ct, st_ct, nt_ct, ht_windows, nt_windows, quarters) -> tuple:
    """Hashable description of a §14a Module 3 grid fee.
    Prices in ct/kWh (net), windows like "17:00-21:00 22:00-24:00", quarters like "1 4"."""
    return (float(ht_ct), float(st_ct), float(nt_ct),
            tuple(_minutes(w) for w in str(ht_windows).split()),
            tuple(_minutes(w) for w in str(nt_windows).split()),
            tuple(int(q) for q in str(quarters).split()))


def _in_windows(mins, windows):
    hit = np.zeros(len(mins), bool)
    for a, b in windows:
        hit |= (mins >= a) & (mins < b) if a < b else (mins >= a) | (mins < b)
    return hit


def grid_fee(idx: pd.DatetimeIndex, tariff: tuple | None) -> np.ndarray:
    """Grid fee in EUR/MWh for each slot. Outside the active quarters the
    standard rate applies all day. A tariff can also be a tuple of (year, tariff)
    pairs in year order; years outside the list use the nearest year."""
    if tariff is None:
        return np.zeros(len(idx))
    if isinstance(tariff[0], tuple):      # ((year, tariff), ...): rates that change every year
        first, last = tariff[0][0], tariff[-1][0]
        years = np.clip(idx.year.to_numpy(), first, last)
        return np.select([years == y for y, _ in tariff], [grid_fee(idx, t) for _, t in tariff])
    ht, st, nt, ht_w, nt_w, quarters = tariff
    mins = (idx.hour * 60 + idx.minute).to_numpy()
    active = np.isin(idx.quarter.to_numpy(), quarters)
    fee = np.full(len(idx), st)
    fee[active & _in_windows(mins, ht_w)] = ht
    fee[active & _in_windows(mins, nt_w)] = nt
    return fee * 10   # ct/kWh to EUR/MWh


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


def _solve_v2g(buy, sell, cap, start, end, floor, battery, wear, eff, limit_kwh=None):
    """LP for one night with selling back. All prices in EUR/MWh, energy in kWh.
    buy, sell: (T,) price paid and received; cap: (V, T); the rest: (V,).
    Returns charge (V, T), sold (V, T) and energy that could not be charged (V,)."""
    V, T = cap.shape
    vi, ti = np.nonzero(cap > 0)          # ordered by vehicle, then time
    n = len(vi)
    k = np.arange(n)
    first = np.r_[True, vi[1:] != vi[:-1]]
    last = np.r_[vi[1:] != vi[:-1], True]
    # A vehicle that returns below its minimum charge only charges that night. Nobody
    # sells while the buying price is negative.
    may_sell = (start[vi] >= floor[vi]) & (buy[ti] >= 0)
    low = np.minimum(start, floor)[vi]
    # variables: charge (n), sold (n), level at end of slot (n), unmet (V)
    c = np.concatenate([buy[ti] / 1000, wear[vi] - sell[ti] / 1000, np.zeros(n),
                        np.full(V, UNMET_PENALTY / 1000)])
    lb = np.concatenate([np.zeros(2 * n), low, np.zeros(V)])
    ub = np.concatenate([cap[vi, ti], cap[vi, ti] * may_sell, battery[vi], np.full(V, np.inf)])
    # level = level before + eff * charge - sold / EFF_DISCHARGE
    chain = k[~first]
    rows = [k, k, k, chain]
    cols = [k, n + k, 2 * n + k, 2 * n + chain - 1]
    vals = [np.full(n, -eff), np.full(n, 1 / EFF_DISCHARGE), np.ones(n), -np.ones(len(chain))]
    # departure level, or an unmet amount (in grid kWh)
    lv = vi[last]
    m = len(lv)
    rows += [n + np.arange(m)] * 2
    cols += [2 * n + k[last], 3 * n + lv]
    vals += [np.ones(m), np.full(m, eff)]
    a_eq = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n + m, 3 * n + V))
    b_eq = np.concatenate([np.where(first, start[vi], 0.0), end[lv]])
    a_ub = b_ub = None
    if limit_kwh is not None:             # the depot limit holds in both directions
        one = np.ones(n)
        a_ub = coo_matrix((np.concatenate([one, -one, -one, one]),
                           (np.concatenate([ti, ti, T + ti, T + ti]),
                            np.concatenate([k, n + k, k, n + k]))), shape=(2 * T, 3 * n + V))
        b_ub = np.full(2 * T, limit_kwh)
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
                  bounds=np.column_stack([lb, ub]), method="highs")
    if res.x is None:
        raise RuntimeError(f"V2G plan not solved: {res.message}")
    charge, sold = np.zeros_like(cap), np.zeros_like(cap)
    charge[vi, ti], sold[vi, ti] = res.x[:n], res.x[n:2 * n]
    return charge, sold, res.x[3 * n:]


def _v2g_night(sc, fleet, price, fee, cap, start, need, opt, unmet):
    """Charging and selling plan for one night, starting from the smart charging plan."""
    battery = fleet["battery_kwh"].to_numpy(float)
    wear = fleet["model"].map(WEAR_EUR_KWH).to_numpy(float) * sc.wear_factor
    floor = battery * sc.min_soc_pct / 100
    buy = price + fee + sc.extra_eur_mwh
    # Refund the flat charges and the lowest grid fee of the night, so that fees alone
    # can never make selling profitable
    refund = sc.extra_eur_mwh + fee.min() if sc.refund_fees else 0.0
    sell = price + refund
    charge, sold, short = opt.copy(), np.zeros_like(opt), unmet.copy()

    limited = sc.depot_limit_kw is not None
    # Skip vehicles for which no pair of slots covers losses and wear
    inside = cap > 0
    best_sell = np.where(inside & (buy >= 0), sell, -np.inf).max(axis=1) - wear * 1000
    best_buy = np.where(inside, buy, np.inf).min(axis=1)
    pays = (best_sell > best_buy / (sc.efficiency * EFF_DISCHARGE)) & (start >= floor)
    pick = np.arange(len(fleet)) if limited and pays.any() else np.flatnonzero(pays)
    if len(pick):
        charge[pick], sold[pick], short[pick] = _solve_v2g(
            buy, sell, cap[pick], start[pick], start[pick] + sc.efficiency * need[pick],
            floor[pick], battery[pick], wear[pick], sc.efficiency,
            sc.depot_limit_kw * SLOT_H if limited else None)
    level = start[:, None] + np.cumsum(charge * sc.efficiency - sold / EFF_DISCHARGE, axis=1)
    return {"charge": charge, "sold": sold, "soc": level / battery[:, None], "sell_price": sell,
            "wear_eur": sold.sum(axis=1) * wear, "short": short,
            "net_eur": ((charge * buy - sold * sell).sum(axis=1)) / 1000 + sold.sum(axis=1) * wear}


def plan_night(prices: pd.Series, sc: Scenario, d, fleet: pd.DataFrame | None = None):
    """Baseline and optimised schedules for one night (12:00 on day d to 12:00 the next day).

    Returns None if prices are incomplete, otherwise a dict with the slot index,
    prices, plug-in and departure times, energy needs and both schedules (kWh per
    vehicle per slot). Random draws are seeded per night, so any night can be
    recomputed on its own and gives the same result as in a full-period run."""
    fleet = build_fleet(sc) if fleet is None else fleet
    V = len(fleet)
    battery = fleet["battery_kwh"].to_numpy(float)
    slot_kwh = fleet["power_kw"].to_numpy(float) * SLOT_H

    start = pd.Timestamp(d, tz=TZ) + pd.Timedelta(hours=12)
    idx = pd.date_range(start, start + pd.Timedelta(hours=24), freq="15min", inclusive="left")
    price = prices.reindex(idx).to_numpy()
    if np.isnan(price).any():
        return None
    fee = grid_fee(idx, sc.tariff)
    total = price + fee     # what the depot pays per MWh, apart from flat charges
    T = len(idx)
    minutes = (idx - start).total_seconds().to_numpy() / 60
    rng = np.random.default_rng([sc.seed, pd.Timestamp(d).toordinal()])

    # Random plug-in and departure times on the 15-minute grid (minutes after 12:00)
    arr = np.ceil((rng.uniform(sc.arrive_from, sc.arrive_to, V) * 60 - 12 * 60) / 15) * 15
    dep = np.floor((rng.uniform(sc.depart_from, sc.depart_to, V) * 60 + 12 * 60) / 15) * 15
    ready = np.maximum(arr, dep - np.ceil(sc.ready_margin_min / 15) * 15)
    avail = (minutes[None, :] >= arr[:, None]) & (minutes[None, :] < ready[:, None])
    cap = avail * slot_kwh[:, None]

    # Energy to replace from the grid, capped by what the window allows
    use = battery * sc.daily_use_pct / 100 * rng.uniform(0.8, 1.2, V)
    use = np.minimum(use, battery * sc.target_soc_pct / 100)
    need_grid = use / sc.efficiency
    need = np.minimum(need_grid, cap.sum(axis=1))

    base = _fill_in_order(np.arange(T), cap, need)
    if sc.depot_limit_kw is None:
        opt = _fill_in_order(np.argsort(total, kind="stable"), cap, need)
        unmet = np.zeros(V)
    else:
        opt, unmet = _solve_limited(total, cap, need, sc.depot_limit_kw * SLOT_H)
    r = {"idx": idx, "minutes": minutes, "price": price, "fee": fee, "total": total,
         "arr": arr, "dep": dep,
         "ready": ready, "need": need, "short": need_grid - need + unmet,
         "base": base, "opt": opt, "fleet": fleet}
    if sc.v2g:
        start = battery * sc.target_soc_pct / 100 - use      # level on return
        r["v2g"] = _v2g_night(sc, fleet, price, fee, cap, start, need, opt, unmet)
        r["v2g"]["short"] = need_grid - need + r["v2g"]["short"]
    return r


def simulate(prices: pd.Series, sc: Scenario, missing: set = frozenset()):
    """Run baseline and optimised charging for every night in the scenario.

    Returns a dict with per-night results, the per-night load profiles and the
    fleet table."""
    fleet = build_fleet(sc)
    per_night, profile_rows = [], []
    for d in _nights(prices, sc, set(missing)):
        r = plan_night(prices, sc, d, fleet)
        if r is None:
            continue
        p = r["total"] + sc.extra_eur_mwh
        base, opt = r["base"].sum(axis=0), r["opt"].sum(axis=0)
        per_night.append({
            "night": d,
            "energy_mwh": r["need"].sum() / 1000,
            "cost_base": (base * p).sum() / 1000,
            "cost_opt": (opt * p).sum() / 1000,
            "fee_base": (base * r["fee"]).sum() / 1000,
            "fee_opt": (opt * r["fee"]).sum() / 1000,
            "peak_base_kw": base.max() / SLOT_H,
            "peak_opt_kw": opt.max() / SLOT_H,
            "unmet_kwh": r["short"].sum(),
        })
        prof = pd.DataFrame({
            "minute": r["minutes"], "price": r["total"],
            "base_kw": base / SLOT_H, "opt_kw": opt / SLOT_H, "night": d,
        })
        if sc.v2g:
            v = r["v2g"]
            net = v["charge"].sum(axis=0) - v["sold"].sum(axis=0)
            per_night[-1].update({"cost_v2g": v["net_eur"].sum(), "wear_eur": v["wear_eur"].sum(),
                                  "sold_mwh": v["sold"].sum() / 1000,
                                  "unmet_v2g_kwh": v["short"].sum()})
            prof["v2g_kw"] = net / SLOT_H
        profile_rows.append(prof)

    nights_df = pd.DataFrame(per_night)
    profile = pd.concat(profile_rows) if profile_rows else pd.DataFrame()
    return {"nights": nights_df, "profile": profile, "fleet": fleet}


def _runs(sched, idx, price, fleet):
    """Contiguous blocks of a (V, T) schedule: start, end, average kW, kWh, EUR."""
    rows = []
    for v, vid in enumerate(fleet["vehicle_id"]):
        on = np.r_[False, sched[v] > 1e-6, False].astype(int)
        for s, t in zip(np.flatnonzero(np.diff(on) == 1), np.flatnonzero(np.diff(on) == -1)):
            e_kwh = sched[v, s:t].sum()
            rows.append({"vehicle_id": vid, "model": fleet["model"].iat[v],
                         "start": idx[s], "end": idx[s] + pd.Timedelta(minutes=15 * (t - s)),
                         "power_kw": e_kwh / ((t - s) * SLOT_H), "energy_kwh": e_kwh,
                         "cost_eur": (sched[v, s:t] * price[s:t]).sum() / 1000})
    return pd.DataFrame(rows, columns=["vehicle_id", "model", "start", "end", "power_kw",
                                       "energy_kwh", "cost_eur"])


def charging_blocks(r: dict, which: str = "opt") -> pd.DataFrame:
    """Turn a night's schedule into contiguous charging blocks per vehicle:
    vehicle_id, start, end, average power (kW), energy (kWh), cost (EUR)."""
    return _runs(r[which], r["idx"], r["total"], r["fleet"])


def v2g_blocks(r: dict) -> pd.DataFrame:
    """The same for the V2G plan, with an action column. For SELL blocks the cost
    is negative: it is income, before battery wear."""
    v = r["v2g"]
    charge = _runs(v["charge"], r["idx"], r["total"], r["fleet"])
    sell = _runs(v["sold"], r["idx"], -v["sell_price"], r["fleet"])
    charge.insert(2, "action", "CHARGE")
    sell.insert(2, "action", "SELL")
    if sell.empty:
        return charge
    return pd.concat([charge, sell]).sort_values(["vehicle_id", "start"]).reset_index(drop=True)
