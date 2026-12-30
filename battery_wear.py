# -*- coding: utf-8 -*-
"""
battery_wear.py
What does V2G cost in battery wear? Compares the capacity each battery loses
over the year with smart charging and with V2G, and turns the difference into
EUR per kWh sold. The rounded result is WEAR_EUR_KWH in v2g.py.

Ageing models, both fitted by NREL to tests on large commercial cells:
    NMC  75 Ah pouch cell ("NMC-Gr A")   LFP  250 Ah prismatic cell
Test data: https://doi.org/10.1016/j.est.2023.109042
Equations and parameters: NREL BLAST-Lite, https://github.com/NatLabRockies/BLAST-Lite
(BSD 3-Clause, Copyright (c) 2023 Alliance for Energy Innovation, LLC)

Run optimise.py and v2g.py first: this reads their schedule files and sessions.csv.
Set RUN_PYBAMM = True for the physics-based NMC check (needs: pip install pybamm).
"""

import numpy as np
import pandas as pd

from baseline import load_sessions
from fleet import EFFICIENCY
from v2g import EFF_DISCHARGE

CHEMISTRY = {"VW ID. Buzz Cargo": "NMC", "Ford E-Transit": "NMC", "Mercedes eSprinter": "LFP"}
# Pack prices: BloombergNEF, LFP 88 USD (2026), NMC 128 USD (2025), at 1.066 USD per EUR
PACK_EUR_KWH = {"NMC": 120, "LFP": 83}
END_OF_LIFE_LOSS = 0.30      # battery counts as used up at 70% capacity (usual warranty limit)
YEARS = 8                    # repeat the year this often, since wear is not linear
TEMPERATURES_C = (15, 25)    # battery temperature, assumed constant

RUN_PYBAMM = False
PYBAMM_START, PYBAMM_DAYS = "2026-06-01", 60     # about 2 minutes in total


# ---------- Battery level over the year ----------

def soc_profile(sessions, vehicle, net_kwh):
    """SoC every 15 minutes. Plugged in: from the schedule. On the road: a straight
    line from the departure level to the next arrival level."""
    parts = []
    for ses in sessions[sessions["vehicle_id"] == vehicle].itertuples():
        slots = pd.date_range(ses.arrival, ses.departure, freq="15min").tz_convert("UTC")
        change = net_kwh.get(ses.session_id, pd.Series(dtype=float)).reindex(slots[:-1]).fillna(0)
        soc = ses.soc_arrival + np.r_[0, change.cumsum()] / ses.battery_kwh
        parts.append(pd.Series(soc, index=slots))
    s = pd.concat(parts)
    s = s[~s.index.duplicated()]
    return s.reindex(pd.date_range(s.index[0], s.index[-1], freq="15min")).interpolate()


def by_session(df, net):
    s = pd.Series(net.values, index=pd.to_datetime(df["slot"], utc=True))
    return {sid: s.iloc[idx] for sid, idx in df.groupby("session_id").indices.items()}


# ---------- Ageing models fitted to cell tests ----------

def graphite_potential(soc):
    """Graphite electrode potential in V (Safari and Delacourt 2011)."""
    x = 0.0085 + soc * (0.78 - 0.0085)
    return (0.6379 + 0.5416 * np.exp(-305.5309 * x) + 0.044 * np.tanh(-(x - 0.1958) / 0.1088)
            - 0.1978 * np.tanh((x - 1.0571) / 0.0854) - 0.6875 * np.tanh((x + 0.0117) / 0.0529)
            - 0.0175 * np.tanh((x - 0.5692) / 0.0875))


def rates(chem, temp_c, ua, dod, crate):
    """Calendar and cycling rate, each with its exponent and its unit of time or cycles."""
    k = temp_c + 273.15
    if chem == "NMC":
        t, u = k / 308.15, ua / 0.123
        cal = 8.71e-07 * np.exp(10 * t**3 / u**(1 / 3))
        cyc = np.abs(0.0267 + 1.64 * t**3 * dod**0.5 + 0.011 * np.exp(crate**2 / t**0.5)
                     - 0.44 * np.exp(dod**0.5 * t**2 * crate**0.5))
        return cal.mean(), 0.578, 1e3, cyc, 1.11, 1e4
    cal = 8.37e+04 * np.exp(-5.21e+03 / k) * np.exp(-3.56e+03 * ua / k)
    cyc = (4.38e-08 + 1.55e-08 * dod + 1.68e-07 * crate) * (np.exp(2.19e+03 / k) + np.exp(-1.55e+05 / k))
    return cal.mean(), 0.526, 1, cyc, 0.828, 1


def capacity_loss(soc, chem, temp_c, years=YEARS):
    """Share of capacity lost after repeating the SoC profile, stepping day by day."""
    s = soc.to_numpy()
    days = [s[i:i + 97] for i in range(0, len(s) - 96, 96)]
    steps = []
    for d in days:
        move = np.abs(np.diff(d))
        rate = np.where(move / 0.25 < 0.01, 0, move / 0.25)   # C-rate, averaged over the day
        steps.append((rates(chem, temp_c, graphite_potential(d), d.max() - d.min(),
                            rate.mean()), move.sum() / 2))

    def grow(q, dx, k, p):      # one step along q = k * x**p, from the current loss q
        return k * ((q / k)**(1 / p) + dx)**p
    q_cal = q_cyc = 0.0
    for _ in range(years):
        for (kc, pc, uc, ky, py, uy), cycles in steps:
            q_cal = grow(q_cal, 1 / uc, kc, pc)
            q_cyc = grow(q_cyc, cycles / uy, ky, py)
    return q_cal + q_cyc


# ---------- Physics-based check with PyBaMM (NMC, LG M50 cell) ----------

def pybamm_loss(soc, temp_c=25):
    """Lithium and active material lost (% of a new cell), O'Kane et al. 2022 parameters."""
    import pybamm
    model = pybamm.lithium_ion.SPMe({
        "SEI": "solvent-diffusion limited", "SEI porosity change": "true",
        "lithium plating": "partially reversible", "lithium plating porosity change": "true",
        "particle mechanics": ("swelling and cracking", "swelling only"),
        "SEI on cracks": "true", "loss of active material": "stress-driven"})
    par = pybamm.ParameterValues("OKane2022")
    par["Ambient temperature [K]"] = par["Initial temperature [K]"] = 273.15 + temp_c

    s = soc.to_numpy()
    amps = -np.diff(s) * par["Nominal cell capacity [A.h]"] / 0.25       # discharge is positive
    first = np.r_[0, np.flatnonzero(np.abs(np.diff(amps)) > 1e-6) + 1]   # constant-current blocks
    t, a = [0.0], [amps[0]]
    for prev, i in zip(first, first[1:]):                                # 30 s ramps in between
        t += [i * 900.0, i * 900.0 + 30]
        a += [amps[prev], amps[i]]
    t.append(len(amps) * 900.0)
    a.append(amps[-1])
    t, a = np.array(t), np.array(a)
    par["Current function [A]"] = pybamm.Interpolant(t, a, pybamm.t, interpolator="linear")

    sim = pybamm.Simulation(model, parameter_values=par,
                            solver=pybamm.IDAKLUSolver(rtol=1e-5, atol=1e-7))
    sol = sim.solve(t, initial_soc=float(s[0]), t_interp=t)
    names = ("Loss of lithium inventory [%]",
             "Loss of active material in negative electrode [%]",
             "Loss of active material in positive electrode [%]")
    return [float(np.ptp(sol[n].entries[[0, -1]])) for n in names]


if __name__ == "__main__":
    sessions = load_sessions()
    smart = pd.read_csv("optimised_schedule.csv")
    v2g = pd.read_csv("v2g_schedule.csv")
    smart_net = by_session(smart, smart["energy_kwh"] * EFFICIENCY)
    v2g_net = by_session(v2g, v2g["charge_kwh"] * EFFICIENCY - v2g["sell_kwh"] / EFF_DISCHARGE)
    sold = v2g.groupby("vehicle_id")["sell_kwh"].sum()

    print(f"Capacity lost after {YEARS} years, and wear cost per kWh sold\n")
    print(f"{'Van':<7}{'Cell':<6}{'Temp':>5}{'Smart':>9}{'V2G':>9}{'Sold/yr':>10}{'Wear':>12}")
    for van, ses in sessions.groupby("vehicle_id"):
        chem, battery = CHEMISTRY[ses["model"].iat[0]], ses["battery_kwh"].iat[0]
        a, b = soc_profile(sessions, van, smart_net), soc_profile(sessions, van, v2g_net)
        for temp in TEMPERATURES_C:
            qa, qb = capacity_loss(a, chem, temp), capacity_loss(b, chem, temp)
            cost = (qb - qa) / END_OF_LIFE_LOSS * battery * PACK_EUR_KWH[chem]
            ct = 100 * cost / (YEARS * sold[van])
            print(f"{van:<7}{chem:<6}{temp:>3} C{qa:>9.2%}{qb:>9.2%}{sold[van]:>6.0f} kWh{ct:>9.1f} ct")

    if RUN_PYBAMM:
        van = "VAN_1"
        start = pd.Timestamp(PYBAMM_START, tz="UTC")
        window = slice(start, start + pd.Timedelta(days=PYBAMM_DAYS))
        print(f"\nPyBaMM, {van} (NMC), {PYBAMM_DAYS} days from {PYBAMM_START}: "
              "% lost as lithium / negative / positive electrode")
        for label, net in (("Smart", smart_net), ("V2G", v2g_net)):
            loss = pybamm_loss(soc_profile(sessions, van, net).loc[window])
            print(f"  {label:<6}" + " / ".join(f"{x:.4f}" for x in loss))
