# -*- coding: utf-8 -*-
"""
dashboard.py
Streamlit dashboard for the price-driven charging signal.

Run from the project folder in the Anaconda prompt:
    streamlit run dashboard.py

Needs prices.db, sessions.csv, baseline_schedule.csv and optimised_schedule.csv
(produced by cache_prices.py, fleet.py and optimise.py), plus pyomo and highspy
for the live "what if" re-optimisation of a single night.
"""

import sqlite3

import altair as alt
import pandas as pd
import streamlit as st

from baseline import add_cost, baseline_schedule
from optimise import build_model, extract_schedule, session_slots, solve

st.set_page_config(page_title="Fleet charging signal", page_icon="⚡", layout="wide",
                   initial_sidebar_state="collapsed")

DB_PATH = "prices.db"
TZ = "Europe/Berlin"
SLOT_H = 0.25

# Colour roles (colour-blind-safe categorical slots; text never uses these)
OPTIMISED = "#257de0"   # blue
BASELINE = "#f47230"    # orange
NEUTRAL = "#8c8c8c"     # single-series price line, reads on light and dark themes
MODEL_COLOURS = ["#257de0", "#f47230", "#00b894"]   # first three slots, safe for scatter


# ---------- data ----------

@st.cache_data
def load_prices():
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql("SELECT timestamp_utc, price_eur_mwh FROM day_ahead_prices", conn)
    s = pd.Series(df["price_eur_mwh"].values,
                  index=pd.to_datetime(df["timestamp_utc"], utc=True)).sort_index()
    grid = pd.date_range(s.index[0], s.index[-1] + pd.Timedelta(minutes=45), freq="15min")
    return s.reindex(grid).ffill(limit=3).tz_convert(TZ)


@st.cache_data
def load_schedule(path):
    df = pd.read_csv(path)
    df["slot"] = pd.to_datetime(df["slot"], utc=True).dt.tz_convert(TZ)
    return df


@st.cache_data
def load_sessions():
    df = pd.read_csv("sessions.csv")
    for col in ("arrival", "departure"):
        df[col] = pd.to_datetime(df[col], utc=True).dt.tz_convert(TZ)
    df["session_id"] = range(len(df))
    return df


def naive(s):
    """Altair shows local wall-clock time correctly when timestamps carry no time zone."""
    return s.dt.tz_localize(None)


prices = load_prices()
base = load_schedule("baseline_schedule.csv")
opt = load_schedule("optimised_schedule.csv")
sessions = load_sessions()

cost_b, cost_o = base["cost_eur"].sum(), opt["cost_eur"].sum()
energy_mwh = base["energy_kwh"].sum() / 1000
saving = cost_b - cost_o
n_veh = sessions["vehicle_id"].nunique()

# ---------- look and feel ----------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stMetric, button, input { font-family: 'Inter', sans-serif; }
#MainMenu, footer, header [data-testid="stToolbar"] { visibility: hidden; }
.block-container { padding-top: 1.5rem; max-width: 1200px; }

.hero { background: linear-gradient(135deg, #0b1f3a 0%, #12355f 60%, #1d5fa8 100%);
        border-radius: 18px; padding: 2.4rem 2.6rem 2.2rem; color: #ffffff; margin-bottom: 1.2rem; }
.hero .eyebrow { font-size: .78rem; font-weight: 600; letter-spacing: .14em; text-transform: uppercase;
                 color: #9cc4f2; margin-bottom: .6rem; }
.hero h1 { font-size: 2.5rem; line-height: 1.15; font-weight: 800; margin: 0 0 .7rem; color: #ffffff; padding: 0; }
.hero h1 em { font-style: normal; color: #7fb6f5; }
.hero p { font-size: 1.05rem; color: #d6e4f5; margin: 0; max-width: 46rem; }

.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 0 0 1.6rem; }
.kpi { background: #ffffff; border: 1px solid #e4e7ec; border-radius: 14px; padding: 1.1rem 1.2rem; }
.kpi .label { font-size: .8rem; font-weight: 600; color: #666666; text-transform: uppercase; letter-spacing: .06em; }
.kpi .value { font-size: 1.9rem; font-weight: 800; color: #191919; margin: .25rem 0 .15rem; }
.kpi .note { font-size: .85rem; color: #666666; }
.kpi.accent { border-color: #257de0; box-shadow: 0 0 0 1px #257de0 inset; }
.kpi.accent .value { color: #1d63b8; }
@media (max-width: 800px) { .kpis { grid-template-columns: repeat(2, 1fr); } .hero h1 { font-size: 1.8rem; } }

.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: none; }
.stTabs [role="tab"] { background: #ffffff; border: 1px solid #e4e7ec; border-radius: 999px;
                             padding: .4rem 1.1rem; height: auto; margin-bottom: .6rem; }
.stTabs [role="tab"] p { font-weight: 600; }
.stTabs [role="tab"][aria-selected="true"] { background: #0b1f3a; border-color: #0b1f3a; }
.stTabs [role="tab"][aria-selected="true"] p { color: #ffffff; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
[data-testid="stMetric"] { background: #ffffff; border: 1px solid #e4e7ec; border-radius: 14px; padding: .8rem 1rem; }
</style>
""", unsafe_allow_html=True)

# Consistent chart styling
alt.themes.register("fleet", lambda: {"config": {
    "font": "Inter",
    "view": {"stroke": None},
    "axis": {"labelColor": "#666666", "titleColor": "#666666", "gridColor": "#eef0f3",
             "domainColor": "#d0d4da", "tickColor": "#d0d4da", "labelFontSize": 12,
             "titleFontSize": 12, "titleFontWeight": 500},
    "legend": {"labelColor": "#191919", "labelFontSize": 12},
    "title": {"anchor": "start", "fontSize": 14, "fontWeight": 600, "color": "#191919"},
}})
alt.themes.enable("fleet")

# ---------- hero and headline numbers ----------

period = (f"{prices.index.min():%d %b} to "
          f"{(prices.index.max() - pd.Timedelta(minutes=45)):%d %b %Y}")
st.markdown(f"""
<div class="hero">
  <div class="eyebrow">Smart charging for electric fleets</div>
  <h1>Same {n_veh} vans. Same energy.<br><em>{saving / cost_b:.0%} cheaper</em> to charge.</h1>
  <p>The only change is <b>when</b> they charge. This tool reads German day-ahead electricity
  prices, plans every van's overnight charging at the cheapest quarter-hours, and measures the
  saving against plugging in and charging straight away.</p>
</div>
<div class="kpis">
  <div class="kpi accent"><div class="label">Saved</div>
    <div class="value">{saving:,.0f} EUR</div>
    <div class="note">{saving / cost_b:.1%} less than charging on arrival</div></div>
  <div class="kpi"><div class="label">Per van</div>
    <div class="value">{saving / n_veh:,.0f} EUR</div>
    <div class="note">{period}</div></div>
  <div class="kpi"><div class="label">Price paid</div>
    <div class="value">{cost_o / energy_mwh:.0f} <span style="font-size:1rem;font-weight:600">EUR/MWh</span></div>
    <div class="note">down from {cost_b / energy_mwh:.0f} when charging on arrival</div></div>
  <div class="kpi"><div class="label">Market average</div>
    <div class="value">{prices.mean():.0f} <span style="font-size:1rem;font-weight:600">EUR/MWh</span></div>
    <div class="note">{"the optimised fleet pays less than the market" if cost_o / energy_mwh < prices.mean() else "same period, all hours"}</div></div>
</div>
""", unsafe_allow_html=True)

tab_night, tab_year, tab_vans, tab_how = st.tabs(
    ["One night", "The year", "The vans", "How it works"])

# ---------- tab 1: one night, with a live what-if ----------

with tab_night:
    nights = sorted(sessions["arrival"].dt.date.unique())
    left, right = st.columns([3, 1])
    night = left.select_slider("Pick a night", options=nights, value=nights[-1],
                               format_func=lambda d: d.strftime("%a %d %b %Y"))
    max_kw = int(sessions["charger_kw"].groupby(sessions["vehicle_id"]).max().sum())
    limit = right.slider("What if the depot connection were limited? (kW)",
                         min_value=10, max_value=max_kw, value=max_kw, step=1,
                         help="Re-optimises this night live. At the maximum there is no limit.")

    start = pd.Timestamp(night, tz=TZ) + pd.Timedelta(hours=12)
    end = start + pd.Timedelta(hours=24)
    grid = pd.DataFrame({"slot": pd.date_range(start, end, freq="15min", inclusive="left")})
    night_sessions = sessions[sessions["arrival"].dt.date == night].copy()

    # Baseline and optimised schedules for this night; re-solve live if a limit is set
    night_base = add_cost(baseline_schedule(night_sessions), prices)
    night_opt = opt[opt["session_id"].isin(night_sessions["session_id"])]
    opt_label = "Optimised"
    if limit < max_kw:
        try:
            pairs = session_slots(night_sessions)
            m = build_model(night_sessions, pairs, prices, site_limit_kw=limit)
            solve(m)
            night_opt = add_cost(extract_schedule(m, night_sessions), prices)
            opt_label = f"Optimised, {limit} kW limit"
        except RuntimeError:
            st.warning(f"With only {limit} kW the vans cannot all be full by departure. "
                       f"Try a higher limit.")

    def fleet_kw(schedule, label):
        kw = schedule.groupby("slot")["energy_kwh"].sum() / SLOT_H
        out = grid.merge(kw.rename("kw").reset_index(), on="slot", how="left").fillna({"kw": 0})
        out["strategy"] = label
        return out

    power = pd.concat([fleet_kw(night_base, "Charge on arrival"), fleet_kw(night_opt, opt_label)])
    power["time"] = naive(power["slot"])
    p = grid.assign(price=prices.reindex(grid["slot"]).values)
    p["time"] = naive(p["slot"])

    nb, no = night_base["cost_eur"].sum(), night_opt["cost_eur"].sum()
    m1, m2, m3 = st.columns(3)
    m1.metric("Charge on arrival", f"{nb:,.2f} EUR")
    m2.metric(opt_label, f"{no:,.2f} EUR")
    m3.metric("Saved tonight", f"{nb - no:,.2f} EUR", f"{(nb - no) / nb:.0%}" if nb else None)

    x = alt.X("time:T", title=None,
              axis=alt.Axis(format="%H:%M", grid=False, labelOverlap="greedy", labelFlush=False))
    hover = alt.selection_point(fields=["time"], nearest=True, on="pointerover", empty=False)

    price_line = alt.Chart(p).mark_line(interpolate="step-after", strokeWidth=2,
                                        color=NEUTRAL).encode(
        x=x, y=alt.Y("price:Q", title="Price (EUR/MWh)"))
    price_points = price_line.mark_point(size=60, filled=True, color=NEUTRAL).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("time:T", title="Time", format="%a %H:%M"),
                 alt.Tooltip("price:Q", title="EUR/MWh", format=".1f")],
    ).add_params(hover)
    price_chart = (price_line + price_points).properties(height=200, title="Day-ahead price")

    power_chart = alt.Chart(power).mark_area(interpolate="step-after", opacity=0.35,
                                             line={"strokeWidth": 2}).encode(
        x=x,
        y=alt.Y("kw:Q", title="Fleet charging (kW)", stack=None),
        color=alt.Color("strategy:N", title=None,
                        scale=alt.Scale(domain=[opt_label, "Charge on arrival"],
                                        range=[OPTIMISED, BASELINE]),
                        legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("time:T", title="Time", format="%a %H:%M"),
                 alt.Tooltip("strategy:N", title="Strategy"),
                 alt.Tooltip("kw:Q", title="kW", format=".1f")],
    ).properties(height=220, title="Charging signal: when the fleet draws power")

    st.altair_chart(alt.vconcat(price_chart, power_chart).resolve_scale(x="shared"),
                    use_container_width=True)
    st.caption("Window runs 12:00 to 12:00 the next day. Prices for the whole window are "
               "already published when the vans plug in, so the optimiser needs no forecast.")

# ---------- tab 2: the year ----------

with tab_year:
    monthly = pd.DataFrame({
        "on_arrival": base.groupby(base["slot"].dt.strftime("%Y-%m"))["cost_eur"].sum(),
        "optimised": opt.groupby(opt["slot"].dt.strftime("%Y-%m"))["cost_eur"].sum(),
    })
    monthly["saving_eur"] = monthly["on_arrival"] - monthly["optimised"]
    monthly = monthly.reset_index(names="month")

    st.subheader("Saving per month")
    st.altair_chart(
        alt.Chart(monthly).mark_bar(color=OPTIMISED, cornerRadiusTopLeft=4,
                                    cornerRadiusTopRight=4).encode(
            x=alt.X("month:O", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("saving_eur:Q", title="Saving (EUR)"),
            tooltip=[alt.Tooltip("month:O", title="Month"),
                     alt.Tooltip("saving_eur:Q", title="Saving (EUR)", format=",.0f")],
        ).properties(height=260),
        use_container_width=True,
    )

    # Flexibility: how full is the plug-in window, and how much does that leave to save?
    st.subheader("Flexibility is what pays")
    per_ses = sessions.set_index("session_id")[["vehicle_id", "model", "arrival", "departure",
                                                 "charger_kw", "energy_needed_kwh"]].copy()
    per_ses["on_arrival"] = base.groupby("session_id")["cost_eur"].sum()
    per_ses["optimised"] = opt.groupby("session_id")["cost_eur"].sum()
    hours = (per_ses["departure"] - per_ses["arrival"]).dt.total_seconds() / 3600
    per_ses["window_used_pct"] = 100 * per_ses["energy_needed_kwh"] / (per_ses["charger_kw"] * hours)
    per_ses["saving_pct"] = 100 * (per_ses["on_arrival"] - per_ses["optimised"]) / per_ses["on_arrival"]
    per_ses = per_ses[per_ses["on_arrival"] > 0].reset_index()
    per_ses["night"] = per_ses["arrival"].dt.strftime("%d %b")
    per_ses = per_ses.drop(columns=["arrival", "departure"])

    dots = alt.Chart(per_ses).mark_circle(size=40, opacity=0.6, stroke="white", strokeWidth=1).encode(
            x=alt.X("window_used_pct:Q", title="Share of the plug-in window needed to charge (%)",
                    scale=alt.Scale(zero=False)),
            y=alt.Y("saving_pct:Q", title="Saving vs charging on arrival (%)"),
            color=alt.Color("model:N", title=None,
                            scale=alt.Scale(range=MODEL_COLOURS),
                            legend=alt.Legend(orient="top")),
            tooltip=[alt.Tooltip("vehicle_id:N", title="Van"),
                     alt.Tooltip("model:N", title="Model"),
                     alt.Tooltip("night:N", title="Night"),
                     alt.Tooltip("window_used_pct:Q", title="Window needed (%)", format=".0f"),
                     alt.Tooltip("saving_pct:Q", title="Saving (%)", format=".0f")],
        )
    trend = alt.Chart(per_ses).transform_loess(
        "window_used_pct", "saving_pct", bandwidth=0.5
    ).mark_line(color="#191919", strokeWidth=2, strokeDash=[6, 4]).encode(
        x="window_used_pct:Q", y="saving_pct:Q")
    st.altair_chart((dots + trend).properties(height=340), use_container_width=True)
    st.caption("Each dot is one van on one night. A van that needs most of its plug-in window "
               "just to fill up has little room to wait for cheap hours, so it saves less. "
               "The dashed line shows the trend.")

# ---------- tab 3: the vans ----------

with tab_vans:
    first_row = sessions.drop_duplicates("vehicle_id").set_index("vehicle_id")
    per_vehicle = pd.DataFrame({
        "Model": first_row.get("model"),
        "Battery (kWh)": first_row.get("battery_kwh"),
        "Charger (kW)": first_row["charger_kw"],
        "On arrival (EUR)": base.groupby("vehicle_id")["cost_eur"].sum(),
        "Optimised (EUR)": opt.groupby("vehicle_id")["cost_eur"].sum(),
    })
    per_vehicle["Saved (EUR)"] = per_vehicle["On arrival (EUR)"] - per_vehicle["Optimised (EUR)"]
    per_vehicle["Saved (%)"] = 100 * per_vehicle["Saved (EUR)"] / per_vehicle["On arrival (EUR)"]

    cards = "".join(
        f'<div class="kpi"><div class="label">{vid}</div>'
        f'<div style="font-weight:600;margin-top:.2rem">{row["Model"]}</div>'
        f'<div class="value">{row["Saved (EUR)"]:,.0f} EUR</div>'
        f'<div class="note"><b>{row["Saved (%)"]:.0f}% saved</b><br>'
        f'{row["Battery (kWh)"]:.0f} kWh battery, {row["Charger (kW)"]:.0f} kW charger</div></div>'
        for vid, row in per_vehicle.iterrows()
    )
    st.markdown(f'<div class="kpis" style="grid-template-columns:repeat({len(per_vehicle)},1fr)">'
                f'{cards}</div>', unsafe_allow_html=True)

    st.dataframe(
        per_vehicle.round(0),
        use_container_width=True,
        column_config={
            "Saved (%)": st.column_config.ProgressColumn(
                "Saved (%)", format="%.0f%%", min_value=0, max_value=100),
        },
    )

# ---------- tab 4: how it works ----------

with tab_how:
    st.graphviz_chart("""
        digraph {
            rankdir=LR; node [shape=box, style="rounded", fontname="Helvetica"];
            entsoe [label="ENTSO-E\\nday-ahead prices"];
            db [label="SQLite\\nprices.db"];
            fleet [label="Fleet\\nsessions.csv"];
            base [label="Baseline\\ncharge on arrival"];
            opt [label="Pyomo + HiGHS\\ncost-minimal charging"];
            dash [label="This dashboard"];
            entsoe -> db; db -> base; fleet -> base; db -> opt; fleet -> opt;
            base -> dash; opt -> dash;
        }
    """)
    st.markdown(
        "**The model.** For each van and each 15-minute slot it is plugged in, choose how much "
        "energy to draw, between zero and the charger's limit. Every van must leave with the "
        "energy it needs. Minimise the total cost at day-ahead prices. Optionally, cap the whole "
        "depot's power (try the slider on the first tab).\n\n"
        "**Assumptions.**\n"
        "- Costs are wholesale day-ahead prices only. Grid fees, taxes and supplier margin are "
        "excluded, so the saving in EUR holds but the percentage on a full bill is smaller.\n"
        "- Prices for the whole charging window are known at plug-in (results are published "
        "around 13:00), so no forecast is needed.\n"
        "- Constant charging power, 92% charging efficiency; the fleet does not move the market.\n"
        "- Days without SDAC prices on ENTSO-E are skipped.\n"
        "- Fleet: 2x VW ID. Buzz Cargo (77 kWh), 2x Mercedes eSprinter (113 kWh), "
        "1x Ford E-Transit (68 kWh), all on 11 kW AC chargers; arrival times and states "
        "of charge are simulated."
    )
