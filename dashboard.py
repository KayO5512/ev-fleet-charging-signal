# -*- coding: utf-8 -*-
"""
dashboard.py
Fleet Charging Planner: an interactive Streamlit app that estimates what
price-aware overnight charging saves an electric fleet, using real German
day-ahead prices (ENTSO-E, DE-LU).

Run from the project folder:
    streamlit run dashboard.py

Needs prices.db (from cache_prices.py). The scenario engine is planner.py.
"""

import sqlite3
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from planner import MODELS, Scenario, simulate

st.set_page_config(page_title="Fleet Charging Planner", page_icon="⚡", layout="wide",
                   initial_sidebar_state="expanded")

DB_PATH = "prices.db"
TZ = "Europe/Berlin"

NAVY = "#0b1f3a"
OPTIMISED = "#257de0"   # categorical slot 1
BASELINE = "#f47230"    # categorical slot 2
NEUTRAL = "#8c8c8c"

# ---------- look and feel ----------

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, label {{ font-family: 'Inter', sans-serif; }}
#MainMenu, footer {{ visibility: hidden; }}
.block-container {{ padding-top: 3.2rem; max-width: 1280px; }}

section[data-testid="stSidebar"] {{ background: {NAVY}; }}
section[data-testid="stSidebar"] * {{ color: #e8eef7; }}
section[data-testid="stSidebar"] h2 {{ font-size: .78rem; letter-spacing: .14em; text-transform: uppercase;
    color: #9cc4f2 !important; margin: 1.2rem 0 .2rem; }}
section[data-testid="stSidebar"] [data-baseweb="select"] * {{ color: #191919; }}
section[data-testid="stSidebar"] [data-baseweb="input"] *,
section[data-testid="stSidebar"] input {{ color: #191919 !important; -webkit-text-fill-color: #191919; }}

.topbar {{ display: flex; justify-content: space-between; align-items: flex-end;
          border-bottom: 1px solid #e4e7ec; padding-bottom: .9rem; margin-bottom: 1.2rem; }}
.topbar .product {{ font-size: 1.6rem; font-weight: 800; color: {NAVY}; letter-spacing: -.01em; }}
.topbar .tagline {{ color: #666666; font-size: .95rem; margin-top: .15rem; }}
.topbar .badge {{ font-size: .75rem; color: #1d63b8; background: #e8f1fc; border-radius: 999px;
                 padding: .3rem .75rem; font-weight: 600; white-space: nowrap; }}

.answer {{ background: linear-gradient(135deg, {NAVY} 0%, #12355f 60%, #1d5fa8 100%);
          border-radius: 16px; padding: 1.6rem 2rem; color: #ffffff; margin-bottom: 1rem; }}
.answer .q {{ font-size: .78rem; letter-spacing: .14em; text-transform: uppercase; color: #9cc4f2; }}
.answer .a {{ font-size: 1.55rem; line-height: 1.35; font-weight: 700; margin-top: .4rem; }}
.answer .a b {{ color: #7fb6f5; }}

.kpis {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-bottom: 1.4rem; }}
.kpi {{ background: #ffffff; border: 1px solid #e4e7ec; border-radius: 14px; padding: 1rem 1.1rem; }}
.kpi .label {{ font-size: .72rem; font-weight: 600; color: #666666; text-transform: uppercase; letter-spacing: .07em; }}
.kpi .value {{ font-size: 1.6rem; font-weight: 800; color: #191919; margin: .3rem 0 .1rem; }}
.kpi .unit {{ font-size: .9rem; font-weight: 600; }}
.kpi .note {{ font-size: .8rem; color: #666666; }}
@media (max-width: 900px) {{ .kpis {{ grid-template-columns: repeat(2, 1fr); }} }}

.stTabs [role="tab"] {{ background: #ffffff; border: 1px solid #e4e7ec; border-radius: 999px;
                       padding: .4rem 1.1rem; height: auto; margin-bottom: .6rem; }}
.stTabs [role="tab"] p {{ font-weight: 600; }}
.stTabs [role="tab"][aria-selected="true"] {{ background: {NAVY}; border-color: {NAVY}; }}
.stTabs [role="tab"][aria-selected="true"] p {{ color: #ffffff; }}
</style>
""", unsafe_allow_html=True)

alt.themes.register("planner", lambda: {"config": {
    "font": "Inter", "view": {"stroke": None},
    "axis": {"labelColor": "#666666", "titleColor": "#666666", "gridColor": "#eef0f3",
             "domainColor": "#d0d4da", "tickColor": "#d0d4da", "labelFontSize": 12,
             "titleFontSize": 12, "titleFontWeight": 500},
    "legend": {"labelColor": "#191919", "labelFontSize": 12},
    "title": {"anchor": "start", "fontSize": 14, "fontWeight": 600, "color": "#191919"},
}})
alt.themes.enable("planner")


# ---------- data ----------

@st.cache_data
def load_prices():
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql("SELECT timestamp_utc, price_eur_mwh FROM day_ahead_prices", conn)
        missing = pd.read_sql("SELECT day FROM missing_days", conn)["day"]
    s = pd.Series(df["price_eur_mwh"].values,
                  index=pd.to_datetime(df["timestamp_utc"], utc=True)).sort_index()
    grid = pd.date_range(s.index[0], s.index[-1], freq="15min")
    prices = s.reindex(grid).ffill(limit=3).tz_convert(TZ)
    return prices, frozenset(pd.Timestamp(d).date() for d in missing)


@st.cache_data(show_spinner=False)
def run(sc: Scenario):
    prices, missing = load_prices()
    return simulate(prices, sc, missing)


prices, missing = load_prices()
first_day, last_day = prices.index.min().date(), prices.index.max().date()

# ---------- control panel ----------

with st.sidebar:
    st.markdown("### ⚡ Configure your fleet")

    st.markdown("## Fleet")
    n_vehicles = st.slider("Number of vehicles", 1, 200, 20)
    mix_choice = st.selectbox(
        "Vehicle mix",
        ["Mixed delivery fleet"] + list(MODELS),
        help="Mixed: 40% VW ID. Buzz Cargo, 40% Mercedes eSprinter, 20% Ford E-Transit.")
    mix = (0.4, 0.4, 0.2) if mix_choice == "Mixed delivery fleet" else \
        tuple(1.0 if m == mix_choice else 0.0 for m in MODELS)
    daily_use = st.slider("Battery used per day (%)", 10, 90, 55,
                          help="How much of the battery a typical day of driving empties.")

    st.markdown("## Depot")
    charger_kw = st.select_slider("Charger power per vehicle (kW)", [3.7, 7.4, 11.0, 22.0], 11.0,
                                  help="All three van models accept up to 11 kW AC, so 22 kW "
                                       "chargers do not charge them faster.")
    limit_on = st.toggle("Limit the depot's grid connection", value=False)
    depot_limit = None
    if limit_on:
        depot_limit = st.slider("Grid connection (kW)", 10, int(n_vehicles * 11),
                                max(10, int(n_vehicles * 11 * 0.4)), step=5,
                                help="Total power all chargers may draw at once.")

    st.markdown("## Schedule")
    arrive = st.slider("Vehicles return between", 12, 23, (16, 19), format="%d:00")
    depart = st.slider("Vehicles leave between", 3, 11, (5, 7), format="%d:00")
    weekdays_only = st.toggle("Weekdays only", value=False)

    st.markdown("## Costs")
    extra = st.number_input("Grid fees and taxes (EUR/MWh)", 0, 400, 0, step=10,
                            help="Added to every MWh in both strategies. It leaves the euro "
                                 "saving unchanged and shows the saving as a share of the full bill.")
    period = st.date_input("Period", (first_day, last_day), min_value=first_day,
                           max_value=last_day)

if not isinstance(period, tuple) or len(period) != 2:
    st.info("Pick a start and an end date for the period.")
    st.stop()

sc = Scenario(n_vehicles=n_vehicles, mix=mix, charger_kw=charger_kw, daily_use_pct=daily_use,
              arrive_from=arrive[0], arrive_to=arrive[1], depart_from=depart[0],
              depart_to=depart[1], depot_limit_kw=depot_limit, weekdays_only=weekdays_only,
              start=str(period[0]), end=str(period[1]), extra_eur_mwh=extra)

with st.spinner("Optimising every night of the period..."):
    res = run(sc)
nights, profile, fleet = res["nights"], res["profile"], res["fleet"]

# ---------- header and answer ----------

st.markdown(f"""
<div class="topbar">
  <div><div class="product">Fleet Charging Planner</div>
  <div class="tagline">What does price-aware overnight charging save an electric fleet?</div></div>
  <div class="badge">Real German day-ahead prices · ENTSO-E · 15-minute resolution</div>
</div>""", unsafe_allow_html=True)

if nights.empty:
    st.warning("No complete nights in this period. Choose a longer period.")
    st.stop()

cb, co = nights["cost_base"].sum(), nights["cost_opt"].sum()
saving, share = cb - co, (cb - co) / cb if cb else 0
energy = nights["energy_mwh"].sum()
n_nights = len(nights)
per_vehicle_year = saving / n_vehicles * 365 / n_nights
peak_b, peak_o = nights["peak_base_kw"].max(), nights["peak_opt_kw"].max()
unmet = nights["unmet_kwh"].sum()
period_txt = f"{pd.Timestamp(period[0]):%d %b %Y} to {pd.Timestamp(period[1]):%d %b %Y}"
fleet_txt = (f"{n_vehicles} {'vehicle' if n_vehicles == 1 else 'vehicles'}"
             f" ({escape(mix_choice.lower() if mix_choice.startswith('Mixed') else mix_choice)})")

st.markdown(f"""
<div class="answer">
  <div class="q">Your scenario · {period_txt}</div>
  <div class="a">Charging {fleet_txt} at the cheapest hours instead of on arrival
  would have cut the electricity bill by <b>{saving:,.0f} EUR ({share:.0%})</b>,
  about <b>{per_vehicle_year:,.0f} EUR per vehicle per year</b>.</div>
</div>
<div class="kpis">
  <div class="kpi"><div class="label">Cost, charge on arrival</div>
    <div class="value">{cb:,.0f} <span class="unit">EUR</span></div>
    <div class="note">{energy:,.1f} MWh over {n_nights} nights</div></div>
  <div class="kpi"><div class="label">Cost, optimised</div>
    <div class="value">{co:,.0f} <span class="unit">EUR</span></div>
    <div class="note">same energy, same departure times</div></div>
  <div class="kpi"><div class="label">Average price paid</div>
    <div class="value">{co / energy:,.0f} <span class="unit">EUR/MWh</span></div>
    <div class="note">vs {cb / energy:,.0f} charging on arrival</div></div>
  <div class="kpi"><div class="label">Peak depot load</div>
    <div class="value">{peak_o:,.0f} <span class="unit">kW</span></div>
    <div class="note">vs {peak_b:,.0f} kW charging on arrival</div></div>
  <div class="kpi"><div class="label">Vehicles ready on time</div>
    <div class="value">{"100%" if unmet < 1 else f"{1 - unmet / (energy * 1000 + unmet):.1%}"}</div>
    <div class="note">{"every vehicle reaches its charge" if unmet < 1 else f"{unmet:,.0f} kWh short, see the warning"}</div></div>
</div>""", unsafe_allow_html=True)

if unmet >= 1:
    st.warning(f"Some vehicles cannot be fully charged before departure ({unmet:,.0f} kWh short "
               f"over the period). Raise the grid connection or charger power, or lengthen the "
               f"time at the depot.")

tab_profile, tab_night, tab_month, tab_method = st.tabs(
    ["Daily profile", "Night explorer", "Month by month", "Method and data"])

# ---------- daily profile ----------

def clock(minutes):
    return pd.Timestamp("2000-01-01 12:00") + pd.to_timedelta(minutes, unit="min")


x_clock = alt.X("time:T", title=None,
                axis=alt.Axis(format="%H:%M", grid=False, labelOverlap="greedy"))

with tab_profile:
    avg = profile.groupby("minute")[["price", "base_kw", "opt_kw"]].mean().reset_index()
    avg["time"] = clock(avg["minute"])
    load = avg.melt(id_vars="time", value_vars=["base_kw", "opt_kw"], var_name="s", value_name="kw")
    load["strategy"] = load["s"].map({"base_kw": "Charge on arrival", "opt_kw": "Optimised"})

    price_c = alt.Chart(avg).mark_line(strokeWidth=2, color=NEUTRAL).encode(
        x=x_clock, y=alt.Y("price:Q", title="EUR/MWh"),
        tooltip=[alt.Tooltip("time:T", format="%H:%M", title="Time"),
                 alt.Tooltip("price:Q", format=".1f", title="Average price")],
    ).properties(height=170, title="Average day-ahead price by time of day")
    load_c = alt.Chart(load).mark_area(opacity=0.3, line={"strokeWidth": 2}).encode(
        x=x_clock, y=alt.Y("kw:Q", title="kW", stack=None),
        color=alt.Color("strategy:N", title=None,
                        scale=alt.Scale(domain=["Optimised", "Charge on arrival"],
                                        range=[OPTIMISED, BASELINE]),
                        legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("time:T", format="%H:%M", title="Time"),
                 alt.Tooltip("strategy:N", title="Strategy"),
                 alt.Tooltip("kw:Q", format=",.1f", title="Average fleet load (kW)")],
    ).properties(height=240, title="Average fleet charging load by time of day")
    st.altair_chart(alt.vconcat(price_c, load_c).resolve_scale(x="shared"),
                    use_container_width=True)
    st.caption("Averaged over every night in the period, from 12:00 to 12:00 the next day. "
               "Charging on arrival lands on the evening price peak; the optimised plan moves "
               "the same energy into the night.")

# ---------- night explorer ----------

with tab_night:
    options = list(nights["night"])
    night = st.select_slider("Night starting on", options=options, value=options[-1],
                             format_func=lambda d: d.strftime("%a %d %b %Y"))
    one = profile[profile["night"] == night].copy()
    one["time"] = clock(one["minute"])
    row = nights[nights["night"] == night].iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Charge on arrival", f"{row['cost_base']:,.2f} EUR")
    c2.metric("Optimised", f"{row['cost_opt']:,.2f} EUR")
    c3.metric("Saved this night", f"{row['cost_base'] - row['cost_opt']:,.2f} EUR")

    one_load = one.melt(id_vars="time", value_vars=["base_kw", "opt_kw"], var_name="s",
                        value_name="kw")
    one_load["strategy"] = one_load["s"].map({"base_kw": "Charge on arrival",
                                              "opt_kw": "Optimised"})
    p1 = alt.Chart(one).mark_line(interpolate="step-after", strokeWidth=2, color=NEUTRAL).encode(
        x=x_clock, y=alt.Y("price:Q", title="EUR/MWh"),
        tooltip=[alt.Tooltip("time:T", format="%H:%M", title="Time"),
                 alt.Tooltip("price:Q", format=".1f", title="Price")],
    ).properties(height=170, title="Day-ahead price")
    l1 = alt.Chart(one_load).mark_area(interpolate="step-after", opacity=0.3,
                                       line={"strokeWidth": 2}).encode(
        x=x_clock, y=alt.Y("kw:Q", title="kW", stack=None),
        color=alt.Color("strategy:N", title=None,
                        scale=alt.Scale(domain=["Optimised", "Charge on arrival"],
                                        range=[OPTIMISED, BASELINE]),
                        legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("time:T", format="%H:%M", title="Time"),
                 alt.Tooltip("strategy:N", title="Strategy"),
                 alt.Tooltip("kw:Q", format=",.1f", title="Fleet load (kW)")],
    ).properties(height=240, title="Charging signal: fleet load")
    rules = []
    if depot_limit is not None:
        rules = [alt.Chart(pd.DataFrame({"kw": [depot_limit]})).mark_rule(
            color="#191919", strokeDash=[6, 4]).encode(y="kw:Q")]
    st.altair_chart(alt.vconcat(p1, alt.layer(l1, *rules)).resolve_scale(x="shared"),
                    use_container_width=True)
    if depot_limit is not None:
        st.caption(f"Dashed line: the {depot_limit} kW grid connection.")

# ---------- month by month ----------

with tab_month:
    m = nights.assign(month=pd.to_datetime(nights["night"]).dt.strftime("%Y-%m")) \
              .groupby("month")[["cost_base", "cost_opt"]].sum()
    m["saving"] = m["cost_base"] - m["cost_opt"]
    m = m.reset_index()
    st.altair_chart(
        alt.Chart(m).mark_bar(color=OPTIMISED, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("month:O", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("saving:Q", title="Saving (EUR)"),
            tooltip=[alt.Tooltip("month:O", title="Month"),
                     alt.Tooltip("cost_base:Q", format=",.0f", title="On arrival (EUR)"),
                     alt.Tooltip("cost_opt:Q", format=",.0f", title="Optimised (EUR)"),
                     alt.Tooltip("saving:Q", format=",.0f", title="Saving (EUR)")],
        ).properties(height=300, title="Saving per month"),
        use_container_width=True)
    st.download_button("Download nightly results (CSV)", nights.to_csv(index=False),
                       file_name="fleet_charging_results.csv", mime="text/csv")

# ---------- method ----------

with tab_method:
    left, right = st.columns([3, 2])
    with left:
        st.markdown(
            "#### How the plan is made\n"
            "For every vehicle and every 15-minute slot it is plugged in, the planner decides "
            "how much energy to draw, between zero and the charger's limit. Every vehicle must "
            "leave with the energy its next day needs. The planner minimises the total cost at "
            "day-ahead prices. With a grid connection limit, all chargers together may not "
            "exceed it in any slot.\n\n"
            "Without a grid limit each vehicle's problem is independent and the optimum is to "
            "fill its cheapest available slots first. With a limit, each night is solved as a "
            "linear programme with HiGHS. The full-year reference model in the repository uses "
            "Pyomo with HiGHS.\n\n"
            "**No forecast is needed.** Day-ahead prices for the whole next day are published "
            "around 13:00, before the vehicles return, so every price in the charging window is "
            "known when the plan is made.\n\n"
            "#### Assumptions\n"
            "- Wholesale day-ahead prices (DE-LU, SDAC). Grid fees and taxes can be added in the "
            "panel; they change the percentage, not the euro saving.\n"
            "- Return and departure times are drawn at random within the chosen windows; daily "
            "energy use varies by ±20% around the chosen share.\n"
            "- Constant charging power, 92% charging efficiency, target charge 90%.\n"
            "- The fleet does not move the market. Days without SDAC prices on ENTSO-E are skipped."
        )
    with right:
        st.markdown("#### Vehicles")
        st.dataframe(pd.DataFrame(
            [(k, f"{v[0]} kWh", f"{v[1]} kW") for k, v in MODELS.items()],
            columns=["Model", "Usable battery", "Max AC charging"]),
            hide_index=True, use_container_width=True)
        st.markdown(
            "#### Data and code\n"
            "Prices: ENTSO-E Transparency Platform, bidding zone DE-LU (10Y1001A1001A82H), "
            "15-minute resolution.\n\n"
            "[Source code on GitHub](https://github.com/KayO5512/ev-fleet-charging-signal) · "
            "built with Python, Pyomo, HiGHS and Streamlit.")
