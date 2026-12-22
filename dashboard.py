# -*- coding: utf-8 -*-
"""
dashboard.py
Fleet Charging Planner: an interactive Streamlit app that estimates what
price-aware overnight charging saves an electric fleet, using real German
day-ahead prices (ENTSO-E, DE-LU).

Run from the project folder:
    streamlit run dashboard.py

Prices are not shipped with the code. On first start the app fetches the last
7 days from ENTSO-E (so tonight's plan shows at once) and loads the rest of the
year in the background into a local prices.db; then it refreshes every few hours. It needs an ENTSO-E token: in .env locally, or as the secret
ENTSOE_API_KEY on Streamlit Cloud. The scenario engine is planner.py.
"""

import os
import sqlite3
import threading
import time
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from cache_prices import cache_prices
from planner import MODELS, Scenario, charging_blocks, make_tariff, plan_night, simulate

st.set_page_config(page_title="Fleet Charging Planner", page_icon="⚡", layout="wide",
                   initial_sidebar_state="expanded")

DB_PATH = "prices.db"
GRID_FEES = pd.read_csv("grid_fees.csv", dtype=str).fillna("")
BNETZA_14A = "https://www.bundesnetzagentur.de/DE/Vportal/Energie/SteuerbareVBE/Netzentgelt_table.html"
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

@alt.theme.register("planner", enable=True)
def planner_theme():
    return alt.theme.ThemeConfig({"config": {
    "font": "Inter", "view": {"stroke": None},
    "axis": {"labelColor": "#666666", "titleColor": "#666666", "gridColor": "#eef0f3",
             "domainColor": "#d0d4da", "tickColor": "#d0d4da", "labelFontSize": 12,
             "titleFontSize": 12, "titleFontWeight": 500},
    "legend": {"labelColor": "#191919", "labelFontSize": 12},
    "title": {"anchor": "start", "fontSize": 14, "fontWeight": 600, "color": "#191919"},
}})


# ---------- data ----------

REFRESH_HOURS = 3          # how often a running app checks ENTSO-E for new prices
_download_lock = threading.Lock()


def api_key_available():
    """Copy the token from Streamlit secrets into the environment, if it is there."""
    try:
        key = st.secrets.get("ENTSOE_API_KEY")
    except Exception:          # no secrets file at all (normal when running locally)
        key = None
    if key:
        os.environ["ENTSOE_API_KEY"] = key
    return bool(key or os.getenv("ENTSOE_API_KEY") or os.path.exists(".env"))


HISTORY_START = "2026-01-01"   # the savings tabs replay every night from this date
QUICK_DAYS = 7                 # first start: fetch only this many recent days, then the rest


def db_age_hours():
    if not os.path.exists(DB_PATH):
        return None
    return (time.time() - os.path.getmtime(DB_PATH)) / 3600


def db_info():
    """Number of rows and first local day in prices.db (cheap, used as a cache key)."""
    with sqlite3.connect(DB_PATH) as conn:
        n, first = conn.execute(
            "SELECT COUNT(*), MIN(timestamp_utc) FROM day_ahead_prices").fetchone()
    first_day = pd.Timestamp(first).tz_convert(TZ).date() if first else None
    return n, first_day


@st.cache_resource
def history_loader():
    """One background download of the full history, shared by all visitors."""
    return {"thread": None}


def history_complete():
    _, first_day = db_info()
    return first_day is not None and first_day <= pd.Timestamp(HISTORY_START).date()


def history_loading():
    t = history_loader()["thread"]
    return t is not None and t.is_alive()


def start_history_download():
    """Fetch everything before the oldest stored day, in a background thread."""
    state = history_loader()
    if history_complete() or history_loading():
        return
    _, first_day = db_info()

    def work():
        try:
            cache_prices(start_date=HISTORY_START, end_date=str(first_day))
        except Exception as e:   # never let a failed download crash the app
            print(f"Background price download failed: {type(e).__name__}")

    state["thread"] = threading.Thread(target=work, daemon=True)
    state["thread"].start()


def ensure_prices():
    """
    First start: fetch the last few days, so tonight's plan shows within seconds,
    then load the full year in the background for the savings figures.
    Afterwards: refresh the last 14 days every few hours.
    """
    age = db_age_hours()
    has_key = api_key_available()
    if age is None and not has_key:
        st.error("No price data yet, and no ENTSO-E token to download it. Add your token "
                 "to .env (locally) or as the secret ENTSOE_API_KEY (Streamlit Cloud).")
        st.stop()
    if has_key and (age is None or age >= REFRESH_HOURS):
        with _download_lock:
            age = db_age_hours()
            if age is None:
                with st.spinner("Fetching the latest day-ahead prices from ENTSO-E..."):
                    start = (pd.Timestamp.now(tz=TZ) - pd.Timedelta(days=QUICK_DAYS)).date()
                    cache_prices(start_date=str(start))
                if db_info()[0] == 0:
                    os.remove(DB_PATH)
                    st.error("Could not download prices from ENTSO-E. Check the token, or "
                             "try again in a few minutes if the platform is down.")
                    st.stop()
                os.utime(DB_PATH)
            elif age >= REFRESH_HOURS:
                start = (pd.Timestamp.now(tz=TZ) - pd.Timedelta(days=14)).date()
                cache_prices(start_date=str(start))
                os.utime(DB_PATH)   # mark as checked even if nothing new arrived
    if has_key:
        start_history_download()


@st.cache_data
def load_prices(db_key):
    # db_key (row count, first day) is only part of the cache key: new rows mean a reload
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql("SELECT timestamp_utc, price_eur_mwh FROM day_ahead_prices", conn)
        missing = pd.read_sql("SELECT day FROM missing_days", conn)["day"]
    s = pd.Series(df["price_eur_mwh"].values,
                  index=pd.to_datetime(df["timestamp_utc"], utc=True)).sort_index()
    grid = pd.date_range(s.index[0], s.index[-1], freq="15min")
    prices = s.reindex(grid).ffill(limit=3).tz_convert(TZ)
    return prices, frozenset(pd.Timestamp(d).date() for d in missing)


@st.cache_data(show_spinner=False)
def run(sc: Scenario, db_key):
    prices, missing = load_prices(db_key)
    return simulate(prices, sc, missing)


ensure_prices()
DB_KEY = db_info()
prices, missing = load_prices(DB_KEY)
first_day, last_day = prices.index.min().date(), prices.index.max().date()

# ---------- control panel ----------

PRESETS = {
    "Urban delivery depot": dict(n=20, mix="Mixed delivery fleet", use=55, charger=11.0,
                                 arrive=(16, 19), depart=(5, 7), weekdays=False),
    "Regional delivery, long days": dict(n=20, mix="Mercedes eSprinter", use=75, charger=11.0,
                                         arrive=(18, 21), depart=(4, 6), weekdays=False),
    "Two shifts, short depot stay": dict(n=20, mix="Mixed delivery fleet", use=45, charger=11.0,
                                         arrive=(20, 23), depart=(3, 5), weekdays=False),
    "Weekday service fleet": dict(n=10, mix="VW ID. Buzz Cargo", use=35, charger=11.0,
                                  arrive=(15, 18), depart=(7, 9), weekdays=True),
}


def apply_preset():
    p = PRESETS[st.session_state["preset"]]
    st.session_state.update({"n": p["n"], "mix": p["mix"], "use": p["use"],
                             "charger": p["charger"], "arrive": p["arrive"],
                             "depart": p["depart"], "weekdays": p["weekdays"]})


if "n" not in st.session_state:
    st.session_state["preset"] = "Urban delivery depot"
    apply_preset()

with st.sidebar:
    st.markdown("### ⚡ Configure your fleet")
    st.selectbox("Start from a typical fleet", list(PRESETS), key="preset", on_change=apply_preset,
                 help="Fills in typical values. Adjust anything below afterwards.")

    st.markdown("## Fleet")
    n_vehicles = st.slider("Number of vehicles", 1, 200, key="n")
    mix_choice = st.selectbox(
        "Vehicle mix", ["Mixed delivery fleet"] + list(MODELS), key="mix",
        help="Mixed: 40% VW ID. Buzz Cargo, 40% Mercedes eSprinter, 20% Ford E-Transit.")
    mix = (0.4, 0.4, 0.2) if mix_choice == "Mixed delivery fleet" else \
        tuple(1.0 if m == mix_choice else 0.0 for m in MODELS)
    daily_use = st.slider("Battery used per day (%)", 10, 90, key="use",
                          help="How much of the battery a typical day of driving empties.")

    st.markdown("## Depot")
    charger_kw = st.select_slider("Charger power per vehicle (kW)", [3.7, 7.4, 11.0, 22.0],
                                  key="charger",
                                  help="All three van models accept up to 11 kW AC, so 22 kW "
                                       "chargers do not charge them faster.")
    limit_on = st.toggle("Limit the depot's grid connection", value=False,
                         help="The total power all chargers may draw at once. Relevant for "
                              "larger depots, which pay a yearly charge on their highest peak.")
    depot_limit = None
    if limit_on:
        depot_limit = st.slider("Grid connection (kW)", 10, int(n_vehicles * 11),
                                max(10, int(n_vehicles * 11 * 0.6)), step=5)

    st.markdown("## Schedule")
    arrive = st.slider("Vehicles return between", 12, 23, key="arrive", format="%d:00")
    depart = st.slider("Vehicles leave between", 3, 11, key="depart", format="%d:00")
    margin = st.select_slider("Finish charging before departure", [0, 15, 30, 60, 90, 120], 0,
                              format_func=lambda m: "at departure" if m == 0 else f"{m} min early",
                              help="A safety buffer: every vehicle is fully charged this long "
                                   "before it is due to leave.")
    weekdays_only = st.toggle("Weekdays only", key="weekdays")

    st.markdown("## Costs")
    OFF, OWN = "Off (wholesale prices only)", "Enter your own rates"
    fee_options = [OFF] + [f"{r.state} – {r.operator}" for r in GRID_FEES.itertuples()] + [OWN]
    fee_choice = st.selectbox(
        "Time-variable grid fee (§14a Module 3)", fee_options,
        help="Some grid operators charge less for electricity drawn at night and more in the "
             "evening peak. The list shows one major operator per state with its 2026 rates.")
    tariff, fee_label = None, None
    if fee_choice == OWN:
        c1, c2, c3 = st.columns(3)
        ht = c1.number_input("High", 0.0, 50.0, 13.94, 0.1, format="%.2f")
        stn = c2.number_input("Standard", 0.0, 50.0, 7.46, 0.1, format="%.2f")
        nt = c3.number_input("Low", 0.0, 50.0, 2.61, 0.1, format="%.2f")
        ht_w = st.text_input("High-rate windows", "17:15-20:15")
        nt_w = st.text_input("Low-rate windows", "22:15-06:30")
        qs = st.multiselect("Quarters with time-variable rates", [1, 2, 3, 4], [1, 2, 3, 4])
        st.caption("Net ct/kWh. Windows as hh:mm-hh:mm, several separated by spaces.")
        try:
            tariff = make_tariff(ht, stn, nt, ht_w, nt_w, " ".join(map(str, qs)) or "0")
            fee_label = "your own rates"
        except (ValueError, IndexError):
            st.error("Could not read the time windows. Use the format 17:15-20:15.")
    elif fee_choice != OFF:
        row = GRID_FEES.iloc[fee_options.index(fee_choice) - 1]
        tariff = make_tariff(row.ht_ct, row.st_ct, row.nt_ct, row.ht_windows, row.nt_windows,
                             row.quarters)
        fee_label = row.operator
        q = row.quarters.split()
        q_txt = "all year" if len(q) == 4 else "in quarters " + " and ".join(q) + " only"
        st.caption(f"High {row.ht_ct} ct ({row.ht_windows.replace(' ', ', ')}), low {row.nt_ct} ct "
                   f"({row.nt_windows.replace(' ', ', ')}), otherwise {row.st_ct} ct; "
                   f"net, {q_txt}. [Price sheet]({row.source})"
                   + (f" ({row.note})" if row.note else ""))
    if tariff is not None:
        st.caption(f"Applies to sites with a smart meter and no registering power metering "
                   f"(roughly under 100 MWh a year). Check with your grid operator. "
                   f"[Rules: Bundesnetzagentur]({BNETZA_14A})")
    extra = st.number_input("Other charges per kWh (EUR/MWh)", 0, 400, 0, step=10,
                            help="Taxes, levies and supplier margin. Added to every MWh in both "
                                 "strategies, so it leaves the euro saving unchanged and shows the "
                                 "saving as a share of a fuller bill.")
    period = st.date_input("Period", (first_day, last_day), min_value=first_day,
                           max_value=last_day)

if not isinstance(period, tuple) or len(period) != 2:
    st.info("Pick a start and an end date for the period.")
    st.stop()

sc = Scenario(n_vehicles=n_vehicles, mix=mix, charger_kw=charger_kw, daily_use_pct=daily_use,
              arrive_from=arrive[0], arrive_to=arrive[1], depart_from=depart[0],
              depart_to=depart[1], depot_limit_kw=depot_limit, weekdays_only=weekdays_only,
              start=str(period[0]), end=str(period[1]), extra_eur_mwh=extra, tariff=tariff,
              ready_margin_min=margin)

with st.spinner("Optimising every night of the period..."):
    res = run(sc, DB_KEY)
nights, profile, fleet = res["nights"], res["profile"], res["fleet"]

# ---------- header and answer ----------

st.markdown(f"""
<div class="topbar">
  <div><div class="product">Fleet Charging Planner</div>
  <div class="tagline">What does price-aware overnight charging save an electric fleet?</div></div>
  <div class="badge">Real German day-ahead prices · Source: ENTSO-E Transparency Platform</div>
</div>""", unsafe_allow_html=True)

st.caption("Start with a typical fleet in the panel on the left, then adjust the number of "
           "vehicles, chargers and schedules. Every figure below is recalculated for every night "
           "of the chosen period.")

@st.fragment(run_every=5)
def history_notice():
    """While the year is loading, say so, and reload the page once it is there."""
    if history_loading():
        st.info(f"Showing tonight's plan from the latest prices, since {first_day:%d %b}. "
                "The full year for the savings figures is loading in the background "
                "and the page updates by itself in about a minute.")
    elif db_info() != DB_KEY:
        st.rerun(scope="app")


if not history_complete():
    history_notice()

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

short_share = unmet / (energy * 1000 + unmet) if energy else 0
if short_share > 0.005:
    # Savings would be flattering: the optimised plan buys less energy than the baseline
    cause = (f"a {depot_limit:,.0f} kW grid connection" if depot_limit
             else f"{charger_kw:g} kW chargers")
    answer_txt = (f"With {cause}, {fleet_txt} cannot be fully "
                  f"charged: <b>{short_share:.0%} of the energy needed is missing</b>. Raise the "
                  f"grid connection or charger power before comparing costs.")
else:
    answer_txt = (f"Charging {fleet_txt} at the cheapest hours instead of on arrival would have "
                  f"cut the electricity bill by <b>{saving:,.0f} EUR ({share:.0%})</b>, about "
                  f"<b>{per_vehicle_year:,.0f} EUR per vehicle per year</b>.")
    if tariff is not None:
        fee_saving = nights["fee_base"].sum() - nights["fee_opt"].sum()
        answer_txt += (f" Of this, <b>{fee_saving:,.0f} EUR</b> comes from lower grid fees "
                       f"({escape(fee_label)}).")
        annual_mwh = energy * 365 / n_nights
        if annual_mwh > 100:
            answer_txt += (f"<span style='display:block;margin-top:10px;font-size:14px;font-weight:400;line-height:1.4;opacity:0.85'>Note: this fleet uses "
                           f"about {annual_mwh:,.0f} MWh a year. Above roughly 100 MWh a site "
                           f"usually has power metering, and Module 3 then does not apply.</span>")

st.markdown(f"""
<div class="answer">
  <div class="q">Your scenario · {period_txt}</div>
  <div class="a">{answer_txt}</div>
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

tab_night, tab_when, tab_month, tab_method = st.tabs(
    ["Charging plan", "When to charge", "Month by month", "Method and data"])


def clock(minutes):
    return pd.Timestamp("2000-01-01 12:00") + pd.to_timedelta(minutes, unit="min")


x_clock = alt.X("time:T", title=None,
                axis=alt.Axis(format="%H:%M", grid=False, labelOverlap="greedy"))
STRATEGY_COLOUR = alt.Scale(domain=["Optimised", "Charge on arrival"], range=[OPTIMISED, BASELINE])

# ---------- charging plan for one night ----------

with tab_night:
    options = list(nights["night"])
    latest = options[-1]
    night = st.select_slider(
        "Night", options=options, value=latest,
        format_func=lambda d: d.strftime("%a %d %b %Y") + ("  (latest prices)" if d == latest else ""))
    plan = plan_night(prices, sc, night)
    blocks = charging_blocks(plan, "opt")
    row = nights[nights["night"] == night].iloc[0]

    st.markdown(f"##### Charging plan for the night of {night:%A %d %B %Y}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cost, charge on arrival", f"{row['cost_base']:,.2f} EUR")
    c2.metric("Cost, this plan", f"{row['cost_opt']:,.2f} EUR")
    c3.metric("Saved tonight", f"{row['cost_base'] - row['cost_opt']:,.2f} EUR")
    dpeak = row['peak_opt_kw'] - row['peak_base_kw']
    c4.metric("Peak depot load", f"{row['peak_opt_kw']:,.0f} kW",
              f"{dpeak:+,.0f} kW vs on arrival" if abs(dpeak) >= 1 else "same as on arrival",
              delta_color="inverse" if abs(dpeak) >= 1 else "off")

    # Per-vehicle timeline: grey = plugged in, blue = charging
    fl = plan["fleet"]
    t0 = plan["idx"][0]
    windows = pd.DataFrame({
        "vehicle_id": fl["vehicle_id"], "model": fl["model"],
        "plug_in": [t0 + pd.Timedelta(minutes=m) for m in plan["arr"]],
        "leave": [t0 + pd.Timedelta(minutes=m) for m in plan["dep"]],
    })
    show = list(fl["vehicle_id"][:60])
    w = windows[windows["vehicle_id"].isin(show)].copy()
    bl = blocks[blocks["vehicle_id"].isin(show)].copy()
    for df, cols in ((w, ["plug_in", "leave"]), (bl, ["start", "end"])):
        for c in cols:
            df[c] = df[c].dt.tz_localize(None)
    y = alt.Y("vehicle_id:N", title=None, sort=show, axis=alt.Axis(labelOverlap=False))
    x_t = alt.X("plug_in:T", title=None, axis=alt.Axis(format="%H:%M", labelOverlap="greedy"))
    plugged = alt.Chart(w).mark_bar(color="#e4e7ec", height=12, cornerRadius=3).encode(
        x=x_t, x2="leave:T", y=y,
        tooltip=[alt.Tooltip("vehicle_id:N", title="Vehicle"), alt.Tooltip("model:N", title="Model"),
                 alt.Tooltip("plug_in:T", format="%H:%M", title="Plugs in"),
                 alt.Tooltip("leave:T", format="%H:%M", title="Leaves")])
    charging = alt.Chart(bl).mark_bar(color=OPTIMISED, height=12, cornerRadius=3).encode(
        x="start:T", x2="end:T", y=y,
        tooltip=[alt.Tooltip("vehicle_id:N", title="Vehicle"),
                 alt.Tooltip("start:T", format="%H:%M", title="Charge from"),
                 alt.Tooltip("end:T", format="%H:%M", title="to"),
                 alt.Tooltip("power_kw:Q", format=".1f", title="Average kW"),
                 alt.Tooltip("energy_kwh:Q", format=".1f", title="kWh")])
    st.altair_chart((plugged + charging).properties(
        height=max(160, 18 * len(show)),
        title="When each vehicle charges (grey: plugged in, blue: charging)"),
        width="stretch")
    if n_vehicles > 60:
        st.caption(f"Showing the first 60 of {n_vehicles} vehicles. The download has all of them.")

    # Price and fleet load for the same night
    load = pd.DataFrame({"time": plan["idx"].tz_localize(None), "price": plan["total"],
                         "Charge on arrival": plan["base"].sum(axis=0) / 0.25,
                         "Optimised": plan["opt"].sum(axis=0) / 0.25})
    load_long = load.melt(id_vars=["time", "price"], var_name="strategy", value_name="kw")
    p1 = alt.Chart(load).mark_line(interpolate="step-after", strokeWidth=2, color=NEUTRAL).encode(
        x=alt.X("time:T", title=None, axis=alt.Axis(format="%H:%M", labelOverlap="greedy")),
        y=alt.Y("price:Q", title="EUR/MWh"),
        tooltip=[alt.Tooltip("time:T", format="%H:%M", title="Time"),
                 alt.Tooltip("price:Q", format=".1f", title="Price")],
    ).properties(height=150, title="Day-ahead price" + (" plus grid fee" if tariff else ""))
    l1 = alt.Chart(load_long).mark_area(interpolate="step-after", opacity=0.3,
                                        line={"strokeWidth": 2}).encode(
        x=alt.X("time:T", title=None, axis=alt.Axis(format="%H:%M", labelOverlap="greedy")),
        y=alt.Y("kw:Q", title="kW", stack=None),
        color=alt.Color("strategy:N", title=None, scale=STRATEGY_COLOUR,
                        legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("time:T", format="%H:%M", title="Time"),
                 alt.Tooltip("strategy:N", title="Strategy"),
                 alt.Tooltip("kw:Q", format=",.1f", title="Fleet load (kW)")],
    ).properties(height=200, title="Fleet load")
    layers = [l1]
    if depot_limit is not None:
        layers.append(alt.Chart(pd.DataFrame({"kw": [depot_limit]})).mark_rule(
            color="#191919", strokeDash=[6, 4]).encode(y="kw:Q"))
    st.altair_chart(alt.vconcat(p1, alt.layer(*layers)).resolve_scale(x="shared"),
                    width="stretch")

    # Start and stop times per vehicle, and the export a charge point system would take
    table = blocks.assign(window=blocks["start"].dt.strftime("%H:%M") + "–" +
                          blocks["end"].dt.strftime("%H:%M")) \
        .groupby(["vehicle_id", "model"]).agg(
            charging_windows=("window", ", ".join), energy_kwh=("energy_kwh", "sum"),
            cost_eur=("cost_eur", "sum")).reset_index()
    table = windows.merge(table, on=["vehicle_id", "model"], how="left")
    table["plug_in"] = table["plug_in"].dt.strftime("%H:%M")
    table["leave"] = table["leave"].dt.strftime("%H:%M")
    st.dataframe(table.rename(columns={
        "vehicle_id": "Vehicle", "model": "Model", "plug_in": "Plugs in", "leave": "Leaves",
        "charging_windows": "Charge during", "energy_kwh": "kWh", "cost_eur": "Cost (EUR)"}).round(2),
        hide_index=True, width="stretch")

    export = blocks.assign(start=blocks["start"].dt.strftime("%Y-%m-%d %H:%M"),
                           end=blocks["end"].dt.strftime("%Y-%m-%d %H:%M")).round(3)
    st.download_button("Download this charging plan (CSV)", export.to_csv(index=False),
                       file_name=f"charging_plan_{night}.csv", mime="text/csv")
    st.caption("Times are German local time. Charging is planned in 15-minute slots; a block "
               "can run below full power where a slot is only partly needed.")

# ---------- when to charge ----------

with tab_when:
    prof = profile.assign(time=clock(profile["minute"]),
                          month=pd.to_datetime(profile["night"]).dt.strftime("%Y-%m"))
    night_only = prof[(prof["minute"] >= 6 * 60) & (prof["minute"] < 20 * 60)]  # 18:00-08:00
    heat = night_only.groupby(["month", "time"])["price"].mean().reset_index()

    # Cheapest continuous 4-hour block per month within 18:00-08:00
    rows = []
    for month, g in night_only.groupby("month"):
        avg = g.groupby("minute")["price"].mean()
        roll = avg.rolling(16).mean().dropna()
        end_min = roll.idxmin()
        rows.append({"month": month, "from": clock(end_min - 225), "to": clock(end_min + 15),
                     "avg_price": roll.min()})
    best = pd.DataFrame(rows)
    common = best["from"].dt.strftime("%H:%M").mode().iat[0]
    common_to = (pd.Timestamp(f"2000-01-01 {common}") + pd.Timedelta(hours=4)).strftime("%H:%M")
    st.markdown(f"##### Rule of thumb for this period: the cheapest 4 hours of the night most "
                f"often start at **{common}** (until **{common_to}**).")
    st.caption("Useful for chargers without smart control: set a timer to this window. "
               "The optimised plan still does better because it follows each night's prices.")

    heat["slot"] = heat["time"].dt.strftime("%H:%M")
    order = [clock(m).strftime("%H:%M") for m in range(6 * 60, 20 * 60, 15)]
    lo, hi = heat["price"].quantile([0.05, 0.95])
    st.altair_chart(
        alt.Chart(heat).mark_rect().encode(
            x=alt.X("slot:O", title=None, sort=order,
                    axis=alt.Axis(labelAngle=0, labelOverlap=False,
                                  labelExpr="substring(datum.value, 3, 5) == '00' ? datum.value : ''")),
            y=alt.Y("month:O", title=None, axis=alt.Axis(labelOverlap=False)),
            color=alt.Color("price:Q", title="EUR/MWh",
                            scale=alt.Scale(scheme="blues", reverse=True, domain=[lo, hi], clamp=True)),
            tooltip=[alt.Tooltip("month:O", title="Month"), alt.Tooltip("slot:O", title="Time"),
                     alt.Tooltip("price:Q", format=".1f", title="Average EUR/MWh")],
        ).properties(height=max(200, 30 * heat["month"].nunique()),
                     title="Average price" + (" incl. grid fee" if tariff else "")
                           + " from 18:00 to 08:00, by month (darker = cheaper)"),
        width="stretch")

    st.dataframe(best.assign(**{"Cheapest 4 hours": best["from"].dt.strftime("%H:%M") + "–" +
                                best["to"].dt.strftime("%H:%M"),
                                "Average price (EUR/MWh)": best["avg_price"].round(1)})
                 [["month", "Cheapest 4 hours", "Average price (EUR/MWh)"]]
                 .rename(columns={"month": "Month"}),
                 hide_index=True, width="stretch")

    avg = profile.groupby("minute")[["base_kw", "opt_kw"]].mean().reset_index()
    avg["time"] = clock(avg["minute"])
    avg_long = avg.rename(columns={"base_kw": "Charge on arrival", "opt_kw": "Optimised"}) \
        .melt(id_vars=["minute", "time"], var_name="strategy", value_name="kw")
    st.altair_chart(
        alt.Chart(avg_long).mark_area(opacity=0.3, line={"strokeWidth": 2}).encode(
            x=x_clock, y=alt.Y("kw:Q", title="kW", stack=None),
            color=alt.Color("strategy:N", title=None, scale=STRATEGY_COLOUR,
                            legend=alt.Legend(orient="top")),
            tooltip=[alt.Tooltip("time:T", format="%H:%M", title="Time"),
                     alt.Tooltip("strategy:N", title="Strategy"),
                     alt.Tooltip("kw:Q", format=",.1f", title="Average fleet load (kW)")],
        ).properties(height=260, title="Average fleet load by time of day, whole period"),
        width="stretch")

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
        width="stretch")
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
            "- Wholesale day-ahead prices (DE-LU, SDAC). Taxes, levies and margin can be added "
            "as a flat charge; it changes the percentage, not the euro saving.\n"
            "- Optional time-variable grid fee under §14a EnWG Module 3, with one major grid "
            "operator per state (2026 price sheets, net, linked in the panel). Operators apply "
            "the time windows all year or only in some quarters; outside them the standard rate "
            "applies. Module 3 needs a smart meter and no registering power metering, so it "
            "mainly fits small sites; check eligibility with the grid operator.\n"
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
            hide_index=True, width="stretch")
        st.markdown(
            "#### Data and code\n"
            "Source of the price data: ENTSO-E Transparency Platform "
            "(transparency.entsoe.eu), day-ahead prices, bidding zone DE-LU "
            "(10Y1001A1001A82H), 15-minute resolution. The prices themselves are not "
            "redistributed; the app fetches them from ENTSO-E and shows only charts and "
            "results derived from them.\n\n"
            "[Source code on GitHub](https://github.com/KayO5512/ev-fleet-charging-signal) · "
            "built with Python, Pyomo, HiGHS and Streamlit.")
