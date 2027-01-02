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
from dataclasses import replace
import sqlite3
import threading
import time
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from cache_prices import cache_prices
from planner import (MODELS, WEAR_EUR_KWH, Scenario, _nights, charging_blocks, make_tariff,
                     plan_night, simulate, v2g_blocks)

st.set_page_config(page_title="Fleet Charging Planner", page_icon="⚡", layout="wide",
                   initial_sidebar_state="collapsed")

DB_PATH = "prices.db"
GRID_FEES = pd.read_csv("grid_fees.csv", dtype=str).fillna("")      # one row per operator and year
FEE_OPERATORS = list(GRID_FEES.drop_duplicates("operator").itertuples())
BNETZA_14A = "https://www.bundesnetzagentur.de/DE/Vportal/Energie/SteuerbareVBE/Netzentgelt_table.html"
TZ = "Europe/Berlin"

BLUE = "#0055a5"        # page header and opening panel
CYAN = "#00b4eb"        # main buttons, charging on blue
AMBER = "#ffc247"       # selling back on blue
INK = "#0b2545"
OPTIMISED = "#0090c8"   # charging, smart charging
BASELINE = "#8296ab"    # charge on arrival, the quiet reference
V2G = "#d97500"         # selling back

# ---------- look and feel ----------

st.markdown(f"""
<style>
#MainMenu, footer {{ visibility: hidden; }}
.block-container {{ padding: 0 max(1.25rem, 3vw) 3rem; max-width: 1240px; }}
[data-testid="stHeader"] {{ background: transparent; }}
section[data-testid="stSidebar"] h2 {{ font-size: 1.05rem; font-weight: 700; padding: 1.1rem 0 .1rem; }}

/* Blue bands run the full width of the page */
.st-key-top, .stTabs [role="tablist"], .st-key-hero {{
    background: {BLUE}; box-shadow: 0 0 0 100vmax {BLUE}; clip-path: inset(-1.5rem -100vmax -1.1rem); }}
.st-key-top {{ padding: 2.6rem 0 .5rem; }}
.topbar {{ display: flex; flex-wrap: wrap; gap: .3rem 2rem; justify-content: space-between;
          align-items: baseline; color: #ffffff; }}
.topbar .product {{ font-size: 1.25rem; font-weight: 800; }}
.topbar .badge {{ font-size: .88rem; color: #d6e7f7; }}

.stTabs [role="tablist"] {{ gap: .5rem; padding: 0 0 .4rem; border: 0; flex-wrap: wrap;
    clip-path: inset(0 -100vmax -1.1rem); }}
.stTabs [role="tab"] {{ border: 1px solid transparent; border-radius: 999px; padding: .45rem 1.1rem;
                       height: auto; min-height: 44px; }}
.stTabs [role="tab"] p {{ font-weight: 600; color: #ffffff; }}
.stTabs [role="tab"]:hover {{ border-color: #8fbbe3; }}
.stTabs [role="tab"][aria-selected="true"] {{ background: #ffffff; }}
.stTabs [role="tab"][aria-selected="true"] p {{ color: {BLUE}; }}
.stTabs .react-aria-SelectionIndicator, .stTabs [role="tablist"]::before,
.stTabs [role="tablist"]::after {{ display: none; }}

.st-key-hero {{ padding: 1rem 0 .6rem; clip-path: inset(0 -100vmax); }}
[data-testid="stCaptionContainer"] {{ opacity: 1; }}
[data-testid="stCaptionContainer"] p {{ color: #4d5f73; }}
.st-key-hero label p, .st-key-hero [data-testid="stCaptionContainer"] p {{ color: #d6e7f7; }}
.hero, .cost {{ color: #ffffff; }}
.hero .headline {{ font-size: clamp(2rem, 4.6vw, 3.5rem); line-height: 1.06; font-weight: 800;
                  letter-spacing: -.02em; text-wrap: balance; }}
.hero .sub {{ font-size: 1.15rem; line-height: 1.5; color: #d6e7f7; margin-top: .9rem; max-width: 56ch;
             text-wrap: balance; }}
.hero .links {{ display: flex; flex-wrap: wrap; gap: .8rem; margin-top: 1.5rem; }}
.hero .links a {{ display: inline-flex; align-items: center; min-height: 50px; padding: 0 1.8rem;
                 border-radius: 999px; font-weight: 700; text-decoration: none; }}
.hero .links a.main {{ background: {CYAN}; color: #04284f; }}
.hero .links a.second {{ border: 1px solid #ffffff; color: #ffffff; }}
.hero .links {{ margin-bottom: 1rem; }}
.cost b {{ display: block; font-size: 2.7rem; line-height: 1.15; font-weight: 800; white-space: nowrap; }}
.cost div {{ color: #d6e7f7; }}
[data-testid="stExpandSidebarButton"] {{ background: #ffffff; border-radius: 999px; }}
[data-testid="stExpandSidebarButton"] * {{ color: {BLUE}; }}
.key {{ display: flex; flex-wrap: wrap; gap: .3rem 1.4rem; color: #d6e7f7; font-size: .92rem; }}
.key i {{ display: inline-block; width: 13px; height: 13px; border-radius: 3px; margin-right: .5rem;
         vertical-align: -1px; }}

.st-key-fleet {{ background: #f5f6fa; box-shadow: 0 0 0 100vmax #f5f6fa; clip-path: inset(-1rem -100vmax 0);
                padding: .6rem 0 1.4rem; }}
.section {{ font-size: 1.35rem; font-weight: 700; color: {INK}; scroll-margin-top: 4rem; }}

.planhead {{ margin: 1rem 0 .6rem; }}
.planhead .title {{ font-size: 1.5rem; line-height: 1.25; font-weight: 700; color: {INK}; }}

.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 12px;
        margin-bottom: 1.2rem; }}
.kpi {{ background: #f5f6fa; border-radius: 16px; padding: 1rem 1.2rem; }}
.kpi .label {{ font-size: .92rem; color: #4d5f73; }}
.kpi .value {{ font-size: 1.6rem; font-weight: 800; color: {INK}; margin: .1rem 0; }}
.kpi .unit {{ font-size: .95rem; font-weight: 600; }}
.kpi .note {{ font-size: .88rem; color: #4d5f73; }}

button[kind="primary"] {{ background: {CYAN}; border-color: {CYAN}; }}
button[kind="primary"] p {{ color: #04284f; font-weight: 700; }}
button[kind="primary"]:hover {{ background: #33c5f2; border-color: #33c5f2; }}
a:focus-visible, button:focus-visible {{ outline: 3px solid {AMBER}; outline-offset: 2px; }}
</style>
""", unsafe_allow_html=True)

@alt.theme.register("planner", enable=True)
def planner_theme():
    return alt.theme.ThemeConfig({"config": {
    "font": "Figtree", "view": {"stroke": None},
    "axis": {"labelColor": "#4d5f73", "titleColor": "#4d5f73", "gridColor": "#eef0f3",
             "domainColor": "#d0d4da", "tickColor": "#d0d4da", "labelFontSize": 12,
             "titleFontSize": 12, "titleFontWeight": 500},
    "legend": {"labelColor": INK, "labelFontSize": 12},
    "title": {"anchor": "start", "fontSize": 14, "fontWeight": 600, "color": INK},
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


BIG_FLEET = 40                 # above this, the yearly V2G figures are calculated on request
HISTORY_START = "2026-01-01"   # the savings tabs replay every night from this date
QUICK_DAYS = 7                 # first start: fetch only this many recent days, then the rest


def db_age_hours():
    """Hours since prices.db was last refreshed; None if it is missing or still empty
    (an empty file can exist while another visitor's first download is running)."""
    if not os.path.exists(DB_PATH):
        return None
    try:
        with sqlite3.connect(DB_PATH) as conn:
            n = conn.execute("SELECT COUNT(*) FROM day_ahead_prices").fetchone()[0]
    except sqlite3.Error:
        n = 0
    if n == 0:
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
                if db_age_hours() is None:
                    if os.path.exists(DB_PATH):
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
    if df.empty:
        return None, frozenset()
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
if prices is None:
    st.info("Fetching the latest prices from ENTSO-E. This page reloads in a few seconds.")
    time.sleep(5)
    st.rerun()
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

with st.container(key="top"):
    st.markdown(f"""<div class="topbar"><div class="product">Fleet Charging Planner</div>
<div class="badge">Prices until {prices.index.max() + pd.Timedelta(minutes=15):%a %d %b %H:%M}
(ENTSO-E day-ahead)</div></div>""", unsafe_allow_html=True)

tab_plan, tab_report, tab_patterns, tab_method = st.tabs(
    ["Charging plan", "Savings report", "Price patterns", "Method and data"])

with tab_plan:
    hero = st.container(key="hero")     # filled further down, once the plan is known
    with st.container(key="fleet"):
        st.markdown('<div class="section" id="your-fleet">Your fleet</div>', unsafe_allow_html=True)
        c = st.columns([1, 1.25, 1.25, 1.25, 1.1], gap="medium")
        n_vehicles = c[0].number_input("Number of vans", 1, 200, step=1, key="n")
        arrive = c[1].slider("Vans return between", 12, 23, key="arrive", format="%d:00")
        depart = c[2].slider("Vans leave between", 3, 11, key="depart", format="%d:00")
        daily_use = c[3].slider("Battery used per day (%)", 10, 90, key="use",
                                help="How much of the battery a typical day of driving empties.")
        v2g_on = c[4].toggle("Sell power back", value=False, key="v2g",
                             help="Vans charge when power is cheap and sell some back when it is "
                                  "expensive (vehicle-to-grid). They still leave with the same "
                                  "charge.")
        st.caption("Van models, chargers, grid tariff and more are in the settings panel: open it "
                   "with the arrows at the top left.")

FLAT, OWN = "Flat grid fee (no time-of-use rates)", "Custom time-of-use rates"

with st.sidebar:
    st.markdown("### More settings")
    st.selectbox("Fleet profile", list(PRESETS), key="preset", on_change=apply_preset,
                 help="Fills in typical values for this kind of operation. Adjust anything below.")

    st.markdown("## Vans")
    mix_choice = st.selectbox(
        "Van models", ["Mixed delivery fleet"] + list(MODELS), key="mix",
        help="Mixed: 40% VW ID. Buzz Cargo, 40% Mercedes eSprinter, 20% Ford E-Transit.")
    mix = (0.4, 0.4, 0.2) if mix_choice == "Mixed delivery fleet" else \
        tuple(1.0 if m == mix_choice else 0.0 for m in MODELS)

    st.markdown("## Depot")
    charger_kw = st.select_slider("Charger power per van (kW)", [3.7, 7.4, 11.0, 22.0],
                                  key="charger",
                                  help="All three van models accept up to 11 kW AC, so 22 kW "
                                       "chargers do not charge them faster.")
    limit_on = st.toggle("Cap total depot load", value=False,
                         help="The most power all chargers together may draw at once, for "
                              "example the size of the grid connection.")
    depot_limit = None
    if limit_on:
        depot_limit = st.slider("Depot load cap (kW)", 10, int(n_vehicles * 11),
                                max(10, int(n_vehicles * 11 * 0.6)), step=5)

    st.markdown("## Timing")
    margin = st.select_slider("Ready before departure", [0, 15, 30, 60, 90, 120], 0,
                              format_func=lambda m: "on time" if m == 0 else f"{m} min early",
                              help="A safety buffer: every van is fully charged this long "
                                   "before it is due to leave.")
    weekdays_only = st.toggle("Weekdays only", key="weekdays")

    st.markdown("## Tariff")
    fee_options = [FLAT] + [f"{r.state} · {r.operator}" for r in FEE_OPERATORS] + [OWN]
    fee_choice = st.selectbox(
        "Grid tariff", fee_options,
        help="Many grid operators now charge less for power drawn at night and more in the "
             "evening peak (§14a EnWG, Module 3). The list has one major operator per state "
             "and uses the rates of the year each night falls in.")
    tariff, fee_label = None, None
    if fee_choice == OWN:
        c1, c2, c3 = st.columns(3)
        ht = c1.number_input("Peak", 0.0, 50.0, 13.94, 0.1, format="%.2f")
        stn = c2.number_input("Normal", 0.0, 50.0, 7.46, 0.1, format="%.2f")
        nt = c3.number_input("Off-peak", 0.0, 50.0, 2.61, 0.1, format="%.2f")
        ht_w = st.text_input("Peak hours", "17:15-20:15")
        nt_w = st.text_input("Off-peak hours", "22:15-06:30")
        qs = st.multiselect("Quarters with time-of-use rates", [1, 2, 3, 4], [1, 2, 3, 4])
        st.caption("Net ct/kWh. Hours as hh:mm-hh:mm, several separated by spaces.")
        try:
            tariff = make_tariff(ht, stn, nt, ht_w, nt_w, " ".join(map(str, qs)) or "0")
            fee_label = "custom rates"
        except (ValueError, IndexError):
            st.error("Could not read the hours. Use the format 17:15-20:15.")
    elif fee_choice != FLAT:
        operator = FEE_OPERATORS[fee_options.index(fee_choice) - 1].operator
        rates = GRID_FEES[GRID_FEES["operator"] == operator].sort_values("year")
        tariff = tuple((int(r.year), make_tariff(r.ht_ct, r.st_ct, r.nt_ct, r.ht_windows,
                                                 r.nt_windows, r.quarters))
                       for r in rates.itertuples())
        # Show the rates that apply on the latest night
        shown = rates[rates["year"].astype(int) <= last_day.year]
        row = (shown if len(shown) else rates).iloc[-1 if len(shown) else 0]
        fee_label = row.operator
        q = row.quarters.split()
        q_txt = "all year" if len(q) == 4 else "Q" + " and Q".join(q) + " only"
        st.caption(f"{row.year}: peak {row.ht_ct} ct ({row.ht_windows.replace(' ', ', ')}) · off-peak "
                   f"{row.nt_ct} ct ({row.nt_windows.replace(' ', ', ')}) · otherwise "
                   f"{row.st_ct} ct · net, {q_txt} · [price sheet]({row.source})"
                   + (f" ({row.note})" if row.note else ""))
    if tariff is not None:
        st.caption(f"For sites with a smart meter and no power metering, roughly under 100 MWh "
                   f"a year. [Eligibility]({BNETZA_14A})")
    extra = st.number_input("Other charges (EUR/MWh)", 0, 400, 0, step=10,
                            help="Taxes, levies and supplier margin. Charged on every MWh either "
                                 "way, so they change the bill but not the saving.")

    min_soc, wear_factor, refund = 20, 1.0, True
    if v2g_on:
        st.markdown("## Selling power back")
        min_soc = st.slider("Never sell below (% charge)", 10, 60, 20, step=5,
                            help="Vans that return below this level only charge that night.")
        wear_factor = st.select_slider(
            "Battery wear cost", [0.0, 0.5, 1.0, 1.5, 2.0], 1.0,
            format_func=lambda f: {0.0: "none", 1.0: "estimate"}.get(f, f"{f:g} x estimate"),
            help="Our estimate per kWh sold: "
                 + ", ".join(f"{m} {c * 100:.0f} ct" for m, c in WEAR_EUR_KWH.items())
                 + ". See Method and data.")
        refund = st.toggle("Fees refunded on power sold", value=True,
                           help="Power stored and sold back does not carry grid fees and taxes "
                                "twice. Turn this off to see the result without a refund. It "
                                "matters only if you set a grid tariff or other charges.")
        st.caption("What-if simulation: needs vans, chargers and a contract that support V2G.")

# The scenario without a period: used for single nights. The savings report sets the period.
sc = Scenario(n_vehicles=n_vehicles, mix=mix, charger_kw=charger_kw, daily_use_pct=daily_use,
              arrive_from=arrive[0], arrive_to=arrive[1], depart_from=depart[0],
              depart_to=depart[1], depot_limit_kw=depot_limit, weekdays_only=weekdays_only,
              start=str(first_day), end=str(last_day), extra_eur_mwh=extra, tariff=tariff,
              ready_margin_min=margin, v2g=v2g_on, min_soc_pct=min_soc, wear_factor=wear_factor,
              refund_fees=refund)
available = _nights(prices, replace(sc, weekdays_only=False), set(missing))
if not available:
    st.warning("Not enough price data yet for a full night. Try again in a minute.")
    st.stop()

# ---------- header ----------

now = pd.Timestamp.now(tz=TZ)
current_night = (now - pd.Timedelta(hours=9)).date()    # from 09:00 "tonight" is the coming night
latest = available[-1]


def night_name(d):
    """'Tonight', 'Tomorrow night', 'Last night' or None."""
    return {current_night: "Tonight", current_night + pd.Timedelta(days=1): "Tomorrow night",
            current_night - pd.Timedelta(days=1): "Last night"}.get(d)


@st.fragment(run_every=5)
def history_notice():
    """While the year is loading, say so, and reload the page once it is there."""
    if history_loading():
        st.caption("Loading price history for the savings report in the background...")
    elif db_info() != DB_KEY:
        st.rerun(scope="app")


if not history_complete():
    with tab_report:
        history_notice()

def clock(minutes):
    return pd.Timestamp("2000-01-01 12:00") + pd.to_timedelta(minutes, unit="min")


x_clock = alt.X("time:T", title=None,
                axis=alt.Axis(format="%H:%M", grid=False, labelOverlap="greedy"))
STRATEGY_COLOUR = alt.Scale(domain=["Optimised", "Charge on arrival"], range=[OPTIMISED, BASELINE])
THREE_CASES = ["Charge on arrival", "Smart charging", "V2G"]
THREE_COLOURS = alt.Scale(domain=THREE_CASES, range=[BASELINE, OPTIMISED, V2G])


def card(label, value, note="", tone=""):
    return (f'<div class="kpi {tone}"><div class="label">{label}</div>'
            f'<div class="value">{value}</div><div class="note">{note}</div></div>')


# ---------- charging plan ----------

with hero:
    say, pick = st.columns([3, 1], vertical_alignment="top")
    with pick:
        night = st.selectbox("Night", available[::-1][:60], index=0,
                             format_func=lambda d: (f"{night_name(d)}, " if night_name(d) else "")
                             + f"{d:%a %d %b}")
        hero_cost = st.empty()
    hero_text, hero_chart = say.empty(), st.container()
    if latest <= current_night and now.hour < 14:
        nxt_name = night_name(latest + pd.Timedelta(days=1))
        say.caption(f"Prices for {nxt_name.lower() if nxt_name else 'the next night'} are published "
                    f"around 13:00. Until then this shows the latest night with complete prices.")

with tab_plan:
    plan = plan_night(prices, sc, night)
    p_all = plan["total"] + extra
    opt_load, base_load = plan["opt"].sum(axis=0), plan["base"].sum(axis=0)
    cost_opt = (opt_load * p_all).sum() / 1000
    sells = pd.DataFrame()
    if v2g_on:
        v = plan["v2g"]
        all_blocks = v2g_blocks(plan)
        blocks = all_blocks[all_blocks["action"] == "CHARGE"].drop(columns="action")
        sells = all_blocks[all_blocks["action"] == "SELL"].drop(columns="action")
        cost_smart, cost_opt = cost_opt, v["net_eur"].sum()
        opt_load = v["charge"].sum(axis=0) - v["sold"].sum(axis=0)
    else:
        blocks = charging_blocks(plan, "opt")
    cost_base = (base_load * p_all).sum() / 1000
    peak_kw = opt_load.max() / 0.25
    short = v["short"] if v2g_on else plan["short"]
    n_short = int((short > 0.5).sum())
    first_start = blocks["start"].min() if len(blocks) else None
    last_end = blocks["end"].max() if len(blocks) else None

    # The answer first: are the vans ready, and what does it cost?
    past = night < current_night
    fleet_txt = "Your van" if n_vehicles == 1 else f"All {n_vehicles} vans"
    if n_short:
        headline = (f"{n_vehicles - n_short} of {n_vehicles} vans {'were' if past else 'will be'} full"
                    if n_vehicles > 1 else f"Your van {'was' if past else 'will'} not {'' if past else 'be '}full")
    else:
        verb = ("was" if past else "is") if n_vehicles == 1 else ("were" if past else "are")
        headline = f"{fleet_txt} {verb} ready" + (f" by {last_end:%H:%M}" if last_end is not None else "")
    if first_start is None:
        sub = "No charging needed."
    elif len(sells):
        who = "It" if n_vehicles == 1 else f"{sells['vehicle_id'].nunique()} of {n_vehicles} vans"
        sub = (f"{who} {'sold' if past else 'sells' if n_vehicles == 1 else 'sell'} power "
               f"back from {sells['start'].min():%H:%M}. Charging "
               f"{'used' if past else 'uses'} the cheapest hours.")
    elif past:
        sub = f"Charging waited for the cheapest hours and started at {first_start:%H:%M}."
    else:
        sub = (f"Plug in on return. Charging waits for the cheapest hours and starts at "
               f"{first_start:%H:%M}.")
    if v2g_on and not len(sells):
        sub += f" Prices {'were' if past else 'are'} too flat to sell power back."
    when = (night_name(night) or f"Night of {night:%a %d %b}")
    gain = cost_base - cost_opt
    earns = round(cost_opt) < 0
    gain_txt = (f"{abs(gain):,.0f} EUR {'better' if earns else 'less'} than charging on arrival"
                if round(gain) > 0 else "the same as charging on arrival")
    if n_short:          # less energy than needed, so a saving would be overstated
        gain_txt = "for the energy that fits into the night"
    wear_txt = f", after {v['wear_eur'].sum():,.0f} EUR battery wear" if len(sells) else ""
    hero_text.markdown(f"""<div class="hero"><div class="headline" role="heading" aria-level="1">{headline}</div>
<div class="sub">{sub}</div>
<div class="links"><a class="main" href="#your-fleet" target="_self">Change my fleet</a>
<a class="second" href="#van-by-van" target="_self">See each van</a></div></div>""",
                       unsafe_allow_html=True)
    hero_cost.markdown(f"""<div class="cost"><b>{abs(cost_opt):,.0f} EUR</b><div>{"Earned" if earns else "Charging cost"}, {when[0].lower() + when[1:]}.<br>{gain_txt[0].upper() + gain_txt[1:]}{wear_txt}.</div></div>""",
                       unsafe_allow_html=True)

    # The night as columns: height is the price, colour is what the fleet does
    n_charge = ((v["charge"] if v2g_on else plan["opt"]) > 1e-6).sum(axis=0)
    n_sell = (v["sold"] > 1e-6).sum(axis=0) if v2g_on else n_charge * 0
    cols = pd.DataFrame({
        "time": plan["idx"].tz_localize(None), "ct": p_all / 10,
        "charging": n_charge, "selling": n_sell,
        "state": ["Charging" if a and a >= b else "Selling back" if b else "Not charging"
                  for a, b in zip(n_charge, n_sell)]})
    cols["end"] = cols["time"] + pd.Timedelta(minutes=13)     # leaves a small gap
    lo = min(plan["arr"].min() - 60, 6 * 60)                  # minutes after 12:00
    hi = max(plan["dep"].max() + 60, 19 * 60)
    cols = cols[(plan["minutes"] >= lo) & (plan["minutes"] < hi)]
    states = {"Charging": CYAN, "Selling back": AMBER, "Not charging": "#2a72b7"}
    if not n_sell.any():
        states.pop("Selling back")
    with hero_chart:
        st.markdown('<div class="key">' + "".join(
            f'<span><i style="background:{c_}"></i>{k}</span>' for k, c_ in states.items())
            + "<span>Column height: price per kWh</span></div>", unsafe_allow_html=True)
        st.altair_chart(
            alt.Chart(cols).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
                x=alt.X("time:T", title=None, axis=alt.Axis(
                    format="%H:%M", tickCount="hour", grid=False, labelColor="#d6e7f7", domainColor="#8fbbe3",
                    tickColor="#8fbbe3", labelOverlap=True)),
                x2="end:T",
                y=alt.Y("ct:Q", title="ct per kWh", axis=alt.Axis(
                    tickCount=3, grid=False, domain=False, ticks=False, labelColor="#d6e7f7",
                    titleColor="#d6e7f7")),
                y2=alt.datum(0),
                color=alt.Color("state:N", legend=None, scale=alt.Scale(
                    domain=list(states), range=list(states.values()))),
                tooltip=[alt.Tooltip("time:T", format="%H:%M", title="Time"),
                         alt.Tooltip("ct:Q", format=".1f", title="ct per kWh" + (
                             " incl. grid fee" if tariff else "")),
                         alt.Tooltip("charging:Q", title="Vans charging")]
                + ([alt.Tooltip("selling:Q", title="Vans selling")] if n_sell.any() else []),
            ).properties(height=230, background="transparent"), width="stretch", theme=None)

    if n_short:
        st.warning(f"{n_short} of {n_vehicles} vans cannot be fully charged before they leave "
                   f"({short.sum():,.0f} kWh short). Raise the "
                   f"depot load cap or charger power, or allow more time at the depot.")

    table_box = st.container()

    # The night in detail: one row per van (grey = plugged in, blue = charging, orange =
    # selling) and the depot load below
    fl = plan["fleet"]
    t0 = plan["idx"][0]
    windows = pd.DataFrame({
        "vehicle_id": fl["vehicle_id"], "model": fl["model"],
        "plug_in": [t0 + pd.Timedelta(minutes=m) for m in plan["arr"]],
        "leave": [t0 + pd.Timedelta(minutes=m) for m in plan["dep"]],
    })
    show = list(windows.sort_values(["leave", "vehicle_id"])["vehicle_id"][:40])
    w = windows[windows["vehicle_id"].isin(show)].copy()
    bl = blocks[blocks["vehicle_id"].isin(show)].assign(action="Charge")
    if len(sells):
        bl = pd.concat([bl, sells[sells["vehicle_id"].isin(show)].assign(action="Sell")])
    for df, cols in ((w, ["plug_in", "leave"]), (bl, ["start", "end"])):
        for c in cols:
            df[c] = df[c].dt.tz_localize(None)
    price_df = pd.DataFrame({"time": plan["idx"].tz_localize(None), "load": opt_load / 0.25})
    # Same time range and left margin for the charts, so they line up
    t_lo = (windows["plug_in"].min() - pd.Timedelta(hours=1)).tz_localize(None).floor("h")
    t_hi = (windows["leave"].max() + pd.Timedelta(hours=1)).tz_localize(None).ceil("h")
    price_df = price_df[(price_df["time"] >= t_lo) & (price_df["time"] <= t_hi)]
    dom = alt.Scale(domain=[t_lo.isoformat(), t_hi.isoformat()])
    x_axis = alt.Axis(format="%H:%M", labelOverlap="greedy", grid=False)
    no_x = alt.Axis(format="%H:%M", labels=False, ticks=False, grid=False, domain=False)
    y_ax = dict(tickCount=3, minExtent=56, maxExtent=56)
    y = alt.Y("vehicle_id:N", title=None, sort=show,
              axis=alt.Axis(labelOverlap=False, labelBound=False, labelFlush=False,
                            minExtent=56, maxExtent=56))
    plugged = alt.Chart(w).mark_bar(color="#dfe5ee", height=11, cornerRadius=3).encode(
        x=alt.X("plug_in:T", title=None, scale=dom, axis=no_x), x2="leave:T", y=y,
        tooltip=[alt.Tooltip("vehicle_id:N", title="Van"), alt.Tooltip("model:N", title="Model"),
                 alt.Tooltip("plug_in:T", format="%H:%M", title="Plugs in"),
                 alt.Tooltip("leave:T", format="%H:%M", title="Leaves")])
    action_colour = alt.Color("action:N", legend=None, scale=alt.Scale(
        domain=["Charge", "Sell"], range=[OPTIMISED, V2G]))
    charging = alt.Chart(bl).mark_bar(height=11, cornerRadius=3).encode(
        x=alt.X("start:T", scale=dom), x2="end:T", y=y, color=action_colour,
        tooltip=[alt.Tooltip("vehicle_id:N", title="Van"),
                 alt.Tooltip("action:N", title="Signal"),
                 alt.Tooltip("start:T", format="%H:%M", title="From"),
                 alt.Tooltip("end:T", format="%H:%M", title="to"),
                 alt.Tooltip("power_kw:Q", format=".1f", title="Average kW"),
                 alt.Tooltip("energy_kwh:Q", format=".1f", title="kWh")])
    gantt = (plugged + charging).properties(
        height=max(120, 17 * len(show)),
        title="Vans (grey: plugged in, blue: charging" + (", orange: selling)" if v2g_on else ")"))
    load_chart = alt.Chart(price_df).mark_area(interpolate="step-after", color=OPTIMISED,
                                               opacity=0.25, line={"strokeWidth": 2}).encode(
        x=alt.X("time:T", title=None, scale=dom, axis=x_axis),
        y=alt.Y("load:Q", title=None, axis=alt.Axis(**y_ax)),
        tooltip=[alt.Tooltip("time:T", format="%H:%M", title="Time"),
                 alt.Tooltip("load:Q", format=",.0f", title="Depot load (kW)")],
    ).properties(height=170, title="Depot load (kW" + (", below zero: feeding back)" if v2g_on else ")"))
    if depot_limit is not None:
        load_chart = load_chart + alt.Chart(pd.DataFrame({"load": [depot_limit]})).mark_rule(
            color=INK, strokeDash=[6, 4]).encode(y="load:Q")
    st.markdown('<div class="section">The night in detail</div>', unsafe_allow_html=True)
    facts = (card("Energy charged", f"{(v['charge'] if v2g_on else plan['opt']).sum():,.0f} "
                  "<span class='unit'>kWh</span>")
             + card("Peak load", f"{max(peak_kw, 0):,.0f} <span class='unit'>kW</span>",
                    f"cap {depot_limit:,.0f} kW" if depot_limit else
                    f"{base_load.max() / 0.25:,.0f} kW if charging on arrival"))
    if len(sells):
        facts += (card("Sold back", f"{v['sold'].sum():,.0f} <span class='unit'>kWh</span>",
                       f"up to {max(-opt_load.min() / 0.25, 0):,.0f} kW at once")
                  + card("Gain from selling", f"{cost_smart - cost_opt:,.0f} "
                         "<span class='unit'>EUR</span>", "on top of smart charging"))
    st.markdown(f'<div class="kpis">{facts}</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.altair_chart(gantt, width="stretch")
        st.altair_chart(load_chart, width="stretch")
        if n_vehicles > len(show):
            st.caption(f"Timeline shows the first {len(show)} of {n_vehicles} vans. The "
                       f"table above and the download include all of them.")

    if v2g_on:
        with st.container(border=True):
            c_l, c_r = st.columns([3, 1.3], vertical_alignment="center")
            sellers = (list(sells.groupby("vehicle_id")["energy_kwh"].sum()
                            .sort_values(ascending=False).index) if len(sells) else [])
            order_v = sellers + [i for i in fl["vehicle_id"] if i not in sellers]
            pick = c_r.selectbox("Van", order_v, key="soc_vehicle")
            c_l.markdown(f"**Battery level (%), {pick}** · {fl.set_index('vehicle_id').at[pick, 'model']}")
            i_v = int(fl.index[fl["vehicle_id"] == pick][0])
            use_slots = (plan["minutes"] >= plan["arr"][i_v]) & (plan["minutes"] < plan["ready"][i_v])
            t_soc = plan["idx"][use_slots].tz_localize(None) + pd.Timedelta(minutes=15)
            ch, se = v["charge"][i_v][use_slots], v["sold"][i_v][use_slots]
            start_soc = v["soc"][i_v][use_slots][0] - (
                ch[0] * sc.efficiency - se[0] / 0.92) / fl.at[i_v, "battery_kwh"]
            soc_df = pd.DataFrame({
                "time": t_soc.insert(0, t_soc[0] - pd.Timedelta(minutes=15)),
                "soc": [start_soc * 100, *(v["soc"][i_v][use_slots] * 100)],
                "signal": ["Return", *("Charge" if c > 1e-6 else "Sell" if x > 1e-6 else "Wait"
                                       for c, x in zip(ch, se))]})
            soc_line = alt.Chart(soc_df).mark_line(strokeWidth=2, color=OPTIMISED).encode(
                x=alt.X("time:T", title=None, scale=dom, axis=x_axis),
                y=alt.Y("soc:Q", title=None, scale=alt.Scale(domain=[0, 100]),
                        axis=alt.Axis(values=[0, 25, 50, 75, 100], minExtent=56, maxExtent=56)))
            soc_hover = alt.Chart(soc_df).mark_point(size=120, opacity=0).encode(
                x="time:T", y="soc:Q",
                tooltip=[alt.Tooltip("time:T", format="%H:%M", title="Time"),
                         alt.Tooltip("soc:Q", format=".0f", title="Battery level (%)"),
                         alt.Tooltip("signal:N", title="Signal")])
            floor_df = pd.DataFrame({"soc": [min_soc], "time": [t_hi],
                                     "label": [f"minimum for selling, {min_soc}%"]})
            floor = alt.Chart(floor_df).mark_rule(color=INK, strokeDash=[6, 4]).encode(y="soc:Q")
            floor_txt = alt.Chart(floor_df).mark_text(
                align="right", dx=-6, dy=10, color="#4d5f73", fontSize=12).encode(
                x=alt.X("time:T", scale=dom), y="soc:Q", text="label:N")
            st.altair_chart((floor + floor_txt + soc_line + soc_hover).properties(
                height=190), width="stretch")

    # Schedule per van and export for a charge point management system
    table = blocks.assign(window=blocks["start"].dt.strftime("%H:%M") + "–" +
                          blocks["end"].dt.strftime("%H:%M")) \
        .groupby(["vehicle_id", "model"]).agg(
            charging_windows=("window", ", ".join), energy_kwh=("energy_kwh", "sum"),
            cost_eur=("cost_eur", "sum")).reset_index()
    table = windows.merge(table, on=["vehicle_id", "model"], how="left")
    table["selling_windows"], table["sold_kwh"] = "–", 0.0
    if v2g_on:
        table["cost_eur"] = v["net_eur"]
        if len(sells):
            sw = (sells["start"].dt.strftime("%H:%M") + "–" + sells["end"].dt.strftime("%H:%M")) \
                .groupby(sells["vehicle_id"]).agg(", ".join)
            table["selling_windows"] = table["vehicle_id"].map(sw).fillna("–")
            table["sold_kwh"] = v["sold"].sum(axis=1)
    table = table.assign(short=short).sort_values(["leave", "vehicle_id"])
    table["plug_in"] = table["plug_in"].dt.strftime("%H:%M")
    table["leave"] = table["leave"].dt.strftime("%H:%M")
    table["status"] = ["Short" if s > 0.5 else "Ready" for s in table["short"]]

    with table_box:
        st.markdown('<div class="section" id="van-by-van">Van by van, first to leave on top</div>',
                    unsafe_allow_html=True)
        exp_l, exp_r = st.columns([1, 2], vertical_alignment="center")
        with exp_l:
            export = all_blocks if v2g_on else blocks
            export = export.assign(start=export["start"].dt.strftime("%Y-%m-%d %H:%M"),
                                   end=export["end"].dt.strftime("%Y-%m-%d %H:%M")).round(3)
            st.download_button("Download schedule (CSV)", export.to_csv(index=False),
                               file_name=f"charging_schedule_{night}.csv", mime="text/csv",
                               type="primary", width="stretch",
                               help="One row per charging block: vehicle, start, end, average kW, "
                                    "kWh and cost, in German local time.")
        with exp_r:
            # Simple timer rule for chargers without smart control
            night_mask = (plan["minutes"] >= 6 * 60) & (plan["minutes"] < 20 * 60)
            roll = pd.Series(plan["total"][night_mask]).rolling(16).mean()
            if roll.notna().any():
                end_i = int(roll.idxmin())
                t_from = plan["idx"][night_mask][end_i - 15]
                st.caption(f"Chargers without smart control: set a timer for **{t_from:%H:%M} to "
                           f"{t_from + pd.Timedelta(hours=4):%H:%M}**, the cheapest 4 hours of "
                           f"this night.")
        v2g_cols = ["selling_windows", "sold_kwh"] if v2g_on else []
        st.dataframe(
            table[["vehicle_id", "model", "plug_in", *v2g_cols[:1], "charging_windows", "leave",
                   "energy_kwh", *v2g_cols[1:], "cost_eur", "status"]],
            hide_index=True, width="stretch", height=min(420, 36 * (len(table) + 1)),
            column_config={
                "vehicle_id": st.column_config.TextColumn("Van", width="small"),
                "model": "Model", "plug_in": "Plugs in",
                "charging_windows": st.column_config.TextColumn("Charge during", width="medium"),
                "leave": "Leaves",
                "selling_windows": st.column_config.TextColumn("Sell during", width="medium"),
                "sold_kwh": st.column_config.NumberColumn("Sold back", format="%.0f kWh"),
                "energy_kwh": st.column_config.NumberColumn("Charged", format="%.0f kWh", width="small")
                if v2g_on else st.column_config.ProgressColumn(
                    "Energy", format="%.0f kWh", min_value=0,
                    max_value=float(max(table["energy_kwh"].max(), 1))),
                "cost_eur": st.column_config.NumberColumn(
                    "Net cost" if v2g_on else "Cost", format="%.2f EUR",
                    help=("Charging cost, minus income from selling, plus battery wear. "
                          if v2g_on else "") + "A minus sign means the van earned money."),
                "status": st.column_config.TextColumn("Status", width="small")})

# ---------- savings report ----------

with tab_report:
    rep_l, rep_r = st.columns([3, 1.3], vertical_alignment="bottom")
    with rep_r:
        period = st.date_input("Period", (first_day, last_day), min_value=first_day,
                               max_value=last_day)
    with rep_l:
        st.markdown('<div class="planhead">'
                    '<div class="title">What the plan saves compared with charging on '
                    'arrival</div></div>', unsafe_allow_html=True)
    if not isinstance(period, tuple) or len(period) != 2:
        st.info("Pick a start and an end date.")
        st.stop()
    sc_period = replace(sc, start=str(period[0]), end=str(period[1]))
    with st.spinner("Planning every night of the period..."):
        res = run(replace(sc_period, v2g=False), DB_KEY)
    nights, profile = res["nights"], res["profile"]
    if nights.empty:
        st.warning("No complete nights in this period. Choose a longer period.")
        st.stop()

    cb, co = nights["cost_base"].sum(), nights["cost_opt"].sum()
    saving, share = cb - co, (cb - co) / cb if cb else 0
    energy = nights["energy_mwh"].sum()
    n_nights = len(nights)
    per_vehicle_year = saving / n_vehicles * 365 / n_nights
    unmet = nights["unmet_kwh"].sum()
    fee_saving = nights["fee_base"].sum() - nights["fee_opt"].sum()
    annual_mwh = energy * 365 / n_nights

    st.markdown('<div class="kpis">'
                + card("Saving", f"{saving:,.0f} <span class='unit'>EUR</span>",
                       f"{share:.0%} of {cb:,.0f} EUR")
                + card("Per van", f"{per_vehicle_year:,.0f} <span class='unit'>EUR/yr</span>",
                       f"{n_nights} nights, scaled to a year")
                + card("Average price paid", f"{co / energy:,.0f} <span class='unit'>EUR/MWh</span>",
                       f"{cb / energy:,.0f} if charging on arrival")
                + card("From grid fees", f"{fee_saving:,.0f} <span class='unit'>EUR</span>"
                       if tariff is not None else "–",
                       escape(fee_label) if tariff is not None else "choose a grid tariff")
                + card("Energy", f"{energy:,.1f} <span class='unit'>MWh</span>",
                       f"about {annual_mwh:,.0f} MWh a year")
                + "</div>", unsafe_allow_html=True)
    if unmet >= 1:
        st.warning(f"Some vans cannot be fully charged ({unmet:,.0f} kWh short over the "
                   f"period), so the optimised cost covers less energy and the saving is "
                   f"overstated. Raise the depot load cap or charger power.")
    if tariff is not None and annual_mwh > 100:
        st.info(f"This fleet uses about {annual_mwh:,.0f} MWh a year. Sites above roughly "
                f"100 MWh usually have power metering, and time-of-use grid fees under "
                f"Module 3 then do not apply.")

    # V2G on top: solved separately, because it takes longer than smart charging alone
    v2g_nights = None
    if v2g_on:
        ready = n_vehicles <= BIG_FLEET or st.session_state.get("v2g_report") == sc_period
        if not ready and st.button(f"Calculate V2G for {n_vehicles} vans",
                                   help="Takes about a minute for a large fleet."):
            st.session_state["v2g_report"], ready = sc_period, True
        if ready:
            with st.spinner("Planning V2G for every night of the period..."):
                v2g_nights = run(sc_period, DB_KEY)["nights"]
    if v2g_nights is not None:
        gain = co - v2g_nights["cost_v2g"].sum()
        wear = v2g_nights["wear_eur"].sum()
        yr = 365 / n_nights / n_vehicles
        gain_yr, wear_yr = gain * yr, wear * yr
        rng = (f"{gain_yr - wear_yr:,.0f} to {gain_yr + wear_yr:,.0f} EUR if this plan causes "
               f"twice the wear, or none" if wear_yr >= 1 else "battery wear not counted")
        st.markdown('<div class="planhead"><div class="title">What V2G adds to smart charging'
                    '</div></div><div class="kpis">'
                    + card("V2G gain per van", f"{gain_yr:,.0f} <span class='unit'>EUR/yr</span>",
                           rng)
                    + card("Smart charging alone",
                           f"{per_vehicle_year:,.0f} <span class='unit'>EUR/yr</span>",
                           "per van, against charging on arrival")
                    + card("Fleet gain from V2G", f"{gain:,.0f} <span class='unit'>EUR</span>",
                           f"over {n_nights} nights")
                    + card("Sold back", f"{v2g_nights['sold_mwh'].sum():,.1f} "
                           f"<span class='unit'>MWh</span>",
                           f"{v2g_nights['sold_mwh'].sum() / energy:.0%} of the energy the fleet needs")
                    + card("Battery wear", f"{wear:,.0f} <span class='unit'>EUR</span>",
                           "already taken off the gain")
                    + "</div>", unsafe_allow_html=True)
        nights = nights.merge(v2g_nights[["night", "cost_v2g", "wear_eur", "sold_mwh"]], on="night")

    # Add the year to the labels once the period reaches the same month of the next year
    dates = pd.to_datetime(nights["night"])
    repeats = dates.dt.to_period("M").nunique() > dates.dt.month.nunique()
    m = nights.assign(month=dates.dt.strftime("%b %y" if repeats else "%b")) \
              .groupby("month", sort=False)[[c for c in ("cost_base", "cost_opt", "cost_v2g")
                                             if c in nights]].sum().reset_index()
    three = "cost_v2g" in m
    names = {"cost_base": "Charge on arrival", "cost_opt": "Smart charging" if three else "Optimised",
             "cost_v2g": "V2G"}
    m_long = m.rename(columns=names).melt(id_vars="month", var_name="strategy", value_name="cost")
    with st.container(border=True):
        st.altair_chart(
            alt.Chart(m_long).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                x=alt.X("month:N", title=None, sort=list(m["month"]),
                        axis=alt.Axis(labelAngle=0)),
                xOffset=alt.XOffset("strategy:N", sort=THREE_CASES if three else
                                    ["Charge on arrival", "Optimised"]),
                y=alt.Y("cost:Q", title="EUR"),
                color=alt.Color("strategy:N", title=None,
                                scale=THREE_COLOURS if three else STRATEGY_COLOUR,
                                legend=alt.Legend(orient="top")),
                tooltip=[alt.Tooltip("month:N", title="Month"),
                         alt.Tooltip("strategy:N", title="Strategy"),
                         alt.Tooltip("cost:Q", format=",.0f", title="Cost (EUR)")],
            ).properties(height=280, title="Electricity cost per month"
                         + (" (V2G: net of sales, including battery wear)" if three else "")),
            width="stretch")
    st.download_button("Download nightly results (CSV)", nights.to_csv(index=False),
                       file_name="fleet_charging_results.csv", mime="text/csv")

# ---------- price patterns ----------

with tab_patterns:
    prof = profile.assign(time=clock(profile["minute"]),
                          month=pd.to_datetime(profile["night"]).dt.strftime("%Y-%m"))
    night_only = prof[(prof["minute"] >= 6 * 60) & (prof["minute"] < 20 * 60)]  # 18:00-08:00
    heat = night_only.groupby(["month", "time"])["price"].mean().reset_index()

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
    st.markdown('<div class="planhead">'
                f'<div class="title">The cheapest 4 hours of the night most often start at '
                f'{common} (until {common_to})</div></div>', unsafe_allow_html=True)
    st.caption("Based on the savings report period. A fixed timer captures part of the "
               "saving; the plan does better because it follows each night's prices.")

    heat["slot"] = heat["time"].dt.strftime("%H:%M")
    order = [clock(m_).strftime("%H:%M") for m_ in range(6 * 60, 20 * 60, 15)]
    lo, hi = heat["price"].quantile([0.05, 0.95])
    with st.container(border=True):
        st.altair_chart(
            alt.Chart(heat).mark_rect().encode(
                x=alt.X("slot:O", title=None, sort=order,
                        axis=alt.Axis(labelAngle=0, labelOverlap=False,
                                      labelExpr="substring(datum.value, 3, 5) == '00' ? datum.value : ''")),
                y=alt.Y("month:O", title=None, axis=alt.Axis(labelOverlap=False)),
                color=alt.Color("price:Q", title="EUR/MWh",
                                scale=alt.Scale(scheme="blues", reverse=True, domain=[lo, hi],
                                                clamp=True)),
                tooltip=[alt.Tooltip("month:O", title="Month"), alt.Tooltip("slot:O", title="Time"),
                         alt.Tooltip("price:Q", format=".1f", title="Average EUR/MWh")],
            ).properties(height=max(200, 30 * heat["month"].nunique()),
                         title="Average price" + (" incl. grid fee" if tariff else "")
                               + ", 18:00 to 08:00, by month (darker = cheaper)"),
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
    with st.container(border=True):
        st.altair_chart(
            alt.Chart(avg_long).mark_area(opacity=0.3, line={"strokeWidth": 2}).encode(
                x=x_clock, y=alt.Y("kw:Q", title="kW", stack=None),
                color=alt.Color("strategy:N", title=None, scale=STRATEGY_COLOUR,
                                legend=alt.Legend(orient="top")),
                tooltip=[alt.Tooltip("time:T", format="%H:%M", title="Time"),
                         alt.Tooltip("strategy:N", title="Strategy"),
                         alt.Tooltip("kw:Q", format=",.1f", title="Average depot load (kW)")],
            ).properties(height=240, title="Average depot load by time of day"),
            width="stretch")

# ---------- method ----------

with tab_method:
    left, right = st.columns([3, 2])
    with left:
        st.markdown(
            "#### How the plan is made\n"
            "For every van and every 15-minute slot it is plugged in, the planner decides "
            "how much energy to draw, between zero and the charger's limit. Every van must "
            "leave with the energy its next day needs. The planner minimises the total cost at "
            "day-ahead prices. With a grid connection limit, all chargers together may not "
            "exceed it in any slot.\n\n"
            "Without a grid limit each van's problem is independent and the optimum is to "
            "fill its cheapest available slots first. With a limit, each night is solved as a "
            "linear programme with HiGHS. The full-year reference model in the repository uses "
            "Pyomo with HiGHS.\n\n"
            "**No forecast is needed.** Day-ahead prices for the whole next day are published "
            "around 13:00, before the vans return, so every price in the charging window is "
            "known when the plan is made.\n\n"
            "#### Assumptions\n"
            "- Wholesale day-ahead prices (DE-LU, SDAC). Taxes, levies and margin can be added "
            "as a flat charge; it changes the percentage, not the euro saving.\n"
            "- Optional time-variable grid fee under §14a EnWG Module 3, with one major grid "
            "operator per state (net, price sheets linked in the panel). Nights use the rates of "
            "their own year. Operators apply "
            "the time windows all year or only in some quarters; outside them the standard rate "
            "applies. Module 3 needs a smart meter and no registering power metering, so it "
            "mainly fits small sites; check eligibility with the grid operator.\n"
            "- Return and departure times are drawn at random within the chosen windows; daily "
            "energy use varies by ±20% around the chosen share.\n"
            "- Constant charging power, 92% charging efficiency, target charge 90%.\n"
            "- The fleet does not move the market. Days without SDAC prices on ENTSO-E are skipped."
        )
        st.markdown(
            "#### Vehicle-to-grid (V2G)\n"
            "With V2G switched on, the plan tracks each battery's level and may also sell power "
            "back at the day-ahead price. A van sells only if the price covers recharging, "
            "losses (8% each way) and battery wear, it stays above the minimum charge, and it "
            "still leaves with the same charge. It never sells at negative prices.\n\n"
            "**Battery wear** is an estimate: 4 ct per kWh sold for the ID. Buzz Cargo and "
            "E-Transit (assumed NMC cells) and 1 ct for the eSprinter (LFP). It comes from "
            "[ageing models published by NREL](https://github.com/NatLabRockies/BLAST-Lite) for "
            "similar large cells, projected over 8 years, not from tests on these vans. "
            "Temperature is assumed constant and pack effects are not included.\n\n"
            "**Fees.** Power sold back is assumed to be refunded for other charges and for the "
            "lowest grid fee of the night. In practice this depends on rules that are still being "
            "introduced and on the contract."
        )
    with right:
        st.markdown("#### Vans")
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
