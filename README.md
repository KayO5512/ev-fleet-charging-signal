# ⚡ Fleet Charging Planner

**What does price-aware overnight charging save an electric fleet?**

This tool pulls German day-ahead electricity prices from ENTSO-E, caches them in SQLite, plans cost-minimal overnight charging for an electric fleet with Pyomo and HiGHS, and compares it with charging on arrival. The interactive planner lets you set your own fleet size, vehicle mix, charger power, schedules, grid connection limit and time-variable grid fees for each German state, and recalculates the savings for every night of the year.

![Dashboard](docs/dashboard.gif)

**Live demo:** [open the dashboard](https://ev-fleet-charging-signal-6k375q62ylvycegbrnqmig.streamlit.app)

## Reference results: 5 vans, 1 January to 20 December 2026

| | Charge on arrival | Optimised | Difference |
|---|---|---|---|
| Energy charged | 99.5 MWh | 99.5 MWh | same |
| Cost | 16,961 EUR | 12,312 EUR | **-4,649 EUR (-27.4%)** |
| Average price paid | 170.5 EUR/MWh | 123.8 EUR/MWh | market average: 131.1 |
| Saving per van | | | **about 930 EUR** |

Charging on arrival lands right on the evening price peak, so the fleet pays 30% above the market average. The optimiser moves the same energy into the night and ends up paying *less* than the market average.

**Flexibility is what pays.** Vans that need only a small share of their plug-in window to fill up save the most. The Mercedes eSprinters (113 kWh on 11 kW) need most of the night just to charge, so they save least.

## Vehicle-to-grid (V2G): what does selling back add?

`v2g.py` also lets the vans sell power back on the day-ahead market, and tracks each battery's level. All three cases leave every van with the same charge at departure.

| 5 vans, 1 January to 20 December 2026 | Net cost |
|---|---|
| Charge on arrival | 16,961 EUR |
| Smart charging | 12,312 EUR |
| V2G, after losses and battery wear | 11,663 EUR |

V2G adds **about 130 EUR per van** on top of smart charging, or about 88 EUR if battery wear costs twice the estimate. Smart charging does most of the work. This is a what-if simulation: it assumes V2G-capable vans, chargers and contracts, and that fees and taxes on power sold back are refunded.

`battery_wear.py` estimates the wear: about 4 ct per kWh sold for NMC cells and 1 ct for LFP. It uses ageing models published by NREL ([BLAST-Lite](https://github.com/NatLabRockies/BLAST-Lite)) for similar large cells, not tests on these vans' batteries. As a second check, the LFP ageing model of [Schimpe et al. (2018)](https://doi.org/10.1149/2.1181714jes), fitted to a small 3 Ah cell, gives close to 0 ct for the same schedules, so 1 ct is the more cautious figure. The dashboard has the same V2G option as a switch, off by default.

## How it works

```
ENTSO-E day-ahead prices ──► SQLite (local prices.db) ┬──► baseline.py  (charge on arrival) ──┐
                                                      │                                       ├──► dashboard.py
fleet.py ──► sessions.csv ────────────────────────────┴──► optimise.py  (Pyomo + HiGHS) ──────┘
```

| Step | Script | What it does |
|---|---|---|
| 1 | `cache_prices.py` | Downloads DE-LU day-ahead (SDAC) prices month by month into `prices.db`. Handles 15-minute and hourly resolution and clock changes, retries temporary server errors, and records days with no data. |
| 2 | `fleet.py` | Builds one overnight charging session per van per night and saves `sessions.csv`. |
| 3 | `baseline.py` | Charges every van at full power from plug-in. This is the reference. |
| 4 | `optimise.py` | Linear programme: minimise cost subject to each van's energy need, charger power and plug-in window. Optional depot connection limit. |
| 5 | `planner.py` + `grid_fees.csv` | Fast scenario engine for the dashboard: exact cheapest-slot filling without a grid limit, one HiGHS linear programme per night with a limit. |
| 6 | `v2g.py` + `battery_wear.py` | V2G signal (charge, wait or sell) with Pyomo and HiGHS, and the battery wear cost behind it. |
| 7 | `dashboard.py` | The interactive Fleet Charging Planner (Streamlit). |

**The model.** For every session *s* and 15-minute slot *t* in its plug-in window, choose the energy drawn *x(s,t)*:

- minimise Σ price(t) · x(s,t)
- subject to Σₜ x(s,t) = energy needed(s) for every session
- and 0 ≤ x(s,t) ≤ charger power(s) × 0.25 h
- optionally Σₛ x(s,t) ≤ depot limit × 0.25 h in every slot

All 1,745 sessions (about 87,000 variables) solve in seconds with HiGHS.

**Why no price forecast?** Day-ahead prices for the whole next day are published around 13:00. The vans plug in from about 17:00 and leave the next morning, so every price in their window is already known. This is how the schedule would run in practice.

## The fleet

| Vans | Model | Usable battery | AC charger |
|---|---|---|---|
| 2 | VW ID. Buzz Cargo | 77 kWh | 11 kW |
| 2 | Mercedes eSprinter | 113 kWh | 11 kW |
| 1 | Ford E-Transit | 68 kWh | 11 kW |

Arrival (about 17:00 to 19:00) and departure (about 06:00 to 07:30) vary randomly from night to night with a fixed seed. Each van must reach 85 to 90% state of charge by departure. Any fleet can be used instead by supplying a `sessions.csv` with the columns `vehicle_id, arrival, departure, charger_kw, energy_needed_kwh`.

## Run it yourself

```bash
git clone <this repo>
cd <repo folder>
pip install -r requirements.txt
```

You need a free ENTSO-E API token. Register at [transparency.entsoe.eu](https://transparency.entsoe.eu), request API access by email, then copy `.env.example` to `.env` and paste your token. Then:

```bash
streamlit run dashboard.py
```

On first start the dashboard fetches the last 7 days of prices, so tonight's charging plan appears within seconds, and loads the rest of the year into a local `prices.db` in the background (about a minute) for the savings figures. After that it refreshes the last 14 days every few hours. To run the reference pipeline from the command line:

```bash
python cache_prices.py
python fleet.py
python baseline.py
python optimise.py
python v2g.py
python battery_wear.py
```

## Price data and licence

The price data comes from the **ENTSO-E Transparency Platform** ([transparency.entsoe.eu](https://transparency.entsoe.eu)), day-ahead prices for bidding zone DE-LU. Under the platform's terms of use, day-ahead prices are not on ENTSO-E's open-data (CC BY 4.0) list, so raw prices are not redistributed here: `prices.db` and the slot-by-slot schedule files stay on your own machine (see `.gitignore`). The live app fetches prices from ENTSO-E with its own token and shows only charts and results derived from them. Your token stays in `.env` locally, or in the app's secret settings on Streamlit Cloud (`ENTSOE_API_KEY`), and is never committed.

## Assumptions and limitations

- **Wholesale by default.** Taxes, levies and supplier margin can be added as a flat charge per MWh. They apply in both cases, so the saving in euros holds but the percentage on a full bill is smaller.
- **Time-variable grid fees (optional).** Under §14a EnWG Module 3, grid operators charge less at night and more in the evening peak. `grid_fees.csv` holds the 2026 and 2027 rates and time windows of one major grid operator per state (plus Flensburg), net, each with a link to its source. Every night uses the rates of its own year. Module 3 needs a smart meter and no registering power metering, so it mainly fits small sites (roughly under 100 MWh a year); see the [Bundesnetzagentur](https://www.bundesnetzagentur.de/DE/Vportal/Energie/SteuerbareVBE/Netzentgelt_table.html). With 2026 rates and a 5-van fleet it raises the yearly saving from about 940 EUR per van (wholesale only) to between about 1,230 EUR (WEMAG Netz) and 2,900 EUR (Westnetz), depending on the operator.
- **Simulated schedule.** Arrival times and states of charge are random draws, not measured data.
- **Price-taker.** The fleet is too small to move the market.
- **Simplified charging.** Constant power up to full, 92% charging efficiency.
- **Data gaps.** Two days (20 November and 19 December 2026) have no SDAC price on ENTSO-E and are skipped. On those days ENTSO-E only publishes a separate local auction (classification sequence 2), which is not used.

## Technical notes

- Bidding zone DE-LU, EIC `10Y1001A1001A82H`, via [entsoe-py](https://github.com/EnergieID/entsoe-py).
- Day-ahead prices are in 15-minute resolution since 1 October 2025. The code handles 96 and 24 periods a day, and 92 or 100 on clock-change days.
- Timestamps are stored in UTC and shown in Europe/Berlin time.
- The API token is read from `.env` and is never committed.

## What's next

This is groundwork for my master's thesis on vehicle-to-grid (V2G) for logistics fleets at Europa-Universität Flensburg. Next steps: balancing markets such as FCR, a more detailed battery wear model, measured fleet data, and the question of how small fleets can be aggregated to make flexibility commercially viable.

## Author

Kweku, M.Eng. student, Europa-Universität Flensburg · [GitHub](https://github.com/KayO5512)
