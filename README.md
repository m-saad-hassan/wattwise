# ⚡ WattWise: Agentic AI Energy Copilot for Smart Buildings

**PakAngels Generative & Agentic AI Training, Cohort 12: Midterm Hackathon** · Category: Electrical / Smart Buildings

**Live app:** https://wattwise-energy-copilot.streamlit.app

WattWise turns raw smart-meter data into answers a facility manager can act on. An AI agent forecasts demand,
detects energy waste, prices every problem in PKR and writes the action plan, all from a plain-language question such as
*"Where are we wasting electricity and what should we fix first?"*

## The problem
Pakistani commercial buildings (hospitals, schools, offices) pay some of the highest electricity tariffs in the region.
Many already have smart meters and a BMS/EMS, but the data sits in dashboards that nobody has time to read. Waste such as
HVAC left on overnight, lights on through the weekend, or a failed capacitor bank causing power-factor penalties goes
unnoticed for weeks, and every week costs hundreds of thousands of rupees.

## What it does
| Feature | How |
|---|---|
| **🤖 Copilot chat** | LLM agent (Groq GPT-OSS 120B / Gemini / OpenAI) with 5 function-calling tools; it decides which analysis to run, calls it, and answers with evidence. Shows its tool steps. |
| **🔎 Waste & savings** | Learns each meter's normal baseline (meter × day-type × hour), flags excess hours, groups them into events and classifies: after-hours, weekend, spike, daytime, low power factor. Each issue gets a cost, a fix, a one-off cost and a payback period. |
| **📈 Forecast** | LightGBM with lag (24h, 48h, 168h), rolling, calendar and temperature features; recursive 7-day forecast; walk-forward back-test (MAPE ≈ 4% on the sample). |
| **💰 Bill engine** | Time-of-use tariff (peak/off-peak by season), power-factor penalty, CO₂, all configurable. |
| **📄 Audit report** | One click: the LLM writes a full energy-audit report (findings, action plan, payback table) from the analysis, downloadable as Markdown. |
| **Offline mode** | With no API key, or if the AI model fails, a rule-based planner answers the same questions, so the demo never fails. |

## Architecture
```
Smart meters (Modbus RTU / RS-485) → IoT gateway → CSV / database
                │
                ▼
     core/data.py      load + resample hourly per meter (or built-in sample hospital)
                │
   ┌────────────┼──────────────┬──────────────┐
   ▼            ▼              ▼              ▼
tariff.py   forecast.py    anomalies.py   (cached EnergyContext)
bill, TOU   LightGBM       baseline,
PF penalty  recursive      waste events,
            7-day          costed fixes
   └────────────┴──────┬───────┴──────────────┘
                       ▼
             core/agent.py: LLM agent (OpenAI-compatible tool calling)
             tools: get_building_overview · get_bill · get_consumption · find_waste · forecast_demand
                       ▼
             app.py: Streamlit UI (Copilot · Overview · Waste · Forecast · Audit Report)
```

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Optional: create `.streamlit/secrets.toml` with `GROQ_API_KEY = "gsk_..."` (free key at console.groq.com), or paste a key in the sidebar.

## Deploy (Streamlit Community Cloud, free)
1. Push this folder to a public GitHub repository.
2. On share.streamlit.io → **Create app** → pick the repo, branch `main`, file `app.py`.
3. **Advanced settings → Secrets**: `GROQ_API_KEY = "gsk_..."` → **Deploy**.

## Tests
```bash
pip install -r requirements-dev.txt
pytest -q
```
34 automated tests cover the CSV loader (long/wide formats, 15-minute data, time zones, gaps, negative and invalid
values, bad files), the bill engine, waste detection, the forecast, every agent tool with odd arguments, the agent loop
against a scripted fake model (bad JSON, unknown tools, repeated calls, empty answers), and the Streamlit UI end to end.
GitHub Actions runs them on every push.

## Security
- **API keys** live only in Streamlit Cloud *Secrets* (encrypted) or in a visitor's own session; they are never in the
  code, the repo history, logs or the page. `.streamlit/secrets.toml` is git-ignored.
- **Shared-key protection:** when the app's own key is used, each visitor gets 30 AI questions and 5 AI reports per hour,
  and the whole app 400 AI calls per hour; after that it answers in offline mode. The model is locked to the default so
  visitors can't switch the owner's key to a pricier model. A visitor's own key is not limited.
- **Read-only agent:** every tool only reads the meter data; the AI cannot change, send or delete anything. Tool errors
  go back to the model, and the prompt forbids figures no tool returned.
- **Uploads** are processed in memory and never stored; files are capped at 25 MB, 2 million readings and 200 meters;
  meter names are stripped of markup and capped at 60 characters; HTML is only rendered from escaped values.
- **Dependencies** are pinned to major versions and checked with `pip-audit` (no known vulnerabilities as of Dec 2026).

## Use your own data
Upload a CSV in the sidebar, either:
- **long**: `timestamp, meter, kwh[, pf, temp_c]` (one row per meter per interval), or
- **wide**: `timestamp, <meter 1>, <meter 2>, …` (kWh per column).

Any interval (15 min, 30 min) is resampled to hourly. Missing hours are never counted as zero use: gaps of up to
6 hours are interpolated, longer outages are left out, and negative or invalid readings are dropped. The sidebar's
**Data check** reports what was cleaned. At least 2 days are needed for the analysis and 3 weeks for the forecast.
`data/sample_meter_data.csv` shows the format.

## Sample building
A simulated 6-meter hospital block in Islamabad (HVAC & chillers, OPD, wards, OT & ICU, lighting, pumps & lifts) with
seasonal temperature, occupancy and four planted real-world faults: HVAC night schedule override, failed capacitor bank on
the pumps, common-area lighting left on all Sunday, and a faulty heater spike. WattWise finds all four.

## Assumptions
Tariff rates (PKR 58 peak / 49 off-peak), the power-factor penalty rule and the fix costs are illustrative defaults and
editable in the sidebar. Replace them with figures from the building's latest bill and vendor quotations.

## Tech stack
Python · Streamlit · LightGBM · pandas · NumPy · Plotly · OpenAI-compatible SDK (Groq GPT-OSS 120B, Google Gemini, OpenAI) · LLM function calling

## Team
| Role | Name |
|---|---|
| Team Lead | Muhammad Saad Hassan |
| Member | Irum Badshah |
| Member | Tanzila Javed |
| Member | Aiman Badshah |
| Member | Nida Amin |
