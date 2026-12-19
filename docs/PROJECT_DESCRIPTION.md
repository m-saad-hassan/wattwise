# WattWise: Agentic AI Energy Copilot for Smart Buildings

**Category:** Electrical / Smart Buildings (Automation) · **Team lead:** Muhammad Saad Hassan · PakAngels Generative & Agentic AI Training, Cohort 12, Midterm Hackathon

## Objective
Commercial buildings in Pakistan, such as hospitals, schools and offices, pay high time-of-use electricity tariffs and power-factor penalties. Many already have smart meters and a Building or Energy Management System, but the data sits in dashboards that nobody has time to study. Everyday faults like HVAC left running overnight, lights on through the weekend or a failed capacitor bank go unnoticed for weeks and cost hundreds of thousands of rupees a month.

WattWise's objective is to turn raw smart-meter data into answers a facility manager can act on today: where electricity is being wasted, what it costs in PKR, what to fix first, and how quickly the fix pays for itself.

## What it does
- **Copilot chat (agentic AI).** The manager asks in plain English or Roman Urdu, for example "Where are we wasting electricity and what should we fix first?". A large language model agent decides which analysis tools to call, runs them on the building's own data and answers with evidence, a fix, the fix's cost and its payback. The tool steps it took are shown under every answer.
- **Waste and savings.** WattWise learns each sub-meter's normal load for every hour of a weekday and of a Sunday, flags hours that run well above it, groups them into events and labels them: after-hours load, weekend load, abnormal spike, daytime excess or low power factor. Every issue is priced and paired with a corrective action.
- **Demand forecast.** A LightGBM model with lag, rolling, calendar and temperature features forecasts the next 7 days hour by hour, and the forecast is priced under the tariff.
- **One-click audit report (generative AI).** The LLM writes a complete energy-audit report (summary, bill by meter, findings, action plan with payback, outlook), which the manager downloads and sends to finance.

## Technical details
- **Agent:** OpenAI-compatible function calling with five tools (building overview, bill, consumption, find waste, forecast demand). Default model: Llama 3.3 70B on Groq; Google Gemini and OpenAI also work. The system prompt forbids invented figures, so every number comes from a tool result. With no API key, a rule-based planner answers the same questions, so the app never breaks during a demo.
- **Analytics:** pandas baselines (median per meter × day type × hour), event grouping and classification, time-of-use billing with seasonal peak windows and a power-factor penalty, CO2 estimates.
- **Forecasting:** LightGBM, recursive day-by-day prediction, walk-forward back-test on the last 7 days.
- **App:** Streamlit and Plotly, deployed free on Streamlit Community Cloud. Accepts CSV exports from any EMS, in long or wide format and at any interval (resampled to hourly).
- **Sample building:** a simulated six-meter hospital block in Islamabad with seasonal temperature, occupancy patterns and four planted real-world faults.

## Results on the sample building
- All 4 planted faults detected, with no false issues.
- PKR 330,449 a month recoverable (4.9% of a PKR 6.79 M monthly bill), about PKR 4.0 M a year.
- PKR 280,000 of fixes pay back in under a month; the largest, restoring the HVAC night schedule, costs PKR 25,000 and saves PKR 204,904 a month.
- Forecast error (MAPE) of 4.1% on the 7-day back-test.

## Innovation
Energy dashboards show data; WattWise gives decisions. It combines an LLM agent with deterministic engineering tools, so the conversation is natural but the numbers are exact and traceable. It speaks the facility manager's language (rupees, payback, which board, which night) instead of kWh charts, and it is built around how Pakistani buildings are actually metered and billed: Modbus sub-metering, time-of-use tariffs and power-factor penalties.

## Impact
For one hospital block, WattWise surfaces about PKR 4 million a year in savings and about 29 tonnes of CO2 avoided, with fixes that pay for themselves in the first month. Across a smart-city community of 100 buildings, or a chain of hospitals or schools, the same approach scales to hundreds of millions of rupees and lower peak demand on a strained national grid. The roadmap adds a live connection to the EMS, WhatsApp alerts, a portfolio view across buildings, and a closed loop in which the agent proposes BMS schedule changes for an engineer to approve.

## Assumptions
Tariff rates (PKR 58 peak and PKR 49 off-peak per kWh), the power-factor penalty rule and fix costs are illustrative defaults, editable in the app. Real deployments should use the building's latest bill and vendor quotations.
