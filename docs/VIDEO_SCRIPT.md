# WattWise: presentation video script (4 min 40 s)

Record on Zoom: share your screen, turn on your camera, click **Record**. Keep the slides open in one tab and the live app in another.
Language can be Urdu or English; the lines below can be spoken in either.
Six people at most. With 4 members, use the speaker split below; with 5 or 6, the extra members each take one demo tab.

| Time | Speaker | On screen | What to say |
|---|---|---|---|
| 0:00–0:25 | **Member 1 (Lead)** | Slide 1, cover | "Assalam o Alaikum. We are team WattWise, from the PakAngels GenAI and Agentic AI Cohort 12. I'm Muhammad Saad Hassan, team lead, with [names]. WattWise is an AI energy copilot for smart buildings. It reads smart-meter data, finds where electricity is wasted, prices it in rupees and tells the facility manager what to fix first." |
| 0:25–1:00 | **Member 1** | Slide 2, problem | "Commercial buildings in Pakistan pay very high tariffs. Many already have smart meters and a BMS, but nobody has time to read the data. In our sample hospital block, three everyday faults went unnoticed: chillers running all night, lights on all Sunday, and a failed capacitor bank causing a power-factor penalty. That is about 330 thousand rupees lost every month." |
| 1:00–1:25 | **Member 2** | Slide 3, solution | "With WattWise you simply ask a question in plain English or Roman Urdu. An AI agent decides which analysis to run, runs it on the building's own data, and answers with the evidence, the fix, its cost and its payback. The model never invents numbers: every figure comes from a tool." |
| 1:25–1:55 | **Member 2** | Slide 4, architecture | "Data comes from smart meters over Modbus through an IoT gateway into a CSV or EMS database. Four tools do the maths: a bill engine with time-of-use tariffs, a waste detector, a LightGBM forecaster and consumption queries. A Llama 3.3 agent on Groq calls them with function calling, and if there's no API key a rule-based agent keeps the demo working." |
| 1:55–2:40 | **Member 3** | **Live app, Copilot tab** | Click *"Where are we wasting electricity and what should we fix first?"* "Here's the live app. The agent called the find-waste tool and found four issues worth 330 thousand rupees a month. The top one: HVAC was left running overnight for nine nights. Re-enabling the night schedule costs 25 thousand rupees and pays back in days. You can see the agent's tool steps right here." Then type: *"What was our bill last month and which floor costs the most?"* and read the answer. |
| 2:40–3:10 | **Member 3** | Live app, **Waste & Savings** tab | Open W01's *Evidence*. "Each issue has evidence: grey is the normal baseline for that hour, green is actual, red dots are flagged hours. You can see the HVAC jump every night." Open W02. "And here the pumps' power factor drops below the 0.90 penalty line." |
| 3:10–3:35 | **Member 4** | Live app, **Forecast** tab | "WattWise also forecasts next week's demand hour by hour with LightGBM. On a back-test it had about 4 percent error. Temperature is the biggest driver. The forecast is priced in rupees, so managers can move pumping and pre-cooling out of peak hours." |
| 3:35–3:55 | **Member 4** | Live app, **Audit Report** tab | Click *Generate audit report*. "One click and the AI writes a full energy-audit report: summary, bill by meter, findings, an action plan with payback. Ready to send to management." |
| 3:55–4:20 | **Member 1** | Slides 10–11, impact and roadmap | "For one hospital block that is about 4 million rupees a year, with fixes paying back in under a month, and about 29 tonnes of CO2 avoided. Next, we'll connect WattWise live to the EMS and send WhatsApp alerts, then scale to whole smart-city communities." |
| 4:20–4:40 | **Everyone** | Slide 12, team | Each member says their name and one line on what they did, e.g. "I'm [name], I built the forecasting model." Lead closes: "Thank you to PakAngels, iCodeGuru and ASPIRE Pakistan. The app, code and PRD links are in our submission." |

## Before you record
- Open the live app once a few minutes early (free hosting sleeps; the first load takes ~30 s).
- Click through every tab once so the answers are fast on camera.
- If you have a Groq key in the app's secrets, the Copilot shows "LLM agent active" and answers in its own words; without it, offline mode gives the same numbers.
- Zoom: *Settings → Recording → Record a separate audio file* is not needed; one cloud or local recording is fine. Upload the MP4 to Google Drive and set it to **Anyone with the link can view**.
