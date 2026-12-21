"""WattWise Copilot: a tool-calling LLM agent over the building's energy data.

Works with any OpenAI-compatible endpoint (Groq, Google Gemini, OpenAI).
Without an API key it falls back to an offline rule-based planner so the demo never breaks.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

import pandas as pd

from .anomalies import detect
from .data import total_series
from .forecast import forecast
from .tariff import Tariff, bill, cost_frame

log = logging.getLogger("wattwise.agent")

PROVIDERS = {
    "Groq (free tier)": {"base_url": "https://api.groq.com/openai/v1", "model": "openai/gpt-oss-120b"},
    "Google Gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "model": "gemini-2.5-flash"},
    "OpenAI": {"base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini"},
}

SYSTEM_PROMPT = """You are WattWise, an energy-management copilot for a smart building in Pakistan.
You help facility managers and engineers understand electricity use, cut waste and lower the bill.
Rules:
- ALWAYS call tools to get numbers. Never invent figures, percentages or savings that no tool returned.
- If you suggest an idea the tools did not price (e.g. load shifting), say it needs a study; do not attach a PKR figure.
- Money is in PKR (write e.g. PKR 204,904). Energy in kWh.
- Be concise and practical: lead with the answer, then 2-4 bullet points of evidence and a clear action.
- When recommending fixes, give the monthly saving, the one-off cost and the payback from the tools.
- Tariff rates and fix costs are configurable assumptions; say so if the user asks how exact they are.
- Today is the last timestamp in the data."""


@dataclass
class EnergyContext:
    df: pd.DataFrame
    tariff: Tariff
    _cache: dict = field(default_factory=dict)

    @property
    def waste(self):
        if "waste" not in self._cache:
            self._cache["waste"] = detect(self.df, self.tariff)
        return self._cache["waste"]

    @property
    def fc(self):
        """Forecast result, or None when the data is too short (see fc_error)."""
        if "fc" not in self._cache:
            try:
                self._cache["fc"] = forecast(total_series(self.df))
                self._cache["fc_error"] = None
            except ValueError as e:
                self._cache["fc"], self._cache["fc_error"] = None, str(e)
        return self._cache["fc"]

    @property
    def fc_error(self):
        _ = self.fc
        return self._cache.get("fc_error")


# ---------------------------------------------------------------- tools
def tool_overview(ctx: EnergyContext) -> dict:
    df = ctx.df
    end = df.timestamp.max()
    b = bill(df, ctx.tariff, start=end - pd.Timedelta(days=30))
    return {"data_from": str(df.timestamp.min()), "data_to": str(end), "meters": sorted(df.meter.unique().tolist()),
            "last_30_days": {k: v for k, v in b.items() if k != "per_meter"},
            "last_30_days_by_meter": b["per_meter"]}


def tool_bill(ctx: EnergyContext, start_date: str, end_date: str) -> dict:
    return bill(ctx.df, ctx.tariff, start=start_date, end=end_date)


def tool_consumption(ctx: EnergyContext, days: int = 7, meter: str | None = None, group_by: str = "day") -> dict:
    df = ctx.df
    days = max(1, min(int(days), 365))
    if group_by not in ("day", "meter", "hour_of_day"):
        group_by = "day"
    d = df[df.timestamp > df.timestamp.max() - pd.Timedelta(days=days)]
    if meter:
        match = [m for m in d.meter.unique() if meter.lower() in m.lower()]
        if not match:
            return {"error": f"Unknown meter '{meter}'. Meters: {sorted(df.meter.unique())}"}
        d = d[d.meter.isin(match)]
    d = cost_frame(d, ctx.tariff)
    if group_by == "meter":
        g = d.groupby("meter").agg(kwh=("kwh", "sum"), cost_pkr=("cost_pkr", "sum"))
    elif group_by == "hour_of_day":
        g = d.groupby(d.timestamp.dt.hour).agg(avg_kwh=("kwh", "sum")) / days
    else:
        g = d.groupby(d.timestamp.dt.date).agg(kwh=("kwh", "sum"), cost_pkr=("cost_pkr", "sum"))
    g = g.round(1)
    g.index = g.index.astype(str)
    return {"days": days, "meter": meter or "all", "group_by": group_by,
            "total_kwh": round(float(d.kwh.sum()), 1), "total_cost_pkr": round(float(d.cost_pkr.sum())),
            "rows": g.reset_index().to_dict(orient="records")}


def tool_waste(ctx: EnergyContext) -> dict:
    w = ctx.waste
    return {"analysis_window_days": 30, "total_monthly_saving_pkr": w["total_monthly_saving_pkr"], "issues": w["issues"]}


def tool_forecast(ctx: EnergyContext, days: int = 7) -> dict:
    f = ctx.fc
    if f is None:
        return {"error": ctx.fc_error or "Forecast unavailable for this data."}
    days = max(1, min(int(days), 7))
    fut = f["future"].head(days * 24).copy()
    fut["meter"] = "total"
    fut["kwh"] = fut["forecast_kwh"]
    c = cost_frame(fut, ctx.tariff)
    daily = c.groupby(c.timestamp.dt.date).agg(kwh=("kwh", "sum"), cost_pkr=("cost_pkr", "sum")).round(0)
    daily.index = daily.index.astype(str)
    peak_row = fut.loc[fut.forecast_kwh.idxmax()]
    return {"model": "LightGBM, recursive, lag + calendar + temperature features",
            "validation_mape_percent": f["mape"], "days": days,
            "total_kwh": round(float(fut.kwh.sum())), "total_cost_pkr": round(float(c.cost_pkr.sum())),
            "peak_hour": str(peak_row.timestamp), "peak_kw": round(float(peak_row.forecast_kwh), 1),
            "daily": daily.reset_index().to_dict(orient="records")}


TOOLS = {
    "get_building_overview": (tool_overview, "Meters, data range and the last-30-day bill summary per meter.", {}),
    "get_bill": (tool_bill, "Electricity bill (PKR) for a date range, with peak/off-peak split, power-factor penalty and CO2.",
                 {"start_date": {"type": "string", "description": "YYYY-MM-DD"},
                  "end_date": {"type": "string", "description": "YYYY-MM-DD (exclusive)"}}),
    "get_consumption": (tool_consumption, "kWh and cost for the last N days, for all meters or one meter, grouped by day, meter or hour_of_day.",
                        {"days": {"type": "integer"}, "meter": {"type": "string", "description": "part of a meter name, optional"},
                         "group_by": {"type": "string", "enum": ["day", "meter", "hour_of_day"]}}),
    "find_waste": (tool_waste, "Detect energy waste and anomalies (after-hours loads, weekend loads, spikes, low power factor) with costed fixes and payback.", {}),
    "forecast_demand": (tool_forecast, "Forecast building electricity demand and cost for the next N days (max 7).",
                        {"days": {"type": "integer", "description": "1-7"}}),
}


def tool_schemas() -> list:
    out = []
    for name, (_, desc, props) in TOOLS.items():
        required = [k for k in props if k in ("start_date", "end_date")]
        out.append({"type": "function", "function": {
            "name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}})
    return out


def run_tool(ctx: EnergyContext, name: str, args) -> dict:
    """Run one tool. Every failure comes back as {"error": ...} so the model can correct itself."""
    if name not in TOOLS:
        return {"error": f"Unknown tool '{name}'. Available: {', '.join(TOOLS)}"}
    fn, _, props = TOOLS[name]
    if not isinstance(args, dict):
        return {"error": "Tool arguments must be a JSON object."}
    args = {k: v for k, v in args.items() if k in props}      # ignore arguments the tool doesn't take
    try:
        return fn(ctx, **args)
    except Exception as e:
        log.warning("tool %s failed: %s", name, e)
        return {"error": str(e)}


# ---------------------------------------------------------------- LLM agent
def _client(api_key: str, provider: str):
    from openai import OpenAI
    return OpenAI(api_key=api_key, base_url=PROVIDERS[provider]["base_url"], timeout=60, max_retries=1)


def ask_llm(ctx: EnergyContext, question: str, history: list, api_key: str, provider: str,
            model: str | None = None, max_steps: int = 5) -> tuple[str, list]:
    client = _client(api_key, provider)
    model = model or PROVIDERS[provider]["model"]
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history[-8:] + [{"role": "user", "content": question}]
    trace, seen = [], {}
    for step in range(max_steps + 1):
        final = step == max_steps          # last round: no more tools, the model must answer
        resp = client.chat.completions.create(
            model=model, messages=messages, temperature=0.2,
            **({} if final else {"tools": tool_schemas(), "tool_choice": "auto"}))
        msg = resp.choices[0].message
        if final or not msg.tool_calls:
            answer = (msg.content or "").strip()
            if not answer:
                raise RuntimeError("empty answer from model")
            return answer, trace
        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [tc.model_dump() for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            name, raw = tc.function.name, tc.function.arguments or "{}"
            try:
                args = json.loads(raw)
            except json.JSONDecodeError:
                args, result = None, {"error": f"Arguments were not valid JSON: {raw[:200]}"}
            if args is not None:
                key = (name, json.dumps(args, sort_keys=True))
                if key in seen:                      # same call twice: reuse, don't recompute
                    result = seen[key]
                else:
                    result = seen[key] = run_tool(ctx, name, args)
                    trace.append({"tool": name, "args": args})
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(result, default=str)[:12000]})
    raise RuntimeError("agent loop ended without an answer")


# ---------------------------------------------------------------- offline fallback
def _pkr(x) -> str:
    return f"PKR {x:,.0f}"


def ask_offline(ctx: EnergyContext, question: str) -> tuple[str, list]:
    q = question.lower()
    trace = []
    if any(k in q for k in ("forecast", "next week", "predict", "tomorrow", "coming")):
        r = tool_forecast(ctx, 7); trace.append({"tool": "forecast_demand", "args": {"days": 7}})
        if "error" in r:
            return f"I can't forecast this data yet: {r['error']}", trace
        return (f"**Next 7 days:** about **{r['total_kwh']:,} kWh**, costing roughly **{_pkr(r['total_cost_pkr'])}**.\n\n"
                f"- Highest demand expected at {r['peak_hour']} (~{r['peak_kw']} kW)\n"
                f"- Model: {r['model']}; validation error (MAPE) {r['validation_mape_percent']}%\n"
                f"- Action: shift flexible loads (pumping, laundry, chiller pre-cooling) out of the peak-tariff window."), trace
    if any(k in q for k in ("bill", "cost", "spend", "how much")) and not any(k in q for k in ("waste", "save", "saving")):
        r = tool_overview(ctx); trace.append({"tool": "get_building_overview", "args": {}})
        b = r["last_30_days"]; top = r["last_30_days_by_meter"][0]
        return (f"**Last 30 days:** {b['total_kwh']:,} kWh, total **{_pkr(b['total_cost_pkr'])}** "
                f"(energy {_pkr(b['energy_cost_pkr'])} + power-factor penalty {_pkr(b['pf_penalty_pkr'])}).\n\n"
                f"- Biggest consumer: **{top['meter']}** at {_pkr(top['cost_pkr'])}\n"
                f"- Peak-hour energy: {b['peak_kwh']:,} kWh; off-peak: {b['offpeak_kwh']:,} kWh\n"
                f"- Carbon: {b['co2_tonnes']} t CO2"), trace
    r = tool_waste(ctx); trace.append({"tool": "find_waste", "args": {}})
    if not r["issues"]:
        return "No significant waste found in the last 30 days.", trace
    lines = [f"I found **{len(r['issues'])} issues** worth about **{_pkr(r['total_monthly_saving_pkr'])} per month**:\n"]
    for i in r["issues"]:
        lines.append(f"- **{i['meter']}** ({i['type'].replace('_', ' ')}, {i['days_affected']} days): "
                     f"saves {_pkr(i['monthly_saving_pkr'])}/month. Fix: {i['action']} "
                     f"(~{_pkr(i['fix_cost_pkr'])}, payback {i['payback_months']} months)")
    return "\n".join(lines), trace


def ask(ctx: EnergyContext, question: str, history: list, api_key: str | None, provider: str,
        model: str | None = None) -> tuple[str, list, str]:
    """Returns (answer, tool trace, mode)."""
    if api_key:
        try:
            ans, trace = ask_llm(ctx, question, history, api_key, provider, model)
            return ans, trace, "llm"
        except Exception as e:
            log.warning("LLM call failed (%s): %s", provider, e)
            ans, trace = ask_offline(ctx, question)
            return ans + f"\n\n_(AI model unavailable: {type(e).__name__}; answered in offline mode.)_", trace, "offline"
    ans, trace = ask_offline(ctx, question)
    return ans, trace, "offline"


# ---------------------------------------------------------------- audit report
REPORT_PROMPT = """Write a professional ENERGY AUDIT REPORT in Markdown for the building's facility manager,
using ONLY the JSON data below. Sections: 1. Executive Summary (3 sentences, headline saving in PKR/month),
2. Consumption & Bill (last 30 days, per-meter table), 3. Findings (one sub-section per issue: evidence, cost, root cause hypothesis),
4. Action Plan (table: priority, action, one-off cost PKR, monthly saving PKR, payback months),
5. Next 7-Day Outlook, 6. Assumptions. Be specific and concise. Money in PKR.

DATA:
"""


def audit_data(ctx: EnergyContext) -> dict:
    return {"overview": tool_overview(ctx), "waste": tool_waste(ctx), "forecast": tool_forecast(ctx, 7),
            "tariff_assumptions": ctx.tariff.__dict__}


def audit_report(ctx: EnergyContext, api_key: str | None, provider: str, model: str | None = None) -> str:
    data = audit_data(ctx)
    if api_key:
        try:
            r = _client(api_key, provider).chat.completions.create(
                model=model or PROVIDERS[provider]["model"], temperature=0.3, messages=[
                    {"role": "system", "content": "You are a certified energy auditor in Pakistan."},
                    {"role": "user", "content": REPORT_PROMPT + json.dumps(data, default=str)}])
            text = (r.choices[0].message.content or "").strip()
            if text:
                return text
        except Exception as e:
            log.warning("LLM report failed: %s", e)
    return _template_report(data)


def _template_report(d: dict) -> str:
    o, w, f = d["overview"], d["waste"], d["forecast"]
    b = o["last_30_days"]
    md = [f"# Energy Audit Report",
          f"_Data: {o['data_from'][:10]} to {o['data_to'][:10]} · generated by WattWise (offline mode)_\n",
          "## 1. Executive summary",
          f"The building used **{b['total_kwh']:,} kWh** in the last 30 days at a cost of **{_pkr(b['total_cost_pkr'])}**. "
          f"WattWise found **{len(w['issues'])} waste issues**; fixing them saves about "
          f"**{_pkr(w['total_monthly_saving_pkr'])} per month** ({_pkr(w['total_monthly_saving_pkr'] * 12)} per year).\n",
          "## 2. Consumption and bill (last 30 days)",
          "| Meter | kWh | Cost (PKR) | Avg PF |", "|---|---:|---:|---:|"]
    for m in o["last_30_days_by_meter"]:
        md.append(f"| {m['meter']} | {m['kwh']:,} | {m['cost_pkr']:,} | {m['avg_pf'] if m['avg_pf'] is not None else '-'} |")
    md += ["", "## 3. Findings"]
    for i in w["issues"]:
        md.append(f"### {i['id']} · {i['meter']}: {i['type'].replace('_', ' ')}")
        if i["type"] == "low_pf":
            md.append(f"Power factor fell from {i.get('avg_pf_before')} to {i.get('avg_pf_recent')} in the last 14 days, triggering a penalty.")
        else:
            md.append(f"{i['excess_kwh']:,} kWh above the normal baseline across {i['days_affected']} days "
                      f"({i['first_seen'][:10]} to {i['last_seen'][:10]}), costing {_pkr(i['excess_cost_pkr'])}.")
    md += ["", "## 4. Action plan", "| Priority | Action | One-off cost | Monthly saving | Payback (months) |",
           "|---|---|---:|---:|---:|"]
    for n, i in enumerate(w["issues"], 1):
        md.append(f"| {n} | {i['action']} | {_pkr(i['fix_cost_pkr'])} | {_pkr(i['monthly_saving_pkr'])} | {i['payback_months']} |")
    md += ["", "## 5. Next 7 days",
           (f"Forecast: **{f['total_kwh']:,} kWh**, about **{_pkr(f['total_cost_pkr'])}**; peak around {f['peak_hour']} "
            f"(~{f['peak_kw']} kW). Model validation MAPE: {f['validation_mape_percent']}%."
            if "error" not in f else f"Not available: {f['error']}"),
           "", "## 6. Assumptions",
           "Tariff rates, power-factor penalty and fix costs are editable assumptions in the app sidebar; "
           "replace them with figures from the building's latest bill and vendor quotations."]
    return "\n".join(md)
