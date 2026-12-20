"""WattWise: Agentic AI energy copilot for smart buildings.  Run:  streamlit run app.py"""
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.agent import PROVIDERS, EnergyContext, ask, audit_report
from core.data import generate_sample, load_csv, total_series
from core.tariff import Tariff, bill, cost_frame

st.set_page_config(page_title="WattWise · AI Energy Copilot", page_icon="⚡", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
div[data-testid="stMetricValue"] {font-size: 1.55rem;}
.ww-hero {background: linear-gradient(120deg,#0f3d2e,#14532d 55%,#166534); color:#ecfdf5; padding:18px 22px;
          border-radius:14px; margin-bottom:14px;}
.ww-hero h1 {margin:0; font-size:1.8rem; color:#fff;}
.ww-hero p {margin:4px 0 0 0; opacity:.9;}
.ww-card {border:1px solid rgba(128,128,128,.25); border-radius:12px; padding:14px 16px; margin-bottom:10px;}
.ww-tag {display:inline-block; padding:2px 8px; border-radius:999px; font-size:.75rem; background:#fef3c7; color:#92400e; margin-right:6px;}
</style>""", unsafe_allow_html=True)

GREEN, AMBER, RED, GREY = "#16a34a", "#f59e0b", "#dc2626", "#94a3b8"


def secret(name: str) -> str:
    try:
        return st.secrets.get(name, "") or os.getenv(name, "")
    except Exception:
        return os.getenv(name, "")


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### ⚡ WattWise")
    st.caption("Agentic AI energy copilot for smart buildings")

    st.markdown("**1 · Smart-meter data**")
    src = st.radio("Source", ["Sample: hospital block, Islamabad", "Upload CSV"], label_visibility="collapsed")
    uploaded = None
    if src == "Upload CSV":
        uploaded = st.file_uploader("CSV: timestamp, meter, kwh[, pf, temp_c]  (or wide: timestamp + one column per meter)", type="csv")

    st.markdown("**2 · Tariff (PKR/kWh)**")
    c1, c2 = st.columns(2)
    peak = c1.number_input("Peak", 1.0, 200.0, 58.0, 1.0)
    offpeak = c2.number_input("Off-peak", 1.0, 200.0, 49.0, 1.0)
    pf_thr = st.slider("Power-factor penalty below", 0.80, 0.95, 0.90, 0.01)
    st.caption("Assumptions: copy the rates from your latest bill.")

    st.markdown("**3 · AI model**")
    provider = st.selectbox("Provider", list(PROVIDERS))
    key_name = {"Groq (free tier)": "GROQ_API_KEY", "Google Gemini": "GEMINI_API_KEY", "OpenAI": "OPENAI_API_KEY"}[provider]
    default_key = secret(key_name)
    api_key = st.text_input("API key", value="", type="password",
                            placeholder="Using key from app secrets" if default_key else "Paste a key, or leave empty for offline mode")
    api_key = api_key or default_key
    model = st.text_input("Model", PROVIDERS[provider]["model"])
    st.caption("🟢 LLM agent active" if api_key else "🟡 Offline mode: rule-based agent (add a key for the full LLM copilot)")


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def sample_data():
    return generate_sample(days=120, end="2026-12-19")


@st.cache_data(show_spinner=False)
def csv_data(file_bytes: bytes):
    import io
    return load_csv(io.BytesIO(file_bytes))


if src == "Upload CSV" and uploaded is not None:
    try:
        df = csv_data(uploaded.getvalue())
    except Exception as e:
        st.error(f"Could not read the CSV: {e}")
        st.stop()
else:
    if src == "Upload CSV":
        st.info("Upload a CSV to analyse your own building. Showing the sample building meanwhile.")
    df = sample_data()

tariff = Tariff(peak_rate=peak, offpeak_rate=offpeak, pf_threshold=pf_thr)
ctx_key = (src, uploaded.name if uploaded else "", peak, offpeak, pf_thr)
if st.session_state.get("ctx_key") != ctx_key:
    st.session_state.ctx = EnergyContext(df=df, tariff=tariff)
    st.session_state.ctx_key = ctx_key
    st.session_state.pop("report", None)
ctx: EnergyContext = st.session_state.ctx

end = df.timestamp.max()
st.markdown(f"""<div class="ww-hero"><h1>⚡ WattWise: AI Energy Copilot</h1>
<p>{df.meter.nunique()} sub-meters · {df.timestamp.min():%d %b %Y} to {end:%d %b %Y} · forecasts demand, finds waste,
prices it in PKR and tells you what to fix first.</p></div>""", unsafe_allow_html=True)

with st.spinner("Analysing meters, training forecast model, scanning for waste…"):
    waste = ctx.waste
    fc = ctx.fc

b30 = bill(df, tariff, start=end - pd.Timedelta(days=30))
b_prev = bill(df, tariff, start=end - pd.Timedelta(days=60), end=end - pd.Timedelta(days=30))
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Energy, last 30 days", f"{b30['total_kwh']:,.0f} kWh",
          f"{(b30['total_kwh'] / max(b_prev['total_kwh'], 1) - 1) * 100:+.1f}% vs prior 30", delta_color="inverse")
k2.metric("Bill, last 30 days", f"PKR {b30['total_cost_pkr'] / 1e6:.2f} M")
k3.metric("Waste found", f"{len(waste['issues'])} issues")
k4.metric("Saving / month", f"PKR {waste['total_monthly_saving_pkr'] / 1000:,.0f}K")
k5.metric("Forecast accuracy", f"{100 - fc['mape']:.1f}%", f"MAPE {fc['mape']}%", delta_color="off")

tab_copilot, tab_overview, tab_waste, tab_fc, tab_report = st.tabs(
    ["🤖 Copilot", "📊 Overview", "🔎 Waste & Savings", "📈 Forecast", "📄 Audit Report"])

# ------------------------------------------------------------------ copilot
with tab_copilot:
    st.caption("Ask in plain English (or Roman Urdu). The agent picks tools, runs the analysis on your meter data and answers with evidence.")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    examples = ["Where are we wasting electricity and what should we fix first?",
                "What was our bill last month and which floor costs the most?",
                "Forecast next week's demand and cost",
                "Why is the water pumps' power factor low, and what does it cost us?"]
    cols = st.columns(len(examples))
    clicked = None
    for c, ex in zip(cols, examples):
        if c.button(ex, width="stretch"):
            clicked = ex
    for m in st.session_state.chat:
        with st.chat_message(m["role"], avatar="⚡" if m["role"] == "assistant" else None):
            st.markdown(m["content"])
            if m.get("trace"):
                st.caption("Agent steps: " + " → ".join(f"`{t['tool']}`" for t in m["trace"]))
    q = st.chat_input("e.g. How much did HVAC cost us at night last week?") or clicked
    if q:
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant", avatar="⚡"):
            with st.spinner("Thinking, calling tools…"):
                hist = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat]
                ans, trace, mode = ask(ctx, q, hist, api_key, provider, model)
            st.markdown(ans)
            if trace:
                st.caption("Agent steps: " + " → ".join(f"`{t['tool']}`" for t in trace))
        st.session_state.chat += [{"role": "user", "content": q},
                                  {"role": "assistant", "content": ans, "trace": trace}]

# ------------------------------------------------------------------ overview
with tab_overview:
    days = st.select_slider("Window", options=[7, 14, 30, 60, 90], value=14, format_func=lambda d: f"Last {d} days")
    d = df[df.timestamp > end - pd.Timedelta(days=days)]
    c1, c2 = st.columns([2, 1])
    area = d.groupby([pd.Grouper(key="timestamp", freq="h" if days <= 14 else "D"), "meter"]).kwh.sum().reset_index()
    fig = px.area(area, x="timestamp", y="kwh", color="meter", title="Consumption by sub-meter",
                  color_discrete_sequence=px.colors.qualitative.Safe)
    fig.update_layout(height=400, legend=dict(orientation="h", y=-0.2), margin=dict(l=10, r=10, t=50, b=10),
                      yaxis_title="kWh", xaxis_title=None)
    c1.plotly_chart(fig, width="stretch")
    pm = pd.DataFrame(b30["per_meter"])
    fig2 = px.bar(pm.sort_values("cost_pkr"), x="cost_pkr", y="meter", orientation="h", title="Bill by meter, last 30 days",
                  text=pm.sort_values("cost_pkr").cost_pkr.map(lambda v: f"{v / 1e6:.2f}M"))
    fig2.update_traces(marker_color=GREEN, textposition="outside", cliponaxis=False)
    fig2.update_layout(height=400, margin=dict(l=10, r=40, t=50, b=10), xaxis_title="PKR", yaxis_title=None)
    c2.plotly_chart(fig2, width="stretch")

    hm = d.assign(day=d.timestamp.dt.date, hour=d.timestamp.dt.hour).groupby(["day", "hour"]).kwh.sum().unstack()
    fig3 = px.imshow(hm.T, aspect="auto", color_continuous_scale="YlOrRd", title="Building load heatmap (kWh): hour × day",
                     labels=dict(x="Day", y="Hour", color="kWh"))
    fig3.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig3, width="stretch")
    st.dataframe(pm.rename(columns={"meter": "Meter", "kwh": "kWh", "cost_pkr": "Cost (PKR)", "avg_pf": "Avg PF",
                                    "pf_penalty_pkr": "PF penalty (PKR)"}), hide_index=True, width="stretch")

# ------------------------------------------------------------------ waste
with tab_waste:
    if not waste["issues"]:
        st.success("No significant waste found in the last 30 days.")
    labels = {"after_hours": "After-hours load", "weekend": "Weekend load", "spike": "Abnormal spike",
              "daytime": "Daytime excess", "low_pf": "Low power factor"}
    st.markdown(f"#### {len(waste['issues'])} issues · **PKR {waste['total_monthly_saving_pkr']:,}/month** recoverable "
                f"· PKR {waste['total_monthly_saving_pkr'] * 12 / 1e6:.1f} M/year")
    h = waste["hourly"]
    for i in waste["issues"]:
        with st.container(border=True):
            a, b_, c, d_ = st.columns([3, 1, 1, 1])
            a.markdown(f"**{i['id']} · {i['meter']}**  \n<span class='ww-tag'>{labels[i['type']]}</span>"
                       f"{i['days_affected']} days · last seen {i['last_seen'][:16]}", unsafe_allow_html=True)
            b_.metric("Saving / month", f"PKR {i['monthly_saving_pkr']:,}")
            c.metric("Fix cost", f"PKR {i['fix_cost_pkr']:,}")
            d_.metric("Payback", f"{i['payback_months']} mo")
            st.markdown(f"**Action:** {i['action']}")
            with st.expander("Evidence"):
                g = h[h.meter == i["meter"]].sort_values("timestamp")
                if i["type"] == "low_pf":
                    full = df[df.meter == i["meter"]].set_index("timestamp").pf.resample("D").mean().reset_index()
                    f = px.line(full, x="timestamp", y="pf", title="Daily average power factor")
                    f.add_hline(y=tariff.pf_threshold, line_dash="dash", line_color=RED, annotation_text="penalty threshold")
                else:
                    f = go.Figure()
                    f.add_trace(go.Scatter(x=g.timestamp, y=g.baseline, name="Normal baseline", line=dict(color=GREY)))
                    f.add_trace(go.Scatter(x=g.timestamp, y=g.kwh, name="Actual", line=dict(color=GREEN)))
                    fl = g[g.flag]
                    f.add_trace(go.Scatter(x=fl.timestamp, y=fl.kwh, mode="markers", name="Flagged",
                                           marker=dict(color=RED, size=6)))
                    f.update_layout(title="Actual vs baseline (last 30 days)")
                f.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h"))
                st.plotly_chart(f, width="stretch")

# ------------------------------------------------------------------ forecast
with tab_fc:
    hist = total_series(df).tail(24 * 14)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.timestamp, y=hist.kwh, name="Actual", line=dict(color=GREY)))
    v = fc["validation"]
    fig.add_trace(go.Scatter(x=v.timestamp, y=v.predicted, name=f"Back-test (MAPE {fc['mape']}%)",
                             line=dict(color=AMBER, dash="dot")))
    fig.add_trace(go.Scatter(x=fc["future"].timestamp, y=fc["future"].forecast_kwh, name="Forecast, next 7 days",
                             line=dict(color=GREEN, width=3)))
    fig.update_layout(title="Building demand: actual, back-test and 7-day forecast (hourly kWh)", height=430,
                      margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, width="stretch")
    fut = fc["future"].assign(meter="total", kwh=lambda x: x.forecast_kwh)
    cf = cost_frame(fut, tariff)
    daily = cf.groupby(cf.timestamp.dt.date).agg(kWh=("kwh", "sum"), Cost_PKR=("cost_pkr", "sum"),
                                                 Peak_kW=("kwh", "max")).round(0).reset_index()
    daily.columns = ["Day", "kWh", "Cost (PKR)", "Peak hour kW"]
    c1, c2 = st.columns([2, 1])
    c1.dataframe(daily, hide_index=True, width="stretch")
    imp = pd.DataFrame(fc["importance"], columns=["feature", "importance"])
    f2 = px.bar(imp, x="importance", y="feature", orientation="h", title="What drives demand (LightGBM)")
    f2.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10), yaxis=dict(autorange="reversed"))
    f2.update_traces(marker_color=GREEN)
    c2.plotly_chart(f2, width="stretch")

# ------------------------------------------------------------------ report
with tab_report:
    st.caption("One click: the AI writes a full energy-audit report from the analysis, ready to send to management.")
    if st.button("✍️ Generate audit report", type="primary"):
        with st.spinner("Writing report…"):
            st.session_state.report = audit_report(ctx, api_key, provider, model)
    if st.session_state.get("report"):
        st.download_button("⬇️ Download (.md)", st.session_state.report, file_name="wattwise_energy_audit.md")
        with st.container(border=True):
            st.markdown(st.session_state.report)

st.caption("WattWise · PakAngels GenAI & Agentic AI Hackathon, Cohort 12 · tariff and fix-cost figures are editable assumptions.")
