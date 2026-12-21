import json
import types

import pandas as pd
import pytest

from core import agent


@pytest.fixture(scope="module")
def ctx(sample):
    from core.tariff import Tariff
    return agent.EnergyContext(sample, Tariff())


def fake_client(script):
    """A stand-in for the OpenAI client that replays a scripted conversation."""
    state = {"n": 0, "calls": []}

    def create(**kw):
        state["calls"].append(kw)
        step = script[min(state["n"], len(script) - 1)]
        state["n"] += 1
        tcs = None
        if step.get("tools") and "tools" in kw:
            tcs = []
            for i, (name, args) in enumerate(step["tools"]):
                d = {"id": f"c{state['n']}{i}", "type": "function", "function": {"name": name, "arguments": args}}
                tcs.append(types.SimpleNamespace(id=d["id"], function=types.SimpleNamespace(name=name, arguments=args),
                                                 model_dump=lambda d=d: d))
        msg = types.SimpleNamespace(content=step.get("content"), tool_calls=tcs)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
    return client, state


def use(monkeypatch, script):
    client, state = fake_client(script)
    monkeypatch.setattr(agent, "_client", lambda *a, **k: client)
    return state


def tool_results(state):
    return [json.loads(m["content"]) for m in state["calls"][-1]["messages"] if m["role"] == "tool"]


def test_agent_calls_tool_and_answers(monkeypatch, ctx):
    use(monkeypatch, [{"tools": [("find_waste", "{}")]}, {"content": "Fix HVAC first."}])
    ans, trace, mode = agent.ask(ctx, "q", [], "key", "Groq (free tier)")
    assert (ans, mode) == ("Fix HVAC first.", "llm") and trace[0]["tool"] == "find_waste"


def test_bad_arguments_go_back_to_the_model(monkeypatch, ctx):
    st = use(monkeypatch, [{"tools": [("get_consumption", "{days: 7")]}, {"content": "ok"}])
    ans, _, mode = agent.ask(ctx, "q", [], "key", "Groq (free tier)")
    assert mode == "llm" and "not valid JSON" in tool_results(st)[0]["error"]


def test_unknown_tool_goes_back_to_the_model(monkeypatch, ctx):
    st = use(monkeypatch, [{"tools": [("delete_everything", "{}")]}, {"content": "ok"}])
    _, _, mode = agent.ask(ctx, "q", [], "key", "Groq (free tier)")
    assert mode == "llm" and "Unknown tool" in tool_results(st)[0]["error"]


def test_repeated_calls_are_not_recomputed_and_loop_ends_with_answer(monkeypatch, ctx):
    st = use(monkeypatch, [{"tools": [("find_waste", "{}")]}] * 5 + [{"content": "Final answer."}])
    ans, trace, mode = agent.ask(ctx, "q", [], "key", "Groq (free tier)")
    assert ans == "Final answer." and len(trace) == 1
    assert "tools" not in st["calls"][-1]          # last round forces an answer


def test_empty_answer_falls_back_to_offline(monkeypatch, ctx):
    use(monkeypatch, [{"content": None}])
    ans, _, mode = agent.ask(ctx, "where is waste", [], "key", "Groq (free tier)")
    assert mode == "offline" and "PKR 330,449" in ans


def test_no_key_uses_offline(ctx):
    ans, _, mode = agent.ask(ctx, "forecast next week", [], None, "Groq (free tier)")
    assert mode == "offline" and "Next 7 days" in ans


def test_report_never_returns_none(monkeypatch, ctx):
    use(monkeypatch, [{"content": None}])
    assert agent.audit_report(ctx, "key", "Groq (free tier)").startswith("# Energy Audit Report")


@pytest.mark.parametrize("name,args,check", [
    ("forecast_demand", {"days": 30}, lambda r: r["days"] == 7),
    ("forecast_demand", {"days": 0}, lambda r: r["days"] == 1),
    ("get_consumption", {"days": -3}, lambda r: r["days"] == 1),
    ("get_consumption", {"days": "7", "group_by": "week"}, lambda r: r["group_by"] == "day"),
    ("get_consumption", {"meter": "nonexistent"}, lambda r: "error" in r),
    ("get_bill", {"start_date": "last month", "end_date": "now"}, lambda r: "error" in r),
    ("find_waste", {"unexpected": 1}, lambda r: "issues" in r),
])
def test_tools_handle_odd_arguments(ctx, name, args, check):
    assert check(agent.run_tool(ctx, name, args))


def test_short_data_forecast_tool_explains(sample):
    from core.tariff import Tariff
    short = sample[sample.timestamp > sample.timestamp.max() - pd.Timedelta(days=10)]
    c = agent.EnergyContext(short, Tariff())
    assert "21 days" in agent.run_tool(c, "forecast_demand", {})["error"]
    assert "can't forecast" in agent.ask_offline(c, "forecast next week")[0]
