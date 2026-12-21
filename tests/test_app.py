from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def run_app():
    at = AppTest.from_file(APP, default_timeout=240).run()
    assert not at.exception
    return at


def test_app_loads_with_sample_numbers():
    at = run_app()
    top = [m.value for m in at.metric[:5]]          # the KPI row
    assert top[2:5] == ["4 issues", "PKR 330K", "95.9%"]


def test_every_control_works_offline():
    at = run_app()
    at.sidebar.number_input[0].set_value(70.0).run()
    at.select_slider[0].set_value(90).run()
    for i in range(4):
        at.button[i].click().run()
    assert len(at.chat_message) == 8 and not at.exception
    at.chat_input[0].set_value("   ").run()
    assert len(at.chat_message) == 8              # blank questions are ignored
    [b for b in at.button if "audit" in b.label.lower()][0].click().run()
    assert not at.exception and at.session_state.report.startswith("# Energy Audit Report")


def test_shared_key_is_rationed_and_model_locked(monkeypatch):
    from core import agent
    calls = []
    monkeypatch.setattr(agent, "ask_llm", lambda *a, **k: (calls.append(a[4]) or ("AI answer", [])))
    monkeypatch.setenv("GROQ_API_KEY", "owner-key")
    at = AppTest.from_file(APP, default_timeout=240)
    at.run()
    model_box = [t for t in at.sidebar.text_input if t.label == "Model"][0]
    assert model_box.disabled
    at.session_state.ai_limiter.limit = 2
    for _ in range(3):
        at.chat_input[0].set_value("where is waste").run()
    assert len(calls) == 2                          # third question fell back to offline mode
    assert "offline mode" in at.chat_message[-1].markdown[0].value or "PKR" in at.chat_message[-1].markdown[0].value
