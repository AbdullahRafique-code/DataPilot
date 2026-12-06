import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import agent


APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")
SAMPLE_CSV = b"group,score\na,10\na,20\nb,30\n"
ALT_CSV = b"team;val\nx;5\ny;15\n"


def _upload(at: AppTest, name: str, data: bytes):
    at.file_uploader[0].set_value((name, data, "text/csv"))


@pytest.fixture
def fake_local_agent(monkeypatch):
    calls = []

    def fake_run(df, question, provider="ollama", model=None, history=None, **kwargs):
        calls.append((len(df), question, provider, model, list(history or []), kwargs.get("cloud_consent")))
        if "draw a bar chart" in question.lower():
            from tools import execute_tool
            res = execute_tool(df, "create_chart", {"kind": "bar", "x": df.columns[0]})
            return {
                "answer": "Here is the bar chart.",
                "status": "answered",
                "trace": [{"tool": "create_chart", "arguments": {"kind": "bar", "x": df.columns[0]},
                           "result": res, "error": None, "latency_ms": 2}],
                "latency_ms": 10,
                "provider": provider,
                "model": model or "gemma4:e4b",
            }
        return {
            "answer": f"Dataset has {len(df)} rows.",
            "status": "answered",
            "trace": [{"tool": "profile_dataset", "arguments": {},
                       "result": {"operation": "profile_dataset", "data": {"rows": len(df)}, "warnings": []},
                       "error": None, "latency_ms": 1}],
            "latency_ms": 12,
            "provider": provider,
            "model": model or "gemma4:e4b",
        }

    monkeypatch.setattr(agent, "list_ollama_models", lambda: ["gemma4:e4b"])
    monkeypatch.setattr(agent, "run_agent", fake_run)
    import app as app_module
    monkeypatch.setattr(app_module, "list_ollama_models", lambda: ["gemma4:e4b"])
    monkeypatch.setattr(app_module, "run_agent", fake_run)
    return calls


def test_app_upload_preview_auto_analysis_chat_and_clear(fake_local_agent):
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception
    assert at.title[0].value == "DataPilot"
    assert at.selectbox(key="provider_choice").value == "Ollama (local)"

    _upload(at, "sample.csv", SAMPLE_CSV)
    at.run()
    assert not at.exception
    assert at.session_state["dataset"]["name"] == "sample.csv"
    assert {m.label: m.value for m in at.metric} == {
        "Rows": "3", "Columns": "2", "Missing values": "0", "Duplicate rows": "0",
    }

    at.button(key="run_auto").click().run()
    assert not at.exception
    assert at.session_state["auto_result"]["answer"] == "Dataset has 3 rows."

    at.chat_input(key="chat_question").set_value("Draw a bar chart of group").run()
    assert not at.exception
    assert len(at.session_state["conversation"]) == 1
    assert at.session_state["conversation"][0]["answer"] == "Here is the bar chart."

    at.button(key="clear_conversation").click().run()
    assert at.session_state["conversation"] == []

    at.button(key="clear_dataset").click().run()
    assert at.session_state["dataset"] is None


def test_app_resets_cloud_consent_on_dataset_and_provider_changes(fake_local_agent):
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    _upload(at, "sample.csv", SAMPLE_CSV)
    at.run()

    at.chat_input(key="chat_question").set_value("Local question").run()
    at.selectbox(key="provider_choice").set_value("DeepSeek (cloud)").run()
    assert at.checkbox(key="cloud_consent").value is False
    assert at.button(key="run_auto").proto.disabled
    assert at.chat_input(key="chat_question").proto.disabled

    at.checkbox(key="cloud_consent").set_value(True).run()
    assert not at.chat_input(key="chat_question").proto.disabled
    at.chat_input(key="chat_question").set_value("Cloud question").run()
    assert fake_local_agent[-1][2] == "deepseek"
    assert fake_local_agent[-1][4] == []  # Local history must not be sent to DeepSeek.
    assert fake_local_agent[-1][5] is True

    # Switching model resets consent.
    at.selectbox(key="deepseek_model").set_value("deepseek-v4-pro").run()
    assert at.checkbox(key="cloud_consent").value is False

    # Re-consenting and uploading a new dataset resets consent.
    at.checkbox(key="cloud_consent").set_value(True).run()
    _upload(at, "sample2.csv", b"col\n1\n2\n")
    at.run()
    assert at.checkbox(key="cloud_consent").value is False


def test_app_supports_semicolon_delimiter(fake_local_agent):
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.selectbox(key="csv_delimiter").set_value(";").run()
    _upload(at, "semi.csv", ALT_CSV)
    at.run()
    assert not at.exception
    assert list(at.session_state["dataset"]["df"].columns) == ["team", "val"]
    assert len(at.session_state["dataset"]["df"]) == 2


def test_app_displays_debug_raw_response_on_error_and_student_chart(monkeypatch):
    import app as app_module

    student_csv = (Path(__file__).resolve().parents[1] / "data" / "student-mat.csv").read_bytes()

    def fake_run(df, question, provider="ollama", model=None, history=None, **kwargs):
        if "reject" in question.lower():
            return {
                "answer": "The model did not run an analytical tool to support this answer.",
                "status": "error",
                "trace": [],
                "raw_response": "Unverified guess: mean G3 is 10.4",
                "latency_ms": 5,
                "provider": provider,
                "model": model or "gemma4:e4b",
            }
        from tools import execute_tool
        chart_res = execute_tool(df, "create_chart", {"kind": "bar", "x": "studytime", "y": "G3"})
        return {
            "answer": "Generated a bar chart of average G3 by studytime.",
            "status": "answered",
            "trace": [{
                "tool": "create_chart",
                "arguments": {"kind": "bar", "x": "studytime", "y": "G3"},
                "result": chart_res,
                "error": None,
                "latency_ms": 4,
            }],
            "raw_response": "Generated a bar chart of average G3 by studytime.",
            "latency_ms": 15,
            "provider": provider,
            "model": model or "gemma4:e4b",
        }

    monkeypatch.setattr(agent, "list_ollama_models", lambda: ["gemma4:e4b"])
    monkeypatch.setattr(agent, "run_agent", fake_run)
    monkeypatch.setattr(app_module, "list_ollama_models", lambda: ["gemma4:e4b"])
    monkeypatch.setattr(app_module, "run_agent", fake_run)

    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.selectbox(key="csv_delimiter").set_value(";").run()
    _upload(at, "student-mat.csv", student_csv)
    at.run()
    assert not at.exception
    assert len(at.session_state["dataset"]["df"]) == 395

    at.chat_input(key="chat_question").set_value("Trigger reject").run()
    assert not at.exception
    assert any(exp.label == "Raw model response (debug)" for exp in at.expander)
    assert any("Unverified guess: mean G3 is 10.4" in t.value for t in at.text)

    at.chat_input(key="chat_question").set_value("Bar chart of G3 by studytime").run()
    assert not at.exception
    assert len(at.get("plotly_chart")) == 1
    assert any(exp.label.startswith("Tool execution details") for exp in at.expander)

