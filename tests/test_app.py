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


def _patch_app_deps(monkeypatch, *, run_fn, init_fn=None, overview_fn=None, models_fn=None):
    import app as app_module

    init_stub = init_fn or (
        lambda model: {"ready": True, "model": model, "disable_thinking": True, "error": None}
    )
    overview_stub = overview_fn or (
        lambda df, profile, dataset_name="uploaded.csv", provider="ollama", model=None, **kwargs: {
            "answer": f"Initial overview for {dataset_name} ({len(df)} rows).",
            "status": "overview",
            "trace": [],
            "raw_response": f"Initial overview for {dataset_name} ({len(df)} rows).",
            "latency_ms": 8,
            "provider": provider,
            "model": model or "gemma4:e4b",
        }
    )
    tags_stub = models_fn or (lambda: ["gemma4:e4b"])

    for target in (agent, app_module):
        monkeypatch.setattr(target, "list_ollama_models", tags_stub)
        monkeypatch.setattr(target, "initialize_local_model", init_stub)
        monkeypatch.setattr(target, "generate_dataset_overview", overview_stub)
        monkeypatch.setattr(target, "run_agent", run_fn)


class _CallList(list):
    def __init__(self):
        super().__init__()
        self.init_calls = []
        self.overview_calls = []


@pytest.fixture
def fake_local_agent(monkeypatch):
    calls = _CallList()

    def fake_init(model):
        calls.init_calls.append(model)
        return {"ready": True, "model": model, "disable_thinking": True, "error": None}

    def fake_overview(df, profile, dataset_name="uploaded.csv", provider="ollama", model=None, **kwargs):
        calls.overview_calls.append((dataset_name, len(df), provider, model, kwargs.get("cloud_consent")))
        return {
            "answer": f"Initial overview for {dataset_name} ({len(df)} rows).",
            "status": "overview",
            "trace": [],
            "raw_response": f"Initial overview for {dataset_name} ({len(df)} rows).",
            "latency_ms": 8,
            "provider": provider,
            "model": model or "gemma4:e4b",
        }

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

    _patch_app_deps(monkeypatch, run_fn=fake_run, init_fn=fake_init, overview_fn=fake_overview)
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
    student_csv = (Path(__file__).resolve().parents[1] / "data" / "student-mat.csv").read_bytes()

    def fake_run(df, question, provider="ollama", model=None, history=None, **kwargs):
        if "reject" in question.lower():
            return {
                "answer": "Unverified guess: mean G3 is 10.4",
                "status": "unverified",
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

    _patch_app_deps(monkeypatch, run_fn=fake_run)

    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.selectbox(key="csv_delimiter").set_value(";").run()
    _upload(at, "student-mat.csv", student_csv)
    at.run()
    assert not at.exception
    assert len(at.session_state["dataset"]["df"]) == 395

    at.chat_input(key="chat_question").set_value("Trigger reject").run()
    assert not at.exception
    assert any(":orange-badge[Unsupported]" in m.value for m in at.markdown)
    assert any("Unverified guess: mean G3 is 10.4" in m.value for m in at.markdown)
    assert any(exp.label == "Raw model response (debug)" for exp in at.expander)
    assert any("Unverified guess: mean G3 is 10.4" in t.value for t in at.text)

    at.chat_input(key="chat_question").set_value("Bar chart of G3 by studytime").run()
    assert not at.exception
    assert len(at.get("plotly_chart")) == 1
    assert any(exp.label.startswith("Tool execution details") for exp in at.expander)


def test_app_displays_unsupported_tag_and_preserves_model_response(monkeypatch):
    def fake_run(df, question, provider="ollama", model=None, history=None, **kwargs):
        return {
            "answer": "This dataset does not contain a revenue column.",
            "status": "unsupported",
            "trace": [{"tool": "profile_dataset", "arguments": {}, "result": None, "error": "Missing column", "latency_ms": 3}],
            "raw_response": "UNSUPPORTED: This dataset does not contain a revenue column.",
            "latency_ms": 9,
            "provider": provider,
            "model": model or "gemma4:e4b",
        }

    _patch_app_deps(monkeypatch, run_fn=fake_run)

    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    _upload(at, "sample.csv", SAMPLE_CSV)
    at.run()
    at.chat_input(key="chat_question").set_value("What is the total revenue?").run()
    assert not at.exception

    markdowns = [m.value for m in at.markdown]
    badge_idx = next(i for i, val in enumerate(markdowns) if ":orange-badge[Unsupported]" in val)
    answer_idx = next(i for i, val in enumerate(markdowns) if "does not contain a revenue column" in val)
    assert badge_idx < answer_idx
    assert any(exp.label == "Raw model response (debug)" for exp in at.expander)
    assert any(exp.label == "Tool execution details (1)" for exp in at.expander)


def test_app_initializes_local_model_once_and_handles_failure_without_cloud_calls(fake_local_agent, monkeypatch):
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert fake_local_agent.init_calls == ["gemma4:e4b"]
    assert any("Active model: gemma4:e4b" in s.value for s in at.subheader)
    assert any("Model ready:" in s.value for s in at.success)

    # Unrelated reruns and uploads do not re-initialize the already loaded model.
    _upload(at, "sample.csv", SAMPLE_CSV)
    at.run()
    assert fake_local_agent.init_calls == ["gemma4:e4b"]

    # Switching to DeepSeek never sends automatic cloud calls without consent.
    at.selectbox(key="provider_choice").set_value("DeepSeek (cloud)").run()
    assert not at.exception
    assert len(fake_local_agent.overview_calls) == 1  # only the initial local upload overview ran
    assert any("waiting for explicit consent" in info.value for info in at.info)

    # Failed local initialization shows unavailable error and never claims readiness.
    failed_overviews = []
    _patch_app_deps(
        monkeypatch,
        run_fn=lambda *a, **kw: {"answer": "ok", "status": "answered", "trace": [], "latency_ms": 1, "provider": "ollama", "model": "gemma4:e4b"},
        init_fn=lambda model: {"ready": False, "model": model, "disable_thinking": False, "error": "Ollama server offline"},
        overview_fn=lambda *a, **kw: failed_overviews.append(a) or {},
    )
    at_fail = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert any("Model unavailable" in e.value and "Ollama server offline" in e.value for e in at_fail.error)
    assert not any("Model ready:" in s.value for s in at_fail.success)
    _upload(at_fail, "sample.csv", SAMPLE_CSV)
    at_fail.run()
    assert failed_overviews == []
    assert at_fail.button(key="run_auto").proto.disabled


def test_app_analyze_on_upload_enabled_runs_once_and_preserves_auto_analysis(fake_local_agent):
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert at.toggle(key="analyze_on_upload").value is True

    _upload(at, "sample.csv", SAMPLE_CSV)
    at.run()
    assert not at.exception
    assert len(fake_local_agent.overview_calls) == 1
    assert any(s.value == "Initial AI overview" for s in at.subheader)
    assert any("Initial overview for sample.csv (3 rows)." in m.value for m in at.markdown)

    # Chatting or running deep Automatic Analysis does not regenerate the initial overview.
    at.chat_input(key="chat_question").set_value("How many rows?").run()
    at.button(key="run_auto").click().run()
    assert len(fake_local_agent.overview_calls) == 1
    assert len(fake_local_agent) == 2
    assert at.session_state["auto_result"]["answer"] == "Dataset has 3 rows."


def test_app_analyze_on_upload_disabled_skips_overview_and_keeps_manual_workflow(fake_local_agent):
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.toggle(key="analyze_on_upload").set_value(False).run()

    _upload(at, "sample.csv", SAMPLE_CSV)
    at.run()
    assert not at.exception
    assert fake_local_agent.overview_calls == []
    assert {m.label: m.value for m in at.metric} == {
        "Rows": "3", "Columns": "2", "Missing values": "0", "Duplicate rows": "0",
    }
    assert not any(s.value == "Initial AI overview" for s in at.subheader)

    at.button(key="run_auto").click().run()
    assert not at.exception
    assert at.session_state["auto_result"]["answer"] == "Dataset has 3 rows."
    at.chat_input(key="chat_question").set_value("Draw a bar chart of group").run()
    assert not at.exception
    assert at.session_state["conversation"][0]["answer"] == "Here is the bar chart."

