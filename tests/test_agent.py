import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pandas as pd
import pytest

import agent


def _sample_df():
    return pd.DataFrame({"score": [2, 4, 9], "group": ["a", "a", "b"]})


def test_verify_ollama_model_rejects_remote_and_non_tool_models(monkeypatch):
    class FakeClient:
        def __init__(self, tags, show):
            self._tags = tags
            self._show = show

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, path):
            class Resp:
                def raise_for_status(self):
                    pass

                def json(_self):
                    return self._tags

            return Resp()

        def post(self, path, json):
            class Resp:
                def raise_for_status(self):
                    pass

                def json(_self):
                    return self._show

            return Resp()

    monkeypatch.setattr(
        agent,
        "_ollama_client",
        lambda timeout: FakeClient(
            {"models": [{"name": "gemma4:e4b"}]},
            {"remote_model": "cloud-tag", "capabilities": ["tools"]},
        ),
    )
    with pytest.raises(RuntimeError, match="remote host"):
        agent.verify_ollama_model("gemma4:e4b")

    monkeypatch.setattr(
        agent,
        "_ollama_client",
        lambda timeout: FakeClient(
            {"models": [{"name": "gemma3:1b"}]},
            {"capabilities": ["completion"]},
        ),
    )
    with pytest.raises(RuntimeError, match="native tool calling"):
        agent.verify_ollama_model("gemma3:1b")


def test_ollama_loopback_client_ignores_proxy_env(monkeypatch):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            calls.append((self.command, self.path))
            body = json.dumps({"models": [{"name": "gemma4:e4b"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:9999")
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:9999")
        monkeypatch.setattr(agent, "OLLAMA_BASE_URL", f"http://127.0.0.1:{port}")
        models = agent.list_ollama_models(timeout=2.0)
    finally:
        server.shutdown()
        thread.join()

    assert models == ["gemma4:e4b"]
    assert calls == [("GET", "/api/tags")]


def test_agent_executes_tool_and_returns_grounded_answer(monkeypatch):
    replies = iter([
        ({"role": "assistant", "content": ""}, [("c1", "column_statistics", {"column": "score"})]),
        ({"role": "assistant", "content": "The mean score is 5.0."}, []),
    ])
    monkeypatch.setattr(agent, "verify_ollama_model", lambda model, timeout: True)
    monkeypatch.setattr(agent, "_chat_ollama", lambda *args, **kwargs: next(replies))

    res = agent.run_agent(_sample_df(), "What is the mean score?")
    assert res["status"] == "answered"
    assert "5.0" in res["answer"]
    assert len(res["trace"]) == 1
    assert res["trace"][0]["result"]["data"]["mean"] == 5.0


def test_agent_prevents_duplicate_calls_and_enforces_round_limit(monkeypatch):
    replies = iter([
        ({"role": "assistant", "content": ""}, [("c1", "column_statistics", {"column": "score"})]),
        ({"role": "assistant", "content": ""}, [("c2", "column_statistics", {"column": "score"})]),
        ({"role": "assistant", "content": "The mean is 5."}, []),
    ])
    monkeypatch.setattr(agent, "verify_ollama_model", lambda model, timeout: False)
    monkeypatch.setattr(agent, "_chat_ollama", lambda *args, **kwargs: next(replies))

    res = agent.run_agent(_sample_df(), "Mean score?", max_rounds=5)
    assert res["status"] == "answered"
    assert res["trace"][0]["error"] is None
    assert "already made" in res["trace"][1]["error"]

    infinite_calls = iter([
        ({"role": "assistant", "content": ""}, [("c1", "profile_dataset", {})]),
        ({"role": "assistant", "content": ""}, [("c2", "column_statistics", {"column": "score"})]),
    ])
    monkeypatch.setattr(agent, "_chat_ollama", lambda *args, **kwargs: next(infinite_calls))
    limited = agent.run_agent(_sample_df(), "Analyze", max_rounds=1)
    assert limited["status"] == "limit"


def test_agent_requires_tool_evidence_for_factual_answers(monkeypatch):
    monkeypatch.setattr(agent, "verify_ollama_model", lambda model, timeout: False)
    monkeypatch.setattr(
        agent,
        "_chat_ollama",
        lambda *args, **kwargs: ({"role": "assistant", "content": "The mean is 999."}, []),
    )
    res = agent.run_agent(_sample_df(), "What is the mean?")
    assert res["status"] == "error"
    assert res["trace"] == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("CLARIFICATION: Which column?", "clarification"),
        ("UNSUPPORTED: No revenue column exists.", "unsupported"),
    ],
)
def test_agent_handles_clarification_and_unsupported(monkeypatch, text, expected):
    monkeypatch.setattr(agent, "verify_ollama_model", lambda model, timeout: False)
    monkeypatch.setattr(
        agent,
        "_chat_ollama",
        lambda *args, **kwargs: ({"role": "assistant", "content": text}, []),
    )
    res = agent.run_agent(_sample_df(), "Analyze")
    assert res["status"] == expected


def test_deepseek_requires_explicit_consent_and_api_key(monkeypatch):
    with pytest.raises(PermissionError, match="consent"):
        agent.run_agent(_sample_df(), "Mean score?", provider="deepseek", cloud_consent=False)

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    res = agent.run_agent(_sample_df(), "Mean score?", provider="deepseek", cloud_consent=True)
    assert res["status"] == "error"
    assert "DEEPSEEK_API_KEY" in res["answer"]


def test_deepseek_round_trip_and_raw_row_redaction(monkeypatch):
    sent_payloads = []

    class FakeFunction:
        def __init__(self, name, arguments):
            self.name = name
            self.arguments = arguments

    class FakeToolCall:
        def __init__(self, cid, name, arguments):
            self.id = cid
            self.function = FakeFunction(name, arguments)

    class FakeMessage:
        def __init__(self, content, tool_calls=None):
            self.content = content
            self.tool_calls = tool_calls

    replies = iter([
        FakeMessage(None, [FakeToolCall("call-1", "query_table", json.dumps({"limit": 5}))]),
        FakeMessage("The table has 3 matching rows."),
    ])

    class FakeCompletions:
        def create(self, **kwargs):
            sent_payloads.append(kwargs)
            msg = next(replies)
            return type("Resp", (), {"choices": [type("Choice", (), {"message": msg})()]})()

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = type("Chat", (), {"completions": FakeCompletions()})()

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr(agent, "OpenAI", FakeOpenAI)

    df = pd.DataFrame({"secret_name": ["alice_private", "bob_private", "carol_private"], "score": [1, 2, 3]})
    res = agent.run_agent(df, "Preview rows", provider="deepseek", model="deepseek-flash", cloud_consent=True)

    assert res["status"] == "answered"
    assert len(sent_payloads) == 2
    serialized_to_cloud = json.dumps(sent_payloads[1]["messages"])
    assert "alice_private" not in serialized_to_cloud
    assert "bob_private" not in serialized_to_cloud
    assert "carol_private" not in serialized_to_cloud


@pytest.mark.parametrize(
    ("raw_text", "expected_answer"),
    [
        (
            "GUIDANCE: Try a histogram of G3 or a bar chart of studytime vs G3.",
            "Try a histogram of G3 or a bar chart of studytime vs G3.",
        ),
        (
            "You can explore this table with a scatter plot of absences vs G3.",
            "You can explore this table with a scatter plot of absences vs G3.",
        ),
    ],
)
def test_agent_accepts_conversational_guidance_without_tools(monkeypatch, raw_text, expected_answer):
    monkeypatch.setattr(agent, "verify_ollama_model", lambda model, timeout: False)
    monkeypatch.setattr(
        agent,
        "_chat_ollama",
        lambda *args, **kwargs: ({"role": "assistant", "content": raw_text}, []),
    )
    res = agent.run_agent(_sample_df(), "How should I visualize this dataset?")
    assert res["status"] == "guidance"
    assert res["answer"] == expected_answer
    assert res["raw_response"] == raw_text
    assert res["trace"] == []


@pytest.mark.parametrize(
    "bad_reply",
    [
        "GUIDANCE: The mean of score is 5.0.",
        "GUIDANCE: Here is the histogram of score.",
        "I have generated a bar chart of group.",
        "The correlation is 0.75.",
    ],
)
def test_agent_rejects_unverified_claims_and_fake_charts_while_keeping_raw_response(monkeypatch, bad_reply):
    monkeypatch.setattr(agent, "verify_ollama_model", lambda model, timeout: False)
    monkeypatch.setattr(
        agent,
        "_chat_ollama",
        lambda *args, **kwargs: ({"role": "assistant", "content": bad_reply}, []),
    )
    res = agent.run_agent(_sample_df(), "Visualize this")
    assert res["status"] == "error"
    assert res["raw_response"] == bad_reply
    assert res["trace"] == []


def test_agent_sanitizes_thinking_and_api_key_from_raw_response(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "secret-demo-key")
    monkeypatch.setattr(agent, "verify_ollama_model", lambda model, timeout: False)
    monkeypatch.setattr(
        agent,
        "_chat_ollama",
        lambda *args, **kwargs: (
            {
                "role": "assistant",
                "content": "<think>internal chain</think>GUIDANCE: Try a bar chart (debug secret-demo-key).",
            },
            [],
        ),
    )
    res = agent.run_agent(_sample_df(), "Help me visualize")
    assert res["status"] == "guidance"
    assert "internal chain" not in res["raw_response"]
    assert "secret-demo-key" not in res["raw_response"]
    assert "Try a bar chart" in res["raw_response"]


def test_agent_visualizes_student_semicolon_csv_with_create_chart(monkeypatch):
    from pathlib import Path
    import tools

    student_path = Path(__file__).resolve().parents[1] / "data" / "student-mat.csv"
    df = tools.load_csv(student_path.read_bytes(), "student-mat.csv", delimiter=";")

    replies = iter([
        ({"role": "assistant", "content": ""}, [("c1", "create_chart", {"kind": "histogram", "x": "G3"})]),
        ({"role": "assistant", "content": "Created a histogram of final grades (G3)."}, []),
    ])
    monkeypatch.setattr(agent, "verify_ollama_model", lambda model, timeout: False)
    monkeypatch.setattr(agent, "_chat_ollama", lambda *args, **kwargs: next(replies))

    res = agent.run_agent(df, "Visualize this dataset for me.")
    assert res["status"] == "answered"
    assert res["trace"][0]["tool"] == "create_chart"
    assert res["trace"][0]["result"]["data"]["valid_rows"] == 395
    assert res["raw_response"] == "Created a histogram of final grades (G3)."


