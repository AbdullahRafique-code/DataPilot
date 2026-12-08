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
    assert res["status"] == "unverified"
    assert res["answer"] == "The mean is 999."
    assert res["raw_response"] == "The mean is 999."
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
    ("bad_reply", "expected_answer"),
    [
        ("GUIDANCE: The mean of score is 5.0.", "The mean of score is 5.0."),
        ("GUIDANCE: Here is the histogram of score.", "Here is the histogram of score."),
        ("I have generated a bar chart of group.", "I have generated a bar chart of group."),
        ("The correlation is 0.75.", "The correlation is 0.75."),
    ],
)
def test_agent_marks_unverified_claims_while_preserving_model_response(monkeypatch, bad_reply, expected_answer):
    monkeypatch.setattr(agent, "verify_ollama_model", lambda model, timeout: False)
    monkeypatch.setattr(
        agent,
        "_chat_ollama",
        lambda *args, **kwargs: ({"role": "assistant", "content": bad_reply}, []),
    )
    res = agent.run_agent(_sample_df(), "Visualize this")
    assert res["status"] == "unverified"
    assert res["answer"] == expected_answer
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


def test_initialize_local_model_success_and_failure(monkeypatch):
    posted = []

    class FakeClient:
        def __init__(self, payload, *, should_fail=False, is_error=False):
            self._payload = payload
            self._should_fail = should_fail
            self._is_error = is_error

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, path, json):
            posted.append((path, json))
            if self._should_fail:
                raise agent.httpx.ReadTimeout("timed out")

            class Resp:
                is_error = self._is_error

                def raise_for_status(_self):
                    if _self.is_error:
                        raise RuntimeError("http error")

                def json(_self):
                    return self._payload

            return Resp()

    monkeypatch.setattr(agent, "verify_ollama_model", lambda model, timeout: True)
    monkeypatch.setattr(agent, "list_loaded_ollama_models", lambda timeout=5.0: [])
    monkeypatch.setattr(agent, "_ollama_client", lambda timeout: FakeClient({"done": True}))
    ok = agent.initialize_local_model("gemma4:e4b")
    assert ok == {
        "available": True,
        "loaded": True,
        "ready": True,
        "state": "loaded",
        "model": "gemma4:e4b",
        "disable_thinking": True,
        "error": None,
    }
    assert posted[0][0] == "/api/chat"
    assert posted[0][1]["messages"] == []
    assert posted[0][1]["keep_alive"] == agent.DEFAULT_KEEP_ALIVE

    # Already resident in /api/ps -> skips reload request.
    monkeypatch.setattr(agent, "list_loaded_ollama_models", lambda timeout=5.0: ["gemma4:e4b"])
    posted.clear()
    already = agent.initialize_local_model("gemma4:e4b")
    assert already["state"] == "loaded"
    assert posted == []

    monkeypatch.setattr(agent, "list_loaded_ollama_models", lambda timeout=5.0: [])
    monkeypatch.setattr(
        agent,
        "_ollama_client",
        lambda timeout: FakeClient(
            {"error": "model requires more system memory (6.7 GiB) than is available (5.3 GiB)"},
            is_error=True,
        ),
    )
    oom = agent.initialize_local_model("gemma4:e4b")
    assert oom["ready"] is False
    assert oom["state"] == "unavailable"
    assert oom["error"] == "model requires more system memory (6.7 GiB) than is available (5.3 GiB)"

    monkeypatch.setattr(agent, "_ollama_client", lambda timeout: FakeClient({}, should_fail=True))
    timed_out = agent.initialize_local_model("gemma4:e4b")
    assert timed_out["ready"] is False
    assert timed_out["state"] == "unavailable"
    assert "Timed out" in timed_out["error"]

    def fail_verify(model, timeout):
        raise RuntimeError("Ollama offline")

    monkeypatch.setattr(agent, "verify_ollama_model", fail_verify)
    offline = agent.initialize_local_model("gemma4:e4b")
    assert offline["ready"] is False
    assert offline["state"] == "unavailable"
    assert "Ollama offline" in offline["error"]


def test_generate_dataset_overview_single_turn_and_cloud_consent(monkeypatch):
    from tools import execute_tool

    df = _sample_df()
    profile = execute_tool(df, "profile_dataset", {})
    sent = []

    def fake_chat_ollama(model, messages, tools, *, disable_thinking, timeout):
        sent.append((model, messages, tools, disable_thinking))
        return {"role": "assistant", "content": "This dataset appears to contain group scores."}, []

    monkeypatch.setattr(agent, "verify_ollama_model", lambda model, timeout: True)
    monkeypatch.setattr(agent, "_chat_ollama", fake_chat_ollama)

    res = agent.generate_dataset_overview(df, profile, dataset_name="sample.csv")
    assert res["status"] == "overview"
    assert res["trace"] == []
    assert "group scores" in res["answer"]
    assert sent[0][2] == []
    assert "sample.csv" in sent[0][1][1]["content"]

    with pytest.raises(PermissionError, match="consent"):
        agent.generate_dataset_overview(df, profile, provider="deepseek", cloud_consent=False)


def test_ps_residency_unload_and_on_demand_cleanup(monkeypatch):
    posted = []
    loaded_state = ["qwen3:0.6b"]

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, path):
            class Resp:
                is_error = False

                def raise_for_status(self):
                    pass

                def json(self):
                    return {"models": [{"name": n} for n in loaded_state]}

            return Resp()

        def post(self, path, json):
            posted.append((path, json))
            if json.get("keep_alive") == 0:
                loaded_state.clear()

            class Resp:
                is_error = False

                def raise_for_status(self):
                    pass

                def json(self):
                    return {"done": True}

            return Resp()

    monkeypatch.setattr(agent, "_ollama_client", lambda timeout: FakeClient())
    monkeypatch.setattr(agent, "verify_ollama_model", lambda model, timeout: True)

    assert agent.list_loaded_ollama_models() == ["qwen3:0.6b"]
    loaded_status = agent.get_local_model_status("qwen3:0.6b")
    assert loaded_status["state"] == "loaded"
    assert loaded_status["available"] is True

    unload_res = agent.unload_local_model("qwen3:0.6b")
    assert unload_res["unloaded"] is True
    assert unload_res["state"] == "unloaded"
    assert posted[0] == ("/api/chat", {"model": "qwen3:0.6b", "messages": [], "stream": False, "keep_alive": 0})
    assert agent.get_local_model_status("qwen3:0.6b")["state"] == "unloaded"

    # Multi-round agent with keep_loaded=False must NOT unload between rounds, only once at the end.
    unloads = []
    monkeypatch.setattr(agent, "unload_local_model", lambda m: unloads.append(m) or {"unloaded": True, "state": "unloaded", "model": m, "error": None})
    replies = iter([
        ({"role": "assistant", "content": ""}, [("c1", "column_statistics", {"column": "score"})]),
        ({"role": "assistant", "content": ""}, [("c2", "detect_outliers", {"column": "score"})]),
        ({"role": "assistant", "content": "The mean score is 5.0 with 0 outliers."}, []),
    ])

    def chat_with_check(*args, **kwargs):
        assert unloads == []  # Still resident across all tool rounds!
        return next(replies)

    monkeypatch.setattr(agent, "_chat_ollama", chat_with_check)
    res = agent.run_agent(_sample_df(), "Mean score and outliers?", model="qwen3:0.6b", keep_loaded=False)
    assert res["status"] == "answered"
    assert len(res["trace"]) == 2
    assert unloads == ["qwen3:0.6b"]

    unloads.clear()
    from tools import execute_tool
    df = _sample_df()
    prof = execute_tool(df, "profile_dataset", {})
    monkeypatch.setattr(agent, "_chat_ollama", lambda *a, **kw: ({"role": "assistant", "content": "Overview text."}, []))
    ov = agent.generate_dataset_overview(df, prof, model="qwen3:0.6b", keep_loaded=False)
    assert ov["status"] == "overview"
    assert unloads == ["qwen3:0.6b"]


