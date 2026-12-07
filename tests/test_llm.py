"""Tests for pathfinder/llm.py, against a small fake OpenAI-compatible server on this machine.

No real model or key is used.
"""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pathfinder import llm  # noqa: E402


def reply(text, finish_reason="stop"):
    return 200, {}, {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": finish_reason}]}


@pytest.fixture
def api(monkeypatch):
    """A fake API. Put (status, headers, body) answers in api.answers; api.requests records what was sent."""
    class Handler(BaseHTTPRequestHandler):
        def _answer(self):
            length = int(self.headers.get("Content-Length") or 0)
            sent = json.loads(self.rfile.read(length)) if length else None
            server.requests.append({"path": self.path, "body": sent, "auth": self.headers.get("Authorization")})
            status, headers, body = server.answers.pop(0) if server.answers else reply("ok")
            data = json.dumps(body).encode()
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = _answer

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.answers, server.requests, server.waits = [], [], []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("PATHFINDER_LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1/")
    monkeypatch.setenv("PATHFINDER_LLM_MODEL", "test-model")
    monkeypatch.setenv("PATHFINDER_LLM_API_KEY", "secret-key")
    monkeypatch.setattr(llm, "_sleep", server.waits.append)
    yield server
    server.shutdown()
    server.server_close()


def test_nothing_is_configured_by_default():
    assert llm.configured() is False
    with pytest.raises(RuntimeError):
        llm.chat([{"role": "user", "content": "hi"}])


def test_chat_sends_the_model_key_and_messages_and_returns_the_text(api):
    api.answers.append(reply('["Python"]'))
    assert llm.chat([{"role": "user", "content": "skills?"}], max_tokens=50, temperature=0.2) == '["Python"]'
    sent = api.requests[0]
    assert sent["path"] == "/v1/chat/completions" and sent["auth"] == "Bearer secret-key"
    assert sent["body"] == {"model": "test-model", "messages": [{"role": "user", "content": "skills?"}],
                            "max_tokens": 50, "temperature": 0.2}


def test_describe_names_the_model_and_host_but_never_the_key(api):
    text = llm.describe()
    assert "test-model" in text and "127.0.0.1" in text and "secret-key" not in text


def test_no_key_means_no_authorization_header(api, monkeypatch):
    monkeypatch.delenv("PATHFINDER_LLM_API_KEY")
    llm.chat([{"role": "user", "content": "hi"}])
    assert api.requests[0]["auth"] is None


def test_rate_limit_waits_for_retry_after_and_then_succeeds(api):
    api.answers += [(429, {"retry-after": "7"}, {"error": "slow down"}), reply("done")]
    assert llm.chat([{"role": "user", "content": "hi"}]) == "done"
    assert api.waits == [7.0] and len(api.requests) == 2


def test_server_errors_are_retried_with_growing_waits(api):
    api.answers += [(503, {}, {}), (500, {}, {}), reply("done")]
    assert llm.chat([{"role": "user", "content": "hi"}]) == "done"
    assert api.waits == [5.0, 10.0]


def test_a_rate_limit_that_never_clears_is_an_error_not_an_answer(api):
    api.answers += [(429, {"retry-after": "1"}, {"error": "slow down"})] * llm.MAX_ATTEMPTS
    with pytest.raises(RuntimeError, match="429"):
        llm.chat([{"role": "user", "content": "hi"}])
    assert len(api.requests) == llm.MAX_ATTEMPTS


def test_a_refused_request_fails_at_once(api):
    api.answers.append((401, {}, {"error": "bad key"}))
    with pytest.raises(RuntimeError, match="401"):
        llm.chat([{"role": "user", "content": "hi"}])
    assert len(api.requests) == 1 and api.waits == []


def test_an_answer_cut_off_before_it_started_is_an_error(api):
    api.answers.append(reply("", finish_reason="length"))
    with pytest.raises(RuntimeError, match="answer budget"):
        llm.chat([{"role": "user", "content": "hi"}])


def test_a_badly_formatted_answer_is_returned_for_the_caller_to_judge(api):
    api.answers.append(reply("Sure! Take CSC 101 first."))
    assert llm.chat([{"role": "user", "content": "plan?"}]) == "Sure! Take CSC 101 first."


def test_minimum_tokens_and_reasoning_effort_are_sent_when_set(api, monkeypatch):
    monkeypatch.setenv("PATHFINDER_LLM_MIN_TOKENS", "4000")
    monkeypatch.setenv("PATHFINDER_LLM_REASONING_EFFORT", "low")
    llm.chat([{"role": "user", "content": "hi"}], max_tokens=400)
    assert api.requests[0]["body"]["max_tokens"] == 4000 and api.requests[0]["body"]["reasoning_effort"] == "low"


def test_list_models_returns_the_names(api):
    api.answers.append((200, {}, {"data": [{"id": "b-model"}, {"id": "a-model"}]}))
    assert llm.list_models() == ["a-model", "b-model"] and api.requests[0]["path"] == "/v1/models"


def test_an_unreachable_api_is_an_error(monkeypatch):
    monkeypatch.setenv("PATHFINDER_LLM_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("PATHFINDER_LLM_MODEL", "test-model")
    with pytest.raises(RuntimeError, match="could not be reached"):
        llm.chat([{"role": "user", "content": "hi"}])


def test_the_whole_pipeline_uses_this_api_when_it_is_configured(api):
    """skills.call_hf_chat is the one door every LLM call goes through, including the baseline."""
    baseline = pytest.importorskip("pathfinder.baseline")
    api.answers.append(reply('```json\n[["CSC 101"], ["CSC 215"]]\n```'))
    plan = baseline.baseline_plan({"completed": [], "max_units": 15, "semesters": 8}, "Entry-level developer")
    assert plan == [["CSC 101"], ["CSC 215"]]
    assert api.requests[0]["body"]["model"] == "test-model" and api.requests[0]["body"]["max_tokens"] == 1800


def test_a_pasted_command_instead_of_a_key_gives_a_clear_error(api, monkeypatch):
    monkeypatch.setenv("PATHFINDER_LLM_API_KEY", "echo hello\npython eval/check_llm.py")
    with pytest.raises(RuntimeError, match="not an API key"):
        llm.list_models()
    assert api.requests == []
