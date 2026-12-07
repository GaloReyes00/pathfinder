"""Call a chat model through any OpenAI-compatible API (Groq, Ollama, OpenRouter, ...).

Hugging Face's Inference Providers need paid credits, so this is the free route. It is switched on
with environment variables, and nothing here runs unless PATHFINDER_LLM_BASE_URL is set:

    PATHFINDER_LLM_BASE_URL   the API address, for example https://api.groq.com/openai/v1
                              or http://localhost:11434/v1 for a local Ollama
    PATHFINDER_LLM_MODEL      the model name as that API spells it
    PATHFINDER_LLM_API_KEY    the API key (leave unset for a local Ollama)

Optional:
    PATHFINDER_LLM_MIN_TOKENS         answer length never asked below this (reasoning models spend
                                      part of their answer budget on thinking)
    PATHFINDER_LLM_REASONING_EFFORT   sent as "reasoning_effort" (for example low) when set
    PATHFINDER_LLM_TIMEOUT            seconds to wait for one answer (default 300)

When the variables are set, pathfinder.skills.call_hf_chat() sends every LLM call here, so the
LLM-only baseline, LLM skill extraction and LLM explanations all use this model.

Check the setup with:  python eval/check_llm.py
Keys belong in environment variables or Colab Secrets, never in the repo.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

MAX_ATTEMPTS = 8          # one call is tried this many times when the API says "slow down" or "try again"
LONGEST_WAIT = 90.0       # seconds; never sleep longer than this between attempts
_sleep = time.sleep       # replaced in the tests


def configured():
    """True when an OpenAI-compatible API is switched on through PATHFINDER_LLM_BASE_URL."""
    return bool(os.getenv("PATHFINDER_LLM_BASE_URL", "").strip())


def describe():
    """One line saying which model and API are in use, without the key. For logs and reports."""
    if not configured():
        return "no OpenAI-compatible LLM configured"
    host = os.getenv("PATHFINDER_LLM_BASE_URL", "").split("//")[-1].split("/")[0]
    return f"{os.getenv('PATHFINDER_LLM_MODEL') or '(PATHFINDER_LLM_MODEL not set)'} at {host}"


def _request(path, payload=None):
    """One HTTP call to the API. Returns the parsed JSON answer. Raises RuntimeError when it fails."""
    base = os.getenv("PATHFINDER_LLM_BASE_URL", "").strip().rstrip("/")
    if not base:
        raise RuntimeError("PATHFINDER_LLM_BASE_URL is not set.")
    headers = {"Content-Type": "application/json", "User-Agent": "pathfinder-capstone"}
    key = os.getenv("PATHFINDER_LLM_API_KEY", "").strip()
    if any(character.isspace() or not character.isprintable() for character in key):
        raise RuntimeError(
            "PATHFINDER_LLM_API_KEY has spaces or line breaks in it, so it is not an API key "
            "(something else was on the clipboard). Copy the key again and set the variable again."
        )
    if key:
        headers["Authorization"] = "Bearer " + key
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    timeout = float(os.getenv("PATHFINDER_LLM_TIMEOUT", "300"))

    for attempt in range(1, MAX_ATTEMPTS + 1):
        request = urllib.request.Request(base + path, data=body, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:300].replace("\n", " ")
            busy = error.code == 429 or error.code >= 500
            if not busy or attempt == MAX_ATTEMPTS:
                raise RuntimeError(f"LLM API error {error.code}: {detail}") from None
            try:
                wait = float(error.headers.get("retry-after", ""))
            except (TypeError, ValueError):
                wait = 5.0 * 2 ** (attempt - 1)
            wait = min(max(wait, 1.0), LONGEST_WAIT)
            reason = "rate limit reached" if error.code == 429 else f"server error {error.code}"
            print(f"[llm] {reason}; waiting {wait:.0f}s (attempt {attempt} of {MAX_ATTEMPTS})", file=sys.stderr, flush=True)
            _sleep(wait)
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise RuntimeError(f"LLM API could not be reached: {error}") from None
    raise RuntimeError("LLM API gave no answer.")


def list_models():
    """The model names this API offers to this key, sorted."""
    answer = _request("/models")
    return sorted(item.get("id", "") for item in answer.get("data", []) if isinstance(item, dict))


def complete(messages, max_tokens=400, temperature=0.1, model=None):
    """Send one chat request and return the API's whole JSON answer."""
    model = model or os.getenv("PATHFINDER_LLM_MODEL", "").strip()
    if not model:
        raise RuntimeError("PATHFINDER_LLM_MODEL is not set. Run python eval/check_llm.py to see the model names.")
    try:
        floor = int(os.getenv("PATHFINDER_LLM_MIN_TOKENS", "0"))
    except ValueError:
        floor = 0
    payload = {"model": model, "messages": messages, "max_tokens": max(int(max_tokens), floor),
               "temperature": temperature}
    effort = os.getenv("PATHFINDER_LLM_REASONING_EFFORT", "").strip()
    if effort:
        payload["reasoning_effort"] = effort
    return _request("/chat/completions", payload)


def chat(messages, max_tokens=400, temperature=0.1, model=None):
    """Send one chat request and return the model's answer as text.

    Raises RuntimeError when no answer came back: the API refused, could not be reached, or the model
    used up its answer budget before writing anything. An answer that is merely wrong or badly
    formatted is returned as it is, so the caller can judge it.
    """
    answer = complete(messages, max_tokens=max_tokens, temperature=temperature, model=model)
    try:
        choice = answer["choices"][0]
        text = choice["message"].get("content") or ""
    except (KeyError, IndexError, TypeError, AttributeError):
        raise RuntimeError(f"LLM API answered in an unexpected shape: {str(answer)[:200]}") from None
    if not text.strip() and choice.get("finish_reason") == "length":
        raise RuntimeError(
            "The model used its whole answer budget before writing an answer. "
            "Set PATHFINDER_LLM_MIN_TOKENS higher (for example 4000) or PATHFINDER_LLM_REASONING_EFFORT=low."
        )
    return text
