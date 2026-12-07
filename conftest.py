"""Shared test setup. This file also makes `pytest` find the pathfinder package from the repo root."""
import pytest

LLM_VARIABLES = (
    "HF_TOKEN", "HF_MODEL", "PATHFINDER_USE_HF_LLM",
    "PATHFINDER_LLM_BASE_URL", "PATHFINDER_LLM_API_KEY", "PATHFINDER_LLM_MODEL",
    "PATHFINDER_LLM_MIN_TOKENS", "PATHFINDER_LLM_REASONING_EFFORT", "PATHFINDER_LLM_TIMEOUT",
)


@pytest.fixture(autouse=True)
def no_real_llm(monkeypatch):
    """Tests never call a real model, even when keys are exported in the terminal that runs them."""
    for name in LLM_VARIABLES:
        monkeypatch.delenv(name, raising=False)
