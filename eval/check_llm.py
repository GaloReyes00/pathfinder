"""Check the LLM setup before a long evaluation run.

    python eval/check_llm.py

It prints which API and model are configured (never the key), lists the model names the API offers,
and, when PATHFINDER_LLM_MODEL is set, sends one small request and shows the answer.
See pathfinder/llm.py for the environment variables.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pathfinder import llm  # noqa: E402


def main():
    if not llm.configured():
        print("PATHFINDER_LLM_BASE_URL is not set, so no OpenAI-compatible LLM is configured.")
        print("Example:  export PATHFINDER_LLM_BASE_URL=https://api.groq.com/openai/v1")
        return 1
    key = os.getenv("PATHFINDER_LLM_API_KEY", "")
    print("API:    ", os.getenv("PATHFINDER_LLM_BASE_URL"))
    print("Key:    ", f"set ({len(key)} characters)" if key else "not set")
    print("Model:  ", os.getenv("PATHFINDER_LLM_MODEL") or "not set")

    try:
        models = llm.list_models()
    except RuntimeError as error:
        print("\nCould not list models:", error)
        return 1
    print(f"\n{len(models)} models offered:")
    for name in models:
        print("  ", name)

    if not os.getenv("PATHFINDER_LLM_MODEL"):
        print("\nPick one and set it, for example:  export PATHFINDER_LLM_MODEL=" + (models[0] if models else "..."))
        return 0

    print("\nTest request ...", flush=True)
    try:
        answer = llm.complete(
            [{"role": "user", "content": 'Return only this JSON array and nothing else: ["Python", "SQL"]'}],
            max_tokens=200, temperature=0.0,
        )
    except RuntimeError as error:
        print("The test request failed:", error)
        return 1
    choice = (answer.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    print("Answer:        ", repr(message.get("content")))
    print("Finish reason: ", choice.get("finish_reason"))
    print("Message fields:", sorted(message))
    print("Token usage:   ", answer.get("usage"))
    if not (message.get("content") or "").strip():
        print("\nThe answer is empty. For a reasoning model, try:")
        print("  export PATHFINDER_LLM_MIN_TOKENS=4000")
        print("  export PATHFINDER_LLM_REASONING_EFFORT=low")
        return 1
    print("\nThe LLM setup works.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
